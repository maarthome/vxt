//! The PC card's image file on the user's computer: create, insert, eject, and writing the
//! sectors the OS changes back to the file.
//!
//! The emulated `CompactFlash` card (see [`machine::pccard`]) holds its whole image in memory. This
//! module ties it to a file: [`CardSlot`] runs on the engine's worker between chunks and never
//! touches a file there. Reading an image (and formatting a new one) happens on a `vxt-card-load`
//! thread; writing changed sectors back happens on a `vxt-card` thread that owns the open, locked
//! file. The worker only moves the runs [`Machine::take_card_writes`] returns into a queue and hands
//! them over at most every [`WRITE_BACK_EVERY`] of wall time, and at once on eject, on engine stop
//! and before a state save (which then waits for them to reach the disk, off the worker).
//!
//! A file is locked ([`File::try_lock`]) while a card holds it, so a second plugin instance cannot
//! insert the same file and the two never write over each other. Every failure is a
//! [`CardFileError`] with a message for the user; a failed insert or create leaves the slot and the
//! file as they were, and a failed write-back is reported in [`CardStatus::last_error`] while the
//! synth plays on. The writer keeps the sectors it could not write and tries them again; until
//! they are in the file the error stays, and an eject keeps the card in (the image in memory is
//! then the only whole copy) and reports [`CardFileError::WriteBack`].

use std::collections::VecDeque;
use std::fmt;
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use machine::Machine;
use machine::pccard::CardWrite;

/// Size of a card the plugin creates when the user does not choose one.
pub const DEFAULT_CARD_BYTES: u64 = 256 << 20;
/// The largest card image: the largest FAT16 volume [`fat16::format`] makes.
pub const MAX_CARD_BYTES: u64 = fat16::MAX_FORMAT_BYTES;
/// The smallest card [`crate::EngineHandle::create_card`] makes.
pub const MIN_CARD_BYTES: u64 = fat16::MIN_FORMAT_BYTES;
/// Volume label of a card the plugin formats.
pub const CARD_LABEL: &str = "VXT CARD";
/// Changed sectors are handed to the file at most this often (wall time) while the card plays.
pub const WRITE_BACK_EVERY: Duration = Duration::from_millis(250);
/// How long an eject waits (wall time) for the OS to finish a sector transfer.
pub const EJECT_TIMEOUT: Duration = Duration::from_secs(5);
/// How long a card given at engine start waits for its file's lock: the engine this one replaces
/// may still be closing the same file.
const START_LOCK_WAIT: Duration = Duration::from_secs(10);
/// How long a state save runs the machine on (emulated cycles) for a sector transfer to end: 5 ms.
const SAVE_SETTLE_CYCLES: u64 = machine::dsp::CPU_HZ / 200;
/// Step of that run: 10 µs.
const SAVE_SETTLE_STEP: u64 = machine::dsp::CPU_HZ / 100_000;
/// Image bytes per sector.
const SECTOR: u64 = machine::pccard::SECTOR as u64;

/// Why a card operation failed. The slot and the file are as they were before it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CardFileError {
    /// The file does not exist (a card remembered with a saved state that was moved or deleted).
    NotFound(PathBuf),
    /// [`crate::EngineHandle::create_card`] does not overwrite an existing file.
    Exists(PathBuf),
    /// Another plugin instance (or program) holds the file.
    InUse(PathBuf),
    /// Reading, writing or locking the file failed.
    Io { path: PathBuf, error: String },
    /// The file's size is not a whole number of 512-byte sectors.
    NotWholeSectors { path: PathBuf, bytes: u64 },
    /// The file is larger than [`MAX_CARD_BYTES`].
    TooLarge { path: PathBuf, bytes: u64 },
    /// The file holds no FAT16 volume the synth can read.
    NotFat16 { path: PathBuf, reason: String },
    /// A size [`fat16::format`] cannot make.
    BadSize(u64),
    /// A card is already in the slot: eject it first.
    SlotOccupied,
    /// No card is in the slot.
    NoCard,
    /// The OS kept the card busy for [`EJECT_TIMEOUT`] (or the host stopped running the synth).
    Busy,
    /// The changed sectors could not be written to the file. The card is in the state the OS left
    /// it, the file may lack the latest changes.
    WriteBack { path: PathBuf, error: String },
    /// The engine stopped before the operation finished.
    Stopped,
}

impl fmt::Display for CardFileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(p) => write!(f, "card file not found: {}", p.display()),
            Self::Exists(p) => write!(f, "{} already exists; choose another name", p.display()),
            Self::InUse(p) => write!(f, "card {} is in use by another instance", p.display()),
            Self::Io { path, error } => write!(f, "card {}: {error}", path.display()),
            Self::NotWholeSectors { path, bytes } => {
                write!(f, "{} is not a card image ({bytes} bytes is not a whole number of 512-byte sectors)", path.display())
            }
            Self::TooLarge { path, bytes } => write!(
                f,
                "{} is too large for a card ({:.1} GB; the synth reads cards up to {:.1} GB)",
                path.display(),
                gigabytes(*bytes),
                gigabytes(MAX_CARD_BYTES)
            ),
            Self::NotFat16 { path, reason } => {
                write!(f, "{} is not a FAT16 card image the synth can read ({reason})", path.display())
            }
            Self::BadSize(bytes) => write!(
                f,
                "a card of {bytes} bytes cannot be made: sizes from {} MB to {:.1} GB in whole 512-byte sectors",
                MIN_CARD_BYTES >> 20,
                gigabytes(MAX_CARD_BYTES)
            ),
            Self::SlotOccupied => f.write_str("a card is already inserted; eject it first"),
            Self::NoCard => f.write_str("no card is inserted"),
            Self::Busy => write!(
                f,
                "the synth kept using the card for {} s (or the host is not running the plugin); try again",
                EJECT_TIMEOUT.as_secs()
            ),
            Self::WriteBack { path, error } => {
                write!(f, "the synth's changes could not be written to card {}: {error}", path.display())
            }
            Self::Stopped => f.write_str("the synth stopped before the card operation finished"),
        }
    }
}

impl std::error::Error for CardFileError {}

#[allow(clippy::cast_precision_loss, reason = "shown with one decimal")]
fn gigabytes(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1u32 << 30)
}

fn io_error(path: &Path, e: &io::Error) -> CardFileError {
    if e.kind() == io::ErrorKind::NotFound {
        CardFileError::NotFound(path.to_path_buf())
    } else {
        CardFileError::Io { path: path.to_path_buf(), error: e.to_string() }
    }
}

/// What a card operation did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CardFileReply {
    /// A new card file was formatted, written and inserted.
    Created { path: PathBuf, size_bytes: u64 },
    /// The card file was read and inserted.
    Inserted { path: PathBuf, size_bytes: u64 },
    /// The card was taken out, its changes written to the file, and the file released.
    Ejected { path: PathBuf },
}

/// The outcome of a card operation.
pub type CardFileResult = Result<CardFileReply, CardFileError>;

/// The card slot as the plugin shows it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CardStatus {
    /// The inserted card's file.
    pub path: Option<PathBuf>,
    /// The card's size in bytes (0 with no card).
    pub size_bytes: u64,
    /// Free space on its volume, as of the last change the OS or the plugin made.
    pub free_bytes: Option<u64>,
    /// A card operation is queued or running (insert, create, eject).
    pub busy: bool,
    /// The last error of a card operation or of writing back, for the user. Cleared by the next
    /// successful insert, create or eject, except a write-back error: that one stays until the
    /// sectors it concerns have reached the file (the writer retries them on every write-back,
    /// flush and eject).
    pub last_error: Option<String>,
}

/// A card operation for the worker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CardCommand {
    /// Format a new image of `size_bytes`, write it to `path` (never over an existing file) and
    /// insert it.
    Create { path: PathBuf, size_bytes: u64 },
    /// Read the image at `path` and insert it.
    Insert(PathBuf),
    /// Take the card out once the OS is not mid-transfer, write its changes and release the file.
    Eject,
}

// ---------------------------------------------------------------------------------------------
// Loading (on a helper thread)
// ---------------------------------------------------------------------------------------------

/// An image read from its file, with the file open and locked.
struct Loaded {
    path: PathBuf,
    image: Vec<u8>,
    file: File,
    created: bool,
}

/// Lock `file` for this instance. With `wait`, a lock held elsewhere is retried for up to that long
/// (an engine being replaced may still hold it).
fn lock(file: &File, path: &Path, wait: Option<Duration>) -> Result<(), CardFileError> {
    let deadline = wait.map(|w| Instant::now() + w);
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(()),
            Err(TryLockError::WouldBlock) => {
                if deadline.is_none_or(|d| Instant::now() >= d) {
                    return Err(CardFileError::InUse(path.to_path_buf()));
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(TryLockError::Error(e)) => return Err(io_error(path, &e)),
        }
    }
}

/// Check that `image` is a card the synth reads.
fn check_image(path: &Path, image: &[u8]) -> Result<(), CardFileError> {
    let bytes = image.len() as u64;
    if bytes == 0 || !bytes.is_multiple_of(SECTOR) {
        return Err(CardFileError::NotWholeSectors { path: path.to_path_buf(), bytes });
    }
    if bytes > MAX_CARD_BYTES {
        return Err(CardFileError::TooLarge { path: path.to_path_buf(), bytes });
    }
    fat16::usage(image).map_err(|e| CardFileError::NotFat16 { path: path.to_path_buf(), reason: e.to_string() })?;
    Ok(())
}

/// Open, lock and read the card file at `path`.
fn load(path: &Path, wait: Option<Duration>) -> Result<Loaded, CardFileError> {
    let mut file = OpenOptions::new().read(true).write(true).open(path).map_err(|e| io_error(path, &e))?;
    lock(&file, path, wait)?;
    let bytes = file.metadata().map_err(|e| io_error(path, &e))?.len();
    if bytes == 0 || !bytes.is_multiple_of(SECTOR) {
        return Err(CardFileError::NotWholeSectors { path: path.to_path_buf(), bytes });
    }
    if bytes > MAX_CARD_BYTES {
        return Err(CardFileError::TooLarge { path: path.to_path_buf(), bytes });
    }
    let mut image = Vec::with_capacity(bytes as usize);
    file.read_to_end(&mut image).map_err(|e| io_error(path, &e))?;
    check_image(path, &image)?;
    Ok(Loaded { path: path.to_path_buf(), image, file, created: false })
}

/// Format a new card of `size_bytes`, write it to `path` (which must not exist) and keep it open
/// and locked. A partly written file is removed again.
fn create(path: &Path, size_bytes: u64) -> Result<Loaded, CardFileError> {
    let image = fat16::format(size_bytes, CARD_LABEL).map_err(|_| CardFileError::BadSize(size_bytes))?;
    let mut file = OpenOptions::new().read(true).write(true).create_new(true).open(path).map_err(|e| {
        if e.kind() == io::ErrorKind::AlreadyExists {
            CardFileError::Exists(path.to_path_buf())
        } else {
            io_error(path, &e)
        }
    })?;
    let written = lock(&file, path, None).and_then(|()| {
        file.write_all(&image).and_then(|()| file.sync_all()).map_err(|e| io_error(path, &e))
    });
    if let Err(e) = written {
        drop(file);
        let _ = std::fs::remove_file(path);
        return Err(e);
    }
    Ok(Loaded { path: path.to_path_buf(), image, file, created: true })
}

// ---------------------------------------------------------------------------------------------
// Writing back (on the card's helper thread)
// ---------------------------------------------------------------------------------------------

enum WriteMsg {
    Write(Vec<CardWrite>),
    /// Write what failed before again, make what was written durable, and say whether the file
    /// has every change so far.
    Flush(mpsc::Sender<Result<(), String>>),
    /// Flush; when the file then has every change, unlock and close it. When it does not, the file
    /// stays open (and locked) and the writer carries on: the card must not be taken out.
    Close(mpsc::Sender<Result<(), String>>),
}

/// The writer's news for the slot.
#[derive(Debug, PartialEq, Eq)]
enum WriteEvent {
    /// The file lacks changes (a write or a sync failed): reported once, until [`WriteEvent::Synced`].
    Failed(String),
    /// Every change reported missing has reached the file since.
    Synced,
}

/// The card file the writer owns: a [`File`], or in tests one whose writes can be made to fail.
trait CardFile: Send + 'static {
    fn write_at(&mut self, offset: u64, data: &[u8]) -> io::Result<()>;
    fn sync_data(&mut self) -> io::Result<()>;
    fn sync_all(&mut self) -> io::Result<()>;
    fn unlock(&mut self);
}

impl CardFile for File {
    fn write_at(&mut self, offset: u64, data: &[u8]) -> io::Result<()> {
        self.seek(SeekFrom::Start(offset))?;
        self.write_all(data)
    }

    fn sync_data(&mut self) -> io::Result<()> {
        File::sync_data(self)
    }

    fn sync_all(&mut self) -> io::Result<()> {
        File::sync_all(self)
    }

    fn unlock(&mut self) {
        let _ = File::unlock(self);
    }
}

/// What the file lacks: the newest contents of every sector whose write failed (by byte offset),
/// and whether the last sync failed. A sector leaves once a write of it succeeds, so a retry never
/// puts older contents over newer ones.
struct Backlog<F: CardFile> {
    file: F,
    sectors: std::collections::BTreeMap<u64, Vec<u8>>,
    sync_failed: bool,
    error: String,
    /// The slot has been told the file lacks changes ([`WriteEvent::Failed`]).
    reported: bool,
    out_of_sync: Arc<AtomicBool>,
    events: mpsc::Sender<WriteEvent>,
}

impl<F: CardFile> Backlog<F> {
    /// Write `runs`; the sectors of a run that fails are kept for a retry.
    fn write(&mut self, runs: &[CardWrite]) {
        for run in runs {
            let sectors = run.data.chunks(SECTOR as usize).enumerate().map(|(i, d)| (run.offset + i as u64 * SECTOR, d));
            match self.file.write_at(run.offset, &run.data) {
                Ok(()) => {
                    for (offset, _) in sectors {
                        self.sectors.remove(&offset);
                    }
                }
                Err(e) => {
                    self.error = e.to_string();
                    for (offset, data) in sectors {
                        self.sectors.insert(offset, data.to_vec());
                    }
                }
            }
        }
    }

    /// Write the kept sectors again, contiguous ones as one run.
    fn retry(&mut self) {
        if self.sectors.is_empty() {
            return;
        }
        let mut runs: Vec<CardWrite> = Vec::new();
        for (&offset, data) in &self.sectors {
            match runs.last_mut() {
                Some(run) if run.offset + run.data.len() as u64 == offset => run.data.extend_from_slice(data),
                _ => runs.push(CardWrite { offset, data: data.clone() }),
            }
        }
        self.write(&runs);
    }

    fn sync(&mut self, all: bool) {
        let synced = if all { self.file.sync_all() } else { self.file.sync_data() };
        self.sync_failed = synced.is_err();
        if let Err(e) = synced {
            self.error = e.to_string();
        }
    }

    fn in_sync(&self) -> bool {
        self.sectors.is_empty() && !self.sync_failed
    }

    /// Tell the slot when the file starts or stops lacking changes.
    fn report(&mut self) {
        let in_sync = self.in_sync();
        self.out_of_sync.store(!in_sync, Ordering::Release);
        if !in_sync && !self.reported {
            self.reported = true;
            let _ = self.events.send(WriteEvent::Failed(self.error.clone()));
        } else if in_sync && self.reported {
            self.reported = false;
            let _ = self.events.send(WriteEvent::Synced);
        }
    }

    fn outcome(&self) -> Result<(), String> {
        if self.in_sync() { Ok(()) } else { Err(self.error.clone()) }
    }
}

/// The `vxt-card` thread that owns the inserted card's file.
struct Writer {
    tx: mpsc::Sender<WriteMsg>,
    handle: Option<JoinHandle<()>>,
    /// Whether the file lacks changes, and when that starts and stops (see [`WriteEvent`]).
    events: mpsc::Receiver<WriteEvent>,
    out_of_sync: Arc<AtomicBool>,
}

impl Writer {
    fn start(file: impl CardFile, path: &Path) -> Result<Self, CardFileError> {
        let (tx, rx) = mpsc::channel::<WriteMsg>();
        let (events_tx, events) = mpsc::channel();
        let out_of_sync = Arc::new(AtomicBool::new(false));
        let mut backlog = Backlog {
            file,
            sectors: std::collections::BTreeMap::new(),
            sync_failed: false,
            error: String::new(),
            reported: false,
            out_of_sync: Arc::clone(&out_of_sync),
            events: events_tx,
        };
        let handle = std::thread::Builder::new()
            .name("vxt-card".into())
            .spawn(move || {
                let _utility = crate::qos::set_utility();
                for msg in rx {
                    match msg {
                        WriteMsg::Write(runs) => {
                            backlog.write(&runs);
                            // A file that came back (a drive remounted) takes the backlog too.
                            backlog.retry();
                        }
                        WriteMsg::Flush(reply) => {
                            backlog.retry();
                            backlog.sync(false);
                            let _ = reply.send(backlog.outcome());
                        }
                        WriteMsg::Close(reply) => {
                            backlog.retry();
                            backlog.sync(true);
                            let outcome = backlog.outcome();
                            backlog.report();
                            if outcome.is_ok() {
                                backlog.file.unlock();
                                let _ = reply.send(outcome);
                                return;
                            }
                            let _ = reply.send(outcome);
                            continue;
                        }
                    }
                    backlog.report();
                }
                // The slot let go without a successful close (the engine stops): a last try.
                backlog.retry();
                backlog.sync(true);
                backlog.file.unlock();
            })
            .map_err(|e| CardFileError::Io { path: path.to_path_buf(), error: format!("could not start the card thread: {e}") })?;
        Ok(Self { tx, handle: Some(handle), events, out_of_sync })
    }

    fn write(&self, runs: Vec<CardWrite>) {
        let _ = self.tx.send(WriteMsg::Write(runs));
    }

    /// Ask for a flush; the receiver says when the file has every change (or which error stops it).
    fn flush(&self) -> mpsc::Receiver<Result<(), String>> {
        let (reply, rx) = mpsc::channel();
        let _ = self.tx.send(WriteMsg::Flush(reply));
        rx
    }

    /// Ask for the file to be flushed and closed; the receiver says when it is closed, or why it
    /// stays open (the writer then carries on).
    fn close(&self) -> mpsc::Receiver<Result<(), String>> {
        let (reply, rx) = mpsc::channel();
        let _ = self.tx.send(WriteMsg::Close(reply));
        rx
    }

    /// Whether the file lacks changes the writer has been given (as of its last message).
    fn out_of_sync(&self) -> bool {
        self.out_of_sync.load(Ordering::Acquire)
    }

    /// After a close that succeeded: the thread has ended.
    fn closed(mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let (reply, rx) = mpsc::channel();
            let _ = self.tx.send(WriteMsg::Close(reply));
            let _ = rx.recv_timeout(Duration::from_secs(30));
            // A close that failed leaves the thread waiting for more: let go of it.
            self.tx = mpsc::channel().0;
            let _ = handle.join();
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The slot (on the worker)
// ---------------------------------------------------------------------------------------------

enum Slot {
    Empty,
    /// An image is being read or created on a helper thread.
    Loading { rx: mpsc::Receiver<Result<Loaded, CardFileError>>, handle: JoinHandle<()> },
    Inserted { path: PathBuf, size: u64, writer: Writer },
    /// Waiting for the OS to finish a transfer before the card is taken out.
    /// With `retry`, the file lacked changes when the eject began: the writer is trying them again,
    /// and the card is only taken out if that works.
    Ejecting { path: PathBuf, size: u64, writer: Writer, deadline: Instant, retry: Option<mpsc::Receiver<Result<(), String>>> },
    /// Taken out; the file is being flushed and closed. The image is kept until the file has every
    /// change: a close that fails puts the card back in.
    Closing { path: PathBuf, size: u64, image: Vec<u8>, writer: Writer, rx: mpsc::Receiver<Result<(), String>> },
}

/// The card slot's file side, run by the worker between chunks (see the module docs).
pub(crate) struct CardSlot {
    slot: Slot,
    queue: VecDeque<CardCommand>,
    /// Changed sectors taken from the machine and not yet handed to the writer.
    pending: Vec<CardWrite>,
    last_send: Instant,
    /// Free space must be read again (the OS or the plugin changed the card).
    usage_stale: bool,
    last_usage: Instant,
    /// The command given at engine start waits for its file's lock.
    startup: bool,
    /// Results to publish.
    done: Vec<CardFileResult>,
    status: CardStatus,
    status_changed: bool,
    /// Why the inserted card's file lacks changes, while it does: shown in the status until the
    /// writer has written them.
    write_error: Option<String>,
}

impl CardSlot {
    /// An empty slot; with `path`, that card file is read at once (the card a saved state or the
    /// previous engine had), waiting a while for its lock.
    pub(crate) fn new(path: Option<PathBuf>) -> Self {
        let mut slot = Self {
            slot: Slot::Empty,
            queue: VecDeque::new(),
            pending: Vec::new(),
            last_send: Instant::now(),
            usage_stale: false,
            last_usage: Instant::now(),
            startup: path.is_some(),
            done: Vec::new(),
            status: CardStatus::default(),
            status_changed: true,
            write_error: None,
        };
        if let Some(path) = path {
            slot.submit(CardCommand::Insert(path));
            slot.start_next();
        }
        slot
    }

    /// Queue an operation; it runs after those before it.
    pub(crate) fn submit(&mut self, command: CardCommand) {
        self.queue.push_back(command);
        self.status.busy = true;
        self.status_changed = true;
    }

    /// Whether an operation is queued or running.
    pub(crate) fn is_busy(&self) -> bool {
        !self.queue.is_empty() || matches!(self.slot, Slot::Loading { .. } | Slot::Ejecting { .. } | Slot::Closing { .. })
    }

    /// Whether the slot needs emulated time while the host is not pulling audio: an eject waits for
    /// the OS to finish a transfer.
    pub(crate) fn wants_time(&self) -> bool {
        matches!(self.slot, Slot::Ejecting { .. })
    }

    /// Start the next queued command if the slot is free for it. Loading starts a helper thread;
    /// an eject only marks the slot.
    fn start_next(&mut self) {
        if matches!(self.slot, Slot::Loading { .. } | Slot::Ejecting { .. } | Slot::Closing { .. }) {
            return;
        }
        let Some(command) = self.queue.pop_front() else { return };
        match command {
            CardCommand::Create { .. } | CardCommand::Insert(_) if matches!(self.slot, Slot::Inserted { .. }) => {
                self.finish(Err(CardFileError::SlotOccupied));
            }
            CardCommand::Create { path, size_bytes } => self.spawn_load(move || create(&path, size_bytes)),
            CardCommand::Insert(path) => {
                let wait = std::mem::take(&mut self.startup).then_some(START_LOCK_WAIT);
                self.spawn_load(move || load(&path, wait));
            }
            CardCommand::Eject => match std::mem::replace(&mut self.slot, Slot::Empty) {
                Slot::Inserted { path, size, writer } => {
                    self.slot = Slot::Ejecting { path, size, writer, deadline: Instant::now() + EJECT_TIMEOUT, retry: None };
                }
                other => {
                    self.slot = other;
                    self.finish(Err(CardFileError::NoCard));
                }
            },
        }
    }

    fn spawn_load(&mut self, f: impl FnOnce() -> Result<Loaded, CardFileError> + Send + 'static) {
        let (tx, rx) = mpsc::channel();
        match std::thread::Builder::new().name("vxt-card-load".into()).spawn(move || {
            let _utility = crate::qos::set_utility();
            let _ = tx.send(f());
        }) {
            Ok(handle) => self.slot = Slot::Loading { rx, handle },
            Err(e) => self.finish(Err(CardFileError::Io { path: PathBuf::new(), error: format!("could not start a thread: {e}") })),
        }
    }

    fn finish(&mut self, result: CardFileResult) {
        match &result {
            // A file that still lacks changes stays reported.
            Ok(_) => self.status.last_error = self.write_error_text(),
            Err(e) => self.status.last_error = Some(e.to_string()),
        }
        self.done.push(result);
        self.status_changed = true;
    }

    /// The status text of [`CardSlot::write_error`].
    fn write_error_text(&self) -> Option<String> {
        let path = match &self.slot {
            Slot::Inserted { path, .. } | Slot::Ejecting { path, .. } | Slot::Closing { path, .. } => path.clone(),
            _ => PathBuf::new(),
        };
        self.write_error.clone().map(|error| CardFileError::WriteBack { path, error }.to_string())
    }

    /// The writer's news since the last poll: a file that lacks changes stays reported until they
    /// are written.
    fn take_writer_events(&mut self) {
        let (Slot::Inserted { writer, .. } | Slot::Ejecting { writer, .. } | Slot::Closing { writer, .. }) = &self.slot else {
            return;
        };
        let mut changed = false;
        while let Ok(event) = writer.events.try_recv() {
            changed = true;
            self.write_error = match event {
                WriteEvent::Failed(error) => Some(error),
                WriteEvent::Synced => None,
            };
        }
        if changed {
            self.status.last_error = self.write_error_text();
            self.status_changed = true;
        }
    }

    /// Advance: take the OS's writes, hand them to the file when due, insert a loaded image, carry
    /// on an eject. Call between chunks. Cheap with an empty slot and nothing queued.
    pub(crate) fn poll(&mut self, m: &mut Machine) {
        self.take_writer_events();
        match &mut self.slot {
            Slot::Empty => {}
            Slot::Loading { rx, .. } => match rx.try_recv() {
                Err(mpsc::TryRecvError::Empty) => {}
                outcome => {
                    let Slot::Loading { handle, .. } = std::mem::replace(&mut self.slot, Slot::Empty) else { return };
                    let _ = handle.join();
                    match outcome {
                        Ok(Ok(loaded)) => self.insert(m, loaded),
                        Ok(Err(e)) => self.finish(Err(e)),
                        Err(_) => self.finish(Err(CardFileError::Stopped)),
                    }
                }
            },
            Slot::Inserted { .. } => self.collect(m, false),
            Slot::Ejecting { deadline, retry, writer, .. } => {
                // The file lacked changes: the image in the machine is the only whole copy, so the
                // card stays in unless the writer's retry gets them into the file.
                let retried = match retry.as_ref().map(mpsc::Receiver::try_recv) {
                    None => None,
                    Some(Err(mpsc::TryRecvError::Empty)) => return,
                    Some(Ok(Ok(()))) => Some(Ok(())),
                    Some(Ok(Err(error))) => Some(Err(error)),
                    Some(Err(mpsc::TryRecvError::Disconnected)) => Some(Err("the card thread stopped".to_owned())),
                };
                if retried.is_some() {
                    *retry = None;
                }
                if let Some(Err(error)) = retried {
                    let Slot::Ejecting { path, size, writer, .. } = std::mem::replace(&mut self.slot, Slot::Empty) else { return };
                    self.slot = Slot::Inserted { path: path.clone(), size, writer };
                    self.write_error = Some(error.clone());
                    self.finish(Err(CardFileError::WriteBack { path, error }));
                } else if m.card_busy() {
                    if Instant::now() >= *deadline {
                        let Slot::Ejecting { path, size, writer, .. } = std::mem::replace(&mut self.slot, Slot::Empty) else { return };
                        self.slot = Slot::Inserted { path, size, writer };
                        self.finish(Err(CardFileError::Busy));
                    }
                } else if retried.is_none() && writer.out_of_sync() {
                    *retry = Some(writer.flush());
                } else {
                    self.collect(m, true);
                    let image = m.eject_card().unwrap_or_default();
                    let Slot::Ejecting { path, size, writer, .. } = std::mem::replace(&mut self.slot, Slot::Empty) else { return };
                    let rx = writer.close();
                    self.slot = Slot::Closing { path, size, image, writer, rx };
                    self.status.path = None;
                    self.status.size_bytes = 0;
                    self.status.free_bytes = None;
                    self.status_changed = true;
                }
            }
            Slot::Closing { rx, .. } => match rx.try_recv() {
                Err(mpsc::TryRecvError::Empty) => {}
                outcome => {
                    let Slot::Closing { path, size, image, writer, .. } = std::mem::replace(&mut self.slot, Slot::Empty) else { return };
                    match outcome {
                        Ok(Ok(())) => {
                            writer.closed();
                            self.write_error = None;
                            self.finish(Ok(CardFileReply::Ejected { path }));
                        }
                        failed => {
                            // The file lacks the last changes: put the card back, with every write
                            // the OS made, and keep the file open for a later flush or eject.
                            let error = match failed {
                                Ok(Err(error)) => error,
                                _ => "the card thread stopped".into(),
                            };
                            if m.insert_card(image).is_ok() {
                                let _ = m.take_card_writes();
                                self.slot = Slot::Inserted { path: path.clone(), size, writer };
                                self.status.path = Some(path.clone());
                                self.status.size_bytes = size;
                                self.refresh_usage(m);
                            }
                            self.write_error = Some(error.clone());
                            self.finish(Err(CardFileError::WriteBack { path, error }));
                        }
                    }
                }
            },
        }
        self.start_next();
        let busy = self.is_busy();
        if busy != self.status.busy {
            self.status.busy = busy;
            self.status_changed = true;
        }
        if self.usage_stale && self.last_usage.elapsed() >= WRITE_BACK_EVERY {
            self.refresh_usage(m);
        }
    }

    fn insert(&mut self, m: &mut Machine, loaded: Loaded) {
        let Loaded { path, image, file, created } = loaded;
        let size = image.len() as u64;
        if let Err(e) = m.insert_card(image) {
            // The file stays as it was; dropping it releases the lock.
            let error = match e {
                machine::pccard::CardError::SlotOccupied => CardFileError::SlotOccupied,
                other => CardFileError::NotFat16 { path, reason: other.to_string() },
            };
            self.finish(Err(error));
            return;
        }
        match Writer::start(file, &path) {
            Ok(writer) => {
                // Writes the OS made to an earlier card are not this file's.
                let _ = m.take_card_writes();
                self.pending.clear();
                self.slot = Slot::Inserted { path: path.clone(), size, writer };
                self.status.path = Some(path.clone());
                self.status.size_bytes = size;
                self.refresh_usage(m);
                let reply =
                    if created { CardFileReply::Created { path, size_bytes: size } } else { CardFileReply::Inserted { path, size_bytes: size } };
                self.finish(Ok(reply));
            }
            Err(e) => {
                let _ = m.eject_card();
                self.finish(Err(e));
            }
        }
    }

    /// Take the OS's writes; hand them to the writer when due (or `now`).
    fn collect(&mut self, m: &mut Machine, now: bool) {
        let runs = m.take_card_writes();
        if !runs.is_empty() {
            self.pending.extend(runs);
            self.usage_stale = true;
        }
        if !self.pending.is_empty() && (now || self.last_send.elapsed() >= WRITE_BACK_EVERY) {
            if let Slot::Inserted { writer, .. } | Slot::Ejecting { writer, .. } = &self.slot {
                writer.write(std::mem::take(&mut self.pending));
            }
            self.last_send = Instant::now();
        }
    }

    fn refresh_usage(&mut self, m: &Machine) {
        self.usage_stale = false;
        self.last_usage = Instant::now();
        let free = m.card().and_then(|c| fat16::usage(c.image()).ok()).map(|u| u.free_bytes);
        if free != self.status.free_bytes {
            self.status.free_bytes = free;
            self.status_changed = true;
        }
    }

    /// Before a state save: run the machine on (a few ms of emulated time at most) until no sector
    /// transfer is in progress, hand every change to the writer and ask it to flush. The receiver
    /// says when the file has the changes. `None` with no card.
    pub(crate) fn settle_for_save(&mut self, m: &mut Machine) -> Option<mpsc::Receiver<Result<(), String>>> {
        if !matches!(self.slot, Slot::Inserted { .. } | Slot::Ejecting { .. }) {
            return None;
        }
        let limit = m.cycles + SAVE_SETTLE_CYCLES;
        while m.card_busy() && m.cycles < limit {
            let to = (m.cycles + SAVE_SETTLE_STEP).min(limit);
            m.run_cycles(to);
        }
        self.collect(m, true);
        match &self.slot {
            Slot::Inserted { writer, .. } | Slot::Ejecting { writer, .. } => Some(writer.flush()),
            _ => None,
        }
    }

    /// The engine stops: write every change, close the file and wait for it (bounded). Any loading
    /// helper is waited for too, so no thread of the engine outlives it.
    pub(crate) fn shutdown(&mut self, m: Option<&mut Machine>) {
        if let Some(m) = m
            && matches!(self.slot, Slot::Inserted { .. } | Slot::Ejecting { .. })
        {
            self.collect(m, true);
        }
        match std::mem::replace(&mut self.slot, Slot::Empty) {
            Slot::Inserted { writer, .. } | Slot::Ejecting { writer, .. } => drop(writer),
            Slot::Loading { handle, .. } => {
                let _ = handle.join();
            }
            Slot::Closing { rx, writer, .. } => {
                if let Ok(Ok(())) = rx.recv_timeout(Duration::from_secs(30)) {
                    writer.closed();
                } else {
                    drop(writer);
                }
            }
            Slot::Empty => {}
        }
        for _ in self.queue.drain(..) {
            self.done.push(Err(CardFileError::Stopped));
        }
        self.status = CardStatus { last_error: self.status.last_error.take(), ..CardStatus::default() };
        self.status_changed = true;
    }

    /// Publish the status and finished results to the handle's side.
    pub(crate) fn publish(&mut self, status: &Mutex<CardStatus>, results: &Mutex<VecDeque<CardFileResult>>) {
        if !self.done.is_empty() {
            let mut r = results.lock().unwrap_or_else(PoisonError::into_inner);
            r.extend(self.done.drain(..));
        }
        if self.status_changed {
            self.status_changed = false;
            *status.lock().unwrap_or_else(PoisonError::into_inner) = self.status.clone();
        }
    }
}

#[cfg(test)]
mod tests;
