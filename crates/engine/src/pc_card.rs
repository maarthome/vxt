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
//! synth plays on.

use std::collections::VecDeque;
use std::fmt;
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError, mpsc};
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
    /// successful insert, create or eject.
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
    /// Make what was written so far durable, and say whether every write since the last flush
    /// worked.
    Flush(mpsc::Sender<Result<(), String>>),
    /// Flush, then unlock and close the file.
    Close(mpsc::Sender<Result<(), String>>),
}

/// The `vxt-card` thread that owns the inserted card's file.
struct Writer {
    tx: mpsc::Sender<WriteMsg>,
    handle: Option<JoinHandle<()>>,
    /// Write errors are reported here (the slot's status) as they happen.
    errors: mpsc::Receiver<String>,
}

impl Writer {
    fn start(mut file: File, path: &Path) -> Result<Self, CardFileError> {
        let (tx, rx) = mpsc::channel::<WriteMsg>();
        let (err_tx, errors) = mpsc::channel();
        let handle = std::thread::Builder::new()
            .name("vxt-card".into())
            .spawn(move || {
                let _utility = crate::qos::set_utility();
                let mut failed: Option<String> = None;
                let write = |file: &mut File, run: &CardWrite| -> io::Result<()> {
                    file.seek(SeekFrom::Start(run.offset))?;
                    file.write_all(&run.data)
                };
                for msg in rx {
                    match msg {
                        WriteMsg::Write(runs) => {
                            for run in &runs {
                                if let Err(e) = write(&mut file, run) {
                                    let text = format!("{e}");
                                    if failed.is_none() {
                                        let _ = err_tx.send(text.clone());
                                    }
                                    failed = Some(text);
                                }
                            }
                        }
                        WriteMsg::Flush(reply) => {
                            let synced = file.sync_data().map_err(|e| e.to_string());
                            let outcome = match (failed.take(), synced) {
                                (Some(e), _) | (None, Err(e)) => Err(e),
                                (None, Ok(())) => Ok(()),
                            };
                            if let Err(e) = &outcome {
                                let _ = err_tx.send(e.clone());
                            }
                            let _ = reply.send(outcome);
                        }
                        WriteMsg::Close(reply) => {
                            let synced = file.sync_all().map_err(|e| e.to_string());
                            let outcome = match (failed.take(), synced) {
                                (Some(e), _) | (None, Err(e)) => Err(e),
                                (None, Ok(())) => Ok(()),
                            };
                            let _ = file.unlock();
                            drop(file);
                            let _ = reply.send(outcome);
                            return;
                        }
                    }
                }
                // The slot dropped its end without closing (the worker unwound): still sync.
                let _ = file.sync_all();
                let _ = file.unlock();
            })
            .map_err(|e| CardFileError::Io { path: path.to_path_buf(), error: format!("could not start the card thread: {e}") })?;
        Ok(Self { tx, handle: Some(handle), errors })
    }

    fn write(&self, runs: Vec<CardWrite>) {
        let _ = self.tx.send(WriteMsg::Write(runs));
    }

    /// Ask for a flush; the receiver says when the file has it.
    fn flush(&self) -> mpsc::Receiver<Result<(), String>> {
        let (reply, rx) = mpsc::channel();
        let _ = self.tx.send(WriteMsg::Flush(reply));
        rx
    }

    /// Ask for the file to be flushed and closed; the receiver says when it is.
    fn close(mut self) -> (mpsc::Receiver<Result<(), String>>, Option<JoinHandle<()>>) {
        let (reply, rx) = mpsc::channel();
        let _ = self.tx.send(WriteMsg::Close(reply));
        (rx, self.handle.take())
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let (reply, rx) = mpsc::channel();
            let _ = self.tx.send(WriteMsg::Close(reply));
            let _ = rx.recv_timeout(Duration::from_secs(30));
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
    Ejecting { path: PathBuf, size: u64, writer: Writer, deadline: Instant },
    /// Taken out; the file is being flushed and closed.
    Closing { path: PathBuf, rx: mpsc::Receiver<Result<(), String>>, handle: Option<JoinHandle<()>> },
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
                    self.slot = Slot::Ejecting { path, size, writer, deadline: Instant::now() + EJECT_TIMEOUT };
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
            Ok(_) => self.status.last_error = None,
            Err(e) => self.status.last_error = Some(e.to_string()),
        }
        self.done.push(result);
        self.status_changed = true;
    }

    /// Advance: take the OS's writes, hand them to the file when due, insert a loaded image, carry
    /// on an eject. Call between chunks. Cheap with an empty slot and nothing queued.
    pub(crate) fn poll(&mut self, m: &mut Machine) {
        // Write errors reported by the writer since the last poll.
        if let Slot::Inserted { writer, path, .. } | Slot::Ejecting { writer, path, .. } = &self.slot
            && let Ok(error) = writer.errors.try_recv()
        {
            self.status.last_error = Some(CardFileError::WriteBack { path: path.clone(), error }.to_string());
            self.status_changed = true;
        }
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
            Slot::Ejecting { deadline, .. } => {
                if m.card_busy() {
                    if Instant::now() >= *deadline {
                        let Slot::Ejecting { path, size, writer, .. } = std::mem::replace(&mut self.slot, Slot::Empty) else { return };
                        self.slot = Slot::Inserted { path, size, writer };
                        self.finish(Err(CardFileError::Busy));
                    }
                } else {
                    self.collect(m, true);
                    let _image = m.eject_card();
                    let Slot::Ejecting { path, writer, .. } = std::mem::replace(&mut self.slot, Slot::Empty) else { return };
                    let (rx, handle) = writer.close();
                    self.slot = Slot::Closing { path, rx, handle };
                    self.status.path = None;
                    self.status.size_bytes = 0;
                    self.status.free_bytes = None;
                    self.status_changed = true;
                }
            }
            Slot::Closing { rx, .. } => match rx.try_recv() {
                Err(mpsc::TryRecvError::Empty) => {}
                outcome => {
                    let Slot::Closing { path, handle, .. } = std::mem::replace(&mut self.slot, Slot::Empty) else { return };
                    if let Some(handle) = handle {
                        let _ = handle.join();
                    }
                    match outcome {
                        Ok(Ok(())) => self.finish(Ok(CardFileReply::Ejected { path })),
                        Ok(Err(error)) => self.finish(Err(CardFileError::WriteBack { path, error })),
                        Err(_) => self.finish(Err(CardFileError::WriteBack { path, error: "the card thread stopped".into() })),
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
            Slot::Closing { rx, handle, .. } => {
                let _ = rx.recv_timeout(Duration::from_secs(30));
                if let Some(handle) = handle {
                    let _ = handle.join();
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
