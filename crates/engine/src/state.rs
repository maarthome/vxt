//! Saving and restoring the machine state as deltas against the cached boot snapshot.
//!
//! Saving: the caller asks through a [`StateRequester`]. The worker answers between two chunks of
//! the machine with the state's payload, encoded as it is (held notes and queued panel input
//! included, nothing released). The caller then computes the delta against the cached snapshot on
//! a helper thread, so the page comparison and compression never run on the worker.
//!
//! [`StateRequester::request_work`] also reads the user's patch work ([`PatchPart`]) from the same
//! payload, on the same helper thread: the moment the delta describes, with no extra pause.
//!
//! While a flow drives the OS through its Disk screens the worker answers [`StateError::Busy`] at
//! once instead: on those screens the OS keeps its sound off, and the flow that would bring it back
//! to PATCH PLAY runs on the host side and is not part of the state, so a state saved then would
//! restore silent for good. The caller keeps the state it has and asks again later.
//!
//! Restoring: `Config::restore` carries a delta. The worker reads the cached boot snapshot of the
//! same package (booting it first when the cache has none), applies the delta and continues from
//! the saved state. Anything that does not match (another package, another emulator version, a
//! base that differs, damaged data) is reported and the engine starts fresh instead.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use machine::Machine;
use machine::delta::{self, DeltaError};

use crate::engine::Options;
use crate::p00::BODY_LEN;
use crate::patch_waves::PatchLayout;
use crate::pc_card::CardSlot;
use crate::shared::Shared;
use crate::synth_state::{self, UserSample};


/// The decompressed boot snapshot a delta is made against, kept between requests.
///
/// Inflating the snapshot costs about 0.2 s of CPU and 213 MB of memory per read. Keeping the
/// payload once turns every later save into the encode and the page comparison alone. There is one
/// entry: plugin instances that run the same package share it. It is replaced when the file at its
/// path changes, and [`release_snapshot_base`] drops it.
struct CachedBase {
    path: PathBuf,
    /// File length and modification time, so a rebuilt snapshot at the same path is read again.
    stamp: (u64, Option<SystemTime>),
    payload: Arc<Vec<u8>>,
    /// The payload's checksum, computed once with the payload instead of on every save.
    crc: u32,
}

static BASE: Mutex<Option<CachedBase>> = Mutex::new(None);

fn base_lock() -> MutexGuard<'static, Option<CachedBase>> {
    BASE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The payload of the snapshot at `path`: read from the file the first time, then shared.
///
/// # Errors
/// Fails if the file cannot be read, or is not a snapshot of the current format version.
pub(crate) fn base_payload(path: &Path) -> io::Result<Arc<Vec<u8>>> {
    base_with_crc(path).map(|(payload, _)| payload)
}

/// The base payload at `path` and its checksum (see [`CachedBase`]).
pub(crate) fn base_with_crc(path: &Path) -> io::Result<(Arc<Vec<u8>>, u32)> {
    let meta = fs::metadata(path)?;
    let stamp = (meta.len(), meta.modified().ok());
    let mut cached = base_lock();
    if let Some(c) = cached.as_ref()
        && c.path == path
        && c.stamp == stamp
    {
        return Ok((Arc::clone(&c.payload), c.crc));
    }
    let payload = Arc::new(delta::snapshot_payload(path)?);
    let crc = delta::checksum(&payload);
    *cached = Some(CachedBase { path: path.to_path_buf(), stamp, payload: Arc::clone(&payload), crc });
    Ok((payload, crc))
}

/// Drop the cached base payload, for example when the plugin stops using the engine. The next
/// request reads the snapshot again.
pub fn release_snapshot_base() {
    *base_lock() = None;
}

/// Why a delta was not used, or that it was.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RestoreReport {
    /// No delta was given.
    NotRequested,
    /// The machine was rebuilt from the delta.
    Restored,
    /// A delta was given but not used; the engine started from the cached boot snapshot (or booted)
    /// instead. The text says why, for the user.
    Fresh(String),
}

/// Why a state request gave no delta.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StateError {
    /// A flow through the OS's Disk screens is queued or running (the user's, or the way back from
    /// a DISK screen a restored state was saved on). A state saved now would restore on a Disk
    /// screen, where the OS keeps its sound off, so none is given: keep the last one and ask again
    /// once the flow has ended.
    Busy,
    /// The capture gave way to the music: a message for the synth (MIDI, a panel input) came while
    /// it was being taken. Nothing was captured; ask again once nothing is played.
    Yielded,
    /// The engine could not get far enough ahead for the capture's pause: the audio queued did
    /// not reach what the pause needs within [`PREBUFFER_WAIT`], or it ran low during the encode
    /// (the capture then gave way before the host ran out). Nothing was captured. The machine is
    /// too busy for now: ask again much later, not soon.
    Behind,
    /// The engine stopped, did not pause in time, or the delta could not be made.
    Failed(String),
}

impl std::fmt::Display for StateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Busy => f.write_str("the engine is running a flow through the OS's Disk screens"),
            Self::Yielded => f.write_str("the capture gave way to the music"),
            Self::Behind => f.write_str("the engine could not get far enough ahead for a capture"),
            Self::Failed(reason) => f.write_str(reason),
        }
    }
}

impl std::error::Error for StateError {}

impl From<String> for StateError {
    fn from(reason: String) -> Self {
        Self::Failed(reason)
    }
}

/// A request from a caller to the worker: send back the state at the next chunk boundary.
pub(crate) struct StateRequest {
    reply: mpsc::Sender<Reply>,
    /// A buffer for the payload, recycled from an earlier request (see [`StateRequester`]).
    buffer: Vec<u8>,
    /// When the caller stops waiting: a request still queued or waiting then is dropped unanswered,
    /// so the machine never pauses for nobody.
    until: Instant,
}

/// The worker's answer to a [`StateRequest`].
enum Reply {
    Captured(Captured),
    /// A flow is under way (see [`StateError::Busy`]); the request's buffer comes back unused.
    Busy(Vec<u8>),
    /// The capture gave way (see [`StateError::Yielded`]); the buffer comes back.
    Yielded(Vec<u8>),
    /// Not far enough ahead (see [`StateError::Behind`]); the buffer comes back.
    Behind(Vec<u8>),
}

impl Reply {
    /// The payload buffer the reply carries.
    fn into_buffer(self) -> Vec<u8> {
        match self {
            Self::Captured(state) => state.payload,
            Self::Busy(buffer) | Self::Yielded(buffer) | Self::Behind(buffer) => buffer,
        }
    }
}

/// Why a capture gives way (see [`serve`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GiveWay {
    /// A message for the synth waits: [`Reply::Yielded`].
    Music,
    /// The audio queued fell to the floor: [`Reply::Behind`].
    Behind,
}

/// Bytes of the payload encoded between two looks at whether the capture must give way: about a
/// tenth of a millisecond of its encode.
const PIECE: usize = 2 << 20;
/// Most engine frames the worker queues beyond its fill for a capture's pause: 93 ms, so a note
/// played meanwhile is never more than that late. The largest setting's fill (4,096 frames) plus
/// this stays well within the ring. A machine whose captures pause it for longer than its fill and
/// this cover is never ahead enough: its captures are answered [`StateError::Behind`] and the
/// plugin asks less and less often, so the work is not saved in the background there (a save the
/// host asks for still takes the state the last capture left).
///
/// A capture whose expected pause needs more than this is still tried once the cover is queued,
/// rather than answered `Behind` at once: the floor check makes it give way before the host runs
/// dry, and one that completes measures its pause, which is how a pause once expected long (after
/// a busy moment) is expected shorter again. Answered at once, it never would be. A capture whose
/// floor alone leaves the cover no room (a host pull far above the fill and this cover) is not
/// tried: it would give way at once.
pub const PREBUFFER: usize = 4096;
/// How long a request waits for the audio queued to reach what its pause needs before it is
/// answered [`StateError::Behind`]: a machine that cannot get that far ahead in a second is too busy.
pub const PREBUFFER_WAIT: Duration = Duration::from_secs(1);
/// The pause a capture is expected to take before any was measured: the longest measured on a
/// loaded machine (77 ms), rounded up.
pub(crate) const FIRST_PAUSE: Duration = Duration::from_millis(80);
/// Pauses remembered: the next is expected to take as long as the longest of these.
const PAUSES_KEPT: usize = 4;
/// The longest pause noted. Past [`PREBUFFER`]'s 93 ms a longer one changes nothing (the cover is
/// at its most); the bound keeps a run of captures that gave way from growing it without end.
pub(crate) const MAX_PAUSE: Duration = Duration::from_secs(1);

/// The worker's side of the captures between two of its passes: a request waiting for the audio
/// queued to reach what its pause needs, whether a capture paused the machine (its own underruns
/// are no reason to grow the fill), and how long the last captures paused it.
#[derive(Default)]
pub(crate) struct Captures {
    waiting: Option<(StateRequest, Instant)>,
    /// A capture (whole or given way) paused the machine since the worker last took this.
    paused: bool,
    /// The last pauses, newest first; zero where none was measured yet.
    pauses: [Duration; PAUSES_KEPT],
    /// Bytes of the last whole payload, to tell how long a capture that gave way would have taken.
    last_len: usize,
}

impl Captures {
    /// Whether a request waits for the audio queued to reach what its pause needs: the worker
    /// keeps the fill raised by that meanwhile.
    pub(crate) fn is_waiting(&self) -> bool {
        self.waiting.is_some()
    }

    /// How long the next capture is expected to pause the machine: the longest of the last few,
    /// or [`FIRST_PAUSE`] before any.
    pub(crate) fn expected_pause(&self) -> Duration {
        self.pauses.iter().copied().max().filter(|d| !d.is_zero()).unwrap_or(FIRST_PAUSE)
    }

    fn note_pause(&mut self, pause: Duration) {
        self.pauses.rotate_right(1);
        self.pauses[0] = pause.clamp(Duration::from_micros(1), MAX_PAUSE);
    }

    /// A capture gave way to the audio queued falling to its floor after `so_far`, with `encoded`
    /// bytes of the payload. Only a pause measured longer than the expected one says the next will
    /// be longer: then this notes what the whole one would have taken, from the share of the last
    /// payload encoded so far (twice the time so far without one), never more than [`MAX_PAUSE`],
    /// so a long run of these neither overflows nor grows the expectation past what it can change.
    /// One that gave way sooner measured nothing about the pause (the worker stalled before or
    /// early in the encode, under load, or the host took more than it had): the expectation stays.
    fn note_behind(&mut self, so_far: Duration, encoded: usize) {
        let so_far = so_far.min(MAX_PAUSE);
        if so_far <= self.expected_pause() {
            return;
        }
        let whole = if self.last_len > encoded && encoded > 0 {
            scaled(so_far, share(self.last_len, encoded))
        } else {
            so_far * 2
        };
        self.note_pause(whole.max(so_far));
    }

    /// Whether a capture paused the machine since the last call.
    pub(crate) fn take_paused(&mut self) -> bool {
        std::mem::take(&mut self.paused)
    }
}

/// What the worker sends back: the state payload and the facts the delta needs.
struct Captured {
    payload: Vec<u8>,
    package: String,
    snap: PathBuf,
    /// How long the worker spent encoding the payload (its pause, apart from the chunk wait).
    encode: Duration,
    /// With a card inserted: says when the card's file has every change made before the capture.
    card_flushed: Option<mpsc::Receiver<Result<(), String>>>,
}

/// Where the time of one state request went. For the host's diagnostics; see
/// [`StateRequester::request_timed`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateTiming {
    /// The worker's encode of the payload: the time it made no audio.
    pub encode: Duration,
    /// From sending the request to receiving the payload: includes waiting for a chunk boundary.
    pub wait: Duration,
    /// The delta computation on the helper thread.
    pub delta: Duration,
    /// Size of the payload, in bytes.
    pub payload_bytes: usize,
    /// Size of the delta, in bytes.
    pub delta_bytes: usize,
    /// Reading the [`PatchPart`] on the helper thread, after the delta ([`StateRequester::request_work`]
    /// only; zero otherwise).
    pub work: Duration,
}

/// The user's patch work at the moment of a state capture: the patch part of a
/// [`crate::WorkCopy`], read from the captured state by [`StateRequester::request_work`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatchPart {
    /// The selected patch, 0-based ([`synth_state::current_patch`]).
    pub current_patch: u16,
    /// The temporary patch (what plays, with its unsaved edits), in the RAM layout of a user slot.
    pub edit_buffer: [u8; BODY_LEN],
    /// The OS's "edited" mark of the temporary patch: its byte 0, which a parameter edit sets to 1
    /// and selecting a patch, PATCH Write and Save Project clear (seen on the real OS: the
    /// `project_round_trip_keeps_the_edited_wave` flow test).
    pub edited: bool,
    /// Whether the internal project on disk holds this work, as far as the state shows it: the
    /// edit buffer is not marked edited, no sample in sample RAM is marked edited (the OS clears
    /// that mark when Save Project writes the sample), and no user slot differs from the boot
    /// snapshot.
    ///
    /// The OS marks unsaved samples and an edited temporary patch; no mark of its for a slot
    /// written since the last Save Project is known, and the plugin's own patch loads write slots
    /// directly, past any mark the OS could keep. A slot that differs from the boot snapshot
    /// (whose slots are the internal project the OS loaded at power-on) may have been saved since,
    /// or not; this says `false` then, so a rebuild never runs a Save Project the user had not run.
    /// The cost of the doubt: work that was saved after its slots were written rebuilds unsaved.
    pub project_saved: bool,
    /// Every user slot whose body differs from the boot snapshot's ([`synth_state::changed_slots`]).
    pub slots: Vec<(u16, [u8; BODY_LEN])>,
    /// The samples the OS holds in sample RAM ([`synth_state::user_samples`]).
    pub samples: Vec<UserSample>,
}

impl PatchPart {
    /// The patch part of the machine whose RAMs are `xt_ram` and `sdram`, against the boot
    /// snapshot's `base_xt_ram`. `None` unless the V-Synth OS runs in both with a patch layout the
    /// plugin recognises and a readable selected patch.
    #[must_use]
    pub(crate) fn read(xt_ram: &[u8], sdram: &[u8], base_xt_ram: &[u8]) -> Option<Self> {
        if !synth_state::is_vsynth_os_in(xt_ram) || !synth_state::is_vsynth_os_in(base_xt_ram) {
            return None;
        }
        PatchLayout::from_xt_ram(xt_ram)?;
        let current_patch = synth_state::current_patch(xt_ram)?;
        let edit_buffer = synth_state::edit_buffer(xt_ram)?;
        let edited = edit_buffer[0] != 0;
        let slots = synth_state::changed_slots(xt_ram, base_xt_ram);
        let samples = synth_state::user_samples(sdram);
        let project_saved = !edited && slots.is_empty() && !samples.iter().any(|s| s.edited);
        Some(Self { current_patch, edit_buffer, edited, project_saved, slots, samples })
    }

    /// The patch part of the state `payload` against the boot snapshot's payload `base`. `None` as
    /// for [`read`](Self::read), and when either is not an XT's payload.
    fn from_payloads(payload: &[u8], base: &[u8]) -> Option<Self> {
        let now = delta::payload_rams(payload).ok()?;
        let boot = delta::payload_rams(base).ok()?;
        if now.model != machine::Model::VSynthXt || boot.model != machine::Model::VSynthXt {
            return None;
        }
        Self::read(now.xt_ram, now.sdram, boot.xt_ram)
    }
}

/// The worker's end of the state channel, with what a payload is tagged with.
pub(crate) struct StateQueue<'a> {
    pub rx: &'a mpsc::Receiver<StateRequest>,
    /// Package identity the delta is tagged with (the package file's SHA-256, hex).
    pub package: String,
    /// The cached boot snapshot the delta is made against.
    pub snap: PathBuf,
    /// The payload buffer kept between requests (`Shared::state_buffer`): a request dropped
    /// unanswered, or answered after its caller left, leaves its buffer here, so the next capture
    /// need not grow a new one.
    pub spare: &'a Mutex<Option<Vec<u8>>>,
    /// Where a buffer not kept is freed (`Shared::delta_threads`): a few hundred MB, too long to
    /// free on the worker.
    pub threads: &'a DeltaThreads,
    /// Where such a buffer waits when no thread can be started (`Shared::parked_buffers`).
    pub parked: &'a Mutex<Vec<Vec<u8>>>,
}

/// Do the first state encode now, before the engine reports ready, and keep its buffer for the
/// requests. The first encode into a new buffer ran 20 to 80 ms against 13 ms for the later ones
/// (the buffer grew by doubling and every page of it and of the machine was touched for the first
/// time); once the worker is making audio that stall is an underrun.
pub(crate) fn prepare(m: &Machine, shared: &Shared) {
    let len = m.payload_len();
    // The state varies a little between saves; the slack keeps a larger one from reallocating.
    let mut buffer = Vec::with_capacity(len + len / 64 + (1 << 20));
    m.payload_into(&mut buffer);
    *spare_lock(&shared.state_buffer) = Some(buffer);
}

/// Answer every queued request with the machine's current state. Called by the worker between
/// chunks, where the state is consistent. Does nothing when nobody asks.
///
/// With a card inserted, the machine first runs on until the OS is not in the middle of a sector
/// transfer (a few ms of emulated time at most; the transfer is not in the state) and the card's
/// changes are handed to its file, so the state and the file agree. The requester, not the worker,
/// waits for the file.
///
/// While `flow_busy` (a flow through the OS's Disk screens is queued or running, or the worker is
/// still looking whether a just-restored state was saved on one of those screens) every request is
/// answered with [`Reply::Busy`] at once, without a capture: see [`StateError::Busy`]. A disk
/// operation of [`crate::disk::DiskWorker`] alone does not count: it edits a copy of the volume on
/// a helper thread and puts the result back whole between two chunks, so a capture never sees it
/// half done.
///
/// Every capture first waits until the worker is `ahead`: the audio queued covers the pause the
/// capture is expected to take ([`Captures::expected_pause`]) and a margin above the capture's
/// floor (the fill the worker keeps without a capture, or one host callback if that is more), so
/// the host never has less queued than it would have had without the capture. The worker raises its fill by what that needs
/// (at most [`PREBUFFER`]) while a request waits; one that is not ahead within [`PREBUFFER_WAIT`]
/// is answered [`Reply::Behind`]. Most of the time (a large setting, or a recent pause short enough)
/// the worker is ahead already and the capture runs at once.
///
/// A capture gives way: `give_way` is asked before it starts (with `true`: a new capture) and
/// between pieces of its encode. A message for the synth waiting ends it with [`Reply::Yielded`],
/// so a note is held up by a piece at most (one the worker took already, by a host block: see the
/// worker's `CaptureLook`); the audio queued falling to its floor ends it with [`Reply::Behind`]
/// before the host runs out. The encode does not run the machine, so a capture that finishes is
/// consistent and one that gives way leaves no trace of the encode. The part before it cannot give
/// way: with a card inserted, [`CardSlot::settle_for_save`] runs the machine on for at most 5 ms
/// of emulated time and hands the card's changes to its file. That run is part of the emulation
/// (as if the capture had come a little later) and stays when the capture then gives way.
///
/// A request whose caller has stopped waiting is dropped unanswered.
pub(crate) fn serve(
    m: &mut Machine,
    queue: &StateQueue<'_>,
    card: &mut CardSlot,
    flow_busy: bool,
    captures: &mut Captures,
    ahead: &mut dyn FnMut(Duration) -> bool,
    give_way: &mut dyn FnMut(bool) -> Option<GiveWay>,
) {
    let now = Instant::now();
    if let Some((request, deadline)) = captures.waiting.take() {
        if request.until <= now {
            // Its caller has gone: nobody to pause for.
            keep_spare(queue, request.buffer);
        } else if flow_busy {
            answer(queue, &request.reply, Reply::Busy(request.buffer));
        } else if ahead(captures.expected_pause()) {
            capture(m, queue, card, request, captures, give_way);
        } else if now >= deadline {
            answer(queue, &request.reply, Reply::Behind(request.buffer));
        } else {
            captures.waiting = Some((request, deadline));
        }
    }
    while let Ok(request) = queue.rx.try_recv() {
        if request.until <= now {
            keep_spare(queue, request.buffer);
            continue;
        }
        if flow_busy {
            answer(queue, &request.reply, Reply::Busy(request.buffer));
        } else if captures.waiting.is_none() && ahead(captures.expected_pause()) {
            capture(m, queue, card, request, captures, give_way);
        } else {
            // One waits already (its caller asked again): the newer one takes its place.
            if let Some((old, _)) = captures.waiting.take() {
                answer(queue, &old.reply, Reply::Behind(old.buffer));
            }
            captures.waiting = Some((request, now + PREBUFFER_WAIT));
        }
    }
}

/// Answer `request` with the machine's state, unless `give_way` says otherwise first.
fn capture(
    m: &mut Machine,
    queue: &StateQueue<'_>,
    card: &mut CardSlot,
    request: StateRequest,
    captures: &mut Captures,
    give_way: &mut dyn FnMut(bool) -> Option<GiveWay>,
) {
    let gave_way = |why: GiveWay, buffer: Vec<u8>| match why {
        GiveWay::Music => Reply::Yielded(buffer),
        GiveWay::Behind => Reply::Behind(buffer),
    };
    if let Some(why) = give_way(true) {
        answer(queue, &request.reply, gave_way(why, request.buffer));
        return;
    }
    captures.paused = true;
    let started = Instant::now();
    let card_flushed = card.settle_for_save(m);
    // The larger buffer of the request's and the spare (one kept from a reply nobody took), so the
    // encode does not grow one to a few hundred MB here. An exchange: nothing is freed.
    let mut payload = request.buffer;
    if let Some(kept) = spare_lock(queue.spare).as_mut().filter(|kept| kept.capacity() > payload.capacity()) {
        std::mem::swap(kept, &mut payload);
    }
    let mut why = None;
    if !m.payload_into_until(&mut payload, PIECE, || {
        why = give_way(false);
        why.is_some()
    }) {
        let why = why.unwrap_or(GiveWay::Music);
        if why == GiveWay::Behind {
            captures.note_behind(started.elapsed(), payload.len());
        }
        answer(queue, &request.reply, gave_way(why, payload));
        return;
    }
    captures.note_pause(started.elapsed());
    captures.last_len = payload.len();
    let state =
        Captured { payload, package: queue.package.clone(), snap: queue.snap.clone(), encode: started.elapsed(), card_flushed };
    // The caller may have timed out and gone; that is not an error for the worker.
    answer(queue, &request.reply, Reply::Captured(state));
}

/// `d` times `k` (finite and positive), at most [`MAX_PAUSE`]: never overflows.
fn scaled(d: Duration, k: f64) -> Duration {
    Duration::from_secs_f64((d.as_secs_f64() * k).min(MAX_PAUSE.as_secs_f64()))
}

/// Send `reply`; when its caller has gone, its buffer is kept (see [`keep_spare`]).
fn answer(queue: &StateQueue<'_>, to: &mpsc::Sender<Reply>, reply: Reply) {
    if let Err(mpsc::SendError(reply)) = to.send(reply) {
        keep_spare(queue, reply.into_buffer());
    }
}

/// Keep `buffer` in `spare`, or the buffer kept there already if that is larger. Returns the other
/// one, for the caller to free where that costs nothing it needs.
fn keep_larger(spare: &Mutex<Option<Vec<u8>>>, buffer: Vec<u8>) -> Option<Vec<u8>> {
    let mut spare = spare_lock(spare);
    match spare.as_mut() {
        Some(kept) if kept.capacity() >= buffer.capacity() => Some(buffer),
        Some(kept) => Some(std::mem::replace(kept, buffer)),
        None => {
            *spare = Some(buffer);
            None
        }
    }
}

/// On the worker: keep `buffer` as the spare payload buffer, or the one kept already if that is
/// larger (see [`keep_larger`]). The other is never freed here (a few hundred MB take
/// milliseconds the audio cannot spare): a helper thread frees it, or, when none can be started
/// (the engine is stopping), it waits in `parked` and goes with the engine. Normally nothing is
/// kept while a request is out (its requester took the spare), so there is nothing to free.
fn keep_spare(queue: &StateQueue<'_>, buffer: Vec<u8>) {
    let Some(loser) = keep_larger(queue.spare, buffer).filter(|b| b.capacity() > 0) else { return };
    // Shared with the thread, so the buffer is still here if the thread cannot be started.
    let slot = Arc::new(Mutex::new(Some(loser)));
    let theirs = Arc::clone(&slot);
    if queue.threads.spawn(move || drop(theirs.lock().unwrap_or_else(PoisonError::into_inner).take())).is_err()
        && let Some(loser) = slot.lock().unwrap_or_else(PoisonError::into_inner).take()
    {
        queue.parked.lock().unwrap_or_else(PoisonError::into_inner).push(loser);
    }
}

/// `whole` over `part`, for payload sizes (far below 2^52 bytes).
#[allow(clippy::cast_precision_loss, reason = "a payload is a few hundred MB")]
fn share(whole: usize, part: usize) -> f64 {
    whole as f64 / part as f64
}

fn spare_lock(m: &Mutex<Option<Vec<u8>>>) -> MutexGuard<'_, Option<Vec<u8>>> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The threads that compute state deltas off the worker (`vxt-delta`). A request that times out
/// leaves its thread running; the thread is kept here and joined when the engine handle is dropped,
/// so no delta thread outlives the engine, and none starts after it.
#[derive(Default)]
pub(crate) struct DeltaThreads {
    threads: Mutex<(bool, Vec<std::thread::JoinHandle<()>>)>,
}

impl DeltaThreads {
    fn lock(&self) -> MutexGuard<'_, (bool, Vec<std::thread::JoinHandle<()>>)> {
        self.threads.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Start `f` on a `vxt-delta` thread, unless the engine has stopped.
    fn spawn(&self, f: impl FnOnce() + Send + 'static) -> Result<(), String> {
        let mut threads = self.lock();
        let (closed, handles) = &mut *threads;
        if *closed {
            return Err("the engine stopped".to_string());
        }
        // Earlier requests' threads have normally finished: join those, so the list stays short.
        let (done, running): (Vec<_>, Vec<_>) = handles.drain(..).partition(std::thread::JoinHandle::is_finished);
        *handles = running;
        for handle in done {
            let _ = handle.join();
        }
        let handle = std::thread::Builder::new()
            .name("vxt-delta".into())
            .spawn(f)
            .map_err(|e| format!("could not start the delta thread: {e}"))?;
        handles.push(handle);
        Ok(())
    }

    /// Refuse new delta threads and wait for the ones still computing.
    pub(crate) fn close_and_join(&self) {
        let handles = {
            let mut threads = self.lock();
            threads.0 = true;
            std::mem::take(&mut threads.1)
        };
        for handle in handles {
            let _ = handle.join();
        }
    }

    /// Delta threads started and not yet joined.
    #[cfg(test)]
    fn pending(&self) -> usize {
        self.lock().1.len()
    }
}

/// Asks a running engine for its state. Cheap to clone; safe to use from any thread except the
/// audio thread.
#[derive(Clone)]
pub struct StateRequester {
    tx: mpsc::Sender<StateRequest>,
    /// Holds the payload buffer (`Shared::state_buffer`), so a refresher reuses one buffer instead
    /// of allocating (and faulting in) ~200 MB per refresh.
    shared: Arc<Shared>,
}

impl StateRequester {
    pub(crate) fn new(tx: mpsc::Sender<StateRequest>, shared: Arc<Shared>) -> Self {
        Self { tx, shared }
    }

    /// The delta of the engine's current state against its cached boot snapshot. The whole call,
    /// the worker's pause and the delta computation included, is bounded by `timeout`.
    ///
    /// # Errors
    /// [`StateError::Busy`] at once while a flow through the OS's Disk screens is queued or running.
    /// [`StateError::Yielded`] when the capture gave way to a message for the synth, and
    /// [`StateError::Behind`] when the engine could not get far enough ahead for its pause (see
    /// `serve`). [`StateError::Failed`] if the engine has stopped, does not reach a chunk boundary
    /// within `timeout` (for example while it boots), or the cached snapshot the delta needs is
    /// missing or unreadable. `timeout` should allow for [`PREBUFFER_WAIT`].
    pub fn request(&self, timeout: Duration) -> Result<Vec<u8>, StateError> {
        self.request_timed(timeout).map(|(delta, _)| delta)
    }

    /// [`request`](Self::request), also reporting where the time went.
    ///
    /// # Errors
    /// As for [`request`](Self::request).
    pub fn request_timed(&self, timeout: Duration) -> Result<(Vec<u8>, StateTiming), StateError> {
        self.capture(timeout, false).map(|(delta, timing, _)| (delta, timing))
    }

    /// [`request_timed`](Self::request_timed), also reading the user's patch work from the same
    /// captured state: the same pause of the worker and the same [`StateError::Busy`] rule. The
    /// patch part is read on the helper thread after the delta, from the payload and the cached
    /// base (whose slots it compares), within `timeout`. It is `None` when the running OS is not
    /// the V-Synth OS or its patch layout is not recognised.
    ///
    /// # Errors
    /// As for [`request`](Self::request).
    pub fn request_work(&self, timeout: Duration) -> Result<(Vec<u8>, StateTiming, Option<PatchPart>), StateError> {
        self.capture(timeout, true)
    }

    /// A capture and its delta, and with `work` its [`PatchPart`].
    fn capture(&self, timeout: Duration, work: bool) -> Result<(Vec<u8>, StateTiming, Option<PatchPart>), StateError> {
        let deadline = std::time::Instant::now() + timeout;
        let (reply, captured) = mpsc::channel();
        let buffer = spare_lock(&self.shared.state_buffer).take().unwrap_or_default();
        let sent = std::time::Instant::now();
        self.tx.send(StateRequest { reply, buffer, until: deadline }).map_err(|_| "the engine has stopped".to_string())?;
        let reply = captured.recv_timeout(timeout).map_err(|e| match e {
            mpsc::RecvTimeoutError::Timeout => "the engine did not pause in time".to_string(),
            mpsc::RecvTimeoutError::Disconnected => "the engine stopped".to_string(),
        })?;
        let captured = match reply {
            Reply::Captured(captured) => captured,
            // The buffer goes back for the next request, as after a capture; of it and one kept
            // meanwhile the larger stays, the other is freed here, off the worker.
            Reply::Busy(buffer) => {
                drop(keep_larger(&self.shared.state_buffer, buffer));
                return Err(StateError::Busy);
            }
            Reply::Yielded(buffer) => {
                drop(keep_larger(&self.shared.state_buffer, buffer));
                return Err(StateError::Yielded);
            }
            Reply::Behind(buffer) => {
                drop(keep_larger(&self.shared.state_buffer, buffer));
                return Err(StateError::Behind);
            }
        };
        // The card's file gets the changes made before the capture; a write error is the card's
        // status to report, not a reason to lose the state.
        let mut captured = captured;
        if let Some(flushed) = captured.card_flushed.take() {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            let _ = flushed.recv_timeout(remaining);
        }
        let wait = sent.elapsed();
        let encode = captured.encode;
        let payload_bytes = captured.payload.len();

        // The base (kept after its first read), the page comparison and the compression run off the
        // worker, on a utility-class thread so they never compete with the audio threads. This call
        // waits for them only as long as the remaining time allows.
        let (done, result) = mpsc::channel();
        let shared = Arc::clone(&self.shared);
        self.shared.delta_threads.spawn(move || {
            let _utility = crate::qos::set_utility();
            let started = std::time::Instant::now();
            let Captured { payload, package, snap, .. } = captured;
            let outcome = base_with_crc(&snap).map_err(|e| format!("reading the cached boot snapshot: {e}")).map(|(base, crc)| {
                let delta = delta::encode_delta_with_base_crc(&base, crc, &payload, &package);
                let delta_time = started.elapsed();
                let part = work.then(|| PatchPart::from_payloads(&payload, &base)).flatten();
                (delta, delta_time, part, started.elapsed() - delta_time)
            });
            // The payload buffer goes back for the next request, whatever the outcome (the larger
            // of it and one kept meanwhile).
            drop(keep_larger(&shared.state_buffer, payload));
            let _gone = done.send(outcome);
        })?;
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        let (delta, delta_time, part, work_time) =
            result.recv_timeout(remaining).map_err(|_| "computing the state delta took too long".to_string())??;
        let timing =
            StateTiming { encode, wait, delta: delta_time, payload_bytes, delta_bytes: delta.len(), work: work_time };
        Ok((delta, timing, part))
    }
}

/// Rebuild the machine a delta describes on the cached boot snapshot `snap` (which must exist).
///
/// # Errors
/// Returns the reason the delta cannot be used: it is for another package or another emulator
/// snapshot version, the snapshot is unreadable or is not the base the delta was made against, or
/// the delta is damaged.
pub(crate) fn restore(delta_bytes: &[u8], package: &str, snap: &Path) -> Result<Machine, String> {
    let info = delta::inspect(delta_bytes).map_err(|e| format!("saved state: {e}"))?;
    if info.package != package {
        return Err("the saved state is for a different package".into());
    }
    if info.snapshot_version != machine::SNAPSHOT_VERSION {
        return Err(format!(
            "the saved state is for emulator snapshot version {}, this build uses {}",
            info.snapshot_version,
            machine::SNAPSHOT_VERSION
        ));
    }
    let base = base_payload(snap).map_err(|e| format!("reading the cached boot snapshot: {e}"))?;
    Machine::from_delta(&base, delta_bytes, package).map_err(|e| match e {
        DeltaError::BaseMismatch => "the saved state was made against a different boot snapshot".to_string(),
        other => format!("saved state: {other}"),
    })
}

/// Set a machine rebuilt from a saved state up for running: the settings the state does not keep
/// (idle skipping, the JIT, the DSP path and its capture). Unlike the boot's preparation this does
/// not set up the audio interrupt again: the saved state already holds that source, and setting it
/// up again would restart its schedule and so change what follows.
pub(crate) fn resume(m: &mut Machine, opts: &Options) -> Result<(), String> {
    m.idle_skip = opts.idle_skip;
    m.idle_profile = false;
    if opts.jit && m.jit_stats().is_none() {
        m.enable_jit()?;
    }
    if opts.jit {
        m.set_jit_async(opts.jit_async)?;
        m.set_block_timing(opts.jit_block_timing);
    }
    m.board.dsp_enabled = true;
    m.board.dsp.set_engine(opts.dsp_engine);
    m.board.dsp.set_capture_limit(usize::MAX);
    Ok(())
}

/// Release the notes a restored machine may still hold: all-notes-off on every channel. The saved
/// state keeps its voices as they were, so a note held at save time must not hang after the
/// restore, because the key-up that would end it was never heard by this machine.
pub(crate) fn release_held_notes(m: &mut Machine) {
    for channel in 0..16u8 {
        // Controller 123 is All Notes Off, on the MIDI port the worker feeds (serial port 1).
        m.board.soc.serial_rx_push(1, &[0xB0 | channel, 123, 0]);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Instant;

    use super::*;

    /// A delta still computing when the engine stops is waited for, and no delta thread starts
    /// after the stop: none can run on after the library that holds its code is unloaded.
    #[test]
    fn delta_threads_are_joined_and_refused_after_the_stop() {
        let threads = DeltaThreads::default();
        let finished = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&finished);
        threads
            .spawn(move || {
                std::thread::sleep(Duration::from_millis(200));
                flag.store(true, Ordering::SeqCst);
            })
            .expect("start a delta thread");
        assert_eq!(threads.pending(), 1);
        let started = Instant::now();
        threads.close_and_join();
        assert!(finished.load(Ordering::SeqCst), "the stop returned while the delta was computing");
        assert!(started.elapsed() >= Duration::from_millis(150));
        assert_eq!(threads.pending(), 0);
        assert!(threads.spawn(|| {}).is_err(), "a delta thread started after the stop");
    }

    /// While a flow runs the worker answers at once with `Busy` and captures nothing; the
    /// requester gets `StateError::Busy` (not a failure) and the payload buffer is kept for the
    /// next request. Once the flow has ended the same requester is served a capture again.
    #[test]
    fn a_request_during_a_flow_is_answered_busy_and_keeps_the_buffer() {
        let (tx, rx) = mpsc::channel();
        let shared = Arc::new(Shared::new(0, 4096));
        *spare_lock(&shared.state_buffer) = Some(Vec::with_capacity(1234));
        let requester = StateRequester::new(tx, Arc::clone(&shared));
        let flow_busy = Arc::new(AtomicBool::new(true));
        let stop = Arc::new(AtomicBool::new(false));
        let worker = {
            let (flow_busy, stop) = (Arc::clone(&flow_busy), Arc::clone(&stop));
            std::thread::spawn(move || {
                let mut m = Machine::new(vec![0; 0x20000], machine::Model::VSynthXt, None);
                let mut card = CardSlot::new(None);
                let (spare, threads, parked) = (Mutex::new(None), DeltaThreads::default(), Mutex::new(Vec::new()));
                let queue = StateQueue { rx: &rx, package: "pkg".into(), snap: PathBuf::from("/nonexistent/base.snap"), spare: &spare, threads: &threads, parked: &parked };
                let mut captures = Captures::default();
                while !stop.load(Ordering::SeqCst) {
                    let busy = flow_busy.load(Ordering::SeqCst);
                    serve(&mut m, &queue, &mut card, busy, &mut captures, &mut |_| true, &mut |_| None);
                    std::thread::sleep(Duration::from_millis(1));
                }
            })
        };
        let started = Instant::now();
        assert_eq!(requester.request(Duration::from_secs(5)), Err(StateError::Busy));
        assert_eq!(requester.request_work(Duration::from_secs(5)), Err(StateError::Busy), "the work part obeys the same rule");
        assert!(started.elapsed() < Duration::from_secs(2), "a busy answer does not wait");
        assert_eq!(spare_lock(&shared.state_buffer).as_ref().map(Vec::capacity), Some(1234), "the buffer is kept");
        // After the flow: a real capture. Its delta fails here (no snapshot file), as a failure.
        flow_busy.store(false, Ordering::SeqCst);
        // A serve pass that read the flag just before it was cleared may still answer busy.
        let mut after = requester.request(Duration::from_secs(5));
        while after == Err(StateError::Busy) && started.elapsed() < Duration::from_secs(5) {
            after = requester.request(Duration::from_secs(5));
        }
        assert!(matches!(after, Err(StateError::Failed(ref why)) if why.contains("cached boot snapshot")), "{after:?}");
        stop.store(true, Ordering::SeqCst);
        worker.join().expect("worker");
    }

    /// A worker serving requests on a ROM-free machine: `input` says a message for the synth waits,
    /// `ready` that the worker is ahead. Returns the requester, the stop flag and the thread.
    fn serving(
        input: Arc<AtomicBool>,
        ready: Arc<AtomicBool>,
    ) -> (StateRequester, Arc<AtomicBool>, Arc<AtomicBool>, std::thread::JoinHandle<()>) {
        let (tx, rx) = mpsc::channel();
        let shared = Arc::new(Shared::new(0, 4096));
        let requester = StateRequester::new(tx, shared);
        let stop = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        let worker = {
            let (stop, paused) = (Arc::clone(&stop), Arc::clone(&paused));
            std::thread::spawn(move || {
                let mut m = Machine::new(vec![0; 0x20000], machine::Model::VSynthXt, None);
                let before = m.payload();
                let mut card = CardSlot::new(None);
                let (spare, threads, parked) = (Mutex::new(None), DeltaThreads::default(), Mutex::new(Vec::new()));
                let queue = StateQueue { rx: &rx, package: "pkg".into(), snap: PathBuf::from("/nonexistent/base.snap"), spare: &spare, threads: &threads, parked: &parked };
                let mut captures = Captures::default();
                while !stop.load(Ordering::SeqCst) {
                    let mut waiting = |_| input.load(Ordering::SeqCst).then_some(GiveWay::Music);
                    let mut ahead = |_| ready.load(Ordering::SeqCst);
                    serve(&mut m, &queue, &mut card, false, &mut captures, &mut ahead, &mut waiting);
                    if captures.take_paused() {
                        paused.store(true, Ordering::SeqCst);
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                assert_eq!(m.payload(), before, "no capture changed the machine");
            })
        };
        (requester, stop, paused, worker)
    }

    /// A capture gives way to a message for the synth: the requester gets `Yielded` (no
    /// failure), the machine is untouched, and without one the capture is taken. A capture given
    /// way before its pause began says no pause; one that began says so (for the fill).
    #[test]
    fn a_capture_gives_way_to_a_message_for_the_synth() {
        let input = Arc::new(AtomicBool::new(true));
        let (requester, stop, paused, worker) = serving(Arc::clone(&input), Arc::new(AtomicBool::new(true)));
        assert_eq!(requester.request_work(Duration::from_secs(5)), Err(StateError::Yielded));
        // The worker notes a pause after it answered: give it a moment.
        std::thread::sleep(Duration::from_millis(50));
        assert!(!paused.load(Ordering::SeqCst), "given way before it paused");
        input.store(false, Ordering::SeqCst);
        let taken = requester.request_work(Duration::from_secs(5));
        // Captured; its delta fails here only for want of a snapshot file.
        assert!(matches!(taken, Err(StateError::Failed(ref why)) if why.contains("cached boot snapshot")), "{taken:?}");
        std::thread::sleep(Duration::from_millis(50));
        assert!(paused.load(Ordering::SeqCst), "a capture pauses");
        stop.store(true, Ordering::SeqCst);
        worker.join().expect("worker");
    }

    /// Every capture waits until the worker is ahead: captured once it is, answered `Behind` (not
    /// `Yielded`: the plugin waits longer before it asks again) when it is not within
    /// `PREBUFFER_WAIT`, and without a pause meanwhile.
    #[test]
    fn every_capture_waits_until_it_is_ahead() {
        let ready = Arc::new(AtomicBool::new(false));
        let (requester, stop, paused, worker) = serving(Arc::new(AtomicBool::new(false)), Arc::clone(&ready));
        let started = Instant::now();
        assert_eq!(requester.request_work(Duration::from_secs(5)), Err(StateError::Behind));
        let waited = started.elapsed();
        assert!(waited >= PREBUFFER_WAIT && waited < PREBUFFER_WAIT * 2, "waited {waited:?}");
        std::thread::sleep(Duration::from_millis(50));
        assert!(!paused.load(Ordering::SeqCst), "no pause before it is ahead");
        let up = {
            let ready = Arc::clone(&ready);
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(200));
                ready.store(true, Ordering::SeqCst);
            })
        };
        let started = Instant::now();
        let taken = requester.request_work(Duration::from_secs(5));
        assert!(matches!(taken, Err(StateError::Failed(ref why)) if why.contains("cached boot snapshot")), "{taken:?}");
        assert!(started.elapsed() >= Duration::from_millis(150), "it waited until ahead");
        up.join().expect("ready");
        stop.store(true, Ordering::SeqCst);
        worker.join().expect("worker");
    }

    /// One request (with a buffer of 4321 bytes' room) served on this thread with `give_way`,
    /// ahead. Returns the reply (none when the request was dropped) and the spare buffer after it.
    fn serve_one(
        until: Instant,
        captures: &mut Captures,
        give_way: &mut dyn FnMut(bool) -> Option<GiveWay>,
    ) -> (Option<Reply>, Option<Vec<u8>>) {
        let (tx, rx) = mpsc::channel();
        let mut m = Machine::new(vec![0; 0x20000], machine::Model::VSynthXt, None);
        let mut card = CardSlot::new(None);
        let (spare, threads, parked) = (Mutex::new(None), DeltaThreads::default(), Mutex::new(Vec::new()));
        let queue = StateQueue { rx: &rx, package: "pkg".into(), snap: PathBuf::from("/nonexistent/base.snap"), spare: &spare, threads: &threads, parked: &parked };
        let (reply, answer) = mpsc::channel();
        tx.send(StateRequest { reply, buffer: Vec::with_capacity(4321), until }).expect("queued");
        serve(&mut m, &queue, &mut card, false, captures, &mut |_| true, give_way);
        (answer.try_recv().ok(), spare.into_inner().unwrap_or_else(PoisonError::into_inner))
    }

    /// The audio queued running low during the encode makes the capture give way before the host
    /// runs out: `Behind`, a pause noted (for the fill), and the next capture expected to take
    /// longer than this one was. Low before it starts: `Behind` without a pause.
    #[test]
    fn a_capture_gives_way_before_the_audio_runs_out() {
        let mut captures = Captures::default();
        let soon = Instant::now() + Duration::from_secs(5);
        let mut looks = 0;
        let (reply, _) = serve_one(soon, &mut captures, &mut |_| {
            looks += 1;
            (looks >= 3).then_some(GiveWay::Behind)
        });
        assert!(looks >= 3, "looked between pieces ({looks})");
        assert!(matches!(reply, Some(Reply::Behind(_))), "gave way");
        assert!(captures.take_paused(), "it had paused");
        assert_eq!(captures.expected_pause(), FIRST_PAUSE, "gave way within the expected pause: nothing measured");
        let (reply, _) = serve_one(soon, &mut captures, &mut |_| Some(GiveWay::Behind));
        assert!(matches!(reply, Some(Reply::Behind(_))));
        assert!(!captures.take_paused(), "low before it began: no pause");
    }

    /// A capture that gave way after running longer than its expected pause measured a longer one:
    /// the next is expected longer.
    #[test]
    fn a_capture_past_its_expected_pause_expects_the_next_longer() {
        let mut captures = Captures::default();
        captures.note_pause(Duration::from_micros(1));
        let soon = Instant::now() + Duration::from_secs(5);
        let mut looks = 0;
        let (reply, _) = serve_one(soon, &mut captures, &mut |_| {
            looks += 1;
            if looks == 3 {
                std::thread::sleep(Duration::from_millis(2));
            }
            (looks >= 3).then_some(GiveWay::Behind)
        });
        assert!(matches!(reply, Some(Reply::Behind(_))));
        assert!(captures.expected_pause() >= Duration::from_millis(2), "{:?}", captures.expected_pause());
    }

    /// A request whose caller has stopped waiting is dropped unanswered: no pause for nobody, and
    /// its buffer is kept for the next capture.
    #[test]
    fn a_request_nobody_waits_for_is_dropped() {
        let mut captures = Captures::default();
        let gone = Instant::now().checked_sub(Duration::from_millis(1)).expect("an instant");
        let (reply, spare) = serve_one(gone, &mut captures, &mut |_| None);
        assert!(reply.is_none(), "no answer");
        assert!(!captures.take_paused(), "no pause");
        assert_eq!(spare.map(|b| b.capacity()), Some(4321), "its buffer is kept");
    }

    /// A reply whose caller has gone (it stopped listening before its deadline) gives its buffer
    /// back as the spare; of two buffers the larger is kept, and the other is freed off the worker.
    #[test]
    fn a_buffer_nobody_takes_back_is_kept_and_the_larger_one_wins() {
        let (tx, rx) = mpsc::channel();
        let mut m = Machine::new(vec![0; 0x20000], machine::Model::VSynthXt, None);
        let mut card = CardSlot::new(None);
        let (spare, threads, parked) = (Mutex::new(None), DeltaThreads::default(), Mutex::new(Vec::new()));
        let queue = StateQueue { rx: &rx, package: "pkg".into(), snap: PathBuf::from("/nonexistent/base.snap"), spare: &spare, threads: &threads, parked: &parked };
        let (reply, gone) = mpsc::channel();
        drop(gone);
        let until = Instant::now() + Duration::from_secs(5);
        tx.send(StateRequest { reply, buffer: Vec::with_capacity(4321), until }).expect("queued");
        // A flow runs: answered busy at once, to nobody.
        serve(&mut m, &queue, &mut card, true, &mut Captures::default(), &mut |_| true, &mut |_| None);
        let kept = || spare_lock(&spare).as_ref().map(Vec::capacity);
        assert_eq!(kept(), Some(4321), "the busy answer's buffer is kept");
        keep_spare(&queue, Vec::with_capacity(100));
        assert_eq!(kept(), Some(4321), "a smaller one is not");
        keep_spare(&queue, Vec::with_capacity(9999));
        assert_eq!(kept(), Some(9999), "a larger one is");
        threads.close_and_join();
        // With no thread to free the loser on, it waits with the engine, not freed here.
        keep_spare(&queue, Vec::with_capacity(12_345));
        assert_eq!(kept(), Some(12_345));
        assert_eq!(parked.lock().expect("parked").iter().map(Vec::capacity).collect::<Vec<_>>(), [9999], "parked, not freed");
    }

    /// The requester gives a buffer back without dropping a larger one kept meanwhile.
    #[test]
    fn a_buffer_given_back_keeps_the_larger_spare() {
        let spare = Mutex::new(Some(Vec::with_capacity(9999)));
        let loser = keep_larger(&spare, Vec::with_capacity(100));
        assert_eq!(loser.map(|b| b.capacity()), Some(100), "the smaller one goes");
        assert_eq!(spare_lock(&spare).as_ref().map(Vec::capacity), Some(9999));
        let empty = Mutex::new(None);
        assert!(keep_larger(&empty, Vec::with_capacity(5)).is_none(), "kept, nothing to free");
    }

    /// A capture whose request came with a smaller buffer than the spare encodes into the spare
    /// (no growing a few hundred MB on the worker); the smaller one is kept instead.
    #[test]
    fn a_capture_takes_the_larger_spare() {
        let (tx, rx) = mpsc::channel();
        let mut m = Machine::new(vec![0; 0x20000], machine::Model::VSynthXt, None);
        let mut card = CardSlot::new(None);
        let len = m.payload_len();
        let (spare, threads, parked) = (Mutex::new(Some(Vec::with_capacity(len + 4096))), DeltaThreads::default(), Mutex::new(Vec::new()));
        let queue = StateQueue { rx: &rx, package: "pkg".into(), snap: PathBuf::from("/nonexistent/base.snap"), spare: &spare, threads: &threads, parked: &parked };
        let (reply, answer) = mpsc::channel();
        tx.send(StateRequest { reply, buffer: Vec::new(), until: Instant::now() + Duration::from_secs(5) }).expect("queued");
        serve(&mut m, &queue, &mut card, false, &mut Captures::default(), &mut |_| true, &mut |_| None);
        let Ok(Reply::Captured(state)) = answer.try_recv() else { panic!("captured") };
        assert_eq!(state.payload.capacity(), len + 4096, "encoded into the spare, not grown");
        assert_eq!(spare_lock(&spare).as_ref().map(Vec::capacity), Some(0), "the request's buffer is kept");
    }

    /// Whether the worker is ahead is asked for each request: one that came after a capture (which
    /// emptied some of the queue) waits instead of pausing again on the answer the first one got.
    #[test]
    fn each_request_asks_whether_the_worker_is_ahead() {
        let (tx, rx) = mpsc::channel();
        let mut m = Machine::new(vec![0; 0x20000], machine::Model::VSynthXt, None);
        let mut card = CardSlot::new(None);
        let (spare, threads, parked) = (Mutex::new(None), DeltaThreads::default(), Mutex::new(Vec::new()));
        let queue = StateQueue { rx: &rx, package: "pkg".into(), snap: PathBuf::from("/nonexistent/base.snap"), spare: &spare, threads: &threads, parked: &parked };
        let until = Instant::now() + Duration::from_secs(5);
        let (first, first_answer) = mpsc::channel();
        let (second, second_answer) = mpsc::channel();
        tx.send(StateRequest { reply: first, buffer: Vec::new(), until }).expect("queued");
        tx.send(StateRequest { reply: second, buffer: Vec::new(), until }).expect("queued");
        let mut asked = 0;
        let mut ahead = |_| {
            asked += 1;
            asked == 1
        };
        let mut captures = Captures::default();
        serve(&mut m, &queue, &mut card, false, &mut captures, &mut ahead, &mut |_| None);
        assert!(matches!(first_answer.try_recv(), Ok(Reply::Captured(_))), "the first is captured");
        assert!(second_answer.try_recv().is_err(), "the second is not answered yet");
        assert!(captures.is_waiting(), "it waits until the worker is ahead again");
    }

    /// A long run of captures that gave way (the machine much slower than the cover) neither
    /// overflows nor grows the expected pause past `MAX_PAUSE`, however long or short each one ran.
    #[test]
    fn captures_behind_again_and_again_keep_the_expected_pause_bounded() {
        let mut captures = Captures::default();
        captures.note_pause(Duration::from_millis(20));
        captures.last_len = 300 << 20;
        for n in 0..200 {
            let (so_far, encoded) = match n % 3 {
                0 => (Duration::from_millis(30), 1),
                1 => (Duration::from_secs(3600), 0),
                _ => (Duration::from_millis(5), 2 << 20),
            };
            captures.note_behind(so_far, encoded);
            assert!(captures.expected_pause() <= MAX_PAUSE, "{n}: {:?}", captures.expected_pause());
        }
        assert_eq!(captures.expected_pause(), MAX_PAUSE);
    }

    /// The next pause is expected to take as long as the longest of the last few, `FIRST_PAUSE`
    /// before any; an old long one is forgotten after `PAUSES_KEPT` more.
    #[test]
    fn the_expected_pause_is_the_longest_recent_one() {
        let mut captures = Captures::default();
        assert_eq!(captures.expected_pause(), FIRST_PAUSE);
        captures.note_pause(Duration::from_millis(40));
        captures.note_pause(Duration::from_millis(20));
        assert_eq!(captures.expected_pause(), Duration::from_millis(40));
        for _ in 0..PAUSES_KEPT {
            captures.note_pause(Duration::from_millis(25));
        }
        assert_eq!(captures.expected_pause(), Duration::from_millis(25));
    }

    /// An `xt_ram` the V-Synth OS checks accept: every descriptor a plain 7-bit field, Patch
    /// Name's first two the OS's own (its signature), and patch 17 (bank 0, program 17) selected.
    fn os_ram() -> Vec<u8> {
        const DESC_TABLE: usize = 0x017A_167C;
        const SETUP: usize = 0x0197_9CD0;
        let mut ram = vec![0u8; synth_state::EDIT_BUFFER + BODY_LEN];
        for pid in 0..0x0300 {
            let boff = if pid < 3 { pid as u8 } else { 0 };
            let at = DESC_TABLE + pid * 12;
            ram[at..at + 12].copy_from_slice(&[boff, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0x7F, 0]);
        }
        let name0 = DESC_TABLE + 0x0103 * 12;
        ram[name0..name0 + 12].copy_from_slice(&[0x01, 0x00, 0x07, 0x00, 0x00, 0x00, 0x20, 0x00, 0x20, 0x00, 0x7F, 0x00]);
        ram[name0 + 12..name0 + 24].copy_from_slice(&[0x01, 0x00, 0x07, 0x07, 0x00, 0x00, 0x20, 0x00, 0x20, 0x00, 0x7F, 0x00]);
        ram[SETUP + 2] = 17 << 1;
        ram
    }

    /// The patch part: the selected patch, the slots that differ from the base, the edit buffer and
    /// its mark; saved only with no edit, no written slot and no unsaved sample; none off the OS.
    #[test]
    fn the_patch_part_reads_the_work_and_whether_it_is_saved() {
        let base = os_ram();
        assert!(synth_state::is_vsynth_os_in(&base));
        let mut ram = base.clone();
        let part = PatchPart::read(&ram, &[], &base).expect("the OS runs");
        assert_eq!((part.current_patch, part.edited, part.project_saved), (17, false, true));
        assert!(part.slots.is_empty() && part.samples.is_empty());

        let body = [0x42u8; BODY_LEN];
        assert!(synth_state::write_user_slot(&mut ram, 17, &body));
        let part = PatchPart::read(&ram, &[], &base).expect("the OS runs");
        assert_eq!(part.slots, vec![(17, body)]);
        assert!(!part.project_saved, "a slot written since the boot may be unsaved");

        let mut edited = base.clone();
        edited[synth_state::EDIT_BUFFER] = 1;
        let part = PatchPart::read(&edited, &[], &base).expect("the OS runs");
        assert!(part.edited && !part.project_saved);
        assert_eq!(part.edit_buffer, synth_state::edit_buffer(&edited).expect("edit buffer"));

        // A sample record as the OS keeps it (see `synth_state::user_samples`), marked edited.
        let mut sdram = vec![0u8; 4096];
        sdram[0x100..0x104].copy_from_slice(&3224u32.to_le_bytes());
        for o in [0x08, 0x10, 0x18, 0x24] {
            sdram[0x100 + o..0x104 + o].copy_from_slice(&0x8E90_F000u32.to_le_bytes());
        }
        sdram[0x130..0x134].copy_from_slice(&1u32.to_le_bytes());
        sdram[0x134..0x139].copy_from_slice(b"SawA\0");
        let part = PatchPart::read(&base, &sdram, &base).expect("the OS runs");
        assert_eq!(part.samples.iter().map(|s| (s.number, s.edited)).collect::<Vec<_>>(), [(225, true)]);
        assert!(!part.project_saved, "an unsaved sample");
        sdram[0x130] = 0;
        assert!(PatchPart::read(&base, &sdram, &base).expect("the OS runs").project_saved, "a saved sample");

        let other = vec![0u8; base.len()];
        assert_eq!(PatchPart::read(&other, &[], &base), None, "another OS");
        assert_eq!(PatchPart::read(&base, &[], &other), None, "a base of another OS");
    }

    /// Finished delta threads are joined by the next request, so a long-running engine keeps no
    /// list of dead threads.
    #[test]
    fn finished_delta_threads_are_reaped() {
        let threads = DeltaThreads::default();
        for _ in 0..3 {
            threads.spawn(|| {}).expect("start a delta thread");
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(threads.pending(), 1, "only the newest thread is still listed");
        threads.close_and_join();
    }
}
