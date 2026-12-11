//! The emulator's saved state, kept in the host's project file.
//!
//! The state is a delta against the cached boot snapshot (see `vxt_engine::StateRequester`). It is
//! stored as base64 text in the `machine-state` persisted field, because the host's JSON would
//! otherwise write each byte as a number.
//!
//! - Host save never waits. The field returns the newest delta the plugin already holds, encoded
//!   once when it was taken, or an empty string before the first one. It never asks the engine for
//!   anything, so a save made while the host holds its audio lock cannot stall on the engine.
//! - Refreshes (captures) are taken in the background, by one thread at utility priority, and only
//!   for a change: the change log ([`Change`]) records what kinds of change came since the newest
//!   delta (a program change, an edit, a controller, `SysEx`, a disk operation). Playing notes is
//!   no change, so with nothing changed nothing is captured, however long the synth plays. A
//!   capture is due once the last change is [`SETTLE`] old and the synth is not playing
//!   ([`SavedState::is_playing`]): a capture pauses the engine for 13–77 ms, which a small buffer
//!   cannot cover while it sounds, so playback always wins. A state changed while the synth plays
//!   is captured once it stops. A held note or a playing transport counts only while the host
//!   processes ([`PROCESS_GONE`]), and a reset, a deactivation or a new engine port forgets them,
//!   so a lost note-off never holds captures back for good. Closing the editor takes one more, if
//!   changed and not playing; deactivating the plugin takes one, if changed, on a helper thread. A
//!   capture begun before the last change settled leaves it logged for the next one.
//! - No state is taken while a flow drives the OS through its Disk screens: the engine answers
//!   busy (`vxt_engine::StateError::Busy`), because a state saved there restores on a Disk screen
//!   where the OS keeps its sound off. The last delta stays the saved one, the state stays dirty,
//!   and the refresh is tried again every [`BUSY_RETRY`] until the flow has ended.
//! - Host load: the stored delta is kept and given to the engine at its next start. It is applied
//!   only if it was made for the same package and emulator version; otherwise the engine boots as
//!   it would without one, rebuilds the user's work from the work copy (see `work_copy`), and the
//!   editor says why. Until that rebuild is decided no delta is kept (`Hub::keep_capture`): the
//!   fresh boot's would restore at the next start and the work would never be rebuilt. A load
//!   empties the change log (those were the replaced machine's changes). A load of no delta is
//!   the factory state: the engine starts again from a fresh boot unless it runs one, untouched
//!   (`Hub::load_factory_state`).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use nih_plug::params::persist::PersistentField;
use nih_plug::prelude::nih_error;
use vxt_engine::{CardMode, StateError, StateTiming, usage};

use crate::hub::Hub;

/// How long a refresh may wait for the engine to pause and encode its state. Refreshes run off the
/// host's callbacks, so this bounds how long the refresher waits, not how long a save waits.
pub const REFRESH_TIMEOUT: Duration = Duration::from_millis(1500);
/// A change is captured once no other has come for this long. A panel drag, a run of `SysEx` or a
/// browse through patches moves it on with each step, so one capture follows the edit instead of
/// one per step; short enough that a save made a moment after the edit finds it.
pub const SETTLE: Duration = Duration::from_secs(1);
/// After any note-on (any channel), the synth counts as playing this long, even when no note is
/// held: a player or a sequencer pauses between notes, and a capture in the gap would land on the
/// next one. Two seconds is a bar at 120 bpm.
pub const NOTE_QUIET: Duration = Duration::from_secs(2);
/// The output counts as sounding until it has been below [`SOUND_FLOOR`] this long: a release or
/// an effect tail that dies away is still sound, and a capture that pauses the engine would cut it.
pub const SOUND_QUIET: Duration = Duration::from_millis(300);
/// A block sounds when its swing reaches this (either channel, before the output gain): -80 dBFS,
/// well under anything audible. The swing is the distance from the output's running DC level
/// ([`OutputLevel`]), not from zero: a silent engine still puts out a small DC offset, up to about
/// -70 dBFS on some patches, and that offset is no sound.
pub const SOUND_FLOOR: f32 = 1e-4;
/// The time constant of the running DC level the swing is measured from: long against the
/// period of any note (a 20 Hz tone moves it by under 2 %), short enough that the offset's step
/// at a patch change is under the floor again within about half a second.
pub const DC_TIME: Duration = Duration::from_millis(500);
/// When no audio block has come for this long, the host has stopped processing (a muted or
/// suspended track, a bypass) without a reset or a deactivation: the transport and held notes the
/// last block left say nothing any more. Blocks come every few to some tens of milliseconds while
/// it processes; a realtime host that stalls for longer than this has bigger problems, and a stall
/// any shorter keeps the guards. Offline rendering never times them out (see
/// [`SavedState::set_offline`]).
pub const PROCESS_GONE: Duration = Duration::from_secs(5);
/// After a refresh failed (the engine did not answer in time), the next is asked this long after:
/// a stalled engine is not asked again every tick.
pub const FAILED_RETRY: Duration = Duration::from_secs(30);
/// After the engine answered busy (a flow runs through the OS's Disk screens), the refresh is
/// tried again after this long.
pub const BUSY_RETRY: Duration = Duration::from_secs(2);

/// The clock the saved state's times are kept on: nanoseconds from this instant, so they fit the
/// atomics the audio thread writes. Started by `Hub::new`.
static EPOCH: OnceLock<Instant> = OnceLock::new();

pub(crate) fn epoch() -> Instant {
    *EPOCH.get_or_init(Instant::now)
}

/// Nanoseconds from the epoch, saturating at zero (and at `u64::MAX`).
fn ns_since_epoch(at: Instant) -> u64 {
    u64::try_from(at.saturating_duration_since(epoch()).as_nanos()).unwrap_or(u64::MAX)
}

/// Wall-clock seconds, for the log.
fn wall_secs() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}
/// How often the background refresher looks at the clock.
const REFRESHER_TICK: Duration = Duration::from_millis(500);

/// The persisted `machine-state` field: base64 text of the newest delta.
pub struct MachineState {
    hub: Arc<Hub>,
}

impl MachineState {
    #[must_use]
    pub fn new(hub: Arc<Hub>) -> Self {
        Self { hub }
    }
}

impl PersistentField<'_, String> for MachineState {
    fn set(&self, text: String) {
        let decoded = decode_base64(&text);
        // The state the running engine was started from, set again (some hosts set it twice when
        // a project opens; an undo, an A/B compare): the engine keeps running as it is, so its
        // work copy, the rebuild and the pin stay as they are, and the `work-copy` set that
        // follows is passed over.
        // An empty state again while the empty load before it rebuilds its copy is the same too.
        let same = decoded
            .as_ref()
            .is_ok_and(|delta| self.hub.runs_state(delta) || delta.is_empty() && self.hub.rebuilds_empty_load());
        self.hub.work.note_same_load(same);
        if same {
            if let Ok(delta) = &decoded
                && !delta.is_empty()
            {
                self.hub.offer_restore(delta);
            }
            return;
        }
        self.hub.work.note_load_empty(decoded.as_ref().is_ok_and(Vec::is_empty));
        // The engine start this load brings is the one that may rebuild the work. Noted before
        // the clear: from here until that start moves the generation, no capture is kept (see
        // `Hub::keep_capture`), also one that reads the epoch after the clear and captures the
        // engine this load replaces, which would write its work as this project's copy.
        self.hub.note_host_load();
        // The changes logged so far were the replaced machine's: none of them is captured now.
        // Whether any was made since the running engine started says if it is still as it booted
        // (a capture empties the log, not this).
        let untouched = !self.hub.saved.engine_changed();
        self.hub.saved.clear_changes_for_load();
        // A loaded state replaces the instance's work too. The `work-copy` field sorts after this
        // one, so the project's copy, if it has one, is set next; a project saved before that
        // field existed has none, and must not keep this instance's.
        self.hub.clear_work_copy();
        #[cfg(test)]
        self.hub.run_point("host load cleared");
        match decoded {
            // No delta: the factory state, on the card restored just before (see
            // `Hub::load_factory_state`).
            Ok(delta) if delta.is_empty() => self.hub.load_factory_state(untouched),
            Ok(delta) => {
                // Until the `work-copy` set that follows brings the project's copy.
                self.hub.work.note_copy_missing(true);
                self.hub.offer_restore(&delta);
            }
            Err(e) => nih_error!("VXT Emulator: the saved state is not valid base64: {e}"),
        }
        self.hub.host_load_set();
    }

    fn map<F, R>(&self, f: F) -> R
    where
        F: Fn(&String) -> R,
    {
        // Never waits: see the module docs.
        let text = self.hub.saved_state_text();
        f(&text)
    }
}

/// The persisted `card` field: the V-Card's name (`vsynth`, `vc1` or `vc2`). Setting it tells the hub
/// which card to run, before the `machine-state` field is set (the host restores fields in key
/// order), so a restore is applied to the card it was saved with. See [`Hub::prefer_card`].
pub struct CardField {
    text: Mutex<String>,
    hub: Arc<Hub>,
}

impl CardField {
    #[must_use]
    pub fn new(hub: Arc<Hub>) -> Self {
        Self { text: Mutex::new(String::new()), hub }
    }

    /// The stored name, locked for reading or writing (the editor's V-Card selector writes it).
    pub fn lock(&self) -> std::sync::LockResult<MutexGuard<'_, String>> {
        self.text.lock()
    }
}

impl PersistentField<'_, String> for CardField {
    fn set(&self, text: String) {
        if let Some(card) = CardMode::from_name(&text) {
            self.hub.prefer_card(card);
        }
        *SavedState::lock(&self.text) = text;
    }

    fn map<F, R>(&self, f: F) -> R
    where
        F: Fn(&String) -> R,
    {
        let text = SavedState::lock(&self.text);
        f(&text)
    }
}

/// The persisted `card-file` field: the path of the PC card image file in the slot (empty for
/// none). It sorts before `machine-state`, so the host restores it first and the engine started
/// for the restore inserts the card again (see [`Hub::prefer_pc_card`]). States saved before the
/// field existed lack it and restore with an empty slot.
pub struct PcCardField {
    hub: Arc<Hub>,
}

impl PcCardField {
    #[must_use]
    pub fn new(hub: Arc<Hub>) -> Self {
        Self { hub }
    }
}

impl PersistentField<'_, String> for PcCardField {
    fn set(&self, text: String) {
        let path = (!text.is_empty()).then(|| std::path::PathBuf::from(text));
        self.hub.prefer_pc_card(path);
    }

    fn map<F, R>(&self, f: F) -> R
    where
        F: Fn(&String) -> R,
    {
        // Never waits for the engine: the slot's lock is only held by quick calls.
        let text = self.hub.pc_card_path().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
        f(&text)
    }
}

/// A kind of change to the machine since the newest delta: one bit of the change log. Only these
/// make a capture due; playing (notes, pitch bend, aftertouch, clock) changes nothing that is saved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    /// Another patch was chosen: a program change, a bank select, the editor's patch list.
    Patch,
    /// The user edited something on the panel or in the editor.
    Edit,
    /// A MIDI controller other than a bank select. Conservative: the OS may store some (a CC that
    /// edits a parameter, or one it keeps as the current value).
    Controller,
    /// A `SysEx` message from the host: it can write any parameter.
    SysEx,
    /// The internal disk or the samples changed: a flow through the Disk screens, an import, a
    /// read-back.
    Disk,
    /// Anything else that has to be captured: a reset, a finished rebuild.
    Other,
}

impl Change {
    const ALL: [Self; 6] = [Self::Patch, Self::Edit, Self::Controller, Self::SysEx, Self::Disk, Self::Other];

    pub(crate) const fn bit(self) -> u8 {
        1 << self as u8
    }

    /// The kinds in `bits`, for the log line of a refresh.
    fn names(bits: u8) -> String {
        let names: Vec<String> = Self::ALL.iter().filter(|c| bits & c.bit() != 0).map(|c| format!("{c:?}").to_lowercase()).collect();
        if names.is_empty() { "none".into() } else { names.join("+") }
    }
}

/// The output's running DC level, per channel, and each block's swing around it: the level the
/// refresher reads as sound ([`SavedState::note_output`]). Kept across blocks by the audio thread,
/// so a block of any size, one frame too, is measured the same way.
pub struct OutputLevel {
    dc: [f32; 2],
    /// The one-pole filter's step per frame: `1 - exp(-1 / (DC_TIME * rate))`.
    alpha: f32,
    /// Whether `dc` has a sample yet: the first one starts it, so the first block is not swing.
    primed: bool,
}

impl OutputLevel {
    /// The DC tracker for output at `sample_rate` frames a second.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, reason = "a filter step between 0 and 1")]
    pub fn new(sample_rate: f32) -> Self {
        let frames = DC_TIME.as_secs_f64() * f64::from(sample_rate.max(1.0));
        Self { dc: [0.0; 2], alpha: (1.0 - (-1.0 / frames).exp()) as f32, primed: false }
    }

    /// The block's swing: the largest distance of a sample from the running DC level, which each
    /// sample moves on. A sample that is not finite (NaN, infinity) is infinite swing, sound: it is
    /// not taken into the level. Allocation-free: the audio thread calls it once per block.
    pub fn swing(&mut self, frames: &[[f32; 2]]) -> f32 {
        let mut swing = 0.0f32;
        for frame in frames {
            if !(frame[0].is_finite() && frame[1].is_finite()) {
                swing = f32::INFINITY;
                continue;
            }
            if !self.primed {
                self.dc = *frame;
                self.primed = true;
            }
            for (dc, &x) in self.dc.iter_mut().zip(frame) {
                swing = swing.max((x - *dc).abs());
                *dc += self.alpha * (x - *dc);
            }
        }
        swing
    }
}

/// The change a MIDI message makes to the machine's saved state, if any: a program change or a bank
/// select (CC 0, CC 32) chooses a patch, any other controller may be stored, `SysEx` may write
/// anything. Notes, aftertouch, pitch bend, all-notes-off and all-sound-off (CC 123, 120), clock and
/// the other system messages change nothing. Allocation-free: the audio thread calls it.
#[must_use]
pub fn midi_change(bytes: &[u8]) -> Option<Change> {
    let &status = bytes.first()?;
    match status {
        0xF0 => Some(Change::SysEx),
        0xF1..=0xFF => None,
        _ => match (status & 0xF0, bytes.get(1)) {
            (0xC0, _) | (0xB0, Some(0 | 32)) => Some(Change::Patch),
            (0xB0, Some(120 | 123)) => None,
            (0xB0, _) => Some(Change::Controller),
            _ => None,
        },
    }
}

/// The outcome of asking the engine for a delta.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refresh {
    /// The engine is not ready (booting, or stopped); nothing was asked.
    NotReady,
    /// A new delta is the newest state; the timing of its request.
    Taken(StateTiming),
    /// The engine did not answer in time, or the delta could not be made.
    Failed,
    /// A flow runs through the OS's Disk screens, so the engine gives no state: the last delta is
    /// kept and the refresh is tried again once the flow has ended.
    Busy,
}

/// The newest delta, the delta waiting for the next engine start, and the refresh bookkeeping.
#[derive(Default)]
pub struct SavedState {
    /// The newest delta, base64 encoded. Shared, so a save takes it without copying or encoding.
    newest: Mutex<Arc<String>>,
    pending: Mutex<Option<Vec<u8>>>,
    /// Fingerprint of the delta the running engine was started from, if any.
    applied: Mutex<Option<u64>>,
    /// When the engine last answered a refresh busy (see [`BUSY_RETRY`]).
    last_busy: Mutex<Option<Instant>>,
    /// When a refresh last failed (see [`FAILED_RETRY`]).
    last_failed: Mutex<Option<Instant>>,
    /// The change log: one bit per [`Change`] kind made since the newest delta was taken.
    changes: AtomicU8,
    /// When the last change came, as nanoseconds from the epoch plus one; zero for none.
    last_change: AtomicU64,
    /// One bit per (channel, note): set while the note is held. 16 channels x 128 notes.
    held: [AtomicU64; 32],
    /// When the last note-on came (any channel), in the same form as `last_change`.
    last_note_on: AtomicU64,
    /// Whether the host's transport played in the last audio block.
    transport_playing: AtomicBool,
    /// When the last audio block came, in the same form as `last_change` (see [`PROCESS_GONE`]).
    last_block: AtomicU64,
    /// Whether the host renders offline (`ProcessMode::Offline`): blocks come as fast or as slowly
    /// as the host renders, so the guards are read at the last block's time, not the clock's.
    offline: AtomicBool,
    /// Set by any change since the running engine started (cleared by [`SavedState::engine_started`]):
    /// unlike the change log, a capture does not clear it, so it says whether the engine still
    /// runs the state it started with.
    engine_changed: AtomicBool,
    /// Moved by each host load: the changes a refresh took before a load are not put back after
    /// it ([`SavedState::clear_changes_for_load`]).
    load_epoch: AtomicU64,
    /// The `load_epoch` the running refresh began in.
    refresh_epoch: AtomicU64,
    /// When the output's swing last reached [`SOUND_FLOOR`], in the same form as `last_change`.
    last_sound: AtomicU64,
    /// Held while a refresh runs, so the refresher and a flush never ask the engine at once.
    turn: Mutex<()>,
    refresher_started: AtomicBool,
    stopping: AtomicBool,
    /// A delta every capture gives, standing in for a booted engine's (no OS boots in unit
    /// tests): set, a refresh captures it whether or not an engine is ready.
    #[cfg(test)]
    pub(crate) stand_in: Mutex<Option<Vec<u8>>>,
    /// How many flushes `Hub::save_soon` started (tests only).
    #[cfg(test)]
    pub(crate) flushes: AtomicU64,
}

impl SavedState {
    fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
        m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Keep `delta` as the state to save. Encoded here, before the lock is taken.
    pub fn store(&self, delta: &[u8]) {
        let text = Arc::new(encode_base64(delta));
        *Self::lock(&self.newest) = text;
    }

    /// Keep `delta` as the state to save if `keep` says so, asked under the lock a host load's
    /// [`set_pending`](Self::set_pending) takes to store its delta: the check and the store are
    /// one step against a load. Encoded before the lock is taken. Returns whether it was kept.
    pub fn store_if(&self, delta: &[u8], keep: impl FnOnce() -> bool) -> bool {
        let text = Arc::new(encode_base64(delta));
        let mut newest = Self::lock(&self.newest);
        if !keep() {
            return false;
        }
        *newest = text;
        true
    }

    /// The newest delta as base64 text (empty when there is none). Only clones a pointer.
    #[must_use]
    pub fn text(&self) -> Arc<String> {
        Arc::clone(&Self::lock(&self.newest))
    }

    /// Queue `delta` for the next engine start, and keep it as the state to save.
    pub fn set_pending(&self, delta: &[u8]) {
        self.store(delta);
        *Self::lock(&self.pending) = Some(delta.to_vec());
    }

    /// The delta to start the engine from, taken once.
    pub fn take_pending(&self) -> Option<Vec<u8>> {
        let delta = Self::lock(&self.pending).take();
        *Self::lock(&self.applied) = delta.as_deref().map(fingerprint);
        delta
    }

    /// Whether the running engine was started from `delta`.
    #[must_use]
    pub fn applied_is(&self, delta: &[u8]) -> bool {
        *Self::lock(&self.applied) == Some(fingerprint(delta))
    }

    /// Whether the running engine was started from no delta (a fresh boot) and none was taken
    /// since: with no change logged either, it runs the factory state.
    #[must_use]
    pub(crate) fn runs_fresh_boot(&self) -> bool {
        Self::lock(&self.applied).is_none() && self.text().is_empty()
    }

    /// A host load of no machine state: the factory state is the one to save and to start from.
    pub(crate) fn set_factory(&self) {
        self.store(&[]);
        *Self::lock(&self.pending) = None;
    }

    /// The machine's state changed by a `change`: logged, and captured once the changes have
    /// settled and the synth is not playing. Atomics only, safe on the audio thread.
    pub fn note_change(&self, change: Change) {
        self.engine_changed.store(true, Ordering::Relaxed);
        self.changes.fetch_or(change.bit(), Ordering::Relaxed);
        self.last_change.store(ns_since_epoch(Instant::now()).saturating_add(1), Ordering::Relaxed);
    }

    /// A MIDI message from the host: its change to the saved state, if any ([`midi_change`]), and
    /// what it says about playing (held notes, the last note-on). Atomics only, safe on the audio
    /// thread.
    pub fn note_midi(&self, bytes: &[u8]) {
        if let Some(change) = midi_change(bytes) {
            self.note_change(change);
        }
        let Some((&status, data)) = bytes.split_first() else {
            return;
        };
        let channel = usize::from(status & 0x0F);
        match (status & 0xF0, data) {
            (0x90, [note, velocity]) if *velocity > 0 => {
                self.last_note_on.store(ns_since_epoch(Instant::now()).saturating_add(1), Ordering::Relaxed);
                self.set_held(channel, *note, true);
            }
            (0x90 | 0x80, [note, _]) => self.set_held(channel, *note, false),
            // All sound off, all notes off: nothing on the channel is held any more.
            (0xB0, [120 | 123, _]) => {
                self.held[channel * 2].store(0, Ordering::Relaxed);
                self.held[channel * 2 + 1].store(0, Ordering::Relaxed);
            }
            _ => {}
        }
    }

    /// An audio block at `at`, and whether the host's transport plays in it. Atomics only.
    pub fn note_block(&self, playing: bool, at: Instant) {
        self.transport_playing.store(playing, Ordering::Relaxed);
        self.last_block.store(ns_since_epoch(at).saturating_add(1), Ordering::Relaxed);
    }

    /// A CLAP choke on `channel` and `note`: the note is no longer held. 255 (CLAP's -1) is any
    /// channel, or any note. Atomics only.
    pub fn note_choke(&self, channel: u8, note: u8) {
        let channels = if channel == 255 { 0..16 } else { usize::from(channel & 0x0F)..usize::from(channel & 0x0F) + 1 };
        for ch in channels {
            if note == 255 {
                self.held[ch * 2].store(0, Ordering::Relaxed);
                self.held[ch * 2 + 1].store(0, Ordering::Relaxed);
            } else {
                self.set_held(ch, note, false);
            }
        }
    }

    /// The host renders offline (`true`) or in real time; set at each `initialize`.
    pub fn set_offline(&self, offline: bool) {
        self.offline.store(offline, Ordering::Relaxed);
    }

    /// A new engine starts: no change has been made to it yet.
    pub(crate) fn engine_started(&self) {
        self.engine_changed.store(false, Ordering::Relaxed);
    }

    /// Whether a change was made since the running engine started, captured or not.
    #[must_use]
    pub(crate) fn engine_changed(&self) -> bool {
        self.engine_changed.load(Ordering::Relaxed)
    }

    /// Processing stopped or started over (the host's reset or deactivation, a new engine port):
    /// no note is held and the transport is not playing until a block says so again. A note-off
    /// lost on the way, or a transport left playing, would otherwise hold every capture back.
    pub fn note_stopped(&self) {
        self.clear_held();
        self.transport_playing.store(false, Ordering::Relaxed);
    }

    /// The swing of an audio block's output ([`OutputLevel::swing`]), at the block's time `at`: a
    /// block at or over [`SOUND_FLOOR`] is sound, and so is one whose swing is not a number.
    /// Atomics only.
    pub fn note_output(&self, swing: f32, at: Instant) {
        if swing >= SOUND_FLOOR || swing.is_nan() {
            self.last_sound.store(ns_since_epoch(at).saturating_add(1), Ordering::Relaxed);
        }
    }

    fn set_held(&self, channel: usize, note: u8, on: bool) {
        let index = channel * 128 + usize::from(note & 0x7F);
        let bit = 1u64 << (index % 64);
        let word = &self.held[index / 64];
        if on {
            word.fetch_or(bit, Ordering::Relaxed);
        } else {
            word.fetch_and(!bit, Ordering::Relaxed);
        }
    }

    /// Forget every held note (the editor's PANIC releases them all on the audio thread).
    pub fn clear_held(&self) {
        for word in &self.held {
            word.store(0, Ordering::Relaxed);
        }
    }

    /// How many notes are held, over all channels.
    #[must_use]
    pub fn held_notes(&self) -> u32 {
        self.held.iter().map(|w| w.load(Ordering::Relaxed).count_ones()).sum()
    }

    /// Whether the stamp (nanoseconds from the epoch plus one, zero for none) is within `window` of
    /// `now`.
    fn within(stamp: &AtomicU64, now: Instant, window: Duration) -> bool {
        let last = stamp.load(Ordering::Relaxed);
        last != 0 && Duration::from_nanos(ns_since_epoch(now).saturating_sub(last - 1)) < window
    }

    /// Whether the state changed since the newest delta was taken: the change log is not empty.
    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.changes() != 0
    }

    /// The change log: the [`Change`] bits made since the newest delta.
    #[must_use]
    pub fn changes(&self) -> u8 {
        self.changes.load(Ordering::Relaxed)
    }

    /// Whether the background refresher should take a delta now: the change log is not empty, the
    /// last change is [`SETTLE`] old, the synth is not playing ([`SavedState::is_playing`]), and no
    /// busy answer within [`BUSY_RETRY`] or failure within [`FAILED_RETRY`] holds it back. Nothing
    /// overrides playing: a capture pauses the engine, and playback always wins.
    #[must_use]
    pub fn refresh_due(&self, now: Instant) -> bool {
        if !self.is_dirty() {
            return false;
        }
        // A flow runs: no state can be had until it ends. A stalled engine is not asked every tick.
        let recent = |at: &Mutex<Option<Instant>>, window| Self::lock(at).is_some_and(|t| now.saturating_duration_since(t) < window);
        if recent(&self.last_busy, BUSY_RETRY) || recent(&self.last_failed, FAILED_RETRY) {
            return false;
        }
        self.is_quiet(now)
    }

    /// What a logged change waits for at `now`, for the log: the first rule that holds the capture
    /// back, or `None` when nothing is logged or nothing holds it back.
    #[must_use]
    pub fn capture_waits_for(&self, now: Instant) -> Option<&'static str> {
        if !self.is_dirty() {
            return None;
        }
        let recent = |at: &Mutex<Option<Instant>>, window| Self::lock(at).is_some_and(|t| now.saturating_duration_since(t) < window);
        if recent(&self.last_busy, BUSY_RETRY) {
            return Some("busy");
        }
        if recent(&self.last_failed, FAILED_RETRY) {
            return Some("failed");
        }
        if let Some(playing) = self.playing_reason(now) {
            return Some(playing);
        }
        if Self::within(&self.last_change, now, SETTLE) {
            return Some("settle");
        }
        None
    }

    /// The time the note-on and sound windows are read at, and whether the transport and held
    /// notes the last block left still count. In real time: `now`, and while an audio block came
    /// within [`PROCESS_GONE`]. Offline: the last block's time, and always: a slow render leaves
    /// long gaps between blocks while it plays, and only a reset or a deactivation stops it.
    fn clock(&self, now: Instant) -> (Instant, bool) {
        let last = self.last_block.load(Ordering::Relaxed);
        if self.offline.load(Ordering::Relaxed) {
            let at = if last == 0 { now } else { epoch() + Duration::from_nanos(last - 1) };
            (at, true)
        } else {
            (now, Self::within(&self.last_block, now, PROCESS_GONE))
        }
    }

    /// What says the synth plays at `now`, if anything: the transport plays or a note is held
    /// (while they count, see [`SavedState::clock`]), a note-on came within [`NOTE_QUIET`], or the
    /// output sounded within [`SOUND_QUIET`].
    fn playing_reason(&self, now: Instant) -> Option<&'static str> {
        let (at, live) = self.clock(now);
        if live && self.transport_playing.load(Ordering::Relaxed) {
            Some("transport")
        } else if live && self.held_notes() > 0 {
            Some("held notes")
        } else if Self::within(&self.last_note_on, at, NOTE_QUIET) {
            Some("note-on")
        } else if Self::within(&self.last_sound, at, SOUND_QUIET) {
            Some("sound")
        } else {
            None
        }
    }

    /// Whether the synth plays at `now` ([`SavedState::playing_reason`]). No capture runs then.
    #[must_use]
    pub fn is_playing(&self, now: Instant) -> bool {
        self.playing_reason(now).is_some()
    }

    /// Whether the synth is not playing ([`SavedState::is_playing`]) and the last change is
    /// [`SETTLE`] old at `now`. Captures wait for this; so does the work copy's read-back from the
    /// internal disk, which pauses the engine as a capture does.
    #[must_use]
    pub fn is_quiet(&self, now: Instant) -> bool {
        !self.is_playing(now) && !Self::within(&self.last_change, now, SETTLE)
    }

    /// Take the change log before a refresh starts: the refresh covers these changes. A change made
    /// during the refresh is logged again, so the next refresh saves it.
    pub(crate) fn begin_refresh(&self) -> u8 {
        self.refresh_epoch.store(self.load_epoch.load(Ordering::Acquire), Ordering::Relaxed);
        self.changes.swap(0, Ordering::Relaxed)
    }

    /// A host load replaces the machine: the changes logged before it are the old machine's, so
    /// the log is emptied, and a refresh running now puts back none of what it took. Returns the
    /// changes that were logged.
    pub(crate) fn clear_changes_for_load(&self) -> u8 {
        self.load_epoch.fetch_add(1, Ordering::AcqRel);
        self.changes.swap(0, Ordering::Relaxed)
    }

    /// The bookkeeping after a refresh begun at `now`, covering the changes `taken` (from
    /// [`SavedState::begin_refresh`]), ended with `outcome`. A delta clears them; otherwise they go
    /// back into the log. A failure holds the next refresh back for [`FAILED_RETRY`], a busy answer
    /// (a flow runs) for [`BUSY_RETRY`].
    fn refresh_ended(&self, outcome: Refresh, taken: u8, now: Instant) {
        match outcome {
            // Begun before the last change had settled (a flush: the editor closed, the plugin
            // was deactivated), the capture may predate the change's effect on the machine: the
            // changes stay logged, and the refresher takes them again once they have settled.
            Refresh::Taken(_) if Self::within(&self.last_change, now, SETTLE) => self.keep_changes(taken),
            Refresh::Taken(_) => {}
            Refresh::Failed => {
                *Self::lock(&self.last_failed) = Some(now);
                self.keep_changes(taken);
            }
            Refresh::Busy => {
                *Self::lock(&self.last_busy) = Some(now);
                self.keep_changes(taken);
            }
            Refresh::NotReady => self.keep_changes(taken),
        }
    }

    /// Put `taken` back into the change log: the refresh saved none of them. Not after a host
    /// load since the refresh began: those changes were the replaced machine's.
    fn keep_changes(&self, taken: u8) {
        if self.load_epoch.load(Ordering::Acquire) == self.refresh_epoch.load(Ordering::Relaxed) {
            self.changes.fetch_or(taken, Ordering::Relaxed);
        }
    }

    /// Hold the refresh turn, as a refresh in progress does (tests only).
    #[cfg(test)]
    pub(crate) fn hold_turn(&self) -> MutexGuard<'_, ()> {
        Self::lock(&self.turn)
    }

    /// Start the background refresher once; returns `false` if it already runs.
    fn claim_refresher(&self) -> bool {
        !self.refresher_started.swap(true, Ordering::Relaxed)
    }

    pub fn stop(&self) {
        self.stopping.store(true, Ordering::Relaxed);
    }

    pub(crate) fn is_stopping(&self) -> bool {
        self.stopping.load(Ordering::Relaxed)
    }

    /// Make the newest delta the one the next engine start restores from. Used when an idle engine
    /// is released: the state it had is not lost with it.
    pub(crate) fn keep_newest_for_restart(&self) {
        let text = self.text();
        if let Ok(delta) = decode_base64(&text)
            && !delta.is_empty()
        {
            *Self::lock(&self.pending) = Some(delta);
        }
    }
}

/// A cheap identity for a delta, to tell whether the running engine already has it.
fn fingerprint(delta: &[u8]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    delta.hash(&mut h);
    h.finish()
}

impl Hub {
    /// The newest delta as base64 text, empty when there is none. Never waits for the engine, and
    /// never takes the engine's lock: the host calls this from its save path.
    #[must_use]
    pub fn saved_state_text(&self) -> Arc<String> {
        self.saved.text()
    }

    /// Ask the running engine for a fresh delta within `timeout` and keep it as the newest, with the
    /// work copy read from the same capture (see `work_copy`). Blocks for up to `timeout`, so only
    /// the refresher and the flush helper call it, never a host callback.
    pub(crate) fn take_delta(&self, timeout: Duration) -> Refresh {
        // Read before the requester: a reset or a load after it keeps its work copy and its delta.
        let epoch = self.work.epoch();
        #[cfg(test)]
        if let Some(delta) = SavedState::lock(&self.saved.stand_in).clone() {
            return self.take_delta_from(epoch, self.generation(), || Ok((delta, StateTiming::default(), None)));
        }
        let Some((requester, generation)) = self.ready_requester() else {
            return Refresh::NotReady;
        };
        self.take_delta_from(epoch, generation, || requester.request_work(timeout))
    }

    /// [`Hub::take_delta`] from the `capture` of the ready engine of `generation`, requested at the
    /// work copy's `epoch`.
    fn take_delta_from(
        &self,
        epoch: u64,
        generation: u64,
        capture: impl FnOnce() -> Result<(Vec<u8>, StateTiming, Option<vxt_engine::PatchPart>), StateError>,
    ) -> Refresh {
        // The machine before the rebuild is decided, or before it finished, is no state to keep
        // (see `keep_capture`): asked again, like a busy engine, once it is.
        if self.rebuild_pending() {
            return Refresh::Busy;
        }
        match capture() {
            Ok((delta, timing, part)) => {
                if self.keep_capture(&delta, part.as_ref(), epoch, generation) {
                    Refresh::Taken(timing)
                } else {
                    Refresh::Busy
                }
            }
            // Not a failure: the last delta is the one to keep while a flow runs.
            Err(StateError::Busy) => Refresh::Busy,
            Err(e) => {
                log::warn!("VXT Emulator: no fresh state ({e}); the last one is kept");
                Refresh::Failed
            }
        }
    }

    /// Keep what a capture read (at the work copy's `epoch`): `delta` as the newest state, and the
    /// work copy of the same moment, left as it is on a card OS. Nothing is kept while the rebuild
    /// of a copy the host gave is still to be decided or to finish ([`Hub::rebuild_pending`]): the
    /// machine is then a fresh boot without all of the user's work, and its delta, saved with the
    /// copy or made the next start's (a release after a long deactivation), would restore at the
    /// next start and leave the copy unrebuilt. The host's delta stays the saved one, so that
    /// start is fresh again and the rebuild still due. Nor is a capture requested before a host load, a reset or
    /// a work-copy load (the work copy's epoch moved since `epoch`): it read the machine they
    /// replace. A host load bumps the epoch before it stores its delta, and the check is made
    /// under the lock that store takes ([`SavedState::store_if`]), so a capture either lands
    /// before the load's delta (which replaces it) or is dropped.
    ///
    /// Nor, either, is a capture of an engine that is no longer the running one (`generation`, the
    /// requester's, taken with it under the slot lock): a load or a reset keeps the engine it
    /// replaces in the slot until its restart, after the epoch moved and its delta was stored, so
    /// a refresh that starts in between reads the new epoch but captures the old machine. While
    /// a host load's restart is still to come ([`Hub::host_load_starting`], noted before the
    /// load's clear) nothing is kept either: the generation has not moved yet. The same holds for
    /// the engine a reset replaces ([`Hub::replaced_by_reset`], marked before the reset's clear).
    /// Returns whether it was kept.
    pub(crate) fn keep_capture(&self, delta: &[u8], part: Option<&vxt_engine::PatchPart>, epoch: u64, generation: u64) -> bool {
        let current = || {
            self.work.epoch() == epoch
                && self.generation() == generation
                && !self.replaced_by_reset(generation)
                && !self.host_load_starting()
                && !self.rebuild_pending()
        };
        if !self.saved.store_if(delta, current) {
            return false;
        }
        if let Some(card) = self.engine_card() {
            self.keep_work_copy(part, card, epoch);
        }
        true
    }

    /// One refresh: take the change log, take a delta, and record how it went
    /// ([`SavedState::refresh_ended`]).
    #[allow(clippy::cast_precision_loss, reason = "sizes and times for a log line")]
    pub(crate) fn run_refresh(&self, now: Instant) {
        let _turn = SavedState::lock(&self.saved.turn);
        let taken = self.saved.begin_refresh();
        let before = usage::process_usage().unwrap_or_default();
        let started = Instant::now();
        let outcome = self.take_delta(REFRESH_TIMEOUT);
        let wall = started.elapsed();
        let after = usage::process_usage().unwrap_or_default();
        let faults = after.minor_faults.saturating_sub(before.minor_faults);
        let major = after.major_faults.saturating_sub(before.major_faults);
        let rss_grow = after.peak_rss_bytes.saturating_sub(before.peak_rss_bytes);
        let line = |what: &str, t: Option<StateTiming>| {
            let ms = |d: Duration| d.as_secs_f64() * 1e3;
            let (encode, wait, delta, payload, delta_bytes) = t.map_or((0.0, 0.0, 0.0, 0, 0), |t| {
                (ms(t.encode), ms(t.wait), ms(t.delta), t.payload_bytes, t.delta_bytes)
            });
            crate::perf::note_line(format!(
                "t={:.3} refresh {what} wall={:.1}ms encode={encode:.1}ms wait={wait:.1}ms delta={delta:.1}ms \
                 payload={:.1}MB delta={:.1}KB minflt=+{faults} majflt=+{major} peak_rss=+{:.1}MB changes={}",
                wall_secs(),
                ms(wall),
                payload as f64 / 1e6,
                delta_bytes as f64 / 1e3,
                rss_grow as f64 / 1e6,
                Change::names(taken),
            ));
        };
        self.saved.refresh_ended(outcome, taken, now);
        match outcome {
            Refresh::Taken(t) => line("ok", Some(t)),
            Refresh::Failed => line("failed", None),
            // Asked again every `BUSY_RETRY` while a flow runs: not worth a line each time.
            Refresh::Busy | Refresh::NotReady => {}
        }
    }

    /// Take a delta now, on a helper thread, if the state changed since the newest one. Used when
    /// the editor closes and when the plugin is deactivated; neither waits for the refresh.
    /// Refused once the plugin is being dropped (the state would not be saved any more), and while
    /// the synth plays unless the plugin is parked: a capture pauses the engine, and a deactivated
    /// plugin plays nothing. The refresher captures the change once playing stops.
    pub fn save_soon(self: &Arc<Self>) {
        if !self.flush_allowed() {
            return;
        }
        #[cfg(test)]
        self.saved.flushes.fetch_add(1, Ordering::Relaxed);
        let weak = Arc::downgrade(self);
        let _ = self.helpers.spawn("vxt-flush", move || {
            let _utility = vxt_engine::qos::set_utility();
            if let Some(hub) = weak.upgrade()
                && hub.flush_allowed()
            {
                hub.run_refresh(Instant::now());
            }
        });
    }

    /// Whether [`Hub::save_soon`] may capture now: changed, not stopping, and parked or not playing.
    fn flush_allowed(&self) -> bool {
        self.saved.is_dirty() && !self.saved.is_stopping() && (self.is_parked() || !self.saved.is_playing(Instant::now()))
    }

    /// Whether an engine runs that was started from `delta` (not empty): setting it again
    /// restarts nothing.
    pub(crate) fn runs_state(&self, delta: &[u8]) -> bool {
        !delta.is_empty() && self.has_engine() && self.saved.applied_is(delta)
    }

    /// The host gave the plugin a saved state: restore the engine from it now if it runs another
    /// state, or at its next start.
    pub fn offer_restore(&self, delta: &[u8]) {
        self.saved.set_pending(delta);
        if self.has_engine()
            && !self.saved.applied_is(delta)
            && let Some(package) = self.package()
        {
            self.restart_for_host(&package);
        }
    }

    /// Start the background refresher (once per plugin instance). It holds the hub weakly, and the
    /// hub's stop wakes it from its tick and joins it, so it ends with the plugin.
    pub fn start_refresher(self: &Arc<Self>) {
        if self.saved.is_stopping() || !self.saved.claim_refresher() {
            return;
        }
        // Nothing is captured until something changes: a state the host gave stays the saved one,
        // and a new instance saves none (it opens as a fresh boot, which is what it runs).
        let weak = Arc::downgrade(self);
        let signal = self.helpers.signal();
        let _ = self.helpers.spawn("vxt-state", move || {
            let _utility = vxt_engine::qos::set_utility();
            let mut ticks = 0u32;
            let mut last: Option<(vxt_engine::Stats, Instant)> = None;
            let mut last_gate = String::new();
            let mut last_waits: Option<&'static str> = None;
            while signal.sleep(REFRESHER_TICK) {
                let Some(hub) = weak.upgrade() else { break };
                if hub.saved.is_stopping() {
                    break;
                }
                let now = Instant::now();
                // A parked engine (deactivated, within its grace period) is neither refreshed nor
                // logged: it does no work, and its counters would only repeat.
                let parked = hub.is_parked();
                // The rebuild and the read-back first: a refresh after the rebuild's end then
                // finds the copy unpinned.
                if !parked {
                    hub.tend_work_copy(now);
                }
                if !parked && hub.saved.refresh_due(now) {
                    hub.run_refresh(now);
                }
                // What a logged change waits for, when that changes: why a state is not captured.
                let waits = if parked { None } else { hub.saved.capture_waits_for(now) };
                if waits != last_waits {
                    crate::perf::note_line(format!(
                        "t={:.3} capture waits for: {} (changes={})",
                        wall_secs(),
                        waits.unwrap_or("nothing"),
                        Change::names(hub.saved.changes())
                    ));
                    last_waits = waits;
                }
                // Once per two seconds, the engine's counters for the log (JIT compiles especially).
                ticks = ticks.wrapping_add(1);
                if parked {
                    last = None;
                } else if ticks.is_multiple_of(4)
                    && let Some(stats) = hub.engine_stats()
                {
                    let at = Instant::now();
                    if let Some((prev, prev_at)) = last {
                        crate::perf::note_line(engine_line(&prev, &stats, at.duration_since(prev_at)));
                    }
                    last = Some((stats, at));
                    if let Some(gate) = hub.dsp_gate()
                        && gate != last_gate
                    {
                        crate::perf::note_line(format!("t={:.3} dsp gate: {gate}", wall_secs()));
                        last_gate = gate;
                    }
                }
            }
        });
    }
}

/// Standard base64 (RFC 4648, with padding).
#[must_use]
pub fn encode_base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let mut block = [0u8; 4];
        block[1..=chunk.len()].copy_from_slice(chunk);
        let n = u32::from_be_bytes(block);
        for i in 0..4u32 {
            if i as usize <= chunk.len() {
                out.push(char::from(ALPHABET[((n >> (18 - 6 * i)) & 0x3f) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// Decode standard base64. Whitespace is ignored.
///
/// # Errors
/// Fails on a character outside the alphabet, misplaced padding, or a length that is not a
/// multiple of four.
pub fn decode_base64(text: &str) -> Result<Vec<u8>, String> {
    let symbols: Vec<u8> = text.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !symbols.len().is_multiple_of(4) {
        return Err("length is not a multiple of four".into());
    }
    let value = |c: u8| -> Result<u32, String> {
        Ok(match c {
            b'A'..=b'Z' => u32::from(c - b'A'),
            b'a'..=b'z' => u32::from(c - b'a') + 26,
            b'0'..=b'9' => u32::from(c - b'0') + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err(format!("character {:?} is not base64", char::from(c))),
        })
    };
    let mut out = Vec::with_capacity(symbols.len() / 4 * 3);
    for quad in symbols.chunks(4) {
        let pad = quad.iter().rev().take_while(|&&c| c == b'=').count();
        if pad > 2 || quad[..4 - pad].contains(&b'=') {
            return Err("misplaced padding".into());
        }
        let mut n = 0u32;
        for &c in &quad[..4 - pad] {
            n = (n << 6) | value(c)?;
        }
        // Missing symbols count as zero bits, so the bytes sit where the encoder put them.
        n <<= 6 * u32::try_from(pad).unwrap_or(0);
        out.extend_from_slice(&n.to_be_bytes()[1..4 - pad]);
    }
    Ok(out)
}

/// The engine's counters over one logging interval, as a perf.log line. `speed` is emulated time
/// over wall time; `busy` is the worker's share of the wall time; `run_mhz` is emulated cycles
/// actually executed (not idle-skipped) per second of worker time, which falls when the worker
/// runs on a slower core or is interrupted, rather than because the patch needs more work.
#[allow(clippy::cast_precision_loss, reason = "rates for a log line")]
fn engine_line(prev: &vxt_engine::Stats, now: &vxt_engine::Stats, wall: Duration) -> String {
    let wall = wall.as_secs_f64().max(1e-6);
    let cycles = now.cycles.saturating_sub(prev.cycles) as f64;
    let skipped = now.skipped_cycles.saturating_sub(prev.skipped_cycles) as f64;
    let busy = now.worker_busy_nanos.saturating_sub(prev.worker_busy_nanos) as f64 / 1e9;
    let block = now.jit_block_steps.saturating_sub(prev.jit_block_steps);
    let fallback = now.jit_fallback_steps.saturating_sub(prev.jit_fallback_steps);
    format!(
        "t={:.3} engine speed={:.2}x busy={:.0}% run_mhz={:.0} interp={:.1}% skip={:.1}% jit_compiled=+{} total={} underrun_frames=+{} produced=+{} dsp_interp=+{} dsp_native=+{} dsp_compiles=+{} dsp_failed=+{}",
        wall_secs(),
        cycles / wall / 240e6,
        busy / wall * 100.0,
        (cycles - skipped) / busy.max(1e-6) / 1e6,
        fallback as f64 * 100.0 / (block + fallback).max(1) as f64,
        skipped * 100.0 / cycles.max(1.0),
        now.jit_compiled.saturating_sub(prev.jit_compiled),
        now.jit_compiled,
        now.underrun_frames.saturating_sub(prev.underrun_frames),
        now.produced_frames.saturating_sub(prev.produced_frames),
        now.dsp_interpreted.saturating_sub(prev.dsp_interpreted),
        now.dsp_native.saturating_sub(prev.dsp_native),
        now.dsp_compiles.saturating_sub(prev.dsp_compiles),
        now.dsp_failed.saturating_sub(prev.dsp_failed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const MISSING: &str = "/nonexistent/vxt-card-restore-test.package";

    /// The `card-file` field round-trips the slot's file with no engine running, an empty text is
    /// an empty slot, and a reset with no package does nothing.
    #[test]
    fn the_card_file_field_remembers_the_slot_for_the_next_start() {
        let hub = Arc::new(Hub::new());
        let field = PcCardField::new(Arc::clone(&hub));
        assert_eq!(field.map(String::clone), "");
        field.set("/cards/My Card.img".into());
        assert_eq!(hub.pc_card_path(), Some(std::path::PathBuf::from("/cards/My Card.img")));
        assert_eq!(field.map(String::clone), "/cards/My Card.img");
        field.set(String::new());
        assert_eq!(hub.pc_card_path(), None);
        assert!(!hub.reset_to_factory());
        hub.stop();
    }

    /// A project saved with `card=vc1` and no delta restores onto VC-1, not the card the instance
    /// was running, and a restore with no card to switch to starts nothing.
    #[test]
    fn a_saved_card_without_a_delta_switches_the_engine_to_it() {
        let hub = Arc::new(Hub::new());
        let idle = hub.generation();
        MachineState::new(Arc::clone(&hub)).set(String::new());
        assert_eq!(hub.generation(), idle, "no package, so nothing is started");

        hub.set_package(std::path::Path::new(MISSING));
        let started = hub.generation();
        // As `CardField::set` does for the saved `card` field, just before this one.
        hub.prefer_card(CardMode::Vc1);
        MachineState::new(Arc::clone(&hub)).set(String::new());
        assert!(hub.generation() > started, "the engine is restarted for the saved card");
        assert_eq!(hub.card(), CardMode::Vc1);
        hub.stop();
    }

    /// A host load of no machine state loads the factory state: an engine that runs anything else
    /// (a project's delta, changes not captured yet, a captured change) starts again from a fresh
    /// boot, and a save afterwards holds no delta. An untouched fresh boot is kept, so a load
    /// made twice, or the first one after the activation, restarts nothing.
    #[test]
    fn a_load_of_no_machine_state_runs_the_factory_state() {
        let empty = || String::new();
        let hub = Arc::new(Hub::new());
        hub.set_package(std::path::Path::new(MISSING));
        hub.saved.begin_refresh();
        let fresh = hub.generation();
        MachineState::new(Arc::clone(&hub)).set(empty());
        assert_eq!(hub.generation(), fresh, "an untouched fresh boot is the factory state");
        MachineState::new(Arc::clone(&hub)).set(empty());
        assert_eq!(hub.generation(), fresh, "set twice: still nothing");

        // Changed, not captured yet: started again.
        hub.saved.note_change(Change::Patch);
        MachineState::new(Arc::clone(&hub)).set(empty());
        let after_change = hub.generation();
        assert!(after_change > fresh, "a changed machine starts again");
        assert!(!hub.saved.is_dirty(), "the old machine's changes are gone");

        // A captured change: started again, and the save holds no delta.
        hub.saved.store(&[1, 2, 3]);
        MachineState::new(Arc::clone(&hub)).set(empty());
        assert!(hub.generation() > after_change, "a captured change starts again");
        assert!(hub.saved.text().is_empty(), "a save afterwards holds the factory state");

        // A change a refresh has already taken from the log still counts: the edited engine is not
        // the factory state, though the log is empty when the load comes.
        MachineState::new(Arc::clone(&hub)).set(empty());
        let edited = {
            hub.saved.note_change(Change::Edit);
            hub.saved.begin_refresh();
            hub.generation()
        };
        MachineState::new(Arc::clone(&hub)).set(empty());
        assert!(hub.generation() > edited, "an edit a refresh took starts again");

        // A project's delta: started again from a fresh boot, with nothing pending.
        MachineState::new(Arc::clone(&hub)).set(encode_base64(&[7u8; 32]));
        let from_delta = hub.generation();
        MachineState::new(Arc::clone(&hub)).set(empty());
        assert!(hub.generation() > from_delta, "the project's machine starts again");
        assert!(hub.saved.take_pending().is_none(), "no delta waits for the next start");
        assert!(hub.saved.text().is_empty());

        // Released after a deactivation: nothing is started (it would never be released); the
        // next activation boots fresh.
        hub.saved.note_change(Change::Edit);
        hub.drop_engine();
        let released = hub.generation();
        MachineState::new(Arc::clone(&hub)).set(empty());
        assert!(!hub.has_engine(), "no engine is started for it");
        assert_eq!(hub.generation(), released);
        hub.stop();
    }

    #[test]
    fn base64_round_trips_every_length() {
        for len in 0..40usize {
            let bytes: Vec<u8> = (0..len).map(|i| u8::try_from(i * 37 + 11).unwrap_or(0)).collect();
            let text = encode_base64(&bytes);
            assert_eq!(text.len() % 4, 0);
            assert_eq!(decode_base64(&text).expect("decode"), bytes, "length {len}");
        }
        assert_eq!(encode_base64(b"Man"), "TWFu");
        assert_eq!(encode_base64(b"Ma"), "TWE=");
        assert!(decode_base64("TW!u").is_err());
        assert!(decode_base64("TWFuT").is_err());
    }

    /// The host's save and load go through nih-plug's JSON helpers with the field as `T = String`.
    #[test]
    fn persist_field_round_trips_through_the_host_json() {
        use nih_plug::params::persist::{deserialize_field, serialize_field};

        let hub = Arc::new(Hub::new());
        let field = MachineState::new(Arc::clone(&hub));
        let delta: Vec<u8> = (0..300u32).map(|i| (i % 251) as u8).collect();
        field.set(encode_base64(&delta));
        let json = PersistentField::map(&field, serialize_field::<String>).expect("serialize");

        let other = MachineState::new(Arc::new(Hub::new()));
        let text: String = deserialize_field(&json).expect("deserialize");
        other.set(text);
        let saved = PersistentField::map(&other, |t: &String| t.clone());
        assert_eq!(decode_base64(&saved).expect("decode"), delta);
    }

    #[test]
    fn an_empty_saved_state_restores_nothing() {
        let hub = Arc::new(Hub::new());
        let field = MachineState::new(Arc::clone(&hub));
        field.set(String::new());
        assert!(hub.saved.take_pending().is_none());
        assert_eq!(PersistentField::map(&field, |t: &String| t.clone()), "");
    }

    /// MIDI from the host: notes, note off, aftertouch, pitch bend, all-notes-off, clock and the
    /// other system messages are no change; a program change and a bank select choose a patch;
    /// other controllers and `SysEx` are logged as theirs.
    #[test]
    fn midi_messages_are_classified() {
        for playing in [
            &[0x90, 60, 100][..],
            &[0x80, 60, 0],
            &[0x93, 64, 0],
            &[0xA0, 60, 40],
            &[0xD0, 40],
            &[0xE0, 0, 64],
            &[0xB0, 123, 0],
            &[0xB5, 120, 0],
            &[0xF8],
            &[0xFA],
            &[0xF2, 0, 0],
            &[],
        ] {
            assert_eq!(midi_change(playing), None, "{playing:02X?} is no change");
        }
        assert_eq!(midi_change(&[0xC3, 7]), Some(Change::Patch));
        assert_eq!(midi_change(&[0xB0, 0, 1]), Some(Change::Patch), "bank select MSB");
        assert_eq!(midi_change(&[0xB0, 32, 0]), Some(Change::Patch), "bank select LSB");
        assert_eq!(midi_change(&[0xB0, 74, 90]), Some(Change::Controller));
        assert_eq!(midi_change(&[0xF0, 0x41, 0x10, 0xF7]), Some(Change::SysEx));

        // Notes alone leave the log empty; a program change logs a patch change.
        let saved = SavedState::default();
        saved.note_midi(&[0x90, 60, 100]);
        saved.note_midi(&[0xE0, 0, 70]);
        saved.note_midi(&[0x80, 60, 0]);
        saved.note_midi(&[0xF8]);
        assert_eq!(saved.changes(), 0, "playing is no change");
        saved.note_midi(&[0xB0, 0, 0]);
        saved.note_midi(&[0xC0, 7]);
        assert_eq!(saved.changes(), Change::Patch.bit());
        saved.note_midi(&[0xB0, 7, 100]);
        assert_eq!(saved.changes(), Change::Patch.bit() | Change::Controller.bit());
    }

    /// With nothing changed nothing is ever captured, whatever was played and however long after.
    #[test]
    fn no_capture_with_an_empty_log() {
        let saved = SavedState::default();
        let t0 = Instant::now();
        assert!(!saved.refresh_due(t0 + Duration::from_hours(1)), "a new instance captures nothing");
        saved.note_midi(&[0x90, 60, 100]);
        saved.note_output(0.5, t0);
        saved.note_midi(&[0x80, 60, 0]);
        assert!(!saved.refresh_due(t0 + Duration::from_hours(1)), "notes played, nothing changed");
    }

    /// A patch change on a silent synth is captured once it has settled for [`SETTLE`], and the
    /// capture empties the log.
    #[test]
    fn a_capture_is_due_a_second_after_a_patch_change_when_silent() {
        let saved = SavedState::default();
        saved.note_midi(&[0xC0, 7]);
        let t0 = Instant::now();
        assert!(!saved.refresh_due(t0 + Duration::from_millis(500)), "not settled yet");
        assert!(saved.refresh_due(t0 + SETTLE), "due once the change is a second old");
        let taken = saved.begin_refresh();
        assert_eq!(taken, Change::Patch.bit());
        saved.refresh_ended(Refresh::Taken(StateTiming::default()), taken, t0 + SETTLE);
        assert!(!saved.is_dirty());
        assert!(!saved.refresh_due(t0 + Duration::from_hours(1)), "nothing more to capture");

        // A browse through patches moves the settle on with each step: one capture, after the last.
        saved.note_midi(&[0xC0, 8]);
        let t1 = Instant::now();
        assert!(!saved.refresh_due(t1 + Duration::from_millis(900)));
        saved.note_midi(&[0xC0, 9]);
        let t2 = Instant::now();
        assert!(!saved.refresh_due(t2 + Duration::from_millis(900)), "the next patch moved it on");
        assert!(saved.refresh_due(t2 + SETTLE));
    }

    /// The swing is measured from the output's running DC level: a flat offset, like the one a
    /// silent engine puts out, is no sound, and a quiet tone over it is. The same output gives the
    /// same answer in blocks of any size, one frame too. A sample that is not a number sounds.
    #[test]
    fn an_idle_dc_offset_is_no_sound() {
        let rate = 48_000.0;
        // A silent engine's offset, about -70 dBFS, after a second of it.
        let offset = vec![[3e-4f32, 2e-4]; 48_000];
        let tone: Vec<[f32; 2]> = (0..4800u16).map(|i| [3e-4 + 1e-3 * (f32::from(i) * 0.1).sin(), 2e-4]).collect();
        for block in [1, 64, 512, 4096] {
            let mut level = OutputLevel::new(rate);
            let swing = offset.chunks(block).map(|b| level.swing(b)).fold(0.0f32, f32::max);
            assert!(swing < SOUND_FLOOR, "a flat offset is no sound ({block}-frame blocks): {swing}");
            let swing = tone.chunks(block).map(|b| level.swing(b)).fold(0.0f32, f32::max);
            assert!(swing >= SOUND_FLOOR, "a tone over the offset sounds ({block}-frame blocks): {swing}");
        }
        let mut level = OutputLevel::new(rate);
        assert!(level.swing(&[[f32::NAN, 0.0]]).is_infinite(), "NaN sounds");
        assert!(level.swing(&[[0.0, f32::INFINITY]]).is_infinite(), "infinity sounds");
        assert!(level.swing(&[[3e-4, 2e-4]; 64]) < SOUND_FLOOR, "the level is not spoilt by them");

        let saved = SavedState::default();
        saved.note_change(Change::Patch);
        let settled = Instant::now() + SETTLE;
        saved.note_output(f32::NAN, settled);
        assert!(!saved.refresh_due(settled + Duration::from_millis(100)), "a NaN swing is sound");
        assert!(saved.refresh_due(settled + SOUND_QUIET));
    }

    /// While the transport plays, a note is held, a note-on is recent or the output sounds, no
    /// capture is due, however long ago the change was.
    #[test]
    fn never_due_while_playing_however_long() {
        let saved = SavedState::default();
        saved.note_midi(&[0xC0, 7]);
        let t0 = Instant::now();
        let later = t0 + Duration::from_hours(1);

        saved.note_block(true, later);
        assert!(!saved.refresh_due(later), "the transport plays");
        saved.note_block(false, later);
        assert!(saved.refresh_due(later), "due once it stops");

        saved.note_midi(&[0x91, 60, 100]);
        assert!(!saved.refresh_due(later), "a note is held");
        saved.note_midi(&[0x82, 60, 0]);
        assert_eq!(saved.held_notes(), 1, "a note-off on another channel leaves the note held");
        saved.note_midi(&[0x81, 60, 0]);
        let off = Instant::now();
        assert!(!saved.refresh_due(off + Duration::from_secs(1)), "a note-on within NOTE_QUIET");
        saved.note_block(false, off + NOTE_QUIET + SETTLE);
        assert!(saved.refresh_due(off + NOTE_QUIET + SETTLE), "due once the notes have paused");

        saved.note_output(0.01, later);
        assert!(!saved.refresh_due(later + Duration::from_millis(100)), "the output sounds");
        assert!(saved.refresh_due(later + SOUND_QUIET), "due once it has been silent for SOUND_QUIET");
        saved.note_output(SOUND_FLOOR / 2.0, later + Duration::from_secs(5));
        assert!(saved.refresh_due(later + Duration::from_secs(5)), "under the floor is silence");

        // Held notes: all-notes-off and panic release them.
        saved.note_midi(&[0x92, 60, 90]);
        saved.note_midi(&[0xB2, 123, 0]);
        assert_eq!(saved.held_notes(), 0, "all notes off on the channel releases its notes");
        saved.note_midi(&[0x90, 60, 100]);
        saved.note_midi(&[0x90, 64, 0]);
        assert_eq!(saved.held_notes(), 1, "note on with velocity zero is a note off");
        saved.clear_held();
        assert_eq!(saved.held_notes(), 0, "panic forgets every held note");
    }

    /// A note-off that never came (lost to a bypass or a deactivation mid-note) or a transport left
    /// playing (the host stopped calling `process`) holds no capture back for good: once no block
    /// has come for [`PROCESS_GONE`] they count for nothing, and a stop clears them.
    #[test]
    fn a_stuck_note_or_transport_stops_counting_when_blocks_stop() {
        let saved = SavedState::default();
        saved.note_change(Change::Patch);
        let t0 = Instant::now() + NOTE_QUIET + SETTLE;
        saved.note_midi(&[0x90, 60, 100]);
        saved.note_block(true, t0);
        assert!(!saved.refresh_due(t0 + Duration::from_millis(100)), "playing while blocks come");
        assert!(saved.refresh_due(t0 + PROCESS_GONE), "no block for PROCESS_GONE: nothing plays");
        assert_eq!(saved.held_notes(), 1, "the note is still marked held");

        saved.note_block(true, t0 + Duration::from_secs(1));
        assert!(!saved.refresh_due(t0 + Duration::from_secs(2)), "a realtime stall of a second keeps them");
        assert!(!saved.refresh_due(t0 + Duration::from_secs(1)), "blocks again: it plays again");
        saved.note_stopped();
        assert_eq!(saved.held_notes(), 0, "a stop forgets the held notes");
        assert!(saved.refresh_due(t0 + Duration::from_secs(1)), "and the transport");
    }

    /// Offline the guards never time out: a slow render leaves long gaps between blocks while the
    /// transport plays, a note is held or the last block sounded, and no capture may start in
    /// one. The note-on and sound windows are read at the last block's time. Only blocks that
    /// say nothing plays let a capture run.
    #[test]
    fn offline_rendering_never_times_the_guards_out() {
        let saved = SavedState::default();
        saved.set_offline(true);
        saved.note_change(Change::Controller);
        let t0 = Instant::now() + SETTLE;
        let hours = t0 + Duration::from_hours(1);
        saved.note_block(true, t0);
        assert!(!saved.refresh_due(hours), "the transport played in the last block");
        saved.note_block(false, t0);
        saved.note_midi(&[0x90, 60, 100]);
        assert!(!saved.refresh_due(hours), "a note is held");
        saved.note_midi(&[0x80, 60, 0]);
        saved.note_output(0.5, t0);
        assert!(!saved.refresh_due(hours), "the last block sounded");

        // A silent block, past the note-on's window: nothing plays.
        let quiet = t0 + NOTE_QUIET + SOUND_QUIET;
        saved.note_block(false, quiet);
        assert!(saved.refresh_due(hours), "the render's last blocks are silent");

        // In real time the same sound an hour ago is long gone.
        saved.note_output(0.5, quiet);
        assert!(!saved.refresh_due(hours));
        saved.set_offline(false);
        assert!(saved.refresh_due(hours), "real time reads the clock");
    }

    /// A host load empties the change log, and a refresh running across the load puts back none of
    /// what it took: those changes were the replaced machine's.
    #[test]
    fn a_host_load_empties_the_change_log() {
        let saved = SavedState::default();
        saved.note_change(Change::Edit);
        let taken = saved.begin_refresh();
        saved.note_change(Change::Patch);
        assert_eq!(saved.clear_changes_for_load(), Change::Patch.bit());
        saved.refresh_ended(Refresh::Busy, taken, Instant::now() + SETTLE);
        assert_eq!(saved.changes(), 0, "the replaced machine's changes are gone");

        // Without a load between, a busy refresh puts its changes back.
        saved.note_change(Change::Edit);
        let taken = saved.begin_refresh();
        saved.refresh_ended(Refresh::NotReady, taken, Instant::now() + SETTLE);
        assert_eq!(saved.changes(), Change::Edit.bit());
    }

    /// A flush begun before the last change settled (the editor closed right after an edit) may
    /// predate the edit's effect: the change stays logged, and the refresher captures it again.
    #[test]
    fn a_capture_before_the_change_settled_keeps_it_logged() {
        let saved = SavedState::default();
        saved.note_change(Change::Edit);
        let now = Instant::now();
        let taken = saved.begin_refresh();
        saved.refresh_ended(Refresh::Taken(StateTiming::default()), taken, now);
        assert_eq!(saved.changes(), Change::Edit.bit(), "taken before it settled: still logged");
        assert!(saved.refresh_due(now + SETTLE), "captured again once settled");
        let taken = saved.begin_refresh();
        saved.refresh_ended(Refresh::Taken(StateTiming::default()), taken, now + SETTLE);
        assert_eq!(saved.changes(), 0, "a settled capture covers it");
    }

    /// The editor's close flushes a change only while the synth is not playing; a deactivation
    /// parks the plugin first, and a parked plugin plays nothing, so its flush runs.
    #[test]
    fn a_flush_waits_for_playing_to_stop_unless_parked() {
        let hub = Arc::new(Hub::new());
        assert!(!hub.flush_allowed(), "nothing changed");
        hub.saved.note_change(Change::Edit);
        hub.saved.note_midi(&[0x90, 60, 100]);
        hub.saved.note_block(true, Instant::now() + Duration::from_secs(1));
        assert!(!hub.flush_allowed(), "the editor closes while the synth plays: refused");
        hub.park_for(Duration::from_mins(1));
        assert!(hub.flush_allowed(), "parked: allowed");
        hub.saved.stop();
        assert!(!hub.flush_allowed(), "stopping: refused");
        hub.stop();
    }

    /// While a flow runs the engine answers busy: the last good delta stays the saved one, the
    /// change stays logged, the refresh is tried again after [`BUSY_RETRY`], and once the flow has
    /// ended the change is saved. A change made during a refresh stays logged after it.
    #[test]
    fn a_busy_answer_keeps_the_last_delta_and_saves_the_change_after_the_flow() {
        let saved = SavedState::default();
        saved.store(&[1, 2, 3]);
        let good = saved.text();
        saved.note_change(Change::Disk);
        let t0 = Instant::now() + SETTLE;
        assert!(saved.refresh_due(t0));

        let taken = saved.begin_refresh();
        saved.refresh_ended(Refresh::Busy, taken, t0);
        assert_eq!(saved.text(), good, "the last good delta is still the saved one");
        assert_eq!(saved.changes(), Change::Disk.bit(), "the change is still to be saved");
        assert!(!saved.refresh_due(t0 + Duration::from_secs(1)), "not asked again at once");

        let retry = t0 + BUSY_RETRY;
        assert!(saved.refresh_due(retry), "asked again after BUSY_RETRY");
        let taken = saved.begin_refresh();
        saved.note_change(Change::Edit);
        saved.refresh_ended(Refresh::Busy, taken, retry);
        assert_eq!(saved.changes(), Change::Disk.bit() | Change::Edit.bit(), "both are still to be saved");

        // The flow has ended: the next attempt gets a delta, which becomes the saved state. An
        // edit made during that capture stays logged.
        let after = retry + BUSY_RETRY;
        assert!(saved.refresh_due(after));
        let taken = saved.begin_refresh();
        saved.note_change(Change::Edit);
        saved.store(&[4, 5, 6]);
        saved.refresh_ended(Refresh::Taken(StateTiming::default()), taken, after);
        assert_eq!(*saved.text(), encode_base64(&[4, 5, 6]));
        assert_eq!(saved.changes(), Change::Edit.bit(), "the change made during the capture");
    }

    /// A failed refresh keeps its changes and is not asked again within [`FAILED_RETRY`].
    #[test]
    fn a_failed_refresh_waits_out_the_retry() {
        let saved = SavedState::default();
        saved.note_change(Change::Patch);
        let t0 = Instant::now() + SETTLE;
        let taken = saved.begin_refresh();
        saved.refresh_ended(Refresh::Failed, taken, t0);
        assert_eq!(saved.changes(), Change::Patch.bit());
        assert!(!saved.refresh_due(t0 + Duration::from_secs(10)));
        assert!(saved.refresh_due(t0 + FAILED_RETRY));
    }

    #[test]
    fn a_saved_delta_is_served_as_encoded_text() {
        let saved = SavedState::default();
        assert!(saved.text().is_empty());
        saved.store(&[1, 2, 3, 4]);
        assert_eq!(*saved.text(), encode_base64(&[1, 2, 3, 4]));
    }
}
