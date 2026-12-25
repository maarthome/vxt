//! The output mute a load holds: the plugin silences its output while any hold is alive.
//!
//! A [`LoadMute`] counts [`LoadHold`]s. [`crate::Engine::start`] takes one that the worker keeps
//! until the OS runs and the first audio is queued, and the worker takes one for each kind of load
//! under way (a flow through the OS's Disk screens, a `.p00` load, a `.syx` file, a PC card
//! operation). A load's hold outlasts the load by a short settle in emulated time, and then until
//! the audio thread has played every frame made before it ended: the ring lags the worker, so the
//! audio of the load's last moments is still queued when the worker sees it end.
//!
//! Every hold ends when it is dropped, so a hold cannot outlive the worker that keeps it: a stop, an
//! error or a panic drops it with the rest of the worker's state. The audio thread reads
//! [`LoadMute::is_held`], one atomic load: no lock, no allocation.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use machine::dsp::CPU_HZ;

/// Counts the loads under way. Clones share the count.
#[derive(Clone, Debug, Default)]
pub struct LoadMute(Arc<AtomicU32>);

impl LoadMute {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Hold the mute until the returned hold is dropped.
    pub fn hold(&self) -> LoadHold {
        self.0.fetch_add(1, Ordering::AcqRel);
        LoadHold(self.clone())
    }

    /// Whether any hold is alive. Safe on the audio thread: one atomic load.
    #[must_use]
    pub fn is_held(&self) -> bool {
        self.0.load(Ordering::Acquire) > 0
    }
}

/// Two configurations run the same mute when they share its count.
impl PartialEq for LoadMute {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Keeps a [`LoadMute`] held while it lives.
#[derive(Debug)]
#[must_use = "the mute ends when the hold is dropped"]
pub struct LoadHold(LoadMute);

impl Drop for LoadHold {
    fn drop(&mut self) {
        // Never below zero, whatever happens: a count that wrapped would mute for good.
        let count = &self.0.0;
        let mut n = count.load(Ordering::Acquire);
        while let Err(now) = count.compare_exchange_weak(n, n.saturating_sub(1), Ordering::AcqRel, Ordering::Acquire) {
            n = now;
        }
    }
}

/// The kinds of load the worker holds the mute for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Load {
    /// A flow through the OS's Disk screens is queued or running.
    Flow,
    /// `.p00` patches were written into their slots and the patch selected.
    Patches,
    /// A `.syx` file's messages are being sent.
    SysexFile,
    /// A PC card operation (insert, eject, new card) is queued or running.
    Card,
}

const LOADS: usize = 4;

impl Load {
    const fn index(self) -> usize {
        match self {
            Self::Flow => 0,
            Self::Patches => 1,
            Self::SysexFile => 2,
            Self::Card => 3,
        }
    }
}

/// How long a load's hold stays after the load has ended, in machine cycles: the OS takes a moment
/// to act on its last step (a Program Change, the last `SysEx` message, a card it has just seen).
pub(crate) const SETTLE_CYCLES: u64 = CPU_HZ / 10;

/// A load that is under way, or ended less than [`SETTLE_CYCLES`] ago.
struct Running {
    hold: LoadHold,
    /// The machine cycle at which the load was last seen idle, while it is settling.
    idle_since: Option<u64>,
}

/// The worker's holds (see the module docs). Each kind of load has one hold while it runs; a load
/// that has settled hands its hold on until the audio of its last moments has been played.
pub(crate) struct LoadHolds {
    mute: LoadMute,
    /// The engine is starting: held until the first audio is queued (see [`LoadHolds::started`]).
    boot: Option<LoadHold>,
    running: [Option<Running>; LOADS],
    /// Holds of loads that have settled, each with the count of frames the worker had queued by
    /// then: kept until the audio thread has played that many.
    ending: Vec<(LoadHold, u64)>,
}

impl LoadHolds {
    /// The holds of an engine that is starting, taking over its start hold.
    pub(crate) fn starting(boot: LoadHold) -> Self {
        Self { mute: boot.0.clone(), boot: Some(boot), running: [const { None }; LOADS], ending: Vec::with_capacity(LOADS) }
    }

    /// The OS runs and the first audio is queued: the start hold ends.
    pub(crate) fn started(&mut self) {
        self.boot = None;
    }

    /// A `load` has been asked for: it holds the mute from now, even if it ends before the next
    /// [`LoadHolds::note`] (a flow that needs no screen, a `.p00` whose Program Change goes out at once).
    pub(crate) fn begin(&mut self, load: Load) {
        self.note(load, true, 0, 0);
    }

    /// Note whether `load` is under way at machine cycle `now`, with `queued` frames made so far.
    pub(crate) fn note(&mut self, load: Load, busy: bool, now: u64, queued: u64) {
        let slot = &mut self.running[load.index()];
        match slot {
            None if busy => *slot = Some(Running { hold: self.mute.hold(), idle_since: None }),
            None => {}
            Some(running) if busy => running.idle_since = None,
            Some(running) => {
                let since = *running.idle_since.get_or_insert(now);
                if now.saturating_sub(since) >= SETTLE_CYCLES
                    && let Some(done) = slot.take()
                {
                    self.ending.push((done.hold, queued));
                }
            }
        }
    }

    /// The audio thread has played `played` frames: the holds of loads whose audio is all played end.
    pub(crate) fn played(&mut self, played: u64) {
        self.ending.retain(|(_, until)| played < *until);
    }

    /// Whether this worker holds the mute for anything.
    #[cfg(test)]
    fn holds(&self) -> bool {
        self.boot.is_some() || self.running.iter().any(Option::is_some) || !self.ending.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hold_mutes_until_it_is_dropped_and_holds_nest() {
        let mute = LoadMute::new();
        assert!(!mute.is_held());
        let a = mute.hold();
        assert!(mute.is_held());
        let b = mute.clone().hold();
        drop(a);
        assert!(mute.is_held(), "the second load still runs");
        drop(b);
        assert!(!mute.is_held(), "both ended");
    }

    #[test]
    fn the_start_hold_ends_once_the_engine_has_started() {
        let mute = LoadMute::new();
        let mut holds = LoadHolds::starting(mute.hold());
        assert!(mute.is_held());
        holds.started();
        assert!(!mute.is_held());
        let mut holds = LoadHolds::starting(mute.hold());
        holds.note(Load::Flow, true, 0, 0);
        drop(holds);
        assert!(!mute.is_held(), "a worker that stops drops every hold it keeps");
    }

    /// A load holds the mute while it runs, for the settle after it, and until the audio made by
    /// then has been played; a load that starts again while settling keeps its one hold.
    #[test]
    fn a_load_holds_past_its_end_until_its_audio_is_played() {
        let mute = LoadMute::new();
        let mut holds = LoadHolds::starting(mute.hold());
        holds.started();
        holds.note(Load::Flow, true, 1_000, 500);
        assert!(mute.is_held());
        holds.note(Load::Flow, false, 2_000, 600);
        holds.note(Load::Flow, true, 2_000 + SETTLE_CYCLES / 2, 650);
        holds.note(Load::Flow, false, 3_000, 700);
        holds.note(Load::Flow, false, 3_000 + SETTLE_CYCLES - 1, 800);
        assert!(holds.running[Load::Flow.index()].is_some(), "still settling");
        holds.note(Load::Flow, false, 3_000 + SETTLE_CYCLES, 900);
        assert!(holds.running[Load::Flow.index()].is_none(), "settled");
        holds.played(899);
        assert!(mute.is_held(), "the last frame of the load is still queued");
        holds.played(900);
        assert!(!mute.is_held(), "its audio has been played");
        assert!(!holds.holds());
    }

    /// A load that starts and ends between two notes still holds the mute for its settle.
    #[test]
    fn a_load_that_ends_at_once_still_holds_the_mute() {
        let mute = LoadMute::new();
        let mut holds = LoadHolds::starting(mute.hold());
        holds.started();
        holds.begin(Load::Patches);
        holds.note(Load::Patches, false, 5_000, 100);
        holds.played(100);
        assert!(mute.is_held(), "settling");
        holds.note(Load::Patches, false, 5_000 + SETTLE_CYCLES, 120);
        holds.played(119);
        assert!(mute.is_held());
        holds.played(120);
        assert!(!mute.is_held());
    }

    #[test]
    fn overlapping_loads_keep_the_mute_until_both_end() {
        let mute = LoadMute::new();
        let mut holds = LoadHolds::starting(mute.hold());
        holds.started();
        holds.note(Load::Card, true, 0, 0);
        holds.note(Load::SysexFile, true, 10, 0);
        holds.note(Load::Card, false, 20, 0);
        holds.note(Load::Card, false, 20 + SETTLE_CYCLES, 0);
        holds.played(0);
        assert!(mute.is_held(), "the file is still being sent");
        holds.note(Load::SysexFile, false, 30, 0);
        holds.note(Load::SysexFile, false, 30 + SETTLE_CYCLES, 0);
        holds.played(0);
        assert!(!mute.is_held());
    }

    #[test]
    fn a_count_never_drops_below_zero() {
        let mute = LoadMute::new();
        let hold = mute.hold();
        mute.0.store(0, Ordering::Release);
        drop(hold);
        assert!(!mute.is_held(), "an extra release does not wrap the count");
        let _again = mute.hold();
        assert!(mute.is_held());
    }
}
