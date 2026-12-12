//! The worker thread: obtains a machine at the play screen (snapshot or boot), then keeps the
//! ring filled with DSP frames and applies queued MIDI at the right cycle.

use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use machine::Machine;
use machine::dsp::{CPU_HZ, SAMPLE_RATE};

use crate::controllers::CONTROLLER_SETTLE_CYCLES;
use crate::disk::DiskWorker;
use crate::flow::{FlowRunner, Restored};
use crate::card_sysex::{self, CardImage, Model, PatchNames, SysexOutbox, SysexParser};
use crate::cache;
use crate::engine::{CardMode, Config, Options, PanelInput, Status};
use crate::framebuffer::Framebuffer;
use crate::load_mute::{Load, LoadHold, LoadHolds};
use crate::p00::{PatchFile, PatchLoadResult};
use crate::pc_card::CardSlot;
use crate::port::TimedMidi;
use crate::setup;
use crate::shared::Shared;
use crate::state::{self, RestoreReport, StateQueue, StateRequest};
use crate::synth_state::{self, SynthState};

/// Full scale of a DSP output word: the chip's 24-bit sample sits in the top 24 bits of the
/// 32-bit word (`GRAM << 8`), so full scale is 2^31. (2^28 is the scale of the pre-DSP voice
/// slots, not of the DSP output; using it here made the output 18 dB too hot and clipped.)
const FULL_SCALE: f32 = 2_147_483_648.0;
/// Cycles per boot step; the stop flag is checked between steps.
const BOOT_STEP_CYCLES: u64 = 100_000_000;
/// Settle time after a forwarded Program Change before the card is asked for its patch: 100 ms.
const PATCH_SETTLE_CYCLES: u64 = CPU_HZ / 10;
/// How often a VC card's temporary area is read again while nothing else is queued, so the image
/// follows patch changes from the host's MIDI and edits made on the firmware's own screen.
const CARD_REFRESH_CYCLES: u64 = CPU_HZ * 3 / 2;
/// Sleep when the ring is full.
const IDLE_SLEEP: Duration = Duration::from_micros(500);
/// The longest the worker produces audio without a pass of its main loop, which takes the panel's
/// and the host's messages and moves the disk and the flows on. A host that pulls faster than the
/// machine runs keeps the ring short of its fill, so without this limit nothing was served for as
/// long as the underruns lasted, and a disk operation ran out of time waiting.
const SERVE_EVERY: Duration = Duration::from_millis(5);
/// Framebuffer publishing interval (~60 Hz for snappy HD & LCD responsiveness).
const FB_INTERVAL: Duration = Duration::from_millis(16);
/// How often the native DSP's counters are published.
const DSP_INTERVAL: Duration = Duration::from_millis(250);
/// Time the firmware gets to answer the last `SysEx` sent, after it has been sent: 100 ms.
const REPLY_CYCLES: u64 = CPU_HZ / 10;
/// How long, from the card's start, the worker keeps giving the machine time while stored patch
/// names are still missing: 10 s. The firmware answers the 64 name requests more slowly than they
/// are sent, so its replies trail the last request by about a second.
const NAMES_CYCLES: u64 = CPU_HZ * 10;
/// How long the ring must have stayed full before the host is taken to have stopped pulling audio.
/// While the host is stopped, queued card work still needs machine time, so the worker runs it.
const HOST_IDLE_AFTER: Duration = Duration::from_millis(250);

/// Extra external input frames kept beyond one chunk's worth, so a chunk never runs short of input.
const EXT_INPUT_MARGIN_FRAMES: usize = 256;

/// Compile threads once the warm-up queue has drained. Two threads drain the warm list at start (one
/// thread tripled the startup dropout at the Lowest buffer); after that one thread spreads the
/// program-change compile bursts out, which lowers the process's CPU peaks.
const STEADY_COMPILE_THREADS: usize = 1;

/// A MIDI message with the machine cycle at which it takes effect.
struct Scheduled {
    cycle: u64,
    msg: TimedMidi,
}

/// What the audio side and the editor send to the worker.
pub(crate) struct Inputs<'a> {
    pub in_frames: &'a mut rtrb::Consumer<[f32; 2]>,
    pub midi: &'a mut rtrb::Consumer<TimedMidi>,
    pub panel: &'a mpsc::Receiver<PanelInput>,
    pub state: &'a mpsc::Receiver<StateRequest>,
}

/// Worker entry point. Errors become `Status::Failed`.
pub(crate) fn run(
    config: &Config,
    shared: &Arc<Shared>,
    stop: &AtomicBool,
    frames: &mut rtrb::Producer<[f32; 2]>,
    inputs: &mut Inputs<'_>,
    ring_capacity: usize,
    boot: LoadHold,
) {
    let started = Instant::now();
    // Dropped with everything else here when the worker ends, however it ends.
    let mut holds = LoadHolds::starting(boot);
    // The card's file is read on a helper thread while the machine is loaded.
    let mut card_slot = CardSlot::new(config.pc_card.clone());
    card_slot.publish(&shared.card_status, &shared.card_results);
    if config.pc_card.is_some() {
        shared.card_pending_in.fetch_sub(1, Ordering::AcqRel);
    }
    let outcome = (|| -> Result<()> {
        let hash = cache::hash_file(&config.package)
            .with_context(|| format!("hashing {}", config.package.display()))?;
        fs::create_dir_all(&config.cache_dir)
            .with_context(|| format!("creating {}", config.cache_dir.display()))?;
        let base_snap = cache::snapshot_path_for(&config.cache_dir, &hash, CardMode::VSynth);
        let snap = cache::snapshot_path_for(&config.cache_dir, &hash, config.card);
        // A saved state is rebuilt on the cached boot snapshot (booted first if the cache has none).
        // When it cannot be used, the engine starts as it would without one, and says why.
        let restored = match config.restore.as_deref() {
            None => None,
            Some(delta) => {
                if !snap.is_file() && boot_card(config, shared, stop, &base_snap, &snap)?.is_none() {
                    return Ok(());
                }
                Some(state::restore(delta, &hash, &snap))
            }
        };
        let (mut m, from_cache, report) = match restored {
            Some(Ok(m)) => (m, true, RestoreReport::Restored),
            other => {
                let report = match other {
                    Some(Err(reason)) => RestoreReport::Fresh(reason),
                    _ => RestoreReport::NotRequested,
                };
                let cached = if snap.is_file() {
                    shared.set_status(Status::LoadingSnapshot);
                    Machine::load_state(&snap).ok()
                } else {
                    None
                };
                match cached {
                    Some(m) => (m, true, report),
                    None => match boot_card(config, shared, stop, &base_snap, &snap)? {
                        Some(m) => (m, false, report),
                        None => return Ok(()),
                    },
                }
            }
        };
        let mut peek = None;
        if report == RestoreReport::Restored {
            state::resume(&mut m, &config.options).map_err(anyhow::Error::msg)?;
            state::release_held_notes(&mut m);
            peek = RestorePeek::start(config, &hash, &snap, &m);
        } else {
            prepare(&mut m, &config.options)?;
        }
        // Only run V-Synth warm-up script for V-Synth 2.0 (VC-1 and VC-2 have distinct firmware code).
        if config.card == CardMode::VSynth {
            crate::warm::warm_up(&mut m, &config.options, &config.cache_dir, &hash, stop);
        }
        if stop.load(Ordering::Relaxed) {
            return Ok(());
        }
        let learner = (config.card == CardMode::VSynth && config.options.warm_jit)
            .then(|| Learner::new(crate::warm::learned_path(&config.cache_dir, &hash), &m));
        // Publish static catalog (512 patches + PCM waveforms), initial live synth state, and an
        // initial 320×240 LCD frame before reporting Ready so frame 1 is instantaneous in both skins.
        let mut synth_sync = SynthSync::init(&m, shared, &config.framebuffer);
        let mut card = CardSync::new(config.card);
        let origin = m.cycles;
        state::prepare(&m, shared);
        shared.set_restore(report);
        shared.set_status(Status::Ready { from_cache, elapsed: started.elapsed() });
        let ring = Ring {
            capacity: ring_capacity,
            target: config.options.target_fill_frames,
            preroll: config.options.preroll_frames,
            max_target: config.options.max_fill_frames.max(config.options.target_fill_frames),
        };
        let state_queue =
            StateQueue { rx: inputs.state, package: hash.clone(), snap: snap.clone(), spare: &shared.state_buffer, threads: &shared.delta_threads, parked: &shared.parked_buffers };
        let queues = Queues {
            frames,
            in_frames: &mut *inputs.in_frames,
            midi: &mut *inputs.midi,
            panel: inputs.panel,
            state: state_queue,
        };
        play(&mut m, origin, config, shared, stop, queues, ring, &mut synth_sync, &mut card, &mut card_slot, &mut holds, learner, peek);
        // The card's last changes reach its file, and the file is released, before the engine ends.
        card_slot.shutdown(Some(&mut m));
        Ok(())
    })();
    card_slot.shutdown(None);
    card_slot.publish(&shared.card_status, &shared.card_results);
    if let Err(e) = outcome {
        shared.set_status(Status::Failed(format!("{e:#}")));
    }
}

/// The look at where the V-Synth OS of a machine just restored from `config.restore` is (see
/// [`crate::flow::peek_restored`]), taken on a helper thread (`vxt-peek`) while the worker starts
/// up, so it adds nothing to the start. It runs on a second machine restored from the same delta:
/// the worker's machine is not touched. Dropping it cancels the look and joins the thread.
struct RestorePeek {
    rx: mpsc::Receiver<Restored>,
    cancel: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl RestorePeek {
    /// Start the look, unless `m` runs a card OS (no DISK screens the flows know) or the thread
    /// cannot be started (then the state is left as it is, as before).
    fn start(config: &Config, hash: &str, snap: &Path, m: &Machine) -> Option<Self> {
        if config.card != CardMode::VSynth || !crate::synth_state::is_vsynth_os_active(m) {
            return None;
        }
        let delta = config.restore.clone()?;
        let (hash, snap) = (hash.to_owned(), snap.to_path_buf());
        // Without the JIT (compiling for one look costs more than it saves), with idle skipping.
        let options = Options { jit: false, ..config.options.clone() };
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let stop = Arc::clone(&cancel);
        let handle = std::thread::Builder::new()
            .name("vxt-peek".into())
            .spawn(move || {
                let _utility = crate::qos::set_utility();
                let _gone = tx.send(peek_copy(&delta, &hash, &snap, &options, &stop));
            })
            .ok()?;
        Some(Self { rx, cancel, handle: Some(handle) })
    }

    /// Where the OS was found, once the look has ended.
    fn poll(&mut self) -> Option<Restored> {
        let restored = match self.rx.try_recv() {
            Ok(restored) => restored,
            Err(mpsc::TryRecvError::Empty) => return None,
            Err(mpsc::TryRecvError::Disconnected) => Restored::Elsewhere,
        };
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        Some(restored)
    }
}

impl Drop for RestorePeek {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Restore `delta` again on a machine of its own and look where its OS is.
fn peek_copy(delta: &[u8], hash: &str, snap: &Path, options: &Options, cancel: &AtomicBool) -> Restored {
    let Ok(mut copy) = state::restore(delta, hash, snap) else { return Restored::Elsewhere };
    if state::resume(&mut copy, options).is_err() {
        return Restored::Elsewhere;
    }
    // Its audio is never heard: none is kept.
    copy.board.dsp.set_capture_limit(0);
    crate::flow::peek_restored(&mut copy, cancel)
}

/// Boot the requested card (`VSynth`, `Vc1`, or `Vc2`) and cache its snapshot atomically.
///
/// For `Vc1` (D-50) and `Vc2` (Vocal Designer), starts from the cached V-Synth 2.0 boot snapshot
/// (booting V-Synth first if not cached), opens the Live Switching screen via `Switch::Transform`,
/// touches the selected card tile, runs until the card's play screen settles, and caches the result.
fn boot_card(
    config: &Config,
    shared: &Shared,
    stop: &AtomicBool,
    base_snap: &Path,
    target_snap: &Path,
) -> Result<Option<Machine>> {
    if config.card == CardMode::VSynth {
        return boot(config, shared, stop, target_snap);
    }
    let mut m = if base_snap.is_file() {
        shared.set_status(Status::LoadingSnapshot);
        match Machine::load_state(base_snap) {
            Ok(m) => m,
            Err(_) => match boot(config, shared, stop, base_snap)? {
                Some(m) => m,
                None => return Ok(None),
            },
        }
    } else {
        match boot(config, shared, stop, base_snap)? {
            Some(m) => m,
            None => return Ok(None),
        }
    };
    prepare(&mut m, &config.options)?;
    m.set_block_timing(false);
    if m.board.model != machine::Model::VSynthXt {
        anyhow::bail!("VC-1 and VC-2 cards are only built into V-Synth XT OS packages");
    }

    // Step 1: Tap TRANSFORM to open the Live Switching screen.
    m.tap_switch(machine::panel::Switch::Transform);
    let t_menu = m.cycles + 80_000_000;
    m.run_cycles(t_menu);
    m.board.dsp.take_capture();
    if stop.load(Ordering::Relaxed) {
        return Ok(None);
    }

    // Step 2: Touch the target V-Card tile on the Live Switching screen.
    let (tx, ty) = match config.card {
        CardMode::Vc1 => (160.0, 135.0),
        CardMode::Vc2 => (263.0, 135.0),
        CardMode::VSynth => unreachable!(),
    };
    m.set_touch(tx, ty, true);
    let t_rel = m.cycles + 25_000_000;
    m.run_cycles(t_rel);
    m.set_touch(tx, ty, false);
    m.board.dsp.take_capture();

    // Step 3: Run until the card boots to its stable play screen (~3.2B-3.6B cycles).
    let switch_start = m.cycles;
    let vc_boot_cycles: u64 = match config.card {
        CardMode::Vc1 => 3_800_000_000,
        CardMode::Vc2 => 3_600_000_000,
        CardMode::VSynth => unreachable!(),
    };
    let step: u64 = 100_000_000;
    let mut last_vram = m.board.video.writes;
    let mut last_dma1 = m.board.soc.dmac.stats[1].completed;
    let mut quiet = 0u32;

    while m.cycles - switch_start < vc_boot_cycles {
        if stop.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let next = (m.cycles + step).min(switch_start + vc_boot_cycles);
        m.run_cycles(next);
        m.board.dsp.take_capture();

        let elapsed = m.cycles - switch_start;
        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss, reason = "a percentage")]
        let percent = (elapsed as f64 / vc_boot_cycles as f64 * 100.0).min(99.0) as f32;
        shared.set_status(Status::Booting { percent });

        // For VC-2 we can finish slightly early once DMA audio is steady and VRAM has settled.
        if config.card == CardMode::Vc2 && elapsed >= 2_400_000_000 {
            let vw = m.board.video.writes;
            let d1 = m.board.soc.dmac.stats[1].completed;
            let app_state = m.board.ram_value(0x080F_21B4, 4).unwrap_or(0);
            if app_state == 2 && d1.saturating_sub(last_dma1) > 50 && vw == last_vram {
                quiet += 1;
                if quiet >= 3 {
                    break;
                }
            } else {
                quiet = 0;
            }
            last_vram = vw;
            last_dma1 = d1;
        }
    }

    // The card is only booted if its OS replaced V-Synth. A missed touch or shifted timing leaves the
    // V-Synth OS (or a half-switched machine) running, which must never be cached under the card name.
    if crate::synth_state::is_vsynth_os_active(&m) {
        let card = match config.card {
            CardMode::Vc1 => "VC-1",
            CardMode::Vc2 => "VC-2",
            CardMode::VSynth => unreachable!(),
        };
        anyhow::bail!(
            "{card} did not start: the V-Synth OS is still running after the card switch \
             (the Live Switching tap may have missed)"
        );
    }

    let tmp = target_snap.with_extension("snap.tmp");
    m.save_state(&tmp).with_context(|| format!("writing {}", tmp.display()))?;
    fs::rename(&tmp, target_snap).with_context(|| format!("renaming snapshot to {}", target_snap.display()))?;
    m.set_block_timing(config.options.jit && config.options.jit_block_timing);
    Ok(Some(m))
}

/// Boot the package to the play screen and save the snapshot atomically (temp file, then rename).
/// Returns `None` if stopped first.
fn boot(config: &Config, shared: &Shared, stop: &AtomicBool, snap: &Path) -> Result<Option<Machine>> {
    let opts = &config.options;
    let pkg = vsynth_pkg::load(&config.package)
        .with_context(|| format!("loading {}", config.package.display()))?;
    let xt = matches!(pkg.model, vsynth_pkg::Model::VSynthXt);
    let nand = setup::nand_image(&pkg)?;
    let mut m = Machine::new(pkg.flash, setup::machine_model(pkg.model), xt.then_some(nand.raw));
    m.board.log_new_io = false;
    prepare(&mut m, opts)?;
    // Boots run in exact timing: the snapshot must not depend on when the compile threads install
    // code, because saved states are deltas against it (block timing resumes once it is written).
    m.set_block_timing(false);
    #[allow(clippy::cast_precision_loss, reason = "boot cycle counts stay far below 2^52")]
    let total = opts.boot_cycles.max(1) as f64;
    while m.cycles < opts.boot_cycles {
        if stop.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let target = (m.cycles + BOOT_STEP_CYCLES).min(opts.boot_cycles);
        m.run_cycles(target);
        m.board.dsp.take_capture();
        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss, reason = "a percentage")]
        #[allow(clippy::cast_precision_loss, reason = "a percentage")]
        let percent = (m.cycles as f64 / total * 100.0).min(100.0) as f32;
        shared.set_status(Status::Booting { percent });
    }
    let tmp = snap.with_extension("snap.tmp");
    m.save_state(&tmp).with_context(|| format!("writing {}", tmp.display()))?;
    fs::rename(&tmp, snap).with_context(|| format!("renaming snapshot to {}", snap.display()))?;
    m.set_block_timing(opts.jit && opts.jit_block_timing);
    Ok(Some(m))
}

/// Configure a machine at the play screen the way the engine runs it: idle skipping, JIT, native
/// DSP and the audio interrupt. Used for a booted machine and for a loaded snapshot alike, so both
/// start from the same state.
fn prepare(m: &mut Machine, opts: &Options) -> Result<()> {
    m.idle_skip = opts.idle_skip;
    m.idle_profile = false;
    if opts.jit && m.jit_stats().is_none() {
        m.enable_jit().map_err(|e| anyhow::anyhow!("enabling the JIT: {e}"))?;
    }
    if opts.jit {
        m.set_jit_async(opts.jit_async).map_err(|e| anyhow::anyhow!("the JIT compile thread: {e}"))?;
        m.set_block_timing(opts.jit_block_timing);
    }
    m.board.dsp_enabled = true;
    m.board.dsp.set_engine(opts.dsp_engine);
    m.board.irl_sources.clear();
    setup::enable_audio(m, opts.audio_period);
    m.board.audio_capture.clear();
    Ok(())
}

/// The queues the worker talks through.
struct Queues<'a> {
    frames: &'a mut rtrb::Producer<[f32; 2]>,
    in_frames: &'a mut rtrb::Consumer<[f32; 2]>,
    midi: &'a mut rtrb::Consumer<TimedMidi>,
    panel: &'a mpsc::Receiver<PanelInput>,
    state: StateQueue<'a>,
}

/// Ring geometry as the worker sees it.
#[derive(Clone, Copy)]
struct Ring {
    /// Exact capacity of the rtrb ring.
    capacity: usize,
    /// Fill the worker keeps queued once the audio side has started.
    target: usize,
    /// Fill that opens the audio side.
    preroll: usize,
    /// Largest fill the margin may grow to after underruns.
    max_target: usize,
}

/// An underrun grows the fill by what the audio side lacked, rounded up to a multiple of this.
const FILL_GROW_STEP: usize = 512;
/// The most one increase adds: a stall longer than this is not one a margin could ride out.
const FILL_GROW_MAX: usize = 1024;
/// The least time between two increases; what is lacked in between is added up.
const FILL_GROW_INTERVAL: Duration = Duration::from_millis(250);
/// The fill shrinks by this many frames at a time. A lower target moves the MIDI stamps back at
/// once while the machine is still ahead by the old fill, so a message stamped then is applied up
/// to one step late: 64 frames is 1.5 ms, which keeps notes in time.
const FILL_SHRINK_STEP: usize = 64;
/// After an isolated underrun the margin starts to shrink once there has been none for this long.
/// The host is told the setting's latency, so the margin is audio (and notes) played later than
/// the host compensates for: it is kept no longer than it takes to see the underruns have stopped.
const FILL_RETURN_AFTER: Duration = Duration::from_secs(2);
/// Then it shrinks a step this often: 2,560 frames a second, so a margin of 1,536 frames is gone
/// in 0.6 s.
const FILL_RETURN_EVERY: Duration = Duration::from_millis(25);
/// While underruns keep coming (chronic), the margin starts to shrink only after this long without
/// one, so a machine that is too slow for the setting does not glitch again each time it returns.
const FILL_DECAY_AFTER: Duration = Duration::from_secs(15);
/// Then it shrinks a step this often: 256 frames per 15 s.
const FILL_DECAY_EVERY: Duration = Duration::from_millis(3750);
/// After a pre-buffered capture the pre-buffer goes back by this many frames at a time. Like the
/// margin's return it only makes the worker wait (no frame is dropped), and a step moves the MIDI
/// stamps back by 0.7 ms at most, so notes sent meanwhile keep their spacing.
const PREBUFFER_RETURN_STEP: usize = 32;
/// And this often: 4,096 frames in 0.9 s.
const PREBUFFER_RETURN_EVERY: Duration = Duration::from_millis(7);
/// Frames a capture keeps beyond its expected pause and a host callback: 5 ms, for a pause a
/// little longer than the longest recent one.
const CAPTURE_SLACK: usize = 221;
/// Frames beyond a host callback below which a capture gives way: 2 ms. The encode looks every
/// tenth of a millisecond, so the host still has its next callback's worth when the pause ends.
const CAPTURE_FLOOR: usize = 88;
/// Separate underrun episodes within `CHRONIC_WINDOW` that make the underruns chronic.
const CHRONIC_EPISODES: usize = 3;
/// See `CHRONIC_EPISODES`.
const CHRONIC_WINDOW: Duration = Duration::from_secs(30);
/// An episode this soon after a chronic margin came back is chronic again at once, so a slow
/// machine does not cycle between a quick return and new glitches.
const CHRONIC_RELAPSE: Duration = Duration::from_mins(1);

/// The fill the worker keeps queued: the host's setting, plus what it has added to ride out
/// underruns. Pure bookkeeping, so the steps can be tested without an engine.
///
/// A lower target only makes the worker wait: the frames already queued are all played, the ring
/// just drains to the new target before the worker makes more. Nothing is dropped or skipped.
/// A state capture paused the machine, and the ring has not held the target on two looks in a row
/// since: what the audio side lacks meanwhile is the pause's, not a want of margin, so it neither
/// grows the fill nor counts as an episode (it still holds off the shrinking). The second look
/// takes in an underrun of the pause counted just after the first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pause {
    /// No pause to make up.
    No,
    /// The ring has not held the target since the pause.
    Short,
    /// The last look found it held; the next that does ends the pause.
    Held,
}

struct FillControl {
    /// The host's setting; the fill never shrinks below it.
    base: usize,
    /// The fill kept now.
    target: usize,
    /// Largest fill the ring can hold.
    max: usize,
    /// Frames the audio side lacked since the last increase.
    shortfall: usize,
    /// Whether a state capture's pause is still being made up (see `Pause`).
    paused: Pause,
    /// The ring has held the target since the last increase. Until it has, the machine is still
    /// short of the margin it has, and a larger one would not be reached either: underruns then
    /// neither add up nor grow the fill, so a long stall is one increase, not one per interval.
    filled: bool,
    last_grow: Instant,
    /// When the last underrun was seen (or the fill last grew).
    quiet_since: Instant,
    last_shrink: Instant,
    /// When the last separate underrun episodes began, newest first. An increase starts a new
    /// episode when the one before it is at least `FILL_RETURN_AFTER` old.
    episodes: [Option<Instant>; CHRONIC_EPISODES],
    /// Underruns keep coming: the margin shrinks slowly, and is kept until it is back at the base.
    chronic: bool,
    /// When a chronic margin last came back to the base (see `CHRONIC_RELAPSE`).
    left_chronic: Option<Instant>,
    /// Frames kept beyond the target for a capture's pause (see `FillControl::prebuffer`).
    boost: usize,
    last_boost_step: Instant,
}

impl FillControl {
    fn new(base: usize, max: usize, now: Instant) -> Self {
        let base = base.min(max);
        Self {
            base,
            target: base,
            max,
            shortfall: 0,
            paused: Pause::No,
            filled: true,
            last_grow: now,
            quiet_since: now,
            last_shrink: now,
            episodes: [None; CHRONIC_EPISODES],
            chronic: false,
            left_chronic: None,
            boost: 0,
            last_boost_step: now,
        }
    }

    /// A state capture paused the machine (see `paused`).
    fn capture_paused(&mut self) {
        self.paused = Pause::Short;
    }

    /// The fill the worker keeps now: the target and the pre-buffer, within the ring.
    fn goal(&self) -> usize {
        (self.target + self.boost).min(self.max)
    }

    /// What a capture expected to pause the machine for `pause` needs queued beyond the target:
    /// its floor (`capture_floor`) plus the pause in frames and `CAPTURE_SLACK`, less the target,
    /// so the pause ends with the floor still queued. At most `PREBUFFER` (a note played meanwhile
    /// is at most that late) and the ring. Saturates: any pause and pull give an answer.
    fn capture_boost(&self, pause: Duration, pull: usize) -> usize {
        // `as` saturates a float too large for the type.
        let pause = (pause.as_secs_f64() * crate::ENGINE_RATE).ceil() as usize;
        capture_floor(pull, self.target)
            .saturating_add(pause)
            .saturating_add(CAPTURE_SLACK)
            .saturating_sub(self.target)
            .min(crate::state::PREBUFFER)
            .min(self.max - self.target)
    }

    /// The fill a capture waits for before it pauses the machine (see `capture_boost`).
    fn capture_goal(&self, pause: Duration, pull: usize) -> usize {
        self.target + self.capture_boost(pause, pull)
    }

    /// One look at the pre-buffer: raised to the `wanted` boost while a capture waits for it (never
    /// lowered then), then taken back a step every `PREBUFFER_RETURN_EVERY`. It is apart from the
    /// margin: an underrun neither raises it nor holds its return.
    fn prebuffer(&mut self, wanted: Option<usize>, now: Instant) {
        if let Some(boost) = wanted {
            self.boost = self.boost.max(boost).min(self.max - self.target);
            self.last_boost_step = now;
        } else if self.boost > 0 && now.duration_since(self.last_boost_step) >= PREBUFFER_RETURN_EVERY {
            self.boost = self.boost.saturating_sub(PREBUFFER_RETURN_STEP);
            self.last_boost_step = now;
        }
    }

    /// The host changed its setting. A higher setting lifts the fill to it at once; a lower one
    /// drops what underruns had added too, since the host asked for less latency.
    fn set_base(&mut self, base: usize) {
        let base = base.min(self.max);
        if base != self.base {
            self.target = if base > self.base { self.target.max(base) } else { base };
            self.base = base;
            self.chronic &= self.target > self.base;
        }
    }

    /// One look at the audio side. `lacked` is how many frames it was short since the last look;
    /// `held` whether the ring holds the target now. An underrun grows the fill by what was
    /// missing, rounded up to a step, at most once per `FILL_GROW_INTERVAL` (what is missing in
    /// between is added up) and only once the ring has held the grown target (see `filled`); a
    /// quiet spell shrinks it: quickly after an isolated underrun, slowly while they keep coming.
    ///
    /// `counts` is false for underruns that are not for want of margin: before the audio side has
    /// started, and while the JIT is compiling (the first notes after a start, or a sound that
    /// runs new code, stall the machine for a moment whatever the fill). Those neither grow the
    /// fill nor count as an episode; they only hold off the shrinking.
    fn step(&mut self, lacked: usize, counts: bool, held: bool, now: Instant) {
        self.filled |= held;
        if counts && self.filled && self.paused == Pause::No {
            self.shortfall += lacked;
        }
        self.paused = match (self.paused, held) {
            (Pause::No, _) | (Pause::Held, true) => Pause::No,
            (_, true) => Pause::Held,
            (_, false) => Pause::Short,
        };
        if lacked > 0 {
            self.quiet_since = now;
        }
        if self.shortfall > 0 {
            if now.duration_since(self.last_grow) >= FILL_GROW_INTERVAL {
                self.note_episode(now);
                let by = (self.shortfall.div_ceil(FILL_GROW_STEP).max(1) * FILL_GROW_STEP).min(FILL_GROW_MAX);
                self.target = (self.target + by).min(self.max);
                self.shortfall = 0;
                self.filled = false;
                self.last_grow = now;
                self.quiet_since = now;
                // No margin (the ring is full at the base): nothing for chronic to keep.
                self.chronic &= self.target > self.base;
            }
            return;
        }
        if self.target <= self.base {
            return;
        }
        let (after, every) =
            if self.chronic { (FILL_DECAY_AFTER, FILL_DECAY_EVERY) } else { (FILL_RETURN_AFTER, FILL_RETURN_EVERY) };
        if now.duration_since(self.quiet_since) >= after && now.duration_since(self.last_shrink) >= every {
            self.last_shrink = now;
            self.target = self.target.saturating_sub(FILL_SHRINK_STEP).max(self.base);
            if self.chronic && self.target == self.base {
                self.chronic = false;
                self.left_chronic = Some(now);
            }
        }
    }

    /// An increase at `now`: the start of a new episode unless the last one grew a moment ago.
    /// Enough episodes close together make the underruns chronic, and so does one soon after a
    /// chronic margin came back.
    fn note_episode(&mut self, now: Instant) {
        if self.episodes[0].is_some() && now.duration_since(self.last_grow) < FILL_RETURN_AFTER {
            return;
        }
        self.episodes.rotate_right(1);
        self.episodes[0] = Some(now);
        let close = self.episodes[CHRONIC_EPISODES - 1].is_some_and(|first| now.duration_since(first) < CHRONIC_WINDOW);
        let relapse = self.left_chronic.is_some_and(|left| now.duration_since(left) < CHRONIC_RELAPSE);
        if close || relapse {
            self.chronic = true;
        }
    }
}

/// Whether the JIT is warming up: within `WARM_UP` of the start, it has blocks queued for its
/// compile threads and has installed one lately. Underruns then are the machine running
/// interpreted code, not a lack of margin. A compile thread that stopped (blocks queued, none
/// installed for `COMPILE_STALL`) does not count, and nothing counts after `WARM_UP`, so neither a
/// stuck thread nor a JIT that keeps compiling can keep underruns from growing the fill.
struct CompileWatch {
    pending: usize,
    progress: Instant,
    start: Instant,
}

/// See `CompileWatch`.
const COMPILE_STALL: Duration = Duration::from_secs(2);
/// See `CompileWatch`. The warm-up after a start, measured: its underruns end within about 2 s of
/// the audio side opening.
const WARM_UP: Duration = Duration::from_secs(10);

impl CompileWatch {
    /// A watch from `now`; [`CompileWatch::restart`] moves the start to the audio side opening.
    fn new(now: Instant) -> Self {
        Self { pending: 0, progress: now, start: now }
    }

    /// The warm-up counts from `now` (the audio side has just opened).
    fn restart(&mut self, now: Instant) {
        self.start = now;
        self.progress = now;
    }

    /// The JIT's queue holds `pending` blocks at `now`.
    fn warming(&mut self, pending: usize, now: Instant) -> bool {
        if pending == 0 || pending < self.pending {
            self.progress = now;
        }
        self.pending = pending;
        pending > 0 && now.duration_since(self.progress) < COMPILE_STALL && now.duration_since(self.start) < WARM_UP
    }
}

/// Live synth state & LCD publisher owned by the worker thread.
///
/// Reads bit-packed synth parameters directly from `m.board.xt_ram` (~50 µs, zero firmware GUI
/// hooks, zero JIT stop PCs) and only renders the `320×240` VRAM framebuffer when the LCD skin is
/// active or a non-V-Synth OS (such as VC-1 or VC-2) is running.
struct SynthSync {
    last_state: Option<SynthState>,
    generation: u64,
    was_hd: bool,
}

impl SynthSync {
    fn init(m: &Machine, shared: &Shared, fb: &Framebuffer) -> Self {
        Self::refresh_catalog(m, shared);
        // Seed initial 320×240 VRAM frame so switching to LCD skin (or VC cards) shows immediately.
        if let Ok(mut buf) = shared.framebuffer.lock() {
            buf.resize(fb.pixels(), 0);
            m.board.video.render(&mut buf, fb.width, fb.height, fb.base, fb.stride);
        }
        let mut sync = Self {
            last_state: None,
            generation: 0,
            was_hd: shared.hd_enabled.load(Ordering::Relaxed),
        };
        sync.publish_synth(m, shared);
        sync
    }

    /// Read the static patch and waveform catalog from the machine and publish it. Run at start, and
    /// again after a `.syx` load on the V-Synth, since the load can change the patches it lists.
    fn refresh_catalog(m: &Machine, shared: &Shared) {
        let catalog = Arc::new(synth_state::read_catalog(m));
        if let Ok(mut cat) = shared.synth_catalog.lock() {
            *cat = Some(catalog);
        }
    }

    fn publish_synth(&mut self, m: &Machine, shared: &Shared) -> bool {
        match SynthState::read_from_machine(m) {
            Some(mut current) => {
                let changed = self.last_state.as_ref().is_none_or(|prev| !prev.same_params(&current));
                if changed {
                    self.generation = self.generation.wrapping_add(1).max(1);
                    current.generation = self.generation;
                    if let Ok(mut slot) = shared.synth_state.lock() {
                        *slot = Some(current.clone());
                    }
                    self.last_state = Some(current);
                }
                true
            }
            None => {
                if self.last_state.take().is_some()
                    && let Ok(mut slot) = shared.synth_state.lock()
                {
                    *slot = None;
                }
                false
            }
        }
    }
}

/// How often the worker saves the learned warm list while playing, when the JIT has compiled anything
/// since the last save; once more when the engine stops.
const LEARN_EVERY: Duration = Duration::from_mins(1);

/// Saves the live JIT's entry points for the next start's warm-up (`warm::save_learned`).
struct Learner {
    path: PathBuf,
    last: Instant,
    compiled: u64, // jit.stats.compiled at the last save
    writer: Option<std::thread::JoinHandle<()>>,
}

impl Learner {
    fn new(path: PathBuf, m: &Machine) -> Self {
        let compiled = m.jit.as_ref().map_or(0, |jit| jit.stats.compiled);
        Self { path, last: Instant::now(), compiled, writer: None }
    }

    /// Start a save in the background if it is due and the JIT has compiled since the last one.
    fn step(&mut self, m: &Machine) {
        if self.last.elapsed() < LEARN_EVERY {
            return;
        }
        self.last = Instant::now();
        if self.writer.as_ref().is_some_and(|h| !h.is_finished()) {
            return;
        }
        let Some(jit) = m.jit.as_ref() else {
            return;
        };
        if jit.stats.compiled == self.compiled {
            return;
        }
        let keys = jit.block_keys();
        self.compiled = jit.stats.compiled;
        let path = self.path.clone();
        // A failed save only means the next start compiles those blocks live.
        let spawned = std::thread::Builder::new().name("vxt-learn".into()).spawn(move || {
            let _ = crate::warm::save_learned(&path, keys);
        });
        if let Ok(handle) = spawned {
            self.writer = Some(handle);
        }
    }

    /// Wait for a running save, then save again if the JIT has compiled since the last one.
    fn finish(mut self, m: &Machine) {
        if let Some(handle) = self.writer.take() {
            let _ = handle.join();
        }
        let Some(jit) = m.jit.as_ref() else {
            return;
        };
        if jit.stats.compiled != self.compiled {
            let _ = crate::warm::save_learned(&self.path, jit.block_keys());
        }
    }
}

impl Drop for Learner {
    /// A worker that unwinds past `finish` still waits for a save in progress.
    fn drop(&mut self) {
        if let Some(handle) = self.writer.take() {
            let _ = handle.join();
        }
    }
}

/// Keep the ring filled until stopped. Produces whole chunks until the ring reaches the target
/// fill, then sleeps briefly; the audio side drains it at the sample rate. A run of production
/// lasts at most `SERVE_EVERY`: between runs the main loop takes the panel's and the host's
/// messages and moves the disk and the flows on, even while the ring stays short of its target.
#[allow(clippy::too_many_arguments, reason = "internal worker loop state")]
fn play(
    m: &mut Machine,
    mut origin: u64,
    config: &Config,
    shared: &Arc<Shared>,
    stop: &AtomicBool,
    queues: Queues<'_>,
    ring: Ring,
    synth_sync: &mut SynthSync,
    card: &mut CardSync,
    card_slot: &mut CardSlot,
    holds: &mut LoadHolds,
    mut learner: Option<Learner>,
    mut peek: Option<RestorePeek>,
) {
    let Queues { frames, in_frames, midi, panel, state } = queues;
    let opts = &config.options;
    let mut pending: VecDeque<Scheduled> = VecDeque::new();
    let mut last_fb: Option<Instant> = None;
    let mut last_dsp: Option<Instant> = None;
    let mut prerolled = false;
    // Set once the compile threads have been narrowed to `STEADY_COMPILE_THREADS`.
    let mut narrowed = false;
    // When the ring last became full without the worker having to make audio. `None` while the
    // worker is producing audio.
    let mut full_since: Option<Instant> = None;
    // The fill the worker keeps. It grows after each underrun (the host is then short of frames
    // and a longer margin absorbs the next slow chunk) and shrinks back when the audio is quiet.
    let mut fill = FillControl::new(ring.target, ring.max_target, Instant::now());
    let mut compiles = CompileWatch::new(Instant::now());
    // State requests waiting for a pre-buffer, and whether a capture paused the machine.
    let mut captures = state::Captures::default();

    let mut seen_underruns = shared.underrun_frames.load(Ordering::Relaxed);
    // External input kept queued in the machine: one chunk's frames plus a margin. Host input beyond
    // that is the stale backlog (the host sends a frame for every host frame, but underrun gaps use
    // no engine frame), so it is dropped to keep the input latency from growing.
    let ext_keep = (opts.chunk_cycles * SAMPLE_RATE / CPU_HZ) as usize + EXT_INPUT_MARGIN_FRAMES;
    card.start(m);
    let mut os_watch = OsWatch::starting(crate::synth_state::is_vsynth_os_active(m), m.cycles);
    // The clock source last queued for the V-Synth OS, once it has been.
    let mut clock_sent: Option<bool> = None;
    // Disk operations: started once the OS leaves the NAND alone, worked on by a helper thread.
    let mut disk = DiskWorker::new();
    // Flows through the OS's Disk screens: one at a time, never while a disk operation runs.
    let mut flows = FlowRunner::new();
    // `.p00` patches were written and their Program Change has not left the outbox yet.
    let mut patches_pending = false;
    while !stop.load(Ordering::Relaxed) {
        // A state saved on a DISK screen: back to PATCH PLAY first, under the load mute.
        if let Some(restored) = peek.as_mut().and_then(RestorePeek::poll) {
            peek = None;
            if restored != Restored::Elsewhere {
                flows.submit_leave_restored(restored);
                holds.begin(Load::Flow);
                shared.flow_busy.store(true, Ordering::Relaxed);
            }
        }
        let clock_external = shared.clock_external.load(Ordering::Relaxed);
        match os_watch.step(crate::synth_state::is_vsynth_os_active(m), m.cycles) {
            OsEdge::None => {}
            OsEdge::Assign => {
                let mut setup = crate::controllers::setup_messages();
                setup.push(crate::controllers::clock_source_message(clock_external));
                card.assign_controllers(m, setup);
                clock_sent = Some(clock_external);
            }
            OsEdge::Clear => {
                card.clear_controllers(shared);
                clock_sent = None;
            }
        }
        if clock_sent.is_some_and(|sent| sent != clock_external) {
            card.set_clock_source(m, clock_external);
            clock_sent = Some(clock_external);
        }
        let hd_on = shared.hd_enabled.load(Ordering::Relaxed);
        if hd_on != synth_sync.was_hd {
            synth_sync.was_hd = hd_on;
            last_fb = None;
        }
        feed_ext_audio(m, in_frames, ext_keep);
        take_midi(midi, &mut pending, origin, card, shared);
        let mut card_commands = 0u64;
        while let Ok(input) = panel.try_recv() {
            shared.panel_in.fetch_sub(1, Ordering::AcqRel);
            let input = match input {
                PanelInput::PcCard(command) => {
                    holds.begin(Load::Card);
                    card_slot.submit(command);
                    card_commands += 1;
                    continue;
                }
                PanelInput::LoadPatches(patches) => {
                    holds.begin(Load::Patches);
                    load_patches(m, card, shared, &patches);
                    patches_pending = true;
                    continue;
                }
                PanelInput::Disk { target, request } => {
                    disk.submit(target, request);
                    continue;
                }
                PanelInput::Flow { target, request } => {
                    holds.begin(Load::Flow);
                    match target {
                        Some(target) => flows.submit(target, request),
                        None => flows.submit_current(request),
                    }
                    continue;
                }
                // A running flow owns the panel: the user's touches, switches and dial wait out.
                other if flows.intercept(&other) => continue,
                other => other,
            };
            let is_midi = matches!(input, PanelInput::MidiRaw(_));
            let is_file = matches!(input, PanelInput::SysexFile(_) | PanelInput::CancelSysexFile);
            if matches!(input, PanelInput::SysexFile(_)) {
                holds.begin(Load::SysexFile);
            }
            let file_count = match &input {
                PanelInput::SysexFile(messages) => messages.len() as u64,
                _ => 0,
            };
            apply_panel(m, input, card);
            if is_midi {
                card.publish_queued(shared);
                shared.pending_in.fetch_sub(1, Ordering::Release);
            }
            if is_file {
                card.publish_queued(shared);
                shared.file_pending_in.fetch_sub(file_count, Ordering::Release);
            }
        }
        // A flow and a disk operation never overlap: each waits for the other to finish.
        let flow_running = flows.is_running();
        if !flow_running && let Some(done) = disk.poll(m) {
            if let Some(slot) = done.select {
                // Queued like any host message, so it goes out after SysEx already waiting.
                card.midi_raw(m, synth_state::midi_select_patch(slot));
            }
            // Success or failure: a failed operation can leave samples in RAM.
            SynthSync::refresh_catalog(m, shared);
            if let Ok(mut results) = shared.disk_results.lock() {
                results.push_back(done.result);
            }
        }
        if (flow_running || !disk.is_busy())
            && let Some(done) = flows.poll(m)
        {
            if let Some(slot) = done.select {
                card.midi_raw(m, synth_state::midi_select_patch(slot));
            }
            // Success or failure: a failed flow can leave samples in RAM.
            SynthSync::refresh_catalog(m, shared);
            if !done.internal
                && let Ok(mut results) = shared.flow_results.lock()
            {
                results.push_back(done.result);
            }
            shared.flow_busy.store(flows.is_busy(), Ordering::Relaxed);
        }
        card_slot.poll(m);
        card_slot.publish(&shared.card_status, &shared.card_results);
        if card_commands > 0 {
            shared.card_pending_in.fetch_sub(card_commands, Ordering::AcqRel);
        }
        if card.catalog_at.is_some_and(|at| m.cycles >= at) {
            card.catalog_at = None;
            SynthSync::refresh_catalog(m, shared);
        }
        card.pump(m, shared);
        // A capture waits until the ring holds what its pause needs, and gives way at `floor`.
        let pull = shared.host_pull.load(Ordering::Relaxed);
        let mut look = CaptureLook::new(m.cycles, captures.expected_pause(), fill.target);
        state::serve(
            m,
            &state,
            card_slot,
            flows.is_busy() || peek.is_some(),
            &mut captures,
            &mut |pause| capture_ahead(&fill, ring.capacity - frames.slots(), pause, shared.host_pull.load(Ordering::Relaxed)),
            &mut |start| look.give_way(start, midi, &pending, shared, ring.capacity - frames.slots()),
        );
        // The patches' Program Change has gone out once the outbox is empty.
        patches_pending &= !card.outbox.is_empty();
        note_loads(holds, m.cycles, shared, ring.capacity - frames.slots(), [
            (Load::Flow, flows.is_busy()),
            (Load::Patches, patches_pending),
            (Load::SysexFile, card.file_loading || shared.file_pending_in.load(Ordering::Acquire) > 0),
            (Load::Card, card_slot.is_busy() || shared.card_pending_in.load(Ordering::Acquire) > 0),
        ]);
        fill.set_base(shared.fill_setting.load(Ordering::Relaxed));
        let underruns = shared.underrun_frames.load(Ordering::Relaxed);
        let lacked = usize::try_from(underruns.saturating_sub(seen_underruns)).unwrap_or(usize::MAX);
        seen_underruns = underruns;
        // While the JIT compiles, the machine runs interpreted and a stall is not for want of margin.
        let now = Instant::now();
        let warming = compiles.warming(m.jit.as_ref().map_or(0, |jit| jit.pending_count()), now);
        let held = ring.capacity - frames.slots() >= fill.target;
        if captures.take_paused() {
            fill.capture_paused();
        }
        fill.step(lacked, prerolled && !warming, held, now);
        let wanted = capture_prebuffer(&fill, captures.is_waiting(), captures.expected_pause(), pull);
        fill.prebuffer(wanted, now);
        shared.fill_live.store(fill.goal(), Ordering::Relaxed);
        shared.fill_boost.store(fill.goal() - fill.target, Ordering::Relaxed);
        let target = fill.goal();
        let goal = if prerolled { target } else { ring.preroll.max(target) };
        if ring.capacity - frames.slots() >= goal {
            if !prerolled {
                // The audio side starts only once the ring holds the target fill, so the first host
                // buffers are not silence while the JIT is still compiling.
                prerolled = true;
                compiles.restart(Instant::now());
                shared.ready.store(true, Ordering::Release);
                // After `ready`: the audio side unmutes onto the OS's first audio, never onto silence.
                holds.started();
            }
            let since = *full_since.get_or_insert_with(Instant::now);
            // A flow needs emulated time too: the OS draws and reads its disk only while it runs.
            if prerolled
                && since.elapsed() >= HOST_IDLE_AFTER
                && (card.wants_time(m.cycles) || flows.is_busy() || card_slot.wants_time())
            {
                // The host has stopped pulling audio, so the ring stays full and no audio is
                // queued. Card work (paced SysEx and its replies) still needs machine cycles, so run
                // one chunk here instead of sleeping. Its audio is discarded, and the MIDI origin is
                // moved past those cycles, since the host never hears them.
                let start = m.cycles;
                feed_ext_audio(m, in_frames, ext_keep);
                run_chunk(m, start + opts.chunk_cycles, &mut pending, false);
                let _ = m.board.dsp.take_capture();
                origin += m.cycles - start;
                card_slot.poll(m);
                card_slot.publish(&shared.card_status, &shared.card_results);
                let mut look = CaptureLook::new(m.cycles, captures.expected_pause(), fill.target);
                state::serve(
                    m,
                    &state,
                    card_slot,
                    flows.is_busy() || peek.is_some(),
                    &mut captures,
                    &mut |pause| capture_ahead(&fill, ring.capacity - frames.slots(), pause, shared.host_pull.load(Ordering::Relaxed)),
                    &mut |start| look.give_way(start, midi, &pending, shared, ring.capacity - frames.slots()),
                );
                card.pump(m, shared);
                shared.cycles.store(m.cycles, Ordering::Relaxed);
                publish_display(m, shared, &config.framebuffer, synth_sync, &mut last_fb);
                continue;
            }
            publish_display(m, shared, &config.framebuffer, synth_sync, &mut last_fb);
            std::thread::sleep(IDLE_SLEEP);
            continue;
        }
        let burst = Instant::now();
        while keep_producing(ring.capacity - frames.slots(), goal, burst.elapsed()) && !stop.load(Ordering::Relaxed) {
            full_since = None;
            feed_ext_audio(m, in_frames, ext_keep);
            // Queued MIDI must be read before each chunk, or the chunk can run past its stamp.
            take_midi(midi, &mut pending, origin, card, shared);
            let end = m.cycles + opts.chunk_cycles;
            let busy = Instant::now();
            run_chunk(m, end, &mut pending, !prerolled);
            if !narrowed && prerolled && m.jit.as_ref().is_some_and(|jit| jit.pending_count() == 0) {
                narrowed = true;
                if let Some(jit) = m.jit.as_deref_mut() {
                    jit.set_compile_threads(STEADY_COMPILE_THREADS);
                }
            }
            if prerolled && let Some(l) = learner.as_mut() {
                l.step(m);
            }
            Shared::add(&shared.busy_nanos, busy.elapsed().as_nanos() as u64);
            card_slot.poll(m);
            card_slot.publish(&shared.card_status, &shared.card_results);
            let mut look = CaptureLook::new(m.cycles, captures.expected_pause(), fill.target);
            state::serve(
                m,
                &state,
                card_slot,
                flows.is_busy() || peek.is_some(),
                &mut captures,
                &mut |pause| capture_ahead(&fill, ring.capacity - frames.slots(), pause, shared.host_pull.load(Ordering::Relaxed)),
                &mut |start| look.give_way(start, midi, &pending, shared, ring.capacity - frames.slots()),
            );
            card.pump(m, shared);
            let mut produced = 0u64;
            for [l, r] in m.board.dsp.take_capture() {
                if frames.push([to_f32(l), to_f32(r)]).is_ok() {
                    produced += 1;
                } else {
                    Shared::add(&shared.dropped_frames, 1);
                }
            }
            Shared::add(&shared.produced_frames, produced);
            shared.cycles.store(m.cycles, Ordering::Relaxed);
            if let Some(j) = m.jit_stats() {
                shared.jit_block_steps.store(j.block_steps, Ordering::Relaxed);
                shared.jit_fallback_steps.store(j.fallback_steps, Ordering::Relaxed);
                shared.jit_compiled.store(j.compiled, Ordering::Relaxed);
            }
            #[cfg(feature = "profiling")]
            {
                let counters = crate::engine::ProfileCounters {
                    steps: m.steps,
                    cycles: m.cycles,
                    skipped_cycles: m.skipped_cycles,
                    jit: m.jit_stats().unwrap_or_default(),
                    idle: m.idle.stats,
                    dispatch: m.dispatch_stats(),
                };
                match shared.profile.lock() {
                    Ok(mut g) => *g = counters,
                    Err(e) => *e.into_inner() = counters,
                }
            }
            shared.skipped_cycles.store(m.skipped_cycles, Ordering::Relaxed);
            publish_dsp(m, shared, &mut last_dsp);
            publish_display(m, shared, &config.framebuffer, synth_sync, &mut last_fb);
        }
        publish_display(m, shared, &config.framebuffer, synth_sync, &mut last_fb);
    }
    if let Some(l) = learner {
        l.finish(m);
    }
}

/// Whether a run of production goes on: the ring holds `queued` frames, short of `goal`, and the run
/// has lasted `run`, less than `SERVE_EVERY`.
fn keep_producing(queued: usize, goal: usize, run: Duration) -> bool {
    queued < goal && run < SERVE_EVERY
}

/// Move the host's external audio input into the machine, then trim the machine's backlog to `keep`
/// frames, dropping the oldest. Allocation-free: the machine's FIFO is preallocated.
fn feed_ext_audio(m: &mut Machine, in_frames: &mut rtrb::Consumer<[f32; 2]>, keep: usize) {
    while let Ok([l, r]) = in_frames.pop() {
        m.board.dsp.push_ext_audio([from_f32(l), from_f32(r)]);
    }
    m.board.dsp.trim_ext_audio(keep);
}

/// Apply one front-panel input or raw MIDI/SysEx message.
fn apply_panel(m: &mut Machine, input: PanelInput, card: &mut CardSync) {
    match input {
        PanelInput::Analog { ch, value } => {
            let report = m.board.panel.set_analog(ch, value);
            if !report.is_empty() {
                m.board.soc.serial_rx_push(2, &report);
            }
        }
        PanelInput::Touch { x, y, down } => m.set_touch(f64::from(x), f64::from(y), down),
        PanelInput::Switch { switch, down } => m.set_switch(switch, down),
        PanelInput::Tap { switch } => m.tap_switch(switch),
        PanelInput::Dial { steps } => m.turn_dial(steps),
        PanelInput::Knob { knob, value } => m.set_knob(knob, value),
        PanelInput::MidiRaw(bytes) => card.midi_raw(m, bytes),
        PanelInput::SysexFile(messages) => card.load_file(messages),
        PanelInput::CancelSysexFile => card.outbox.clear_file(),
        // Handled in the panel loop, before this is reached.
        PanelInput::LoadPatches(_) | PanelInput::Disk { .. } | PanelInput::Flow { .. } | PanelInput::PcCard(_) => {}
    }
}

/// Bring the load holds up to date at machine cycle `now` with whether each load is under way (see
/// [`crate::load_mute`]), with `in_ring` frames still queued for the audio side.
fn note_loads(holds: &mut LoadHolds, now: u64, shared: &Shared, in_ring: usize, loads: [(Load, bool); 4]) {
    let queued = shared.produced_frames.load(Ordering::Relaxed);
    for (load, busy) in loads {
        holds.note(load, busy, now, queued);
    }
    holds.played(queued.saturating_sub(in_ring as u64));
}

/// Write `.p00` patches into their user patch slots, select the lowest so the OS loads it, and refresh
/// the catalog names. Nothing is written unless the V-Synth OS keeps its patches where the plugin expects
/// them. The outcome goes to `shared.patch_load`.
fn load_patches(m: &mut Machine, card: &mut CardSync, shared: &Shared, patches: &[PatchFile]) {
    let result = if synth_state::user_slot_names(m).is_none() {
        if synth_state::is_vsynth_os_active(m) { PatchLoadResult::UnknownLayout } else { PatchLoadResult::NotVSynth }
    } else if let Some(lowest) = patches.iter().map(|p| p.slot).min() {
        let mut written = 0;
        for patch in patches {
            // The file's body layout is not the OS's: a slot written with it plays wrong.
            let Some(ram_body) = patch.ram_body() else { continue };
            written += usize::from(synth_state::write_user_slot(&mut m.board.xt_ram, usize::from(patch.slot), &ram_body));
        }
        // Queued like any host message, so it goes out after SysEx already waiting.
        card.midi_raw(m, synth_state::midi_select_patch(lowest));
        SynthSync::refresh_catalog(m, shared);
        PatchLoadResult::Loaded(written)
    } else {
        PatchLoadResult::Loaded(0)
    };
    if let Ok(mut slot) = shared.patch_load.lock() {
        *slot = Some(result);
    }
}

/// Card readback and paced `SysEx` output, owned by the worker. Host `SysEx` (parameter writes and dump
/// requests) goes out one message at a time through `outbox`, on every model. On a VC card the
/// firmware's MIDI OUT is parsed into `readback`, and the card is read again whenever the outbox has
/// been idle for [`CARD_REFRESH_CYCLES`]; on V-Synth 2.0 MIDI OUT is left alone.
struct CardSync {
    outbox: SysexOutbox,
    readback: Option<Readback>,
    /// The machine cycle of the next idle refresh of the card image.
    refresh_at: u64,
    /// The machine cycle until which the firmware is still expected to answer the last `SysEx` sent.
    reply_until: u64,
    /// The machine cycle until which missing stored patch names are still waited for.
    names_until: u64,
    /// `SysEx` a host Program Change must not drop: the controller CC assignments queued while the V-Synth OS is active.
    keep: Vec<Vec<u8>>,
    /// A loaded `.syx` file is being sent. Set by its `SysexFile`, cleared once no file message waits.
    file_loading: bool,
    /// The machine cycle at which the V-Synth catalog is read again after a file load.
    catalog_at: Option<u64>,
}

struct Readback {
    model: Model,
    parser: SysexParser,
    image: CardImage,
    names: PatchNames,
}

impl CardSync {
    fn new(card: CardMode) -> Self {
        let readback = Model::from_card(card).map(|model| Readback {
            model,
            parser: SysexParser::default(),
            image: CardImage::new(model),
            names: PatchNames::new(model),
        });
        // The V-Synth has no readback to wait for, so its host SysEx is paced at twice cable speed.
        let outbox = if Model::from_card(card).is_none() { SysexOutbox::vsynth() } else { SysexOutbox::default() };
        Self {
            outbox,
            readback,
            refresh_at: 0,
            reply_until: 0,
            names_until: 0,
            keep: Vec::new(),
            file_loading: false,
            catalog_at: None,
        }
    }

    /// Queue the messages of a loaded `.syx` file behind what is already waiting, unmerged.
    fn load_file(&mut self, messages: Vec<Vec<u8>>) {
        self.file_loading = true;
        self.outbox.push_file(messages);
    }

    /// The file load has ended (its last message was sent, or it was cancelled). The card's stored
    /// names are read again, or on the V-Synth the catalog is, one second of machine time later.
    fn finish_file_load(&mut self, now: u64) {
        if let Some(model) = self.readback.as_ref().map(|rb| rb.model) {
            for req in card_sysex::name_requests(model) {
                self.outbox.push(req);
            }
            self.names_until = now + NAMES_CYCLES;
        } else {
            self.catalog_at = Some(now + CPU_HZ);
        }
    }

    /// Queue the controller CC assignments (see `controllers::setup_messages`) behind any `SysEx`
    /// already waiting. They are kept through a host Program Change, so a Program Change that arrives
    /// right after start cannot lose them.
    fn assign_controllers(&mut self, m: &mut Machine, messages: Vec<Vec<u8>>) {
        for msg in &messages {
            self.midi_raw(m, msg.clone());
        }
        self.keep = messages;
    }

    /// The host's clock source changed after the setup: queue the new setting. The setting still
    /// waiting in `keep` for the old value is replaced, so a Program Change cannot revive it.
    fn set_clock_source(&mut self, m: &mut Machine, external: bool) {
        let msg = crate::controllers::clock_source_message(external);
        self.keep.retain(|k| k.get(..10) != msg.get(..10));
        self.keep.push(msg.clone());
        self.midi_raw(m, msg);
    }

    /// The V-Synth OS went away: its System RAM is lost, so the assignments are no longer
    /// protected from a Program Change and the plugin must stop sending controller CCs.
    fn clear_controllers(&mut self, shared: &Shared) {
        self.keep.clear();
        shared.controllers_assigned.store(false, Ordering::Release);
    }

    /// Whether the card needs machine time at `now`: `SysEx` is still queued, the last message's
    /// reply is still expected, or stored patch names requested at start are still missing (until
    /// [`NAMES_CYCLES`] after the start). Machine time only advances while the worker runs the
    /// machine, so while the host is not pulling audio this is what keeps the paced queue moving.
    /// Applies to every model, since host `SysEx` goes through the same outbox.
    fn wants_time(&self, now: u64) -> bool {
        let names_missing = now < self.names_until && self.readback.as_ref().is_some_and(|rb| !rb.names.is_complete());
        !self.outbox.is_empty() || now < self.reply_until || names_missing || self.catalog_at.is_some()
    }

    /// Called when the machine reaches the play screen (booted or from a snapshot): start with an
    /// empty MIDI OUT, ask the card for its temporary area, and ask once for its stored patch names.
    fn start(&mut self, m: &mut Machine) {
        if let Some(model) = self.readback.as_ref().map(|rb| rb.model) {
            m.board.soc.sci_out.clear();
            self.request_dump(model);
            for req in card_sysex::name_requests(model) {
                self.outbox.push(req);
            }
            self.refresh_at = m.cycles + CARD_REFRESH_CYCLES;
            self.names_until = m.cycles + NAMES_CYCLES;
        }
    }

    fn request_dump(&mut self, model: Model) {
        for req in card_sysex::dump_requests(model) {
            self.outbox.push(req);
        }
    }

    /// Parse the MIDI OUT bytes produced since the last call into the card image, publishing the
    /// image when a byte changed, then send the next `SysEx` if it is due.
    fn pump(&mut self, m: &mut Machine, shared: &Shared) {
        if let Some(rb) = self.readback.as_mut() {
            let bytes = std::mem::take(&mut m.board.soc.sci_out);
            let mut changed = false;
            let mut names_changed = false;
            for dt1 in rb.parser.push(&bytes) {
                changed |= rb.image.apply(&dt1);
                names_changed |= rb.names.apply(&dt1);
            }
            if changed
                && let Ok(mut slot) = shared.card_image.lock()
            {
                *slot = Some(rb.image.clone());
            }
            if names_changed
                && let Ok(mut slot) = shared.card_names.lock()
            {
                *slot = Some(rb.names.clone());
            }
        }
        if let Some(model) = self.readback.as_ref().map(|rb| rb.model) {
            if !self.outbox.is_empty() {
                self.refresh_at = m.cycles + CARD_REFRESH_CYCLES;
            } else if m.cycles >= self.refresh_at {
                self.request_dump(model);
                self.refresh_at = m.cycles + CARD_REFRESH_CYCLES;
            }
        }
        if let Some(msg) = self.outbox.due(m.cycles) {
            self.reply_until = m.cycles + self.outbox.message_cycles(msg.len()) + REPLY_CYCLES;
            m.board.soc.serial_rx_push(1, &msg);
            if msg[0] != 0xF0 {
                self.after_non_sysex(m, &msg);
            }
        }
        if self.file_loading && self.outbox.file_len() == 0 {
            self.file_loading = false;
            self.finish_file_load(m.cycles);
        }
        if !shared.controllers_assigned.load(Ordering::Relaxed) && assignments_sent(&self.outbox, &self.keep) {
            shared.controllers_assigned.store(true, Ordering::Release);
        }
        self.publish_queued(shared);
    }

    /// Publish the outbox lengths for [`EngineHandle::sysex_queued`] and [`EngineHandle::sysex_file_remaining`].
    fn publish_queued(&self, shared: &Shared) {
        shared.sysex_queued.store(self.outbox.len() as u64, Ordering::Release);
        shared.file_queued.store(self.outbox.file_len() as u64, Ordering::Release);
    }

    /// A host Program Change was taken off the MIDI queue. On the V-Synth (the only card with no
    /// readback) the `SysEx` still waiting belongs to the patch being replaced, so it is dropped, except
    /// the controller assignments in `keep`, and the new queue length is published. The VC cards keep
    /// their queue.
    fn drop_pending_sysex(&mut self, shared: &Shared) {
        if self.readback.is_none() {
            self.outbox.clear_sysex_except(&self.keep);
            self.publish_queued(shared);
        }
    }

    /// A `MidiRaw` input. `SysEx` is queued and paced. Other bytes reach MIDI IN at once when no `SysEx`
    /// is waiting; otherwise they queue behind it, so a Program Change cannot overtake a parameter write
    /// sent before it. A Program Change on a card schedules a dump after the patch has had time to load.
    fn midi_raw(&mut self, m: &mut Machine, bytes: Vec<u8>) {
        if bytes.is_empty() {
            return;
        }
        if bytes[0] == 0xF0 {
            self.outbox.push(bytes);
            return;
        }
        if !self.outbox.is_empty() {
            self.outbox.push_non_sysex(bytes);
            return;
        }
        m.board.soc.serial_rx_push(1, &bytes);
        self.after_non_sysex(m, &bytes);
    }

    /// After a non-`SysEx` message reached MIDI IN: a Program Change on a card holds the next message
    /// for the patch to load, then asks for a dump.
    fn after_non_sysex(&mut self, m: &mut Machine, bytes: &[u8]) {
        let program_change = bytes.iter().any(|&b| (b & 0xF0) == 0xC0);
        if program_change && let Some(model) = self.readback.as_ref().map(|rb| rb.model) {
            self.outbox.hold_until(m.cycles + PATCH_SETTLE_CYCLES);
            self.request_dump(model);
        }
    }
}

/// Whether the controller CC assignments in `keep` (non-empty only on the V-Synth) have all left
/// `outbox`. Once they have, a CC the host sends reaches the firmware after them.
fn assignments_sent(outbox: &SysexOutbox, keep: &[Vec<u8>]) -> bool {
    !keep.is_empty() && keep.iter().all(|k| !outbox.contains(k))
}

/// What the worker does about the controller setup after one look at the V-Synth OS.
#[derive(Debug, PartialEq, Eq)]
enum OsEdge {
    None,
    /// The OS has stayed active for the settle time: queue the controller setup.
    Assign,
    /// The OS went away after the setup was queued: forget the assignments.
    Clear,
}

/// Follows whether the V-Synth OS is running and decides when the controller setup is due.
#[derive(Default)]
struct OsWatch {
    /// The machine cycle from which the setup is due, while the OS stays active: the cycle it was
    /// first seen active plus the settle time.
    due_at: Option<u64>,
    /// The setup was queued for the current activity.
    assigned: bool,
}

impl OsWatch {
    /// A watch for a machine that starts at cycle `now`. An OS already running then (a snapshot or a
    /// finished boot) has long finished starting up, so it counts as settled.
    fn starting(active: bool, now: u64) -> Self {
        Self { due_at: active.then_some(now), assigned: false }
    }

    fn step(&mut self, active: bool, now: u64) -> OsEdge {
        if !active {
            self.due_at = None;
            return if std::mem::take(&mut self.assigned) { OsEdge::Clear } else { OsEdge::None };
        }
        let due = *self.due_at.get_or_insert(now + CONTROLLER_SETTLE_CYCLES);
        if !self.assigned && now >= due {
            self.assigned = true;
            return OsEdge::Assign;
        }
        OsEdge::None
    }
}

/// Whether `msg` plays the synth, for a capture to give way to (see `state::serve`): anything but
/// clock ticks and Active Sensing. Those keep coming while nothing is played (a DAW's clock runs on
/// while its transport is stopped: a tick every 21 ms at 120 bpm), so counting them would stop
/// every capture before it finished.
fn is_music(msg: &TimedMidi) -> bool {
    !matches!(msg.bytes[0], 0xF8 | 0xFE)
}

/// Whether a message that plays the synth waits in `midi`. Looks without taking: the messages stay
/// queued.
fn music_waiting(midi: &mut rtrb::Consumer<TimedMidi>) -> bool {
    let Ok(queued) = midi.read_chunk(midi.slots()) else { return false };
    let (first, second) = queued.as_slices();
    first.iter().chain(second).any(is_music)
}

/// What the captures of one `state::serve` call look at to know whether to give way.
struct CaptureLook {
    /// The machine cycle the capture's pause would let the machine reach: a message taken into
    /// `pending` for a later cycle would not have played during the pause anyway.
    due_by: u64,
    /// The audio queued at this capture's first look: less later means the host is pulling.
    first: Option<usize>,
    /// The fill the worker keeps without a capture (its chronic growth included).
    target: usize,
}

impl CaptureLook {
    /// For captures at machine cycle `now`, expected to pause the machine for `pause`.
    fn new(now: u64, pause: Duration, target: usize) -> Self {
        let pause = u64::try_from(pause.as_nanos().saturating_mul(u128::from(CPU_HZ)) / 1_000_000_000).unwrap_or(u64::MAX);
        Self { due_by: now.saturating_add(pause), first: None, target }
    }

    /// Whether the capture must give way now, with `queued` frames of audio queued (see
    /// [`give_way`]); `start` for a capture's first look.
    ///
    /// The floor (`capture_floor`) is at least the fill target, so a block larger than any before,
    /// sent mid-capture, finds at least what it would have found without the capture: it plays if
    /// it would have played anyway. The host's pull in it is read at every look, so a pull above
    /// the target (a host's first blocks, before the fill follows them) ends the capture at the
    /// next look.
    ///
    /// Messages in `pending` count once the host is seen pulling audio (less is queued than at
    /// this capture's first look) and only those due within the pause: with the host stopped the
    /// machine would not have run them meanwhile, so one left there (a host that stopped right
    /// after a MIDI block) does not keep every capture, and the save at a deactivation, from being
    /// taken. The first pull comes within a host block of the start, so a note there gives way at
    /// most that late.
    fn give_way(
        &mut self,
        start: bool,
        midi: &mut rtrb::Consumer<TimedMidi>,
        pending: &VecDeque<Scheduled>,
        shared: &Shared,
        queued: usize,
    ) -> Option<state::GiveWay> {
        if start {
            self.first = None;
        }
        let pulled = queued < *self.first.get_or_insert(queued);
        let floor = capture_floor(shared.host_pull.load(Ordering::Relaxed), self.target);
        give_way(midi, pending, shared, queued, floor, pulled.then_some(self.due_by))
    }
}

/// What the worker queues beyond its target for a capture: the boost a request `waiting` needs for
/// its `pause` (see `FillControl::capture_boost`). None while none waits, and none for a capture
/// that cannot start however much is queued (see `capture_possible`).
fn capture_prebuffer(fill: &FillControl, waiting: bool, pause: Duration, pull: usize) -> Option<usize> {
    (waiting && capture_possible(fill, pause, pull)).then(|| fill.capture_boost(pause, pull))
}

/// Whether a capture expected to pause the machine for `pause` can start at all with the host
/// pulling up to `pull` frames a callback: not while `pull` is zero (its block size is not known),
/// and not while the capture's goal (`FillControl::capture_goal`, capped) has no room beyond its
/// floor (`capture_floor`) for a pause of at least `CAPTURE_SLACK`: such a capture would give way
/// at once. A host declaring blocks far larger than the fill can queue (8,192 frames at BUFFER
/// 4096, before its first block) is thus answered `Behind` after the wait, without pausing the
/// machine and without queueing ahead for it.
fn capture_possible(fill: &FillControl, pause: Duration, pull: usize) -> bool {
    pull > 0 && fill.capture_goal(pause, pull) >= capture_floor(pull, fill.target).saturating_add(CAPTURE_SLACK)
}

/// Whether a capture expected to pause the machine for `pause` may start with `queued` frames
/// queued and the host pulling up to `pull` frames a callback: once it can at all
/// (`capture_possible`) and `queued` reaches its goal (see `FillControl::capture_goal`).
fn capture_ahead(fill: &FillControl, queued: usize, pause: Duration, pull: usize) -> bool {
    capture_possible(fill, pause, pull) && queued >= fill.capture_goal(pause, pull)
}

/// The audio a capture never lets the queue fall below: what the worker keeps without a capture
/// (the fill `target`, its growth after underruns included) or one host callback's `pull` if that
/// is more, and `CAPTURE_FLOOR`. A capture thus never leaves the host less than it would have had
/// without one: any block that would have played without a capture plays with one, a larger block
/// than any before included.
fn capture_floor(pull: usize, target: usize) -> usize {
    pull.max(target).saturating_add(CAPTURE_FLOOR)
}

/// Whether a capture must give way now (see `state::serve`): the audio `queued` has fallen below
/// `floor` (see `capture_floor`; the capture ends there, so the host never has less queued than it
/// would have had without the capture), or a message for the synth waits: from the host, queued,
/// or (with `due_by`) taken into `pending` for a cycle up to `due_by` but not yet played, or from
/// the panel.
fn give_way(
    midi: &mut rtrb::Consumer<TimedMidi>,
    pending: &VecDeque<Scheduled>,
    shared: &Shared,
    queued: usize,
    floor: usize,
    due_by: Option<u64>,
) -> Option<state::GiveWay> {
    let due = |by: u64| pending.iter().take_while(|s| s.cycle <= by).any(|s| is_music(&s.msg));
    if queued < floor {
        Some(state::GiveWay::Behind)
    } else if music_waiting(midi) || due_by.is_some_and(due) || shared.panel_in.load(Ordering::Acquire) > 0 {
        Some(state::GiveWay::Music)
    } else {
        None
    }
}

/// Move every queued MIDI message into `pending`, dropping sysex that a new program change would
/// otherwise have to wait behind.
fn take_midi(
    midi: &mut rtrb::Consumer<TimedMidi>,
    pending: &mut VecDeque<Scheduled>,
    origin: u64,
    card: &mut CardSync,
    shared: &Shared,
) {
    while let Ok(msg) = midi.pop() {
        if matches!(msg.bytes[0], 0xC0..=0xCF) {
            card.drop_pending_sysex(shared);
        }
        schedule(pending, origin, msg);
    }
}

/// Queue a message at its cycle, keeping the queue ordered.
fn schedule(pending: &mut VecDeque<Scheduled>, origin: u64, msg: TimedMidi) {
    let cycle = origin + msg.frame.saturating_mul(CPU_HZ) / SAMPLE_RATE;
    let at = pending.partition_point(|s| s.cycle <= cycle);
    pending.insert(at, Scheduled { cycle, msg });
}

/// Run to `end`, stopping at every queued MIDI cycle so the message lands on time. While `hold` is set
/// (before the audio side starts) queued MIDI waits, so a note sent during pre-roll is not applied
/// at the snapshot instant, where the firmware did not act on it.
fn run_chunk(m: &mut Machine, end: u64, pending: &mut VecDeque<Scheduled>, hold: bool) {
    while m.cycles < end {
        if !hold {
            apply_due(m, pending);
        }
        let stop_at = if hold { end } else { pending.front().map_or(end, |s| s.cycle.min(end)) };
        m.run_cycles(stop_at);
    }
    if !hold {
        apply_due(m, pending);
    }
}

/// Deliver every message whose cycle has been reached. A message that is already late goes in now.
fn apply_due(m: &mut Machine, pending: &mut VecDeque<Scheduled>) {
    while pending.front().is_some_and(|s| s.cycle <= m.cycles) {
        if let Some(s) = pending.pop_front() {
            m.board.soc.serial_rx_push(1, &s.msg.bytes[..usize::from(s.msg.len)]);
        }
    }
}

#[allow(clippy::cast_precision_loss, reason = "a 32-bit sample is converted to f32 with bounded error")]
fn to_f32(word: i32) -> f32 {
    (word as f32 / FULL_SCALE).clamp(-1.0, 1.0)
}

#[allow(clippy::cast_possible_truncation, reason = "clamped to [-1.0, 1.0] before scaling to 32-bit signed")]
fn from_f32(sample: f32) -> i32 {
    (sample.clamp(-1.0, 1.0) * 2_147_483_520.0) as i32
}

/// Publish the native DSP's counters and gate decision, at most every [`DSP_INTERVAL`] (the gate
/// report is a string copy).
fn publish_dsp(m: &Machine, shared: &Shared, last: &mut Option<Instant>) {
    let now = Instant::now();
    if last.is_some_and(|t| now.duration_since(t) < DSP_INTERVAL) {
        return;
    }
    *last = Some(now);
    let cost = m.board.dsp.cost();
    if let Some(n) = cost.native {
        shared.dsp_interpreted.store(n.interpreted, Ordering::Relaxed);
        shared.dsp_native.store(n.native, Ordering::Relaxed);
        shared.dsp_compiles.store(n.compiles, Ordering::Relaxed);
        shared.dsp_failed.store(n.failed, Ordering::Relaxed);
    }
    if let Some(gate) = cost.gate
        && let Ok(mut g) = shared.dsp_gate.lock()
        && *g != gate
    {
        *g = gate;
    }
}

fn publish_display(
    m: &Machine,
    shared: &Shared,
    fb: &Framebuffer,
    synth_sync: &mut SynthSync,
    last: &mut Option<Instant>,
) {
    if !shared.framebuffer_enabled.load(Ordering::Relaxed) {
        return;
    }
    let now = Instant::now();
    if last.is_some_and(|t| now.duration_since(t) < FB_INTERVAL) {
        return;
    }
    *last = Some(now);
    let hd_on = shared.hd_enabled.load(Ordering::Relaxed);
    let has_synth = synth_sync.publish_synth(m, shared);
    // Only rasterize the 320×240 VRAM LCD when in LCD skin OR when no native synth state is active
    // (e.g., VC-1 D-50 or VC-2 Vocal Designer mode). In Native HD V-Synth mode, zero VRAM cost!
    if (!hd_on || !has_synth)
        && let Ok(mut buf) = shared.framebuffer.lock()
    {
        buf.resize(fb.pixels(), 0);
        m.board.video.render(&mut buf, fb.width, fb.height, fb.base, fb.stride);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controllers::setup_messages;

    fn fill(base: usize, max: usize) -> (FillControl, Instant) {
        let t0 = Instant::now();
        (FillControl::new(base, max, t0), t0)
    }

    #[test]
    fn an_underrun_grows_the_fill_by_the_shortfall_rounded_up_to_a_step() {
        let (mut f, t0) = fill(2048, 22_050);
        let later = t0 + FILL_GROW_INTERVAL;
        f.step(37, true, true, later);
        assert_eq!(f.target, 2048 + 512, "a small shortfall still costs one step");
        let later = later + FILL_GROW_INTERVAL;
        f.step(513, true, true, later);
        assert_eq!(f.target, 2048 + 512 + 1024, "513 frames round up to two steps");
        f.step(1024, true, true, later + FILL_GROW_INTERVAL);
        assert_eq!(f.target, 2048 + 512 + 1024 + 1024, "an exact multiple is not rounded further");
    }

    #[test]
    fn shortfalls_inside_the_interval_are_added_up_and_applied_once() {
        let (mut f, t0) = fill(2048, 22_050);
        f.step(400, true, true, t0 + FILL_GROW_INTERVAL);
        let after_first = f.target;
        let soon = t0 + FILL_GROW_INTERVAL + Duration::from_millis(10);
        f.step(300, true, true, soon);
        f.step(300, true, true, soon + Duration::from_millis(10));
        assert_eq!(f.target, after_first, "no second increase before the interval has passed");
        f.step(0, true, true, t0 + FILL_GROW_INTERVAL * 2);
        assert_eq!(f.target, after_first + 1024, "the 600 frames lacked in between make two steps");
    }

    #[test]
    fn growth_stops_at_the_ring_and_waits_for_the_preroll() {
        let (mut f, t0) = fill(2048, 3000);
        f.step(5000, false, true, t0 + FILL_GROW_INTERVAL);
        assert_eq!(f.target, 2048, "underruns before the audio side starts do not count");
        f.step(5000, true, true, t0 + FILL_GROW_INTERVAL * 2);
        assert_eq!(f.target, 3000);
    }

    #[test]
    fn a_long_stall_grows_the_fill_by_a_capped_step() {
        let (mut f, t0) = fill(1024, 22_050);
        f.step(20_000, true, true, t0 + FILL_GROW_INTERVAL);
        assert_eq!(f.target, 1024 + FILL_GROW_MAX, "a stall longer than any margin adds the cap only");
    }

    #[test]
    fn underruns_while_compiling_neither_grow_the_fill_nor_make_it_chronic() {
        let (mut f, t0) = fill(1024, 22_050);
        let mut now = t0 + Duration::from_secs(1);
        // The warm-up stall: frames missing for a second and a half while the JIT compiles.
        for _ in 0..30 {
            now += Duration::from_millis(50);
            f.step(2000, false, true, now);
        }
        assert_eq!(f.target, 1024, "no growth for a compile stall");
        // Two isolated glitches after it are still isolated, and each returns quickly.
        for _ in 0..2 {
            now += Duration::from_secs(5);
            f.step(300, true, true, now);
            assert!(f.target > 1024);
            let _ = quiet(&mut f, now, now + Duration::from_secs(4), Duration::from_millis(10));
            now += Duration::from_secs(4);
            assert_eq!(f.target, 1024);
        }
        assert!(!f.chronic);
        // A compile stall holds off the shrinking without adding to the margin (a glitch later
        // than the chronic window, so it is isolated too).
        now += CHRONIC_WINDOW;
        f.step(300, true, true, now);
        let grown = f.target;
        for _ in 0..60 {
            now += Duration::from_millis(50);
            f.step(100, false, true, now);
        }
        assert_eq!(f.target, grown, "held while compiling");
        let _ = quiet(&mut f, now, now + Duration::from_secs(4), Duration::from_millis(10));
        assert_eq!(f.target, 1024);
    }

    #[test]
    fn a_large_margin_returns_within_seconds_after_an_isolated_stall() {
        let (mut f, t0) = fill(1024, 22_050);
        let mut now = t0 + Duration::from_secs(10);
        for _ in 0..8 {
            f.step(5000, true, true, now);
            now += FILL_GROW_INTERVAL;
        }
        assert_eq!(f.target, 1024 + 8 * FILL_GROW_MAX);
        // The worker looks every half millisecond or so.
        let seen = quiet(&mut f, now, now + Duration::from_secs(10), Duration::from_millis(1));
        let back = seen.iter().find(|(_, t)| *t == 1024).map(|(d, _)| *d).expect("back at the setting");
        // 2 s of quiet, then 8,192 frames at 2,560 a second.
        assert!(back <= Duration::from_millis(5300), "back at the setting after {back:?}");
    }

    #[test]
    fn compiling_counts_as_warming_up_only_while_blocks_get_installed() {
        let t0 = Instant::now();
        let mut w = CompileWatch::new(t0);
        assert!(!w.warming(0, t0), "nothing queued");
        assert!(w.warming(40, t0 + Duration::from_millis(1)), "a burst of blocks queued");
        // Installs keep it warming for as long as they go on.
        for (i, pending) in (1..=39).rev().enumerate() {
            assert!(w.warming(pending, t0 + Duration::from_millis(100 * (i as u64 + 2))));
        }
        // A compile thread that stopped: blocks stay queued, none is installed.
        let stuck = t0 + Duration::from_secs(4);
        assert!(w.warming(1, stuck));
        assert!(!w.warming(1, stuck + COMPILE_STALL), "a stuck queue does not hold off growth");
        assert!(!w.warming(3, stuck + COMPILE_STALL + Duration::from_millis(1)), "more queued is not progress");
        assert!(w.warming(2, stuck + COMPILE_STALL + Duration::from_millis(2)), "an install is");
        // However long it keeps compiling, the warm-up ends `WARM_UP` after the audio side opened.
        let opened = t0 + Duration::from_secs(9);
        w.restart(opened);
        for k in 1..=60u64 {
            let at = opened + Duration::from_millis(250 * k);
            assert_eq!(w.warming(100 - usize::try_from(k).unwrap_or(0), at), at < opened + WARM_UP, "at {k}");
        }
    }

    #[test]
    fn a_glitch_soon_after_a_chronic_margin_came_back_is_chronic_again() {
        let (mut f, t0) = fill(1024, 22_050);
        let mut now = t0 + Duration::from_secs(10);
        for _ in 0..CHRONIC_EPISODES {
            f.step(100, true, true, now);
            now += Duration::from_secs(3);
        }
        assert!(f.chronic);
        // 1,536 frames at 256 per 15 s, after 15 s of quiet: 105 s.
        let _ = quiet(&mut f, now, now + Duration::from_mins(2), Duration::from_millis(100));
        now += Duration::from_mins(2);
        assert_eq!(f.target, 1024);
        assert!(!f.chronic, "back at the setting");
        f.step(100, true, true, now + Duration::from_secs(5));
        assert!(f.chronic, "one glitch soon after is chronic at once");
        let (mut g, u0) = fill(1024, 22_050);
        let mut later = u0 + Duration::from_secs(10);
        for _ in 0..CHRONIC_EPISODES {
            g.step(100, true, true, later);
            later += Duration::from_secs(3);
        }
        let _ = quiet(&mut g, later, later + Duration::from_mins(2), Duration::from_millis(100));
        assert_eq!(g.target, 1024);
        g.step(100, true, true, later + Duration::from_mins(2) + CHRONIC_RELAPSE);
        assert!(!g.chronic, "much later it is isolated again");
    }

    #[test]
    fn with_no_room_to_grow_nothing_is_chronic() {
        let (mut f, t0) = fill(3000, 3000);
        for k in 0..CHRONIC_EPISODES as u32 {
            f.step(100, true, true, t0 + Duration::from_secs(3 * (k as u64 + 1)));
        }
        assert_eq!(f.target, 3000);
        assert!(!f.chronic, "a ring already full at the setting keeps no margin");
    }

    /// Steps `f` every `tick` from `from` until `until`, with no underrun; the targets seen.
    /// A stall far longer than any margin (the host pulls faster than the machine runs for 20 s):
    /// the fill grows once, since the ring never reaches even that, and not once per interval up
    /// to the ring's size, which would put every note half a second late until it shrank back.
    #[test]
    fn a_long_starve_grows_the_fill_once() {
        let t0 = Instant::now();
        let mut f = FillControl::new(1024, 22_050, t0);
        let tick = Duration::from_millis(5);
        let mut now = t0;
        let mut peak = f.target;
        while now < t0 + Duration::from_secs(20) {
            now += tick;
            // Half the frames of each look are missing, and the ring is never back at the target.
            f.step(110, true, false, now);
            peak = peak.max(f.target);
        }
        assert_eq!(peak, 1024 + FILL_GROW_MAX, "one increase for the whole stall");
        assert!(!f.chronic, "one stall is one episode");
        // The machine catches up: the ring holds the target again, and the margin goes.
        let back = now;
        while f.target > 1024 && now < back + Duration::from_secs(5) {
            now += tick;
            f.step(0, true, true, now);
        }
        assert_eq!(f.target, 1024);
        assert!(now - back <= FILL_RETURN_AFTER + Duration::from_millis(500), "back in {:?}", now - back);
    }

    /// The worker's loop on a simulated clock: a machine at half speed for 20 s, then three times
    /// real time. The main loop (which takes the panel's messages and runs the disk and flows)
    /// still comes round every `SERVE_EVERY` while the ring is short, the fill grows by one step
    /// only, and once the machine keeps up again the fill is back at the setting with no underrun.
    #[test]
    #[allow(clippy::cast_precision_loss, reason = "frame counts")]
    fn a_starved_worker_serves_every_few_ms_and_grows_the_fill_once() {
        const CHUNK: usize = 37;
        const BLOCK: usize = 128;
        fn pull(queued: &mut usize, lacked: &mut usize, next: &mut Duration, clock: Duration) {
            let block = Duration::from_secs_f64(BLOCK as f64 / 44_100.0);
            while *next <= clock {
                let got = (*queued).min(BLOCK);
                *queued -= got;
                *lacked += BLOCK - got;
                *next += block;
            }
        }
        let t0 = Instant::now();
        let base = 1024;
        let mut f = FillControl::new(base, 22_050, t0);
        let (mut queued, mut lacked, mut next, mut clock) = (base, 0usize, Duration::ZERO, Duration::ZERO);
        let (mut passes, mut peak, mut late_lack) = (Vec::new(), base, 0usize);
        while clock < Duration::from_secs(30) {
            let speed = if clock < Duration::from_secs(20) { 0.5 } else { 3.0 };
            passes.push(clock);
            let held = queued >= f.target;
            let lack = std::mem::take(&mut lacked);
            if clock > Duration::from_secs(25) {
                late_lack += lack;
            }
            f.step(lack, true, held, t0 + clock);
            peak = peak.max(f.target);
            let goal = f.target;
            if queued >= goal {
                clock += IDLE_SLEEP;
                pull(&mut queued, &mut lacked, &mut next, clock);
                continue;
            }
            let run = clock;
            while keep_producing(queued, goal, clock.saturating_sub(run)) {
                clock += Duration::from_secs_f64(CHUNK as f64 / 44_100.0 / speed);
                queued += CHUNK;
                pull(&mut queued, &mut lacked, &mut next, clock);
            }
        }
        let gap = passes.windows(2).map(|w| w[1].saturating_sub(w[0])).max().unwrap_or_default();
        let chunk = Duration::from_secs_f64(CHUNK as f64 / 44_100.0 / 0.5);
        assert!(gap <= SERVE_EVERY + chunk, "the main loop waited {gap:?}");
        assert_eq!(peak, base + FILL_GROW_MAX, "one increase for the whole stall");
        assert_eq!(f.target, base, "back at the setting");
        assert_eq!(late_lack, 0, "no underrun once the machine keeps up");
    }

    fn quiet(f: &mut FillControl, from: Instant, until: Instant, tick: Duration) -> Vec<(Duration, usize)> {
        let mut seen = Vec::new();
        let mut now = from;
        while now < until {
            now += tick;
            f.step(0, true, true, now);
            seen.push((now.duration_since(from), f.target));
        }
        seen
    }

    #[test]
    fn an_isolated_underrun_returns_to_the_setting_within_seconds() {
        let (mut f, t0) = fill(1024, 22_050);
        // One glitch: two growths 250 ms apart, as a long stall gives.
        let first = t0 + Duration::from_secs(10);
        f.step(300, true, true, first);
        f.step(600, true, true, first + FILL_GROW_INTERVAL);
        assert_eq!(f.target, 1024 + 512 + 1024);
        let grown_at = first + FILL_GROW_INTERVAL;
        let seen = quiet(&mut f, grown_at, grown_at + Duration::from_secs(10), Duration::from_millis(10));
        let held = seen.iter().take_while(|(_, t)| *t == 2560).last().map(|(d, _)| *d).unwrap();
        assert!(held + Duration::from_millis(20) >= FILL_RETURN_AFTER, "the margin is kept a moment: {held:?}");
        let back = seen.iter().find(|(_, t)| *t == 1024).map(|(d, _)| *d).expect("back at the setting");
        assert!(back <= Duration::from_secs(4), "back at the setting after {back:?}");
        assert!(
            seen.windows(2).all(|w| w[0].1 - w[1].1 <= ((w[0].1 - 1024) / 2).max(FILL_SHRINK_STEP)),
            "at most half the margin at a time"
        );
        assert!(seen.iter().all(|(_, t)| *t >= 1024), "never below the setting");
        assert!(!f.chronic);
    }

    #[test]
    fn repeated_underruns_keep_the_margin_and_shrink_slowly() {
        let (mut f, t0) = fill(1024, 22_050);
        let mut now = t0 + Duration::from_secs(10);
        // Separate glitches 5 s apart: the first ones are isolated, the fill comes back each time.
        for _ in 1..CHRONIC_EPISODES {
            f.step(100, true, true, now);
            let _ = quiet(&mut f, now, now + Duration::from_secs(5), Duration::from_millis(10));
            now += Duration::from_secs(5);
            assert_eq!(f.target, 1024);
            assert!(!f.chronic);
        }
        f.step(1000, true, true, now);
        assert!(f.chronic, "{CHRONIC_EPISODES} glitches within {CHRONIC_WINDOW:?} are chronic");
        assert_eq!(f.target, 1024 + 1024);
        let held_until = now + FILL_DECAY_AFTER.saturating_sub(Duration::from_millis(20));
        let seen = quiet(&mut f, now, held_until, Duration::from_millis(10));
        assert!(seen.iter().all(|(_, t)| *t == 2048), "the margin is kept while the machine struggles");
        let later = now + FILL_DECAY_AFTER * 2 + Duration::from_millis(20);
        let _ = quiet(&mut f, held_until, later, Duration::from_millis(10));
        // From 15 s on, a step every 3.75 s: at 15, 18.75, 22.5, 26.25 and 30 s.
        assert_eq!(f.target, 2048 - 5 * FILL_SHRINK_STEP, "256 frames per {FILL_DECAY_AFTER:?}");
        // Back at the setting, the struggle is over.
        let _ = quiet(&mut f, later, later + FILL_DECAY_AFTER * 3, Duration::from_millis(100));
        assert_eq!(f.target, 1024);
        assert!(!f.chronic);
    }

    #[test]
    fn two_glitches_far_apart_are_both_isolated() {
        let (mut f, t0) = fill(1024, 22_050);
        let a = t0 + Duration::from_secs(10);
        f.step(100, true, true, a);
        let _ = quiet(&mut f, a, a + Duration::from_secs(20), Duration::from_millis(10));
        let b = a + Duration::from_secs(20);
        f.step(100, true, true, b);
        let _ = quiet(&mut f, b, b + Duration::from_secs(4), Duration::from_millis(10));
        assert_eq!(f.target, 1024);
        assert!(!f.chronic);
    }

    /// Notes `EVERY` frames apart, stamped as the plugin stamps them (`consumed + target_fill +
    /// offset`, never before the last stamp) and applied as the worker applies them (at the stamp,
    /// or where the machine is if it is already past), over blocks of `BLOCK` host frames while `f`
    /// runs from `now`. Returns the most two neighbours moved against each other, in frames, once
    /// the fill is back at `base` (or after `notes` notes when it never moved).
    #[allow(clippy::cast_precision_loss, reason = "a block is 128 frames")]
    fn note_spacing(mut f: FillControl, mut now: Instant, base: usize, notes: usize) -> u64 {
        const BLOCK: u64 = 128;
        const EVERY: u64 = 441;
        let chunk = Options::default().chunk_cycles * SAMPLE_RATE / CPU_HZ;
        let block = Duration::from_secs_f64(BLOCK as f64 / 44_100.0);
        let (mut consumed, mut machine) = (0u64, f.goal() as u64);
        let (mut last_at, mut next_note, mut host) = (0u64, 0u64, 0u64);
        let mut pending: VecDeque<u64> = VecDeque::new();
        let mut applied = Vec::new();
        while f.goal() > base || applied.len() < notes {
            assert!(host < 44_100 * 30, "the fill came back");
            // The plugin: notes due in this block, stamped from the block start.
            while next_note < host + BLOCK {
                let at = (consumed + f.goal() as u64 + (next_note.max(host) - host)).max(last_at);
                pending.push_back(at);
                last_at = at;
                next_note += EVERY;
            }
            consumed += BLOCK;
            host += BLOCK;
            now += block;
            f.step(0, true, true, now);
            f.prebuffer(None, now);
            // The worker: whole chunks until the ring holds the target; MIDI read before each.
            while machine - consumed < f.goal() as u64 {
                while pending.front().is_some_and(|&at| at < machine + chunk) {
                    let at = pending.pop_front().unwrap();
                    applied.push(at.max(machine));
                }
                machine += chunk;
            }
        }
        applied.windows(2).map(|w| (w[1] as i64 - w[0] as i64 - EVERY as i64).unsigned_abs()).max().unwrap()
    }

    /// A capture gives way to a note, a controller or Start, not to the clock ticks a stopped
    /// DAW keeps sending; looking takes nothing from the queue.
    #[test]
    fn a_capture_gives_way_to_music_not_to_the_clock() {
        let (mut tx, mut rx) = rtrb::RingBuffer::<TimedMidi>::new(16);
        let msg = |bytes: [u8; 3], len: u8| TimedMidi { frame: 0, len, bytes };
        assert!(!music_waiting(&mut rx), "nothing queued");
        tx.push(msg([0xF8, 0, 0], 1)).unwrap();
        tx.push(msg([0xFE, 0, 0], 1)).unwrap();
        tx.push(msg([0xF8, 0, 0], 1)).unwrap();
        assert!(!music_waiting(&mut rx), "clock ticks and Active Sensing");
        assert_eq!(rx.slots(), 3, "still queued");
        tx.push(msg([0x90, 60, 100], 3)).unwrap();
        assert!(music_waiting(&mut rx), "a note behind the ticks");
        for bytes in [[0xB0, 1, 64], [0xFA, 0, 0], [0xFC, 0, 0]] {
            let (mut tx, mut rx) = rtrb::RingBuffer::<TimedMidi>::new(4);
            tx.push(msg(bytes, 1)).unwrap();
            assert!(music_waiting(&mut rx), "{bytes:02X?}");
        }
        assert_eq!(rx.slots(), 4);
    }

    /// What a capture's own pause leaves the audio side short of is no want of margin: it neither
    /// grows the fill nor counts as an episode, until the ring has held the target on two looks in a
    /// row (one counted just after the first is still the pause's). An underrun after that counts
    /// as any other.
    #[test]
    fn a_capture_pause_neither_grows_the_fill_nor_counts_as_an_episode() {
        let (mut f, t0) = fill(1024, 22_050);
        f.capture_paused();
        for k in 1..=8u32 {
            f.step(3000, true, false, t0 + FILL_GROW_INTERVAL * k);
        }
        assert_eq!(f.target, 1024, "the pause's underruns");
        assert!(f.episodes[0].is_none(), "no episode");
        f.step(0, true, true, t0 + FILL_GROW_INTERVAL * 9);
        // An underrun of the pause counted just after the ring held the target again.
        f.step(600, true, true, t0 + FILL_GROW_INTERVAL * 10);
        f.step(0, true, true, t0 + FILL_GROW_INTERVAL * 11);
        assert_eq!(f.target, 1024, "a straggler of the pause");
        f.step(600, true, true, t0 + FILL_GROW_INTERVAL * 12);
        f.step(0, true, true, t0 + FILL_GROW_INTERVAL * 13);
        assert_eq!(f.target, 1024 + FILL_GROW_MAX, "a later underrun grows it");
    }

    /// A capture's pre-buffer: the fill goes up by it while it is wanted, and afterwards goes back
    /// in small steps within a second, apart from the margin (an underrun meanwhile grows the
    /// margin, not the pre-buffer).
    #[test]
    fn the_prebuffer_is_kept_while_wanted_and_gone_within_a_second() {
        use crate::state::PREBUFFER;
        let (mut f, t0) = fill(1024, 22_050);
        f.prebuffer(Some(PREBUFFER), t0);
        assert_eq!(f.goal(), 1024 + PREBUFFER);
        f.prebuffer(Some(100), t0 + Duration::from_millis(500));
        assert_eq!(f.goal(), 1024 + PREBUFFER, "kept while wanted");
        let ended = t0 + Duration::from_millis(500);
        let mut now = ended;
        let mut last = f.goal();
        while f.goal() > 1024 {
            now += Duration::from_millis(1);
            f.step(0, true, true, now);
            f.prebuffer(None, now);
            assert!(last - f.goal() <= PREBUFFER_RETURN_STEP, "small steps");
            last = f.goal();
        }
        assert!(now - ended <= Duration::from_secs(1), "gone in {:?}", now - ended);
        // Within a small ring the pre-buffer stops at its end.
        let (mut small, t1) = fill(1024, 4096);
        small.prebuffer(Some(PREBUFFER), t1);
        assert_eq!(small.goal(), 4096);
    }

    /// A capture's pre-buffer is sized to its pause: the expected pause, one host callback and the
    /// slack, less the fill; nothing at a large setting, at most `PREBUFFER` and the ring.
    #[test]
    fn a_capture_boost_is_sized_to_its_pause() {
        use crate::state::{FIRST_PAUSE, PREBUFFER};
        let ms = |n| Duration::from_millis(n);
        // The floor: the target (more than a 768-frame pull) and CAPTURE_FLOOR; 25 ms are 1,103
        // frames, FIRST_PAUSE 3,528; then the slack.
        let (lowest, _) = fill(1024, 22_050);
        assert_eq!(lowest.capture_boost(ms(25), 768), CAPTURE_FLOOR + 1103 + CAPTURE_SLACK);
        assert_eq!(lowest.capture_goal(ms(25), 768), 1024 + CAPTURE_FLOOR + 1103 + CAPTURE_SLACK);
        assert_eq!(lowest.capture_boost(FIRST_PAUSE, 768), CAPTURE_FLOOR + 3528 + CAPTURE_SLACK);
        assert_eq!(lowest.capture_boost(ms(500), 768), PREBUFFER, "at most PREBUFFER");
        // A pull above the target counts instead.
        assert_eq!(lowest.capture_boost(ms(25), 2000), 2000 + CAPTURE_FLOOR + 1103 + CAPTURE_SLACK - 1024);
        let (normal, _) = fill(4096, 22_050);
        assert_eq!(normal.capture_boost(ms(25), 768), CAPTURE_FLOOR + 1103 + CAPTURE_SLACK, "the pause, above the target");
        assert_eq!(normal.capture_goal(FIRST_PAUSE, 832), 4096 + CAPTURE_FLOOR + 3528 + CAPTURE_SLACK);
        let (small, _) = fill(1024, 2048);
        assert_eq!(small.capture_boost(FIRST_PAUSE, 768), 1024, "within the ring");
        assert_eq!(lowest.capture_boost(Duration::MAX, usize::MAX), PREBUFFER, "saturates");
        assert_eq!(lowest.capture_boost(crate::state::MAX_PAUSE, 768), PREBUFFER);
    }

    /// A capture runs on with the host pulling `block`-frame blocks and `pull` told; at every
    /// look that lets it run on, a `larger` block than any before, sent then, must find what it
    /// takes queued. Returns the frames queued when it gave way.
    fn run_capture(f: &FillControl, pull: usize, block: usize, larger: usize) -> usize {
        let shared = Shared::new(0, 4096);
        let (_tx, mut rx) = rtrb::RingBuffer::<TimedMidi>::new(8);
        let none = VecDeque::new();
        let pause = Duration::from_millis(25);
        shared.host_pull.store(pull, Ordering::Relaxed);
        let mut queued = f.capture_goal(pause, pull);
        let mut look = CaptureLook::new(0, pause, f.target);
        let mut start = true;
        while look.give_way(std::mem::take(&mut start), &mut rx, &none, &shared, queued).is_none() {
            assert!(queued >= larger, "a {larger}-frame block now would find {queued} queued: the host would run dry");
            queued -= block;
        }
        queued
    }

    /// A capture never takes the queue below what the worker keeps without one (the fill target),
    /// so a block larger than any before, sent mid-capture, still plays: at Normal with 512-frame
    /// blocks so far, a first 2048-frame block.
    #[test]
    fn a_larger_block_than_ever_mid_capture_at_normal_does_not_run_dry() {
        let (normal, _) = fill(4096, 22_050);
        let left = run_capture(&normal, 512 + 256 + 64, 512, 2048);
        assert!(left + 512 >= capture_floor(832, normal.target), "gave way within a block of its floor ({left})");
    }

    /// Tiny first blocks (64 frames; the pull without the plugin's 512-frame minimum), then a
    /// 512-frame block mid-capture: still played, at Lowest.
    #[test]
    fn a_512_frame_block_after_tiny_ones_mid_capture_does_not_run_dry() {
        let (lowest, _) = fill(1024, 22_050);
        run_capture(&lowest, 64 + 256 + 64, 64, 512);
    }

    /// A host that declares 8192-frame blocks but sends 512: the pull follows the 512 (832 frames),
    /// so at BUFFER 4096 and at LOWEST a capture's goal is within the cover, at least the floor and
    /// the pause, the worker queues up to it, and the capture starts once that is queued. Before the
    /// host has processed a block (pull zero) none starts, however much is queued.
    #[test]
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "a few thousand frames")]
    fn a_capture_starts_once_the_hosts_blocks_are_known_and_covered() {
        use crate::state::{FIRST_PAUSE, PREBUFFER};
        let pull = 512 + 256 + 64;
        let pause = (FIRST_PAUSE.as_secs_f64() * crate::ENGINE_RATE).ceil() as usize;
        // About 7.9k frames at BUFFER 4096, 4.9k at LOWEST: within the cover.
        for (target, about) in [(4096, 7933), (1024, 4861)] {
            let (mut f, t0) = fill(target, 22_050);
            let goal = f.capture_goal(FIRST_PAUSE, pull);
            assert_eq!(goal, about, "{target}");
            assert!(goal >= capture_floor(pull, target) + pause, "{target}: goal {goal} covers the floor and the pause");
            assert!(goal - target < PREBUFFER, "{target}: within the cover");
            f.prebuffer(Some(f.capture_boost(FIRST_PAUSE, pull)), t0);
            assert_eq!(f.goal(), goal, "{target}: the worker queues up to it");
            assert!(!capture_ahead(&f, goal - 1, FIRST_PAUSE, pull), "{target}");
            assert!(capture_ahead(&f, goal, FIRST_PAUSE, pull), "{target}");
            assert!(!capture_ahead(&f, 22_050, FIRST_PAUSE, 0), "{target}: no block processed yet");
        }
    }

    /// A pull the capped goal cannot cover with room for a pause (a host's declared 8,192-frame
    /// maximum before its first block) starts no capture, however much is queued; its real blocks
    /// then do, at BUFFER 4096 (about 7.9k frames) and at LOWEST.
    #[test]
    fn a_pull_beyond_the_cover_starts_no_capture() {
        use crate::state::FIRST_PAUSE;
        let declared = 8192 + 256 + 64;
        let sent = 512 + 256 + 64;
        for target in [4096, 1024] {
            let (f, _) = fill(target, 22_050);
            assert!(!capture_ahead(&f, 22_050, FIRST_PAUSE, declared), "{target}: would give way at once");
            assert!(!capture_ahead(&f, 22_050, Duration::from_millis(1), declared), "{target}: even a short pause");
            assert!(capture_ahead(&f, f.capture_goal(FIRST_PAUSE, sent), FIRST_PAUSE, sent), "{target}: its blocks");
        }
    }

    /// The worker pre-buffers for a waiting capture only once it may start: not while the host's
    /// pull is unknown, and not with no capture waiting.
    #[test]
    fn no_prebuffer_for_a_capture_that_cannot_start() {
        use crate::state::FIRST_PAUSE;
        let (f, _) = fill(1024, 22_050);
        assert_eq!(capture_prebuffer(&f, true, FIRST_PAUSE, 0), None, "the pull is not known");
        assert_eq!(capture_prebuffer(&f, true, FIRST_PAUSE, 8192 + 320), None, "beyond the cover");
        assert_eq!(capture_prebuffer(&f, false, FIRST_PAUSE, 832), None, "none waits");
        assert_eq!(capture_prebuffer(&f, true, FIRST_PAUSE, 832), Some(f.capture_boost(FIRST_PAUSE, 832)));
    }

    /// A capture gives way when the audio queued falls below the floor, and to a message for the
    /// synth whether it is still queued, already taken but not yet played, or from the panel; not
    /// to clock ticks.
    #[test]
    fn a_capture_gives_way_to_the_floor_and_to_music_taken_or_not() {
        use crate::state::GiveWay;
        let shared = Shared::new(0, 4096);
        let (mut tx, mut rx) = rtrb::RingBuffer::<TimedMidi>::new(8);
        let msg = |bytes: [u8; 3]| TimedMidi { frame: 0, len: 3, bytes };
        let mut pending = VecDeque::new();
        let by = Some(100);
        assert_eq!(give_way(&mut rx, &pending, &shared, 1000, 900, by), None);
        assert_eq!(give_way(&mut rx, &pending, &shared, 899, 900, by), Some(GiveWay::Behind));
        pending.push_back(Scheduled { cycle: 0, msg: msg([0xF8, 0, 0]) });
        assert_eq!(give_way(&mut rx, &pending, &shared, 1000, 900, by), None, "a clock tick taken");
        pending.push_back(Scheduled { cycle: 9, msg: msg([0x90, 60, 100]) });
        assert_eq!(give_way(&mut rx, &pending, &shared, 1000, 900, by), Some(GiveWay::Music), "a note taken");
        assert_eq!(give_way(&mut rx, &pending, &shared, 1000, 900, Some(8)), None, "a note due after the pause");
        assert_eq!(give_way(&mut rx, &pending, &shared, 1000, 900, None), None, "taken, the host not pulling");
        pending.clear();
        tx.push(msg([0x90, 60, 100])).unwrap();
        assert_eq!(give_way(&mut rx, &pending, &shared, 1000, 900, None), Some(GiveWay::Music), "a note queued");
        let _ = rx.pop();
        shared.panel_in.store(1, Ordering::SeqCst);
        assert_eq!(give_way(&mut rx, &pending, &shared, 1000, 900, None), Some(GiveWay::Music), "a panel input");
    }

    /// A note taken into `pending` that the host's stop left there (past the machine's position,
    /// no audio pulled) does not make every capture give way; once the host pulls, one due within
    /// the pause does, and one due after it does not.
    #[test]
    fn a_note_left_pending_holds_a_capture_back_only_while_the_host_pulls() {
        use crate::state::GiveWay;
        let shared = Shared::new(0, 4096);
        let (_tx, mut rx) = rtrb::RingBuffer::<TimedMidi>::new(8);
        let note = TimedMidi { frame: 0, len: 3, bytes: [0x90, 60, 100] };
        let at = 1_000_000;
        // 25 ms at the CPU clock.
        let pause = Duration::from_millis(25);
        let within = VecDeque::from([Scheduled { cycle: at + CPU_HZ / 100, msg: note }]);
        let after = VecDeque::from([Scheduled { cycle: at + CPU_HZ / 20, msg: note }]);
        // The floor: 812 + CAPTURE_FLOOR = 900.
        shared.host_pull.store(900 - CAPTURE_FLOOR, Ordering::Relaxed);
        let mut look = CaptureLook::new(at, pause, 1024);
        assert_eq!(look.give_way(true, &mut rx, &within, &shared, 3000), None, "a capture starts");
        for _ in 0..100 {
            assert_eq!(look.give_way(false, &mut rx, &within, &shared, 3000), None, "the host stopped");
        }
        assert_eq!(look.give_way(false, &mut rx, &within, &shared, 2900), Some(GiveWay::Music), "pulled: due in the pause");
        // The next capture looks afresh: what the last one saw pulled is not a pull for it.
        assert_eq!(look.give_way(true, &mut rx, &within, &shared, 2900), None, "the next capture starts");
        assert_eq!(look.give_way(false, &mut rx, &within, &shared, 2900), None, "nothing pulled since");
        let mut look = CaptureLook::new(at, pause, 1024);
        assert_eq!(look.give_way(true, &mut rx, &after, &shared, 3000), None);
        assert_eq!(look.give_way(false, &mut rx, &after, &shared, 2900), None, "pulled: due after the pause");
        assert_eq!(look.give_way(false, &mut rx, &after, &shared, 899), Some(GiveWay::Behind));
        let mut far = CaptureLook::new(u64::MAX - 5, Duration::MAX, 1024);
        assert_eq!(far.give_way(true, &mut rx, &after, &shared, 3000), None, "no overflow");
    }

    /// The floor follows the host's pull at every look: a larger block than any before, sent
    /// mid-capture, makes the capture give way at the next look.
    #[test]
    fn a_larger_block_mid_capture_raises_the_floor_at_once() {
        use crate::state::GiveWay;
        let shared = Shared::new(0, 4096);
        let (_tx, mut rx) = rtrb::RingBuffer::<TimedMidi>::new(8);
        let none = VecDeque::new();
        shared.host_pull.store(512 + 256 + 64, Ordering::Relaxed);
        let mut look = CaptureLook::new(0, Duration::from_millis(25), 1024);
        assert_eq!(look.give_way(true, &mut rx, &none, &shared, 3000), None);
        assert_eq!(look.give_way(false, &mut rx, &none, &shared, 2500), None, "a 512-frame block pulled");
        shared.host_pull.store(4096 + 256 + 64, Ordering::Relaxed);
        assert_eq!(look.give_way(false, &mut rx, &none, &shared, 2500), Some(GiveWay::Behind), "a 4096-frame block comes");
    }

    /// Notes sent while the pre-buffer goes back keep their spacing: off by at most the chunk the
    /// machine rounds to and one step, 69 frames (1.6 ms).
    #[test]
    fn notes_keep_their_spacing_while_the_prebuffer_returns() {
        let chunk = Options::default().chunk_cycles * SAMPLE_RATE / CPU_HZ;
        let (mut f, t0) = fill(1024, 22_050);
        let now = t0 + Duration::from_secs(10);
        f.prebuffer(Some(crate::state::PREBUFFER), now);
        let returning = note_spacing(f, now, 1024, 200);
        assert!(returning <= chunk + PREBUFFER_RETURN_STEP as u64, "{returning} frames off");
    }

    /// A lower target moves the stamps back at once while the machine is still ahead by the old
    /// fill, so the fill shrinks in small steps: notes keep their spacing within a step (1.5 ms)
    /// beyond the chunk the machine already rounds to when the fill does not move.
    #[test]
    fn notes_keep_their_spacing_while_the_fill_shrinks() {
        let (f, t0) = fill(1024, 22_050);
        let steady = note_spacing(f, t0 + Duration::from_secs(10), 1024, 200);
        let (mut f, t0) = fill(1024, 22_050);
        let now = t0 + Duration::from_secs(10);
        f.step(1500, true, true, now);
        f.step(1500, true, true, now + FILL_GROW_INTERVAL);
        assert_eq!(f.target, 1024 + 2 * FILL_GROW_MAX);
        let shrinking = note_spacing(f, now + FILL_GROW_INTERVAL, 1024, 0);
        assert!(
            shrinking <= steady + FILL_SHRINK_STEP as u64,
            "notes moved by up to {shrinking} frames against each other while shrinking, {steady} at a steady fill"
        );
    }

    /// The worker's rule (produce whole chunks while the ring holds less than the target, else
    /// wait) against the real audio port: a shrinking target never loses or repeats a frame.
    #[test]
    #[allow(clippy::cast_precision_loss, clippy::float_cmp, reason = "frame numbers below 2^24 are exact in f32")]
    fn shrinking_the_fill_only_makes_the_worker_wait() {
        const CAP: usize = 22_050;
        const CHUNK: usize = 64;
        const BLOCK: usize = 512;
        let (mut port, mut tx) = crate::port::AudioPort::detached(CAP);
        let (mut f, t0) = fill(1024, CAP);
        let mut next = 0u32;
        let produce = |tx: &mut rtrb::Producer<[f32; 2]>, next: &mut u32, target: usize| {
            while CAP - tx.slots() < target {
                for _ in 0..CHUNK {
                    tx.push([1.0, *next as f32]).unwrap();
                    *next += 1;
                }
            }
        };
        produce(&mut tx, &mut next, f.target);
        let mut heard = Vec::new();
        let mut out = vec![[0.0f32; 2]; BLOCK];
        let block = Duration::from_secs_f64(BLOCK as f64 / 44_100.0);
        let mut now = t0 + Duration::from_secs(10);
        let mut lacks = Vec::new();
        let mut targets = Vec::new();
        for i in 0..800 {
            now += block;
            let got = port.pop_frames(&mut out);
            // The port fades in after the gap: the frame's number is the ratio of its channels.
            heard.extend(out[..got].iter().map(|fr| (fr[1] / fr[0]).round()));
            lacks.push(BLOCK - got);
            f.step(BLOCK - got, true, true, now);
            targets.push(f.target);
            // A stall: the worker makes nothing for three blocks, so the port runs dry once.
            if !(100..103).contains(&i) {
                produce(&mut tx, &mut next, f.target);
            }
        }
        assert!(targets.iter().any(|&t| t > 1024), "the stall grew the fill");
        assert_eq!(targets.last().copied(), Some(1024), "and it came back to the setting");
        assert!(targets.windows(2).any(|w| w[1] < w[0]), "by shrinking");
        let short: Vec<_> = lacks.iter().enumerate().filter(|(_, n)| **n > 0).collect();
        assert!(short.iter().all(|(i, _)| (100..104).contains(i)), "short only in the stall: {short:?}");
        assert!(heard.iter().enumerate().all(|(i, &v)| v == i as f32), "every frame played once, in order");
        assert_eq!(heard.len() + port.available(), next as usize, "nothing dropped");
    }

    #[test]
    fn a_new_setting_lifts_the_fill_at_once_and_a_lower_one_drops_the_growth() {
        let (mut f, t0) = fill(1024, 22_050);
        f.step(100, true, true, t0 + FILL_GROW_INTERVAL);
        assert_eq!(f.target, 1536);
        f.set_base(4096);
        assert_eq!((f.base, f.target), (4096, 4096));
        f.step(100, true, true, t0 + FILL_GROW_INTERVAL * 2);
        assert_eq!(f.target, 4096 + 512);
        f.set_base(2048);
        assert_eq!((f.base, f.target), (2048, 2048), "a lower setting wins over what underruns added");
        f.set_base(1_000_000);
        assert_eq!(f.base, 22_050, "the setting is held to what the ring can queue");
    }

    #[test]
    fn the_assignments_count_as_sent_only_once_they_leave_the_outbox() {
        let keep = setup_messages();
        let mut outbox = SysexOutbox::vsynth();
        for msg in &keep {
            outbox.push(msg.clone());
        }
        let mut now = 0;
        for _ in &keep {
            assert!(!assignments_sent(&outbox, &keep), "still waiting in the outbox");
            assert!(outbox.due(now).is_some());
            now += 1_000_000;
        }
        assert!(assignments_sent(&outbox, &keep));
    }

    #[test]
    fn the_setup_waits_for_the_settle_time_and_is_assigned_once() {
        let mut w = OsWatch::default();
        assert_eq!(w.step(false, 0), OsEdge::None);
        assert_eq!(w.step(true, 100), OsEdge::None);
        assert_eq!(w.step(true, 100 + CONTROLLER_SETTLE_CYCLES - 1), OsEdge::None);
        assert_eq!(w.step(true, 100 + CONTROLLER_SETTLE_CYCLES), OsEdge::Assign);
        assert_eq!(w.step(true, 100 + 3 * CONTROLLER_SETTLE_CYCLES), OsEdge::None);
    }

    #[test]
    fn an_os_running_at_start_is_assigned_at_once() {
        let mut w = OsWatch::starting(true, 5_000);
        assert_eq!(w.step(true, 5_000), OsEdge::Assign);
        let mut w = OsWatch::starting(false, 5_000);
        assert_eq!(w.step(true, 5_000), OsEdge::None);
    }

    #[test]
    fn a_flicker_shorter_than_the_settle_time_assigns_nothing() {
        let mut w = OsWatch::default();
        assert_eq!(w.step(true, 0), OsEdge::None);
        assert_eq!(w.step(true, CONTROLLER_SETTLE_CYCLES - 1), OsEdge::None);
        assert_eq!(w.step(false, CONTROLLER_SETTLE_CYCLES), OsEdge::None);
        // The wait starts over when the OS comes back.
        assert_eq!(w.step(true, CONTROLLER_SETTLE_CYCLES + 10), OsEdge::None);
        assert_eq!(w.step(true, 2 * CONTROLLER_SETTLE_CYCLES + 9), OsEdge::None);
        assert_eq!(w.step(true, 2 * CONTROLLER_SETTLE_CYCLES + 10), OsEdge::Assign);
    }

    #[test]
    fn losing_the_os_clears_and_its_return_assigns_again() {
        let mut w = OsWatch::default();
        assert_eq!(w.step(true, 0), OsEdge::None);
        assert_eq!(w.step(true, CONTROLLER_SETTLE_CYCLES), OsEdge::Assign);
        assert_eq!(w.step(false, CONTROLLER_SETTLE_CYCLES + 1), OsEdge::Clear);
        assert_eq!(w.step(false, CONTROLLER_SETTLE_CYCLES + 2), OsEdge::None);
        let back = 10 * CONTROLLER_SETTLE_CYCLES;
        assert_eq!(w.step(true, back), OsEdge::None);
        assert_eq!(w.step(true, back + CONTROLLER_SETTLE_CYCLES), OsEdge::Assign);
    }

    #[test]
    fn a_program_change_keeps_the_queued_controller_setup() {
        let shared = Shared::new(0, 4096);
        let mut card = CardSync::new(CardMode::VSynth);
        let setup = setup_messages();
        for msg in &setup {
            card.outbox.push(msg.clone());
        }
        card.outbox.push(vec![0xF0, 0x41, 0xF7]);
        card.keep = setup.clone();
        card.drop_pending_sysex(&shared);
        for msg in &setup {
            assert!(card.outbox.contains(msg), "a queued assignment was dropped");
        }
        assert!(!card.outbox.contains(&[0xF0, 0x41, 0xF7]));
        card.clear_controllers(&shared);
        assert!(card.keep.is_empty());
    }

    #[test]
    fn a_new_clock_source_replaces_the_one_kept_for_program_changes() {
        let shared = Shared::new(0, 4096);
        let mut card = CardSync::new(CardMode::VSynth);
        card.keep = vec![crate::controllers::clock_source_message(false)];
        card.keep.extend(setup_messages());
        let mut m = Machine::new(vec![0; 0x20000], machine::Model::VSynthXt, None);
        card.set_clock_source(&mut m, true);
        let clocks: Vec<&Vec<u8>> = card.keep.iter().filter(|k| k.get(6..10) == Some(&[0x02, 0x00, 0x00, 0x08][..])).collect();
        assert_eq!(clocks, vec![&crate::controllers::clock_source_message(true)]);
        card.drop_pending_sysex(&shared);
        assert!(card.outbox.contains(&crate::controllers::clock_source_message(true)));
    }

    #[test]
    fn a_file_load_queues_unmerged_and_ends_with_a_name_refresh() {
        let mut card = CardSync::new(CardMode::Vc1);
        let msg = card_sysex::dt1(Model::Vc1, 128, &[0x01]);
        card.load_file(vec![msg.clone(), msg]);
        assert!(card.file_loading);
        assert_eq!(card.outbox.file_len(), 2);
        // Cancel drops what waits; the end of the load then refreshes the stored names.
        card.outbox.clear_file();
        card.finish_file_load(1_000);
        assert_eq!(card.outbox.len(), 64);
        assert_eq!(card.names_until, 1_000 + NAMES_CYCLES);
        assert!(card.catalog_at.is_none());
    }

    #[test]
    fn a_vsynth_file_load_schedules_a_catalog_read_one_second_later() {
        let mut card = CardSync::new(CardMode::VSynth);
        card.finish_file_load(5_000);
        assert_eq!(card.catalog_at, Some(5_000 + CPU_HZ));
        assert!(card.outbox.is_empty());
    }

    #[test]
    fn no_assignments_means_none_sent() {
        assert!(!assignments_sent(&SysexOutbox::vsynth(), &[]));
    }
}
