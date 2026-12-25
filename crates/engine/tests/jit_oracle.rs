//! Exactness oracle for the JIT and idle skipping on the real OS while notes play: the same chord,
//! from the same boot snapshot, run once with the JIT (exact timing) and idle skipping on and once
//! on the plain interpreter, must give the same audio, CPU state, SDRAM and counters. A second test
//! runs the chord with block timing, as the engine does: its audio must stay within 1 dB of the
//! exact run's, window by window, and be the same in two runs.
//!
//! Needs the user's V-Synth XT OS package, which is not in the repository. Set `VSYNTH_XT_ZIP` to
//! its path to run; without it the test prints a skip note and passes. `VSYNTH_XT_CACHE` may name the
//! boot-snapshot cache to use (default: a folder under the system temp directory).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use machine::Machine;
use machine::dsp::{CPU_HZ, DspEngine};
use vxt_engine::{Config, Engine, Status};

fn zip() -> Option<PathBuf> {
    let zip = std::env::var_os("VSYNTH_XT_ZIP").map(PathBuf::from);
    if zip.is_none() {
        eprintln!("skipped: set VSYNTH_XT_ZIP to the V-Synth XT OS package to run this test");
    }
    zip
}

fn cache_dir() -> PathBuf {
    std::env::var_os("VSYNTH_XT_CACHE").map_or_else(|| std::env::temp_dir().join("vxt-jit-oracle-cache"), PathBuf::from)
}

/// The boot snapshot for the package and its package hash, booting through the engine first if the
/// cache lacks it.
fn snapshot(zip: &Path) -> (PathBuf, String) {
    let cache = cache_dir();
    let hash = vxt_engine::cache::hash_file(zip).expect("hash package");
    let snap = vxt_engine::cache::snapshot_path(&cache, &hash);
    if vxt_engine::cache::load_snapshot(&snap, &hash).is_err() {
        let engine = Engine::start(Config::new(zip, &cache)).expect("spawn engine");
        let status = engine.wait_ready(Duration::from_hours(1));
        assert!(matches!(status, Status::Ready { .. }), "boot failed: {status:?}");
    }
    assert!(snap.is_file(), "no boot snapshot at {}", snap.display());
    (snap, hash)
}

/// A machine at the play screen with audio running; `jit` turns on the JIT and idle skipping, as
/// the engine runs it, otherwise every step is interpreted.
fn machine(snap: &Path, hash: &str, jit: bool) -> Machine {
    let mut m = vxt_engine::cache::load_snapshot(snap, hash).expect("load snapshot");
    m.idle_profile = false;
    m.idle_skip = jit;
    if jit {
        m.enable_jit().expect("JIT");
        m.set_jit_async(false).expect("JIT sync");
    }
    m.board.dsp_enabled = true;
    m.board.dsp.set_engine(DspEngine::Native);
    m.board.irl_sources.clear();
    vxt_engine::setup::enable_audio(&mut m, vxt_engine::setup::AUDIO_PERIOD_CYCLES);
    m.board.audio_capture.clear();
    m
}

/// [`machine`] with the JIT and idle skipping on, and compiled code in block timing (as the engine
/// runs it, see `Machine::set_block_timing`).
fn block_machine(snap: &Path, hash: &str) -> Machine {
    let mut m = machine(snap, hash, true);
    m.set_block_timing(true);
    m
}

/// Run until `end` cycles in slices of 1/50 s, collecting the DSP's stereo output.
fn run_to(m: &mut Machine, end: u64, out: &mut Vec<[i32; 2]>) {
    while m.cycles < end {
        m.run_cycles((m.cycles + CPU_HZ / 50).min(end));
        out.extend(m.board.dsp.take_capture());
    }
}

/// A four-note chord held for 1.5 s, then released for 1 s.
fn play(m: &mut Machine) -> Vec<[i32; 2]> {
    let start = m.cycles;
    let mut out = Vec::new();
    m.board.soc.serial_rx_push(1, &[0x90, 48, 100, 52, 100, 55, 100, 59, 100]);
    run_to(m, start + CPU_HZ * 3 / 2, &mut out);
    m.board.soc.serial_rx_push(1, &[0x80, 48, 0, 52, 0, 55, 0, 59, 0]);
    run_to(m, start + CPU_HZ * 5 / 2, &mut out);
    out
}

#[test]
fn jit_and_idle_skip_match_the_interpreter_while_playing() {
    let Some(zip) = zip() else { return };
    let (snap, hash) = snapshot(&zip);

    let t = Instant::now();
    let mut fast = machine(&snap, &hash, true);
    let fast_out = play(&mut fast);
    let fast_time = t.elapsed();

    let t = Instant::now();
    let mut slow = machine(&snap, &hash, false);
    let slow_out = play(&mut slow);
    let slow_time = t.elapsed();

    eprintln!("jit + idle skip {fast_time:.2?}, interpreter {slow_time:.2?}, {} frames", fast_out.len());
    if let Some(j) = fast.jit_stats() {
        eprintln!("jit: block steps {}, fallback steps {}, compiled {}", j.block_steps, j.fallback_steps, j.compiled);
    }
    assert!(fast_out.iter().any(|f| f[0] != 0 || f[1] != 0), "the chord made no sound");
    assert_eq!(fast.cycles, slow.cycles, "cycle counts differ");
    assert_eq!(fast.steps, slow.steps, "step counts differ");
    assert_eq!(fast.cpu.retired, slow.cpu.retired, "retired instruction counts differ");
    assert_eq!(fast_out.len(), slow_out.len(), "frame counts differ");
    let first_diff = fast_out.iter().zip(&slow_out).position(|(a, b)| a != b);
    assert_eq!(first_diff, None, "audio differs from frame {first_diff:?}");
    assert_eq!(format!("{:?}", fast.cpu), format!("{:?}", slow.cpu), "CPU state differs");
    assert!(fast.board.sdram == slow.board.sdram, "SDRAM differs");
}

/// Frames per level window: 0.1 s.
const WINDOW: usize = 4410;
/// Windows quieter than this in the reference run are not compared by level.
const FLOOR_DB: f64 = -60.0;
/// Largest level difference allowed per window and channel.
const TOLERANCE_DB: f64 = 1.0;

/// RMS level of channel `ch` of `frames` in dBFS (full scale is `2^31`); `-inf` for digital silence.
#[allow(clippy::cast_precision_loss, reason = "levels")]
fn level_db(frames: &[[i32; 2]], ch: usize) -> f64 {
    let sum: f64 = frames.iter().map(|f| (f64::from(f[ch]) / 2_147_483_648.0).powi(2)).sum();
    let rms = (sum / frames.len().max(1) as f64).sqrt();
    20.0 * rms.log10()
}

#[test]
fn block_timing_stays_within_1_db_of_exact_timing_and_is_deterministic() {
    let Some(zip) = zip() else { return };
    let (snap, hash) = snapshot(&zip);

    let t = Instant::now();
    let mut exact = machine(&snap, &hash, true);
    let exact_out = play(&mut exact);
    let exact_time = t.elapsed();

    let t = Instant::now();
    let mut block = block_machine(&snap, &hash);
    let block_out = play(&mut block);
    let block_time = t.elapsed();

    let mut again = block_machine(&snap, &hash);
    let again_out = play(&mut again);

    eprintln!("exact timing {exact_time:.2?}, block timing {block_time:.2?}, {} frames", block_out.len());
    for (name, m) in [("exact", &exact), ("block", &block)] {
        if let Some(j) = m.jit_stats() {
            eprintln!("{name}: block steps {}, fallback steps {}, compiled {}", j.block_steps, j.fallback_steps, j.compiled);
        }
    }
    assert!(block_out.iter().any(|f| f[0] != 0 || f[1] != 0), "the chord made no sound");
    assert_eq!(block_out.len(), exact_out.len(), "frame counts differ");

    // Window by window: within the tolerance where the exact run is above the floor, digital
    // silence where it is silent.
    let mut worst = (0.0f64, 0usize, 0usize);
    let mut failures = Vec::new();
    for (w, (e, b)) in exact_out.chunks(WINDOW).zip(block_out.chunks(WINDOW)).enumerate() {
        for ch in 0..2 {
            let (le, lb) = (level_db(e, ch), level_db(b, ch));
            if le == f64::NEG_INFINITY {
                if lb != f64::NEG_INFINITY {
                    failures.push(format!("window {w} ch {ch}: exact silent, block {lb:.2} dBFS"));
                }
                continue;
            }
            if le <= FLOOR_DB {
                continue;
            }
            let diff = (lb - le).abs();
            if diff > worst.0 || diff.is_nan() {
                worst = (diff, w, ch);
            }
            if diff.is_nan() || diff > TOLERANCE_DB {
                failures.push(format!("window {w} ch {ch}: exact {le:.2} dBFS, block {lb:.2} dBFS"));
            }
        }
    }
    let differing = exact_out.iter().zip(&block_out).filter(|(a, b)| a != b).count();
    let first = exact_out.iter().zip(&block_out).position(|(a, b)| a != b);
    eprintln!("frames that differ from the exact run: {differing} (first {first:?})");
    eprintln!("largest per-window level difference: {:.5} dB (window {}, channel {})", worst.0, worst.1, worst.2);
    assert!(failures.is_empty(), "levels differ by more than {TOLERANCE_DB} dB:\n{}", failures.join("\n"));

    // Block timing is deterministic: the same start gives the same audio and the same machine.
    assert_eq!(again_out.len(), block_out.len(), "frame counts differ between block-timing runs");
    let first_diff = again_out.iter().zip(&block_out).position(|(a, b)| a != b);
    assert_eq!(first_diff, None, "block-timing audio differs between runs from frame {first_diff:?}");
    assert_eq!(again.cycles, block.cycles, "block-timing cycle counts differ between runs");
    assert_eq!(format!("{:?}", again.cpu), format!("{:?}", block.cpu), "block-timing CPU states differ between runs");
}
