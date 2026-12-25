//! Controller CC tests: once the System slots carry the plugin's CC numbers, a CC on the controller
//! channel moves the matching matrix source of the current patch.
//!
//! Needs the user's V-Synth XT OS package, which is not in the repository. Set `VSYNTH_XT_ZIP` to
//! its path to run; without it the tests print a skip note and pass. `VSYNTH_XT_CACHE` may name the
//! boot-snapshot cache to use (default: a folder under the system temp directory).

#![allow(clippy::cast_precision_loss, reason = "sample sums are only compared in decibels")]

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use machine::Machine;
use machine::dsp::DspEngine;
use vxt_engine::controllers::{CHANNEL, CONTROLLER_SETTLE_CYCLES, Controller, cc, setup_messages};
use vxt_engine::synth_state::{MatrixField, addr_patch_common, dt1_biased, dt1_u7, matrix_pid};
use vxt_engine::{AudioPort, Config, Engine, EngineHandle, Status};

/// CPU cycles per second of emulated time.
const CPU_HZ: u64 = machine::dsp::CPU_HZ;

/// Matrix source values (the source list is OFF, CC01–95 with 32 unused, BEND, AFT, +PAD-X, +PAD-Y,
/// PAD-X, PAD-Y, TRIP-R, BEAM-L, BEAM-R, KNOB1, KNOB2, VELO, KEYF).
const SRC_PAD_X: i32 = 100;
const SRC_PAD_Y: i32 = 101;
const SRC_BEAM_L: i32 = 103;
const SRC_BEAM_R: i32 = 104;
const SRC_KNOB1: i32 = 105;
const SRC_KNOB2: i32 = 106;
/// Matrix destination value of the TVA level.
const DEST_TVA_LEVEL: i32 = 65;

/// The boot snapshot for the package and its package hash, booting through the engine first if the
/// cache lacks it.
fn snapshot() -> Option<(PathBuf, String)> {
    let Some(zip) = std::env::var_os("VSYNTH_XT_ZIP").map(PathBuf::from) else {
        eprintln!("skipped: set VSYNTH_XT_ZIP to the V-Synth XT OS package to run this test");
        return None;
    };
    let cache = cache_dir();
    let hash = vxt_engine::cache::hash_file(&zip).expect("hash package");
    let snap = vxt_engine::cache::snapshot_path(&cache, &hash);
    if vxt_engine::cache::load_snapshot(&snap, &hash).is_err() {
        let engine = Engine::start(Config::new(&zip, &cache)).expect("spawn engine");
        let status = engine.wait_ready(Duration::from_hours(1));
        assert!(matches!(status, Status::Ready { .. }), "boot failed: {status:?}");
    }
    assert!(snap.is_file(), "no boot snapshot at {}", snap.display());
    Some((snap, hash))
}

/// A machine at the play screen, prepared as the engine runs it (JIT compiling on this thread, so
/// the result does not depend on timing).
fn machine(snap: &Path, hash: &str) -> Machine {
    let mut m = vxt_engine::cache::load_snapshot(snap, hash).expect("load boot snapshot");
    m.idle_skip = true;
    m.idle_profile = false;
    m.enable_jit().expect("JIT");
    m.set_jit_async(false).expect("JIT sync");
    m.board.dsp_enabled = true;
    m.board.dsp.set_engine(DspEngine::Native);
    m.board.irl_sources.clear();
    vxt_engine::setup::enable_audio(&mut m, vxt_engine::setup::AUDIO_PERIOD_CYCLES);
    m.board.audio_capture.clear();
    m
}

/// Run for `secs` of emulated time and return the DSP's stereo output.
fn run(m: &mut Machine, secs: f64) -> Vec<[i32; 2]> {
    let end = m.cycles + (secs * CPU_HZ as f64) as u64;
    let mut out = Vec::new();
    while m.cycles < end {
        m.run_cycles((m.cycles + CPU_HZ / 50).min(end));
        out.extend(m.board.dsp.take_capture());
    }
    out
}

/// Send `bytes` to MIDI IN and give the OS a moment to take them (a burst overruns MIDI IN).
fn send(m: &mut Machine, bytes: &[u8]) {
    m.board.soc.serial_rx_push(1, bytes);
    let _ = run(m, 0.04);
}

fn rms(frames: &[[i32; 2]]) -> f64 {
    let sum: f64 = frames.iter().flatten().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum / (2.0 * frames.len().max(1) as f64)).sqrt()
}

/// Route matrix slot 0 from `source` to the TVA level at sense -63.
fn route_to_level(m: &mut Machine, source: i32) {
    send(m, &dt1_u7(addr_patch_common(matrix_pid(0, MatrixField::Source)), source as u8));
    send(m, &dt1_u7(addr_patch_common(matrix_pid(0, MatrixField::Dest1)), DEST_TVA_LEVEL as u8));
    send(m, &dt1_biased(addr_patch_common(matrix_pid(0, MatrixField::Sens1)), -63, 64));
}

/// The level change in decibels from `cc(c)` at 0 to `cc(c)` at 127, with a note held.
fn level_change(m: &mut Machine, c: Controller) -> f64 {
    let status = 0xB0 | CHANNEL;
    send(m, &[status, cc(c), 0]);
    let _ = run(m, 0.3);
    let low = rms(&run(m, 0.4));
    send(m, &[status, cc(c), 127]);
    let _ = run(m, 0.3);
    let high = rms(&run(m, 0.4));
    send(m, &[status, cc(c), 0]);
    assert!(low > 1000.0, "the held note is silent (rms {low:.0})");
    20.0 * (high.max(1.0) / low).log10()
}

/// A machine with the controller slots assigned and a note held on the controller channel.
fn prepared(snap: &Path, hash: &str) -> Machine {
    let mut m = machine(snap, hash);
    for msg in setup_messages() {
        send(&mut m, &msg);
    }
    send(&mut m, &[0x90 | CHANNEL, 60, 100]);
    let _ = run(&mut m, 0.5);
    m
}

#[test]
fn firmware_c1_cc_moves_a_knob1_destination() {
    let Some((snap, hash)) = snapshot() else { return };
    let mut m = prepared(&snap, &hash);
    route_to_level(&mut m, SRC_KNOB1);
    let change = level_change(&mut m, Controller::C1);
    eprintln!("C1 (CC{}) 0 -> 127 with KNOB1 -> TVA level -63: {change:+.1} dB", cc(Controller::C1));
    assert!(change <= -6.0, "C1 did not lower the level through KNOB1: {change:+.1} dB");
}

#[test]
fn firmware_every_controller_moves_its_sources() {
    let Some((snap, hash)) = snapshot() else { return };
    let mut m = prepared(&snap, &hash);
    let cases = [
        (SRC_KNOB1, Controller::C1),
        (SRC_KNOB2, Controller::C2),
        (SRC_PAD_X, Controller::PadX),
        (SRC_PAD_Y, Controller::PadY),
        (SRC_BEAM_L, Controller::Beam),
        (SRC_BEAM_R, Controller::Beam),
    ];
    for (source, c) in cases {
        route_to_level(&mut m, source);
        let change = level_change(&mut m, c);
        eprintln!("source {source} by {c:?} (CC{}): {change:+.1} dB", cc(c));
        assert!(change <= -6.0, "{c:?} did not move source {source}: {change:+.1} dB");
    }
    // A controller does not move another controller's source.
    route_to_level(&mut m, SRC_KNOB1);
    let change = level_change(&mut m, Controller::C2);
    eprintln!("source KNOB1 by C2: {change:+.1} dB");
    assert!(change > -6.0, "C2 moved KNOB1: {change:+.1} dB");
}

#[test]
fn firmware_without_the_setup_c1_moves_nothing() {
    let Some((snap, hash)) = snapshot() else { return };
    let mut m = machine(&snap, &hash);
    send(&mut m, &[0x90 | CHANNEL, 60, 100]);
    let _ = run(&mut m, 0.5);
    route_to_level(&mut m, SRC_KNOB1);
    let change = level_change(&mut m, Controller::C1);
    eprintln!("C1 before the System slots are assigned: {change:+.1} dB");
    assert!(change > -6.0, "CC{} moved KNOB1 before the setup: {change:+.1} dB", cc(Controller::C1));
}

/// The cache folder for the engine tests: the one the snapshot helper uses.
fn cache_dir() -> PathBuf {
    std::env::var_os("VSYNTH_XT_CACHE")
        .map_or_else(|| std::env::temp_dir().join("vxt-controllers-test-cache"), PathBuf::from)
}

/// Pull audio at the real-time rate for `wall`, as a host does, and return its RMS level.
fn paced_rms(audio: &mut AudioPort, wall: Duration) -> f64 {
    let start = Instant::now();
    let mut block = [[0.0f32; 2]; 512];
    let mut pulled = 0u64;
    let (mut sum, mut count) = (0.0f64, 0usize);
    while start.elapsed() < wall {
        let n = audio.pop_frames(&mut block);
        for &s in block[..n].iter().flatten() {
            sum += f64::from(s) * f64::from(s);
            count += 1;
        }
        pulled += block.len() as u64;
        let due = Duration::from_secs_f64(pulled as f64 / 44_100.0);
        if let Some(wait) = due.checked_sub(start.elapsed()) {
            std::thread::sleep(wait);
        }
    }
    (sum / count.max(1) as f64).sqrt()
}

/// Play until the outbox has sent its queued `SysEx`, then a moment more, so a write has taken effect.
fn settle(engine: &EngineHandle, audio: &mut AudioPort) {
    let start = Instant::now();
    while engine.sysex_queued() > 0 && start.elapsed() < Duration::from_secs(30) {
        let _ = paced_rms(audio, Duration::from_millis(20));
    }
    let _ = paced_rms(audio, Duration::from_millis(100));
}

/// Start the engine on the package and wait until it is Ready and has played a second. When
/// `program_change` is set, a host Program Change on the controller channel is queued on the audio
/// port before the worker starts, so the worker takes it from the host MIDI queue right after the
/// controller setup has been queued.
fn start_engine(zip: &Path, program_change: bool) -> (EngineHandle, AudioPort) {
    let mut engine = Engine::start(Config::new(zip, cache_dir())).expect("spawn engine");
    let mut audio = engine.take_audio().expect("audio port");
    if program_change {
        assert!(audio.send_midi(0, &[0xC0 | CHANNEL, 0]), "host MIDI queue full");
    }
    let status = engine.wait_ready(Duration::from_mins(15));
    assert!(matches!(status, Status::Ready { .. }), "boot failed: {status:?}");
    let gate = Instant::now();
    while !audio.is_ready() && gate.elapsed() < Duration::from_mins(2) {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(audio.is_ready(), "the audio side never became ready");
    let gate = Instant::now();
    while !audio.controllers_assigned() && gate.elapsed() < Duration::from_mins(2) {
        let _ = paced_rms(&mut audio, Duration::from_millis(100));
    }
    assert!(audio.controllers_assigned(), "the controller CC assignments never left the outbox");
    let _ = paced_rms(&mut audio, Duration::from_secs(1));
    (engine, audio)
}

/// Route matrix slot 0 from KNOB1 to the TVA level at sense -63, hold a note, then send `cc(c)` at 0
/// and at 127. Returns the level change in decibels.
fn engine_level_change(engine: &EngineHandle, audio: &mut AudioPort, c: Controller) -> f64 {
    let status = 0xB0 | CHANNEL;
    assert!(engine.send_midi_raw(vec![0x90 | CHANNEL, 60, 100]), "worker stopped");
    for msg in [
        dt1_u7(addr_patch_common(matrix_pid(0, MatrixField::Source)), SRC_KNOB1 as u8),
        dt1_u7(addr_patch_common(matrix_pid(0, MatrixField::Dest1)), DEST_TVA_LEVEL as u8),
        dt1_biased(addr_patch_common(matrix_pid(0, MatrixField::Sens1)), -63, 64),
    ] {
        assert!(engine.send_midi_raw(msg), "worker stopped");
    }
    settle(engine, audio);
    assert!(engine.send_midi_raw(vec![status, cc(c), 0]), "worker stopped");
    settle(engine, audio);
    let low = paced_rms(audio, Duration::from_millis(400));
    assert!(engine.send_midi_raw(vec![status, cc(c), 127]), "worker stopped");
    settle(engine, audio);
    let high = paced_rms(audio, Duration::from_millis(400));
    assert!(engine.send_midi_raw(vec![status, cc(c), 0]), "worker stopped");
    assert!(low > 0.001, "the held note is silent (rms {low:.5})");
    20.0 * (high.max(1e-9) / low).log10()
}

/// Once the engine is Ready the controller CCs are assigned: C1 at 0 and 127 moves KNOB1 through the
/// TVA level, with no System write from the test.
#[test]
fn firmware_engine_assigns_the_controller_ccs_at_start() {
    let Some(zip) = std::env::var_os("VSYNTH_XT_ZIP").map(PathBuf::from) else {
        eprintln!("skipped: set VSYNTH_XT_ZIP to the V-Synth XT OS package to run this test");
        return;
    };
    let (engine, mut audio) = start_engine(&zip, false);
    let change = engine_level_change(&engine, &mut audio, Controller::C1);
    eprintln!("engine C1 (CC{}) 0 -> 127 with KNOB1 -> TVA level: {change:+.1} dB", cc(Controller::C1));
    assert!(change <= -6.0, "C1 did not lower the level after engine start: {change:+.1} dB");
}

/// A Program Change that the worker takes right after start does not drop the controller setup.
#[test]
fn firmware_engine_keeps_the_controller_ccs_through_a_program_change() {
    let Some(zip) = std::env::var_os("VSYNTH_XT_ZIP").map(PathBuf::from) else {
        eprintln!("skipped: set VSYNTH_XT_ZIP to the V-Synth XT OS package to run this test");
        return;
    };
    let (engine, mut audio) = start_engine(&zip, true);
    let change = engine_level_change(&engine, &mut audio, Controller::C1);
    eprintln!("engine C1 after a start-up Program Change: {change:+.1} dB");
    assert!(change <= -6.0, "a Program Change right after start lost the CC setup: {change:+.1} dB");
}

/// Byte range of the System RAM block that holds the controller slots, measured on the firmware (the
/// values are bit-packed, so the bytes are compared with a reference run, never decoded).
const SLOT_BYTES: std::ops::Range<usize> = 0x0197_9D7B..0x0197_9D83;

/// A machine cold-booted from the package, prepared like `machine()`.
fn cold_machine(zip: &Path) -> Machine {
    let pkg = vsynth_pkg::load(zip).expect("load package");
    let nand = vxt_engine::setup::nand_image(&pkg).expect("nand image");
    let mut m = Machine::new(pkg.flash, vxt_engine::setup::machine_model(pkg.model), Some(nand.raw));
    m.board.log_new_io = false;
    m.idle_skip = true;
    m.idle_profile = false;
    m.enable_jit().expect("JIT");
    m.set_jit_async(false).expect("JIT sync");
    m.board.dsp_enabled = true;
    m.board.dsp.set_engine(DspEngine::Native);
    m.board.irl_sources.clear();
    vxt_engine::setup::enable_audio(&mut m, vxt_engine::setup::AUDIO_PERIOD_CYCLES);
    m.board.audio_capture.clear();
    m
}

/// In a cold boot the OS tables read as valid long before the OS takes MIDI: a setup sent 20 s after
/// they first do is lost, one sent `CONTROLLER_SETTLE_CYCLES` after them lands in System RAM. This is
/// the case of the V-Synth OS starting again inside a running engine. A cold boot plus the waits take
/// a few minutes.
#[test]
fn firmware_setup_after_the_settle_time_lands_after_an_os_start() {
    let Some(zip) = std::env::var_os("VSYNTH_XT_ZIP").map(PathBuf::from) else {
        eprintln!("skipped: set VSYNTH_XT_ZIP to the V-Synth XT OS package to run this test");
        return;
    };
    let mut m = cold_machine(&zip);
    while !vxt_engine::synth_state::is_vsynth_os_active(&m) {
        assert!(m.cycles < 15_000_000_000, "the V-Synth OS never became active");
        m.run_cycles(m.cycles + CPU_HZ / 50);
        let _ = m.board.dsp.take_capture();
    }
    let rise = m.cycles;
    let run_to = |m: &mut Machine, cycles: u64| {
        while m.cycles < cycles {
            m.run_cycles((m.cycles + CPU_HZ / 50).min(cycles));
            let _ = m.board.dsp.take_capture();
        }
    };
    let send_setup = |m: &mut Machine| {
        for msg in setup_messages() {
            send(m, &msg);
        }
    };
    // The System slots hold the OS defaults once start-up has filled them.
    run_to(&mut m, rise + 10 * CPU_HZ);
    let defaults = m.board.xt_ram[SLOT_BYTES].to_vec();
    run_to(&mut m, rise + 20 * CPU_HZ);
    send_setup(&mut m);
    run_to(&mut m, rise + CONTROLLER_SETTLE_CYCLES - CPU_HZ);
    assert_eq!(m.board.xt_ram[SLOT_BYTES], defaults[..], "a setup 20 s after the rise was taken after all");
    run_to(&mut m, rise + CONTROLLER_SETTLE_CYCLES);
    send_setup(&mut m);
    run_to(&mut m, rise + CONTROLLER_SETTLE_CYCLES + 3 * CPU_HZ);
    assert_ne!(m.board.xt_ram[SLOT_BYTES], defaults[..], "the setup sent at the settle time did not land");
}
