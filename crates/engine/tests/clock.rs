//! MIDI clock tests: with the System clock source set to MIDI, the arpeggio runs at the tempo of the
//! `F8` ticks it receives, not at the patch tempo.
//!
//! Needs the user's V-Synth XT OS package, which is not in the repository. Set `VSYNTH_XT_ZIP` to
//! its path to run; without it the tests print a skip note and pass. `VSYNTH_XT_CACHE` may name the
//! boot-snapshot cache to use (default: a folder under the system temp directory).

#![allow(clippy::cast_precision_loss, reason = "sample counts and times are only compared as ratios")]

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use machine::Machine;
use machine::dsp::{CPU_HZ, DspEngine, SAMPLE_RATE};
use vxt_engine::controllers::clock_source_message;
use vxt_engine::synth_state::{addr_env, addr_patch_common, dt1_nib2, dt1_nib4_u16, dt1_u7};
use vxt_engine::{AudioPort, CardMode, Config, Engine, EngineHandle, Status};

/// Patch tempo the tests give the arpeggio patch, in BPM. Both clock tempos differ from it clearly.
///
/// The patch tempo plays about 10% slower than a MIDI clock of the same BPM (measured: 120 BPM gives
/// 7.20 onsets/s, 140 BPM 8.41/s; a 90 BPM clock 6.2-6.6/s, 150 BPM 10.0-10.5/s). At 120 the 90 BPM
/// clock rate sat within noise of the 0.9 margin the tests ask for; 140 leaves about 20% on each side.
const PATCH_BPM: f64 = 140.0;
/// Pid of the patch tempo (`DT1` value in tenths of a BPM).
const TEMPO_PID: usize = 0x011A;
/// `DT1` address of the arpeggio switch.
const ARP_SWITCH: [u8; 4] = [0x10, 0x00, 0x08, 0x03];

fn zip() -> Option<PathBuf> {
    let zip = std::env::var_os("VSYNTH_XT_ZIP").map(PathBuf::from);
    if zip.is_none() {
        eprintln!("skipped: set VSYNTH_XT_ZIP to the V-Synth XT OS package to run this test");
    }
    zip
}

fn cache_dir() -> PathBuf {
    std::env::var_os("VSYNTH_XT_CACHE").map_or_else(|| std::env::temp_dir().join("vxt-clock-test-cache"), PathBuf::from)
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

/// A machine at the play screen, prepared as the engine runs it, from a snapshot this test saved.
fn machine(snap: &Path) -> Machine {
    set_up(Machine::load_state(snap).expect("load snapshot"))
}

/// [`machine`] for the engine's boot snapshot `snap` of package `hash` (see [`snapshot`]).
fn cached_machine(snap: &Path, hash: &str) -> Machine {
    set_up(vxt_engine::cache::load_snapshot(snap, hash).expect("load snapshot"))
}

/// Set a loaded machine up as the engine runs it at the play screen.
fn set_up(mut m: Machine) -> Machine {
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

/// Send `bytes` to MIDI IN and give the OS a moment to take them.
fn send(m: &mut Machine, bytes: &[u8]) {
    m.board.soc.serial_rx_push(1, bytes);
    let _ = run(m, 0.04);
}

/// Feed `F8` ticks at `bpm` for `secs`, one every 1/24 beat of machine time, and return the output.
fn clock(m: &mut Machine, bpm: f64, secs: f64) -> Vec<[i32; 2]> {
    let period = (CPU_HZ as f64 * 60.0 / (bpm * 24.0)) as u64;
    let end = m.cycles + (secs * CPU_HZ as f64) as u64;
    let mut next = m.cycles;
    let mut out = Vec::new();
    while m.cycles < end {
        if m.cycles >= next {
            m.board.soc.serial_rx_push(1, &[0xF8]);
            next += period;
        }
        m.run_cycles((m.cycles + 20_000).min(next).min(end));
        out.extend(m.board.dsp.take_capture());
    }
    out
}

/// Note onsets in seconds: jumps of a 5 ms envelope of `mag` (one magnitude per frame at `rate` Hz)
/// over its level 10 ms earlier. The patch is made percussive first, so each arpeggio step is a jump.
fn onsets(mag: &[f64], rate: f64) -> Vec<f64> {
    let win = (rate * 0.005) as usize;
    let env: Vec<f64> = mag.chunks(win).map(|c| c.iter().sum::<f64>() / c.len() as f64).collect();
    let peak = env.iter().copied().fold(0.0, f64::max);
    let mut found = Vec::new();
    let mut last = f64::MIN;
    for i in 2..env.len() {
        let t = i as f64 * win as f64 / rate;
        if env[i] > 2.0 * env[i - 2] + 0.01 * peak && t - last > 0.04 {
            found.push(t);
            last = t;
        }
    }
    found
}

/// Onsets per second between the first and the last onset of `mag`.
fn onset_rate(mag: &[f64], rate: f64) -> f64 {
    let o = onsets(mag, rate);
    assert!(o.len() >= 4, "only {} onsets found", o.len());
    (o.len() - 1) as f64 / (o[o.len() - 1] - o[0])
}

fn machine_magnitudes(out: &[[i32; 2]]) -> Vec<f64> {
    out.iter().map(|f| f64::from(f[0].abs()) + f64::from(f[1].abs())).collect()
}

/// A snapshot of the play screen with the arpeggio on, every zone's amplitude envelope cut to a short
/// decay (so each arpeggio step is a clear onset) and the patch tempo at [`PATCH_BPM`].
fn arp_base(snap: &Path, hash: &str, name: &str) -> PathBuf {
    let mut m = cached_machine(snap, hash);
    for zone in 0..16u8 {
        // The two oscillators' amplitude envelopes: attack, decay, sustain and release.
        for base in [0x27u8, 0x5B] {
            send(&mut m, &dt1_nib2(addr_env(zone, base), 0));
            send(&mut m, &dt1_nib2(addr_env(zone, base + 2), 14));
            send(&mut m, &dt1_u7(addr_env(zone, base + 4), 0));
            send(&mut m, &dt1_nib2(addr_env(zone, base + 5), 0));
        }
    }
    send(&mut m, &dt1_nib4_u16(addr_patch_common(TEMPO_PID), (PATCH_BPM * 10.0) as u16));
    send(&mut m, &dt1_u7(ARP_SWITCH, 1));
    let path = std::env::temp_dir().join(format!("vxt-clock-test-{}-{name}.snap", std::process::id()));
    m.save_state(&path).expect("save state");
    path
}

/// The arpeggio's onset rate with a note held, the clock source set to `external`, and `bpm` ticks
/// (with a Start first) fed for 5 s.
fn arp_rate(base: &Path, external: bool, bpm: f64) -> f64 {
    let mut m = machine(base);
    send(&mut m, &clock_source_message(external));
    send(&mut m, &[0x90, 60, 100]);
    let _ = run(&mut m, 0.5);
    send(&mut m, &[0xFA]);
    let out = clock(&mut m, bpm, 5.0);
    onset_rate(&machine_magnitudes(&out), SAMPLE_RATE as f64)
}

#[test]
fn firmware_arp_follows_the_midi_clock_and_not_the_patch_tempo() {
    let Some(zip) = zip() else { return };
    let (snap, hash) = snapshot(&zip);
    let base = arp_base(&snap, &hash, "follow");
    let slow = arp_rate(&base, true, 90.0);
    let fast = arp_rate(&base, true, 150.0);
    let off_slow = arp_rate(&base, false, 90.0);
    let off_fast = arp_rate(&base, false, 150.0);
    eprintln!("patch tempo {PATCH_BPM} BPM; MIDI clock source: 90 BPM {slow:.2}/s, 150 BPM {fast:.2}/s");
    eprintln!("patch tempo {PATCH_BPM} BPM; internal clock source: 90 BPM {off_slow:.2}/s, 150 BPM {off_fast:.2}/s");
    let _ = std::fs::remove_file(&base);
    // The onset rate is proportional to the clock tempo.
    let ratio = fast / slow;
    assert!((ratio - 150.0 / 90.0).abs() < 0.15, "rate ratio {ratio:.2}, want {:.2}", 150.0 / 90.0);
    // With the internal source the clock is ignored: the patch tempo sets the rate, which lies
    // between the two clock-driven rates.
    assert!((off_fast / off_slow - 1.0).abs() < 0.06, "internal rates differ: {off_slow:.2} and {off_fast:.2}");
    assert!(
        slow < off_slow * 0.9 && fast > off_fast * 1.1,
        "clock rates {slow:.2}/{fast:.2} vs patch rate {off_slow:.2}"
    );
}

#[test]
fn firmware_midi_clock_source_stops_the_arp_without_ticks_and_free_running_ticks_restore_it() {
    let Some(zip) = zip() else { return };
    let (snap, hash) = snapshot(&zip);
    let base = arp_base(&snap, &hash, "freerun");
    let held = |m: &mut Machine| {
        send(m, &clock_source_message(true));
        send(m, &[0x90, 60, 100]);
        let _ = run(m, 0.5);
    };
    let rate = |out: &[[i32; 2]]| onset_rate(&machine_magnitudes(out), SAMPLE_RATE as f64);

    // No ticks at all: the arpeggio does not run.
    let mut m = machine(&base);
    held(&mut m);
    let out = run(&mut m, 4.0);
    let steps = onsets(&machine_magnitudes(&out), SAMPLE_RATE as f64).len();
    eprintln!("MIDI clock source, no ticks: {steps} onsets in 4 s");
    assert!(steps <= 1, "the arpeggio ran without a clock: {steps} onsets");

    // Ticks alone, with no Start (a stopped transport): the arpeggio runs at the tick tempo.
    let mut m = machine(&base);
    held(&mut m);
    let free = rate(&clock(&mut m, 150.0, 5.0));

    // The same tempo with a Start first.
    let started = arp_rate(&base, true, 150.0);

    // A Start, then a Stop, with the ticks carrying on: the arpeggio keeps running.
    let mut m = machine(&base);
    held(&mut m);
    send(&mut m, &[0xFA]);
    let _ = clock(&mut m, 150.0, 2.0);
    send(&mut m, &[0xFC]);
    let after_stop = rate(&clock(&mut m, 150.0, 5.0));
    let _ = std::fs::remove_file(&base);
    eprintln!("150 BPM ticks: free-running {free:.2}/s, after Start {started:.2}/s, after Stop {after_stop:.2}/s");
    assert!((free / started - 1.0).abs() < 0.08, "free-running ticks {free:.2}/s vs started {started:.2}/s");
    assert!((after_stop / started - 1.0).abs() < 0.08, "after Stop {after_stop:.2}/s vs started {started:.2}/s");
}

/// Pull audio at the real-time rate for `wall`, queueing `F8` ticks at `bpm` ahead of the engine's
/// position, and return the mono magnitude of what was pulled. `Start` is sent first when set.
fn pull_with_clock(audio: &mut AudioPort, wall: Duration, bpm: f64, start: bool) -> Vec<f64> {
    const RATE: f64 = 44_100.0;
    let t0 = Instant::now();
    let spacing = RATE * 60.0 / (bpm * 24.0);
    let mut next_tick = audio.consumed() as f64 + 2_000.0;
    if start {
        assert!(audio.send_midi(next_tick as u64, &[0xFA]));
    }
    let mut block = [[0.0f32; 2]; 512];
    let mut pulled = 0u64;
    let mut mags = Vec::new();
    while t0.elapsed() < wall {
        // Keep ticks queued half a second ahead.
        while next_tick < audio.consumed() as f64 + RATE / 2.0 {
            if !audio.send_midi(next_tick as u64, &[0xF8]) {
                break;
            }
            next_tick += spacing;
        }
        let n = audio.pop_frames(&mut block);
        mags.extend(block[..n].iter().map(|f| f64::from(f[0].abs()) + f64::from(f[1].abs())));
        pulled += block.len() as u64;
        let due = Duration::from_secs_f64(pulled as f64 / RATE);
        if let Some(wait) = due.checked_sub(t0.elapsed()) {
            std::thread::sleep(wait);
        }
    }
    mags
}

/// Pull audio at the real-time rate for `wall` with no MIDI.
fn pull(audio: &mut AudioPort, wall: Duration) {
    let t0 = Instant::now();
    let mut block = [[0.0f32; 2]; 512];
    let mut pulled = 0u64;
    while t0.elapsed() < wall {
        let _ = audio.pop_frames(&mut block);
        pulled += block.len() as u64;
        let due = Duration::from_secs_f64(pulled as f64 / 44_100.0);
        if let Some(wait) = due.checked_sub(t0.elapsed()) {
            std::thread::sleep(wait);
        }
    }
}

fn start_engine(zip: &Path, card: CardMode) -> (EngineHandle, AudioPort) {
    let mut engine = Engine::start(Config { card, ..Config::new(zip, cache_dir()) }).expect("spawn engine");
    let audio = engine.take_audio().expect("audio port");
    let status = engine.wait_ready(Duration::from_mins(15));
    assert!(matches!(status, Status::Ready { .. }), "boot failed: {status:?}");
    let gate = Instant::now();
    while !audio.is_ready() && gate.elapsed() < Duration::from_mins(2) {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(audio.is_ready(), "the audio side never became ready");
    (engine, audio)
}

/// Play until the worker's `SysEx` outbox is empty, then a moment more, so a write has taken effect.
fn settle(engine: &EngineHandle, audio: &mut AudioPort) {
    let start = Instant::now();
    while engine.sysex_queued() > 0 && start.elapsed() < Duration::from_mins(1) {
        pull(audio, Duration::from_millis(20));
    }
    pull(audio, Duration::from_millis(200));
}

/// The whole path: the audio port's clock-source flag reaches the XT through the worker's setup, and
/// flipping it at run time switches the arpeggio between the clock and the patch tempo.
#[test]
fn firmware_engine_applies_the_clock_source_from_the_audio_port() {
    let Some(zip) = zip() else { return };
    let (engine, mut audio) = start_engine(&zip, CardMode::VSynth);
    audio.set_external_clock(true);
    // The worker queues the setup once the OS has settled; wait for the controller assignments, which
    // go out in the same batch.
    let gate = Instant::now();
    while !audio.controllers_assigned() && gate.elapsed() < Duration::from_mins(2) {
        pull(&mut audio, Duration::from_millis(100));
    }
    assert!(audio.controllers_assigned(), "the setup never left the outbox");
    for zone in 0..16u8 {
        for base in [0x27u8, 0x5B] {
            for msg in [
                dt1_nib2(addr_env(zone, base), 0),
                dt1_nib2(addr_env(zone, base + 2), 14),
                dt1_u7(addr_env(zone, base + 4), 0),
                dt1_nib2(addr_env(zone, base + 5), 0),
            ] {
                assert!(engine.send_midi_raw(msg), "worker stopped");
            }
        }
    }
    assert!(engine.send_midi_raw(dt1_nib4_u16(addr_patch_common(TEMPO_PID), (PATCH_BPM * 10.0) as u16)));
    assert!(engine.send_midi_raw(dt1_u7(ARP_SWITCH, 1)));
    assert!(engine.send_midi_raw(vec![0x90, 60, 100]));
    settle(&engine, &mut audio);

    let rate = 44_100.0;
    let slow = onset_rate(&pull_with_clock(&mut audio, Duration::from_secs(6), 90.0, true), rate);
    let fast = onset_rate(&pull_with_clock(&mut audio, Duration::from_secs(6), 150.0, false), rate);
    eprintln!("engine, DAW clock on: 90 BPM {slow:.2}/s, 150 BPM {fast:.2}/s");
    assert!((fast / slow - 150.0 / 90.0).abs() < 0.2, "rate ratio {:.2}", fast / slow);

    // Off: the same ticks no longer matter, and the arpeggio runs at the patch tempo.
    audio.set_external_clock(false);
    settle(&engine, &mut audio);
    let off_slow = onset_rate(&pull_with_clock(&mut audio, Duration::from_secs(6), 90.0, true), rate);
    let off_fast = onset_rate(&pull_with_clock(&mut audio, Duration::from_secs(6), 150.0, false), rate);
    eprintln!("engine, DAW clock off: 90 BPM {off_slow:.2}/s, 150 BPM {off_fast:.2}/s");
    assert!(
        (off_fast / off_slow - 1.0).abs() < 0.08,
        "the clock still moves the arpeggio: {off_slow:.2}, {off_fast:.2}"
    );
    assert!(slow < off_slow * 0.9 && fast > off_fast * 1.1);
}

/// The VC-2 card OS takes the realtime bytes without trouble: its patch still reads back by `SysEx`
/// after a run of Start, ticks and Stop. (The clock-source setting is a V-Synth OS address and is
/// never sent to a card.)
#[test]
fn firmware_vc2_card_keeps_working_with_the_clock_running() {
    let Some(zip) = zip() else { return };
    let (engine, mut audio) = start_engine(&zip, CardMode::Vc2);
    audio.set_external_clock(true);
    let _ = pull_with_clock(&mut audio, Duration::from_secs(5), 120.0, true);
    assert!(audio.send_midi(audio.consumed() + 100, &[0xFC]));
    pull(&mut audio, Duration::from_millis(500));
    assert!(engine.request_card_dump(), "a VC-2 dump request must be accepted");
    let start = Instant::now();
    let image = loop {
        pull(&mut audio, Duration::from_millis(250));
        if let Some(image) = engine.card_image(0)
            && image.is_complete()
        {
            break image;
        }
        assert!(start.elapsed() < Duration::from_mins(2), "the VC-2 temporary area never arrived");
    };
    let name = vxt_engine::card_sysex::vc2_name(
        image
            .bytes_at(vxt_engine::card_sysex::VC2_NAME_OFFSET, vxt_engine::card_sysex::VC2_NAME_LEN)
            .expect("name bytes"),
    );
    eprintln!("VC-2 patch name after the clock run: {name:?}");
    assert!(name.chars().any(|c| c.is_ascii_alphabetic()), "patch name has no letters: {name:?}");
}
