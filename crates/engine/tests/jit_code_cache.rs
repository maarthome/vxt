//! JIT code cache on the real OS package: a second start installs its warm-up blocks from the code
//! file the first start wrote, and the cached code renders the same audio as compiling it.
//!
//! Needs the user's V-Synth XT OS package and its cache folder, which are not in the repository. Set
//! `VSYNTH_XT_ZIP` to the package and `VSYNTH_XT_CACHE` to the cache folder to run; without both the
//! tests print a skip note and pass. The cache folder is only read: this package's boot snapshot and
//! entry-point lists are copied into a fresh folder under the system temp directory, where the code
//! files are written, and that folder is removed at the end of each test.

#![allow(clippy::cast_precision_loss, reason = "sample counts and times are only compared as ratios")]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use machine::Machine;
use machine::dsp::{CPU_HZ, DspEngine};
use sh4_jit::code_cache::{CodeCache, MacKey, code_key};
use vxt_engine::{AudioPort, Config, Engine, EngineHandle, Stats, Status};

/// The tests share the CPU and time real starts, so they run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

/// The package and the cache folder, or `None` (after a skip note) when either variable is unset.
fn inputs() -> Option<(PathBuf, PathBuf)> {
    let (Some(zip), Some(cache)) = (std::env::var_os("VSYNTH_XT_ZIP"), std::env::var_os("VSYNTH_XT_CACHE")) else {
        eprintln!("skipped: set VSYNTH_XT_ZIP and VSYNTH_XT_CACHE to run this test");
        return None;
    };
    Some((PathBuf::from(zip), PathBuf::from(cache)))
}

/// A fresh folder under the system temp directory holding copies of the package's boot snapshot and
/// its entry-point lists from `cache`. Removed when dropped, pass or fail.
struct Scratch(PathBuf);

impl Scratch {
    fn new(zip: &Path, cache: &Path, name: &str) -> Self {
        let hash = vxt_engine::cache::hash_file(zip).expect("hash package");
        let dir = std::env::temp_dir().join(format!("vxt-jit-code-cache-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create scratch folder");
        let scratch = Self(dir);
        let snap = vxt_engine::cache::snapshot_path(cache, &hash);
        if snap.is_file() {
            fs::copy(&snap, scratch.path().join(snap.file_name().expect("file name"))).expect("copy snapshot");
        }
        for entry in fs::read_dir(cache).expect("read cache folder").flatten() {
            let file = entry.file_name();
            let file = file.to_string_lossy();
            if file.starts_with(&format!("{hash}-")) && file.ends_with(".keys") {
                fs::copy(entry.path(), scratch.path().join(&*file)).expect("copy entry-point list");
            }
        }
        scratch
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The code files in `dir`, with their sizes in bytes.
fn code_files(dir: &Path) -> Vec<(PathBuf, u64)> {
    fs::read_dir(dir)
        .expect("read scratch folder")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "code"))
        .map(|p| {
            let len = fs::metadata(&p).map_or(0, |m| m.len());
            (p, len)
        })
        .collect()
}

/// Follows one start from `Engine::start`: when the warm-up burst has drained (`jit_pending` reads 0
/// for the first time after the engine has published its first chunk), and a once-a-second timeline.
struct Watch {
    start: Instant,
    /// Set at the first poll that reads 0 after the first chunk: (time from start, when, stats then).
    drained: Option<(Duration, Instant, Stats)>,
    timeline: Vec<String>,
    sampled: Option<Instant>,
    /// The counters at the first poll after the engine published its first chunk (about Ready).
    first: Option<Stats>,
}

impl Watch {
    fn new(start: Instant) -> Self {
        Self { start, drained: None, timeline: Vec::new(), sampled: None, first: None }
    }

    /// Read the engine's counters. Before its first chunk is published they are all zero, so nothing is judged then.
    fn poll(&mut self, engine: &EngineHandle) {
        let s = engine.stats();
        if s.cycles == 0 {
            return;
        }
        self.first.get_or_insert(s);
        let now = Instant::now();
        if self.drained.is_none() && s.jit_pending == 0 {
            self.drained = Some((now.duration_since(self.start), now, s));
            self.timeline.push(format!("{:7.2} s  jit_pending {:6}  jit_compiled {:6}  <- drained", now.duration_since(self.start).as_secs_f64(), s.jit_pending, s.jit_compiled));
        }
        if self.sampled.is_none_or(|t| now.duration_since(t) >= Duration::from_secs(1)) {
            self.sampled = Some(now);
            self.timeline.push(format!("{:7.2} s  jit_pending {:6}  jit_compiled {:6}", now.duration_since(self.start).as_secs_f64(), s.jit_pending, s.jit_compiled));
        }
    }
}

/// The 1-minute load average from `sysctl -n vm.loadavg`. Only on macOS: elsewhere nothing is read.
fn load_average() -> Option<String> {
    if !cfg!(target_os = "macos") {
        return None;
    }
    let out = std::process::Command::new("sysctl").args(["-n", "vm.loadavg"]).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Pull audio at the real-time rate (as a host does) and poll the engine until the warm-up burst has
/// drained and `tail` more has passed, or `cap` passes. Returns whether the drain happened in time.
fn drain_paced(engine: &EngineHandle, audio: &mut AudioPort, watch: &mut Watch, cap: Duration, tail: Duration) -> bool {
    let start = Instant::now();
    let mut block = [[0.0f32; 2]; 512];
    let mut pulled = 0u64;
    loop {
        let _ = audio.pop_frames(&mut block);
        pulled += block.len() as u64;
        watch.poll(engine);
        if let Some((_, drained_at, _)) = watch.drained {
            if drained_at.elapsed() >= tail {
                return true;
            }
        }
        if start.elapsed() >= cap {
            return false;
        }
        let due = Duration::from_secs_f64(pulled as f64 / 44_100.0);
        if let Some(rest) = due.checked_sub(start.elapsed()) {
            std::thread::sleep(rest.min(Duration::from_millis(10)));
        }
    }
}

/// Polls the engine's status every 20 ms until it is `Ready` or `Failed`, or `timeout` passes. Returns
/// the last status read and whether any poll read `Status::Compiling`.
fn wait_ready_watching(engine: &EngineHandle, timeout: Duration) -> (Status, bool) {
    let deadline = Instant::now() + timeout;
    let mut compiling = false;
    loop {
        let status = engine.status();
        compiling |= matches!(status, Status::Compiling { .. });
        if matches!(status, Status::Ready { .. } | Status::Failed(_)) || Instant::now() >= deadline {
            return (status, compiling);
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn second_start_installs_from_the_cache() {
    let Some((zip, cache)) = inputs() else { return };
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let scratch = Scratch::new(&zip, &cache, "second-start");
    let dir = scratch.path();

    let t = Instant::now();
    // The backend the engine runs on: its JIT comes from `Jit::new` (`Machine::enable_jit`), which
    // falls back to Cranelift when the hand-written backend cannot be set up.
    let backend = sh4_jit::Jit::new().expect("JIT").backend();
    let key = code_key(backend, false).expect("code key");
    eprintln!("code_key: {:.3} ms (key {:016x})", t.elapsed().as_secs_f64() * 1e3, key.0);

    // Start 1: the warm-up burst compiles and saves its blocks. Run (paced audio) until jit_pending has
    // drained, then 3 s more so the cache writer gets its saves. Cap 180 s.
    if let Some(load) = load_average() {
        eprintln!("load average (1 min) before start 1: {load}");
    }
    let t0 = Instant::now();
    let mut engine = Engine::start(Config::new(&zip, dir)).expect("spawn");
    let mut watch1 = Watch::new(t0);
    let (status, compiling1) = wait_ready_watching(&engine, Duration::from_mins(15));
    let ready1 = t0.elapsed();
    assert!(matches!(status, Status::Ready { .. }), "start 1 not ready: {status:?}");
    eprintln!("start 1: ready after {:.2} s (Status::Compiling seen before Ready: {compiling1})", ready1.as_secs_f64());
    let mut audio = engine.take_audio().expect("audio port");
    let ok1 = drain_paced(&engine, &mut audio, &mut watch1, Duration::from_secs(180), Duration::from_secs(3));
    for line in &watch1.timeline {
        eprintln!("start 1 timeline: {line}");
    }
    let stats1_final = engine.stats();
    drop(audio);
    drop(engine);
    assert!(ok1, "start 1: jit_pending did not drain within 180 s; final {stats1_final:?}");
    let (warm1, _, _) = watch1.drained.expect("drained");
    eprintln!("start 1: jit_pending at Ready (first published chunk): {}", watch1.first.map_or(0, |f| f.jit_pending));
    eprintln!(
        "start 1: jit_pending first 0 at {:.2} s after start; final jit_compiled {}",
        warm1.as_secs_f64(),
        stats1_final.jit_compiled
    );

    let files = code_files(dir);
    assert_eq!(files.len(), 1, "start 1 writes one code file: {files:?}");
    let (code_path, code_len) = &files[0];
    eprintln!("code file after start 1: {} bytes ({})", code_len, code_path.display());
    assert!(*code_len > 0, "the code file holds no blocks");

    // Start 2: the same measurement. The cache supplies the burst's blocks.
    if let Some(load) = load_average() {
        eprintln!("load average (1 min) before start 2: {load}");
    }
    let t1 = Instant::now();
    let mut engine = Engine::start(Config::new(&zip, dir)).expect("spawn");
    let mut watch2 = Watch::new(t1);
    let (status, compiling2) = wait_ready_watching(&engine, Duration::from_mins(15));
    let ready2 = t1.elapsed();
    assert!(matches!(status, Status::Ready { .. }), "start 2 not ready: {status:?}");
    eprintln!("start 2: ready after {:.2} s (Status::Compiling seen before Ready: {compiling2})", ready2.as_secs_f64());
    let mut audio = engine.take_audio().expect("audio port");
    let ok2 = drain_paced(&engine, &mut audio, &mut watch2, Duration::from_secs(180), Duration::ZERO);
    for line in &watch2.timeline {
        eprintln!("start 2 timeline: {line}");
    }
    drop(audio);
    drop(engine);
    assert!(ok2, "start 2: jit_pending did not drain within 180 s");
    let (warm2, _, stats2) = watch2.drained.expect("drained");
    eprintln!("start 2: jit_pending at Ready (first published chunk): {}", watch2.first.map_or(0, |f| f.jit_pending));
    eprintln!(
        "start 2: warm-up {:.2} s (jit_pending first 0), jit_cached {}, jit_compiled {}, jit_warm_entries {}",
        warm2.as_secs_f64(),
        stats2.jit_cached,
        stats2.jit_compiled,
        stats2.jit_warm_entries
    );
    assert!(stats2.jit_warm_entries > 0, "the warm-up list is empty");
    assert!(stats2.jit_compiled > 0, "start 2 installed no blocks");
    assert!(
        stats2.jit_cached as f64 >= 0.95 * stats2.jit_compiled as f64,
        "only {} of {} installed blocks came from the cache",
        stats2.jit_cached,
        stats2.jit_compiled
    );
    // Start 1 compiles its warm list from scratch (empty cache, writable): nothing came from the cache.
    assert_eq!(stats1_final.jit_cached, 0, "start 1 installed blocks from an empty cache");
    assert!(stats1_final.jit_compiled > 0, "start 1 compiled no blocks");
    // Cranelift compiles slower than `precompile` queues, so most of the warm list is still in flight
    // when the warm-up checks, and start 1 reports Compiling before Ready. The hand-written backend can
    // finish nearly every compile while `precompile` is still queueing (`precompile_entry` receives the
    // finished ones), so the check finds no backlog and there is no Compiling to report.
    if backend == sh4_jit::Backend::Cranelift {
        assert!(compiling1, "start 1 never reported Status::Compiling before Ready (a full compile on an empty cache)");
    }
    // Start 2 is cached: no Compiling, on either backend.
    assert!(!compiling2, "start 2 reported Status::Compiling before Ready on a warm cache");
    // Timing bars depend on machine load, so these are printed, not asserted. jit_pending also counts the
    // live machine's own compiles once audio runs, so the drain after Ready is not a clean measure of the burst.
    let drain1 = warm1.saturating_sub(ready1);
    eprintln!("start 1: jit_pending first 0 {drain1:?} after Ready (not asserted)");
    eprintln!("start 2: burst drained {:?} after Ready (not asserted)", warm2.saturating_sub(ready2));
    eprintln!(
        "ready: start 1 {:.2} s, start 2 {:.2} s (start 2 within ready1 + 2 s: {}; not asserted)",
        ready1.as_secs_f64(),
        ready2.as_secs_f64(),
        ready2 < ready1 + Duration::from_secs(2)
    );
}

/// The machine at the play screen, with the asynchronous JIT (its blocks compile on the worker), as the
/// engine runs it. `cache`, when given, is attached to the JIT (see `Jit::attach_code_cache`).
fn machine(snap: &Path, hash: &str, cache: Option<&Path>) -> Machine {
    let mut m = vxt_engine::cache::load_snapshot(snap, hash).expect("load snapshot");
    m.idle_skip = true;
    m.idle_profile = false;
    m.enable_jit().expect("JIT");
    m.set_jit_async(true).expect("JIT async");
    m.board.dsp_enabled = true;
    m.board.dsp.set_engine(DspEngine::Native);
    m.board.irl_sources.clear();
    vxt_engine::setup::enable_audio(&mut m, vxt_engine::setup::AUDIO_PERIOD_CYCLES);
    m.board.audio_capture.clear();
    if let Some(path) = cache {
        let block_timing = m.block_timing();
        let jit = m.jit.as_deref_mut().expect("JIT");
        let key = code_key(jit.backend(), block_timing).expect("code key");
        jit.attach_code_cache(CodeCache::open(path, key, jit.backend(), block_timing, MacKey([7; 32])));
    }
    m
}

/// Run `secs` of emulated time, appending the DSP's stereo output to `out`.
fn run_for(m: &mut Machine, secs: f64, out: &mut Vec<[i32; 2]>) {
    let end = m.cycles + (secs * CPU_HZ as f64) as u64;
    while m.cycles < end {
        m.run_cycles((m.cycles + CPU_HZ / 50).min(end));
        out.extend(m.board.dsp.take_capture());
    }
}

/// 10 s of emulated time: a note on at 1 s, off at 6 s.
fn render(m: &mut Machine) -> Vec<[i32; 2]> {
    let mut out = Vec::new();
    run_for(m, 1.0, &mut out);
    m.board.soc.serial_rx_push(1, &[0x90, 60, 100]);
    run_for(m, 5.0, &mut out);
    m.board.soc.serial_rx_push(1, &[0x80, 60, 0x40]);
    run_for(m, 4.0, &mut out);
    out
}

#[test]
fn cached_code_renders_the_same_audio() {
    let Some((zip, cache)) = inputs() else { return };
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let scratch = Scratch::new(&zip, &cache, "audio");
    let dir = scratch.path();
    let hash = vxt_engine::cache::hash_file(&zip).expect("hash package");
    let snap = vxt_engine::cache::snapshot_path(dir, &hash);
    if vxt_engine::cache::load_snapshot(&snap, &hash).is_err() {
        // The cache folder has no boot snapshot for this package yet: boot it in the scratch folder.
        let engine = Engine::start(Config::new(&zip, dir)).expect("spawn engine");
        let status = engine.wait_ready(Duration::from_hours(1));
        assert!(matches!(status, Status::Ready { .. }), "boot failed: {status:?}");
    }
    assert!(snap.is_file(), "no boot snapshot at {}", snap.display());
    let code = dir.join("audio.code");

    // A: compiled on the worker, no cache.
    let a = render(&mut machine(&snap, &hash, None));

    // B1: the same run, saving its blocks to the code file.
    let b1 = render(&mut machine(&snap, &hash, Some(&code)));
    assert!(code.is_file(), "the first cached run writes the code file");
    assert_eq!(a.len(), b1.len());

    // B: the same run again, installing its blocks from the code file.
    let mut m = machine(&snap, &hash, Some(&code));
    let b = render(&mut m);
    let installs = m.jit.as_deref().expect("JIT").stats.cache_installs;

    let peak = a.iter().flat_map(|f| f.iter()).map(|s| s.abs()).max().unwrap_or(0);
    let first_difference = a.iter().zip(&b).position(|(x, y)| x != y);
    eprintln!(
        "audio: {} s emulated, {} stereo samples per run (B1 {}), peak {}, B cache_installs {}, first difference {:?}",
        10,
        a.len(),
        b.len(),
        peak,
        installs,
        first_difference
    );
    assert!(peak > 0, "the note should be audible");
    assert!(installs > 0, "B installs blocks from the cache");
    assert_eq!(a.len(), b.len(), "sample counts differ");
    assert!(first_difference.is_none(), "cached code renders differently at sample {first_difference:?}");
}
