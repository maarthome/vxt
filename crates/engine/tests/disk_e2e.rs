//! Disk operations against the real V-Synth XT OS 2.02, driven from a boot snapshot.
//!
//! Needs the user's own data, which is not in the repository, so the test is ignored and reads its
//! paths from the environment:
//! - `VXT_STOCK_SNAP`: a machine snapshot of the stock OS at the play screen (booted from the
//!   user's package with its stock internal disk);
//! - `VXT_JAYB`: a V-Synth `.prj` project folder with `Patch/` and `Wave/` (third-party patches
//!   that play their own samples);
//! - `VXT_E2E_OUT`: where the report, screenshots and recordings go.
//!
//! `a_saved_project_wave_reads_back` instead runs the engine on the user's OS package
//! (`VSYNTH_XT_ZIP`, and `VSYNTH_XT_CACHE` as the `state` tests) and drives the OS with flows.
//!
//! Run with `cargo test --release -p vxt-engine --test disk_e2e -- --ignored --nocapture`.
//! The OS screens are driven with hand-coded panel input (the coordinates the sample spike
//! confirmed with screenshots); screenshots of each check are saved for a look.

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    reason = "a measurement harness: timings and audio statistics as f64, one long scripted session"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use machine::Machine;
use machine::panel::Switch;
use vxt_engine::disk::{
    AudioFile, DiskReply, DiskRequest, DiskResult, DiskTarget, DiskWorker, Export, PatchSource, ProjectFile, WaveNumbers,
};
use vxt_engine::p00::{self, BODY_LEN, PatchFile};
use vxt_engine::patch_waves::PatchLayout;
use vxt_engine::synth_state;

const CPU_HZ: u64 = machine::dsp::CPU_HZ;
/// Emulated time per chunk.
const CHUNK_MS: u64 = 5;

struct Env {
    snap: PathBuf,
    jayb: PathBuf,
    out: PathBuf,
}

fn env() -> Option<Env> {
    let get = |k| std::env::var_os(k).map(PathBuf::from);
    let env = Env { snap: get("VXT_STOCK_SNAP")?, jayb: get("VXT_JAYB")?, out: get("VXT_E2E_OUT")? };
    std::fs::create_dir_all(&env.out).ok()?;
    Some(env)
}

/// A machine with a disk worker, run in 5 ms chunks like the engine's worker runs it.
struct Rig {
    m: Machine,
    disk: DiskWorker,
    /// Machine cycles of the chunks in which the NAND saw any bus cycle, while watching.
    active: Option<Vec<u64>>,
    audio: Option<Vec<[i32; 2]>>,
    /// The longest single `DiskWorker::poll`, in seconds: what the worker stalls for.
    longest_poll: f64,
}

impl Rig {
    fn load(snap: &Path) -> Self {
        let mut m = Machine::load_state(snap).expect("snapshot");
        m.idle_skip = true;
        m.idle_profile = false;
        if m.jit_stats().is_none() {
            m.enable_jit().expect("jit");
        }
        m.set_jit_async(false).expect("jit sync");
        m.board.dsp_enabled = true;
        m.board.dsp.set_engine(machine::dsp::DspEngine::Native);
        m.board.irl_sources.clear();
        vxt_engine::setup::enable_audio(&mut m, vxt_engine::setup::AUDIO_PERIOD_CYCLES);
        m.board.audio_capture.clear();
        m.set_block_timing(true);
        Self { m, disk: DiskWorker::new(), active: None, audio: None, longest_poll: 0.0 }
    }

    fn chunk(&mut self) {
        // The engine's worker polls its disk worker every chunk, so the quiet gate sees all traffic.
        if !self.disk.is_busy() {
            let _ = self.disk.poll(&mut self.m);
        }
        let before = self.m.board.nand_stats.reads + self.m.board.nand_stats.writes;
        let t = self.m.cycles + CHUNK_MS * CPU_HZ / 1000;
        self.m.run_cycles(t);
        let cap = self.m.board.dsp.take_capture();
        if let Some(a) = self.audio.as_mut() {
            a.extend_from_slice(&cap);
        }
        let after = self.m.board.nand_stats.reads + self.m.board.nand_stats.writes;
        if after != before
            && let Some(a) = self.active.as_mut()
        {
            a.push(self.m.cycles);
        }
    }

    fn run_ms(&mut self, ms: u64) {
        for _ in 0..ms.div_ceil(CHUNK_MS) {
            self.chunk();
        }
    }

    fn tap(&mut self, s: Switch) {
        self.m.tap_switch(s);
        self.run_ms(150);
    }

    fn touch(&mut self, x: f64, y: f64, wait: u64) {
        self.m.set_touch(x, y, true);
        self.run_ms(100);
        self.m.set_touch(x, y, false);
        self.run_ms(150 + wait);
    }

    fn dial(&mut self, n: i8) {
        self.m.turn_dial(n);
        self.run_ms(150);
    }

    fn midi(&mut self, bytes: &[u8], ms: u64) {
        self.m.board.soc.serial_rx_push(1, bytes);
        self.run_ms(ms);
    }

    fn select(&mut self, slot: u16) {
        self.midi(&synth_state::midi_select_patch(slot), 400);
    }

    /// Submit a request on the internal project and run chunks until it finishes, as the worker
    /// does. Returns the result and the wall time it took.
    fn disk(&mut self, request: DiskRequest) -> (DiskResult, f64) {
        let t = Instant::now();
        self.disk.submit(DiskTarget::internal(), request);
        loop {
            let p = Instant::now();
            let done = self.disk.poll(&mut self.m);
            self.longest_poll = self.longest_poll.max(p.elapsed().as_secs_f64());
            if let Some(done) = done {
                if let Some(slot) = done.select {
                    self.select(slot);
                }
                return (done.result, t.elapsed().as_secs_f64());
            }
            self.chunk();
        }
    }

    fn shot(&self, path: &Path) {
        let mut fb = vec![0u32; 320 * 240];
        self.m.board.video.render(&mut fb, 320, 240, 0, 320);
        let file = std::fs::File::create(path).expect("png");
        let mut enc = png::Encoder::new(std::io::BufWriter::new(file), 320, 240);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().expect("png header");
        let rgb: Vec<u8> = fb.iter().flat_map(|p| {
            let [_, r, g, b] = p.to_be_bytes();
            [r, g, b]
        }).collect();
        w.write_image_data(&rgb).expect("png data");
    }

    fn watch(&mut self) {
        self.active = Some(Vec::new());
    }

    /// The longest gap between two chunks with NAND traffic since `watch`, in ms, and the span
    /// from the first to the last. The three longest gaps are printed.
    fn unwatch(&mut self) -> (f64, f64) {
        let a = self.active.take().unwrap_or_default();
        let ms = |c: u64| c as f64 * 1000.0 / CPU_HZ as f64;
        let mut gaps: Vec<u64> = a.windows(2).map(|w| w[1] - w[0]).collect();
        gaps.sort_unstable_by(|x, y| y.cmp(x));
        println!("  NAND gaps (ms): {:?}", gaps.iter().take(3).map(|&g| ms(g).round()).collect::<Vec<_>>());
        let span = a.last().zip(a.first()).map_or(0, |(l, f)| l - f);
        (gaps.first().map_or(0.0, |&g| ms(g) - CHUNK_MS as f64), ms(span))
    }

    /// Wave numbers and names (`*` first when edited) of the samples in sample RAM from `from` on.
    fn ram_waves(&self, from: u16) -> BTreeMap<u16, String> {
        synth_state::user_samples(&self.m.board.sdram)
            .into_iter()
            .filter(|w| w.number >= from)
            .map(|w| (w.number, format!("{}{}", if w.edited { "*" } else { "" }, w.name)))
            .collect()
    }

    /// Mode → DISK → Save Project → the internal project → Execute, and wait (the spike's flow 4).
    /// Returns the NAND traffic of the save itself.
    fn save_project(&mut self) -> (f64, f64) {
        self.tap(Switch::Exit);
        self.tap(Switch::Mode);
        self.run_ms(500);
        self.touch(75.0, 115.0, 1000);
        self.touch(165.0, 80.0, 1500);
        self.touch(150.0, 45.0, 300);
        self.touch(300.0, 224.0, 1500);
        self.watch();
        self.touch(268.0, 204.0, 25_000);
        self.unwatch()
    }

    /// Mode → DISK → Import Files → Wave folder, import the file `from_end` items above the last
    /// one, and leave (the spike's flow 1). Returns the NAND traffic of the import itself.
    fn import_files(&mut self, from_end: i8) -> (f64, f64) {
        self.tap(Switch::Mode);
        self.run_ms(500);
        self.touch(75.0, 115.0, 1000);
        self.touch(75.0, 160.0, 1500);
        self.touch(18.0, 68.0, 500);
        self.touch(150.0, 70.0, 300);
        self.touch(180.0, 218.0, 1500);
        for _ in 0..40 {
            self.dial(8);
        }
        if from_end > 0 {
            self.dial(-from_end);
        }
        self.run_ms(500);
        self.touch(300.0, 224.0, 1500);
        self.watch();
        self.touch(268.0, 204.0, 3000);
        let traffic = self.unwatch();
        self.touch(260.0, 224.0, 500);
        self.tap(Switch::Exit);
        self.run_ms(500);
        traffic
    }

    /// Mode → DISK → Load Project → the internal project → Execute, and wait (flow 2). Returns
    /// the NAND traffic of the load itself. `edited`: the OS holds unsaved samples, so it first
    /// warns "EDITED DATA EXISTS" (ACCEPT at the bottom).
    fn load_project(&mut self, edited: bool) -> (f64, f64) {
        self.tap(Switch::Mode);
        self.run_ms(500);
        self.touch(75.0, 115.0, 1000);
        self.touch(75.0, 80.0, 1500);
        if edited {
            self.touch(162.0, 204.0, 1500);
        }
        self.touch(150.0, 45.0, 300);
        self.touch(300.0, 224.0, 1500);
        self.watch();
        self.touch(268.0, 204.0, 10_000);
        self.unwatch()
    }

    /// Mode → SAMPLE, for a screenshot of the sample list.
    fn sample_screen(&mut self) {
        self.tap(Switch::Exit);
        self.tap(Switch::Exit);
        self.tap(Switch::Mode);
        self.run_ms(500);
        self.touch(250.0, 50.0, 1000);
    }

    /// Mode → PATCH (the play screen).
    fn patch_screen(&mut self) {
        self.tap(Switch::Exit);
        self.tap(Switch::Exit);
        self.tap(Switch::Mode);
        self.run_ms(500);
        self.touch(75.0, 50.0, 1000);
    }

    /// Play middle C for 1.5 s and return the recording (with 0.5 s of release).
    fn note(&mut self) -> Vec<[i32; 2]> {
        self.audio = Some(Vec::new());
        self.midi(&[0x90, 60, 100], 1500);
        self.midi(&[0x80, 60, 0], 500);
        self.audio.take().unwrap_or_default()
    }
}

fn rms(a: &[[i32; 2]]) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    (a.iter().map(|f| (f64::from(f[0]) / 2_147_483_648.0).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
}

/// Normalized cross-correlation of the left channels at lag 0 (1.0 = the same waveform).
fn correlation_at(a: &[[i32; 2]], b: &[[i32; 2]], lag: isize) -> f64 {
    let n = a.len().min(b.len()) as isize;
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for i in 0.max(-lag)..n.min(n - lag) {
        let (x, y) = (f64::from(a[i as usize][0] >> 8), f64::from(b[(i + lag) as usize][0] >> 8));
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    if aa == 0.0 || bb == 0.0 { 0.0 } else { ab / (aa * bb).sqrt() }
}

/// The best normalized cross-correlation of the left channels within ±50 ms, and its lag in frames
/// (the two notes start at slightly different points of their recordings).
fn correlation(a: &[[i32; 2]], b: &[[i32; 2]]) -> (f64, isize) {
    (-2205..=2205).map(|lag| (correlation_at(a, b, lag), lag)).fold((f64::MIN, 0), |best, c| if c.0 > best.0 { c } else { best })
}

fn write_wav(path: &Path, frames: &[[i32; 2]]) {
    let mut pcm = Vec::with_capacity(frames.len() * 4);
    for f in frames {
        for s in f {
            pcm.extend_from_slice(&((s >> 16) as i16).to_le_bytes());
        }
    }
    let audio = vxt_engine::wavefile::Audio {
        rate: 44_100,
        channels: 2,
        bits: 16,
        samples: frames.iter().flat_map(|f| [f[0], f[1]]).collect(),
    };
    std::fs::write(path, vxt_engine::wavefile::encode_wav(&audio)).expect("wav");
}

/// A test tone: `secs` of a saw (or sine) at `hz`, 16-bit at `rate`.
fn tone_wav(hz: f64, secs: f64, rate: u32, channels: u16, saw: bool) -> Vec<u8> {
    let n = (secs * f64::from(rate)) as usize;
    let mut samples = Vec::with_capacity(n * usize::from(channels));
    for i in 0..n {
        let ph = (i as f64 * hz / f64::from(rate)).fract();
        let v = if saw { 2.0 * ph - 1.0 } else { (ph * std::f64::consts::TAU).sin() };
        for _ in 0..channels {
            samples.push(((v * 0.5) * 2_147_483_647.0) as i32 & !0xFFFF);
        }
    }
    vxt_engine::wavefile::encode_wav(&vxt_engine::wavefile::Audio { rate, channels, bits: 16, samples })
}

/// The same tone as a big-endian 16-bit AIFF.
fn tone_aiff(hz: f64, secs: f64, rate: u32) -> Vec<u8> {
    let n = (secs * f64::from(rate)) as usize;
    let mut ssnd = vec![0u8; 8];
    for i in 0..n {
        let v = ((i as f64 * hz / f64::from(rate)) * std::f64::consts::TAU).sin() * 0.5;
        ssnd.extend_from_slice(&((v * 32767.0) as i16).to_be_bytes());
    }
    let mut comm = Vec::new();
    comm.extend_from_slice(&1u16.to_be_bytes());
    comm.extend_from_slice(&(n as u32).to_be_bytes());
    comm.extend_from_slice(&16u16.to_be_bytes());
    let e = rate.ilog2();
    comm.extend_from_slice(&((16383 + e) as u16).to_be_bytes());
    comm.extend_from_slice(&(u64::from(rate) << (63 - e)).to_be_bytes());
    let mut body = b"AIFF".to_vec();
    for (id, c) in [(b"COMM", &comm), (b"SSND", &ssnd)] {
        body.extend_from_slice(id);
        body.extend_from_slice(&(c.len() as u32).to_be_bytes());
        body.extend_from_slice(c);
    }
    let mut out = b"FORM".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(&body);
    out
}

fn jayb_patch(env: &Env, number: u16) -> (String, Vec<u8>) {
    let dir = env.jayb.join("Patch");
    let mut names: Vec<_> = std::fs::read_dir(&dir).expect("Patch").map(|e| e.expect("entry").file_name().to_string_lossy().into_owned()).collect();
    names.sort();
    let name = names.into_iter().find(|n| n.starts_with(&format!("{number:03} "))).expect("patch number");
    let bytes = std::fs::read(dir.join(&name)).expect("p00");
    (name, bytes)
}

fn jayb_wave(env: &Env, number: u16) -> AudioFile {
    let dir = env.jayb.join("Wave");
    let name = std::fs::read_dir(&dir)
        .expect("Wave")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .find(|n| n.starts_with(&format!("{number:03} ")))
        .expect("wave number");
    AudioFile { bytes: std::fs::read(dir.join(&name)).expect("wav"), name }
}

fn exported(result: DiskResult) -> Export {
    match result {
        Ok(DiskReply::Exported(e)) => e,
        other => panic!("expected an export, got {other:?}"),
    }
}

#[test]
#[ignore = "needs the user's OS snapshot and a project folder; see the module docs"]
fn real_os_disk_operations() {
    let Some(env) = env() else {
        eprintln!("skipped: set VXT_STOCK_SNAP, VXT_JAYB and VXT_E2E_OUT");
        return;
    };
    let mut report = String::new();
    let out = |name: &str| env.out.join(name);
    macro_rules! say {
        ($($t:tt)*) => {{ let line = format!($($t)*); println!("{line}"); writeln!(report, "{line}").unwrap(); }};
    }

    // ---- 1. DiskInfo on the stock disk, and the NAND at rest.
    let mut rig = Rig::load(&env.snap);
    rig.watch();
    rig.run_ms(3000);
    let (_, span) = rig.unwatch();
    say!("at rest: NAND traffic span over 3 s = {span:.0} ms (0 = none)");
    let (info, secs) = rig.disk(DiskRequest::Info);
    let Ok(DiskReply::Info(info)) = info else { panic!("info: {info:?}") };
    say!(
        "DiskInfo: {:.2} MB free ({} B), cluster {} B, {} links (1..={}), {} user waves; {:.0} ms wall",
        info.free_bytes as f64 / 1e6,
        info.free_bytes,
        info.cluster_bytes,
        info.links.len(),
        info.links.last().copied().unwrap_or(0),
        info.user_waves.len(),
        secs * 1000.0
    );
    assert_eq!(info.links, (1..=224).collect::<Vec<u16>>());
    assert!(info.user_waves.is_empty());
    say!("samples in sample RAM on the stock OS: {:?}", rig.ram_waves(1));

    // ---- 2. Wave references of every JayB patch, from the slots and from the temporary patch.
    let layout = PatchLayout::from_xt_ram(&rig.m.board.xt_ram).expect("descriptor table");
    let mut jayb: Vec<(String, Vec<u8>)> = std::fs::read_dir(env.jayb.join("Patch"))
        .expect("Patch")
        .map(|e| {
            let p = e.expect("entry").path();
            (p.file_name().unwrap().to_string_lossy().into_owned(), std::fs::read(&p).expect("p00"))
        })
        .collect();
    jayb.sort();
    let jayb_waves: BTreeSet<u16> = std::fs::read_dir(env.jayb.join("Wave"))
        .expect("Wave")
        .filter_map(|e| e.ok()?.file_name().to_string_lossy().get(..3)?.parse().ok())
        .collect();
    let mut refs_txt = String::new();
    let (mut with_user, mut hit, mut refs_total, mut agree, mut zone0_match, mut zone0_total) = (0, 0, 0, 0, 0, 0);
    for (name, bytes) in &jayb {
        let p = p00::parse(name, bytes).expect("jayb patch");
        let ram = p.ram_body().expect("body");
        assert!(synth_state::write_user_slot(&mut rig.m.board.xt_ram, usize::from(p.slot), &ram));
        rig.select(p.slot);
        let from_slot = layout.wave_refs(&synth_state::user_slot(&rig.m.board.xt_ram, usize::from(p.slot)).unwrap());
        let from_edit = layout.wave_refs(&synth_state::edit_buffer(&rig.m.board.xt_ram).unwrap());
        agree += usize::from(from_slot == from_edit);
        // The spike's raw finding: zone 0 OSC1's wave number is the 13 bits at file body 0x103 >> 3.
        let raw = (u16::from_be_bytes([p.body[0x103], p.body[0x104]]) >> 3) & 0x3FF;
        if let Some(r) = from_slot.iter().find(|r| r.zone == 0 && r.osc == 1) {
            zone0_total += 1;
            zone0_match += usize::from(r.number == raw);
        }
        let used: BTreeSet<u16> = from_slot.iter().map(|r| r.number).collect();
        let user: Vec<u16> = used.iter().copied().filter(|n| jayb_waves.contains(n) || *n >= 225).collect();
        if !user.is_empty() {
            with_user += 1;
        }
        refs_total += used.len();
        hit += used.iter().filter(|n| jayb_waves.contains(n)).count();
        writeln!(refs_txt, "{name} | slot==edit {} | {:?}", from_slot == from_edit, from_slot).unwrap();
    }
    std::fs::write(out("jayb-waverefs.txt"), refs_txt).unwrap();
    say!(
        "wave refs: {} patches, slot and temporary patch agree on {agree}; zone 0 OSC1 matches the raw 0x103>>3 field on {zone0_match}/{zone0_total}; \
         {with_user} patches play project waves; {hit}/{refs_total} distinct referenced numbers per patch are WAVs of the project",
        jayb.len()
    );
    assert_eq!(agree, jayb.len());

    // ---- 3. StageWaves (2 WAVs + 1 AIFF) and Import Files; the OS lists them.
    let mut rig = Rig::load(&env.snap);
    let files = vec![
        AudioFile { name: "SawA.wav".into(), bytes: tone_wav(330.0, 1.0, 44_100, 1, true) },
        AudioFile { name: "SineB.wav".into(), bytes: tone_wav(440.0, 0.8, 48_000, 2, false) },
        AudioFile { name: "AiffC.aif".into(), bytes: tone_aiff(220.0, 0.6, 44_100) },
    ];
    let (staged, secs) = rig.disk(DiskRequest::StageWaves { files, numbers: WaveNumbers::NextFree });
    let Ok(DiskReply::WavesStaged(staged)) = staged else { panic!("stage: {staged:?}") };
    say!("StageWaves: {:?}; {:.0} ms wall", staged.iter().map(|s| &s.file_name).collect::<Vec<_>>(), secs * 1000.0);
    let names: Vec<u16> = staged.iter().map(|s| s.number).collect();
    assert_eq!(names, [225, 226, 227]);
    let mut gaps = Vec::new();
    for from_end in [2, 1, 0] {
        gaps.push(rig.import_files(from_end));
    }
    say!("Import Files NAND traffic (longest gap ms, span ms): {gaps:?}");
    let ram = rig.ram_waves(225);
    say!("after Import Files, sample RAM 225+: {ram:?}");
    rig.sample_screen();
    rig.shot(&out("import-sample-list.png"));
    assert_eq!(ram.get(&225).map(String::as_str), Some("*SawA"));
    assert_eq!(ram.get(&226).map(String::as_str), Some("*SineB"));
    assert_eq!(ram.get(&227).map(String::as_str), Some("*AiffC"));
    let (gap, span) = rig.save_project();
    say!("Save Project NAND traffic: longest gap {gap:.0} ms over {span:.0} ms");
    rig.shot(&out("save-project-done.png"));
    say!("after Save Project, sample RAM 225+: {:?}", rig.ram_waves(225));
    let (info, _) = rig.disk(DiskRequest::Info);
    let Ok(DiskReply::Info(info)) = info else { panic!("info: {info:?}") };
    say!("after Save Project, disk user waves: {:?}", info.user_waves.iter().map(|w| (&w.file_name, w.size)).collect::<Vec<_>>());

    // ---- 4. StagePatches + Load Project keeps the staged patch.
    let (name45, bytes45) = jayb_patch(&env, 45);
    let staged_patch = PatchFile { slot: 16, body: bytes45[0x20..].to_vec() };
    let (written, _) = rig.disk(DiskRequest::StagePatches(vec![staged_patch.clone()]));
    say!("StagePatches: {written:?}; longest worker stall in poll so far {:.1} ms", rig.longest_poll * 1000.0);
    let (gap, span) = rig.load_project(false);
    say!("Load Project NAND traffic: longest gap {gap:.0} ms over {span:.0} ms");
    rig.shot(&out("load-project-done.png"));
    let slot = synth_state::user_slot(&rig.m.board.xt_ram, 16).unwrap();
    let want = staged_patch.ram_body().unwrap();
    let diff: Vec<usize> = (0..BODY_LEN).filter(|&i| slot[i] != want[i]).collect();
    say!("after Load Project: slot 17 is {name45:?} ({} differing bytes: {diff:?}); name {:?}", diff.len(), layout.name(&slot));
    assert_eq!(layout.name(&slot), "Bromance");
    let ram = rig.ram_waves(225);
    say!("after Load Project, sample RAM 225+: {ram:?}");

    // ---- 5. A JayB patch with its own waves on a stock disk, exported again.
    let mut rig = Rig::load(&env.snap);
    let (name44, bytes44) = jayb_patch(&env, 44);
    let waves = vec![jayb_wave(&env, 9), jayb_wave(&env, 10)];
    let sources = waves.clone();
    let (staged, _) = rig.disk(DiskRequest::StageWaves { files: waves, numbers: WaveNumbers::Keep(vec![9, 10]) });
    say!("JayB waves staged with their numbers: {staged:?}");
    let (staged, _) = rig.disk(DiskRequest::StagePatches(vec![PatchFile { slot: 43, body: bytes44[0x20..].to_vec() }]));
    say!("JayB patch staged: {staged:?}");
    let (gap, span) = rig.load_project(false);
    say!("Load Project NAND traffic: longest gap {gap:.0} ms over {span:.0} ms");
    let ram = rig.ram_waves(1);
    say!("after Load Project: wave 9 = {:?}, wave 10 = {:?}", ram.get(&9), ram.get(&10));
    let (export, secs) = rig.disk(DiskRequest::ExportPatch { source: PatchSource::Slot(43), name: None });
    let export = exported(export);
    say!(
        "ExportPatch slot 44: {:?}, missing {:?}; {:.0} ms wall",
        export.files.iter().map(|f| (&f.path, f.bytes.len())).collect::<Vec<_>>(),
        export.missing_waves,
        secs * 1000.0
    );
    let p00_out = &export.files[0].bytes;
    let differing: Vec<usize> = (0..p00_out.len()).filter(|&i| p00_out[i] != bytes44[i]).collect();
    say!("exported .p00 vs {name44:?}: {} bytes, differing at {differing:?} (0x20 = body byte 0)", p00_out.len());
    assert!(differing.iter().all(|&i| i == 0x20));
    for src in &sources {
        let got = export.files.iter().find(|f| f.path == format!("Wave/{}", src.name)).expect("wave exported");
        say!("exported {} equals the source file: {}", got.path, got.bytes == src.bytes);
        assert_eq!(got.bytes, src.bytes);
    }
    export.write_to(&out("export-jayb-044.prj")).expect("write export");
    rig.patch_screen();
    rig.select(43);
    let reference = rig.note();
    write_wav(&out("jayb-044-on-stock.wav"), &reference);
    say!("JayB 044 at slot 44 with its waves 9/10: RMS {:.4}", rms(&reference));

    // ExportProject of the same state.
    let (project, secs) = rig.disk(DiskRequest::ExportProject);
    let project = exported(project);
    let count = |dir: &str| project.files.iter().filter(|f| f.path.starts_with(dir)).count();
    say!(
        "ExportProject: {} patches, {} wave files, {} root files, missing {:?}; {:.0} ms wall",
        count("Patch/"),
        count("Wave/"),
        project.files.iter().filter(|f| !f.path.contains('/')).count(),
        project.missing_waves,
        secs * 1000.0
    );
    assert_eq!(count("Patch/"), 512);

    // ---- 6. The exported preset into a fresh stock boot, at another slot.
    let mut rig = Rig::load(&env.snap);
    let silent = {
        // The patch alone, at its old numbers on a stock disk: 9 and 10 are preset links there.
        let p = p00::parse(&name44, &bytes44).unwrap();
        assert!(synth_state::write_user_slot(&mut rig.m.board.xt_ram, 199, &p.ram_body().unwrap()));
        rig.select(199);
        rig.note()
    };
    let files: Vec<ProjectFile> = export.files.clone();
    let (loaded, secs) = rig.disk(DiskRequest::LoadPreset { files, slot: 99 });
    say!("LoadPreset at slot 100: {loaded:?}; {:.0} ms wall", secs * 1000.0);
    let Ok(DiskReply::PresetLoaded { waves, .. }) = loaded else { panic!("load preset") };
    for from_end in (0..waves.len() as i8).rev() {
        rig.import_files(from_end);
    }
    let ram = rig.ram_waves(225);
    say!("after Import Files, sample RAM 225+: {ram:?}");
    rig.patch_screen();
    rig.select(99);
    let edit = synth_state::edit_buffer(&rig.m.board.xt_ram).unwrap();
    say!("slot 100 now plays waves {:?}", layout.used_waves(&edit));
    for w in &waves {
        assert!(layout.used_waves(&edit).contains(&w.number));
    }
    let moved = rig.note();
    write_wav(&out("jayb-044-loaded-as-preset.wav"), &moved);
    write_wav(&out("jayb-044-without-its-waves.wav"), &silent);
    rig.shot(&out("preset-loaded.png"));
    say!(
        "preset at slot 100: RMS {:.4}, correlation with the reference {:?}; the patch without its waves: RMS {:.4}, correlation {:?}",
        rms(&moved),
        correlation(&reference, &moved),
        rms(&silent),
        correlation(&reference, &silent)
    );

    // ---- 7. Rates other than 44.1/48 kHz, put on the disk without conversion: does the OS import them?
    let mut rig = Rig::load(&env.snap);
    let raw = rig.m.board.nand.as_ref().unwrap().raw().to_vec();
    let geo = vxt_engine::setup::nand_geometry(raw.len()).unwrap();
    let (mut image, _) = ssfdc::read_logical(&raw, geo).unwrap();
    {
        let mut vol = fat16::Volume::open(&mut image).unwrap();
        vol.write("INTERNAL.PRJ/WAVE/225 R22k.wav", &tone_wav(440.0, 1.0, 22_050, 1, true)).unwrap();
        vol.write("INTERNAL.PRJ/WAVE/226 R96k.wav", &tone_wav(440.0, 1.0, 96_000, 1, true)).unwrap();
        vol.write("INTERNAL.PRJ/WAVE/227 R32k.wav", &tone_wav(440.0, 1.0, 32_000, 1, true)).unwrap();
    }
    let dst = rig.m.board.nand.as_mut().unwrap().raw_mut_if_idle().unwrap();
    ssfdc::write_logical_in_place(dst, geo, &image).unwrap();
    for from_end in [2, 1, 0] {
        rig.import_files(from_end);
    }
    say!("raw 22.05/96/32 kHz WAVs after Import Files: sample RAM 225+: {:?}", rig.ram_waves(225));
    rig.sample_screen();
    rig.shot(&out("rates-sample-list.png"));
    std::fs::write(out("report.txt"), &report).unwrap();
}

/// The OS package and the boot-snapshot cache for the engine-driven test, from `VSYNTH_XT_ZIP`
/// (and `VSYNTH_XT_CACHE`, as the `state` tests), or `None` with a skip note.
fn firmware() -> Option<(PathBuf, PathBuf)> {
    let Some(zip) = std::env::var_os("VSYNTH_XT_ZIP").map(PathBuf::from) else {
        eprintln!("skipped: set VSYNTH_XT_ZIP to the V-Synth XT OS package to run this test");
        return None;
    };
    let cache =
        std::env::var_os("VSYNTH_XT_CACHE").map_or_else(|| std::env::temp_dir().join("vxt-state-test-cache"), PathBuf::from);
    Some((zip, cache))
}

/// Pull the engine's audio at the real-time rate for `wall`, as a host does: emulated time only
/// passes while the host pulls.
fn pull(port: &mut vxt_engine::AudioPort, wall: std::time::Duration) {
    let start = Instant::now();
    let mut block = [[0.0f32; 2]; 512];
    let mut pulled = 0u64;
    while start.elapsed() < wall {
        let _ = port.pop_frames(&mut block);
        pulled += block.len() as u64;
        let due = std::time::Duration::from_secs_f64(pulled as f64 / 44_100.0);
        if let Some(wait) = due.checked_sub(start.elapsed()) {
            std::thread::sleep(wait);
        }
    }
}

/// A sample imported through the OS and saved with Save Project reads back from the internal disk
/// (`ReadProjectWave`) with the PCM it was imported with; before the save the disk has no file of
/// it. A read asked while Save Project runs waits for the flow, so it finds the saved file.
#[test]
#[ignore = "runs flows on the user's OS package (VSYNTH_XT_ZIP); see `firmware`"]
fn a_saved_project_wave_reads_back() {
    use std::time::Duration;
    use vxt_engine::flow::{FlowReply, FlowRequest};
    use vxt_engine::{Config, Engine, Status};

    let Some((zip, cache)) = firmware() else { return };
    let mut engine = Engine::start(Config::new(&zip, &cache)).expect("spawn engine");
    let status = engine.wait_ready(Duration::from_hours(1));
    assert!(matches!(status, Status::Ready { .. }), "engine: {status:?}");
    let mut port = engine.take_audio().expect("audio port");
    pull(&mut port, Duration::from_secs(2));

    let disk = |port: &mut vxt_engine::AudioPort, request: DiskRequest| -> DiskResult {
        assert!(engine.run_disk(request));
        let started = Instant::now();
        loop {
            pull(port, Duration::from_millis(100));
            if let Some(result) = engine.take_disk_result() {
                return result;
            }
            assert!(started.elapsed() < Duration::from_mins(1), "no disk result");
        }
    };
    let flow = |port: &mut vxt_engine::AudioPort| {
        let started = Instant::now();
        loop {
            pull(port, Duration::from_millis(250));
            if let Some(result) = engine.take_flow_result() {
                return result;
            }
            assert!(started.elapsed() < Duration::from_mins(3), "the flow did not end");
        }
    };

    // A generated sine, imported through the OS's Import Files.
    let sine = tone_wav(440.0, 1.0, 44_100, 1, false);
    assert!(engine.run_flow(FlowRequest::ImportSamples(vec![AudioFile { name: "ReadBack.wav".into(), bytes: sine.clone() }])));
    let imported = flow(&mut port);
    let Ok(FlowReply::Imported(waves)) = imported else { panic!("import: {imported:?}") };
    let (number, os_name) = (waves[0].number, waves[0].name.clone());
    println!("imported as {number:03} {os_name:?}");
    let read = disk(&mut port, DiskRequest::ReadProjectWave { number });
    assert_eq!(read, Ok(DiskReply::ProjectWave(None)), "an unsaved sample has no file on the disk");

    // Save Project; the read is asked once the flow runs, and waits for it.
    assert!(engine.run_flow(FlowRequest::SaveProject));
    pull(&mut port, Duration::from_secs(2));
    assert!(engine.flow_busy(), "Save Project runs");
    assert!(engine.run_disk(DiskRequest::ReadProjectWave { number }));
    let started = Instant::now();
    let (mut saved, mut read) = (None, None);
    while read.is_none() {
        pull(&mut port, Duration::from_millis(100));
        if saved.is_none() {
            saved = engine.take_flow_result();
        }
        read = engine.take_disk_result();
        assert!(read.is_none() || saved.is_some(), "the read was answered before Save Project ended");
        assert!(started.elapsed() < Duration::from_mins(3), "no answer");
    }
    let saved = saved.expect("the flow's result");
    assert!(matches!(saved, Ok(FlowReply::Saved { .. })), "save: {saved:?}");
    let Some(Ok(DiskReply::ProjectWave(Some(file)))) = read else { panic!("read back: {read:?}") };
    println!("read back {:?}: {} bytes (imported file {} bytes)", file.name, file.bytes.len(), sine.len());
    assert_eq!(file.name, format!("{number:03} {os_name}.wav"), "the file Save Project wrote, named after the OS's name");
    let ours = vxt_engine::wavefile::decode(&sine).expect("the imported sine");
    let back = vxt_engine::wavefile::decode(&file.bytes).expect("the read-back WAV");
    assert_eq!((back.rate, back.channels), (ours.rate, ours.channels));
    assert_eq!(back.samples.len(), ours.samples.len(), "as many frames as imported");
    assert!(back.samples == ours.samples, "the read-back PCM equals the import's");

    // The OS cleared the sample's edited mark with the save: what the plugin reads back.
    let (_, _, part) = engine.state_requester().request_work(Duration::from_secs(10)).expect("a work part");
    let part = part.expect("the V-Synth OS runs");
    let listed = part.samples.iter().find(|s| s.number == number).expect("the sample is listed");
    println!("listed after the save: {listed:?}");
    assert!(!listed.edited, "a saved sample is not marked edited");
    assert_eq!(listed.name, os_name);
}
