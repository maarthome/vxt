//! The OS-screen flows against the real V-Synth XT OS 2.02, driven from a boot snapshot.
//!
//! Needs the user's own data, which is not in the repository, so the tests are ignored and read
//! their paths from the environment (as `disk_e2e`):
//! - `VXT_STOCK_SNAP`: a machine snapshot of the stock OS at the play screen;
//! - `VXT_JAYB`: a V-Synth `.prj` project folder with `Patch/` and `Wave/`;
//! - `VXT_E2E_OUT`: where reports, traces and recordings go (one subfolder per test);
//! - optional `VXT_JAYB_044_REF`, `VXT_JAYB_044_NO_WAVES`: `disk_e2e`'s recordings of the
//!   `JayB` patch 044 on its own waves and without them, to compare the preset loaded into slot 100 with.
//!
//! Run with `cargo test --release -p vxt-engine --test flows_e2e -- --ignored --nocapture
//! --test-threads 1`.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::manual_assert_eq,
    clippy::many_single_char_names,
    reason = "a measurement harness: timings and audio statistics as f64, long scripted sessions, disk images compared without printing them"
)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use machine::Machine;
use machine::panel::Switch;
use vxt_engine::PanelInput;
use vxt_engine::disk::{
    AudioFile, Backing, DiskError, DiskReply, DiskRequest, DiskResult, DiskTarget, DiskWorker, PatchSource, ProjectFile,
    WaveNumbers,
};
use vxt_engine::flow::{FlowFinished, FlowReply, FlowRequest, FlowRunner, RestoredSample, WorkRestore};
use vxt_engine::patch_waves::PatchLayout;
use vxt_engine::screen::ScreenText;
use vxt_engine::synth_state;
use vxt_engine::{SampleFile, WorkCopy};

const CPU_HZ: u64 = machine::dsp::CPU_HZ;
/// Emulated time per chunk: about the engine's (200 000 cycles).
const CHUNK_CYCLES: u64 = 240_000;

struct Env {
    snap: PathBuf,
    jayb: PathBuf,
    out: PathBuf,
}

fn env(test: &str) -> Option<Env> {
    let get = |k| std::env::var_os(k).map(PathBuf::from);
    let out = get("VXT_E2E_OUT")?.join(test);
    std::fs::create_dir_all(&out).ok()?;
    Some(Env { snap: get("VXT_STOCK_SNAP")?, jayb: get("VXT_JAYB")?, out })
}

struct Report {
    text: String,
    path: PathBuf,
}

impl Report {
    fn new(env: &Env) -> Self {
        Self { text: String::new(), path: env.out.join("report.txt") }
    }

    fn say(&mut self, line: &str) {
        println!("{line}");
        writeln!(self.text, "{line}").unwrap();
        std::fs::write(&self.path, &self.text).unwrap();
    }
}

macro_rules! say {
    ($r:expr, $($t:tt)*) => { $r.say(&format!($($t)*)) };
}

/// A machine with a disk worker and a flow runner, run in chunks as the engine's worker does.
struct Rig {
    m: Machine,
    disk: DiskWorker,
    flows: FlowRunner,
    audio: Option<Vec<[i32; 2]>>,
    /// User input to send while a flow runs: (emulated ms after the flow started, input).
    user: Vec<(u64, PanelInput)>,
    ignored: u32,
    /// The longest single `FlowRunner::poll`, in seconds.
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
        let mut flows = FlowRunner::new();
        flows.set_trace(true);
        Self { m, disk: DiskWorker::new(), flows, audio: None, user: Vec::new(), ignored: 0, longest_poll: 0.0 }
    }

    fn chunk(&mut self) {
        // As the engine's worker: both are polled every chunk, so their quiet gates see all traffic.
        if !self.disk.is_busy() {
            let _ = self.disk.poll(&mut self.m);
        }
        if !self.flows.is_busy() {
            let _ = self.flows.poll(&mut self.m);
        }
        let t = self.m.cycles + CHUNK_CYCLES;
        self.m.run_cycles(t);
        let cap = self.m.board.dsp.take_capture();
        if let Some(a) = self.audio.as_mut() {
            a.extend_from_slice(&cap);
        }
    }

    fn run_ms(&mut self, ms: u64) {
        let end = self.m.cycles + ms * CPU_HZ / 1000;
        while self.m.cycles < end {
            self.chunk();
        }
    }

    fn midi(&mut self, bytes: &[u8], ms: u64) {
        self.m.board.soc.serial_rx_push(1, bytes);
        self.run_ms(ms);
    }

    fn select(&mut self, slot: u16) {
        self.midi(&synth_state::midi_select_patch(slot), 400);
    }

    fn disk(&mut self, request: DiskRequest) -> DiskResult {
        self.disk.submit(DiskTarget::internal(), request);
        loop {
            if let Some(done) = self.disk.poll(&mut self.m) {
                return done.result;
            }
            self.chunk();
        }
    }

    /// Run a flow to its end as the worker does (user input through the runner's filter).
    /// Returns the outcome, its emulated seconds and wall seconds.
    fn flow(&mut self, request: FlowRequest, rep: &mut Report) -> (FlowFinished, f64, f64) {
        self.flow_on(DiskTarget::internal(), request, rep)
    }

    /// [`Rig::flow`] on the project at `target`.
    fn flow_on(&mut self, target: DiskTarget, request: FlowRequest, rep: &mut Report) -> (FlowFinished, f64, f64) {
        let wall = Instant::now();
        let start = self.m.cycles;
        self.flows.submit(target, request);
        let mut user = std::mem::take(&mut self.user);
        user.reverse();
        loop {
            let elapsed_ms = (self.m.cycles - start) * 1000 / CPU_HZ;
            while user.last().is_some_and(|(at, _)| *at <= elapsed_ms) {
                let (_, input) = user.pop().unwrap();
                if self.flows.intercept(&input) {
                    self.ignored += 1;
                } else {
                    apply(&mut self.m, input);
                }
            }
            let p = Instant::now();
            let done = self.flows.poll(&mut self.m);
            self.longest_poll = self.longest_poll.max(p.elapsed().as_secs_f64());
            if let Some(done) = done {
                for line in self.flows.take_trace() {
                    rep.say(&format!("    {line}"));
                }
                if let Some(slot) = done.select {
                    self.select(slot);
                }
                let secs = (self.m.cycles - start) as f64 / CPU_HZ as f64;
                return (done, secs, wall.elapsed().as_secs_f64());
            }
            assert!(self.m.cycles - start < 900 * CPU_HZ, "a flow ran 15 emulated minutes");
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
        let rgb: Vec<u8> = fb
            .iter()
            .flat_map(|p| {
                let [_, r, g, b] = p.to_be_bytes();
                [r, g, b]
            })
            .collect();
        w.write_image_data(&rgb).expect("png data");
    }

    fn ram_waves(&self, from: u16) -> BTreeMap<u16, String> {
        synth_state::user_samples(&self.m.board.sdram)
            .into_iter()
            .filter(|w| w.number >= from)
            .map(|w| (w.number, format!("{}{}", if w.edited { "*" } else { "" }, w.name)))
            .collect()
    }

    fn free_ram(&self) -> u64 {
        synth_state::sample_memory_free(&self.m.board.xt_ram).unwrap_or(0)
    }

    /// Zone 0 OSC1 of the temporary patch plays user wave `n` dry: PCM, OSC2 off, effects and
    /// COSM off (the spike's `setwave`, `oscsw`, `clean`).
    fn play_wave(&mut self, n: u16) {
        // Patch 017, as the spike measured with.
        self.select(16);
        self.midi(&synth_state::dt1_u7(synth_state::addr_zone(0, 0x12), 1), 100);
        self.midi(&synth_state::dt1_nib4_u16(synth_state::addr_zone(0, 0x28), n), 200);
        self.midi(&synth_state::dt1_u7(synth_state::addr_zone(0, 0x11 + 0x34), 0), 100);
        for addr in [[0x10, 0x00, 0x00, 0x1D], [0x10, 0x00, 0x00, 0x1E], [0x10, 0x00, 0x00, 0x1F], [0x10, 0x00, 0x50, 0x00], [0x10, 0x00, 0x60, 0x00]] {
            self.midi(&synth_state::dt1_u7(addr, 0), 60);
        }
    }

    /// Play middle C for 1.5 s and return the recording (with 0.5 s of release).
    fn note(&mut self) -> Vec<[i32; 2]> {
        self.audio = Some(Vec::new());
        self.midi(&[0x90, 60, 100], 1500);
        self.midi(&[0x80, 60, 0], 500);
        self.audio.take().unwrap_or_default()
    }

    /// The OS's REMAIN TIME from its Sampling screen (MODE → SAMPLE → Sampling), in seconds.
    fn remain_time(&mut self) -> Option<f64> {
        let mut s = ScreenText::new();
        s.attach(&mut self.m);
        let ms = |r: &mut Self, s: &mut ScreenText, t: u64| {
            r.run_ms(t);
            s.update(&mut r.m);
        };
        self.m.tap_switch(Switch::Mode);
        ms(self, &mut s, 600);
        touch(&mut self.m, 250, 50);
        ms(self, &mut s, 100);
        self.m.set_touch(250.0, 50.0, false);
        ms(self, &mut s, 1200);
        touch(&mut self.m, 240, 45);
        ms(self, &mut s, 100);
        self.m.set_touch(240.0, 45.0, false);
        ms(self, &mut s, 1500);
        let value = s.items().iter().find(|t| t.y == 34 && t.x > 240 && t.text.trim().parse::<f64>().is_ok()).map(|t| t.text.trim().parse::<f64>().unwrap());
        for _ in 0..3 {
            self.m.tap_switch(Switch::Exit);
            ms(self, &mut s, 600);
        }
        s.detach(&mut self.m);
        value
    }

    fn nand(&self) -> Vec<u8> {
        self.m.board.nand.as_ref().unwrap().raw().to_vec()
    }
}

fn touch(m: &mut Machine, x: u16, y: u16) {
    m.set_touch(f64::from(x), f64::from(y), true);
}

fn apply(m: &mut Machine, input: PanelInput) {
    match input {
        PanelInput::Touch { x, y, down } => m.set_touch(f64::from(x), f64::from(y), down),
        PanelInput::Switch { switch, down } => m.set_switch(switch, down),
        PanelInput::Tap { switch } => m.tap_switch(switch),
        PanelInput::Dial { steps } => m.turn_dial(steps),
        PanelInput::MidiRaw(bytes) => m.board.soc.serial_rx_push(1, &bytes),
        _ => {}
    }
}

fn rms(a: &[[i32; 2]]) -> f64 {
    if a.is_empty() {
        return 0.0;
    }
    (a.iter().map(|f| (f64::from(f[0]) / 2_147_483_648.0).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
}

/// The fundamental of the held part of a note (0.3–1.3 s), by autocorrelation: the first lag
/// whose normalized correlation reaches 0.9 of the best between 50 Hz and 2 kHz, refined by a
/// parabola.
fn pitch(a: &[[i32; 2]]) -> f64 {
    let x: Vec<f64> = a.iter().skip(13_230).take(44_100).map(|f| f64::from(f[0] >> 8) + f64::from(f[1] >> 8)).collect();
    let n = x.len();
    if n < 4000 {
        return 0.0;
    }
    let corr = |lag: usize| -> f64 {
        let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
        for i in 0..n - lag {
            ab += x[i] * x[i + lag];
            aa += x[i] * x[i];
            bb += x[i + lag] * x[i + lag];
        }
        if aa == 0.0 || bb == 0.0 { 0.0 } else { ab / (aa * bb).sqrt() }
    };
    let lags: Vec<(usize, f64)> = (22..=882).map(|l| (l, corr(l))).collect();
    let best = lags.iter().map(|c| c.1).fold(f64::MIN, f64::max);
    let Some(i) = (1..lags.len() - 1).find(|&i| lags[i].1 >= 0.9 * best && lags[i].1 >= lags[i - 1].1 && lags[i].1 >= lags[i + 1].1) else {
        return 0.0;
    };
    let (y0, y1, y2) = (lags[i - 1].1, lags[i].1, lags[i + 1].1);
    let shift = 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2);
    44_100.0 / (lags[i].0 as f64 + shift)
}

fn write_wav(path: &Path, frames: &[[i32; 2]]) {
    let audio = vxt_engine::wavefile::Audio {
        rate: 44_100,
        channels: 2,
        bits: 16,
        samples: frames.iter().flat_map(|f| [f[0], f[1]]).collect(),
    };
    std::fs::write(path, vxt_engine::wavefile::encode_wav(&audio)).expect("wav");
}

/// A saw at `hz` for `secs`, at `rate`, `channels`, `bits` (16 or 24).
fn saw(hz: f64, secs: f64, rate: u32, channels: u16, bits: u16) -> Vec<u8> {
    let n = (secs * f64::from(rate)) as usize;
    let mut samples = Vec::with_capacity(n * usize::from(channels));
    for i in 0..n {
        let ph = (i as f64 * hz / f64::from(rate)).fract();
        let v = (2.0 * ph - 1.0) * 0.5;
        for _ in 0..channels {
            samples.push((v * 2_147_483_647.0) as i32 & !0xFF);
        }
    }
    vxt_engine::wavefile::encode_wav(&vxt_engine::wavefile::Audio { rate, channels, bits, samples })
}

/// The files of a `.prj` folder, paths relative to it; `skip` drops matching file names.
fn read_prj(dir: &Path, skip: impl Fn(&str) -> bool) -> Vec<ProjectFile> {
    let mut files = Vec::new();
    let mut stack = vec![(dir.to_path_buf(), String::new())];
    while let Some((d, prefix)) = stack.pop() {
        for e in std::fs::read_dir(&d).expect("dir") {
            let e = e.expect("entry");
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') || skip(&name) {
                continue;
            }
            let path = if prefix.is_empty() { name.clone() } else { format!("{prefix}/{name}") };
            if e.file_type().expect("type").is_dir() {
                stack.push((e.path(), path));
            } else {
                files.push(ProjectFile { path, bytes: std::fs::read(e.path()).expect("read") });
            }
        }
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    files
}

fn info(rig: &mut Rig) -> vxt_engine::disk::DiskInfo {
    match rig.disk(DiskRequest::Info) {
        Ok(DiskReply::Info(i)) => i,
        other => panic!("info: {other:?}"),
    }
}

fn describe(result: &Result<FlowReply, DiskError>) -> String {
    match result {
        Ok(FlowReply::Exported { export, saved_first, written }) => format!(
            "Exported {{ files: {:?}, missing {:?}, saved_first: {saved_first}, written: {written:?} }}",
            export.files.iter().map(|f| (&f.path, f.bytes.len())).take(8).collect::<Vec<_>>(),
            export.missing_waves
        ),
        Ok(FlowReply::ProjectLoaded(p)) => format!(
            "ProjectLoaded {{ patches {}, waves staged {:?}, system {:?}, skipped {:?}, ram_needed {}, loaded {:?}, missing {:?} }}",
            p.staged.patches.len(),
            p.staged.waves.iter().map(|w| w.number).collect::<Vec<_>>(),
            p.staged.system_files,
            p.staged.skipped,
            p.staged.ram_needed,
            p.loaded_waves,
            p.missing_waves
        ),
        Ok(other) => format!("{other:?}"),
        Err(e) => format!("Err({e:?}): \"{e}\""),
    }
}

// ---------------------------------------------------------------------------------------------

/// Import three synthetic WAVs (mono 16-bit, stereo 24-bit, 48 kHz) on a fresh boot: the OS
/// numbers them 225–227 and each plays at its pitch. Then save the project, export a patch that
/// plays one of them, and check the files; also the RAM counter against REMAIN TIME, and the
/// screen reader's cost.
#[test]
#[ignore = "needs the user's OS snapshot; see the module docs"]
fn import_samples_and_save() {
    let Some(env) = env("import") else {
        eprintln!("skipped: set VXT_STOCK_SNAP, VXT_JAYB and VXT_E2E_OUT");
        return;
    };
    let mut rep = Report::new(&env);
    let mut rig = Rig::load(&env.snap);

    // What the screen reader costs: emulation speed with the recorder off and on.
    rig.run_ms(500);
    let t = Instant::now();
    rig.run_ms(3000);
    let off = t.elapsed().as_secs_f64();
    rig.m.set_hd_recording(true);
    rig.run_ms(500);
    let t = Instant::now();
    rig.run_ms(3000);
    let on = t.elapsed().as_secs_f64();
    rig.m.set_hd_recording(false);
    let mut idle = FlowRunner::new();
    let t = Instant::now();
    for _ in 0..100_000 {
        let _ = idle.poll(&mut rig.m);
    }
    let idle_poll = t.elapsed().as_secs_f64() / 100_000.0;
    say!(rep, "3 s at PATCH PLAY: {off:.3} s wall without the screen reader, {on:.3} s with it; an idle FlowRunner::poll {:.0} ns", idle_poll * 1e9);
    let t = Instant::now();
    let scan = synth_state::user_samples(&rig.m.board.sdram);
    say!(rep, "one SDRAM sample scan: {:.1} ms ({} found)", t.elapsed().as_secs_f64() * 1000.0, scan.len());

    let free0 = rig.free_ram();
    let remain0 = rig.remain_time();
    say!(rep, "stock: OS free-RAM count {free0} B = {:.2} s; Sampling REMAIN TIME {remain0:?}", free0 as f64 / 88_200.0);

    let files = vec![
        AudioFile { name: "Mono16.wav".into(), bytes: saw(330.0, 2.0, 44_100, 1, 16) },
        AudioFile { name: "Stereo24.wav".into(), bytes: saw(440.0, 2.0, 44_100, 2, 24) },
        AudioFile { name: "Rate48k.wav".into(), bytes: saw(550.0, 2.0, 48_000, 1, 16) },
    ];
    let disk_before = info(&mut rig);
    let (done, secs, wall) = rig.flow(FlowRequest::ImportSamples(files), &mut rep);
    say!(rep, "ImportSamples: {} in {secs:.1} s emulated, {wall:.1} s wall; longest poll {:.1} ms", describe(&done.result), rig.longest_poll * 1000.0);
    let Ok(FlowReply::Imported(waves)) = &done.result else { panic!("import failed") };
    assert_eq!(waves.iter().map(|w| w.number).collect::<Vec<_>>(), [225, 226, 227]);
    say!(rep, "sample RAM 225+: {:?}", rig.ram_waves(225));
    // The oscillator's wave picker lists the catalog: the imported samples must be in it.
    let catalog = synth_state::read_catalog(&rig.m);
    let listed: Vec<(u16, &str)> = catalog.waves.iter().filter(|w| w.index >= 220).map(|w| (w.index, w.name.as_str())).collect();
    say!(rep, "catalog waves 220+: {listed:?} ({} waves in all)", catalog.waves.len());
    for w in waves {
        assert!(catalog.waves.iter().any(|c| c.index == w.number), "wave {} is not in the catalog", w.number);
    }
    let disk_after = info(&mut rig);
    say!(
        rep,
        "disk after import: {} user waves (before {}), free {} B (before {})",
        disk_after.user_waves.len(),
        disk_before.user_waves.len(),
        disk_after.free_bytes,
        disk_before.free_bytes
    );
    assert_eq!(disk_after.user_waves, disk_before.user_waves, "the staged copies are removed");
    let free1 = rig.free_ram();
    let remain1 = rig.remain_time();
    say!(rep, "after import: OS free-RAM count {free1} B = {:.2} s (used {} B); REMAIN TIME {remain1:?}", free1 as f64 / 88_200.0, free0 - free1);
    rig.shot(&env.out.join("after-import.png"));

    // The number the picker lists is the number the oscillator takes: the same DT1 bytes the
    // picker sends, with OSC 1 type PCM, sound unlike wave OFF, and the OS's own state reads it.
    rig.play_wave(0);
    let off_note = rig.note();
    rig.play_wave(225);
    let on_note = rig.note();
    let os = synth_state::SynthState::read_from_machine(&rig.m).expect("the OS state");
    say!(
        rep,
        "OSC 1 wave OFF: RMS {:.4}; wave 225: RMS {:.4}; the OS reads OSC 1 type {} (PCM), wave {}",
        rms(&off_note),
        rms(&on_note),
        os.zones[0].osc1.osc_type,
        os.zones[0].osc1.wave_num
    );
    assert_eq!(os.zones[0].osc1.wave_num, 225, "the OS holds the picked wave number");
    assert_eq!(os.zones[0].osc1.osc_type, 1, "OSC 1 is PCM");
    assert!(rms(&on_note) > rms(&off_note) * 10.0 + 0.001, "wave 225 sounds unlike OFF");
    assert!(catalog.waves.iter().any(|c| c.index == 225), "225 is what the picker lists");

    for (n, hz) in [(225, 330.0), (226, 440.0), (227, 550.0)] {
        rig.play_wave(n);
        let a = rig.note();
        write_wav(&env.out.join(format!("wave-{n}.wav")), &a);
        let f0 = pitch(&a);
        say!(rep, "wave {n}: RMS {:.4}, pitch {f0:.1} Hz (source {hz} Hz, {:+.1} cents)", rms(&a), 1200.0 * (f0 / hz).log2());
        assert!((1200.0 * (f0 / hz).log2()).abs() < 20.0, "wave {n} plays at {f0} Hz");
    }

    // Export of the temporary patch (plays 227) refuses unsaved waves; save_first saves and exports.
    let (done, secs, wall) = rig.flow(FlowRequest::ExportPatch { source: PatchSource::EditBuffer, name: Some("Rate48k".into()), save_first: false }, &mut rep);
    say!(rep, "ExportPatch without save_first: {} ({secs:.1} s, {wall:.1} s wall)", describe(&done.result));
    let (done, secs, wall) = rig.flow(FlowRequest::ExportPatch { source: PatchSource::EditBuffer, name: Some("Rate48k".into()), save_first: true }, &mut rep);
    say!(rep, "ExportPatch with save_first: {} ({secs:.1} s emulated, {wall:.1} s wall)", describe(&done.result));
    let Ok(FlowReply::Exported { export, saved_first: true, .. }) = &done.result else { panic!("export with save") };
    say!(rep, "sample RAM 225+ after save: {:?}", rig.ram_waves(225));
    let disk_saved = info(&mut rig);
    say!(rep, "disk after save: {:?}", disk_saved.user_waves.iter().map(|w| (&w.file_name, w.size)).collect::<Vec<_>>());
    assert_eq!(disk_saved.user_waves.iter().map(|w| w.number).collect::<Vec<_>>(), [225, 226, 227], "no duplicates after Save Project");
    export.write_to(&env.out.join("export-rate48k.prj")).unwrap();
    let wav = export.files.iter().find(|f| f.path.starts_with("Wave/")).expect("exported wave");
    let ours = vxt_engine::wavefile::to_os_wav(&saw(550.0, 2.0, 48_000, 1, 16)).unwrap();
    let a = vxt_engine::wavefile::decode(&wav.bytes).unwrap();
    let b = vxt_engine::wavefile::decode(&ours).unwrap();
    say!(
        rep,
        "exported {} ({} B, staged {} B): byte for byte {}; OS {} Hz {} ch {} bit {} frames, staged {} Hz {} ch {} bit {} frames; largest sample difference {} (of 32768)",
        wav.path,
        wav.bytes.len(),
        ours.len(),
        wav.bytes == ours,
        a.rate,
        a.channels,
        a.bits,
        a.frames(),
        b.rate,
        b.channels,
        b.bits,
        b.frames(),
        a.samples.iter().zip(&b.samples).map(|(x, y)| (i64::from(*x >> 16) - i64::from(*y >> 16)).abs()).max().unwrap_or(-1)
    );
    let (done, secs, wall) = rig.flow(FlowRequest::ExportProject { save_first: true }, &mut rep);
    say!(rep, "ExportProject: {} ({secs:.1} s, {wall:.1} s wall)", describe(&done.result));
    rig.shot(&env.out.join("end.png"));
}

/// The exported `JayB` preset (from `disk_e2e`) into slot 100 of a fresh boot: it plays its own
/// waves. Then save and export it: the waves equal the sources.
#[test]
#[ignore = "needs the user's OS snapshot and a project folder; see the module docs"]
fn load_preset_into_slot() {
    let Some(env) = env("preset") else { return };
    let mut rep = Report::new(&env);
    let mut rig = Rig::load(&env.snap);
    // The preset folder: JayB's patch 044 and its waves 009/010, as ExportPatch writes it.
    let patch = std::fs::read_dir(env.jayb.join("Patch"))
        .unwrap()
        .map(|e| e.unwrap())
        .find(|e| e.file_name().to_string_lossy().starts_with("044 "))
        .unwrap();
    let mut files = vec![ProjectFile { path: "Patch/001 Once A Piano.p00".into(), bytes: std::fs::read(patch.path()).unwrap() }];
    for n in ["009 Grand C4.wav", "010 Grand C5.wav"] {
        files.push(ProjectFile { path: format!("Wave/{n}"), bytes: std::fs::read(env.jayb.join("Wave").join(n)).unwrap() });
    }
    let sources: Vec<Vec<u8>> = files[1..].iter().map(|f| f.bytes.clone()).collect();
    let (done, secs, wall) = rig.flow(FlowRequest::LoadPreset { files, slot: 99 }, &mut rep);
    say!(rep, "LoadPreset into slot 100: {} in {secs:.1} s emulated, {wall:.1} s wall", describe(&done.result));
    let Ok(FlowReply::PresetLoaded { waves, .. }) = &done.result else { panic!("load preset") };
    let layout = PatchLayout::from_xt_ram(&rig.m.board.xt_ram).unwrap();
    let edit = synth_state::edit_buffer(&rig.m.board.xt_ram).unwrap();
    say!(rep, "slot 100 selected; its patch {:?} plays waves {:?}; sample RAM 225+: {:?}", layout.name(&edit), layout.used_waves(&edit), rig.ram_waves(225));
    for w in waves {
        assert!(layout.used_waves(&edit).contains(&w.number));
    }
    let moved = rig.note();
    write_wav(&env.out.join("preset-slot100.wav"), &moved);
    // disk_e2e's recordings of the patch on its own waves and without them, when given.
    let load = |var: &str| {
        let audio = vxt_engine::wavefile::decode(&std::fs::read(std::env::var_os(var)?).ok()?).ok()?;
        Some(audio.samples.chunks(2).map(|c| [c[0], c[1]]).collect::<Vec<[i32; 2]>>())
    };
    let with = load("VXT_JAYB_044_REF").map(|r| correlation(&r, &moved));
    let without = load("VXT_JAYB_044_NO_WAVES").map(|r| correlation(&r, &moved));
    say!(rep, "slot 100 note: RMS {:.4}; correlation with the patch on its own waves {with:?}, with the patch without them {without:?}", rms(&moved));
    if let Some(without) = without {
        assert!(with.is_some_and(|with| with > 2.0 * without), "slot 100 sounds like the patch without its waves");
    }
    for (n, src) in waves.iter().zip(&sources) {
        let held = sdram_holds(&rig.m.board.sdram, src);
        say!(rep, "sample RAM holds the audio of {} (as wave {}): {held}", n.file, n.number);
        assert!(held);
    }
    rig.shot(&env.out.join("preset.png"));

    let (done, secs, wall) = rig.flow(FlowRequest::ExportPatch { source: PatchSource::Slot(99), name: None, save_first: true }, &mut rep);
    say!(rep, "ExportPatch slot 100 (save_first): {} in {secs:.1} s, {wall:.1} s wall", describe(&done.result));
    let Ok(FlowReply::Exported { export, .. }) = &done.result else { panic!("export") };
    let waves: Vec<&ProjectFile> = export.files.iter().filter(|f| f.path.starts_with("Wave/")).collect();
    for (w, src) in waves.iter().zip(&sources) {
        let a = vxt_engine::wavefile::decode(&w.bytes).unwrap();
        let b = vxt_engine::wavefile::decode(src).unwrap();
        say!(rep, "exported {} ({} B): equals its source file: {}; same audio: {}", w.path, w.bytes.len(), &w.bytes == src, a == b);
    }
    export.write_to(&env.out.join("export-slot100.prj")).unwrap();
}

/// Whether `sdram` holds a 1 KB run of the PCM data of the WAV file `wav` (from 4 KB into its
/// `data` chunk), as the OS keeps a plain sample's audio.
fn sdram_holds(sdram: &[u8], wav: &[u8]) -> bool {
    let Some(at) = wav.windows(4).position(|w| w == b"data") else { return false };
    let Some(needle) = wav.get(at + 8 + 4096..at + 8 + 4096 + 1024) else { return false };
    sdram.windows(needle.len()).any(|w| w[..8] == needle[..8] && w == needle)
}

/// The best normalized cross-correlation of the left channels within ±50 ms.
fn correlation(a: &[[i32; 2]], b: &[[i32; 2]]) -> f64 {
    let at = |lag: isize| {
        let n = a.len().min(b.len()) as isize;
        let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
        for i in 0.max(-lag)..n.min(n - lag) {
            let (x, y) = (f64::from(a[i as usize][0] >> 8), f64::from(b[(i + lag) as usize][0] >> 8));
            ab += x * y;
            aa += x * x;
            bb += y * y;
        }
        if aa == 0.0 || bb == 0.0 { 0.0 } else { ab / (aa * bb).sqrt() }
    };
    (-2205..=2205).map(at).fold(f64::MIN, f64::max)
}

/// Load Project: the `JayB` project without its `NuGrand` waves (fits the disk), then the whole
/// project (does not fit: a clean error, the disk and the synth unchanged).
#[test]
#[ignore = "needs the user's OS snapshot and a project folder; see the module docs"]
fn load_project() {
    let Some(env) = env("project") else { return };
    let mut rep = Report::new(&env);
    let mut rig = Rig::load(&env.snap);

    let all = read_prj(&env.jayb, |_| false);
    let total: usize = all.iter().map(|f| f.bytes.len()).sum();
    let before = rig.nand();
    let free = info(&mut rig).free_bytes;
    let (done, secs, wall) = rig.flow(FlowRequest::LoadProject { files: all, discard_unsaved: false }, &mut rep);
    say!(rep, "LoadProject of all of JayB ({:.1} MB, disk free {:.1} MB): {} ({secs:.1} s, {wall:.1} s wall)", total as f64 / 1e6, free as f64 / 1e6, describe(&done.result));
    assert!(matches!(done.result, Err(DiskError::NoSpace { .. })));
    assert!(rig.nand() == before, "the disk is unchanged");
    rig.play_wave(1);
    let a = rig.note();
    say!(rep, "the synth still plays: RMS {:.4}", rms(&a));
    assert!(rms(&a) > 0.001);

    let files = read_prj(&env.jayb, |name| name.contains("NuGrand"));
    let size: usize = files.iter().map(|f| f.bytes.len()).sum();
    let (done, secs, wall) = rig.flow(FlowRequest::LoadProject { files, discard_unsaved: false }, &mut rep);
    say!(rep, "LoadProject of JayB without NuGrand ({:.1} MB): {} in {secs:.1} s emulated, {wall:.1} s wall", size as f64 / 1e6, describe(&done.result));
    let Ok(FlowReply::ProjectLoaded(load)) = &done.result else { panic!("load project") };
    assert!(load.missing_waves.is_empty());
    let layout = PatchLayout::from_xt_ram(&rig.m.board.xt_ram).unwrap();
    let mut same = 0;
    let names: Vec<String> = std::fs::read_dir(env.jayb.join("Patch")).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    for name in &names {
        let slot: usize = name[..3].parse::<usize>().unwrap() - 1;
        let want = name[4..].trim_end_matches(".p00").trim_end_matches(".P00");
        let got = layout.name(&synth_state::user_slot(&rig.m.board.xt_ram, slot).unwrap());
        same += usize::from(got.trim() == want.trim());
    }
    say!(rep, "patch names matching the folder: {same}/{}; sample RAM 1+: {} samples, free RAM {} B", names.len(), rig.ram_waves(1).len(), rig.free_ram());
    rig.shot(&env.out.join("after-load.png"));
    rig.select(43);
    let a = rig.note();
    write_wav(&env.out.join("jayb-044.wav"), &a);
    say!(rep, "JayB 044 plays: RMS {:.4}", rms(&a));
}

/// Limits: an import too big for sample RAM is refused (disk unchanged), the OS's "Disk Full !"
/// on Save Project is reported, and a flow runs while the user taps the panel.
#[test]
#[ignore = "needs the user's OS snapshot; see the module docs"]
fn limits_and_user_input() {
    let Some(env) = env("limits") else { return };
    let mut rep = Report::new(&env);
    let mut rig = Rig::load(&env.snap);

    // Start from another screen with the user tapping and touching throughout the flow.
    rig.m.tap_switch(Switch::Mode);
    rig.run_ms(600);
    touch(&mut rig.m, 250, 50);
    rig.run_ms(100);
    rig.m.set_touch(250.0, 50.0, false);
    rig.run_ms(1200);
    rig.user = (0..60)
        .flat_map(|i| {
            let t = 200 + i * 250;
            [
                (t, PanelInput::Tap { switch: [Switch::Exit, Switch::Mode, Switch::Enter, Switch::Menu][i as usize % 4] }),
                (t + 50, PanelInput::Touch { x: 160, y: 120, down: true }),
                (t + 120, PanelInput::Touch { x: 160, y: 120, down: false }),
                (t + 130, PanelInput::Dial { steps: 3 }),
                (t + 140, PanelInput::MidiRaw(vec![0x90, 64, 80])),
                (t + 200, PanelInput::MidiRaw(vec![0x80, 64, 0])),
            ]
        })
        .collect();
    let big = AudioFile { name: "Big14MB.wav".into(), bytes: saw(110.0, 14.0e6 / 88_200.0, 44_100, 1, 16) };
    let (done, secs, wall) = rig.flow(FlowRequest::ImportSamples(vec![big]), &mut rep);
    say!(
        rep,
        "ImportSamples of 14 MB from the SAMPLE screen, user input during it: {} in {secs:.1} s emulated, {wall:.1} s wall; {} user inputs dropped (runner says {})",
        describe(&done.result),
        rig.ignored,
        done.ignored_input
    );
    assert!(done.result.is_ok());
    rig.user.clear();
    say!(rep, "free sample RAM now {} B", rig.free_ram());

    // 12 MB more: fits the disk, not sample RAM.
    let before = info(&mut rig);
    let more = AudioFile { name: "More12MB.wav".into(), bytes: saw(110.0, 12.0e6 / 88_200.0, 44_100, 1, 16) };
    let (done, secs, wall) = rig.flow(FlowRequest::ImportSamples(vec![more]), &mut rep);
    say!(rep, "ImportSamples of 12 MB more: {} ({secs:.1} s, {wall:.1} s wall)", describe(&done.result));
    assert!(matches!(done.result, Err(DiskError::NoSampleMemory { .. })));
    let after = info(&mut rig);
    say!(rep, "disk: {} B free before, {} B after; user waves {:?} → {:?}", before.free_bytes, after.free_bytes, before.user_waves, after.user_waves);
    assert_eq!((before.free_bytes, &before.user_waves), (after.free_bytes, &after.user_waves));
    rig.play_wave(225);
    let a = rig.note();
    say!(rep, "the synth still plays wave 225: RMS {:.4}, pitch {:.1} Hz", rms(&a), pitch(&a));

    // Fill the disk so the 14 MB sample does not fit, then Save Project: refused before the OS
    // is asked, the disk as it was.
    let junk = AudioFile { name: "Junk.wav".into(), bytes: saw(55.0, (before.free_bytes as f64 - 8.0e6) / 88_200.0, 44_100, 1, 16) };
    let staged = rig.disk(DiskRequest::StageWaves { files: vec![junk], numbers: WaveNumbers::Keep(vec![900]) });
    let full = info(&mut rig);
    say!(rep, "junk staged to fill the disk: {:?}; free {} B", staged.map(|_| "ok"), full.free_bytes);
    let nand = rig.nand();
    let (done, secs, wall) = rig.flow(FlowRequest::SaveProject, &mut rep);
    say!(rep, "SaveProject on a full disk: {} ({secs:.1} s, {wall:.1} s wall); disk unchanged: {}", describe(&done.result), rig.nand() == nand);
    assert!(matches!(done.result, Err(DiskError::NoSpace { .. })));
    assert!(rig.nand() == nand);
    let removed = rig.disk(DiskRequest::RemoveWaves(vec!["900 Junk.wav".into()]));
    say!(rep, "junk removed: {:?}; free {} B", removed.map(|_| "ok"), info(&mut rig).free_bytes);
    let (done, secs, wall) = rig.flow(FlowRequest::SaveProject, &mut rep);
    say!(rep, "SaveProject with room: {} ({secs:.1} s, {wall:.1} s wall)", describe(&done.result));
    assert!(done.result.is_ok());
    let saved = info(&mut rig);
    say!(rep, "disk: free {} B, user waves {:?}", saved.free_bytes, saved.user_waves.iter().map(|w| (&w.file_name, w.size)).collect::<Vec<_>>());
    assert_eq!(saved.user_waves.len(), 1);
    rig.play_wave(225);
    let a = rig.note();
    say!(rep, "the synth still plays wave 225: RMS {:.4}, pitch {:.1} Hz", rms(&a), pitch(&a));
}

/// Every file under `dir` of a FAT16 image, with its contents, by path.
fn card_tree(image: &[u8], dir: &str) -> Vec<(String, Vec<u8>)> {
    let mut image = image.to_vec();
    let vol = fat16::Volume::open(&mut image).expect("FAT16");
    let mut out = Vec::new();
    let mut todo = vec![dir.to_owned()];
    while let Some(d) = todo.pop() {
        for e in vol.list(&d).expect("dir") {
            let path = format!("{d}/{}", e.name);
            if e.is_dir {
                todo.push(path);
            } else {
                let bytes = vol.read(&path).expect("file");
                out.push((path, bytes));
            }
        }
    }
    out.sort();
    out
}

/// What the OS's Card device shows when no card was ever inserted in the machine (card detect at
/// the level builds before the card slot had), and a Load Project that fails after staging its
/// files: the project's files are put back. The project is a card folder the OS's project browser
/// cannot show (it is inside a subfolder), so the flow stops at picking it, after the staging.
#[test]
#[ignore = "needs the user's OS snapshot and a project folder; see the module docs"]
fn a_failed_load_project_puts_the_staged_files_back() {
    let Some(env) = env("unstage") else { return };
    let mut rep = Report::new(&env);

    // No card ever inserted.
    let mut rig = Rig::load(&env.snap);
    let empty = FlowRequest::LoadProject { files: Vec::new(), discard_unsaved: true };
    let (done, secs, _) = rig.flow_on(DiskTarget::card("No Card"), empty, &mut rep);
    say!(rep, "Load Project from the Card device, no card ever inserted: {} ({secs:.1} s)", describe(&done.result));
    assert!(done.result.is_err());
    rig.play_wave(1);
    let a = rig.note();
    say!(rep, "the synth still plays: RMS {:.4}", rms(&a));
    assert!(rms(&a) > 0.001);

    // A card with a project inside a subfolder: a patch, a sample and a settings file.
    let mut rig = Rig::load(&env.snap);
    let jayb = read_prj(&env.jayb, |_| false);
    let p00s: Vec<&ProjectFile> = jayb.iter().filter(|f| f.path.to_ascii_lowercase().ends_with(".p00")).take(2).collect();
    let mut image = fat16::format(16 << 20, "VXT TEST").expect("format");
    {
        let mut vol = fat16::Volume::open(&mut image).expect("FAT16");
        for dir in ["NESTED", "NESTED/Ghost.prj", "NESTED/Ghost.prj/WAVE", "NESTED/Ghost.prj/PATCH"] {
            vol.create_dir(dir).expect("mkdir");
        }
        vol.write("NESTED/Ghost.prj/WAVE/225 Old Tone.wav", &saw(220.0, 0.1, 44_100, 1, 16)).expect("wav");
        vol.write("NESTED/Ghost.prj/PATCH/001 Old One.p00", &p00s[0].bytes).expect("p00");
        vol.write("NESTED/Ghost.prj/Test.s00", b"old settings").expect("s00");
    }
    let before = card_tree(&image, "NESTED");
    rig.m.insert_card(image).expect("insert the card");
    let files = vec![
        ProjectFile { path: "Patch/001 New One.p00".into(), bytes: p00s[1].bytes.clone() },
        ProjectFile { path: "Wave/225 New Tone.wav".into(), bytes: saw(330.0, 0.1, 44_100, 1, 16) },
        ProjectFile { path: "Wave/226 Added.wav".into(), bytes: saw(440.0, 0.1, 44_100, 1, 16) },
        ProjectFile { path: "Test.s00".into(), bytes: b"new settings".to_vec() },
    ];
    let nested = DiskTarget { backing: Backing::Card, project: "NESTED/Ghost.prj".into() };
    let (done, secs, _) = rig.flow_on(nested, FlowRequest::LoadProject { files, discard_unsaved: true }, &mut rep);
    say!(rep, "Load Project of a project the browser cannot show: {} ({secs:.1} s)", describe(&done.result));
    assert!(matches!(done.result, Err(DiskError::Screen(_))), "{:?}", done.result);
    let after = card_tree(rig.m.card().expect("card").image(), "NESTED");
    say!(
        rep,
        "card files before: {:?}; after the failed load: the same: {}",
        before.iter().map(|(p, b)| (p.as_str(), b.len())).collect::<Vec<_>>(),
        after == before
    );
    assert!(after == before, "the staged files were not put back: {:?}", after.iter().map(|(p, b)| (p.as_str(), b.len())).collect::<Vec<_>>());
}

/// What one stage of [`project_round_trip_keeps_the_edited_wave`] sees of the current patch.
struct Stage {
    /// The current patch (0-based; every patch number is a user slot).
    patch: u16,
    /// OSC 1 of zone 0 in the edit buffer and in the stored slot (0 when it plays no PCM wave).
    edit_wave: u16,
    slot_wave: u16,
    /// Byte 0, the OS's "edited" flag, of the edit buffer and of the slot.
    edit_flag: u8,
    slot_flag: u8,
}

/// Records the current patch, OSC 1 of zone 0 in the edit buffer and in the stored user slot of
/// that patch, and the samples in sample RAM.
fn round_trip_stage(rig: &Rig, rep: &mut Report, stage: &str) -> Stage {
    let os = synth_state::SynthState::read_from_machine(&rig.m).expect("the OS state");
    let layout = PatchLayout::from_xt_ram(&rig.m.board.xt_ram).expect("layout");
    let edit = synth_state::edit_buffer(&rig.m.board.xt_ram).expect("edit buffer");
    let slot = synth_state::user_slot(&rig.m.board.xt_ram, usize::from(os.patch_num)).expect("slot");
    let osc1 = |body: &[u8; vxt_engine::p00::BODY_LEN]| -> u16 {
        layout.wave_refs(body).into_iter().find(|r| r.zone == 0 && r.osc == 1).map_or(0, |r| r.number)
    };
    let differ: Vec<usize> = edit.iter().zip(&slot).enumerate().filter(|(_, (a, b))| a != b).map(|(i, _)| i).collect();
    let differ = if differ.len() <= 8 { format!("{} (at {differ:?})", differ.len()) } else { differ.len().to_string() };
    let st = Stage { patch: os.patch_num, edit_wave: osc1(&edit), slot_wave: osc1(&slot), edit_flag: edit[0], slot_flag: slot[0] };
    say!(
        rep,
        "[{stage}] current patch {:03} \"{}\"; OSC1 wave: edit buffer {}, stored slot {}; edit buffer vs slot: {differ} bytes differ \
         (byte 0: edit buffer {}, slot {}); sample RAM 225+: {:?}",
        st.patch + 1,
        os.patch_name,
        st.edit_wave,
        st.slot_wave,
        st.edit_flag,
        st.slot_flag,
        rig.ram_waves(225)
    );
    st
}

/// What an exported project holds for patch `patch` (0-based) and for wave `wave`: the OSC 1 wave
/// of zone 0 in the patch's `.p00` (0 when it plays none) and whether `Wave/<wave> *.wav` is there.
fn round_trip_export(rig: &Rig, rep: &mut Report, stage: &str, export: &vxt_engine::disk::Export, patch: u16, wave: u16) -> (u16, bool) {
    let layout = PatchLayout::from_xt_ram(&rig.m.board.xt_ram).expect("layout");
    let prefix = format!("Patch/{:03} ", patch + 1);
    let mut osc1 = 0;
    if let Some(f) = export.files.iter().find(|f| f.path.starts_with(&prefix)) {
        let name = f.path.rsplit('/').next().unwrap_or_default();
        let body = vxt_engine::p00::parse(name, &f.bytes).expect("p00").ram_body().expect("body");
        osc1 = layout.wave_refs(&body).into_iter().find(|r| r.zone == 0 && r.osc == 1).map_or(0, |r| r.number);
        say!(rep, "[{stage}] export: {} ({} B), zone 0 OSC1 wave {osc1}", f.path, f.bytes.len());
    } else {
        say!(rep, "[{stage}] export: no {prefix}*.p00");
    }
    let wave_prefix = format!("Wave/{wave:03} ");
    let waves: Vec<&str> = export
        .files
        .iter()
        .filter(|f| f.path.starts_with(&wave_prefix) && f.path.to_ascii_lowercase().ends_with(".wav"))
        .map(|f| f.path.as_str())
        .collect();
    say!(rep, "[{stage}] export: {} files; {wave_prefix}*.wav: {waves:?}; missing waves {:?}", export.files.len(), export.missing_waves);
    (osc1, !waves.is_empty())
}

/// Import a 330 Hz saw (the OS gives it the next free number) and point OSC 1 of zone 0 of the
/// current patch at it with the wave picker's DT1 (the edit buffer only; made PCM first if it is
/// not, as the OSC page's type switch does). Returns the sample's number.
fn import_and_pick(rig: &mut Rig, rep: &mut Report, phase: &str) -> u16 {
    let files = vec![AudioFile { name: "RoundTrip.wav".into(), bytes: saw(330.0, 1.0, 44_100, 1, 16) }];
    let (done, secs, wall) = rig.flow(FlowRequest::ImportSamples(files), rep);
    say!(rep, "[{phase}] ImportSamples: {} ({secs:.1} s, {wall:.1} s wall)", describe(&done.result));
    let Ok(FlowReply::Imported(waves)) = &done.result else { panic!("import failed") };
    let n = waves[0].number;
    let os = synth_state::SynthState::read_from_machine(&rig.m).expect("state");
    if os.zones[0].osc1.osc_type != 1 {
        rig.midi(&synth_state::dt1_u7(synth_state::addr_zone(0, 0x12), 1), 100);
    }
    rig.midi(&synth_state::dt1_nib4_u16(synth_state::addr_zone(0, 0x28), n), 300);
    n
}

/// The SOUNDS tab's round trip of a patch edit, as the user did it, through the product flows only:
/// import a WAV, point OSC 1 of zone 0 of the current patch at it with the wave picker's DT1 (the
/// edit buffer only), SAVE PROJECT… (export with `save_first`), Reset (a fresh boot), LOAD
/// PROJECT… of the exported folder: the edit and its sample come back. The export first writes the
/// edit into the patch's slot with the OS's PATCH Write; one with no edits writes nothing. Then
/// SAVE TO DISK (Save Project) of a new edit: it is written into the slot first too.
#[test]
#[ignore = "needs the user's OS snapshot; see the module docs"]
fn project_round_trip_keeps_the_edited_wave() {
    let Some(env) = env("roundtrip") else {
        eprintln!("skipped: set VXT_STOCK_SNAP, VXT_JAYB and VXT_E2E_OUT");
        return;
    };
    let mut rep = Report::new(&env);

    // ---- SAVE PROJECT… (ExportProject) ----
    let mut rig = Rig::load(&env.snap);
    rig.run_ms(500);
    let st = round_trip_stage(&rig, &mut rep, "0 fresh boot");
    let patch = st.patch;
    assert_eq!(st.edit_flag, 0, "no edits after a boot");

    // A save with no edits writes nothing.
    let (done, secs, wall) = rig.flow(FlowRequest::ExportProject { save_first: true }, &mut rep);
    say!(rep, "[0] ExportProject with no edits: {} ({secs:.1} s, {wall:.1} s wall)", describe(&done.result));
    let Ok(FlowReply::Exported { written, .. }) = &done.result else { panic!("export failed") };
    assert_eq!(*written, None, "nothing to write");

    let n = import_and_pick(&mut rig, &mut rep, "1");
    let st = round_trip_stage(&rig, &mut rep, &format!("1 picked {n}"));
    assert_eq!((st.patch, st.edit_wave, st.edit_flag), (patch, n, 1), "the picker's edit is in the edit buffer, marked edited");
    assert_ne!(st.slot_wave, n, "the slot is not written yet");

    let (done, secs, wall) = rig.flow(FlowRequest::ExportProject { save_first: true }, &mut rep);
    say!(rep, "[2] ExportProject {{ save_first: true }}: {} ({secs:.1} s, {wall:.1} s wall)", describe(&done.result));
    let Ok(FlowReply::Exported { export, written, .. }) = &done.result else { panic!("export failed") };
    assert_eq!(*written, Some(patch), "the export wrote the current patch's edits first");
    let dir = env.out.join("export.prj");
    let _ = std::fs::remove_dir_all(&dir);
    export.write_to(&dir).unwrap();
    let (file_wave, has_wave) = round_trip_export(&rig, &mut rep, "2", export, patch, n);
    let st = round_trip_stage(&rig, &mut rep, "2 after export");
    assert_eq!(file_wave, n, "the exported .p00 of patch {:03} plays {n}", patch + 1);
    assert!(has_wave, "the export holds Wave/{n:03} *.wav");
    assert_eq!((st.slot_wave, st.edit_flag, st.slot_flag), (n, 0, 0), "the slot plays {n} and the edit flag is clear");

    // Reset: a fresh boot of the clean snapshot (the plugin starts a new engine from it).
    let mut rig = Rig::load(&env.snap);
    rig.run_ms(500);
    round_trip_stage(&rig, &mut rep, "3 after reset");

    // LOAD PROJECT… of the folder.
    let files = read_prj(&dir, |_| false);
    let (done, secs, wall) = rig.flow(FlowRequest::LoadProject { files, discard_unsaved: true }, &mut rep);
    say!(rep, "[4] LoadProject: {} ({secs:.1} s, {wall:.1} s wall)", describe(&done.result));
    assert!(done.result.is_ok(), "load failed");
    let st = round_trip_stage(&rig, &mut rep, "4 after load");
    assert_eq!((st.patch, st.edit_wave, st.slot_wave), (patch, n, n), "after the load patch {:03} plays {n}", patch + 1);
    assert!(rig.ram_waves(n).contains_key(&n), "sample RAM holds {n}");
    rig.select(patch);
    let st = round_trip_stage(&rig, &mut rep, "5 patch selected again");
    assert_eq!(st.edit_wave, n, "a Program Change reads {n} back from the slot");

    // ---- SAVE TO DISK (Save Project) ----
    let mut rig = Rig::load(&env.snap);
    rig.run_ms(500);
    let n = import_and_pick(&mut rig, &mut rep, "6");
    let st = round_trip_stage(&rig, &mut rep, &format!("6 picked {n}"));
    assert_eq!((st.patch, st.edit_wave, st.edit_flag), (patch, n, 1), "the picker's edit is in the edit buffer, marked edited");
    let (done, secs, wall) = rig.flow(FlowRequest::SaveProject, &mut rep);
    say!(rep, "[7] SaveProject: {} ({secs:.1} s, {wall:.1} s wall)", describe(&done.result));
    assert_eq!(done.result, Ok(FlowReply::Saved { written: Some(patch) }), "the save wrote the current patch's edits first");
    let st = round_trip_stage(&rig, &mut rep, "7 after save");
    assert_eq!((st.edit_wave, st.slot_wave, st.edit_flag, st.slot_flag), (n, n, 0, 0), "the slot plays {n} and the edit flag is clear");
    let disk = info(&mut rig);
    say!(rep, "[7] internal disk user waves: {:?}", disk.user_waves.iter().map(|w| &w.file_name).collect::<Vec<_>>());
    assert!(disk.user_waves.iter().any(|w| w.number == n), "Save Project wrote {n}");
}

// ---------------------------------------------------------------------------------------------
// RestoreWork

/// A sine at `hz` for `secs`, mono 16-bit at 44.1 kHz, at half scale.
fn sine(hz: f64, secs: f64) -> Vec<u8> {
    let n = (secs * 44_100.0) as usize;
    let samples = (0..n)
        .map(|i| ((i as f64 * hz / 44_100.0 * std::f64::consts::TAU).sin() * 0.5 * 2_147_483_647.0) as i32 & !0xFFFF)
        .collect();
    vxt_engine::wavefile::encode_wav(&vxt_engine::wavefile::Audio { rate: 44_100, channels: 1, bits: 16, samples })
}

/// The patch the work copies below are made on (0-based: patch 018).
const WORK_PATCH: u16 = 17;

/// The work a user leaves on a fresh boot, as the state capture would copy it: two samples imported
/// (225 "Other", 226 "Restore", a 440 Hz sine), patch 018's slot written with OSC 1 of zone 0 on
/// PCM wave 226, then the patch selected and edited further (OSC 2, MFX, chorus and reverb off), so
/// the edit buffer is marked edited and differs from the slot. The copy keeps the file of 226 only
/// (225 is a sample the plugin has no file for). Returns the copy, the slot body and the edit's note.
fn work_on_patch_18(env: &Env, rep: &mut Report) -> (WorkCopy, [u8; vxt_engine::p00::BODY_LEN], Vec<[i32; 2]>) {
    let mut rig = Rig::load(&env.snap);
    rig.run_ms(500);
    let base = rig.m.board.xt_ram.clone();
    let tone = sine(440.0, 2.0);
    let files = vec![
        AudioFile { name: "Other.wav".into(), bytes: sine(220.0, 1.0) },
        AudioFile { name: "Restore.wav".into(), bytes: tone.clone() },
    ];
    let (done, ..) = rig.flow(FlowRequest::ImportSamples(files), rep);
    say!(rep, "[work] ImportSamples: {}", describe(&done.result));
    let Ok(FlowReply::Imported(waves)) = &done.result else { panic!("import failed") };
    assert_eq!(waves.iter().map(|w| w.number).collect::<Vec<_>>(), [225, 226]);

    rig.select(WORK_PATCH);
    rig.midi(&synth_state::dt1_u7(synth_state::addr_zone(0, 0x12), 1), 100);
    rig.midi(&synth_state::dt1_nib4_u16(synth_state::addr_zone(0, 0x28), 226), 300);
    let mut slot = synth_state::edit_buffer(&rig.m.board.xt_ram).expect("edit buffer");
    slot[0] = 0;
    assert!(synth_state::write_user_slot(&mut rig.m.board.xt_ram, usize::from(WORK_PATCH), &slot));
    rig.select(WORK_PATCH);
    rig.midi(&synth_state::dt1_u7(synth_state::addr_zone(0, 0x11 + 0x34), 0), 100);
    for addr in [[0x10, 0x00, 0x00, 0x1D], [0x10, 0x00, 0x00, 0x1E], [0x10, 0x00, 0x00, 0x1F], [0x10, 0x00, 0x50, 0x00], [0x10, 0x00, 0x60, 0x00]] {
        rig.midi(&synth_state::dt1_u7(addr, 0), 60);
    }
    let note = rig.note();
    let xt = &rig.m.board.xt_ram;
    let edit = synth_state::edit_buffer(xt).expect("edit buffer");
    let copy = WorkCopy {
        current_patch: synth_state::current_patch(xt).expect("current patch"),
        edit_buffer: edit,
        edited: edit[0] != 0,
        project_saved: false,
        pinned: false,
        slots: synth_state::changed_slots(xt, &base),
        samples: vec![SampleFile { number: 226, os_name: "Restore".into(), file_name: "Restore.wav".into(), edited: true, bytes: tone }],
    };
    say!(
        rep,
        "[work] patch {:03}, edit buffer marked {}, {} bytes differ from the slot; slots {:?}; the edit's note RMS {:.4}, pitch {:.1} Hz",
        copy.current_patch + 1,
        edit[0],
        edit.iter().zip(&slot).filter(|(a, b)| a != b).count(),
        copy.slots.iter().map(|s| s.0).collect::<Vec<_>>(),
        rms(&note),
        pitch(&note)
    );
    assert_eq!((copy.current_patch, copy.edited), (WORK_PATCH, true));
    assert_eq!(copy.slots, [(WORK_PATCH, slot)], "only the written slot differs from the boot");
    assert_ne!(edit[1..], slot[1..], "the edit buffer differs from the slot");
    (copy, slot, note)
}

/// Run `RestoreWork` on `rig` and return its reply.
fn restore(rig: &mut Rig, rep: &mut Report, copy: WorkCopy, phase: &str) -> WorkRestore {
    let (done, secs, wall) = rig.flow(FlowRequest::RestoreWork(Box::new(copy)), rep);
    say!(rep, "[{phase}] RestoreWork: {} ({secs:.1} s, {wall:.1} s wall)", describe(&done.result));
    assert_eq!(done.select, None, "the flow selects the patch itself");
    match done.result {
        Ok(FlowReply::WorkRestored(r)) => r,
        other => panic!("restore failed: {other:?}"),
    }
}

/// `body` with its waves moved as the samples came back: `from` → `to`.
fn moved(rig: &Rig, mut body: [u8; vxt_engine::p00::BODY_LEN], from: u16, to: u16) -> [u8; vxt_engine::p00::BODY_LEN] {
    let layout = PatchLayout::from_xt_ram(&rig.m.board.xt_ram).expect("layout");
    layout.remap_waves(&mut body, &BTreeMap::from([(from, to)]));
    body
}

/// A copy with patch 018's written slot and its edit on sample 226 comes back on a fresh boot that
/// already holds another sample at 225: the sample is imported (at 226, or remapped), the slot and
/// the edit buffer (with its edited mark) equal the saved ones, patch 018 is selected and the
/// edit plays.
#[test]
#[ignore = "needs the user's OS snapshot; see the module docs"]
fn restore_work_rebuilds_slots_samples_and_the_edit() {
    let Some(env) = env("restore_work") else {
        eprintln!("skipped: set VXT_STOCK_SNAP, VXT_JAYB and VXT_E2E_OUT");
        return;
    };
    let mut rep = Report::new(&env);
    let (copy, slot, edit_note) = work_on_patch_18(&env, &mut rep);

    // A fresh boot with one other sample at 225.
    let mut rig = Rig::load(&env.snap);
    rig.run_ms(500);
    let (done, ..) = rig.flow(FlowRequest::ImportSamples(vec![AudioFile { name: "Before.wav".into(), bytes: sine(330.0, 1.0) }]), &mut rep);
    let Ok(FlowReply::Imported(waves)) = &done.result else { panic!("import failed") };
    assert_eq!(waves[0].number, 225);

    let r = restore(&mut rig, &mut rep, copy.clone(), "1");
    let ram = rig.ram_waves(225);
    say!(rep, "[1] sample RAM 225+: {ram:?}; current patch {:?}", synth_state::current_patch(&rig.m.board.xt_ram));
    let (&n, _) = ram.iter().find(|(_, name)| name.ends_with("Restore")).expect("the sample came back");
    assert_eq!((r.patches, r.samples, r.failed.len(), r.saved), (1, 1, 0, false));
    assert_eq!(r.remapped, if n == 226 { 0 } else { 2 }, "wave 226 moved in the slot and the edit buffer, if at all");
    assert_eq!(r.restored, [RestoredSample { saved: 226, number: n, name: "Restore".into() }], "the number and name the OS gave are reported");
    assert_eq!(ram.get(&225).map(String::as_str), Some("*Before"), "the sample already there is kept");
    let xt = &rig.m.board.xt_ram;
    assert_eq!(synth_state::current_patch(xt), Some(WORK_PATCH), "patch 018 is selected");
    assert!(synth_state::user_slot(xt, usize::from(WORK_PATCH)) == Some(moved(&rig, slot, 226, n)), "slot 018 is the saved one");
    let edit = moved(&rig, copy.edit_buffer, 226, n);
    assert!(synth_state::edit_buffer(xt) == Some(edit), "the edit buffer is the saved one, marked edited");

    let note = rig.note();
    say!(
        rep,
        "[1] note: RMS {:.4}, pitch {:.1} Hz (the edit before: RMS {:.4}, pitch {:.1} Hz)",
        rms(&note),
        pitch(&note),
        rms(&edit_note),
        pitch(&edit_note)
    );
    assert!(rms(&note) > 1e-4, "a note plays");
    assert!((1200.0 * (pitch(&note) / pitch(&edit_note)).log2()).abs() < 20.0, "it is the edit that plays");
    rig.run_ms(2000);
    assert!(synth_state::edit_buffer(&rig.m.board.xt_ram) == Some(edit), "the OS keeps the edit buffer and its mark");
}

/// A damaged WAV in the copy is reported in `failed` and skipped; the other sample still comes
/// back (at 225 on an empty boot, so the patches are remapped from 226) and the patches are
/// written. Save Project does not run, though the copy says the work was saved. Then an import
/// that fails part way (no room on the disk to stage the sample) does not stop the rebuild either.
#[test]
#[ignore = "needs the user's OS snapshot; see the module docs"]
fn restore_work_reports_a_sample_that_will_not_import() {
    let Some(env) = env("restore_work_damaged") else {
        eprintln!("skipped: set VXT_STOCK_SNAP, VXT_JAYB and VXT_E2E_OUT");
        return;
    };
    let mut rep = Report::new(&env);
    let (mut copy, slot, _) = work_on_patch_18(&env, &mut rep);
    let mut damaged = b"RIFF\x24\x00\x00\x00WAVEfmt ".to_vec();
    damaged.extend_from_slice(&[0xAB; 40]);
    copy.samples.insert(0, SampleFile { number: 230, os_name: "Broken".into(), file_name: "Broken.wav".into(), edited: true, bytes: damaged });
    copy.project_saved = true;

    let mut rig = Rig::load(&env.snap);
    rig.run_ms(500);
    let r = restore(&mut rig, &mut rep, copy.clone(), "1");
    let ram = rig.ram_waves(225);
    say!(rep, "[1] failed {:?}; sample RAM 225+: {ram:?}", r.failed);
    assert_eq!(r.failed.len(), 1);
    assert_eq!(r.failed[0].0, "Broken.wav");
    assert!(!r.failed[0].1.is_empty(), "with a reason");
    assert_eq!((r.patches, r.samples, r.remapped, r.saved), (1, 1, 2, false));
    assert_eq!(ram, BTreeMap::from([(225, "*Restore".to_owned())]), "226 came back at 225");
    let xt = &rig.m.board.xt_ram;
    assert!(synth_state::user_slot(xt, usize::from(WORK_PATCH)) == Some(moved(&rig, slot, 226, 225)), "slot 018 is written, on 225");
    assert!(synth_state::edit_buffer(xt) == Some(moved(&rig, copy.edit_buffer, 226, 225)), "the edit buffer is back, on 225");
    let note = rig.note();
    say!(rep, "[1] note: RMS {:.4}, pitch {:.1} Hz", rms(&note), pitch(&note));
    assert!(rms(&note) > 1e-4, "a note plays");
    let disk = info(&mut rig);
    assert!(disk.user_waves.is_empty(), "Save Project did not run: {:?}", disk.user_waves);

    // An import that fails on the way (the disk too full to stage the sample): the sample is
    // reported with the import's error, the disk is as before, and the patches are written all
    // the same, on the saved number.
    let mut rig = Rig::load(&env.snap);
    rig.run_ms(500);
    let free = info(&mut rig).free_bytes;
    let junk = AudioFile { name: "Junk.wav".into(), bytes: saw(55.0, (free as f64 - 100_000.0) / 88_200.0, 44_100, 1, 16) };
    let staged = rig.disk(DiskRequest::StageWaves { files: vec![junk], numbers: WaveNumbers::Keep(vec![900]) });
    let full = info(&mut rig);
    say!(rep, "[2] junk staged to fill the disk: {:?}; free {} B", staged.map(|_| "ok"), full.free_bytes);
    copy.samples.remove(0);
    let r = restore(&mut rig, &mut rep, copy.clone(), "2");
    say!(rep, "[2] failed {:?}; sample RAM 225+: {:?}", r.failed, rig.ram_waves(225));
    assert_eq!(r.failed.iter().map(|f| f.0.as_str()).collect::<Vec<_>>(), ["Restore.wav"]);
    assert_eq!((r.patches, r.samples, r.remapped, r.saved), (1, 0, 0, false));
    assert!(rig.ram_waves(225).is_empty(), "no sample came in");
    let after = info(&mut rig);
    assert_eq!((after.free_bytes, &after.user_waves), (full.free_bytes, &full.user_waves), "the disk is as it was");
    let xt = &rig.m.board.xt_ram;
    assert_eq!(synth_state::current_patch(xt), Some(WORK_PATCH));
    assert!(synth_state::user_slot(xt, usize::from(WORK_PATCH)) == Some(slot), "slot 018 is written, on 226");
    assert!(synth_state::edit_buffer(xt) == Some(copy.edit_buffer), "the edit buffer is back, on 226");
}

/// Save Project ends the rebuild only when the copy says the work was saved: then the internal
/// project holds the samples (and the OS marks them saved); otherwise the disk is left as it was
/// and the samples stay unsaved in memory.
#[test]
#[ignore = "needs the user's OS snapshot; see the module docs"]
fn restore_work_saves_only_when_the_work_was_saved() {
    let Some(env) = env("restore_work_saved") else {
        eprintln!("skipped: set VXT_STOCK_SNAP, VXT_JAYB and VXT_E2E_OUT");
        return;
    };
    let mut rep = Report::new(&env);
    for project_saved in [true, false] {
        let phase = if project_saved { "saved" } else { "unsaved" };
        let mut rig = Rig::load(&env.snap);
        rig.run_ms(500);
        let xt = &rig.m.board.xt_ram;
        let copy = WorkCopy {
            current_patch: synth_state::current_patch(xt).expect("current patch"),
            edit_buffer: synth_state::edit_buffer(xt).expect("edit buffer"),
            edited: false,
            project_saved,
            pinned: false,
            slots: Vec::new(),
            samples: vec![
                SampleFile { number: 225, os_name: "Kept A".into(), file_name: "a.wav".into(), edited: false, bytes: sine(440.0, 1.0) },
                SampleFile { number: 226, os_name: "Kept B".into(), file_name: "b.wav".into(), edited: false, bytes: sine(550.0, 1.0) },
            ],
        };
        let before = info(&mut rig);
        let r = restore(&mut rig, &mut rep, copy, phase);
        let disk = info(&mut rig);
        let on_disk: Vec<&str> = disk.user_waves.iter().map(|w| w.file_name.as_str()).collect();
        say!(rep, "[{phase}] sample RAM 225+: {:?}; internal disk user waves {on_disk:?}", rig.ram_waves(225));
        assert_eq!((r.patches, r.samples, r.remapped, r.failed.len()), (0, 2, 0, 0));
        let back: Vec<(u16, u16, &str)> = r.restored.iter().map(|b| (b.saved, b.number, b.name.as_str())).collect();
        assert_eq!(back, [(225, 225, "Kept A"), (226, 226, "Kept B")], "the samples kept their numbers and names");
        assert_eq!(r.saved, project_saved);
        if project_saved {
            assert_eq!(on_disk, ["225 Kept A.wav", "226 Kept B.wav"], "the internal project lists the samples");
            assert_eq!(rig.ram_waves(225), BTreeMap::from([(225, "Kept A".to_owned()), (226, "Kept B".to_owned())]), "saved");
        } else {
            assert_eq!(disk.user_waves, before.user_waves, "Save Project did not run");
            assert_eq!(rig.ram_waves(225), BTreeMap::from([(225, "*Kept A".to_owned()), (226, "*Kept B".to_owned())]), "unsaved");
        }
    }
}

/// `RestoreWork` refuses, with nothing changed, when the running OS is not the V-Synth OS, and when
/// the OS keeps its patches in a layout the plugin does not know. Both are made by damaging the
/// OS's descriptor table for the flow's first poll only (the check runs then), and putting it back.
#[test]
#[ignore = "needs the user's OS snapshot; see the module docs"]
fn restore_work_refuses_another_os_or_layout() {
    let Some(env) = env("restore_work_refused") else {
        eprintln!("skipped: set VXT_STOCK_SNAP, VXT_JAYB and VXT_E2E_OUT");
        return;
    };
    let mut rep = Report::new(&env);
    // Descriptors are 12 bytes, by parameter id, from 0x897A_167C (see `synth_state`); byte 2 is
    // the width. Patch Name char 0 (0x0103) tells the V-Synth OS; 0x02BB is OSC 1's wave number.
    let table = 0x897A_167C_usize - 0x8800_0000;
    for (what, pid, ids) in [("another OS", 0x0103, 1), ("an unknown layout", 0x02BB, 8)] {
        let mut rig = Rig::load(&env.snap);
        rig.run_ms(500);
        let base = rig.m.board.xt_ram.clone();
        let disk_before = info(&mut rig);
        let xt = &rig.m.board.xt_ram;
        let copy = WorkCopy {
            current_patch: WORK_PATCH,
            edit_buffer: synth_state::user_slot(xt, 0).expect("slot"),
            edited: true,
            project_saved: true,
            pinned: false,
            slots: vec![(WORK_PATCH, synth_state::user_slot(xt, 0).expect("slot"))],
            samples: vec![SampleFile { number: 225, os_name: "No".into(), file_name: "no.wav".into(), edited: true, bytes: sine(440.0, 1.0) }],
        };
        let range = table + pid * 12..table + (pid + ids) * 12;
        let kept = rig.m.board.xt_ram[range.clone()].to_vec();
        for id in 0..ids {
            rig.m.board.xt_ram[table + (pid + id) * 12 + 2] = 0;
        }
        rig.flows.submit(DiskTarget::internal(), FlowRequest::RestoreWork(Box::new(copy)));
        let first = rig.flows.poll(&mut rig.m);
        rig.m.board.xt_ram[range].copy_from_slice(&kept);
        let done = match first {
            Some(done) => done,
            None => loop {
                if let Some(done) = rig.flows.poll(&mut rig.m) {
                    break done;
                }
                rig.chunk();
            },
        };
        for line in rig.flows.take_trace() {
            rep.say(&format!("    {line}"));
        }
        say!(rep, "[{what}] RestoreWork: {}", describe(&done.result));
        assert!(matches!(done.result, Err(DiskError::NotVSynth)), "refused");
        let xt = &rig.m.board.xt_ram;
        assert!(synth_state::changed_slots(xt, &base).is_empty(), "no slot written");
        assert!(rig.ram_waves(1).is_empty(), "no sample imported");
        assert_eq!(info(&mut rig).user_waves, disk_before.user_waves, "the disk as it was");
    }
}

/// Saved work with an edit in progress (the copy says the project was saved, the edit buffer is
/// edited, every sample comes back): Save Project ends the rebuild, and the edit buffer is still
/// the saved edit, marked edited, after the OS's DISK screens.
#[test]
#[ignore = "needs the user's OS snapshot; see the module docs"]
fn restore_work_keeps_the_edit_through_save_project() {
    let Some(env) = env("restore_work_saved_edit") else {
        eprintln!("skipped: set VXT_STOCK_SNAP, VXT_JAYB and VXT_E2E_OUT");
        return;
    };
    let mut rep = Report::new(&env);
    let (mut copy, slot, edit_note) = work_on_patch_18(&env, &mut rep);
    copy.project_saved = true;

    let mut rig = Rig::load(&env.snap);
    rig.run_ms(500);
    let r = restore(&mut rig, &mut rep, copy.clone(), "1");
    let disk = info(&mut rig);
    let xt = &rig.m.board.xt_ram;
    let edit = synth_state::edit_buffer(xt).expect("edit buffer");
    say!(
        rep,
        "[1] sample RAM 225+: {:?}; disk user waves {:?}; edit buffer mark {}, {} bytes differ from the saved edit",
        rig.ram_waves(225),
        disk.user_waves.iter().map(|w| &w.file_name).collect::<Vec<_>>(),
        edit[0],
        edit.iter().zip(&moved(&rig, copy.edit_buffer, 226, 225)).filter(|(a, b)| a != b).count()
    );
    assert_eq!((r.patches, r.samples, r.remapped, r.failed.len(), r.saved, r.save_error.as_deref()), (1, 1, 2, 0, true, None));
    assert_eq!(disk.user_waves.iter().map(|w| w.number).collect::<Vec<_>>(), [225], "Save Project wrote the sample");
    assert!(synth_state::user_slot(xt, usize::from(WORK_PATCH)) == Some(moved(&rig, slot, 226, 225)), "slot 018 is the saved one");
    assert!(edit == moved(&rig, copy.edit_buffer, 226, 225), "the edit buffer is the saved edit, marked edited");
    let note = rig.note();
    say!(rep, "[1] note: RMS {:.4}, pitch {:.1} Hz (the edit: {:.1} Hz)", rms(&note), pitch(&note), pitch(&edit_note));
    assert!((1200.0 * (pitch(&note) / pitch(&edit_note)).log2()).abs() < 20.0, "it is the edit that plays");
}
