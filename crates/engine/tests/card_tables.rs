//! The VC-1 and VC-2 stored-patch tables in emulated RAM, checked against the card firmware.
//!
//! Needs the user's V-Synth XT OS package and the card boot snapshots cached for it, which are not
//! in the repository. Each test prints a skip note and passes without:
//! - `VSYNTH_XT_ZIP`: the V-Synth XT OS package (its hash names the snapshots);
//! - `VSYNTH_XT_CACHE`: the cache folder holding the VC-1 and VC-2 boot snapshots of that package.
//!
//! A card whose snapshot is not in the cache is skipped with a note. The tests run the machine
//! headless, without the JIT, so they need a release build: `cargo test --release -p vxt-engine
//! --test card_tables -- --nocapture`. They print only addresses, counts and short patch names.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    reason = "patch numbers below 128, emulated seconds and sample counts are only printed"
)]

use std::path::PathBuf;
use std::sync::OnceLock;

use machine::Machine;
use vxt_engine::CardImage;
use vxt_engine::card_sysex::{self as cs, CARD_PATCHES, Dt1, Model, SysexParser};
use vxt_engine::card_tables::{self as ct, Selected};
use vxt_engine::{cache, setup};

/// CPU cycles per second of emulated time.
const CPU_HZ: u64 = machine::dsp::CPU_HZ;
/// The machine runs in steps of this many cycles (10 ms).
const STEP: u64 = CPU_HZ / 100;

struct Env {
    cache: PathBuf,
    hash: String,
}

/// The cache folder and the package hash, or `None` (with a skip note) without the variables.
fn env() -> Option<&'static Env> {
    static ENV: OnceLock<Option<Env>> = OnceLock::new();
    ENV.get_or_init(|| {
        let (Some(zip), Some(cache)) = (std::env::var_os("VSYNTH_XT_ZIP"), std::env::var_os("VSYNTH_XT_CACHE")) else {
            eprintln!("skipped: set VSYNTH_XT_ZIP and VSYNTH_XT_CACHE to run the card table tests");
            return None;
        };
        let hash = cache::hash_file(&PathBuf::from(zip)).expect("hash package");
        Some(Env { cache: PathBuf::from(cache), hash })
    })
    .as_ref()
}

/// The card's cached boot snapshot, or `None` (with a skip note) when it is not in the cache.
fn boot(model: Model) -> Option<Machine> {
    let env = env()?;
    let path = cache::snapshot_path_for(&env.cache, &env.hash, model.card());
    if !path.is_file() {
        eprintln!("skipped {model:?}: no boot snapshot at {}", path.display());
        return None;
    }
    let mut m = cache::load_snapshot(&path, &env.hash).expect("load the boot snapshot");
    run(&mut m, 0.3);
    Some(m)
}

/// Run `secs` of emulated time, dropping the audio.
fn run(m: &mut Machine, secs: f64) {
    let end = m.cycles + (secs * CPU_HZ as f64) as u64;
    while m.cycles < end {
        m.run_cycles((m.cycles + STEP).min(end));
        m.board.dsp.clear_capture();
    }
}

/// Run `secs` of emulated time and return the stereo output it made.
fn run_audio(m: &mut Machine, secs: f64) -> Vec<[i32; 2]> {
    let end = m.cycles + (secs * CPU_HZ as f64) as u64;
    let mut out = Vec::new();
    while m.cycles < end {
        m.run_cycles((m.cycles + STEP).min(end));
        out.extend(m.board.dsp.drain_capture());
    }
    out
}

/// Switch on the audio path as the engine does for a loaded snapshot, without the JIT.
fn enable_audio(m: &mut Machine) {
    m.board.dsp_enabled = true;
    m.board.irl_sources.clear();
    setup::enable_audio(m, setup::AUDIO_PERIOD_CYCLES);
    m.board.audio_capture.clear();
    m.board.dsp.clear_capture();
}

fn midi(m: &mut Machine, bytes: &[u8]) {
    m.board.soc.serial_rx_push(1, bytes);
}

/// The `DT1`s the card sent since the last call.
fn sysex(m: &mut Machine, parser: &mut SysexParser) -> Vec<Dt1> {
    let bytes = std::mem::take(&mut m.board.soc.sci_out);
    parser.push(&bytes)
}

/// `len` bytes at `addr`, read with an `RQ1`.
fn request(m: &mut Machine, parser: &mut SysexParser, model: Model, addr: u32, len: usize) -> Option<Vec<u8>> {
    let _ = sysex(m, parser);
    midi(m, &cs::rq1(model, addr, len as u32));
    let mut out: Vec<u8> = Vec::new();
    for _ in 0..50 {
        run(m, 0.01);
        for d in sysex(m, parser) {
            if d.model == model && d.addr == addr + out.len() as u32 {
                out.extend(d.data);
            }
        }
        if out.len() >= len {
            out.truncate(len);
            return Some(out);
        }
    }
    None
}

/// The address of image offset `offset` in stored patch `patch` (of the current memory set on the VC-1).
fn stored_address(model: Model, patch: usize, offset: usize) -> u32 {
    match model {
        Model::Vc1 => (2 << 14) + (patch * 448 + offset) as u32,
        Model::Vc2 => (0x20 << 21) + ((patch as u32) << 14) + offset as u32,
    }
}

/// A stored patch read with one `RQ1` per block, as a linear image.
fn stored_image(m: &mut Machine, parser: &mut SysexParser, model: Model, patch: usize) -> CardImage {
    let mut image = CardImage::new(model);
    for b in model.blocks() {
        let data = request(m, parser, model, stored_address(model, patch, b.offset), b.len).expect("stored block");
        image.apply(&Dt1 { model, addr: model.address_of(b.offset), data });
    }
    image
}

/// The temporary area read with [`cs::dump_requests`], as a linear image.
fn temp_image(m: &mut Machine, parser: &mut SysexParser, model: Model) -> CardImage {
    let mut image = CardImage::new(model);
    for (req, b) in cs::dump_requests(model).iter().zip(model.blocks()) {
        let _ = sysex(m, parser);
        midi(m, req);
        let mut got = false;
        for _ in 0..50 {
            run(m, 0.01);
            for d in sysex(m, parser) {
                image.apply(&d);
            }
            if image.bytes_at(b.offset, b.len).is_some() {
                got = true;
                break;
            }
        }
        assert!(got, "{model:?}: no answer for the {} block", b.name);
    }
    image
}

/// The image's bytes, every block in address order (the gaps between VC-2 blocks are left out).
fn image_bytes(image: &CardImage, model: Model) -> Vec<u8> {
    model.blocks().iter().flat_map(|b| image.bytes_at(b.offset, b.len).expect("complete image").to_vec()).collect()
}

/// A name of the card's name length: D-50 codes on the VC-1, ASCII on the VC-2.
fn name_bytes(model: Model, text: &str) -> Vec<u8> {
    match model {
        Model::Vc1 => cs::d50_name_codes::<18>(text).to_vec(),
        Model::Vc2 => format!("{text:<12}").into_bytes()[..12].to_vec(),
    }
}

fn show_name(model: Model, bytes: &[u8]) -> String {
    match model {
        Model::Vc1 => cs::d50_name(bytes),
        Model::Vc2 => cs::vc2_name(bytes),
    }
}

/// The entries of the table that differ between two copies of `xt_ram`'s table range.
fn changed_entries(model: Model, before: &[u8], after: &[u8]) -> Vec<usize> {
    let len = ct::entry_len(model);
    (0..ct::entries(model)).filter(|&e| before[e * len..(e + 1) * len] != after[e * len..(e + 1) * len]).collect()
}

fn table(m: &Machine, model: Model) -> Vec<u8> {
    m.board.xt_ram[ct::table_range(model)].to_vec()
}

#[test]
fn verify_accepts_both_boot_snapshots() {
    for model in [Model::Vc1, Model::Vc2] {
        let Some(mut m) = boot(model) else { continue };
        assert!(ct::verify(&m, model), "{model:?}: the table does not match the factory patch files");
        let other = if model == Model::Vc1 { Model::Vc2 } else { Model::Vc1 };
        assert!(!ct::verify(&m, other), "{model:?}: the {other:?} check passed on the wrong card");
        // One changed byte anywhere in an entry fails the check.
        let at = ct::table_range(model).start + 70 * ct::entry_len(model) + ct::entry_len(model) - 3;
        m.board.xt_ram[at] ^= 0x01;
        assert!(!ct::verify(&m, model), "{model:?}: a changed entry passed the check");
        println!("{model:?}: table {:#x}..{:#x} matches the factory files", ct::table_range(model).start, ct::table_range(model).end);
    }
}

#[test]
fn every_sysex_patch_maps_to_its_entry() {
    for model in [Model::Vc1, Model::Vc2] {
        let Some(mut m) = boot(model) else { continue };
        let mut parser = SysexParser::default();
        for patch in 0..CARD_PATCHES {
            let before = table(&m, model);
            let name = name_bytes(model, &format!("TBL P{patch:02}"));
            midi(&mut m, &cs::dt1(model, model.name_address(patch), &name));
            run(&mut m, 0.1);
            let changed = changed_entries(model, &before, &table(&m, model));
            assert_eq!(changed, [ct::sysex_patch_entry(model, patch)], "{model:?}: stored patch {patch}");
            let back = request(&mut m, &mut parser, model, model.name_address(patch), model.name_len());
            assert_eq!(back.as_deref(), Some(&name[..]), "{model:?}: stored patch {patch} name read back");
        }
        println!("{model:?}: stored patches 0..{CARD_PATCHES} map to entries {}..{}", ct::sysex_patch_entry(model, 0), ct::sysex_patch_entry(model, CARD_PATCHES - 1) + 1);
    }
}

/// On the VC-1, `CC 32` (bank select LSB) then a program change selects a memory set, and `SysEx`
/// stored patches then address that set's entries.
#[test]
fn vc1_sysex_follows_the_memory_set() {
    let model = Model::Vc1;
    let Some(mut m) = boot(model) else { return };
    let mut parser = SysexParser::default();
    let original = request(&mut m, &mut parser, model, model.name_address(3), 18).expect("name");
    midi(&mut m, &[0xB0, 0x20, 1, 0xC0, 0]);
    run(&mut m, 1.0);
    assert_eq!(ct::selected(&m.board.xt_ram, model), Some(Selected { set: 1, patch: 0 }));
    let before = table(&m, model);
    let name = name_bytes(model, "SET TWO P03");
    midi(&mut m, &cs::dt1(model, model.name_address(3), &name));
    run(&mut m, 0.1);
    assert_eq!(changed_entries(model, &before, &table(&m, model)), [CARD_PATCHES + 3]);
    midi(&mut m, &[0xB0, 0x20, 0, 0xC0, 0]);
    run(&mut m, 1.0);
    assert_eq!(ct::selected(&m.board.xt_ram, model), Some(Selected { set: 0, patch: 0 }));
    let back = request(&mut m, &mut parser, model, model.name_address(3), 18).expect("name");
    assert_eq!(back, original, "set I-1's patch 3 is unchanged");
    println!("VC-1: CC 32 = 1 then PC 0 made SysEx stored patch 3 address entry {}", CARD_PATCHES + 3);
}

/// The stored patch a `DT1` changes, and the same bytes written straight into the table, read back
/// and play the same.
///
/// Five fresh machines per card. A takes the `DT1`s to stored patch 5; B gets the entry A ends with
/// through [`ct::write_entry`]. Their tables and `RQ1` readbacks must be equal. Then A and B select
/// and play the changed patch and must sound exactly the same. C plays the unchanged patch, to show
/// the change is heard. D selects the unchanged patch and is edited into the changed one with `DT1`s
/// to the temporary area, a route with no table write; E gets the same `DT1`s with the values it
/// already holds, a control for what such `DT1`s do by themselves.
///
/// On the VC-2, program changes reach only entries 0 to 63, and `SysEx` writes only entries 64 to
/// 127, so A and B play the `DT1`-made entry from entry 5, written there directly on both.
///
/// What the temporary-area route shows differs by card. On the VC-1, E plays exactly as C (such
/// `DT1`s change nothing by themselves) and D plays as B within -60 dB. On the VC-2, E already
/// differs from C from the first frame: a `DT1` to the temporary area changes the output even when
/// it writes the values already there, so D cannot be compared with B sample by sample, and only
/// D's temporary area is compared.
#[test]
fn direct_write_equals_dt1() {
    const PATCH: usize = 5;
    const SOURCE: usize = 20;
    const A: usize = 0;
    const B: usize = 1;
    const C: usize = 2;
    const D: usize = 3;
    const E: usize = 4;
    for model in [Model::Vc1, Model::Vc2] {
        let Some(mut ms) = (0..5).map(|_| boot(model)).collect::<Option<Vec<Machine>>>() else { continue };
        let mut ps: Vec<SysexParser> = (0..5).map(|_| SysexParser::default()).collect();
        let entry = ct::sysex_patch_entry(model, PATCH);
        let fresh = table(&ms[A], model);
        for m in &mut ms {
            enable_audio(m);
            // Patch 5 is loaded once before it changes, so a kept copy would show.
            midi(m, &[0xC0, PATCH as u8]);
            run(m, 0.5);
            midi(m, &[0xC0, PATCH as u8 + 1]);
            run(m, 0.5);
        }
        // The new patch: stored patch 20's blocks with a name of its own, read on every machine alike.
        let mut sources: Vec<CardImage> = ms.iter_mut().zip(&mut ps).map(|(m, p)| stored_image(m, p, model, SOURCE)).collect();
        let source = sources.swap_remove(A);
        let name = name_bytes(model, "DIRECT WRITE");
        let name_offset = model.name_address(0) as usize - stored_address(model, 0, 0) as usize;
        let new_blocks: Vec<(usize, Vec<u8>)> = model
            .blocks()
            .iter()
            .map(|block| {
                let mut data = source.bytes_at(block.offset, block.len).expect("source block").to_vec();
                for (i, &code) in name.iter().enumerate() {
                    if let Some(slot) = (name_offset + i).checked_sub(block.offset).and_then(|k| data.get_mut(k)) {
                        *slot = code;
                    }
                }
                (block.offset, data)
            })
            .collect();
        for (offset, data) in &new_blocks {
            midi(&mut ms[A], &cs::dt1(model, stored_address(model, PATCH, *offset), data));
        }
        for m in &mut ms {
            run(m, 0.5);
        }
        assert_eq!(changed_entries(model, &fresh, &table(&ms[A], model)), [entry], "{model:?}: the DT1s changed one entry");
        let bytes = ct::entry(&ms[A].board.xt_ram, model, entry).expect("entry").to_vec();
        assert!(ct::write_entry(&mut ms[B].board.xt_ram, model, entry, &bytes));
        assert!(table(&ms[A], model) == table(&ms[B], model), "{model:?}: tables differ after the direct write");
        let reads: Vec<CardImage> = ms.iter_mut().zip(&mut ps).map(|(m, p)| stored_image(m, p, model, PATCH)).collect();
        assert_eq!(image_bytes(&reads[A], model), image_bytes(&reads[B], model), "{model:?}: stored patch read back differs");
        assert_eq!(reads[A].bytes_at(name_offset, name.len()), Some(&name[..]));
        let same_blocks: Vec<(usize, Vec<u8>)> =
            model.blocks().iter().map(|b| (b.offset, reads[E].bytes_at(b.offset, b.len).expect("unchanged block").to_vec())).collect();

        let play = match model {
            Model::Vc1 => entry,
            Model::Vc2 => {
                for m in &mut ms[A..=B] {
                    assert!(ct::write_entry(&mut m.board.xt_ram, model, PATCH, &bytes));
                }
                PATCH
            }
        };
        let mut takes = Vec::new();
        for (k, (m, p)) in ms.iter_mut().zip(&mut ps).enumerate() {
            if model == Model::Vc1 {
                midi(m, &[0xB0, 0x20, 0]);
            }
            midi(m, &[0xC0, play as u8]);
            run(m, 1.0);
            let edit = match k {
                D => &new_blocks[..],
                E => &same_blocks[..],
                _ => &[],
            };
            for (offset, data) in edit {
                midi(m, &cs::dt1(model, model.address_of(*offset), data));
            }
            run(m, 0.5);
            let temp = image_bytes(&temp_image(m, p, model), model);
            run(m, 0.2);
            midi(m, &[0x90, 60, 100]);
            let mut audio = run_audio(m, 1.0);
            midi(m, &[0x80, 60, 0]);
            audio.extend(run_audio(m, 0.2));
            takes.push((temp, audio));
        }
        let temp = |k: usize| &takes[k].0;
        let audio = |k: usize| &takes[k].1[..];
        let first_diff = |x: usize, y: usize| audio(x).iter().zip(audio(y)).position(|(s, t)| s != t);
        let rms_diff = |x: usize, y: usize| rms(&audio(x).iter().zip(audio(y)).map(|(s, t)| [s[0] - t[0], s[1] - t[1]]).collect::<Vec<_>>());

        assert_eq!(temp(A), temp(B), "{model:?}: temporary areas differ");
        assert_eq!(temp(A), &image_bytes(&reads[A], model), "{model:?}: the selected patch is not the written one");
        let loud = audio(A).iter().filter(|s| s[0] != 0 || s[1] != 0).count();
        assert!(loud > 0, "{model:?}: the note made no sound");
        assert!(takes.iter().all(|t| t.1.len() == audio(A).len()), "{model:?}: audio lengths differ");
        assert_eq!(first_diff(A, B), None, "{model:?}: audio of A and B differs");
        assert_ne!(temp(A), temp(C), "{model:?}: the unchanged patch has the same temporary area");
        assert_ne!(first_diff(A, C), None, "{model:?}: the unchanged patch sounds the same");
        assert_eq!(temp(D), temp(B), "{model:?}: the patch edited with DT1s has another temporary area");
        assert_eq!(temp(E), temp(C), "{model:?}: DT1s of the values already there changed the temporary area");
        println!(
            "{model:?}: A and B equal over {} frames ({loud} not silent); rms B {:.0}, D-B {:.0}, C-B {:.0}, E-C {:.0}; E vs C first diff {:?}",
            audio(A).len(),
            rms(audio(B)),
            rms_diff(D, B),
            rms_diff(C, B),
            rms_diff(E, C),
            first_diff(E, C)
        );
        match model {
            Model::Vc1 => {
                assert_eq!(first_diff(E, C), None, "VC-1: DT1s of unchanged values changed the sound");
                assert!(rms_diff(D, B) < rms(audio(B)) / 1000.0, "VC-1: the DT1-edited patch sounds unlike the direct write");
            }
            Model::Vc2 => {
                // Pinned so the narrower claim in the module docs stays true: if this starts to fail,
                // D can be compared with B and the docs widened.
                assert_ne!(first_diff(E, C), None, "VC-2: DT1s of unchanged values no longer change the sound");
            }
        }
    }
}

/// Root mean square of a stereo take, both channels.
fn rms(take: &[[i32; 2]]) -> f64 {
    let sum: f64 = take.iter().map(|s| f64::from(s[0]).powi(2) + f64::from(s[1]).powi(2)).sum();
    (sum / (2 * take.len().max(1)) as f64).sqrt()
}

#[test]
fn edit_buffer_and_selection_are_found() {
    for model in [Model::Vc1, Model::Vc2] {
        let Some(mut m) = boot(model) else { continue };
        let mut parser = SysexParser::default();
        midi(&mut m, &[0xC0, 7]);
        run(&mut m, 1.0);
        let name = name_bytes(model, "EDIT BUFFER");
        let name_offset = model.name_address(0) as usize - stored_address(model, 0, 0) as usize;
        midi(&mut m, &cs::dt1(model, model.address_of(name_offset), &name));
        run(&mut m, 0.3);
        let image = temp_image(&mut m, &mut parser, model);
        assert_eq!(image.bytes_at(name_offset, name.len()), Some(&name[..]));
        match ct::edit_buffer_sysex(&m.board.xt_ram, model) {
            Some(bytes) => {
                assert_eq!(bytes.len(), model.image_len());
                let mut from_ram = CardImage::new(model);
                from_ram.apply(&Dt1 { model, addr: model.address_of(0), data: bytes });
                assert_eq!(image_bytes(&from_ram, model), image_bytes(&image, model), "{model:?}: edit buffer in RAM");
                println!("{model:?}: edit buffer found in RAM ({} named {:?})", model.image_len(), show_name(model, &name));
            }
            None => println!("{model:?}: edit buffer not in RAM: the worker's CardImage is used"),
        }
        match ct::selected(&m.board.xt_ram, model) {
            Some(s) => {
                assert_eq!(s, Selected { set: 0, patch: 7 }, "{model:?}: selected patch");
                println!("{model:?}: selected patch found in RAM: set {} patch {}", s.set, s.patch);
            }
            None => println!("{model:?}: selected patch not in RAM: the last program change is used"),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The engine's light card read (`StateRequester::request_card`)
// ---------------------------------------------------------------------------------------------

use std::time::{Duration, Instant};

use vxt_engine::{AudioPort, CardMode, Config, Engine, EngineHandle, Status};

/// Frames per second the engine delivers.
const RATE: usize = 44_100;

/// A cache folder of one test's own, holding copies of a card's snapshot and its code cache, so an
/// engine writes nothing into the shared cache. The folder has a fixed name per test, cleared before
/// the copy (a run that was killed leaves one behind) and removed when this drops.
struct PrivateCache {
    zip: PathBuf,
    dir: PathBuf,
}

impl PrivateCache {
    /// The copy for `test` and `card`, or `None` (with a skip note) without the variables or the
    /// card's snapshot.
    fn new(test: &str, card: CardMode) -> Option<Self> {
        let env = env()?;
        let zip = PathBuf::from(std::env::var_os("VSYNTH_XT_ZIP")?);
        let snapshot = cache::snapshot_path_for(&env.cache, &env.hash, card);
        if !snapshot.is_file() {
            eprintln!("skipped: no {card:?} boot snapshot in {}", env.cache.display());
            return None;
        }
        let dir = env.cache.with_file_name(format!("card-read-cache-{test}-{}", card_tag(card)));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("private cache folder");
        // The card's snapshot, and the JIT's code cache and learned keys for it, so the engine does
        // not compile during the run; the V-Synth snapshot is only needed to boot, which a copy never does.
        let tag = format!("-{}-", card_tag(card));
        for file in std::fs::read_dir(&env.cache).expect("read the cache").flatten() {
            let name = file.file_name().to_string_lossy().into_owned();
            if name.starts_with(&env.hash) && name.contains(&tag) && !name.ends_with(".lock") {
                std::fs::copy(file.path(), dir.join(&name)).expect("copy a cache file");
            }
        }
        Some(Self { zip, dir })
    }
}

impl Drop for PrivateCache {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// The card's tag in cache file names.
const fn card_tag(card: CardMode) -> &'static str {
    match card {
        CardMode::Vc1 => "vc1",
        CardMode::Vc2 => "vc2",
        CardMode::VSynth => "vsynth",
    }
}

/// Start an engine of `card` on the private cache, with `restore` as its saved state, and wait for it.
fn start_card(cache: &PrivateCache, card: CardMode, restore: Option<Vec<u8>>) -> (EngineHandle, AudioPort) {
    let config = Config { card, restore, ..Config::new(&cache.zip, &cache.dir) };
    let mut engine = Engine::start(config).expect("spawn");
    let status = engine.wait_ready(Duration::from_mins(15));
    assert!(matches!(status, Status::Ready { from_cache: true, .. }), "expected Ready from the cache, got {status:?}");
    let audio = engine.take_audio().expect("audio port");
    let gate = Instant::now();
    while !audio.is_ready() && gate.elapsed() < Duration::from_mins(1) {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(audio.is_ready(), "audio port never became ready");
    (engine, audio)
}

/// Pull audio at the real-time rate for `wall`, as a host does, calling `each` after every block.
fn play_paced(audio: &mut AudioPort, wall: Duration, mut each: impl FnMut(&mut AudioPort, Duration)) {
    let start = Instant::now();
    let mut block = [[0.0f32; 2]; 512];
    let mut pulled = 0u64;
    while start.elapsed() < wall {
        let _ = audio.pop_frames(&mut block);
        pulled += block.len() as u64;
        each(audio, start.elapsed());
        let due = Duration::from_secs_f64(pulled as f64 / RATE as f64);
        if let Some(wait) = due.checked_sub(start.elapsed()) {
            std::thread::sleep(wait);
        }
    }
}

/// A `DT1` that renames stored patch `patch` of the VC-2, which rewrites its table entry in place.
fn rename_stored(engine: &EngineHandle, patch: usize, text: &str) {
    rename_stored_on(engine, Model::Vc2, patch, text);
}

/// A `DT1` that renames stored patch `patch` of `model`'s card.
fn rename_stored_on(engine: &EngineHandle, model: Model, patch: usize, text: &str) {
    assert!(engine.send_midi_raw(cs::dt1(model, model.name_address(patch), &name_bytes(model, text))));
}

/// A `DT1` to a stored patch shows up in a light read within 3 s, as exactly that entry; a read with
/// nothing changed lists no entry, and the VC-2 has no edit buffer or selection to read.
#[test]
fn card_read_sees_a_dt1_change() {
    let Some(cache) = PrivateCache::new("sees-a-dt1-change", CardMode::Vc2) else { return };
    let (engine, mut audio) = start_card(&cache, CardMode::Vc2, None);
    let requester = engine.state_requester();
    // The card reads only once its disks have been quiet for a while.
    play_paced(&mut audio, Duration::from_secs(4), |_, _| {});
    let read = requester.request_card(Duration::from_secs(5)).expect("a read").expect("a VC-2 card read");
    println!("unchanged card: {} entries listed, copy {:?}", read.work.entries.len(), read.copy);
    assert_eq!(read.work.model, Model::Vc2);
    assert!(read.work.entries.is_empty(), "a card nobody changed lists no entry");
    assert!(read.work.edit_buffer.is_none() && read.work.selected.is_none() && !read.work.pinned);

    let patch = 9;
    rename_stored(&engine, patch, "LIGHT READ");
    let want = ct::sysex_patch_entry(Model::Vc2, patch) as u16;
    let started = Instant::now();
    let mut seen = None;
    play_paced(&mut audio, Duration::from_secs(3), |_, _| {
        if seen.is_none() {
            let read = requester.request_card(Duration::from_secs(2)).ok().flatten();
            if let Some(read) = read.filter(|r| !r.work.entries.is_empty()) {
                seen = Some((read, started.elapsed()));
            }
        }
    });
    let (read, after) = seen.expect("the changed entry never showed in a read within 3 s");
    println!("DT1 to stored patch {patch} read after {after:?}, copy {:?}", read.copy);
    assert_eq!(read.work.entries.iter().map(|(i, _)| *i).collect::<Vec<_>>(), [want]);
    assert_eq!(read.work.entries[0].1.len(), ct::entry_len(Model::Vc2));
}

/// A read after a restored state still works, and lists the user's changes since the boot snapshot,
/// which stays the base: the restored table holds them, and the check of the table against the disk
/// files ran on the boot snapshot.
#[test]
fn card_read_after_a_restored_delta_still_works() {
    let Some(cache) = PrivateCache::new("restored-delta", CardMode::Vc2) else { return };
    let (engine, mut audio) = start_card(&cache, CardMode::Vc2, None);
    let patch = 21;
    rename_stored(&engine, patch, "RESTORED");
    play_paced(&mut audio, Duration::from_secs(2), |_, _| {});
    let delta = engine.request_state(Duration::from_secs(30)).expect("a delta");
    drop(audio);
    drop(engine);

    let (engine, mut audio) = start_card(&cache, CardMode::Vc2, Some(delta));
    assert_eq!(engine.restore_report(), vxt_engine::RestoreReport::Restored);
    play_paced(&mut audio, Duration::from_secs(4), |_, _| {});
    let requester = engine.state_requester();
    let mut read = requester.request_card(Duration::from_secs(5));
    for _ in 0..20 {
        if read != Err(vxt_engine::StateError::Busy) {
            break;
        }
        play_paced(&mut audio, Duration::from_millis(500), |_, _| {});
        read = requester.request_card(Duration::from_secs(5));
    }
    let read = read.expect("a read").expect("a card read after a restore");
    let want = ct::sysex_patch_entry(Model::Vc2, patch) as u16;
    assert_eq!(read.work.entries.iter().map(|(i, _)| *i).collect::<Vec<_>>(), [want]);
}

/// Underrun frames over 20 s of notes at the real-time rate, with and without a light card read every
/// 200 ms from a thread of its own (the main thread only pulls audio, as a host does, so a read that
/// held the engine up would show as underruns). Returns them with the reads' copy times and the
/// number of reads that were answered `Busy`.
fn underruns_over_play(reads: bool) -> Option<(u64, Vec<Duration>, usize)> {
    let cache = PrivateCache::new(if reads { "underrun-with" } else { "underrun-without" }, CardMode::Vc2)?;
    let (engine, mut audio) = start_card(&cache, CardMode::Vc2, None);
    let requester = engine.state_requester();
    // The first seconds include the JIT compiling the notes' code paths.
    play_paced(&mut audio, Duration::from_secs(8), |audio, at| {
        if at.as_millis() % 500 < 12 {
            audio.send_midi(audio.consumed(), &[0x90, 48 + (at.as_secs() % 12) as u8, 100]);
        }
    });
    let before = engine.stats().underrun_frames;
    let done = std::sync::atomic::AtomicBool::new(false);
    let (copies, busy) = std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let (mut copies, mut busy) = (Vec::new(), 0);
            while reads && !done.load(std::sync::atomic::Ordering::Relaxed) {
                match requester.request_card(Duration::from_secs(2)) {
                    Ok(Some(read)) => copies.push(read.copy),
                    Err(vxt_engine::StateError::Busy) => busy += 1,
                    other => println!("read: {other:?}"),
                }
                std::thread::sleep(Duration::from_millis(200));
            }
            (copies, busy)
        });
        let mut next_note = Duration::ZERO;
        let mut note = 0u8;
        play_paced(&mut audio, Duration::from_secs(20), |audio, at| {
            if at >= next_note {
                audio.send_midi(audio.consumed(), &[0x80, 48 + note % 12, 0x40]);
                note = (note + 1) % 12;
                audio.send_midi(audio.consumed(), &[0x90, 48 + note % 12, 100]);
                next_note = at + Duration::from_millis(500);
            }
        });
        done.store(true, std::sync::atomic::Ordering::Relaxed);
        reader.join().expect("reader thread")
    });
    Some((engine.stats().underrun_frames - before, copies, busy))
}

/// The light read must not make the host run short of audio: the run with a read every 200 ms has no
/// more underrun frames than the run without reads (both are wall-clock runs; both are printed).
#[test]
fn card_read_does_not_underrun() {
    let Some((without, ..)) = underruns_over_play(false) else { return };
    let Some((with, copies, busy)) = underruns_over_play(true) else { return };
    let worst = copies.iter().max().copied().unwrap_or_default();
    let mean = copies.iter().sum::<Duration>() / u32::try_from(copies.len().max(1)).unwrap_or(1);
    println!("underrun frames without reads {without}, with {} reads {with} ({busy} answered Busy); copy mean {mean:?}, worst {worst:?}", copies.len());
    assert!(!copies.is_empty(), "no read was answered: {busy} Busy");
    assert!(with <= without, "reads added underruns: {with} against {without}");
}

// ---------------------------------------------------------------------------------------------
// The `RestoreCard` flow
// ---------------------------------------------------------------------------------------------

use vxt_engine::disk::DiskError;
use vxt_engine::flow::{CardRestore, FlowReply, FlowRequest, FlowResult};
use vxt_engine::{CardRead, CardWork};

/// A light card read, asked again while the engine answers `Busy` (a flow, or disks not yet quiet).
fn read_card(engine: &EngineHandle, audio: &mut AudioPort) -> CardRead {
    let requester = engine.state_requester();
    for _ in 0..40 {
        match requester.request_card(Duration::from_secs(5)) {
            Err(vxt_engine::StateError::Busy) => play_paced(audio, Duration::from_millis(500), |_, _| {}),
            other => return other.expect("a read").expect("a verified card"),
        }
    }
    panic!("the card read stayed busy");
}

/// Run `request` as a flow and return its result, pulling audio as a host does meanwhile.
fn run_flow(engine: &EngineHandle, audio: &mut AudioPort, request: FlowRequest) -> FlowResult {
    assert!(engine.run_flow(request));
    let started = Instant::now();
    while started.elapsed() < Duration::from_secs(120) {
        play_paced(audio, Duration::from_millis(500), |_, _| {});
        if let Some(result) = engine.take_flow_result() {
            return result;
        }
    }
    panic!("the flow did not end");
}

/// The card's temporary area as the engine reads it back with [`cs::dump_requests`]: a linear image
/// of [`Model::image_len`] bytes, the bytes between blocks left zero.
fn temp_area(engine: &EngineHandle, audio: &mut AudioPort, model: Model) -> Vec<u8> {
    assert!(engine.request_card_dump());
    play_paced(audio, Duration::from_secs(3), |_, _| {});
    let image = engine.card_image(0).expect("a card image");
    assert!(image.is_complete(), "{model:?}: the temporary area did not come back whole");
    let mut bytes = vec![0; model.image_len()];
    for b in model.blocks() {
        bytes[b.offset..b.offset + b.len].copy_from_slice(image.bytes_at(b.offset, b.len).expect("block"));
    }
    bytes
}

/// The names of stored patches `patches`, read with an `RQ1` each.
fn names_of(engine: &EngineHandle, audio: &mut AudioPort, model: Model, patches: &[usize]) -> Vec<String> {
    for &p in patches {
        assert!(engine.send_midi_raw(cs::rq1(model, model.name_address(p), model.name_len() as u32)));
    }
    play_paced(audio, Duration::from_secs(2), |_, _| {});
    let names = engine.card_patch_names(0).expect("patch names");
    patches.iter().map(|&p| names.name(p).expect("a name").to_owned()).collect()
}

/// Three stored patches, the edit buffer and the selection of a card, saved from one engine and put
/// back into a fresh one by `RestoreCard`: the table entries, the three names and the temporary area
/// read back equal, and a new light read holds the record. The selected patch (3) is one of the
/// rewritten entries, so its edit buffer is loaded from the rewritten entry before the saved edit
/// buffer goes over it.
///
/// The VC-2's light read has no edit buffer, so the record is given the first engine's temporary
/// area, read back by `RQ1`, as the plugin does from its own `SysEx` image; the VC-2 has no selection
/// MIDI can restore, so it reports none.
#[test]
fn restore_card_round_trip() {
    const PATCHES: [usize; 3] = [3, 9, 17];
    for (model, card) in [(Model::Vc1, CardMode::Vc1), (Model::Vc2, CardMode::Vc2)] {
        let Some(cache) = PrivateCache::new("restore-round-trip", card) else { continue };
        let (engine, mut audio) = start_card(&cache, card, None);
        play_paced(&mut audio, Duration::from_secs(4), |_, _| {});
        for p in PATCHES {
            rename_stored_on(&engine, model, p, &format!("RESTORE {p}"));
        }
        assert!(engine.send_midi_raw(vec![0xC0, 3]));
        let name_offset = model.name_address(0) as usize - stored_address(model, 0, 0) as usize;
        assert!(engine.send_midi_raw(cs::dt1(model, model.address_of(name_offset), &name_bytes(model, "EDIT BUF"))));
        play_paced(&mut audio, Duration::from_secs(4), |_, _| {});

        let mut saved = read_card(&engine, &mut audio).work;
        let temp = temp_area(&engine, &mut audio, model);
        match model {
            Model::Vc1 => {
                assert_eq!(saved.selected, Some(Selected { set: 0, patch: 3 }));
                assert_eq!(saved.edit_buffer.as_deref(), Some(&temp[..]), "the RAM edit buffer is the card's temporary area");
            }
            Model::Vc2 => {
                assert_eq!((saved.selected, &saved.edit_buffer), (None, &None));
                saved.edit_buffer = Some(temp.clone());
            }
        }
        let want: Vec<u16> = PATCHES.iter().map(|&p| ct::sysex_patch_entry(model, p) as u16).collect();
        assert_eq!(saved.entries.iter().map(|(i, _)| *i).collect::<Vec<_>>(), want);
        let names = names_of(&engine, &mut audio, model, &PATCHES);
        assert!(names.iter().all(|n| n.starts_with("RESTORE")), "{model:?}: names {names:?}");
        drop(audio);
        drop(engine);

        let (engine, mut audio) = start_card(&cache, card, None);
        let result = run_flow(&engine, &mut audio, FlowRequest::RestoreCard(Box::new(saved.clone())));
        let want = CardRestore { entries: 3, selected: model == Model::Vc1, edit_buffer: true };
        assert_eq!(result, Ok(FlowReply::CardRestored(want)), "{model:?}");
        play_paced(&mut audio, Duration::from_secs(3), |_, _| {});
        // The worker read the names again after the flow, with no request of the test's.
        let again = engine.card_patch_names(0).expect("patch names");
        assert_eq!(PATCHES.iter().map(|&p| again.name(p).expect("a name").to_owned()).collect::<Vec<_>>(), names, "{model:?}: names after the flow");
        assert_eq!(names_of(&engine, &mut audio, model, &PATCHES), names, "{model:?}: RQ1 names");
        assert_eq!(temp_area(&engine, &mut audio, model), temp, "{model:?}: temporary area");
        let mut after = read_card(&engine, &mut audio).work;
        if model == Model::Vc2 {
            after.edit_buffer = Some(temp);
        }
        assert!(after.holds(&saved), "{model:?}: a new read does not hold the record");
        assert_eq!(after.entries.len(), 3);
        assert_eq!(after.selected, saved.selected);
        println!("{model:?}: restored {want:?}");
    }
}

/// A record of the other card is refused, and so is one with an entry past the table, with nothing
/// written: a light read lists no entry afterwards.
#[test]
fn restore_card_refused_on_other_card() {
    for (model, card, other) in [(Model::Vc1, CardMode::Vc1, Model::Vc2), (Model::Vc2, CardMode::Vc2, Model::Vc1)] {
        let Some(cache) = PrivateCache::new("restore-refused", card) else { continue };
        let (engine, mut audio) = start_card(&cache, card, None);
        play_paced(&mut audio, Duration::from_secs(4), |_, _| {});
        let record = |model: Model, index: u16| CardWork {
            model,
            selected: (model == Model::Vc1).then_some(Selected { set: 0, patch: 3 }),
            edit_buffer: Some(vec![1; model.image_len()]),
            entries: vec![(3, vec![9; ct::entry_len(model)]), (index, vec![9; ct::entry_len(model)])],
            pinned: false,
        };
        // Both entries are inside the other card's table; the second is past this card's.
        let wrong = run_flow(&engine, &mut audio, FlowRequest::RestoreCard(Box::new(record(other, 100))));
        assert_eq!(wrong, Err(DiskError::NotThisCard), "{model:?}");
        let past = ct::entries(model) as u16;
        let bad = run_flow(&engine, &mut audio, FlowRequest::RestoreCard(Box::new(record(model, past))));
        assert!(matches!(bad, Err(DiskError::BadCardRecord(_))), "{model:?}: {bad:?}");
        if model == Model::Vc2 {
            let mut selecting = record(model, 100);
            selecting.selected = Some(Selected { set: 0, patch: 3 });
            let refused = run_flow(&engine, &mut audio, FlowRequest::RestoreCard(Box::new(selecting)));
            assert!(matches!(refused, Err(DiskError::BadCardRecord(_))), "VC-2 record with a selection: {refused:?}");
        }
        let read = read_card(&engine, &mut audio).work;
        assert!(read.entries.is_empty(), "{model:?}: a refused record changed the table");
        println!("{model:?}: refused the {other:?} record and an entry past the table");
    }
}
