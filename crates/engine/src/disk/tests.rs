//! Disk operations on synthetic FAT16 images laid out like the XT's internal disk, with synthetic
//! patch bodies and audio files.

use super::*;
use crate::patch_waves::tests::{body, layout};
use crate::wavefile::tests::{aiff16, wav16};

const SECTOR: usize = 512;
const PART_LBA: usize = 32;
const ROOT_ENTRIES: usize = 512;
const PRJ: &str = INTERNAL_PROJECT;

/// A FAT16 image of `total` bytes with 2 KB clusters behind an MBR at sector 32 (the XT disk's
/// layout), holding an empty `INTERNAL.PRJ` with `WAVE` and `PATCH`.
fn blank_disk(total: usize) -> Vec<u8> {
    let spc = 4;
    let mut img = vec![0u8; total];
    let sectors = total / SECTOR - PART_LBA;
    let root_sectors = ROOT_ENTRIES * 32 / SECTOR;
    let estimate = (sectors - 1 - root_sectors) / spc;
    let spf = ((estimate + 2) * 2).div_ceil(SECTOR);
    let b = PART_LBA * SECTOR;
    let boot = &mut img[b..b + SECTOR];
    boot[..3].copy_from_slice(&[0xEB, 0x3C, 0x90]);
    boot[3..11].copy_from_slice(b"MSWIN4.1");
    boot[11..13].copy_from_slice(&(SECTOR as u16).to_le_bytes());
    boot[13] = spc as u8;
    boot[14..16].copy_from_slice(&1u16.to_le_bytes());
    boot[16] = 2;
    boot[17..19].copy_from_slice(&(ROOT_ENTRIES as u16).to_le_bytes());
    boot[19..21].copy_from_slice(&(sectors as u16).to_le_bytes());
    boot[21] = 0xF8;
    boot[22..24].copy_from_slice(&(spf as u16).to_le_bytes());
    boot[28..32].copy_from_slice(&(PART_LBA as u32).to_le_bytes());
    boot[38] = 0x29;
    boot[54..62].copy_from_slice(b"FAT16   ");
    boot[510..512].copy_from_slice(&[0x55, 0xAA]);
    for copy in 0..2 {
        let f = b + (1 + copy * spf) * SECTOR;
        img[f..f + 4].copy_from_slice(&[0xF8, 0xFF, 0xFF, 0xFF]);
    }
    img[446 + 4] = 0x04;
    img[446 + 8..446 + 12].copy_from_slice(&(PART_LBA as u32).to_le_bytes());
    img[446 + 12..446 + 16].copy_from_slice(&(sectors as u32).to_le_bytes());
    img[510..512].copy_from_slice(&[0x55, 0xAA]);
    let mut vol = Volume::open(&mut img).expect("formatted");
    for dir in [PRJ.to_owned(), wave_dir(PRJ), patch_dir(PRJ)] {
        vol.create_dir(&dir).expect("mkdir");
    }
    img
}

/// A 9 MB disk with three preset links (1–3), one user WAV (225), and a settings file.
fn stock_disk() -> Vec<u8> {
    let mut img = blank_disk(9 << 20);
    let mut vol = Volume::open(&mut img).expect("formatted");
    for (n, name) in [(1, "SMP-Alpha"), (2, "SMP-Beta"), (3, "SMP-Gamma")] {
        vol.write(&format!("{PRJ}/WAVE/{n:03} {name}.w00"), &[n as u8; 36]).expect("link");
    }
    vol.write(&format!("{PRJ}/WAVE/225 Old Pad.wav"), &wav16(1, 44_100, &[1, 2, 3])).expect("wav");
    vol.write(&format!("{PRJ}/V-Synth System.s00"), b"system").expect("s00");
    img
}

fn file(name: &str, bytes: Vec<u8>) -> AudioFile {
    AudioFile { name: name.to_owned(), bytes }
}

fn read(img: &mut [u8], path: &str) -> Vec<u8> {
    Volume::open(img).expect("volume").read(path).expect("file")
}

fn names(img: &mut [u8], dir: &str) -> Vec<String> {
    let mut n: Vec<String> = Volume::open(img).expect("volume").list(dir).expect("dir").into_iter().map(|e| e.name).collect();
    n.sort();
    n
}

#[test]
fn wave_and_patch_names_follow_the_os_pattern() {
    assert_eq!(parse_wave_name("001 SMP-Alpha.w00"), Some((1, "SMP-Alpha".into(), true)));
    assert_eq!(parse_wave_name("228 MySaw.WAV"), Some((228, "MySaw".into(), false)));
    assert_eq!(parse_wave_name("Kick.wav"), None);
    assert_eq!(parse_wave_name("000 Zero.wav"), None);
    assert_eq!(parse_wave_name("226 Pad.aif"), None);
    assert_eq!(sample_name("226 Pad.wav"), "Pad");
    assert_eq!(sample_name("My Very Long Kick Drum.aiff"), "My Very Long");
    assert_eq!(sample_name("a/b:c?.wav"), "a_b_c_");
    assert_eq!(sample_name("Ünïcode.wav"), "_n_code");
    assert_eq!(sample_name(".wav"), "Sample");
    assert_eq!(patch_file_name(511, " Lead Pad 5"), "512  Lead Pad 5.p00");
    assert_eq!(patch_file_name(0, "My 'B' Tone"), "001 My 'B' Tone.p00");
    assert_eq!(patch_file_name(4, "AC/DC"), "005 AC_DC.p00");
}

#[test]
fn info_lists_user_waves_links_and_space() {
    let mut img = stock_disk();
    let vol = Volume::open(&mut img).expect("volume");
    let info = disk_info(&vol, PRJ).expect("info");
    assert_eq!(info.links, [1, 2, 3]);
    assert_eq!(info.cluster_bytes, 2048);
    assert_eq!(info.free_bytes, vol.free_bytes());
    assert_eq!(info.user_waves.len(), 1);
    assert_eq!((info.user_waves[0].number, info.user_waves[0].name.as_str()), (225, "Old Pad"));
}

#[test]
fn next_free_numbers_skip_the_disk_and_sample_ram() {
    let mut img = stock_disk();
    let mut vol = Volume::open(&mut img).expect("volume");
    let wav = wav16(2, 48_000, &[5, -5, 6, -6]);
    let aiff = aiff16(1, 44_100, &[7, 8, 9], None);
    let files = [file("Kick.wav", wav.clone()), file("Snare.aif", aiff), file("227 Hat.wav", wav.clone())];
    let staged = stage_waves(&mut vol, PRJ, &files, &WaveNumbers::NextFree, &BTreeSet::from([226])).expect("staged");
    let got: Vec<(u16, &str)> = staged.iter().map(|s| (s.number, s.file_name.as_str())).collect();
    assert_eq!(got, [(227, "227 Kick.wav"), (228, "228 Snare.wav"), (229, "229 Hat.wav")]);
    assert_eq!(read(&mut img, &format!("{PRJ}/WAVE/227 Kick.wav")), wav, "an OS-ready WAV is copied as it is");
    let snare = read(&mut img, &format!("{PRJ}/WAVE/228 Snare.wav"));
    assert_eq!(snare, wav16(1, 44_100, &[7, 8, 9]), "an AIFF becomes a plain WAV");
}

#[test]
fn kept_numbers_replace_links_and_waves_of_the_same_number() {
    let mut img = stock_disk();
    let mut vol = Volume::open(&mut img).expect("volume");
    let files = [file("002 Song.wav", wav16(1, 44_100, &[1])), file("225 New Pad.wav", wav16(1, 44_100, &[2]))];
    stage_waves(&mut vol, PRJ, &files, &WaveNumbers::Keep(vec![2, 225]), &BTreeSet::new()).expect("staged");
    assert_eq!(
        names(&mut img, &wave_dir(PRJ)),
        ["001 SMP-Alpha.w00", "002 Song.wav", "003 SMP-Gamma.w00", "225 New Pad.wav"]
    );
    let mut vol = Volume::open(&mut img).expect("volume");
    let bad = stage_waves(&mut vol, PRJ, &files, &WaveNumbers::Keep(vec![1000, 5]), &BTreeSet::new());
    assert!(matches!(bad, Err(DiskError::BadNumber(_))));
    let bad = stage_waves(&mut vol, PRJ, &files, &WaveNumbers::Keep(vec![5, 5]), &BTreeSet::new());
    assert!(matches!(bad, Err(DiskError::BadNumber(_))));
    let bad = stage_waves(&mut vol, PRJ, &files, &WaveNumbers::Keep(vec![5]), &BTreeSet::new());
    assert!(matches!(bad, Err(DiskError::BadNumber(_))));
}

#[test]
fn a_full_disk_refuses_the_whole_batch_and_changes_nothing() {
    let mut img = stock_disk();
    let before = img.clone();
    let mut vol = Volume::open(&mut img).expect("volume");
    let free = vol.free_bytes() as usize;
    let small = file("Small.wav", wav16(1, 44_100, &[1; 100]));
    let big = file("Big.wav", wav16(1, 44_100, &vec![3; free / 2]));
    let err = stage_waves(&mut vol, PRJ, &[small, big], &WaveNumbers::NextFree, &BTreeSet::new()).unwrap_err();
    let DiskError::NoSpace { needed, free: reported, disk: Backing::InternalNand } = err else { panic!("expected NoSpace, got {err:?}") };
    assert!(needed > reported && reported == free as u64);
    assert!(err.to_string().contains("not enough space"), "{err}");
    assert_unchanged(&img, &before);
}

#[test]
fn an_unreadable_file_refuses_the_whole_batch_and_changes_nothing() {
    let mut img = stock_disk();
    let before = img.clone();
    let mut vol = Volume::open(&mut img).expect("volume");
    let good = file("Good.wav", wav16(1, 44_100, &[1, 2]));
    let cases = [
        file("Notes.txt", b"hello".to_vec()),
        file("Surround.wav", crate::wavefile::tests::wav_with(&crate::wavefile::tests::fmt(1, 6, 44_100, 16), &[], &[0; 24])),
        file("Empty.wav", wav16(1, 44_100, &[])),
        file("Mp3.wav", crate::wavefile::tests::wav_with(&crate::wavefile::tests::fmt(0x55, 2, 44_100, 16), &[], &[0; 8])),
    ];
    for bad in cases {
        let name = bad.name.clone();
        let err = stage_waves(&mut vol, PRJ, &[good.clone(), bad], &WaveNumbers::NextFree, &BTreeSet::new()).unwrap_err();
        assert!(matches!(&err, DiskError::Audio { file, .. } if *file == name), "{err:?}");
        assert!(err.to_string().starts_with(&name), "{err}");
    }
    assert_unchanged(&img, &before);
}

#[test]
fn a_batch_that_could_never_fit_sample_ram_is_refused_before_it_is_decoded() {
    let mut img = stock_disk();
    let before = img.clone();
    let mut vol = Volume::open(&mut img).expect("volume");
    // Three 8 kHz voice memos: 0.9 MB files, 9.9 MB each at 44.1 kHz; together more than sample RAM.
    let memo = crate::wavefile::tests::wav_with(&crate::wavefile::tests::fmt(1, 1, 8_000, 8), &[], &vec![0x80; 900_000]);
    let files: Vec<AudioFile> = (1..=3).map(|i| file(&format!("Memo {i}.wav"), memo.clone())).collect();
    let err = stage_waves(&mut vol, PRJ, &files, &WaveNumbers::NextFree, &BTreeSet::new()).unwrap_err();
    assert_eq!(err, DiskError::NoSampleMemory { needed: 3 * (9_922_500 + SAMPLE_OVERHEAD_BYTES), free: SAMPLE_MEMORY_BYTES });
    // One that is too long on its own names the file.
    let long = crate::wavefile::tests::wav_with(&crate::wavefile::tests::fmt(1, 1, 8_000, 8), &[], &vec![0x80; 4_000_000]);
    let err = stage_waves(&mut vol, PRJ, &[file("Lecture.wav", long)], &WaveNumbers::NextFree, &BTreeSet::new()).unwrap_err();
    assert!(err.to_string().starts_with("Lecture.wav: too long for the synth"), "{err}");
    assert_unchanged(&img, &before);
}

#[test]
fn no_free_number_is_an_error() {
    let mut img = stock_disk();
    let mut vol = Volume::open(&mut img).expect("volume");
    let in_ram: BTreeSet<u16> = (FIRST_USER_WAVE..LAST_WAVE).collect();
    let files = [file("A.wav", wav16(1, 44_100, &[1])), file("B.wav", wav16(1, 44_100, &[1]))];
    let err = stage_waves(&mut vol, PRJ, &files, &WaveNumbers::NextFree, &in_ram).unwrap_err();
    assert_eq!(err, DiskError::NoFreeNumber { files: 2 });
}

/// A `.p00` patch file for `slot` whose RAM body plays the given (type, wave) oscillators in zone 0.
fn patch(slot: u16, name: &str, zone0: [(i32, u16); 2]) -> PatchFile {
    let ram = body(&layout(), name, &[], &[zone0]);
    PatchFile { slot, body: p00::ram_to_file(&ram).to_vec() }
}

#[test]
fn staged_patches_replace_the_file_of_their_number() {
    let mut img = stock_disk();
    let mut vol = Volume::open(&mut img).expect("volume");
    vol.write(&format!("{PRJ}/PATCH/017 Old Lead.p00"), &[0; 10]).expect("old");
    vol.write(&format!("{PRJ}/PATCH/018 Other.p00"), &[0; 10]).expect("old");
    let written = stage_patches(&mut vol, PRJ, &layout(), &[patch(16, "New One", [(1, 225), (0, 1)])]).expect("staged");
    assert_eq!(written, ["017 New One.p00"]);
    assert_eq!(names(&mut img, &patch_dir(PRJ)), ["017 New One.p00", "018 Other.p00"]);
    let bytes = read(&mut img, &format!("{PRJ}/PATCH/017 New One.p00"));
    assert_eq!(p00::parse("017 New One.p00", &bytes).expect("valid").body, patch(16, "New One", [(1, 225), (0, 1)]).body);
}

#[test]
fn an_exported_patch_carries_its_user_waves_and_round_trips() {
    let mut img = stock_disk();
    let vol = Volume::open(&mut img).expect("volume");
    let l = layout();
    // Zone 0 plays user wave 225 and preset link 2.
    let mut slot = body(&l, "Pad Thing", &[], &[[(1, 225), (1, 2)]]);
    slot[0] = 0;
    let export = export_patch(&vol, PRJ, &l, &slot, None, &SampleRam::default()).expect("export");
    let paths: Vec<&str> = export.files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(paths, ["Patch/001 Pad Thing.p00", "Wave/225 Old Pad.wav"]);
    assert!(export.missing_waves.is_empty());
    let parsed = p00::parse("001 Pad Thing.p00", &export.files[0].bytes).expect("valid");
    let back = parsed.ram_body().expect("whole");
    assert_eq!(back[0], 1);
    assert_eq!(back[1..], slot[1..], "file_to_ram of the export is the slot");
    assert_eq!(export.files[1].bytes, vol.read(&format!("{PRJ}/WAVE/225 Old Pad.wav")).expect("wav"));

    let renamed = export_patch(&vol, PRJ, &l, &slot, Some("Mine"), &SampleRam::default()).expect("export");
    assert_eq!(renamed.files[0].path, "Patch/001 Mine.p00");
}

#[test]
fn an_export_refuses_unsaved_waves_and_notes_missing_ones() {
    let mut img = stock_disk();
    let vol = Volume::open(&mut img).expect("volume");
    let l = layout();
    let slot = body(&l, "x", &[50], &[[(1, 230), (0, 1)], [(1, 240), (0, 1)]]);
    let err = export_patch(&vol, PRJ, &l, &slot, None, &SampleRam { numbers: BTreeSet::from([230]), edited: BTreeSet::new() }).unwrap_err();
    assert_eq!(err, DiskError::UnsavedWaves(vec![230]));
    assert!(err.to_string().contains("Save Project"), "{err}");
    let export = export_patch(&vol, PRJ, &l, &slot, None, &SampleRam::default()).expect("export");
    assert_eq!(export.missing_waves, [230, 240]);
    // A sample on the disk but edited since it was saved is unsaved too.
    let on_disk = body(&l, "x", &[], &[[(1, 225), (0, 1)]]);
    let edited = SampleRam { numbers: BTreeSet::from([225]), edited: BTreeSet::from([225]) };
    assert_eq!(export_patch(&vol, PRJ, &l, &on_disk, None, &edited), Err(DiskError::UnsavedWaves(vec![225])));
    assert_eq!(export.files.len(), 1);
}

#[test]
fn a_project_export_has_every_patch_wave_and_settings_file() {
    let mut img = stock_disk();
    let vol = Volume::open(&mut img).expect("volume");
    let l = layout();
    let slots = [body(&l, "One", &[], &[[(1, 225), (0, 1)]]), body(&l, "Two", &[], &[]), body(&l, "", &[], &[])];
    let export = export_project(&vol, PRJ, &l, &slots, &SampleRam::default()).expect("export");
    let mut paths: Vec<&str> = export.files.iter().map(|f| f.path.as_str()).collect();
    paths.sort_unstable();
    assert_eq!(
        paths,
        [
            "Patch/001 One.p00",
            "Patch/002 Two.p00",
            "Patch/003.p00",
            "V-Synth System.s00",
            "Wave/001 SMP-Alpha.w00",
            "Wave/002 SMP-Beta.w00",
            "Wave/003 SMP-Gamma.w00",
            "Wave/225 Old Pad.wav",
        ]
    );
    let first = p00::parse("001 One.p00", &export.files[0].bytes).expect("valid");
    assert_eq!(first.ram_body().expect("whole"), slots[0], "saved as RAM holds it, byte 0 included");
}

/// The files of a preset folder: one patch playing `waves` in zone 0 (OSC1, OSC2) and a WAV for
/// each of `wav_numbers`.
fn preset(waves: [u16; 2], wav_numbers: &[u16]) -> Vec<ProjectFile> {
    let mut files = vec![ProjectFile {
        path: "Patch/001 Moved.p00".into(),
        bytes: p00::slot_to_file(&body(&layout(), "Moved", &[], &[[(1, waves[0]), (1, waves[1])]])),
    }];
    for &n in wav_numbers {
        files.push(ProjectFile { path: format!("Wave/{n:03} S{n}.wav"), bytes: wav16(1, 44_100, &[n as i16; 4]) });
    }
    files
}

#[test]
fn a_loaded_preset_moves_its_waves_to_free_numbers_and_follows_them() {
    let mut img = stock_disk();
    let mut vol = Volume::open(&mut img).expect("volume");
    let l = layout();
    // The preset plays its own wave 17 and preset link 2; it also carries an unused wave 30.
    let files = preset([17, 2], &[17, 30]);
    let (ram, staged, remapped) = load_preset(&mut vol, PRJ, &l, &files, &BTreeSet::from([226])).expect("loaded");
    assert_eq!(staged, [StagedWave { from: Some(17), number: 227, file_name: "227 S17.wav".into(), ram_bytes: 8 }]);
    assert_eq!(remapped, 1);
    assert_eq!(l.used_waves(&ram), BTreeSet::from([2, 227]));
    assert_eq!(l.name(&ram), "Moved");
    assert_eq!(read(&mut img, &format!("{PRJ}/WAVE/227 S17.wav")), wav16(1, 44_100, &[17; 4]));
}

#[test]
fn a_preset_missing_a_user_wave_is_refused() {
    let mut img = stock_disk();
    let before = img.clone();
    let mut vol = Volume::open(&mut img).expect("volume");
    let err = load_preset(&mut vol, PRJ, &layout(), &preset([300, 17], &[17]), &BTreeSet::new()).unwrap_err();
    assert_eq!(err, DiskError::MissingWaves(vec![300]));
    let err = load_preset(&mut vol, PRJ, &layout(), &preset([17, 2], &[])[1..], &BTreeSet::new()).unwrap_err();
    assert!(matches!(err, DiskError::BadPreset(_)), "no patch file: {err:?}");
    let mut broken = preset([17, 2], &[17]);
    broken[1].bytes.truncate(10);
    let err = load_preset(&mut vol, PRJ, &layout(), &broken, &BTreeSet::new()).unwrap_err();
    assert!(matches!(err, DiskError::Audio { .. }), "{err:?}");
    assert_unchanged(&img, &before);
}

#[test]
fn an_export_writes_its_files_under_the_folder_and_refuses_escapes() {
    let dir = std::env::temp_dir().join(format!("vxt-disk-export-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let export = Export {
        files: vec![ProjectFile { path: "Patch/001 A.p00".into(), bytes: vec![1, 2] }, ProjectFile { path: "x.s00".into(), bytes: vec![3] }],
        ..Export::default()
    };
    export.write_to(&dir).expect("written");
    assert_eq!(std::fs::read(dir.join("Patch").join("001 A.p00")).expect("file"), [1, 2]);
    let evil = Export { files: vec![ProjectFile { path: "../evil".into(), bytes: vec![] }], ..Export::default() };
    assert!(evil.write_to(&dir).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Fails naming the first changed byte, rather than printing two whole images.
fn assert_unchanged(img: &[u8], before: &[u8]) {
    let first = img.iter().zip(before).position(|(a, b)| a != b);
    assert!(first.is_none() && img.len() == before.len(), "the image changed (first at byte {first:?})");
}

#[test]
fn a_staged_project_keeps_its_numbers_and_replaces_files_of_the_same_number() {
    let mut img = stock_disk();
    let mut vol = Volume::open(&mut img).expect("volume");
    let mut files = preset([17, 2], &[17]);
    files.push(ProjectFile { path: "Wave/225 New Pad.wav".into(), bytes: wav16(1, 44_100, &[5; 4]) });
    files.push(ProjectFile { path: "V-Synth System.s00".into(), bytes: b"new system".to_vec() });
    files.push(ProjectFile { path: "Notes.txt".into(), bytes: b"hi".to_vec() });
    let staged = stage_project(&mut vol, PRJ, &layout(), &files).expect("staged");
    assert_eq!(staged.waves.iter().map(|w| (w.number, w.file_name.as_str())).collect::<Vec<_>>(), [(17, "017 S17.wav"), (225, "225 New Pad.wav")]);
    assert_eq!(staged.patches, ["001 Moved.p00"]);
    assert_eq!(staged.system_files, ["V-Synth System.s00"]);
    assert_eq!(staged.skipped, ["Notes.txt"]);
    // Two 4-frame mono samples; the old 225 is replaced, so it does not count.
    assert_eq!(staged.ram_needed, 2 * (8 + SAMPLE_OVERHEAD_BYTES));
    assert!(!names(&mut img, &wave_dir(PRJ)).contains(&"225 Old Pad.wav".to_owned()));
    assert_eq!(read(&mut img, &format!("{PRJ}/WAVE/225 New Pad.wav")), wav16(1, 44_100, &[5; 4]));
    assert_eq!(read(&mut img, &format!("{PRJ}/V-Synth System.s00")), b"new system");
}

/// Every file under `dir` (recursively) with its contents, by path.
fn tree(img: &mut [u8], dir: &str) -> Vec<(String, Vec<u8>)> {
    let vol = Volume::open(img).expect("volume");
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

#[test]
fn an_unstaged_project_puts_back_every_file_it_replaced_or_removed() {
    let mut img = stock_disk();
    {
        let mut vol = Volume::open(&mut img).expect("volume");
        vol.write(&format!("{PRJ}/PATCH/001 Old One.p00"), &[7; 10]).expect("old patch");
        vol.write(&format!("{PRJ}/PATCH/002 Kept.p00"), &[8; 10]).expect("other patch");
    }
    let before = tree(&mut img, PRJ);
    let free = Volume::open(&mut img).expect("volume").free_bytes();
    // Replaces link 002 and WAV 225, patch 001 and the settings file; adds WAV 017.
    let mut files = preset([17, 2], &[17, 2]);
    files.push(ProjectFile { path: "Wave/225 New Pad.wav".into(), bytes: wav16(1, 44_100, &[5; 4]) });
    files.push(ProjectFile { path: "V-Synth System.s00".into(), bytes: b"new system".to_vec() });
    let staged = stage_project(&mut Volume::open(&mut img).expect("volume"), PRJ, &layout(), &files).expect("staged");
    assert_ne!(tree(&mut img, PRJ), before);
    let mut removed: Vec<&str> = staged.undo.removed.iter().map(|f| f.path.as_str()).collect();
    removed.sort_unstable();
    assert_eq!(
        removed,
        [
            "INTERNAL.PRJ/PATCH/001 Old One.p00",
            "INTERNAL.PRJ/V-Synth System.s00",
            "INTERNAL.PRJ/WAVE/002 SMP-Beta.w00",
            "INTERNAL.PRJ/WAVE/225 Old Pad.wav"
        ]
    );
    unstage_project(&mut Volume::open(&mut img).expect("volume"), &staged.undo).expect("unstaged");
    assert_eq!(tree(&mut img, PRJ), before, "the project's files are not as before");
    assert_eq!(Volume::open(&mut img).expect("volume").free_bytes(), free);
    // Through the request, as the flow sends it: twice is harmless (the written files are gone).
    let view = card_view(None);
    let mut slot = None;
    let mut vol = Volume::open(&mut img).expect("volume");
    assert_eq!(apply(&mut vol, PRJ, &DiskRequest::UnstageProject(staged.undo), &view, &mut slot), Ok(DiskReply::ProjectUnstaged));
    assert_eq!(tree(&mut img, PRJ), before);
}

#[test]
fn a_project_that_does_not_fit_or_repeats_a_number_changes_nothing() {
    let mut img = stock_disk();
    let before = img.clone();
    let mut vol = Volume::open(&mut img).expect("volume");
    // 2 × 5 MB: fits sample RAM, not the 9 MB disk.
    let big = |n: u16| ProjectFile { path: format!("Wave/{n:03} Big.wav"), bytes: wav16(1, 44_100, &vec![1; 2_500_000]) };
    let err = stage_project(&mut vol, PRJ, &layout(), &[big(17), big(18)]).unwrap_err();
    assert!(matches!(err, DiskError::NoSpace { .. }), "{err:?}");
    // 5 × 5 MB: more than sample RAM holds, refused before the disk is looked at.
    let err = stage_project(&mut vol, PRJ, &layout(), &(17..22).map(big).collect::<Vec<_>>()).unwrap_err();
    assert!(matches!(err, DiskError::NoSampleMemory { .. }), "{err:?}");
    let twice = [preset([17, 2], &[17]), preset([17, 2], &[17])[1..].to_vec()].concat();
    let err = stage_project(&mut vol, PRJ, &layout(), &twice).unwrap_err();
    assert!(matches!(err, DiskError::BadProject(_)), "{err:?}");
    assert_unchanged(&img, &before);
}

#[test]
fn removing_waves_removes_only_the_named_files_present() {
    let mut img = stock_disk();
    let mut vol = Volume::open(&mut img).expect("volume");
    let removed = remove_waves(&mut vol, PRJ, &["225 Old Pad.wav".into(), "226 Gone.wav".into(), "225 Old Pad.wav".into()]).expect("removed");
    assert_eq!(removed, ["225 Old Pad.wav"]);
    assert_eq!(names(&mut img, &wave_dir(PRJ)), ["001 SMP-Alpha.w00", "002 SMP-Beta.w00", "003 SMP-Gamma.w00"]);
}

/// What a card job sees in RAM: no samples, the given current project.
fn card_view(current: Option<DiskTarget>) -> RamView {
    RamView { layout: layout(), ram: SampleRam::default(), patch: None, slots: Vec::new(), current, sample_free: Some(1_234_567) }
}

#[test]
fn a_card_edit_comes_back_as_the_changed_blocks_only() {
    let mut img = stock_disk();
    let project = DiskTarget::card("INTERNAL");
    assert_eq!(project.project, "INTERNAL.prj");
    let request = DiskRequest::RemoveWaves(vec!["225 Old Pad.wav".into()]);
    let out = run(&project.project, &request, VolumeCopy::Card { image: img.clone() }, &card_view(None));
    assert_eq!(out.result, Ok(DiskReply::WavesRemoved(vec!["225 Old Pad.wav".into()])));
    let Some(VolumeChange::Card(runs)) = out.change else { panic!("expected the card's changed blocks") };
    let changed: usize = runs.iter().map(|r| r.data.len()).sum();
    assert!(changed > 0 && changed <= 4 * CARD_BLOCK, "{changed} bytes changed");
    for r in &runs {
        assert_eq!(r.offset as usize % CARD_BLOCK, 0);
        img[r.offset as usize..r.offset as usize + r.data.len()].copy_from_slice(&r.data);
    }
    assert!(!names(&mut img, &wave_dir(PRJ)).iter().any(|n| n.starts_with("225")));

    // A read changes nothing and carries the current project.
    let current = Some(DiskTarget::card("My Song"));
    let out = run(&project.project, &DiskRequest::Info, VolumeCopy::Card { image: img }, &card_view(current.clone()));
    assert!(out.change.is_none());
    let Ok(DiskReply::Info(info)) = out.result else { panic!("expected info") };
    assert_eq!(info.current, current);
    assert_eq!(info.sample_free, Some(1_234_567), "the OS's free sample memory comes with the info");
}

#[test]
fn a_full_card_is_named_in_the_no_space_error() {
    let img = stock_disk();
    let free = Volume::open(&mut img.clone()).expect("volume").free_bytes() as usize;
    let big = file("Big.wav", wav16(1, 44_100, &vec![3; free / 2 + 1000]));
    let request = DiskRequest::StageWaves { files: vec![big], numbers: WaveNumbers::NextFree };
    let out = run(PRJ, &request, VolumeCopy::Card { image: img }, &card_view(None));
    let Err(err) = out.result else { panic!("expected NoSpace") };
    assert!(matches!(err, DiskError::NoSpace { disk: Backing::Card, .. }), "{err:?}");
    assert!(err.to_string().starts_with("not enough space on the PC card: "), "{err}");
    assert!(out.change.is_none());
}

#[test]
fn the_no_space_message_names_the_disk() {
    let internal = DiskError::NoSpace { needed: 5 << 19, free: 1 << 20, disk: Backing::InternalNand };
    assert_eq!(internal.to_string(), "not enough space on the synth's internal disk: 2.5 MB needed, 1.0 MB free");
    let card = internal.clone().on(Backing::Card);
    assert_eq!(card.to_string(), "not enough space on the PC card: 2.5 MB needed, 1.0 MB free");
    assert_eq!(DiskError::Busy.on(Backing::Card), DiskError::Busy, "other errors stay as they are");
    // Megabytes as the OS's Disk screens count them (MiB): a fresh internal disk shows 18.7 MB free.
    let full = DiskError::NoSpace { needed: 20_000_000, free: 19_562_496, disk: Backing::InternalNand };
    assert!(full.to_string().ends_with("19.1 MB needed, 18.7 MB free"), "{full}");
    let ram = DiskError::NoSampleMemory { needed: 30_000_000, free: SAMPLE_MEMORY_BYTES };
    assert!(ram.to_string().contains("28.6 MB needed, 22.9 MB free (272.7 s of mono audio at 44.1 kHz)"), "{ram}");
}

#[test]
fn a_card_change_lands_in_the_inserted_card_and_is_written_back() {
    let img = stock_disk();
    let mut m = Machine::new(vec![0; 0x20000], machine::Model::VSynthXt, None);
    m.board.log_new_io = false;
    m.insert_card(img.clone()).expect("insert");
    let _ = m.take_card_writes();
    let change = VolumeChange::Card(vec![machine::pccard::CardWrite { offset: 0x4000, data: vec![0xAB; CARD_BLOCK] }]);
    assert!(change.apply(&mut m));
    assert!(m.card().unwrap().image()[0x4000..0x5000].iter().all(|&b| b == 0xAB));
    let writes = m.take_card_writes();
    assert_eq!(writes.iter().map(|w| w.data.len()).sum::<usize>(), CARD_BLOCK);
    // Past the end of the card: none of it.
    let beyond = VolumeChange::Card(vec![
        machine::pccard::CardWrite { offset: 0, data: vec![1; 512] },
        machine::pccard::CardWrite { offset: img.len() as u64, data: vec![1; 512] },
    ]);
    assert!(!beyond.apply(&mut m));
    assert_eq!(m.card().unwrap().image()[..512], img[..512]);
}

#[test]
fn the_current_project_is_read_from_the_os_path() {
    let parse = |s: &str| parse_current(&[s.as_bytes(), &[0]].concat());
    assert_eq!(parse("A:\\Internal.prj\\"), Some(DiskTarget::internal()));
    assert_eq!(parse("C:\\ab 1QZ.prj\\"), Some(DiskTarget::card("ab 1QZ")));
    assert_eq!(DiskTarget::card("ab 1QZ").name(), "ab 1QZ");
    for bad in ["", "B:\\X.prj\\", "C:\\X.prj", "C:\\X\\", "C:\\a\\b.prj\\", "C:\\.prj\\x"] {
        assert_eq!(parse(bad), None, "{bad:?}");
    }
    assert_eq!(parse_current(b"C:\\no end.prj\\"), None);
}

#[test]
fn an_import_stopped_after_execute_says_what_is_already_in_sample_memory() {
    let stopped = DiskError::Screen("the import to finish".into());
    let named = DiskError::PartlyImported { error: Box::new(stopped.clone()), in_memory: vec!["225 Kick".into(), "226 Snare".into()] };
    assert_eq!(
        named.to_string(),
        "the synth's screen did not show the import to finish; the operation was stopped and the synth left at its play screen. \
         The synth had already taken 2 samples into its memory, not saved: 225 Kick, 226 Snare"
    );
    let unknown = DiskError::PartlyImported { error: Box::new(stopped), in_memory: Vec::new() };
    assert!(unknown.to_string().ends_with("some of the samples may already be in its memory, not saved"), "{unknown}");
}

/// `ReadProjectWave` gives the WAV of that number in the OS's current project on the volume it is
/// sent to, as it is on the disk; nothing for a number with no WAV, a preset link, a project on
/// the other disk, or a project not on the disk.
#[test]
fn a_project_wave_reads_back_by_number() {
    let mut img = stock_disk();
    let read = |img: &[u8], number: u16, current: Option<DiskTarget>| {
        let out = run(PRJ, &DiskRequest::ReadProjectWave { number }, VolumeCopy::Card { image: img.to_vec() }, &card_view(current));
        assert!(out.change.is_none(), "a read changes nothing");
        match out.result {
            Ok(DiskReply::ProjectWave(file)) => file,
            other => panic!("expected a project wave: {other:?}"),
        }
    };
    let wav = read(&img, 225, None).expect("225 is on the disk");
    assert_eq!(wav.name, "225 Old Pad.wav");
    assert_eq!(wav.bytes, wav16(1, 44_100, &[1, 2, 3]));
    assert_eq!(read(&img, 226, None), None, "no file of that number");
    assert_eq!(read(&img, 2, None), None, "a link to a preset wave is no user sample");

    // A WAV under a link of the same number: the link wins, as in the OS.
    {
        let mut vol = Volume::open(&mut img).expect("volume");
        vol.write(&format!("{PRJ}/WAVE/003 Shadow.wav"), &wav16(1, 44_100, &[4])).expect("wav");
    }
    assert_eq!(read(&img, 3, None), None);

    // The OS's current project, when it is on the volume the request was sent to.
    let same = DiskTarget { backing: Backing::Card, project: PRJ.to_owned() };
    assert_eq!(read(&img, 225, Some(same)).map(|f| f.name), Some("225 Old Pad.wav".to_owned()));
    let other = DiskTarget { backing: Backing::Card, project: "Song.prj".to_owned() };
    {
        let mut vol = Volume::open(&mut img).expect("volume");
        for dir in ["Song.prj", "Song.prj/WAVE"] {
            vol.create_dir(dir).expect("mkdir");
        }
        vol.write("Song.prj/WAVE/225 Lead.wav", &wav16(1, 44_100, &[5, 6])).expect("wav");
    }
    assert_eq!(read(&img, 225, Some(other)).map(|f| f.name), Some("225 Lead.wav".to_owned()), "the current project's own file");
    let missing = DiskTarget { backing: Backing::Card, project: "Gone.prj".to_owned() };
    assert_eq!(read(&img, 225, Some(missing)), None, "a current project not on the disk holds nothing");
    assert_eq!(read(&img, 225, Some(DiskTarget::internal())), None, "the current project is on the other disk");
}
