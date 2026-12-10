//! Tests on FAT16 images built here (an MBR with one partition at byte 16384, like the XT's disk,
//! or a bare volume).

use super::*;

const SECTOR: usize = 512;
/// Partition start in sectors, as on the XT's disk (byte 16384).
const PART_LBA: usize = 32;
const ROOT_ENTRIES: usize = 512;

/// A freshly formatted FAT16 image of `total` bytes with `spc` sectors per cluster, behind an MBR
/// when `mbr` is set.
fn format_for_test(total: usize, spc: usize, mbr: bool) -> Vec<u8> {
    let mut img = vec![0u8; total];
    let start = if mbr { PART_LBA } else { 0 };
    let sectors = total / SECTOR - start;
    let reserved = 1;
    let root_sectors = ROOT_ENTRIES * DIR_ENTRY / SECTOR;
    // Size the FAT for an upper bound of the cluster count, then count what is left.
    let estimate = (sectors - reserved - root_sectors) / spc;
    let spf = ((estimate + 2) * 2).div_ceil(SECTOR);
    let clusters = (sectors - reserved - 2 * spf - root_sectors) / spc;
    assert!(
        (MIN_CLUSTERS..=MAX_CLUSTERS).contains(&clusters),
        "test image is not FAT16"
    );

    let b = start * SECTOR;
    let boot = &mut img[b..b + SECTOR];
    boot[..3].copy_from_slice(&[0xEB, 0x3C, 0x90]);
    boot[3..11].copy_from_slice(b"MSWIN4.1");
    boot[11..13].copy_from_slice(&(SECTOR as u16).to_le_bytes());
    boot[13] = spc as u8;
    boot[14..16].copy_from_slice(&(reserved as u16).to_le_bytes());
    boot[16] = 2;
    boot[17..19].copy_from_slice(&(ROOT_ENTRIES as u16).to_le_bytes());
    if let Ok(s) = u16::try_from(sectors) {
        boot[19..21].copy_from_slice(&s.to_le_bytes());
    } else {
        boot[32..36].copy_from_slice(&(sectors as u32).to_le_bytes());
    }
    boot[21] = 0xF8;
    boot[22..24].copy_from_slice(&(spf as u16).to_le_bytes());
    boot[28..32].copy_from_slice(&(start as u32).to_le_bytes());
    boot[38] = 0x29;
    boot[43..54].copy_from_slice(b"NO NAME    ");
    boot[54..62].copy_from_slice(b"FAT16   ");
    boot[510..512].copy_from_slice(&[0x55, 0xAA]);
    for copy in 0..2 {
        let f = b + (reserved + copy * spf) * SECTOR;
        img[f..f + 4].copy_from_slice(&[0xF8, 0xFF, 0xFF, 0xFF]);
    }
    if mbr {
        let e = 446;
        img[e + 4] = 0x04;
        img[e + 8..e + 12].copy_from_slice(&(start as u32).to_le_bytes());
        img[e + 12..e + 16].copy_from_slice(&(sectors as u32).to_le_bytes());
        img[510..512].copy_from_slice(&[0x55, 0xAA]);
    }
    img
}

/// A 9 MB disk with 2 KB clusters behind an MBR, like the XT's (which is larger).
fn disk() -> Vec<u8> {
    format_for_test(9 << 20, 4, true)
}

/// Bytes `0, 1, 2, …` modulo a prime, salted, so files differ from each other and from zeros.
fn pattern(len: usize, salt: u8) -> Vec<u8> {
    (0..len).map(|i| (i % 251) as u8 ^ salt).collect()
}

/// Panics unless both FAT copies of the volume are equal.
fn assert_fats_equal(v: &Volume<'_>) {
    let g = v.geo;
    assert_eq!(
        v.disk[g.fat..g.fat + g.fat_bytes],
        v.disk[g.fat + g.fat_bytes..g.fat + 2 * g.fat_bytes]
    );
}

/// The first byte offset where `now` differs from `before` (a short failure message on images).
fn first_change(now: &[u8], before: &[u8]) -> Option<usize> {
    now.iter().zip(before).position(|(a, b)| a != b)
}

fn names(v: &Volume<'_>, path: &str) -> Vec<String> {
    v.list(path).unwrap().into_iter().map(|e| e.name).collect()
}

/// The raw directory entries (32-byte slots) in use in the root, up to the end marker.
fn root_slots(v: &Volume<'_>) -> Vec<[u8; 32]> {
    (0..ROOT_ENTRIES)
        .map(|i| {
            v.disk[v.geo.root + i * 32..v.geo.root + (i + 1) * 32]
                .try_into()
                .unwrap()
        })
        .take_while(|e: &[u8; 32]| e[0] != END)
        .filter(|e| e[0] != DELETED)
        .collect()
}

#[test]
fn opens_mbr_and_bare_images() {
    let mut img = disk();
    let v = Volume::open(&mut img).unwrap();
    assert_eq!(v.cluster_bytes(), 2048);
    assert_eq!(v.geo.fat, (PART_LBA + 1) * SECTOR);
    assert_eq!(v.free_bytes(), (v.geo.clusters * 2048) as u64);
    assert!(v.list("").unwrap().is_empty());

    let mut bare = format_for_test(3 << 20, 1, false);
    let v = Volume::open(&mut bare).unwrap();
    assert_eq!(v.cluster_bytes(), 512);
    assert_eq!(v.geo.fat, SECTOR);
}

#[test]
fn rejects_non_fat16_images() {
    let mut zeros = vec![0u8; 1 << 20];
    assert!(matches!(Volume::open(&mut zeros), Err(Error::NotFat16(_))));
    // Too few clusters for FAT16 (this would be FAT12).
    let mut img = disk();
    let b = PART_LBA * SECTOR;
    img[b + 19..b + 21].copy_from_slice(&4000u16.to_le_bytes());
    assert!(matches!(Volume::open(&mut img), Err(Error::NotFat16(_))));
    // A volume that claims more sectors than the image has.
    let mut img = disk();
    img.truncate(8 << 20);
    assert!(matches!(Volume::open(&mut img), Err(Error::NotFat16(_))));
}

#[test]
fn small_multi_cluster_and_empty_files_round_trip() {
    let mut img = disk();
    let mut v = Volume::open(&mut img).unwrap();
    let free = v.free_bytes();
    let files = [
        ("A.BIN", 10),
        ("B.BIN", 2048),
        ("C.BIN", 2049),
        ("D.BIN", 20_000),
        ("E.BIN", 0),
    ];
    for (i, (name, len)) in files.iter().enumerate() {
        v.write(name, &pattern(*len, i as u8)).unwrap();
        assert_fats_equal(&v);
    }
    for (i, (name, len)) in files.iter().enumerate() {
        assert_eq!(v.read(name).unwrap(), pattern(*len, i as u8), "{name}");
    }
    let used: usize = files.iter().map(|(_, len)| len.div_ceil(2048)).sum();
    assert_eq!(v.free_bytes(), free - (used * 2048) as u64);
    let list = v.list("/").unwrap();
    assert_eq!(list.len(), 5);
    assert_eq!(
        list[3],
        Entry {
            name: "D.BIN".into(),
            short_name: "D.BIN".into(),
            size: 20_000,
            is_dir: false
        }
    );
    // Upper-case 8.3 names need no long-name entries.
    assert_eq!(root_slots(&v).len(), 5);
}

#[test]
fn long_names_with_spaces_and_apostrophes_round_trip() {
    let mut img = disk();
    let mut v = Volume::open(&mut img).unwrap();
    v.create_dir("INTERNAL.PRJ").unwrap();
    v.create_dir("INTERNAL.PRJ/PATCH").unwrap();
    let name = "001 Da 'V' Code.P00";
    v.write(&format!("INTERNAL.PRJ/PATCH/{name}"), b"patch")
        .unwrap();
    assert_fats_equal(&v);

    let list = v.list("internal.prj/patch").unwrap();
    assert_eq!(list.len(), 1);
    assert_eq!(list[0].name, name);
    assert_eq!(list[0].short_name, "001DA'~1.P00");
    // Found by long or short name, in any case.
    assert_eq!(
        v.read("INTERNAL.PRJ/PATCH/001 DA 'v' CODE.p00").unwrap(),
        b"patch"
    );
    assert_eq!(v.read("Internal.prj/Patch/001da'~1.p00").unwrap(), b"patch");

    // Names of exactly 13 and 26 units fill their entries with no terminator; 255 units is the
    // limit; non-ASCII survives in the long name.
    for long in [
        "abcdefghijklm",
        "abcdefghijklmnopqrstuvwxyz",
        &"x".repeat(255),
        "Ünïcødé wave.wav",
    ] {
        v.write(long, long.as_bytes()).unwrap();
        assert_eq!(v.read(long).unwrap(), long.as_bytes());
        assert!(names(&v, "").contains(&long.to_owned()), "{long}");
    }
}

#[test]
fn lfn_entries_carry_the_short_name_checksum() {
    let mut img = disk();
    let mut v = Volume::open(&mut img).unwrap();
    v.write("Long file name.wav", b"x").unwrap();
    let slots = root_slots(&v);
    assert_eq!(slots.len(), 3, "two long-name entries and the short entry");
    let short: [u8; 11] = slots[2][..11].try_into().unwrap();
    assert_eq!(&short, b"LONGFI~1WAV");
    // Reference checksum: sum = ((sum & 1) << 7) + (sum >> 1) + c, over the 11 bytes.
    let mut sum = 0u8;
    for &c in &short {
        sum = (((sum & 1) << 7) | (sum >> 1)).wrapping_add(c);
    }
    assert_eq!(slots[0][0], 0x42);
    assert_eq!(slots[1][0], 0x01);
    for lfn in &slots[..2] {
        assert_eq!(lfn[11], 0x0F);
        assert_eq!(lfn[13], sum);
        assert_eq!(lfn[26..28], [0, 0]);
    }
    // 18 units: the second entry holds units 13..18, a terminator, then 0xFFFF padding.
    assert_eq!(name::lfn_units(&slots[0])[5..7], [0x0000, 0xFFFF]);
}

#[test]
fn long_name_with_a_bad_checksum_falls_back_to_the_short_name() {
    let mut img = disk();
    let mut v = Volume::open(&mut img).unwrap();
    v.write("Long file name.wav", b"x").unwrap();
    let o = v.geo.root;
    v.disk[o + 13] ^= 1;
    assert_eq!(names(&v, ""), ["LONGFI~1.WAV"]);
    assert_eq!(v.read("longfi~1.wav").unwrap(), b"x");
}

#[test]
fn short_name_collisions_get_increasing_tails() {
    let mut img = disk();
    let mut v = Volume::open(&mut img).unwrap();
    for i in 0..11 {
        v.write(&format!("001 Da Wave {i}.wav"), &[i]).unwrap();
    }
    let shorts: Vec<String> = v
        .list("")
        .unwrap()
        .into_iter()
        .map(|e| e.short_name)
        .collect();
    assert_eq!(shorts[0], "001DAW~1.WAV");
    assert_eq!(shorts[1], "001DAW~2.WAV");
    assert_eq!(shorts[8], "001DAW~9.WAV");
    // Two-digit tails leave room for five characters of the name.
    assert_eq!(shorts[9], "001DA~10.WAV");
    assert_eq!(shorts[10], "001DA~11.WAV");
    for i in 0..11 {
        assert_eq!(v.read(&format!("001 da wave {i}.WAV")).unwrap(), [i]);
    }
    // A name that fits 8.3 but has lower case keeps its short form, with a long name for the case.
    v.write("Abc.txt", b"1").unwrap();
    let e = v.list("").unwrap().pop().unwrap();
    assert_eq!(
        (e.name.as_str(), e.short_name.as_str()),
        ("Abc.txt", "ABC.TXT")
    );
    // Writing the same name in another case replaces the file and stores the new spelling.
    v.write("ABC.TXT", b"2").unwrap();
    let e = v.list("").unwrap().pop().unwrap();
    assert_eq!(
        (e.name.as_str(), e.short_name.as_str()),
        ("ABC.TXT", "ABC.TXT")
    );
    assert_eq!(v.list("").unwrap().len(), 12);
    assert_eq!(v.read("abc.txt").unwrap(), b"2");
}

#[test]
fn replacing_grows_and_shrinks_the_chain() {
    let mut img = disk();
    let mut v = Volume::open(&mut img).unwrap();
    let free = v.free_bytes();
    v.write("dir entry.bin", &pattern(5000, 1)).unwrap();
    assert_eq!(v.free_bytes(), free - 3 * 2048);
    v.write("DIR ENTRY.BIN", &pattern(11_000, 2)).unwrap();
    assert_fats_equal(&v);
    assert_eq!(v.free_bytes(), free - 6 * 2048);
    assert_eq!(v.read("dir entry.bin").unwrap(), pattern(11_000, 2));
    v.write("dir entry.bin", &pattern(100, 3)).unwrap();
    assert_fats_equal(&v);
    assert_eq!(v.free_bytes(), free - 2048);
    assert_eq!(v.read("dir entry.bin").unwrap(), pattern(100, 3));
    assert_eq!(v.list("").unwrap().len(), 1);
    // The short name stays ~1: the replaced entry's own short name does not count as taken.
    assert_eq!(v.list("").unwrap()[0].short_name, "DIRENT~1.BIN");
}

#[test]
fn remove_frees_clusters_and_entries() {
    let mut img = disk();
    let mut v = Volume::open(&mut img).unwrap();
    let free = v.free_bytes();
    v.create_dir("Sub dir").unwrap();
    v.write("Sub dir/a long name.wav", &pattern(9000, 0))
        .unwrap();
    v.write("Sub dir/second.wav", &pattern(10, 0)).unwrap();
    assert_eq!(
        v.remove("sub dir"),
        Err(Error::DirectoryNotEmpty {
            path: "sub dir".into()
        })
    );
    v.remove("SUB DIR/A LONG NAME.WAV").unwrap();
    assert_fats_equal(&v);
    assert_eq!(names(&v, "Sub dir"), ["second.wav"]);
    assert_eq!(
        v.read("Sub dir/a long name.wav"),
        Err(Error::NotFound {
            path: "Sub dir/a long name.wav".into()
        })
    );
    v.remove("Sub dir/second.wav").unwrap();
    v.remove("Sub dir").unwrap();
    assert_fats_equal(&v);
    assert!(v.list("").unwrap().is_empty());
    assert_eq!(v.free_bytes(), free);
    assert_eq!(
        v.remove("Sub dir"),
        Err(Error::NotFound {
            path: "Sub dir".into()
        })
    );
}

#[test]
fn a_full_disk_fails_without_changes() {
    let mut img = disk();
    let mut v = Volume::open(&mut img).unwrap();
    v.write("keep.bin", &pattern(3000, 9)).unwrap();
    let free = v.free_bytes();
    let before = v.disk.to_vec();
    assert_eq!(
        v.write("too big.bin", &vec![1; free as usize + 1]),
        Err(Error::NoSpace {
            needed: free + 2048,
            free
        })
    );
    assert_eq!(
        first_change(v.disk, &before),
        None,
        "a failed write changed the image"
    );

    // Exactly the free space fits; one more byte then does not.
    v.write("fill.bin", &pattern(free as usize, 4)).unwrap();
    assert_eq!(v.free_bytes(), 0);
    let before = v.disk.to_vec();
    assert!(matches!(
        v.write("one more.bin", b"x"),
        Err(Error::NoSpace { .. })
    ));
    assert_eq!(first_change(v.disk, &before), None);
    // Replacing a file may use the clusters the old version frees.
    v.write("keep.bin", &pattern(4096, 5)).unwrap();
    assert_eq!(v.read("keep.bin").unwrap(), pattern(4096, 5));
    assert_eq!(v.read("fill.bin").unwrap(), pattern(free as usize, 4));
    assert_fats_equal(&v);
}

#[test]
fn a_directory_grows_into_a_second_cluster() {
    let mut img = disk();
    let mut v = Volume::open(&mut img).unwrap();
    v.create_dir("WAVE").unwrap();
    let free = v.free_bytes();
    // 2 KB holds 64 slots; `.` and `..` take two, and each of these names three.
    for i in 0..30 {
        v.write(&format!("WAVE/{i:03} Sample number.wav"), &[i])
            .unwrap();
        assert_fats_equal(&v);
    }
    let Dir::Sub(first) = v.resolve_dir(&["WAVE"]).unwrap() else {
        panic!("not a subdirectory")
    };
    assert_eq!(v.chain(first).unwrap().len(), 2);
    assert_eq!(v.free_bytes(), free - 31 * 2048);
    let list = v.list("WAVE").unwrap();
    assert_eq!(list.len(), 30);
    for i in 0..30 {
        assert_eq!(
            list[usize::from(i)].name,
            format!("{i:03} Sample number.wav")
        );
        assert_eq!(
            v.read(&format!("wave/{i:03} sample number.wav")).unwrap(),
            [i]
        );
    }
}

#[test]
fn the_root_directory_has_a_fixed_size() {
    let mut img = disk();
    let mut v = Volume::open(&mut img).unwrap();
    for i in 0..ROOT_ENTRIES {
        v.write(&format!("F{i}.BIN"), &[]).unwrap();
    }
    let before = v.disk.to_vec();
    assert_eq!(
        v.write("ONE.MORE", b"x"),
        Err(Error::DirectoryFull { path: "/".into() })
    );
    assert_eq!(first_change(v.disk, &before), None);
    // Replacing an existing name reuses its slot.
    v.write("F7.BIN", b"new").unwrap();
    assert_eq!(v.read("f7.bin").unwrap(), b"new");
}

#[test]
fn stale_slots_after_the_end_marker_stay_hidden() {
    let mut img = disk();
    let mut v = Volume::open(&mut img).unwrap();
    // Garbage in slot 3, after the end marker in slot 0: readers must not see it.
    let o = v.geo.root + 3 * 32;
    v.disk[o..o + 11].copy_from_slice(b"STALE   BIN");
    assert!(v.list("").unwrap().is_empty());
    v.write("Long file name.wav", b"x").unwrap();
    assert_eq!(names(&v, ""), ["Long file name.wav"]);
}

#[test]
fn looping_or_broken_chains_are_errors() {
    let mut img = disk();
    let mut v = Volume::open(&mut img).unwrap();
    v.write("loop.bin", &pattern(3 * 2048, 0)).unwrap();
    v.write("other.bin", b"ok").unwrap();
    let chain = v.chain(v.find("loop.bin").unwrap().1.cluster).unwrap();
    assert_eq!(chain.len(), 3);
    // Last cluster points back to the first: a loop.
    v.fat_set(chain[2], chain[0]);
    let corrupt = Error::CorruptChain { cluster: chain[0] };
    assert_eq!(v.read("loop.bin"), Err(corrupt.clone()));
    let before = v.disk.to_vec();
    assert_eq!(v.write("loop.bin", b"new"), Err(corrupt.clone()));
    assert_eq!(v.remove("loop.bin"), Err(corrupt.clone()));
    assert_eq!(first_change(v.disk, &before), None);
    // A link outside the volume, one to a free cluster, a chain shorter than the size.
    v.fat_set(chain[2], 0xFFF0);
    assert_eq!(v.read("loop.bin"), Err(corrupt.clone()));
    v.fat_set(chain[1], FAT_FREE);
    assert_eq!(v.read("loop.bin"), Err(corrupt.clone()));
    v.fat_set(chain[0], FAT_EOC);
    assert_eq!(v.read("loop.bin"), Err(corrupt));
    assert_eq!(v.read("other.bin").unwrap(), b"ok");
}

#[test]
fn bad_names_and_paths_are_rejected() {
    let mut img = disk();
    let mut v = Volume::open(&mut img).unwrap();
    v.write("file.bin", b"x").unwrap();
    v.create_dir("dir").unwrap();
    let before = v.disk.to_vec();
    for bad in ["a?b", "a:b", "x*", "tab\t", "dot.", "space ", ".", ""] {
        assert!(
            matches!(v.write(bad, b"x"), Err(Error::InvalidName { .. })),
            "{bad:?}"
        );
    }
    assert!(matches!(
        v.write(&"x".repeat(256), b"x"),
        Err(Error::NameTooLong { units: 256, .. })
    ));
    assert_eq!(
        v.write("missing/a.bin", b"x"),
        Err(Error::NotFound {
            path: "missing".into()
        })
    );
    assert_eq!(
        v.write("file.bin/a.bin", b"x"),
        Err(Error::NotADirectory {
            path: "file.bin".into()
        })
    );
    assert_eq!(
        v.write("DIR", b"x"),
        Err(Error::IsADirectory { path: "DIR".into() })
    );
    assert_eq!(
        v.read("dir"),
        Err(Error::IsADirectory { path: "dir".into() })
    );
    assert_eq!(
        v.create_dir("FILE.BIN"),
        Err(Error::AlreadyExists {
            path: "FILE.BIN".into()
        })
    );
    assert_eq!(
        v.list("file.bin"),
        Err(Error::NotADirectory {
            path: "file.bin".into()
        })
    );
    assert_eq!(first_change(v.disk, &before), None);
}

#[test]
fn nested_directories_link_back_to_their_parent() {
    let mut img = disk();
    let mut v = Volume::open(&mut img).unwrap();
    v.create_dir("A long dir").unwrap();
    v.create_dir("A long dir/Inner").unwrap();
    v.write("A long dir/Inner/f.txt", b"deep").unwrap();
    assert_eq!(v.read("/a long dir//inner/F.TXT").unwrap(), b"deep");
    let outer = v.find("A long dir").unwrap().1;
    let inner = v.find("A long dir/Inner").unwrap().1;
    let all = v.scan(Dir::Sub(inner.cluster)).unwrap();
    assert_eq!(
        (all[0].cluster, all[1].cluster),
        (inner.cluster, outer.cluster)
    );
    let top = v.scan(Dir::Sub(outer.cluster)).unwrap();
    assert_eq!(
        top[1].cluster, 0,
        "`..` of a top-level directory is cluster 0"
    );
    assert_eq!(names(&v, "A long dir"), ["Inner"]);
    assert_eq!(v.list("A long dir/Inner").unwrap()[0].size, 4);
}

#[test]
fn usage_reads_size_and_free_space_without_a_mutable_image() {
    let mut img = disk();
    let before = usage(&img).unwrap();
    let (free, cluster) = {
        let v = Volume::open(&mut img).unwrap();
        (v.free_bytes(), v.cluster_bytes())
    };
    assert_eq!(before.free_bytes, free);
    assert_eq!(before.cluster_bytes, cluster);
    assert!(before.total_bytes >= before.free_bytes);
    let mut v = Volume::open(&mut img).unwrap();
    v.write("A.BIN", &pattern(3 * cluster + 1, 7)).unwrap();
    let after = usage(&img).unwrap();
    assert_eq!(after.free_bytes, before.free_bytes - 4 * cluster as u64);
    assert_eq!(after.total_bytes, before.total_bytes);
    assert!(usage(&[0u8; 1024]).is_err());
}
