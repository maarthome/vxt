//! Formatting a new disk image: an MBR with one FAT16 partition, as a `CompactFlash` card for the
//! V-Synth XT's PC card slot is laid out.
//!
//! The partition starts at sector 32 (the internal disk's layout too), has one reserved sector,
//! two FATs, a 512-entry root directory, and the cluster size of the usual FAT16 table for its
//! size (2 KiB up to 128 MiB, 4 KiB up to 256 MiB, and so on to 32 KiB up to 2 GiB). The CHS fields
//! use 16 heads and 63 sectors per track, the translation an IDENTIFY of the emulated card reports.

use thiserror::Error;

use crate::{DIR_ENTRY, MAX_CLUSTERS, MIN_CLUSTERS, WRITE_DATE};

/// Bytes per sector.
const SECTOR: usize = 512;
/// First sector of the partition.
const PART_START: u32 = 32;
/// Reserved sectors at the start of the volume (the boot sector).
const RESERVED: u32 = 1;
/// FAT copies.
const FATS: u32 = 2;
/// Root directory entries.
const ROOT_ENTRIES: u32 = 512;
/// CHS translation of the partition table and the BPB.
const HEADS: u32 = 16;
const SPT: u32 = 63;
/// Smallest image [`format`] makes.
pub const MIN_FORMAT_BYTES: u64 = 8 << 20;
/// Largest image [`format`] makes: FAT16 with 32 KiB clusters ends near 2 GiB.
pub const MAX_FORMAT_BYTES: u64 = 2 << 30;
/// Characters a volume label may not contain.
const LABEL_FORBIDDEN: &[u8] = b"\"*+,./:;<=>?[\\]|";

/// Why [`format`] cannot make an image.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum FormatError {
    /// The size is not a whole number of 512-byte sectors.
    #[error("{0} bytes is not a whole number of 512-byte sectors")]
    NotWholeSectors(u64),
    /// The size is outside [`MIN_FORMAT_BYTES`]..=[`MAX_FORMAT_BYTES`].
    #[error("{0} bytes is outside the FAT16 card sizes ({MIN_FORMAT_BYTES} to {MAX_FORMAT_BYTES} bytes)")]
    BadSize(u64),
    /// The label is longer than 11 characters or has a character FAT labels cannot hold.
    #[error("invalid volume label {0:?}: at most 11 ASCII letters, digits, spaces and FAT name symbols")]
    BadLabel(String),
}

/// Sectors per cluster for a volume of `sectors` 512-byte sectors (the FAT16 table of the FAT
/// specification, which keeps the cluster count in the FAT16 range).
fn sectors_per_cluster(sectors: u32) -> u32 {
    match sectors {
        0..=32_680 => 2,
        32_681..=262_144 => 4,
        262_145..=524_288 => 8,
        524_289..=1_048_576 => 16,
        1_048_577..=2_097_152 => 32,
        _ => 64,
    }
}

/// The label as stored: upper case, padded with spaces to 11 bytes; `NO NAME` when empty.
fn label_bytes(label: &str) -> Result<[u8; 11], FormatError> {
    let bad = || FormatError::BadLabel(label.to_owned());
    let up = label.trim_end().to_ascii_uppercase();
    if up.len() > 11 || !up.bytes().all(|b| (0x20..0x7F).contains(&b) && !LABEL_FORBIDDEN.contains(&b)) {
        return Err(bad());
    }
    let mut out = *b"NO NAME    ";
    if !up.is_empty() {
        out = [b' '; 11];
        out[..up.len()].copy_from_slice(up.as_bytes());
    }
    Ok(out)
}

/// CHS bytes of a partition-table entry for sector `lba`, saturated past cylinder 1023.
fn chs(lba: u32) -> [u8; 3] {
    let c = lba / (HEADS * SPT);
    if c > 1023 {
        return [0xFE, 0xFF, 0xFF];
    }
    let h = (lba / SPT) % HEADS;
    let s = lba % SPT + 1;
    [h as u8, (s as u8) | ((c >> 2) as u8 & 0xC0), c as u8]
}

/// A volume serial number that depends only on the label and size (the format has no clock).
fn serial(label: &[u8; 11], size: u64) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    for b in label.iter().copied().chain(size.to_le_bytes()) {
        h = (h ^ u32::from(b)).wrapping_mul(0x0100_0193);
    }
    h
}

/// A new disk image of `size_bytes` bytes: an MBR and one empty FAT16 partition named `label`
/// (a volume label of at most 11 characters, stored in upper case; empty for none), as the
/// V-Synth XT's OS and desktop systems mount it. Sizes from [`MIN_FORMAT_BYTES`] to
/// [`MAX_FORMAT_BYTES`]; when a size would give more clusters than FAT16 allows, the partition
/// ends early and the last sectors of the image stay unused.
///
/// # Errors
/// [`FormatError`] for a size that is not whole sectors or out of range, or a bad label.
pub fn format(size_bytes: u64, label: &str) -> Result<Vec<u8>, FormatError> {
    if !size_bytes.is_multiple_of(SECTOR as u64) {
        return Err(FormatError::NotWholeSectors(size_bytes));
    }
    if !(MIN_FORMAT_BYTES..=MAX_FORMAT_BYTES).contains(&size_bytes) {
        return Err(FormatError::BadSize(size_bytes));
    }
    let label = label_bytes(label)?;
    let total = (size_bytes / SECTOR as u64) as u32;
    let mut vol = total - PART_START;
    let spc = sectors_per_cluster(vol);
    let root = ROOT_ENTRIES * DIR_ENTRY as u32 / SECTOR as u32;
    // FAT size: enough 2-byte entries for every cluster the rest of the volume can hold.
    let mut spf = 1;
    let mut clusters = loop {
        let clusters = (vol - RESERVED - FATS * spf - root) / spc;
        if (clusters + 2) * 2 <= spf * SECTOR as u32 {
            break clusters;
        }
        spf += 1;
    };
    if clusters as usize > MAX_CLUSTERS {
        // Too many clusters for FAT16: end the volume after the last one it can have.
        clusters = MAX_CLUSTERS as u32;
        vol = RESERVED + FATS * spf + root + clusters * spc;
    }
    debug_assert!((MIN_CLUSTERS..=MAX_CLUSTERS).contains(&(clusters as usize)));

    let mut img = vec![0u8; size_bytes as usize];
    // MBR: one active-less partition, type 0x06 (FAT16, 32 MiB and up) or 0x04 (smaller).
    let kind = if vol >= 65_536 { 0x06 } else { 0x04 };
    let e = 446;
    img[e + 1..e + 4].copy_from_slice(&chs(PART_START));
    img[e + 4] = kind;
    img[e + 5..e + 8].copy_from_slice(&chs(PART_START + vol - 1));
    img[e + 8..e + 12].copy_from_slice(&PART_START.to_le_bytes());
    img[e + 12..e + 16].copy_from_slice(&vol.to_le_bytes());
    img[510..512].copy_from_slice(&[0x55, 0xAA]);

    // Boot sector with the BPB.
    let b = PART_START as usize * SECTOR;
    let boot = &mut img[b..b + SECTOR];
    boot[..3].copy_from_slice(&[0xEB, 0x3C, 0x90]);
    boot[3..11].copy_from_slice(b"MSWIN4.1");
    boot[11..13].copy_from_slice(&(SECTOR as u16).to_le_bytes());
    boot[13] = spc as u8;
    boot[14..16].copy_from_slice(&(RESERVED as u16).to_le_bytes());
    boot[16] = FATS as u8;
    boot[17..19].copy_from_slice(&(ROOT_ENTRIES as u16).to_le_bytes());
    match u16::try_from(vol) {
        Ok(v) => boot[19..21].copy_from_slice(&v.to_le_bytes()),
        Err(_) => boot[32..36].copy_from_slice(&vol.to_le_bytes()),
    }
    boot[21] = 0xF8; // fixed disk
    boot[22..24].copy_from_slice(&(spf as u16).to_le_bytes());
    boot[24..26].copy_from_slice(&(SPT as u16).to_le_bytes());
    boot[26..28].copy_from_slice(&(HEADS as u16).to_le_bytes());
    boot[28..32].copy_from_slice(&PART_START.to_le_bytes()); // hidden sectors
    boot[36] = 0x80; // drive number
    boot[38] = 0x29; // extended boot signature
    boot[39..43].copy_from_slice(&serial(&label, size_bytes).to_le_bytes());
    boot[43..54].copy_from_slice(&label);
    boot[54..62].copy_from_slice(b"FAT16   ");
    boot[510..512].copy_from_slice(&[0x55, 0xAA]);

    // Both FATs: media byte and end-of-chain in entries 0 and 1, everything else free.
    for copy in 0..FATS {
        let f = b + ((RESERVED + copy * spf) as usize) * SECTOR;
        img[f..f + 4].copy_from_slice(&[0xF8, 0xFF, 0xFF, 0xFF]);
    }
    // The label as the root directory's first entry.
    if &label != b"NO NAME    " {
        let r = b + ((RESERVED + FATS * spf) as usize) * SECTOR;
        img[r..r + 11].copy_from_slice(&label);
        img[r + 11] = crate::ATTR_VOLUME;
        img[r + 24..r + 26].copy_from_slice(&WRITE_DATE.to_le_bytes());
    }
    Ok(img)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Error, Volume};

    const MIB: u64 = 1 << 20;

    fn u16_at(b: &[u8], o: usize) -> u16 {
        u16::from_le_bytes([b[o], b[o + 1]])
    }

    fn u32_at(b: &[u8], o: usize) -> u32 {
        u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
    }

    #[test]
    fn cluster_size_follows_the_fat16_table() {
        for (mib, cluster) in [(8, 1024), (16, 2048), (64, 2048), (128, 2048), (200, 4096), (256, 4096), (512, 8192), (1024, 16384), (2048, 32768)] {
            let mut img = format(mib * MIB, "").unwrap();
            assert_eq!(img.len() as u64, mib * MIB);
            let vol = Volume::open(&mut img).unwrap();
            assert_eq!(vol.cluster_bytes(), cluster, "{mib} MiB");
        }
    }

    #[test]
    fn fresh_card_is_empty_and_almost_all_free() {
        let mut img = format(256 * MIB, "vxt card").unwrap();
        // MBR: one FAT16 partition from sector 32 to the end.
        assert_eq!(u16_at(&img, 510), 0xAA55);
        assert_eq!(img[446 + 4], 0x06);
        assert_eq!(u32_at(&img, 446 + 8), 32);
        assert_eq!(u32_at(&img, 446 + 12), (256 * MIB / 512) as u32 - 32);
        // The label is in the BPB and in the root directory.
        let b = 32 * 512;
        assert_eq!(&img[b + 43..b + 54], b"VXT CARD   ");
        let vol = Volume::open(&mut img).unwrap();
        assert!(vol.list("/").unwrap().is_empty(), "the label entry is not a file");
        let free = vol.free_bytes();
        assert!(free > 255 * MIB && free < 256 * MIB, "{free}");
    }

    #[test]
    fn files_and_directories_round_trip_and_use_space() {
        let mut img = format(64 * MIB, "").unwrap();
        let mut vol = Volume::open(&mut img).unwrap();
        let free = vol.free_bytes();
        vol.create_dir("SONG.PRJ").unwrap();
        vol.create_dir("SONG.PRJ/PATCH").unwrap();
        let data: Vec<u8> = (0..100_000u32).map(|i| (i * 7) as u8).collect();
        vol.write("SONG.PRJ/PATCH/001 Long Name.p00", &data).unwrap();
        assert_eq!(vol.read("song.prj/patch/001 long name.P00").unwrap(), data);
        let cluster = vol.cluster_bytes() as u64;
        assert_eq!(vol.free_bytes(), free - 2 * cluster - 100_000u64.div_ceil(cluster) * cluster);
        let names: Vec<String> = vol.list("SONG.PRJ/PATCH").unwrap().into_iter().map(|e| e.name).collect();
        assert_eq!(names, ["001 Long Name.p00"]);
        vol.remove("SONG.PRJ/PATCH/001 Long Name.p00").unwrap();
        assert_eq!(vol.free_bytes(), free - 2 * cluster);
        assert_eq!(vol.read("SONG.PRJ/PATCH/001 Long Name.p00"), Err(Error::NotFound { path: "SONG.PRJ/PATCH/001 Long Name.p00".into() }));
    }

    #[test]
    fn two_gib_keeps_the_cluster_count_in_range() {
        let mut img = format(MAX_FORMAT_BYTES, "BIG").unwrap();
        let vol_sectors = u32_at(&img, 446 + 12);
        assert!(u64::from(vol_sectors + 32) * 512 <= MAX_FORMAT_BYTES);
        let vol = Volume::open(&mut img).unwrap();
        assert_eq!(vol.cluster_bytes(), 32 * 1024);
        assert_eq!(vol.free_bytes(), MAX_CLUSTERS as u64 * 32 * 1024);
    }

    #[test]
    fn small_card_uses_the_small_partition_type() {
        let img = format(MIN_FORMAT_BYTES, "").unwrap();
        assert_eq!(img[446 + 4], 0x04);
        // The volume is described by the 16-bit sector count.
        let b = 32 * 512;
        assert_eq!(u32::from(u16_at(&img, b + 19)), u32_at(&img, 446 + 12));
    }

    #[test]
    fn partition_table_chs_matches_the_translation() {
        assert_eq!(chs(32), [0, 33, 0]);
        assert_eq!(chs(16 * 63), [0, 1, 1]);
        assert_eq!(chs(1024 * 16 * 63), [0xFE, 0xFF, 0xFF]);
    }

    #[test]
    fn bad_sizes_and_labels_are_refused() {
        assert_eq!(format(64 * MIB + 1, ""), Err(FormatError::NotWholeSectors(64 * MIB + 1)));
        assert_eq!(format(4 * MIB, ""), Err(FormatError::BadSize(4 * MIB)));
        assert_eq!(format(MAX_FORMAT_BYTES + 512, ""), Err(FormatError::BadSize(MAX_FORMAT_BYTES + 512)));
        assert!(matches!(format(16 * MIB, "TWELVE CHARS"), Err(FormatError::BadLabel(_))));
        assert!(matches!(format(16 * MIB, "A/B"), Err(FormatError::BadLabel(_))));
        assert!(matches!(format(16 * MIB, "CAFÉ"), Err(FormatError::BadLabel(_))));
    }
}
