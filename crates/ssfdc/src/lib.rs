//! `SmartMedia` (`SSFDC`) physical-format writer and reader for small-page NAND images.
//!
//! A raw image is a sequence of physical blocks, each made of `pages_per_block`
//! pages. A page is 512 data bytes followed by a 16-byte spare area (528 bytes).
//! Physical blocks are grouped into zones; each zone maps `log_blocks_per_zone`
//! logical blocks onto its physical blocks.
//!
//! The spare layout, block address field and ECC follow the classic Toshiba
//! `SmartMedia` scheme byte for byte.

use thiserror::Error;

/// Data bytes per page.
pub const PAGE_DATA: usize = 512;
/// Spare bytes per page.
pub const PAGE_SPARE: usize = 16;
/// Raw bytes per page (data followed by spare).
pub const PAGE_RAW: usize = PAGE_DATA + PAGE_SPARE;

/// Largest logical-block count a zone can address: the block address field
/// carries 10 bits of logical block number.
const MAX_LOG_BLOCKS_PER_ZONE: u32 = 1024;

/// Physical layout of a `SmartMedia` image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    /// Number of zones.
    pub zones: u32,
    /// Physical blocks per zone.
    pub phys_blocks_per_zone: u32,
    /// Logical blocks per zone.
    pub log_blocks_per_zone: u32,
    /// Pages in each block.
    pub pages_per_block: u32,
}

impl Geometry {
    /// 32 MB `SmartMedia`: 2 zones, 1024/1000 blocks, 32 pages per block (NAND ID EC 75).
    pub const SM_32MB: Geometry = Geometry {
        zones: 2,
        phys_blocks_per_zone: 1024,
        log_blocks_per_zone: 1000,
        pages_per_block: 32,
    };

    /// 64 MB `SmartMedia`: 4 zones, 1024/1000 blocks, 32 pages per block (NAND ID EC 76).
    pub const SM_64MB: Geometry = Geometry {
        zones: 4,
        phys_blocks_per_zone: 1024,
        log_blocks_per_zone: 1000,
        pages_per_block: 32,
    };

    /// Returns the standard geometry whose logical image has exactly `bytes` bytes.
    #[must_use]
    pub fn for_logical_size(bytes: usize) -> Option<Geometry> {
        [Self::SM_32MB, Self::SM_64MB]
            .into_iter()
            .find(|geo| geo.logical_bytes() == bytes)
    }

    /// Returns the standard geometry whose raw image (data and spare areas) has exactly `bytes`
    /// bytes: the geometry of a NAND array as the bus sees it.
    #[must_use]
    pub fn for_raw_size(bytes: usize) -> Option<Geometry> {
        [Self::SM_32MB, Self::SM_64MB]
            .into_iter()
            .find(|geo| geo.raw_bytes() == bytes)
    }

    /// Logical bytes per block (pages times 512).
    #[must_use]
    pub const fn block_bytes(&self) -> usize {
        self.pages_per_block as usize * PAGE_DATA
    }

    /// Logical bytes in the whole image (zones times logical blocks times block bytes).
    #[must_use]
    pub const fn logical_bytes(&self) -> usize {
        self.zones as usize * self.log_blocks_per_zone as usize * self.block_bytes()
    }

    /// Raw bytes in the whole image, including spare areas.
    #[must_use]
    pub const fn raw_bytes(&self) -> usize {
        self.zones as usize
            * self.phys_blocks_per_zone as usize
            * self.pages_per_block as usize
            * PAGE_RAW
    }

    /// Checks that logical blocks plus `reserved` leading physical blocks fit in a zone.
    fn check(&self, reserved: u32) -> Result<(), SsfdcError> {
        let reason = if self.zones == 0 || self.pages_per_block == 0 {
            "zones and pages_per_block must be non-zero"
        } else if self.log_blocks_per_zone == 0 {
            "log_blocks_per_zone must be non-zero"
        } else if self.log_blocks_per_zone > MAX_LOG_BLOCKS_PER_ZONE {
            "log_blocks_per_zone exceeds the 10-bit block address field"
        } else if self.log_blocks_per_zone + reserved > self.phys_blocks_per_zone {
            "logical blocks do not fit in the physical blocks of a zone"
        } else {
            return Ok(());
        };
        Err(SsfdcError::InvalidGeometry { reason })
    }
}

/// Result of ECC checking or correcting one 256-byte half of a page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EccStatus {
    /// Data and stored ECC agree.
    Clean,
    /// A single data bit was flipped back; `byte` is 0..256 and `bit` is 0..8.
    Corrected { byte: u8, bit: u8 },
    /// The data is intact but the stored ECC has a single flipped bit.
    EccCodeError,
    /// The error pattern cannot be corrected.
    Uncorrectable,
}

/// Parity of the bits of `x`, as 0 or 1.
const fn parity(x: u8) -> u8 {
    (x.count_ones() & 1) as u8
}

/// Builds the classic `SmartMedia` per-byte ECC lookup table at compile time.
const fn build_table() -> [u8; 256] {
    let mut table = [0u8; 256];
    let mut v = 0;
    while v < 256 {
        let b = v as u8;
        table[v] = parity(b & 0x55)
            | (parity(b & 0xAA) << 1)
            | (parity(b & 0x33) << 2)
            | (parity(b & 0xCC) << 3)
            | (parity(b & 0x0F) << 4)
            | (parity(b & 0xF0) << 5)
            | (parity(b) << 6);
        v += 1;
    }
    table
}

const TABLE: [u8; 256] = build_table();

/// Computes the 3-byte ECC of one 256-byte half of a page.
#[must_use]
pub fn ecc256(data: &[u8; 256]) -> [u8; 3] {
    let mut reg1 = 0u8;
    let mut reg2 = 0u8;
    let mut reg3 = 0u8;
    for (i, &byte) in data.iter().enumerate() {
        let a = TABLE[usize::from(byte)];
        reg1 ^= a & 0x3F;
        if a & 0x40 != 0 {
            reg3 ^= i as u8;
            reg2 ^= !(i as u8);
        }
    }

    let mut ecc = [0u8; 3];
    let mut a = 0x80u8;
    let mut b = 0x80u8;
    for _ in 0..4 {
        if reg3 & a != 0 {
            ecc[1] |= b;
        }
        if reg2 & a != 0 {
            ecc[1] |= b >> 1;
        }
        b >>= 2;
        a >>= 1;
    }
    b = 0x80;
    for _ in 0..4 {
        if reg3 & a != 0 {
            ecc[0] |= b;
        }
        if reg2 & a != 0 {
            ecc[0] |= b >> 1;
        }
        b >>= 2;
        a >>= 1;
    }
    ecc[0] = !ecc[0];
    ecc[1] = !ecc[1];
    ecc[2] = (!reg1 << 2) | 0x03;
    ecc
}

/// Gathers bits 7, 5, 3 and 1 of `x` into bits 3, 2, 1 and 0 of the result.
const fn gather_odd_bits(x: u8) -> u8 {
    (((x >> 7) & 1) << 3) | (((x >> 5) & 1) << 2) | (((x >> 3) & 1) << 1) | ((x >> 1) & 1)
}

/// Checks `data` against `stored` ECC and corrects a single-bit data error in place.
///
/// `calc` is the ECC of `data` as it currently is, normally from [`ecc256`].
#[must_use]
pub fn correct256(data: &mut [u8; 256], stored: &[u8; 3], calc: &[u8; 3]) -> EccStatus {
    let x0 = calc[0] ^ stored[0];
    let x1 = calc[1] ^ stored[1];
    let x2 = calc[2] ^ stored[2];

    if x0 == 0 && x1 == 0 && x2 == 0 {
        return EccStatus::Clean;
    }
    if ((x1 ^ (x1 >> 1)) & 0x55) == 0x55
        && ((x0 ^ (x0 >> 1)) & 0x55) == 0x55
        && ((x2 ^ (x2 >> 1)) & 0x54) == 0x54
    {
        let byte = (gather_odd_bits(x1) << 4) | gather_odd_bits(x0);
        let bit = (((x2 >> 7) & 1) << 2) | (((x2 >> 5) & 1) << 1) | ((x2 >> 3) & 1);
        data[usize::from(byte)] ^= 1 << bit;
        return EccStatus::Corrected { byte, bit };
    }
    if (x0.count_ones() + x1.count_ones() + x2.count_ones()) == 1 {
        EccStatus::EccCodeError
    } else {
        EccStatus::Uncorrectable
    }
}

/// Builds the 16-bit block address field for logical block `lba` (0..1024).
///
/// The field is `0x1000 | (lba << 1) | p`, where `p` makes the total number of
/// set bits even.
#[must_use]
pub fn block_address_field(lba: u16) -> u16 {
    let lba = lba & 0x7FF;
    let p = u16::from(lba.count_ones().is_multiple_of(2));
    0x1000 | (lba << 1) | p
}

/// Parses one copy of the block address field into a logical block number.
///
/// Returns `None` when bit 12 is clear or the total number of set bits is odd.
#[must_use]
pub fn parse_block_address(hi: u8, lo: u8) -> Option<u16> {
    let field = u16::from_be_bytes([hi, lo]);
    if field & 0x1000 == 0 || !field.count_ones().is_multiple_of(2) {
        return None;
    }
    Some((field & 0x07FF) >> 1)
}

/// The standard 110-byte `SmartMedia` Card Information Structure (public SSFDC constant).
pub const STANDARD_CIS: [u8; 110] = [
    0x01, 0x03, 0xd9, 0x01, 0xff, 0x18, 0x02, 0xdf, 0x01, 0x20, 0x04, 0x00, 0x00, 0x00, 0x00, 0x21,
    0x02, 0x04, 0x01, 0x22, 0x02, 0x01, 0x01, 0x22, 0x03, 0x02, 0x04, 0x07, 0x1a, 0x05, 0x01, 0x03,
    0x00, 0x02, 0x0f, 0x1b, 0x08, 0xc0, 0xc0, 0xa1, 0x01, 0x55, 0x08, 0x00, 0x20, 0x1b, 0x0a, 0xc1,
    0x41, 0x99, 0x01, 0x55, 0x64, 0xf0, 0xff, 0xff, 0x20, 0x1b, 0x0c, 0x82, 0x41, 0x18, 0xea, 0x61,
    0xf0, 0x01, 0x07, 0xf6, 0x03, 0x01, 0xee, 0x1b, 0x0c, 0x83, 0x41, 0x18, 0xea, 0x61, 0x70, 0x01,
    0x07, 0x76, 0x03, 0x01, 0xee, 0x15, 0x14, 0x05, 0x00, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20,
    0x00, 0x20, 0x20, 0x20, 0x20, 0x00, 0x30, 0x2e, 0x30, 0x00, 0xff, 0x14, 0x00, 0xff,
];

/// First ten data bytes that the target firmware looks for at offset 0x000 or 0x100 of a CIS block.
const CIS_SIGNATURE: [u8; 10] = [0x01, 0x03, 0xD9, 0x01, 0xFF, 0x18, 0x02, 0xDF, 0x01, 0x20];

/// Options for [`format`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FormatOptions {
    /// Reserve physical block 0 of zone 0 (later used for a CIS block).
    ///
    /// When set, logical block `lba` of zone 0 is written to physical block `lba + 1`.
    pub skip_first_physical_block: bool,
    /// Write a `SmartMedia` CIS block into physical block 0 of zone 0.
    ///
    /// The CIS block is laid out as [`STANDARD_CIS`] at data offsets 0x000 and 0x100 of
    /// page 0, with block address field 0x0000 in the spare. This implies
    /// `skip_first_physical_block`: data blocks of zone 0 start at physical block 1
    /// whether or not that flag is also set.
    pub write_cis: bool,
}

/// Errors from formatting or reading `SmartMedia` images.
#[derive(Debug, Error)]
pub enum SsfdcError {
    /// The logical image length does not match the geometry.
    #[error("logical image is {actual} bytes, geometry requires {expected}")]
    WrongLogicalSize { expected: usize, actual: usize },
    /// The raw image length does not match the geometry.
    #[error("raw image is {actual} bytes, geometry requires {expected}")]
    WrongRawSize { expected: usize, actual: usize },
    /// Two physical blocks in one zone claim the same logical block.
    #[error("zone {zone} maps logical block {lba} to more than one physical block")]
    DuplicateLba { zone: u32, lba: u16 },
    /// The geometry cannot describe a valid `SmartMedia` layout.
    #[error("invalid geometry: {reason}")]
    InvalidGeometry { reason: &'static str },
    /// A logical block that has to change has no physical block to rewrite in place.
    #[error("zone {zone} has no physical block for logical block {lba}")]
    UnmappedBlock { zone: u32, lba: u16 },
}

/// Statistics gathered by [`read_logical`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadReport {
    /// ECC halves in which a single data bit was corrected.
    pub corrected: usize,
    /// ECC halves that could not be corrected.
    pub uncorrectable: usize,
    /// Logical blocks with no matching physical data block; filled with 0xFF.
    pub missing_blocks: usize,
}

/// Builds the 16-byte spare area for one page. `address` is the block address field
/// (`0x0000` for the CIS block, [`block_address_field`] for a data block).
fn build_spare(address: u16, page: &[u8]) -> [u8; PAGE_SPARE] {
    let mut spare = [0xFFu8; PAGE_SPARE];
    let [hi, lo] = address.to_be_bytes();
    spare[6] = hi;
    spare[7] = lo;
    spare[11] = hi;
    spare[12] = lo;

    let lower: &[u8; 256] = page[..256].try_into().expect("page half is 256 bytes");
    let upper: &[u8; 256] = page[256..PAGE_DATA]
        .try_into()
        .expect("page half is 256 bytes");
    spare[13..16].copy_from_slice(&ecc256(lower));
    spare[8..11].copy_from_slice(&ecc256(upper));
    spare
}

/// Builds the raw 528-byte page 0 of the CIS block.
fn cis_page() -> [u8; PAGE_RAW] {
    let cis_len = STANDARD_CIS.len();
    let mut data = [0u8; PAGE_DATA];
    data[..cis_len].copy_from_slice(&STANDARD_CIS);
    data[256..256 + cis_len].copy_from_slice(&STANDARD_CIS);
    let mut raw = [0xFFu8; PAGE_RAW];
    raw[..PAGE_DATA].copy_from_slice(&data);
    raw[PAGE_DATA..].copy_from_slice(&build_spare(0x0000, &data));
    raw
}

/// Lays `logical` out as a raw `SmartMedia` image.
///
/// Logical block `L` goes to zone `L / log_blocks_per_zone`, physical block
/// `zone * phys_blocks_per_zone + lba` (plus one in zone 0 when
/// `opts.skip_first_physical_block` or `opts.write_cis` is set). Every page of a
/// data block gets its data and a spare area with the block address and ECC. With
/// `opts.write_cis`, physical block 0 of zone 0 carries the CIS block (see
/// [`FormatOptions::write_cis`]). All other physical blocks stay erased (0xFF).
///
/// # Errors
///
/// Returns [`SsfdcError::WrongLogicalSize`] if `logical.len()` is not
/// `geo.logical_bytes()`, and [`SsfdcError::InvalidGeometry`] if the geometry
/// does not fit.
pub fn format(logical: &[u8], geo: Geometry, opts: &FormatOptions) -> Result<Vec<u8>, SsfdcError> {
    let reserved = u32::from(opts.skip_first_physical_block || opts.write_cis);
    geo.check(reserved)?;
    let expected = geo.logical_bytes();
    if logical.len() != expected {
        return Err(SsfdcError::WrongLogicalSize {
            expected,
            actual: logical.len(),
        });
    }

    let pages = geo.pages_per_block as usize;
    let block_bytes = geo.block_bytes();
    let phys_per_zone = geo.phys_blocks_per_zone as usize;
    let log_per_zone = geo.log_blocks_per_zone as usize;
    let mut raw = vec![0xFFu8; geo.raw_bytes()];

    for zone in 0..geo.zones as usize {
        let zone_reserved = if zone == 0 { reserved as usize } else { 0 };
        for lba in 0..log_per_zone {
            let logical_index = zone * log_per_zone + lba;
            let phys_block = zone * phys_per_zone + zone_reserved + lba;
            let block_src =
                &logical[logical_index * block_bytes..(logical_index + 1) * block_bytes];
            for (page, page_data) in block_src.chunks_exact(PAGE_DATA).enumerate() {
                let base = (phys_block * pages + page) * PAGE_RAW;
                raw[base..base + PAGE_DATA].copy_from_slice(page_data);
                let spare = build_spare(block_address_field(lba as u16), page_data);
                raw[base + PAGE_DATA..base + PAGE_RAW].copy_from_slice(&spare);
            }
        }
    }
    if opts.write_cis {
        // Physical block 0 of zone 0; its other pages stay erased.
        raw[..PAGE_RAW].copy_from_slice(&cis_page());
    }
    Ok(raw)
}

/// Extracts the logical block number from the spare area of a block's first page.
///
/// Returns `None` if the block is not a valid data block: the data or block
/// status is not 0xFF, or neither copy of the block address field parses. An
/// erased copy (0xFF 0xFF) is skipped, because it would otherwise parse as
/// logical block 1023. A CIS block carries 0x0000 in both copies; that is not a
/// data block, so it is skipped explicitly.
fn block_lba(spare: &[u8]) -> Option<u16> {
    if spare[4] != 0xFF || spare[5] != 0xFF {
        return None;
    }
    if [spare[6], spare[7]] == [0, 0] && [spare[11], spare[12]] == [0, 0] {
        return None;
    }
    [(6, 7), (11, 12)].into_iter().find_map(|(hi, lo)| {
        let (hi, lo) = (spare[hi], spare[lo]);
        if hi == 0xFF && lo == 0xFF {
            None
        } else {
            parse_block_address(hi, lo)
        }
    })
}

/// Returns the physical block index of the `SmartMedia` CIS block in zone 0, if any.
///
/// Mirrors the target firmware's check. Page 0 of each zone-0 block is examined:
/// its spare data status byte (`spare[4]`) must have more than four bits set, and
/// the first ten data bytes must equal the CIS signature at offset 0x000 or 0x100.
/// Returns `None` if `raw` does not match the geometry.
#[must_use]
pub fn find_cis(raw: &[u8], geo: Geometry) -> Option<u32> {
    if geo.check(0).is_err() || raw.len() != geo.raw_bytes() {
        return None;
    }
    let block_raw = geo.pages_per_block as usize * PAGE_RAW;
    (0..geo.phys_blocks_per_zone as usize)
        .find(|&phys| {
            let page = &raw[phys * block_raw..phys * block_raw + PAGE_RAW];
            let (data, spare) = page.split_at(PAGE_DATA);
            spare[4].count_ones() > 4
                && [0usize, 0x100].into_iter().any(|off| {
                    data[off..off + CIS_SIGNATURE.len()] == CIS_SIGNATURE
                })
        })
        .map(|phys| phys as u32)
}

/// Corrects one 256-byte half in `buf` using its stored ECC and records the outcome.
fn recover_half(buf: &mut [u8; 256], stored: &[u8], report: &mut ReadReport) {
    let stored: &[u8; 3] = stored.try_into().expect("ECC is 3 bytes");
    let calc = ecc256(buf);
    match correct256(buf, stored, &calc) {
        EccStatus::Corrected { .. } => report.corrected += 1,
        EccStatus::Uncorrectable => report.uncorrectable += 1,
        EccStatus::Clean | EccStatus::EccCodeError => {}
    }
}

/// The physical block holding each logical block of `zone`, by scanning the first spare area of
/// every physical block of the zone.
///
/// # Errors
///
/// [`SsfdcError::DuplicateLba`] when two physical blocks claim the same logical block.
fn zone_owners(raw: &[u8], geo: Geometry, zone: usize) -> Result<Vec<Option<usize>>, SsfdcError> {
    let phys_per_zone = geo.phys_blocks_per_zone as usize;
    let log_per_zone = geo.log_blocks_per_zone as usize;
    let block_raw = geo.pages_per_block as usize * PAGE_RAW;
    let mut owner: Vec<Option<usize>> = vec![None; log_per_zone];
    for phys in zone * phys_per_zone..(zone + 1) * phys_per_zone {
        let first_spare = phys * block_raw + PAGE_DATA;
        let Some(lba) = block_lba(&raw[first_spare..first_spare + PAGE_SPARE]) else {
            continue;
        };
        let lba = usize::from(lba);
        if lba >= log_per_zone {
            continue;
        }
        if owner[lba].is_some() {
            return Err(SsfdcError::DuplicateLba {
                zone: zone as u32,
                lba: lba as u16,
            });
        }
        owner[lba] = Some(phys);
    }
    Ok(owner)
}

/// Reads a raw `SmartMedia` image back into its logical bytes.
///
/// Each zone is scanned for data blocks (see [`block_lba`]). Every page of a
/// found block is ECC-checked and single-bit errors are corrected. Logical
/// blocks with no data block are filled with 0xFF and counted in
/// [`ReadReport::missing_blocks`].
///
/// # Errors
///
/// Returns [`SsfdcError::WrongRawSize`] if `raw.len()` is not `geo.raw_bytes()`,
/// [`SsfdcError::DuplicateLba`] if two physical blocks in a zone claim the same
/// logical block, and [`SsfdcError::InvalidGeometry`] if the geometry does not fit.
pub fn read_logical(raw: &[u8], geo: Geometry) -> Result<(Vec<u8>, ReadReport), SsfdcError> {
    geo.check(0)?;
    let expected = geo.raw_bytes();
    if raw.len() != expected {
        return Err(SsfdcError::WrongRawSize {
            expected,
            actual: raw.len(),
        });
    }

    let pages = geo.pages_per_block as usize;
    let block_bytes = geo.block_bytes();
    let log_per_zone = geo.log_blocks_per_zone as usize;
    let block_raw = pages * PAGE_RAW;
    let mut logical = vec![0xFFu8; geo.logical_bytes()];
    let mut report = ReadReport::default();

    for zone in 0..geo.zones as usize {
        let owner = zone_owners(raw, geo, zone)?;
        for (lba, found) in owner.iter().enumerate() {
            let Some(phys) = *found else {
                report.missing_blocks += 1;
                continue;
            };
            let logical_index = zone * log_per_zone + lba;
            let dst_block = logical_index * block_bytes;
            for page in 0..pages {
                let base = phys * block_raw + page * PAGE_RAW;
                let page_raw = &raw[base..base + PAGE_RAW];
                let dst = dst_block + page * PAGE_DATA;
                let out = &mut logical[dst..dst + PAGE_DATA];

                let mut lower = [0u8; 256];
                lower.copy_from_slice(&page_raw[..256]);
                recover_half(
                    &mut lower,
                    &page_raw[PAGE_DATA + 13..PAGE_DATA + 16],
                    &mut report,
                );
                out[..256].copy_from_slice(&lower);

                let mut upper = [0u8; 256];
                upper.copy_from_slice(&page_raw[256..PAGE_DATA]);
                recover_half(
                    &mut upper,
                    &page_raw[PAGE_DATA + 8..PAGE_DATA + 11],
                    &mut report,
                );
                out[256..].copy_from_slice(&upper);
            }
        }
    }
    Ok((logical, report))
}

/// Rewrites, in place, the logical blocks of `raw` whose data differs from `logical`: each changed
/// block is written into the physical block that already holds it, every page with its data and a
/// fresh spare area (same block address, new ECC). Unchanged blocks are not touched. Returns the
/// number of blocks rewritten.
///
/// The logical-to-physical mapping is kept on purpose: a running firmware driver may hold the
/// mapping table it built when it scanned the card, so data moved to another physical block (as a
/// real write would) could leave it reading the old copy. The rewrite also skips the erase/program
/// cycle of a real chip and its bit rules: it edits the stored image, it does not emulate a write.
///
/// Every changed block is checked before anything is written, so on error `raw` is unchanged.
/// A logical block with no physical block is an error rather than a reason to claim a free one:
/// [`format`] maps every logical block and a `SmartMedia` write moves a block to another physical
/// block rather than dropping it, so an unmapped block means `raw` is caught in the middle of a
/// driver operation or is not an image this should edit. Unmapped blocks whose data does not
/// change (still all 0xFF) are fine. A block move caught half-way shows up as
/// [`SsfdcError::DuplicateLba`], also before anything is written.
///
/// # Errors
///
/// As [`read_logical`]; [`SsfdcError::WrongLogicalSize`] when `logical` does not match the
/// geometry; [`SsfdcError::UnmappedBlock`] when a logical block whose data changes has no physical
/// block.
pub fn write_logical_in_place(
    raw: &mut [u8],
    geo: Geometry,
    logical: &[u8],
) -> Result<usize, SsfdcError> {
    let (current, _) = read_logical(raw, geo)?;
    if logical.len() != current.len() {
        return Err(SsfdcError::WrongLogicalSize {
            expected: current.len(),
            actual: logical.len(),
        });
    }
    let block_bytes = geo.block_bytes();
    let log_per_zone = geo.log_blocks_per_zone as usize;
    let block_raw = geo.pages_per_block as usize * PAGE_RAW;

    // (physical block, logical block within its zone, logical byte offset) of every change.
    let mut changes = Vec::new();
    for zone in 0..geo.zones as usize {
        let owner = zone_owners(raw, geo, zone)?;
        for (lba, phys) in owner.into_iter().enumerate() {
            let start = (zone * log_per_zone + lba) * block_bytes;
            let range = start..start + block_bytes;
            if logical[range.clone()] == current[range] {
                continue;
            }
            let phys = phys.ok_or(SsfdcError::UnmappedBlock {
                zone: zone as u32,
                lba: lba as u16,
            })?;
            changes.push((phys, lba as u16, start));
        }
    }

    for &(phys, lba, start) in &changes {
        let address = block_address_field(lba);
        let block = &logical[start..start + block_bytes];
        for (page, data) in block.chunks_exact(PAGE_DATA).enumerate() {
            let base = phys * block_raw + page * PAGE_RAW;
            raw[base..base + PAGE_DATA].copy_from_slice(data);
            raw[base + PAGE_DATA..base + PAGE_RAW].copy_from_slice(&build_spare(address, data));
        }
    }
    Ok(changes.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small deterministic xorshift64 generator for test data.
    struct XorShift(u64);

    impl XorShift {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn fill(&mut self, buf: &mut [u8]) {
            for chunk in buf.chunks_mut(8) {
                let bytes = self.next_u64().to_le_bytes();
                chunk.copy_from_slice(&bytes[..chunk.len()]);
            }
        }

        fn half(&mut self) -> [u8; 256] {
            let mut buf = [0u8; 256];
            self.fill(&mut buf);
            buf
        }
    }

    #[test]
    fn table_matches_reference_prefix() {
        const EXPECTED: [u8; 32] = [
            0x00, 0x55, 0x56, 0x03, 0x59, 0x0c, 0x0f, 0x5a, 0x5a, 0x0f, 0x0c, 0x59, 0x03, 0x56,
            0x55, 0x00, 0x65, 0x30, 0x33, 0x66, 0x3c, 0x69, 0x6a, 0x3f, 0x3f, 0x6a, 0x69, 0x3c,
            0x66, 0x33, 0x30, 0x65,
        ];
        assert_eq!(TABLE[..32], EXPECTED);
    }

    #[test]
    fn ecc_of_erased_half_is_all_ones() {
        assert_eq!(ecc256(&[0xFF; 256]), [0xFF, 0xFF, 0xFF]);
    }

    #[test]
    fn single_bit_data_errors_are_corrected() {
        let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
        for _ in 0..200 {
            let original = rng.half();
            let stored = ecc256(&original);
            for bit_index in 0..2048usize {
                let byte = bit_index / 8;
                let bit = (bit_index % 8) as u8;
                let mut data = original;
                data[byte] ^= 1 << bit;
                let calc = ecc256(&data);
                let status = correct256(&mut data, &stored, &calc);
                assert_eq!(
                    status,
                    EccStatus::Corrected {
                        byte: byte as u8,
                        bit
                    },
                    "flip at byte {byte} bit {bit}"
                );
                assert_eq!(data, original);
            }
        }
    }

    #[test]
    fn single_bit_ecc_errors_are_reported_as_code_errors() {
        let mut rng = XorShift(0x0123_4567_89AB_CDEF);
        for _ in 0..50 {
            let original = rng.half();
            let good = ecc256(&original);
            for bit_index in 0..24usize {
                let mut stored = good;
                stored[bit_index / 8] ^= 1 << (bit_index % 8);
                let mut data = original;
                let calc = ecc256(&data);
                assert_eq!(
                    correct256(&mut data, &stored, &calc),
                    EccStatus::EccCodeError,
                    "ecc bit {bit_index}"
                );
                assert_eq!(data, original);
            }
        }
    }

    #[test]
    fn double_bit_errors_are_never_clean() {
        let mut rng = XorShift(0xDEAD_BEEF_CAFE_F00D);
        let mut uncorrectable = 0usize;
        let mut total = 0usize;
        for _ in 0..200 {
            let original = rng.half();
            let stored = ecc256(&original);
            for _ in 0..20 {
                let a = (rng.next_u64() % 2048) as usize;
                let mut b = (rng.next_u64() % 2048) as usize;
                if a == b {
                    b = (b + 1) % 2048;
                }
                let mut data = original;
                data[a / 8] ^= 1 << (a % 8);
                data[b / 8] ^= 1 << (b % 8);
                let calc = ecc256(&data);
                let status = correct256(&mut data, &stored, &calc);
                assert_ne!(status, EccStatus::Clean, "flips {a} and {b}");
                total += 1;
                if status == EccStatus::Uncorrectable {
                    uncorrectable += 1;
                }
            }
        }
        assert!(
            uncorrectable * 10 >= total * 9,
            "{uncorrectable} of {total}"
        );
    }

    #[test]
    fn block_address_field_has_even_parity_and_round_trips() {
        for lba in 0..1000u16 {
            let field = block_address_field(lba);
            assert_eq!(field.count_ones() % 2, 0, "lba {lba}");
            let [hi, lo] = field.to_be_bytes();
            assert_eq!(parse_block_address(hi, lo), Some(lba), "lba {lba}");
        }
    }

    #[test]
    fn block_address_known_values() {
        assert_eq!(block_address_field(0), 0x1001);
        assert_eq!(block_address_field(1), 0x1002);
        assert_eq!(block_address_field(3), 0x1007);
    }

    #[test]
    fn parse_rejects_odd_parity_and_missing_bit_12() {
        assert_eq!(parse_block_address(0x10, 0x03), None);
        assert_eq!(parse_block_address(0x10, 0x02), Some(1));
        assert_eq!(parse_block_address(0x00, 0x03), None);
    }

    #[test]
    fn sm_32mb_sizes() {
        assert_eq!(Geometry::SM_32MB.logical_bytes(), 32_768_000);
        assert_eq!(Geometry::SM_32MB.raw_bytes(), 34_603_008);
    }

    #[test]
    fn small_round_trip_with_duplicate_detection() {
        let geo = Geometry {
            zones: 1,
            phys_blocks_per_zone: 4,
            log_blocks_per_zone: 2,
            pages_per_block: 2,
        };
        let mut rng = XorShift(42);
        let mut logical = vec![0u8; geo.logical_bytes()];
        rng.fill(&mut logical);
        let raw = format(&logical, geo, &FormatOptions::default()).unwrap();
        let (back, report) = read_logical(&raw, geo).unwrap();
        assert_eq!(back, logical);
        assert_eq!(report, ReadReport::default());

        // Copy the data block for lba 0 onto physical block 3: now lba 0 is duplicated.
        let block_raw = geo.pages_per_block as usize * PAGE_RAW;
        let mut dup = raw.clone();
        dup.copy_within(0..block_raw, 3 * block_raw);
        assert!(matches!(
            read_logical(&dup, geo),
            Err(SsfdcError::DuplicateLba { zone: 0, lba: 0 })
        ));
    }

    /// Two zones of eight physical blocks for six logical ones, four pages per block.
    const SMALL: Geometry = Geometry {
        zones: 2,
        phys_blocks_per_zone: 8,
        log_blocks_per_zone: 6,
        pages_per_block: 4,
    };

    /// A formatted [`SMALL`] image with a CIS block and logical block 2 of zone 1 moved from its
    /// formatted place to physical block 15, so the mapping is not the identity.
    fn remapped_image() -> (Vec<u8>, Vec<u8>) {
        let geo = SMALL;
        let mut logical = vec![0u8; geo.logical_bytes()];
        XorShift(7).fill(&mut logical);
        let opts = FormatOptions {
            skip_first_physical_block: false,
            write_cis: true,
        };
        let mut raw = format(&logical, geo, &opts).unwrap();
        let block_raw = geo.pages_per_block as usize * PAGE_RAW;
        raw.copy_within(10 * block_raw..11 * block_raw, 15 * block_raw);
        raw[10 * block_raw..11 * block_raw].fill(0xFF);
        (raw, logical)
    }

    fn owners(raw: &[u8], geo: Geometry) -> Vec<Vec<Option<usize>>> {
        (0..geo.zones as usize)
            .map(|z| zone_owners(raw, geo, z).unwrap())
            .collect()
    }

    #[test]
    fn in_place_rewrite_changes_only_the_changed_blocks() {
        let geo = SMALL;
        let (mut raw, mut logical) = remapped_image();
        let before = raw.clone();
        let map = owners(&raw, geo);
        assert_eq!(map[1][2], Some(15));

        // One byte in zone 0's logical block 1 and a page in zone 1's (moved) logical block 2.
        let block = geo.block_bytes();
        logical[block + 700] ^= 0x5A;
        logical[(6 + 2) * block + 512..(6 + 2) * block + 1024].fill(0x33);
        assert_eq!(write_logical_in_place(&mut raw, geo, &logical).unwrap(), 2);

        let (back, report) = read_logical(&raw, geo).unwrap();
        assert_eq!(back, logical);
        assert_eq!(report, ReadReport::default(), "every page reads back clean");
        assert_eq!(owners(&raw, geo), map, "the mapping is kept");
        let block_raw = geo.pages_per_block as usize * PAGE_RAW;
        let changed: Vec<usize> = (0..raw.len() / block_raw)
            .filter(|&b| {
                raw[b * block_raw..(b + 1) * block_raw]
                    != before[b * block_raw..(b + 1) * block_raw]
            })
            .collect();
        // Logical block 1 of zone 0 sits after the CIS block; block 2 of zone 1 was moved to 15.
        assert_eq!(changed, [2, 15]);
        for (phys, lba) in [(2usize, 1u16), (15, 2)] {
            for page in 0..geo.pages_per_block as usize {
                let base = phys * block_raw + page * PAGE_RAW;
                let (data, spare) = raw[base..base + PAGE_RAW].split_at(PAGE_DATA);
                let [hi, lo] = block_address_field(lba).to_be_bytes();
                assert_eq!((spare[6], spare[7], spare[11], spare[12]), (hi, lo, hi, lo));
                assert_eq!(spare[13..16], ecc256(data[..256].try_into().unwrap()));
                assert_eq!(spare[8..11], ecc256(data[256..].try_into().unwrap()));
            }
        }

        // Writing the same image again changes nothing.
        let after = raw.clone();
        assert_eq!(write_logical_in_place(&mut raw, geo, &logical).unwrap(), 0);
        assert_eq!(raw, after);
    }

    #[test]
    fn in_place_rewrite_of_an_unmapped_block_is_an_error() {
        let geo = SMALL;
        let (mut raw, mut logical) = remapped_image();
        // Erase the physical block of zone 0's logical block 3: it reads as 0xFF.
        let block_raw = geo.pages_per_block as usize * PAGE_RAW;
        raw[4 * block_raw..5 * block_raw].fill(0xFF);
        let block = geo.block_bytes();
        logical[3 * block..4 * block].fill(0xFF);
        let (back, report) = read_logical(&raw, geo).unwrap();
        assert_eq!((back == logical, report.missing_blocks), (true, 1));

        // A change elsewhere is fine while the unmapped block stays as it reads.
        logical[0] ^= 1;
        assert_eq!(write_logical_in_place(&mut raw, geo, &logical).unwrap(), 1);

        // A change to the unmapped block fails before anything is written.
        let before = raw.clone();
        logical[1] ^= 1;
        logical[3 * block] = 0;
        assert!(matches!(
            write_logical_in_place(&mut raw, geo, &logical),
            Err(SsfdcError::UnmappedBlock { zone: 0, lba: 3 })
        ));
        assert_eq!(raw, before);

        assert!(matches!(
            write_logical_in_place(&mut raw, geo, &logical[1..]),
            Err(SsfdcError::WrongLogicalSize { .. })
        ));
    }

    #[test]
    fn wrong_sizes_are_rejected() {
        let geo = Geometry::SM_32MB;
        let short = vec![0u8; 10];
        assert!(matches!(
            format(&short, geo, &FormatOptions::default()),
            Err(SsfdcError::WrongLogicalSize { .. })
        ));
        assert!(matches!(
            read_logical(&short, geo),
            Err(SsfdcError::WrongRawSize { .. })
        ));
    }

    #[test]
    fn sm_64mb_sizes() {
        assert_eq!(Geometry::SM_64MB.logical_bytes(), 65_536_000);
        assert_eq!(Geometry::SM_64MB.raw_bytes(), 69_206_016);
    }

    #[test]
    fn for_logical_size_selects_standard_geometries() {
        assert_eq!(Geometry::for_logical_size(32_768_000), Some(Geometry::SM_32MB));
        assert_eq!(Geometry::for_logical_size(65_536_000), Some(Geometry::SM_64MB));
        assert_eq!(Geometry::for_logical_size(16_384_000), None);
        assert_eq!(Geometry::for_logical_size(0), None);
    }

    #[test]
    fn for_raw_size_selects_standard_geometries() {
        assert_eq!(Geometry::for_raw_size(Geometry::SM_32MB.raw_bytes()), Some(Geometry::SM_32MB));
        assert_eq!(Geometry::for_raw_size(69_206_016), Some(Geometry::SM_64MB));
        assert_eq!(Geometry::for_raw_size(65_536_000), None, "a logical size is not a raw size");
    }

    #[test]
    fn sm_64mb_round_trip() {
        let geo = Geometry::SM_64MB;
        let mut rng = XorShift(0xFACE_B00C_0064_0001);
        let mut logical = vec![0u8; geo.logical_bytes()];
        rng.fill(&mut logical);

        let raw = format(&logical, geo, &FormatOptions::default()).unwrap();
        assert_eq!(raw.len(), geo.raw_bytes());
        let (back, report) = read_logical(&raw, geo).unwrap();
        assert!(back == logical, "logical image mismatch");
        assert_eq!(report, ReadReport::default());
    }

    #[test]
    fn sm_32mb_round_trip() {
        let geo = Geometry::SM_32MB;
        let mut rng = XorShift(0x5EED_1234_ABCD_0001);
        let mut logical = vec![0u8; geo.logical_bytes()];
        rng.fill(&mut logical);

        let raw = format(&logical, geo, &FormatOptions::default()).unwrap();
        assert_eq!(raw.len(), geo.raw_bytes());
        let (back, report) = read_logical(&raw, geo).unwrap();
        assert!(back == logical, "logical image mismatch");
        assert_eq!(report, ReadReport::default());
    }

    #[test]
    fn sm_32mb_round_trip_with_skipped_first_block() {
        let geo = Geometry::SM_32MB;
        let opts = FormatOptions {
            skip_first_physical_block: true,
            ..FormatOptions::default()
        };
        let mut rng = XorShift(0x0BAD_F00D_1357_9BDF);
        let mut logical = vec![0u8; geo.logical_bytes()];
        rng.fill(&mut logical);

        let raw = format(&logical, geo, &opts).unwrap();
        // Physical block 0 must stay erased.
        assert!(
            raw[..geo.pages_per_block as usize * PAGE_RAW]
                .iter()
                .all(|&b| b == 0xFF)
        );
        let (back, report) = read_logical(&raw, geo).unwrap();
        assert!(back == logical, "logical image mismatch");
        assert_eq!(report, ReadReport::default());
    }

    #[test]
    fn single_flipped_data_bit_is_corrected_on_read() {
        let geo = Geometry::SM_32MB;
        let mut rng = XorShift(0x7777_1111_2222_3333);
        let mut logical = vec![0u8; geo.logical_bytes()];
        rng.fill(&mut logical);
        let mut raw = format(&logical, geo, &FormatOptions::default()).unwrap();

        // Flip one data bit in page 5 of physical block 7 (zone 0, lba 7).
        let page_base = (7 * geo.pages_per_block as usize + 5) * PAGE_RAW;
        raw[page_base + 100] ^= 0x10;

        let (back, report) = read_logical(&raw, geo).unwrap();
        assert_eq!(report.corrected, 1);
        assert_eq!(report.uncorrectable, 0);
        assert_eq!(report.missing_blocks, 0);
        assert!(back == logical, "logical image mismatch");
    }

    #[test]
    fn standard_cis_has_110_bytes_and_firmware_signature() {
        assert_eq!(STANDARD_CIS.len(), 110);
        assert_eq!(STANDARD_CIS[..10], CIS_SIGNATURE);
    }

    #[test]
    fn cis_block_is_written_as_specified_and_round_trips() {
        let geo = Geometry::SM_32MB;
        let opts = FormatOptions {
            write_cis: true,
            ..FormatOptions::default()
        };
        let mut rng = XorShift(0xC1C1_0032_0000_0001);
        let mut logical = vec![0u8; geo.logical_bytes()];
        rng.fill(&mut logical);

        let raw = format(&logical, geo, &opts).unwrap();
        assert_eq!(find_cis(&raw, geo), Some(0));

        // Page 0 data: CIS at 0x000 and 0x100, zeros elsewhere.
        let mut expected_data = [0u8; PAGE_DATA];
        expected_data[..110].copy_from_slice(&STANDARD_CIS);
        expected_data[256..366].copy_from_slice(&STANDARD_CIS);
        let data = &raw[..PAGE_DATA];
        assert!(data == expected_data, "CIS page data mismatch");

        // Page 0 spare: FF x6, block address copies 0x0000, ECC of each half.
        let lower: [u8; 256] = data[..256].try_into().unwrap();
        let upper: [u8; 256] = data[256..].try_into().unwrap();
        let (ecc_lower, ecc_upper) = (ecc256(&lower), ecc256(&upper));
        assert_eq!(ecc_lower, ecc_upper);
        let mut expected_spare = [
            0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0xFF, 0xFF,
            0xFF,
        ];
        expected_spare[8..11].copy_from_slice(&ecc_upper);
        expected_spare[13..16].copy_from_slice(&ecc_lower);
        assert!(raw[PAGE_DATA..PAGE_RAW] == expected_spare, "CIS spare mismatch");

        // Remaining pages of block 0 are erased.
        let block_raw = geo.pages_per_block as usize * PAGE_RAW;
        assert!(raw[PAGE_RAW..block_raw].iter().all(|&b| b == 0xFF));

        // Data starts at physical block 1 and the logical image reads back unchanged.
        let (back, report) = read_logical(&raw, geo).unwrap();
        assert!(back == logical, "logical image mismatch");
        assert_eq!(report, ReadReport::default());
    }

    #[test]
    fn write_cis_implies_skipped_first_block() {
        let geo = Geometry::SM_32MB;
        let logical = vec![0x3Cu8; geo.logical_bytes()];
        let skip = format(
            &logical,
            geo,
            &FormatOptions {
                skip_first_physical_block: true,
                ..FormatOptions::default()
            },
        )
        .unwrap();
        let cis = format(
            &logical,
            geo,
            &FormatOptions {
                write_cis: true,
                ..FormatOptions::default()
            },
        )
        .unwrap();
        let block_raw = geo.pages_per_block as usize * PAGE_RAW;
        assert_eq!(cis[block_raw..], skip[block_raw..]);
    }

    #[test]
    fn format_without_cis_has_no_cis_block() {
        let geo = Geometry::SM_32MB;
        let logical = vec![0u8; geo.logical_bytes()];
        let plain = format(&logical, geo, &FormatOptions::default()).unwrap();
        assert_eq!(find_cis(&plain, geo), None);
        let skip = format(
            &logical,
            geo,
            &FormatOptions {
                skip_first_physical_block: true,
                ..FormatOptions::default()
            },
        )
        .unwrap();
        assert_eq!(find_cis(&skip, geo), None);
    }

    #[test]
    fn find_cis_scans_zone_zero_and_accepts_either_signature_offset() {
        let geo = Geometry::SM_32MB;
        let block_raw = geo.pages_per_block as usize * PAGE_RAW;
        let mut raw = vec![0xFFu8; geo.raw_bytes()];
        assert_eq!(find_cis(&raw, geo), None);

        // Signature at offset 0x100 only, in physical block 5.
        raw[5 * block_raw + 0x100..5 * block_raw + 0x10A].copy_from_slice(&CIS_SIGNATURE);
        assert_eq!(find_cis(&raw, geo), Some(5));

        // A block with fewer than five set bits in spare[4] is not a CIS block.
        raw[5 * block_raw + PAGE_DATA + 4] = 0x0F;
        assert_eq!(find_cis(&raw, geo), None);

        // Zone 1 is not scanned.
        let zone1 = geo.phys_blocks_per_zone as usize * block_raw;
        raw[zone1..zone1 + CIS_SIGNATURE.len()].copy_from_slice(&CIS_SIGNATURE);
        assert_eq!(find_cis(&raw, geo), None);
    }

    #[test]
    fn cis_block_is_not_a_data_block() {
        let spare = {
            let mut s = [0xFFu8; PAGE_SPARE];
            s[6] = 0;
            s[7] = 0;
            s[11] = 0;
            s[12] = 0;
            s
        };
        assert_eq!(block_lba(&spare), None);
    }
}
