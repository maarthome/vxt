//! V-Synth `.p00` patch files: the 32-byte header plus the bit-packed patch body the OS keeps in
//! each user patch slot. Parsing, and the conversion between the file's body layout and the layout the
//! OS keeps in RAM; the worker writes the converted body with `synth_state::write_user_slot`.

use crate::synth_state;

/// Length of one patch body: the packed bytes the OS keeps per user patch slot.
pub const BODY_LEN: usize = 0x14FA;
/// Length of a `.p00` file: the 32-byte header plus the body.
pub const FILE_LEN: usize = 0x20 + BODY_LEN;

/// The 32-byte header of every `.p00` file: the format tags [`parse`] checks and the body length.
pub const HEADER: [u8; 0x20] = [
    0x00, 0x1E, b'S', b'V', b'D', b'0', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, //
    b'P', b'A', b'T', b'a', b'K', b'A', b'T', b'E', 0, 0, 0, 0x20, 0, 0, 0x14, 0xFA,
];

/// A whole `.p00` file for a patch slot's bytes (RAM layout), as the OS's PATCH Write saves it: the
/// header, then the body in file layout with byte 0 set to 1 (factory files have 0 there).
#[must_use]
pub fn slot_to_file(ram: &[u8; BODY_LEN]) -> Vec<u8> {
    let mut body = ram_to_file(ram);
    body[0] = 1;
    let mut file = Vec::with_capacity(FILE_LEN);
    file.extend_from_slice(&HEADER);
    file.extend_from_slice(&body);
    file
}

/// Bytes at the start of a body that are laid out the same in the file and in RAM.
pub const HEAD_LEN: usize = 230;
/// Number of zone records in a patch.
pub const ZONES: usize = 16;
/// Size of one zone record in the file.
pub const FILE_ZONE_LEN: usize = 78;
/// Size of one zone record in RAM: its file bytes followed by its tail.
pub const RAM_ZONE_LEN: usize = 82;
/// Size of the tail the file moves away from each zone record.
pub const TAIL_LEN: usize = RAM_ZONE_LEN - FILE_ZONE_LEN;
/// Where the file keeps the 16 tails, one after another.
pub const FILE_TAILS: usize = 5228;
/// End of the tails in the file; the bytes from here on are the same in both layouts.
pub const FILE_TAILS_END: usize = FILE_TAILS + ZONES * TAIL_LEN;
/// Where the block after the zone records starts in the file, and in RAM.
const FILE_MIDDLE: usize = HEAD_LEN + ZONES * FILE_ZONE_LEN;
const RAM_MIDDLE: usize = HEAD_LEN + ZONES * RAM_ZONE_LEN;

/// Convert a `.p00` file body to the layout the OS keeps in a patch slot.
///
/// The file packs the 16 zone records tight (78 bytes) and puts their 4-byte tails together at the
/// end; the OS keeps each tail right behind its record (82 bytes per zone). Writing the file body into
/// a slot as it is makes the patch play wrong.
#[must_use]
pub fn file_to_ram(body: &[u8; BODY_LEN]) -> [u8; BODY_LEN] {
    let mut ram = [0u8; BODY_LEN];
    ram[..HEAD_LEN].copy_from_slice(&body[..HEAD_LEN]);
    for z in 0..ZONES {
        let file = HEAD_LEN + FILE_ZONE_LEN * z;
        let at = HEAD_LEN + RAM_ZONE_LEN * z;
        ram[at..at + FILE_ZONE_LEN].copy_from_slice(&body[file..file + FILE_ZONE_LEN]);
        let tail = FILE_TAILS + TAIL_LEN * z;
        ram[at + FILE_ZONE_LEN..at + RAM_ZONE_LEN].copy_from_slice(&body[tail..tail + TAIL_LEN]);
    }
    ram[RAM_MIDDLE..FILE_TAILS_END].copy_from_slice(&body[FILE_MIDDLE..FILE_TAILS]);
    ram[FILE_TAILS_END..].copy_from_slice(&body[FILE_TAILS_END..]);
    ram
}

/// The inverse of [`file_to_ram`]: a patch slot's bytes as a `.p00` file body. The OS's own Write sets
/// body byte 0 to 1 (factory files have 0); this leaves it as it is.
#[must_use]
pub fn ram_to_file(ram: &[u8; BODY_LEN]) -> [u8; BODY_LEN] {
    let mut body = [0u8; BODY_LEN];
    body[..HEAD_LEN].copy_from_slice(&ram[..HEAD_LEN]);
    for z in 0..ZONES {
        let file = HEAD_LEN + FILE_ZONE_LEN * z;
        let at = HEAD_LEN + RAM_ZONE_LEN * z;
        body[file..file + FILE_ZONE_LEN].copy_from_slice(&ram[at..at + FILE_ZONE_LEN]);
        let tail = FILE_TAILS + TAIL_LEN * z;
        body[tail..tail + TAIL_LEN].copy_from_slice(&ram[at + FILE_ZONE_LEN..at + RAM_ZONE_LEN]);
    }
    body[FILE_MIDDLE..FILE_TAILS].copy_from_slice(&ram[RAM_MIDDLE..FILE_TAILS_END]);
    body[FILE_TAILS_END..].copy_from_slice(&ram[FILE_TAILS_END..]);
    body
}

/// One `.p00` file read into its patch slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatchFile {
    /// The 0-based patch slot, from the file name's number (`005 Orbit.p00` is slot 4).
    pub slot: u16,
    /// The patch body, `BODY_LEN` bytes.
    pub body: Vec<u8>,
}

impl PatchFile {
    /// The body in the layout the OS keeps in a patch slot, ready for `synth_state::write_user_slot`.
    /// `None` when `body` is not `BODY_LEN` bytes.
    #[must_use]
    pub fn ram_body(&self) -> Option<[u8; BODY_LEN]> {
        let body: &[u8; BODY_LEN] = self.body.as_slice().try_into().ok()?;
        Some(file_to_ram(body))
    }
}

/// Why a file cannot be loaded as a patch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum P00Error {
    WrongSize,
    NotPatch,
    NoNumber,
}

impl std::fmt::Display for P00Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::WrongSize => "The file is not the size of a V-Synth patch.",
            Self::NotPatch => "This is not a V-Synth patch (.p00) file.",
            Self::NoNumber => "The file name does not start with a patch number (001–512).",
        })
    }
}

/// What the worker did with a [`PatchFile`] load, read back by the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchLoadResult {
    /// This many patches were written into their slots and selected.
    Loaded(usize),
    /// The running system is not the V-Synth OS, so there is nowhere to load them.
    NotVSynth,
    /// The V-Synth OS runs, but its patch RAM is not where the plugin expects it. Nothing was written.
    UnknownLayout,
}

/// Parse one `.p00` file. `file_name` supplies the patch number; `bytes` must be a whole file.
///
/// # Errors
/// [`P00Error::WrongSize`] unless `bytes` is `FILE_LEN` long, [`P00Error::NotPatch`] when the header
/// magic does not match, [`P00Error::NoNumber`] when the name does not start with a number from 001 to 512.
pub fn parse(file_name: &str, bytes: &[u8]) -> Result<PatchFile, P00Error> {
    let body = parse_body(bytes)?;
    let (slot, _) = synth_state::parse_patch_filename(file_name).ok_or(P00Error::NoNumber)?;
    Ok(PatchFile { slot, body })
}

/// The body of one `.p00` file whatever its name: for a load into a slot the caller picks.
///
/// # Errors
/// [`P00Error::WrongSize`] unless `bytes` is `FILE_LEN` long, [`P00Error::NotPatch`] when the header
/// magic does not match.
pub fn parse_body(bytes: &[u8]) -> Result<Vec<u8>, P00Error> {
    if bytes.len() != FILE_LEN {
        return Err(P00Error::WrongSize);
    }
    if bytes[2..6] != *b"SVD0" || bytes[16..24] != *b"PATaKATE" || bytes[28..32] != [0x00, 0x00, 0x14, 0xFA] {
        return Err(P00Error::NotPatch);
    }
    Ok(bytes[0x20..].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `.p00`-shaped file of `len` bytes with the three header fields `parse` checks.
    fn file(len: usize) -> Vec<u8> {
        let mut bytes = vec![0x5A; len];
        bytes[2..6].copy_from_slice(b"SVD0");
        bytes[16..24].copy_from_slice(b"PATaKATE");
        bytes[28..32].copy_from_slice(&[0x00, 0x00, 0x14, 0xFA]);
        bytes
    }

    #[test]
    fn parse_reads_the_slot_from_the_name_and_keeps_the_body() {
        let bytes = file(FILE_LEN);
        let patch = parse("007 Test.p00", &bytes).expect("valid file");
        assert_eq!(patch.slot, 6);
        assert_eq!(patch.body.len(), BODY_LEN);
        assert_eq!(patch.body[0], bytes[0x20]);
    }

    /// A body whose byte at file offset `i` is `i` modulo 251 (a prime, so no short repeat hides a swap).
    fn numbered_body() -> [u8; BODY_LEN] {
        std::array::from_fn(|i| (i % 251) as u8)
    }

    #[test]
    fn the_layout_constants_match_the_verified_offsets() {
        assert_eq!((FILE_MIDDLE, RAM_MIDDLE, FILE_TAILS_END), (1478, 1542, 5292));
        assert_eq!(FILE_TAILS_END - RAM_MIDDLE, FILE_TAILS - FILE_MIDDLE, "the middle block keeps its length");
    }

    #[test]
    fn file_to_ram_puts_each_region_at_its_ram_offset() {
        let file = numbered_body();
        let ram = file_to_ram(&file);
        let at = |offset: usize| file[offset];
        // Unchanged head.
        assert_eq!(ram[0], at(0));
        assert_eq!(ram[HEAD_LEN - 1], at(HEAD_LEN - 1));
        // Zone 0 sits where it was; its tail follows it.
        assert_eq!(ram[230..230 + 78], file[230..230 + 78]);
        assert_eq!(ram[230 + 78..230 + 82], file[5228..5232]);
        // Zone 15 moved up by 15 * 4 bytes, its tail is the last of the 16.
        assert_eq!(ram[230 + 82 * 15..230 + 82 * 15 + 78], file[230 + 78 * 15..230 + 78 * 16]);
        assert_eq!(ram[230 + 82 * 15 + 78..230 + 82 * 16], file[5228 + 4 * 15..5292]);
        // The middle block moved from 1478 to 1542.
        assert_eq!(ram[1542], at(1478));
        assert_eq!(ram[5291], at(5227));
        // Everything from 5292 on is the same, up to the last byte.
        assert_eq!(ram[5292], at(5292));
        assert_eq!(ram[BODY_LEN - 1], at(BODY_LEN - 1));
    }

    #[test]
    fn ram_to_file_inverts_file_to_ram_for_random_bodies() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..16 {
            let body: [u8; BODY_LEN] = std::array::from_fn(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 24) as u8
            });
            assert_eq!(ram_to_file(&file_to_ram(&body)), body);
            assert_eq!(file_to_ram(&ram_to_file(&body)), body);
        }
    }

    #[test]
    fn a_parsed_patch_converts_its_body_for_the_slot() {
        let mut bytes = file(FILE_LEN);
        for (i, b) in bytes[0x20..].iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let patch = parse("001 Test.p00", &bytes).expect("valid file");
        let ram = patch.ram_body().expect("a body of the right length");
        assert_eq!(ram, file_to_ram(&numbered_body()));
        assert_ne!(ram.as_slice(), patch.body.as_slice(), "the slot does not get the file's layout");
        let short = PatchFile { slot: 0, body: vec![0; BODY_LEN - 1] };
        assert_eq!(short.ram_body(), None);
    }

    #[test]
    fn a_slot_saved_as_a_file_parses_back_to_the_slot_with_byte_0_set() {
        let mut slot = file_to_ram(&numbered_body());
        slot[0] = 0;
        let file = slot_to_file(&slot);
        assert_eq!(file.len(), FILE_LEN);
        let parsed = parse("017 Old Lead.p00", &file).expect("a valid file");
        assert_eq!(parsed.slot, 16);
        let back = parsed.ram_body().expect("a whole body");
        assert_eq!(back[0], 1, "PATCH Write marks the body");
        assert_eq!(back[1..], slot[1..]);
    }

    #[test]
    fn parse_rejects_a_file_of_the_wrong_size() {
        assert_eq!(parse("007 Test.p00", &file(FILE_LEN - 1)), Err(P00Error::WrongSize));
    }

    #[test]
    fn parse_rejects_a_file_without_the_patch_magic() {
        let mut bytes = file(FILE_LEN);
        bytes[2] = b'X';
        assert_eq!(parse("007 Test.p00", &bytes), Err(P00Error::NotPatch));
    }

    #[test]
    fn parse_rejects_a_name_without_a_patch_number() {
        let bytes = file(FILE_LEN);
        assert_eq!(parse("Test.p00", &bytes), Err(P00Error::NoNumber));
        assert_eq!(parse("513 X.p00", &bytes), Err(P00Error::NoNumber));
    }
}
