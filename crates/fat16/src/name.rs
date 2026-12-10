//! File names: long-name validation, 8.3 short names with `~N` tails, VFAT long-name entries.

use crate::Error;

/// Most UTF-16 units a VFAT long name may have.
pub(crate) const MAX_LONG_UNITS: usize = 255;
/// UTF-16 units carried by one long-name entry.
const UNITS_PER_ENTRY: usize = 13;
/// Byte offsets of the 13 UTF-16 units inside a long-name entry.
const UNIT_OFFSETS: [usize; UNITS_PER_ENTRY] = [1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];
/// Marks the last (highest-numbered) long-name entry of a name.
pub(crate) const LAST_LFN: u8 = 0x40;
/// Attribute byte of a long-name entry.
pub(crate) const ATTR_LFN: u8 = 0x0F;
/// Highest `~N` tail tried; the 8.3 form has room for six digits after the tilde.
const MAX_TAIL: u32 = 999_999;

/// Characters a long name may not contain (besides control characters).
const LONG_FORBIDDEN: &str = "\"*/:<>?\\|";
/// Punctuation allowed in a short name as is; everything else outside A–Z and 0–9 becomes `_`.
const SHORT_PUNCT: &str = "!#$%&'()-@^_`{}~";

/// A short (8.3) name chosen for a new entry.
#[derive(Debug)]
pub(crate) struct ShortName {
    /// The 11 bytes of the directory entry: base padded to 8, extension padded to 3.
    pub raw: [u8; 11],
    /// Whether long-name entries must carry the real name (the short form is not the name itself).
    pub needs_lfn: bool,
}

/// Checks `name` as a long file name and returns it as UTF-16.
pub(crate) fn validate(name: &str) -> Result<Vec<u16>, Error> {
    let invalid = |reason| {
        Err(Error::InvalidName {
            name: name.to_owned(),
            reason,
        })
    };
    if name.is_empty() {
        return invalid("empty");
    }
    if name == "." || name == ".." {
        return invalid("reserved");
    }
    if let Some(c) = name
        .chars()
        .find(|&c| c < ' ' || LONG_FORBIDDEN.contains(c))
    {
        return Err(Error::InvalidName {
            name: name.to_owned(),
            reason: if c < ' ' {
                "control character"
            } else {
                "character not allowed in a FAT name"
            },
        });
    }
    // Windows strips trailing dots and spaces, so such a name would not survive a round trip.
    if name.ends_with(['.', ' ']) {
        return invalid("ends with a dot or a space");
    }
    let units: Vec<u16> = name.encode_utf16().collect();
    if units.len() > MAX_LONG_UNITS {
        return Err(Error::NameTooLong {
            name: name.to_owned(),
            units: units.len(),
        });
    }
    Ok(units)
}

/// The character a short name stores for `c`, and whether that loses information.
fn short_char(c: char) -> (u8, bool) {
    let up = c.to_ascii_uppercase();
    if up.is_ascii_uppercase() || up.is_ascii_digit() || SHORT_PUNCT.contains(up) {
        (up as u8, false)
    } else {
        (b'_', true)
    }
}

/// Chooses the short name for `long`, the way Windows and the V-Synth OS do: uppercase, spaces and
/// inner dots dropped, the first six base characters plus `~N` when the name does not fit 8.3
/// losslessly. `taken` says whether a short name is already used in the directory.
pub(crate) fn short_name(long: &str, taken: impl Fn(&[u8; 11]) -> bool) -> Option<ShortName> {
    // Leading dots are dropped; the last remaining dot separates the extension.
    let trimmed = long.trim_start_matches('.');
    let (base, ext) = match trimmed.rsplit_once('.') {
        Some((b, e)) => (b, e),
        None => (trimmed, ""),
    };
    let mut lossy = trimmed.len() != long.len();
    let mut convert = |part: &str, max: usize| -> Vec<u8> {
        let mut out = Vec::new();
        for c in part.chars() {
            if c == ' ' || c == '.' {
                lossy = true;
                continue;
            }
            let (b, lost) = short_char(c);
            lossy |= lost;
            out.push(b);
        }
        if out.len() > max {
            lossy = true;
            out.truncate(max);
        }
        out
    };
    let mut base = convert(base, 8);
    let ext = convert(ext, 3);
    if base.is_empty() {
        lossy = true;
        base.push(b'_');
    }

    let build = |stem: &[u8]| {
        let mut raw = [b' '; 11];
        raw[..stem.len()].copy_from_slice(stem);
        raw[8..8 + ext.len()].copy_from_slice(&ext);
        raw
    };
    if !lossy {
        let raw = build(&base);
        if !taken(&raw) {
            // The long name is only needed when it differs from the short form (lowercase letters).
            return Some(ShortName {
                raw,
                needs_lfn: decode_short(&raw, 0) != long,
            });
        }
    }
    (1..=MAX_TAIL).find_map(|n| {
        let tail = format!("~{n}");
        let keep = base.len().min(8 - tail.len());
        let stem: Vec<u8> = base[..keep].iter().copied().chain(tail.bytes()).collect();
        let raw = build(&stem);
        (!taken(&raw)).then_some(ShortName {
            raw,
            needs_lfn: true,
        })
    })
}

/// The long-name checksum of a short name, stored in each of its long-name entries.
pub(crate) fn checksum(raw: &[u8; 11]) -> u8 {
    raw.iter()
        .fold(0u8, |sum, &c| sum.rotate_right(1).wrapping_add(c))
}

/// The short name of an entry as text (`BASE.EXT`), honouring the NT lowercase flags in byte 12.
pub(crate) fn decode_short(raw: &[u8; 11], nt_flags: u8) -> String {
    let part = |bytes: &[u8], lower: bool| -> String {
        bytes
            .iter()
            .enumerate()
            .map(|(i, &b)| {
                // 0x05 in the first byte stands for a real 0xE5, which marks deleted entries.
                let b = if i == 0 && b == 0x05 { 0xE5 } else { b };
                let c = char::from(b);
                if lower { c.to_ascii_lowercase() } else { c }
            })
            .collect::<String>()
            .trim_end_matches(' ')
            .to_owned()
    };
    let base = part(&raw[..8], nt_flags & 0x08 != 0);
    let ext = part(&raw[8..], nt_flags & 0x10 != 0);
    if ext.is_empty() {
        base
    } else {
        format!("{base}.{ext}")
    }
}

/// The long-name entries for `units`, in on-disk order (highest sequence number first).
pub(crate) fn lfn_entries(units: &[u16], sum: u8) -> Vec<[u8; 32]> {
    let count = units.len().div_ceil(UNITS_PER_ENTRY);
    (1..=count)
        .rev()
        .map(|seq| {
            let mut e = [0u8; 32];
            e[0] = seq as u8 | if seq == count { LAST_LFN } else { 0 };
            e[11] = ATTR_LFN;
            e[13] = sum;
            for (i, &off) in UNIT_OFFSETS.iter().enumerate() {
                let idx = (seq - 1) * UNITS_PER_ENTRY + i;
                // A name that does not fill its last entry ends with 0x0000, then 0xFFFF padding.
                let unit = match idx.cmp(&units.len()) {
                    std::cmp::Ordering::Less => units[idx],
                    std::cmp::Ordering::Equal => 0x0000,
                    std::cmp::Ordering::Greater => 0xFFFF,
                };
                e[off..off + 2].copy_from_slice(&unit.to_le_bytes());
            }
            e
        })
        .collect()
}

/// The 13 UTF-16 units of one long-name entry.
pub(crate) fn lfn_units(entry: &[u8]) -> [u16; UNITS_PER_ENTRY] {
    UNIT_OFFSETS.map(|off| u16::from_le_bytes([entry[off], entry[off + 1]]))
}

/// Case-insensitive name comparison, as the FAT driver matches names.
pub(crate) fn same_name(a: &str, b: &str) -> bool {
    a.chars()
        .flat_map(char::to_uppercase)
        .eq(b.chars().flat_map(char::to_uppercase))
}
