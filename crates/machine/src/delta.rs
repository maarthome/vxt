//! Delta snapshots: a machine state stored as the pages that differ from a base snapshot.
//!
//! The state is the snapshot payload: the bincode encoding of the [`Machine`] followed by the
//! bincode encoding of its DSP, exactly the bytes a snapshot file holds after its header, before
//! compression. A delta holds the payload split into [`PAGE_SIZE`] pages, of which only the pages
//! that differ from the base are stored. Applying a delta to the same base gives back the payload
//! byte for byte; the decoded machine then continues exactly as the saved one would.
//!
//! File layout, little-endian:
//!
//! | bytes      | field                                                          |
//! |------------|----------------------------------------------------------------|
//! | 0..8       | [`DELTA_MAGIC`]                                                |
//! | 8..12      | [`DELTA_FORMAT`]                                               |
//! | 12..16     | snapshot format version the payload encoding belongs to        |
//! | 16..20     | page size in bytes                                             |
//! | 20..28     | payload length                                                 |
//! | 28..32     | CRC-32 of the payload the delta reconstructs                   |
//! | 32..36     | CRC-32 of the base payload                                     |
//! | 36         | length `n` of the package tag (at most 255)                    |
//! | 37..37+n   | package tag, UTF-8 (the caller's package identity, e.g. its SHA-256) |
//! | rest       | zlib stream of operations over the pages in order: `0` + LEB128 count (a run of pages equal to the base at the same place); `1` + zigzag LEB128 shift + LEB128 count (a run equal to the base `shift` bytes away); `2` + LEB128 count + the pages' bytes (a run stored in the delta) |
//!
//! Why shifts: a length change in one serialized field moves every byte after it, so pages that
//! are unchanged in content sit a few bytes away from their place in the base. Matching them at a
//! small shift keeps the delta to the pages that really changed.
//!
//! Every check that can fail on a damaged or mismatched delta returns a [`DeltaError`]; none of
//! them panics.

use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read, Write};
use std::path::Path;

use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;

use crate::snapshot::{HEADER_LEN, MAGIC};
use crate::{Machine, Model, SNAPSHOT_VERSION};

/// Delta layout version written after [`DELTA_MAGIC`].
pub const DELTA_FORMAT: u32 = 1;
/// Page size of the split. A page is the unit of comparison and of storage.
pub const PAGE_SIZE: usize = 4096;
/// File magic of a delta.
pub const DELTA_MAGIC: &[u8; 8] = b"VSEMDLTA";
/// Longest package tag a delta can carry.
pub const MAX_TAG_LEN: usize = 255;
/// Largest payload a delta may describe. A guard against a corrupt length field.
const MAX_PAYLOAD: u64 = 1 << 31;
/// Bytes of the fixed header, before the package tag.
const FIXED_HEADER_LEN: usize = 37;
/// Offset of the package tag in a delta.
pub const TAG_OFFSET: usize = FIXED_HEADER_LEN;

/// Why a delta could not be made or applied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeltaError {
    /// Not a delta, or a delta layout or snapshot version this build does not read.
    Format(String),
    /// Made for another package or another snapshot format version than the one given.
    Mismatch(String),
    /// The base is not the payload the delta was made against.
    BaseMismatch,
    /// The data is damaged, truncated, or does not decode to a machine.
    Corrupt(String),
}

impl fmt::Display for DeltaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(m) => write!(f, "not a readable state delta: {m}"),
            Self::Mismatch(m) => write!(f, "state delta does not match: {m}"),
            Self::BaseMismatch => write!(f, "state delta was made against a different base snapshot"),
            Self::Corrupt(m) => write!(f, "state delta is damaged: {m}"),
        }
    }
}

impl std::error::Error for DeltaError {}

/// The header of a delta, as read without applying it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaInfo {
    /// Layout version of the delta.
    pub format: u32,
    /// Snapshot format version of the payload encoding.
    pub snapshot_version: u32,
    /// Length of the payload the delta reconstructs.
    pub payload_len: u64,
    /// CRC-32 of that payload.
    pub payload_crc: u32,
    /// CRC-32 of the base payload the delta was made against.
    pub base_crc: u32,
    /// The package tag the delta was made for.
    pub package: String,
}

/// CRC-32 (IEEE) of `bytes`, hardware-accelerated where the CPU has it. It identifies a payload
/// well enough here: a base is already pinned by the package and snapshot version it was booted
/// from, and a SHA-256 of a 200 MB state costs about a second on every save.
#[must_use]
pub fn checksum(bytes: &[u8]) -> u32 {
    crc32fast::hash(bytes)
}

/// The payload of a snapshot file: the bytes the snapshot's zlib stream holds, which are the
/// machine's encoding followed by the DSP's. This is the base a delta is made against.
///
/// # Errors
/// Fails if the file cannot be read, is not a snapshot of the current format version, or its
/// compressed stream is damaged.
pub fn snapshot_payload(path: &Path) -> io::Result<Vec<u8>> {
    snapshot_payload_from(BufReader::new(File::open(path)?))
}

/// [`snapshot_payload`] for bytes already in memory or in another reader, the file's bytes as
/// [`crate::snapshot::save_to`] wrote them.
///
/// # Errors
/// As [`snapshot_payload`].
pub fn snapshot_payload_from(mut input: impl Read) -> io::Result<Vec<u8>> {
    let mut header = [0u8; HEADER_LEN];
    input.read_exact(&mut header)?;
    if header[..MAGIC.len()] != MAGIC[..] {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a V-Synth machine snapshot (bad magic)"));
    }
    let version = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
    if version != SNAPSHOT_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("snapshot format version {version} is not the current version {SNAPSHOT_VERSION}"),
        ));
    }
    let mut out = Vec::new();
    ZlibDecoder::new(input).read_to_end(&mut out)?;
    Ok(out)
}

/// The delta from `base` to `payload`, two state payloads (see [`Machine::payload`]). This is what
/// [`Machine::state_delta`] does, for a caller that has the payload already.
///
/// # Panics
/// If `package` is longer than [`MAX_TAG_LEN`] bytes.
#[must_use]
pub fn encode_delta(base: &[u8], payload: &[u8], package: &str) -> Vec<u8> {
    encode_pages(base, payload, package)
}

/// [`encode_delta`] for a caller that keeps the base's [`checksum`] (computed once, with the base).
#[must_use]
pub fn encode_delta_with_base_crc(base: &[u8], base_crc: u32, payload: &[u8], package: &str) -> Vec<u8> {
    encode_pages_crc(base, base_crc, payload, package)
}

/// Read a delta's header without applying it.
///
/// # Errors
/// Fails if the bytes are not a delta of a layout this build reads.
pub fn inspect(delta: &[u8]) -> Result<DeltaInfo, DeltaError> {
    parse_header(delta).map(|(info, _)| info)
}

impl Machine {
    /// The state as the bytes a snapshot holds before compression: this machine's encoding,
    /// then its DSP's. Two machines in the same state give the same bytes.
    ///
    /// # Panics
    /// Never in practice: the encoding of the machine's own types cannot fail.
    #[must_use]
    pub fn payload(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.payload_into(&mut out);
        out
    }

    /// [`payload`](Self::payload) into `out`, which is cleared first. Keeps `out`'s capacity, so a
    /// caller that encodes the state again and again reuses one buffer instead of allocating (and
    /// faulting in) a fresh one of the state's size each time.
    ///
    /// # Panics
    /// Never in practice: the encoding of the machine's own types cannot fail.
    pub fn payload_into(&self, out: &mut Vec<u8>) {
        let cfg = bincode::config::standard();
        out.clear();
        bincode::serde::encode_into_std_write(self, &mut *out, cfg).expect("the machine encodes");
        bincode::serde::encode_into_std_write(&self.board.dsp, &mut *out, cfg).expect("the DSP encodes");
    }

    /// [`payload_into`](Self::payload_into), asking `stop` before each `piece` bytes (and before the
    /// first): once it says yes the encode ends there, `out` holds only the part made so far, and
    /// this returns `false`. Run to the end it returns `true` and `out` holds the same bytes as
    /// `payload_into` gives. The machine is not touched, so a caller that stops loses nothing but
    /// the time spent; one that finishes has a consistent state.
    pub fn payload_into_until(&self, out: &mut Vec<u8>, piece: usize, stop: impl FnMut() -> bool) -> bool {
        let cfg = bincode::config::standard();
        out.clear();
        let mut pieces = Pieces { out, piece: piece.max(1), next: 0, stop };
        bincode::serde::encode_into_std_write(self, &mut pieces, cfg).is_ok()
            && bincode::serde::encode_into_std_write(&self.board.dsp, &mut pieces, cfg).is_ok()
    }

    /// Length in bytes of [`payload`](Self::payload), counted without building it. A caller that
    /// will encode into a buffer sizes the buffer from this, so the encode does not grow it.
    ///
    /// # Panics
    /// Never in practice: the encoding of the machine's own types cannot fail.
    #[must_use]
    pub fn payload_len(&self) -> usize {
        let cfg = bincode::config::standard();
        let mut size = bincode::enc::write::SizeWriter::default();
        bincode::serde::encode_into_writer(self, &mut size, cfg).expect("the machine encodes");
        bincode::serde::encode_into_writer(&self.board.dsp, &mut size, cfg).expect("the DSP encodes");
        size.bytes_written
    }

    /// The delta that turns `base` into this machine's state. `base` is the payload of the base
    /// snapshot (see [`snapshot_payload`]); `package` identifies the package the state belongs to
    /// and is stored in the delta.
    ///
    /// # Panics
    /// If `package` is longer than [`MAX_TAG_LEN`] bytes.
    #[must_use]
    pub fn state_delta(&self, base: &[u8], package: &str) -> Vec<u8> {
        encode_pages(base, &self.payload(), package)
    }

    /// The machine a delta describes, rebuilt on `base`.
    ///
    /// # Errors
    /// Fails if the delta is not readable, was made for another package or snapshot version, was
    /// made against another base, or is damaged.
    pub fn from_delta(base: &[u8], delta: &[u8], package: &str) -> Result<Machine, DeltaError> {
        let payload = apply_pages(base, delta, package)?;
        from_payload(&payload)
    }
}

/// A writer into a `Vec` that asks `stop` before every `piece` bytes and fails the write once it
/// says yes (see [`Machine::payload_into_until`]). A write longer than what is left of a piece is
/// taken in part, so a large memory is split too.
struct Pieces<'a, F: FnMut() -> bool> {
    out: &'a mut Vec<u8>,
    piece: usize,
    /// The length at which `stop` is asked next.
    next: usize,
    stop: F,
}

impl<F: FnMut() -> bool> Write for Pieces<'_, F> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.out.len() >= self.next {
            if (self.stop)() {
                return Err(io::Error::other("the encode was stopped"));
            }
            self.next = self.out.len() + self.piece;
        }
        let n = buf.len().min(self.next - self.out.len());
        self.out.extend_from_slice(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Decode a payload: the machine, then the DSP, with the same post-load step a snapshot file gets.
fn from_payload(bytes: &[u8]) -> Result<Machine, DeltaError> {
    let cfg = bincode::config::standard();
    let corrupt = |e: bincode::error::DecodeError| DeltaError::Corrupt(e.to_string());
    let (mut machine, used): (Machine, usize) = bincode::serde::decode_from_slice(bytes, cfg).map_err(corrupt)?;
    let (mut dsp, used_dsp): (crate::dsp::Dsp, usize) =
        bincode::serde::decode_from_slice(&bytes[used..], cfg).map_err(corrupt)?;
    if used + used_dsp != bytes.len() {
        return Err(DeltaError::Corrupt("trailing data after the DSP state".into()));
    }
    dsp.after_load();
    machine.board.dsp = dsp;
    Ok(machine)
}

/// The memories of a state payload a reader of the synth's RAM needs, borrowed from the payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PayloadRams<'a> {
    /// The model whose board the payload holds.
    pub model: Model,
    /// SDRAM (area 3).
    pub sdram: &'a [u8],
    /// The XT's second RAM bank (empty on the V-Synth).
    pub xt_ram: &'a [u8],
}

/// The start of a payload, up to the two RAMs: the fields of [`Machine`] and [`crate::Board`] in
/// their order (bincode writes a nested struct's fields in place, with no framing).
#[derive(serde::Deserialize)]
struct PayloadStart<'a> {
    _cpu: crate::Cpu,
    model: Model,
    #[serde(borrow)]
    _flash: crate::flash::FlashInPayload<'a>,
    sdram: &'a [u8],
    xt_ram: &'a [u8],
}

/// The model, SDRAM and XT RAM of a state payload (see [`Machine::payload`]), read in place: only the
/// CPU and the flash's small state ahead of them are decoded, nothing of the size of a RAM is copied.
/// For a reader of the synth's memory at a saved moment that has the payload but not the machine.
///
/// # Errors
/// [`DeltaError::Corrupt`] if the bytes do not start like a machine's payload.
pub fn payload_rams(payload: &[u8]) -> Result<PayloadRams<'_>, DeltaError> {
    let cfg = bincode::config::standard();
    let (start, _): (PayloadStart<'_>, usize) =
        bincode::serde::borrow_decode_from_slice(payload, cfg).map_err(|e| DeltaError::Corrupt(e.to_string()))?;
    Ok(PayloadRams { model: start.model, sdram: start.sdram, xt_ram: start.xt_ram })
}

/// Number of pages a payload of `len` bytes is split into.
fn page_count(len: usize) -> usize {
    len.div_ceil(PAGE_SIZE)
}

/// Byte range of page `index` in a payload of `len` bytes (the last page may be short).
fn page_range(index: usize, len: usize) -> std::ops::Range<usize> {
    let start = index * PAGE_SIZE;
    start..(start + PAGE_SIZE).min(len)
}

/// How far, in bytes, a page may sit from its aligned position in the base and still be copied from
/// the base. Length changes of a few bytes in one section shift everything after it, so a page
/// unchanged in content is found at a small offset from where it was.
const SHIFT_RANGE: isize = 2048;

/// Runs of pages, as the encoder writes them. A run covers consecutive pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Identical to the base at the aligned position.
    Same,
    /// Identical to the base at `shift` bytes from the aligned position.
    Shifted(isize),
    /// Stored in the delta.
    Literal,
}

const OP_SAME: u8 = 0;
const OP_SHIFTED: u8 = 1;
const OP_LITERAL: u8 = 2;

/// Where page `range` of `cur` sits in `base`, if it is there at all.
fn locate(base: &[u8], cur: &[u8], range: &std::ops::Range<usize>, hint: isize) -> Kind {
    let page = &cur[range.clone()];
    if base.len() >= range.end && &base[range.clone()] == page {
        return Kind::Same;
    }
    let matches = |d: isize| {
        let Ok(start) = usize::try_from(range.start as isize + d) else {
            return false;
        };
        start + page.len() <= base.len() && base[start..start + page.len()] == *page
    };
    if hint != 0 && matches(hint) {
        return Kind::Shifted(hint);
    }
    for k in 1..=SHIFT_RANGE {
        for d in [k, -k] {
            if matches(d) {
                return Kind::Shifted(d);
            }
        }
    }
    Kind::Literal
}

/// Delta between two byte strings, page by page. The base may be shorter or longer than `current`;
/// a page absent from the base can only be stored.
fn encode_pages(base: &[u8], current: &[u8], package: &str) -> Vec<u8> {
    encode_pages_crc(base, checksum(base), current, package)
}

/// [`encode_pages`] with the base's checksum given.
fn encode_pages_crc(base: &[u8], base_crc: u32, current: &[u8], package: &str) -> Vec<u8> {
    assert!(package.len() <= MAX_TAG_LEN, "package tag longer than {MAX_TAG_LEN} bytes");
    let pages = page_count(current.len());
    let mut body = Vec::new();
    let mut pending: Option<(Kind, usize)> = None; // (kind, pages in the run so far)
    let mut hint = 0isize;
    let mut literal = Vec::new();
    let flush = |body: &mut Vec<u8>, literal: &mut Vec<u8>, run: (Kind, usize)| {
        match run.0 {
            Kind::Same => {
                body.push(OP_SAME);
                put_varint(body, run.1 as u64);
            }
            Kind::Shifted(d) => {
                body.push(OP_SHIFTED);
                put_varint(body, zigzag(d));
                put_varint(body, run.1 as u64);
            }
            Kind::Literal => {
                body.push(OP_LITERAL);
                put_varint(body, run.1 as u64);
                body.append(literal);
            }
        }
    };
    for index in 0..pages {
        let range = page_range(index, current.len());
        let kind = locate(base, current, &range, hint);
        if let Kind::Shifted(d) = kind {
            hint = d;
        }
        pending = match pending {
            Some((k, n)) if k == kind => Some((k, n + 1)),
            Some(run) => {
                flush(&mut body, &mut literal, run);
                Some((kind, 1))
            }
            None => Some((kind, 1)),
        };
        if kind == Kind::Literal {
            literal.extend_from_slice(&current[range]);
        }
    }
    if let Some(run) = pending {
        flush(&mut body, &mut literal, run);
    }
    let mut zw = ZlibEncoder::new(Vec::new(), Compression::fast());
    zw.write_all(&body).expect("writing to memory cannot fail");
    let compressed = zw.finish().expect("finishing a zlib stream in memory cannot fail");

    let mut out = Vec::with_capacity(FIXED_HEADER_LEN + package.len() + compressed.len());
    out.extend_from_slice(DELTA_MAGIC);
    out.extend_from_slice(&DELTA_FORMAT.to_le_bytes());
    out.extend_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
    out.extend_from_slice(&(PAGE_SIZE as u32).to_le_bytes());
    out.extend_from_slice(&(current.len() as u64).to_le_bytes());
    out.extend_from_slice(&checksum(current).to_le_bytes());
    out.extend_from_slice(&base_crc.to_le_bytes());
    out.push(package.len() as u8);
    out.extend_from_slice(package.as_bytes());
    out.extend_from_slice(&compressed);
    out
}

/// Rebuild the payload a delta describes, on `base`.
fn apply_pages(base: &[u8], delta: &[u8], package: &str) -> Result<Vec<u8>, DeltaError> {
    let (info, body_at) = parse_header(delta)?;
    if info.snapshot_version != SNAPSHOT_VERSION {
        return Err(DeltaError::Mismatch(format!(
            "snapshot format version {}, this build is version {SNAPSHOT_VERSION}",
            info.snapshot_version
        )));
    }
    if info.package != package {
        return Err(DeltaError::Mismatch(format!("made for package {:?}, not {package:?}", info.package)));
    }
    if checksum(base) != info.base_crc {
        return Err(DeltaError::BaseMismatch);
    }
    let len = usize::try_from(info.payload_len).map_err(|_| DeltaError::Corrupt("payload length".into()))?;
    let pages = page_count(len);

    // Pages not stored are copied from the base at their aligned position.
    let mut out = base[..base.len().min(len)].to_vec();
    out.resize(len, 0);

    let mut stream = ZlibDecoder::new(&delta[body_at..]);
    let mut body = Vec::new();
    let max_body = pages * (PAGE_SIZE + 24) + 16;
    (&mut stream)
        .take(max_body as u64 + 1)
        .read_to_end(&mut body)
        .map_err(|e| DeltaError::Corrupt(e.to_string()))?;
    if body.len() > max_body || stream.total_in() as usize != delta.len() - body_at {
        return Err(DeltaError::Corrupt("operation stream longer than its page count, or trailing data".into()));
    }

    let mut pos = 0usize;
    let mut next = 0usize;
    while next < pages {
        let op = *body.get(pos).ok_or_else(|| DeltaError::Corrupt("truncated operation stream".into()))?;
        pos += 1;
        let (shift, count) = match op {
            OP_SHIFTED => {
                let shift = unzigzag(get_varint(&body, &mut pos)?);
                (shift, get_varint(&body, &mut pos)?)
            }
            OP_SAME | OP_LITERAL => (0, get_varint(&body, &mut pos)?),
            _ => return Err(DeltaError::Corrupt(format!("unknown operation {op}"))),
        };
        let count = usize::try_from(count)
            .ok()
            .filter(|&c| c > 0 && c <= pages - next)
            .ok_or_else(|| DeltaError::Corrupt("run longer than the remaining pages".into()))?;
        for index in next..next + count {
            let range = page_range(index, len);
            match op {
                OP_SAME => {
                    if base.len() < range.end {
                        return Err(DeltaError::Corrupt("unchanged page beyond the base".into()));
                    }
                }
                OP_SHIFTED => {
                    let start = usize::try_from(range.start as isize + shift)
                        .ok()
                        .filter(|&s| s + range.len() <= base.len())
                        .ok_or_else(|| DeltaError::Corrupt("shifted page outside the base".into()))?;
                    out[range.clone()].copy_from_slice(&base[start..start + range.len()]);
                }
                _ => {
                    let page = body
                        .get(pos..pos + range.len())
                        .ok_or_else(|| DeltaError::Corrupt("truncated literal page".into()))?;
                    out[range.clone()].copy_from_slice(page);
                    pos += range.len();
                }
            }
        }
        next += count;
    }
    if pos != body.len() {
        return Err(DeltaError::Corrupt("data after the last operation".into()));
    }
    if checksum(&out) != info.payload_crc {
        return Err(DeltaError::Corrupt("the rebuilt state fails its checksum".into()));
    }
    Ok(out)
}

fn zigzag(v: isize) -> u64 {
    ((v << 1) ^ (v >> (isize::BITS - 1))) as usize as u64
}

fn unzigzag(v: u64) -> isize {
    let v = v as usize as isize;
    (v >> 1) ^ -(v & 1)
}

/// Parse and sanity-check the header; returns it with the offset of the compressed body.
fn parse_header(delta: &[u8]) -> Result<(DeltaInfo, usize), DeltaError> {
    if delta.len() < FIXED_HEADER_LEN {
        return Err(DeltaError::Format("shorter than the header".into()));
    }
    if delta[..8] != DELTA_MAGIC[..] {
        return Err(DeltaError::Format("bad magic".into()));
    }
    let u32_at = |at: usize| u32::from_le_bytes([delta[at], delta[at + 1], delta[at + 2], delta[at + 3]]);
    let format = u32_at(8);
    if format != DELTA_FORMAT {
        return Err(DeltaError::Format(format!("layout version {format} (this build reads {DELTA_FORMAT})")));
    }
    let snapshot_version = u32_at(12);
    if u32_at(16) as usize != PAGE_SIZE {
        return Err(DeltaError::Format(format!("page size {} (this build uses {PAGE_SIZE})", u32_at(16))));
    }
    let mut payload_len = [0u8; 8];
    payload_len.copy_from_slice(&delta[20..28]);
    let payload_len = u64::from_le_bytes(payload_len);
    if payload_len > MAX_PAYLOAD {
        return Err(DeltaError::Corrupt(format!("payload length {payload_len} is implausible")));
    }
    let tag_len = usize::from(delta[36]);
    let body_at = FIXED_HEADER_LEN + tag_len;
    let tag = delta.get(FIXED_HEADER_LEN..body_at).ok_or_else(|| DeltaError::Corrupt("truncated package tag".into()))?;
    let package = String::from_utf8(tag.to_vec()).map_err(|_| DeltaError::Format("package tag is not UTF-8".into()))?;
    let info = DeltaInfo {
        format,
        snapshot_version,
        payload_len,
        payload_crc: u32_at(28),
        base_crc: u32_at(32),
        package,
    };
    Ok((info, body_at))
}

fn put_varint(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let low = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(low);
            return;
        }
        out.push(low | 0x80);
    }
}

fn get_varint(data: &[u8], pos: &mut usize) -> Result<u64, DeltaError> {
    let mut value = 0u64;
    for shift in (0..70).step_by(7) {
        let byte = *data.get(*pos).ok_or_else(|| DeltaError::Corrupt("truncated record".into()))?;
        *pos += 1;
        if shift == 63 && byte > 1 {
            break;
        }
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
    Err(DeltaError::Corrupt("record count overflows".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Model;

    /// 4 KiB synthetic flash image: a counter loop at the reset vector (`0xA000_0000`), the same
    /// program the snapshot tests use.
    fn counter_flash() -> Vec<u8> {
        let mut flash = vec![0xFF_u8; 0x1000];
        let code: [u16; 5] = [0xD202, 0x7101, 0x2212, 0xAFFC, 0x0009];
        for (i, w) in code.iter().enumerate() {
            flash[2 * i..2 * i + 2].copy_from_slice(&w.to_le_bytes());
        }
        flash[0x0C..0x10].copy_from_slice(&0xAC00_0000_u32.to_le_bytes());
        flash
    }

    /// Deterministic pseudo-random bytes (xorshift), so the tests need no randomness source.
    fn noise(len: usize, mut seed: u64) -> Vec<u8> {
        (0..len)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 24) as u8
            })
            .collect()
    }

    #[test]
    fn pages_round_trip_across_length_changes() {
        let base = noise(3 * PAGE_SIZE + 100, 1);
        let mut shorter = base[..2 * PAGE_SIZE + 7].to_vec();
        shorter[5000] ^= 0x5A;
        let mut longer = base.clone();
        longer.extend_from_slice(&noise(PAGE_SIZE + 3, 2));
        longer[10] ^= 1;
        for current in [&base[..], &shorter[..], &longer[..], &[][..]] {
            let delta = encode_pages(&base, current, "pkg");
            let rebuilt = apply_pages(&base, &delta, "pkg").expect("apply");
            assert_eq!(rebuilt, current);
        }
    }

    #[test]
    fn unchanged_pages_are_not_stored() {
        let base = noise(10 * PAGE_SIZE, 3);
        let mut current = base.clone();
        current[7 * PAGE_SIZE + 1] ^= 0xFF;
        let same = encode_pages(&base, &base, "pkg");
        let one = encode_pages(&base, &current, "pkg");
        assert!(one.len() >= same.len() + PAGE_SIZE / 2, "the changed page is stored");
        assert!(one.len() <= same.len() + PAGE_SIZE + 64, "one changed page costs about one page");
        assert_eq!(apply_pages(&base, &one, "pkg").expect("apply"), current);
    }

    #[test]
    fn shifted_content_is_not_stored() {
        // Five bytes inserted near the start move everything after them: the pages after the
        // insert are the base's pages five bytes on, so only the page holding the insert is stored.
        let base = noise(40 * PAGE_SIZE, 4);
        let mut current = base[..100].to_vec();
        current.extend_from_slice(&[1, 2, 3, 4, 5]);
        current.extend_from_slice(&base[100..]);
        let delta = encode_pages(&base, &current, "pkg");
        assert!(delta.len() < 2 * PAGE_SIZE, "a 5-byte insert costs about one page, got {} bytes", delta.len());
        assert_eq!(apply_pages(&base, &delta, "pkg").expect("apply"), current);

        let mut shorter = base.clone();
        shorter.drain(3000..3007);
        let delta = encode_pages(&base, &shorter, "pkg");
        assert!(delta.len() < 2 * PAGE_SIZE, "a 7-byte removal costs about one page, got {} bytes", delta.len());
        assert_eq!(apply_pages(&base, &delta, "pkg").expect("apply"), shorter);
    }

    /// Encoded in pieces, the payload is byte for byte the whole one; stopped, it ends within a
    /// piece of where it was stopped, and the machine is as it was.
    #[test]
    fn a_payload_in_pieces_is_the_whole_one_and_stops_within_a_piece() {
        let mut machine = Machine::new(counter_flash(), Model::VSynthXt, None);
        machine.run(1_000, None);
        let whole = machine.payload();
        let mut out = Vec::new();
        let mut asked = 0;
        assert!(machine.payload_into_until(&mut out, 1 << 16, || {
            asked += 1;
            false
        }));
        assert_eq!(out, whole);
        assert!(asked >= whole.len() / (1 << 16), "asked before each piece: {asked}");
        let mut left = 3;
        assert!(!machine.payload_into_until(&mut out, 1 << 16, || {
            left -= 1;
            left == 0
        }));
        assert_eq!(out.len(), 2 << 16, "stopped before the third piece");
        assert_eq!(machine.payload(), whole, "the machine is untouched");
    }

    #[test]
    fn machine_delta_round_trip_resumes_exactly() {
        let mut original = Machine::new(counter_flash(), Model::VSynth, None);
        original.run(1_000, None);
        let base = original.payload();
        original.run(500, None);

        let delta = original.state_delta(&base, "pkg-a");
        assert!(delta.len() < base.len() / 100, "a few hundred steps change only a few pages: {} bytes", delta.len());
        let mut restored = Machine::from_delta(&base, &delta, "pkg-a").expect("apply delta");
        assert_eq!(restored.payload(), original.payload(), "the rebuilt state encodes identically");
        assert_eq!(restored.steps, 1_500);

        original.run(300, None);
        restored.run(300, None);
        assert_eq!(restored.steps, original.steps);
        assert_eq!(format!("{:?}", restored.cpu), format!("{:?}", original.cpu));
        assert!(restored.board.sdram == original.board.sdram, "SDRAM differs after resume");
    }

    #[test]
    fn payload_rams_are_the_machines_rams() {
        for model in [Model::VSynth, Model::VSynthXt] {
            let mut machine = Machine::new(counter_flash(), model, None);
            machine.run(500, None);
            machine.board.sdram[0x1234] = 0xA5;
            if let Some(b) = machine.board.xt_ram.last_mut() {
                *b = 0x5A;
            }
            let payload = machine.payload();
            let rams = payload_rams(&payload).expect("the payload's RAMs");
            assert_eq!(rams.model, model);
            assert!(rams.sdram == machine.board.sdram.as_slice(), "SDRAM");
            assert!(rams.xt_ram == machine.board.xt_ram.as_slice(), "XT RAM");
        }
        assert!(matches!(payload_rams(&[1, 2, 3]), Err(DeltaError::Corrupt(_))));
    }

    #[test]
    fn snapshot_file_payload_matches_the_machine() {
        let mut machine = Machine::new(counter_flash(), Model::VSynth, None);
        machine.run(777, None);
        let path = std::env::temp_dir().join(format!("vsynth-delta-payload-{}.bin", std::process::id()));
        machine.save_state(&path).expect("save");
        let base = snapshot_payload(&path).expect("payload");
        std::fs::remove_file(&path).ok();
        assert_eq!(base, machine.payload());
    }

    #[test]
    fn mismatched_base_package_and_version_are_rejected() {
        let mut machine = Machine::new(counter_flash(), Model::VSynth, None);
        machine.run(100, None);
        let base = machine.payload();
        machine.run(100, None);
        let delta = machine.state_delta(&base, "pkg-a");

        let mut other_base = base.clone();
        other_base[3] ^= 1;
        assert_eq!(Machine::from_delta(&other_base, &delta, "pkg-a").err(), Some(DeltaError::BaseMismatch));
        assert!(matches!(Machine::from_delta(&base, &delta, "pkg-b"), Err(DeltaError::Mismatch(_))));

        let mut newer = delta.clone();
        newer[12..16].copy_from_slice(&(SNAPSHOT_VERSION + 1).to_le_bytes());
        assert!(matches!(Machine::from_delta(&base, &newer, "pkg-a"), Err(DeltaError::Mismatch(_))));
        assert!(inspect(&newer).is_ok(), "inspect reads any layout-1 header");
    }

    #[test]
    fn corrupt_and_truncated_deltas_are_rejected() {
        let mut machine = Machine::new(counter_flash(), Model::VSynth, None);
        machine.run(100, None);
        let base = machine.payload();
        machine.run(200, None);
        let delta = machine.state_delta(&base, "pkg-a");

        let last = delta.len() - 1;
        let mut flipped = delta.clone();
        flipped[last] ^= 0x40;
        assert!(Machine::from_delta(&base, &flipped, "pkg-a").is_err(), "a flipped stream byte is caught");

        let mut body_flip = delta.clone();
        body_flip[FIXED_HEADER_LEN + 5 + 20] ^= 0x01;
        assert!(Machine::from_delta(&base, &body_flip, "pkg-a").is_err());

        assert!(Machine::from_delta(&base, &delta[..delta.len() / 2], "pkg-a").is_err(), "truncation is caught");
        assert!(matches!(Machine::from_delta(&base, b"VSEMSNAP....", "pkg-a"), Err(DeltaError::Format(_))));

        let mut trailing = delta.clone();
        trailing.extend_from_slice(b"junk");
        assert!(Machine::from_delta(&base, &trailing, "pkg-a").is_err(), "trailing bytes are rejected");
    }
}
