//! Machine snapshots: a compressed, versioned image of the complete machine state.
//!
//! File layout: the eight bytes [`MAGIC`], the format version as a little-endian `u32`, then a
//! zlib stream holding the bincode encoding of [`crate::Machine`] and, from version 3, the bincode
//! encoding of the ESP DSP state ([`crate::dsp::Dsp`]) that follows it. Version 2 files have no DSP
//! section and load with the DSP at power-on state; version 3 holds the chip and frame count only
//! (`DspV3`), and version 4 adds the audio FIFOs. Any change to a serialised type changes the
//! encoding, so such a change must bump [`VERSION`].

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;

use crate::Machine;

/// File magic, the first eight bytes of every snapshot.
pub(crate) const MAGIC: &[u8; 8] = b"VSEMSNAP";
/// Format version written after the magic.
pub const VERSION: u32 = 7;
/// Oldest format this build still reads. Version 7 added the UART register file and engine to the
/// board (see `crate::uart16550`), so older files are refused rather than misread. Version 6 added
/// the serial transmit timing state to the on-chip peripheral block.
const MIN_VERSION: u32 = 7;
/// Bytes of header before the compressed payload.
pub(crate) const HEADER_LEN: usize = MAGIC.len() + 4;

/// Write `machine` to `path`, compressed.
///
/// # Errors
/// Fails if the file cannot be created or written, or if the state cannot be encoded.
pub fn save(machine: &Machine, path: &Path) -> io::Result<()> {
    save_to(machine, BufWriter::new(File::create(path)?))
}

/// Write `machine` to `out`, compressed, in the same layout as [`save`]. `out` is flushed at the end.
///
/// # Errors
/// Fails if `out` cannot be written or flushed, or if the state cannot be encoded.
pub fn save_to(machine: &Machine, mut out: impl Write) -> io::Result<()> {
    out.write_all(MAGIC)?;
    out.write_all(&VERSION.to_le_bytes())?;
    let mut zw = ZlibEncoder::new(out, Compression::fast());
    let cfg = bincode::config::standard();
    bincode::serde::encode_into_std_write(machine, &mut zw, cfg).map_err(io::Error::other)?;
    bincode::serde::encode_into_std_write(&machine.board.dsp, &mut zw, cfg).map_err(io::Error::other)?;
    let mut out = zw.finish()?;
    out.flush()
}

/// Read a snapshot from `path`, rejecting a wrong magic, an unsupported version and trailing data.
///
/// # Errors
/// Fails if the file cannot be read, or is not a snapshot of this format version, or is truncated or
/// corrupt (`InvalidData` for the magic, version and trailing-data checks).
pub fn load(path: &Path) -> io::Result<Machine> {
    load_from(BufReader::new(File::open(path)?))
}

/// Read a snapshot from `input`, the bytes [`save_to`] wrote, with the same checks as [`load`].
///
/// # Errors
/// As [`load`].
pub fn load_from(mut input: impl Read) -> io::Result<Machine> {
    let mut header = [0u8; HEADER_LEN];
    input.read_exact(&mut header)?;
    if header[..MAGIC.len()] != MAGIC[..] {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a V-Synth machine snapshot (bad magic)"));
    }
    let version = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
    if !(MIN_VERSION..=VERSION).contains(&version) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("snapshot format version {version} is not supported (this build reads versions {MIN_VERSION} to {VERSION})"),
        ));
    }
    let cfg = bincode::config::standard();
    let mut zr = ZlibDecoder::new(input);
    let mut machine: Machine = bincode::serde::decode_from_std_read(&mut zr, cfg).map_err(io::Error::other)?;
    if version >= 4 {
        let mut dsp: crate::dsp::Dsp = bincode::serde::decode_from_std_read(&mut zr, cfg).map_err(io::Error::other)?;
        dsp.after_load();
        machine.board.dsp = dsp;
    } else if version == 3 {
        // Version 3 kept only the chip and the frame count; the audio FIFOs start empty.
        let legacy: crate::dsp::DspV3 = bincode::serde::decode_from_std_read(&mut zr, cfg).map_err(io::Error::other)?;
        let mut dsp = crate::dsp::Dsp::from(legacy);
        dsp.after_load();
        machine.board.dsp = dsp;
    }
    let mut probe = [0u8; 1];
    if zr.read(&mut probe)? != 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "trailing data after the machine state"));
    }
    Ok(machine)
}

/// Serde adapter for `[u8; N]` (serde's built-in array impls stop at 32 elements).
pub(crate) mod bytes_array {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer, const N: usize>(v: &[u8; N], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(v)
    }

    pub fn deserialize<'de, D: Deserializer<'de>, const N: usize>(d: D) -> Result<[u8; N], D::Error> {
        let buf = serde_bytes::ByteBuf::deserialize(d)?;
        <[u8; N]>::try_from(buf.as_slice()).map_err(|_| {
            <D::Error as serde::de::Error>::invalid_length(buf.len(), &"an array of the expected length")
        })
    }
}

/// Serde adapter for the 256-entry palette of `[u8; 3]` entries, stored as 768 bytes.
pub(crate) mod palette {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &[[u8; 3]; 256], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(v.as_flattened())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[[u8; 3]; 256], D::Error> {
        let buf = serde_bytes::ByteBuf::deserialize(d)?;
        let flat = buf.as_slice();
        if flat.len() != 256 * 3 {
            return Err(<D::Error as serde::de::Error>::invalid_length(flat.len(), &"768 palette bytes"));
        }
        let mut out = [[0u8; 3]; 256];
        for (dst, src) in out.iter_mut().zip(flat.chunks_exact(3)) {
            dst.copy_from_slice(src);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Model;

    /// Temporary file path unique to this test process.
    fn temp_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("vsynth-snapshot-{}-{name}.bin", std::process::id()))
    }

    /// 4 KiB synthetic flash image: a counter loop at the reset vector (`0xA000_0000`).
    ///
    /// ```text
    /// 0x00  mov.l @(0x0C,pc), r2   ; r2 = 0xAC00_0000 (SDRAM, P2 view)
    /// 0x02  add   #1, r1
    /// 0x04  mov.l r1, @r2          ; SDRAM[0] = r1
    /// 0x06  bra   0x02
    /// 0x08  nop                    ; delay slot
    /// 0x0C  .long 0xAC00_0000
    /// ```
    fn counter_flash() -> Vec<u8> {
        let mut flash = vec![0xFF_u8; 0x1000];
        let code: [u16; 5] = [0xD202, 0x7101, 0x2212, 0xAFFC, 0x0009];
        for (i, w) in code.iter().enumerate() {
            flash[2 * i..2 * i + 2].copy_from_slice(&w.to_le_bytes());
        }
        flash[0x0C..0x10].copy_from_slice(&0xAC00_0000_u32.to_le_bytes());
        flash
    }

    #[test]
    fn restored_machine_resumes_exactly() {
        let mut original = Machine::new(counter_flash(), Model::VSynth, None);
        original.run(1_000, None);

        let path = temp_path("determinism");
        original.save_state(&path).expect("save");
        original.run(500, None);

        let mut restored = Machine::load_state(&path).expect("load");
        std::fs::remove_file(&path).ok();
        assert_eq!(restored.steps, 1_000);
        restored.run(500, None);

        assert_eq!(restored.steps, 1_500);
        assert_eq!(restored.steps, original.steps);
        assert_eq!(format!("{:?}", restored.cpu), format!("{:?}", original.cpu));
        assert!(restored.board.sdram == original.board.sdram, "SDRAM differs after resume");
        let counter = u32::from_le_bytes([
            restored.board.sdram[0],
            restored.board.sdram[1],
            restored.board.sdram[2],
            restored.board.sdram[3],
        ]);
        assert!(counter > 0, "the loop should have stored a counter value");
    }

    #[test]
    fn load_rejects_bad_magic_and_version() {
        let machine = Machine::new(counter_flash(), Model::VSynth, None);
        let path = temp_path("header");
        machine.save_state(&path).expect("save");
        let good = std::fs::read(&path).expect("read back");

        let mut bad_magic = good.clone();
        bad_magic[0] ^= 0xFF;
        std::fs::write(&path, &bad_magic).expect("write");
        let err = Machine::load_state(&path).err().expect("bad magic must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("magic"), "unexpected message: {err}");

        let mut bad_version = good;
        bad_version[8..12].copy_from_slice(&(VERSION + 1).to_le_bytes());
        std::fs::write(&path, &bad_version).expect("write");
        let err = Machine::load_state(&path).err().expect("a future version must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains(&format!("version {}", VERSION + 1)), "unexpected message: {err}");

        std::fs::remove_file(&path).ok();
    }
}
