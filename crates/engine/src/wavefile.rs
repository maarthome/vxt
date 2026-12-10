//! Audio files for the V-Synth's sample import: reading WAV and AIFF, and writing the plain PCM WAV
//! the OS imports.
//!
//! The OS 2.02 imports a plain PCM WAV of 16 or 24 bits, mono or stereo (proven at 44.1 and 48 kHz),
//! and plays it without an Encode step. Anything else readable here (8- or 32-bit integers, 32- or
//! 64-bit floats, `WAVE_FORMAT_EXTENSIBLE`, AIFF and AIFC with `NONE` or `sowt` data) is rewritten as
//! such a WAV: 16 bits when the source has at most 16, otherwise 24. A WAV that is already
//! acceptable is passed through byte for byte, so the `VariPhrase` analysis chunks of a V-Synth
//! project WAV (`vp*`, `rdmd`, `LIST`) stay as the OS wrote them.

use std::fmt;

/// `fmt ` format tags.
const FORMAT_PCM: u16 = 1;
const FORMAT_FLOAT: u16 = 3;
const FORMAT_EXTENSIBLE: u16 = 0xFFFE;
/// Most channels the OS takes.
const MAX_CHANNELS: u16 = 2;

/// Sample rates the OS imports as they are. Others are resampled to [`RESAMPLE_TO`].
pub const OS_RATES: [u32; 2] = [44_100, 48_000];
/// Rate a file at any other rate is converted to.
pub const RESAMPLE_TO: u32 = 44_100;
/// Source rates read at all; outside these a header is more likely wrong than the audio.
const RATE_RANGE: std::ops::RangeInclusive<u32> = 1_000..=384_000;
/// The longest sample [`to_os_wav`] makes, in the bytes the OS stores it in (16 bits a sample):
/// the synth's sample memory ([`crate::disk::SAMPLE_MEMORY_BYTES`]) with headroom. A
/// longer one could never be loaded, so it is refused from its header, before anything is decoded.
pub const MAX_SAMPLE_BYTES: u64 = 32 << 20;
/// The longest source [`to_os_wav`] decodes, as 16-bit bytes: a source at a high rate shrinks
/// when it is resampled, but its decoded form must stay bounded too.
pub const MAX_SOURCE_BYTES: u64 = 2 * MAX_SAMPLE_BYTES;

/// Why a file cannot be imported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AudioFileError {
    /// Not a WAV or AIFF file, or a part of it is cut short or inconsistent.
    Unreadable(&'static str),
    /// A WAV or AIFF file in an encoding this reader does not decode (compressed data, odd widths).
    Unsupported(String),
    /// More channels than the V-Synth's mono or stereo samples.
    TooManyChannels(u16),
    /// No sample frames.
    Empty,
    /// Longer than the synth's sample memory could ever hold: `bytes` as the synth would store it
    /// (or, for `source`, the decoded source as 16-bit samples).
    TooLong { bytes: u64, source: bool },
    /// This computer could not give the memory to convert it.
    OutOfMemory,
}

impl fmt::Display for AudioFileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unreadable(why) => write!(f, "not a readable WAV or AIFF file ({why})"),
            Self::Unsupported(what) => write!(f, "unsupported audio encoding: {what}"),
            Self::TooManyChannels(n) => write!(f, "{n} channels: the V-Synth takes mono or stereo samples"),
            Self::Empty => f.write_str("the file holds no audio"),
            Self::TooLong { bytes, source: false } => write!(
                f,
                "too long for the synth: it would take {} of sample memory, which holds {}",
                megabytes(*bytes),
                megabytes(crate::disk::SAMPLE_MEMORY_BYTES)
            ),
            Self::TooLong { bytes, source: true } => write!(
                f,
                "too long to convert: {} of audio at its own rate, more than {} (the synth's sample memory holds {})",
                megabytes(*bytes),
                megabytes(MAX_SOURCE_BYTES),
                megabytes(crate::disk::SAMPLE_MEMORY_BYTES)
            ),
            Self::OutOfMemory => f.write_str("this computer has not enough free memory to convert it"),
        }
    }
}

impl std::error::Error for AudioFileError {}

/// Bytes as megabytes, counted as the synth's screens and the disk messages count them (MiB).
#[allow(clippy::cast_precision_loss, reason = "shown with one decimal")]
fn megabytes(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / f64::from(1u32 << 20))
}

/// An empty vector with room for `len` items, or [`AudioFileError::OutOfMemory`]: a conversion
/// must not abort the host when the memory is not there.
fn buffer<T>(len: usize) -> Result<Vec<T>, AudioFileError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| AudioFileError::OutOfMemory)?;
    Ok(v)
}

/// Decoded audio: interleaved samples scaled to the full `i32` range.
#[derive(Clone, Debug, PartialEq)]
pub struct Audio {
    /// Frames per second.
    pub rate: u32,
    /// 1 or 2.
    pub channels: u16,
    /// Significant bits of the source (32 for floats), which decides the output depth.
    pub bits: u16,
    /// Interleaved samples, most significant bits first: a 16-bit sample `s` is `s << 16`.
    pub samples: Vec<i32>,
}

impl Audio {
    /// Number of frames.
    #[must_use]
    pub fn frames(&self) -> usize {
        self.samples.len() / usize::from(self.channels)
    }
}

/// The bytes to write onto the disk for `file`: the file itself when the OS imports it as it is,
/// else a plain PCM WAV made from it (see the module docs).
///
/// # Errors
/// As [`decode`], for a file that is not passed through.
pub fn to_os_wav(file: &[u8]) -> Result<Vec<u8>, AudioFileError> {
    os_bytes(file)?;
    if let Ok(info) = wav_info(file)
        && info.is_os_ready()
    {
        let mut out = buffer(file.len())?;
        out.extend_from_slice(file);
        return Ok(out);
    }
    let mut audio = decode(file)?;
    if !OS_RATES.contains(&audio.rate) {
        audio = resample(&audio, RESAMPLE_TO)?;
    }
    Ok(encode_wav(&audio))
}

/// Bytes of sample RAM the OS will take for the frames of `file` once [`to_os_wav`] has converted
/// it (16 bits a sample, at 44.1 or 48 kHz), read from its header alone: nothing is decoded.
///
/// # Errors
/// As [`decode`] for a header it cannot read, and [`AudioFileError::TooLong`] when the result
/// would exceed [`MAX_SAMPLE_BYTES`], or the decoded source [`MAX_SOURCE_BYTES`].
pub fn os_bytes(file: &[u8]) -> Result<u64, AudioFileError> {
    let (frames, channels, rate) = match file.get(..4) {
        Some(b"RIFF") => {
            let info = wav_info(file)?;
            check_channels(info.channels)?;
            let bytes = u64::from(info.container_bits.div_ceil(8)).max(1);
            (info.data.len() as u64 / bytes / u64::from(info.channels), info.channels, info.rate)
        }
        Some(b"FORM") => {
            let aiff = aiff_info(file)?;
            (aiff.count as u64 / u64::from(aiff.channels), aiff.channels, aiff.rate)
        }
        _ => return Err(AudioFileError::Unreadable("no RIFF or FORM header")),
    };
    if frames == 0 {
        return Err(AudioFileError::Empty);
    }
    if !RATE_RANGE.contains(&rate) {
        return Err(AudioFileError::Unsupported(format!("sample rate {rate} Hz")));
    }
    let per_frame = u64::from(channels) * 2;
    let source = frames * per_frame;
    if source > MAX_SOURCE_BYTES {
        return Err(AudioFileError::TooLong { bytes: source, source: true });
    }
    let out_frames = if OS_RATES.contains(&rate) { frames } else { (frames * u64::from(RESAMPLE_TO)).div_ceil(u64::from(rate)) };
    let bytes = out_frames * per_frame;
    if bytes > MAX_SAMPLE_BYTES {
        return Err(AudioFileError::TooLong { bytes, source: false });
    }
    Ok(bytes)
}

/// Bytes of sample RAM the OS takes for the frames of `wav`, a file [`to_os_wav`] made: it holds
/// every sample at 16 bits. `None` when `wav` is not such a WAV.
#[must_use]
pub fn os_sample_bytes(wav: &[u8]) -> Option<u64> {
    let info = wav_info(wav).ok()?;
    let block = u64::from(info.channels) * u64::from(info.container_bits).div_ceil(8);
    if block == 0 {
        return None;
    }
    Some(info.data.len() as u64 / block * u64::from(info.channels) * 2)
}

/// Read a WAV or AIFF/AIFC file.
///
/// # Errors
/// [`AudioFileError::Unreadable`] for a file of another type or a damaged one,
/// [`AudioFileError::Unsupported`] for an encoding not listed in the module docs,
/// [`AudioFileError::TooManyChannels`] above stereo, [`AudioFileError::Empty`] with no frames.
pub fn decode(file: &[u8]) -> Result<Audio, AudioFileError> {
    let audio = match file.get(..4) {
        Some(b"RIFF") => decode_wav(file)?,
        Some(b"FORM") => decode_aiff(file)?,
        _ => return Err(AudioFileError::Unreadable("no RIFF or FORM header")),
    };
    if audio.samples.is_empty() {
        return Err(AudioFileError::Empty);
    }
    if !RATE_RANGE.contains(&audio.rate) {
        return Err(AudioFileError::Unsupported(format!("sample rate {} Hz", audio.rate)));
    }
    Ok(audio)
}

/// A 16-bit (or, for sources of more than 16 bits, 24-bit) PCM WAV of `audio`: `RIFF`, `fmt `
/// (16 bytes, format 1) and `data`, nothing else.
#[must_use]
pub fn encode_wav(audio: &Audio) -> Vec<u8> {
    let bytes_per_sample: usize = if audio.bits > 16 { 3 } else { 2 };
    let data_len = audio.samples.len() * bytes_per_sample;
    let block = usize::from(audio.channels) * bytes_per_sample;
    let mut out = Vec::with_capacity(44 + data_len + 1);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((36 + data_len + data_len % 2) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&FORMAT_PCM.to_le_bytes());
    out.extend_from_slice(&audio.channels.to_le_bytes());
    out.extend_from_slice(&audio.rate.to_le_bytes());
    out.extend_from_slice(&audio.rate.saturating_mul(block as u32).to_le_bytes());
    out.extend_from_slice(&(block as u16).to_le_bytes());
    out.extend_from_slice(&(bytes_per_sample as u16 * 8).to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());
    let shift = 32 - 8 * bytes_per_sample as u32;
    for &s in &audio.samples {
        // Round to the output width; the top value would round past the range, so saturate.
        let rounded = (i64::from(s) + (1i64 << (shift - 1))) >> shift;
        let limit = (1i64 << (8 * bytes_per_sample as u32 - 1)) - 1;
        let v = rounded.min(limit) as i32;
        out.extend_from_slice(&v.to_le_bytes()[..bytes_per_sample]);
    }
    if data_len % 2 == 1 {
        out.push(0);
    }
    out
}

/// `audio` converted to `rate` with `rubato`'s FFT resampler (the converter the engine uses for host
/// rates), trimmed of the converter's delay so the result starts with the first frame.
///
/// # Errors
/// [`AudioFileError::Unsupported`] when `rubato` refuses the rate pair.
pub fn resample(audio: &Audio, rate: u32) -> Result<Audio, AudioFileError> {
    use audioadapter_buffers::direct::InterleavedSlice;
    use rubato::{Fft, FixedSync, Resampler};

    let channels = usize::from(audio.channels);
    let frames = audio.frames();
    let refused = || AudioFileError::Unsupported(format!("converting {} Hz to {rate} Hz", audio.rate));
    let mut fft = Fft::<f32>::new(audio.rate as usize, rate as usize, 1024, channels, FixedSync::Both).map_err(|_| refused())?;
    let scale = 1.0 / 2_147_483_648.0f32;
    let mut input = buffer(audio.samples.len())?;
    #[allow(clippy::cast_precision_loss, reason = "f32 keeps 24 bits, more than the OS stores")]
    input.extend(audio.samples.iter().map(|&s| s as f32 * scale));
    let room = fft.process_all_needed_output_len(frames);
    let mut output = buffer(room * channels)?;
    output.resize(room * channels, 0.0f32);
    let (Ok(in_buf), Ok(mut out_buf)) =
        (InterleavedSlice::new(&input, channels, frames), InterleavedSlice::new_mut(&mut output, channels, room))
    else {
        return Err(refused());
    };
    let (_, produced) = fft.process_all_into_buffer(&in_buf, &mut out_buf, frames, None).map_err(|_| refused())?;
    let produced = &output[..(produced * channels).min(output.len())];
    let mut samples = buffer(produced.len())?;
    samples.extend(produced.iter().map(|&v| from_float(f64::from(v))));
    Ok(Audio { rate, channels: audio.channels, bits: audio.bits, samples })
}

/// What the `fmt ` chunk of a WAV says, and where its data is.
struct WavInfo<'a> {
    tag: u16,
    channels: u16,
    rate: u32,
    /// Bits per sample as stored (the container).
    container_bits: u16,
    /// Significant bits (`wValidBitsPerSample` of an extensible header, else the container).
    valid_bits: u16,
    data: &'a [u8],
}

impl WavInfo<'_> {
    /// Whether the OS imports this file as it is.
    fn is_os_ready(&self) -> bool {
        self.tag == FORMAT_PCM
            && matches!(self.container_bits, 16 | 24)
            && (1..=MAX_CHANNELS).contains(&self.channels)
            && OS_RATES.contains(&self.rate)
            && !self.data.is_empty()
    }
}

/// The chunks of a RIFF or IFF body: `(id, contents)`, with the pad byte after odd sizes skipped.
fn chunks(mut body: &[u8], big_endian: bool) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        let id: [u8; 4] = body.get(..4)?.try_into().ok()?;
        let size_bytes: [u8; 4] = body.get(4..8)?.try_into().ok()?;
        let size = if big_endian { u32::from_be_bytes(size_bytes) } else { u32::from_le_bytes(size_bytes) } as usize;
        // A truncated last chunk (common for `data` in files cut short) keeps what is there.
        let contents = body.get(8..8usize.saturating_add(size)).unwrap_or(&body[8..]);
        let next = (8 + size + size % 2).min(body.len());
        body = &body[next..];
        Some((id, contents))
    })
}

fn u16_le(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn u32_le(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn wav_info(file: &[u8]) -> Result<WavInfo<'_>, AudioFileError> {
    if file.len() < 12 || &file[..4] != b"RIFF" || &file[8..12] != b"WAVE" {
        return Err(AudioFileError::Unreadable("no RIFF WAVE header"));
    }
    let mut fmt = None;
    let mut data = None;
    for (id, contents) in chunks(&file[12..], false) {
        match &id {
            b"fmt " if fmt.is_none() => fmt = Some(contents),
            b"data" if data.is_none() => data = Some(contents),
            _ => {}
        }
    }
    let fmt = fmt.ok_or(AudioFileError::Unreadable("no fmt chunk"))?;
    let data = data.ok_or(AudioFileError::Unreadable("no data chunk"))?;
    if fmt.len() < 16 {
        return Err(AudioFileError::Unreadable("short fmt chunk"));
    }
    let mut tag = u16_le(fmt, 0);
    let container_bits = u16_le(fmt, 14);
    let mut valid_bits = container_bits;
    if tag == FORMAT_EXTENSIBLE {
        if fmt.len() < 40 {
            return Err(AudioFileError::Unreadable("short extensible fmt chunk"));
        }
        let valid = u16_le(fmt, 18);
        if valid != 0 {
            valid_bits = valid;
        }
        // The sub-format GUID starts with the plain format tag.
        let sub = u16_le(fmt, 24);
        tag = match sub {
            FORMAT_PCM | FORMAT_FLOAT => sub | 0x8000,
            other => return Err(AudioFileError::Unsupported(format!("extensible WAV sub-format {other:#06x}"))),
        };
    }
    Ok(WavInfo { tag, channels: u16_le(fmt, 2), rate: u32_le(fmt, 4), container_bits, valid_bits, data })
}

fn decode_wav(file: &[u8]) -> Result<Audio, AudioFileError> {
    let info = wav_info(file)?;
    check_channels(info.channels)?;
    if info.rate == 0 {
        return Err(AudioFileError::Unreadable("sample rate 0"));
    }
    let float = match info.tag & 0x7FFF {
        FORMAT_PCM => false,
        FORMAT_FLOAT => true,
        other => return Err(AudioFileError::Unsupported(format!("WAV format {other:#06x}"))),
    };
    let bytes = usize::from(info.container_bits / 8);
    if !matches!((float, info.container_bits), (false, 8 | 16 | 24 | 32) | (true, 32 | 64)) {
        let bits = info.container_bits;
        return Err(AudioFileError::Unsupported(format!("{bits}-bit {} WAV", if float { "float" } else { "integer" })));
    }
    let mut samples = buffer(info.data.len() / bytes)?;
    match (float, info.container_bits) {
        (false, 8) => samples.extend(info.data.iter().map(|&b| (i32::from(b) - 128) << 24)),
        (false, _) => samples.extend(info.data.chunks_exact(bytes).map(|s| {
            let mut v = [0u8; 4];
            v[4 - bytes..].copy_from_slice(s);
            i32::from_le_bytes(v)
        })),
        (true, 32) => samples.extend(info.data.chunks_exact(4).map(|s| from_float(f64::from(f32::from_le_bytes(s.try_into().unwrap_or_default()))))),
        (true, _) => samples.extend(info.data.chunks_exact(8).map(|s| from_float(f64::from_le_bytes(s.try_into().unwrap_or_default())))),
    }
    let bits = if float { 32 } else { info.valid_bits.min(info.container_bits) };
    Ok(whole_frames(Audio { rate: info.rate, channels: info.channels, bits, samples }))
}

/// What the `COMM` and `SSND` chunks of an AIFF or AIFC file say.
struct AiffInfo<'a> {
    channels: u16,
    bits: u16,
    rate: u32,
    little_endian: bool,
    /// Bytes per stored sample.
    bytes: usize,
    /// Samples (frames × channels) that are there: the header's count, cut to the data present.
    count: usize,
    data: &'a [u8],
}

fn aiff_info(file: &[u8]) -> Result<AiffInfo<'_>, AudioFileError> {
    if file.len() < 12 {
        return Err(AudioFileError::Unreadable("short FORM header"));
    }
    let aifc = match &file[8..12] {
        b"AIFF" => false,
        b"AIFC" => true,
        _ => return Err(AudioFileError::Unreadable("a FORM file that is not AIFF")),
    };
    let mut comm = None;
    let mut ssnd = None;
    for (id, contents) in chunks(&file[12..], true) {
        match &id {
            b"COMM" if comm.is_none() => comm = Some(contents),
            b"SSND" if ssnd.is_none() => ssnd = Some(contents),
            _ => {}
        }
    }
    let comm = comm.ok_or(AudioFileError::Unreadable("no COMM chunk"))?;
    if comm.len() < 18 {
        return Err(AudioFileError::Unreadable("short COMM chunk"));
    }
    let channels = u16::from_be_bytes([comm[0], comm[1]]);
    check_channels(channels)?;
    let frames = u32::from_be_bytes([comm[2], comm[3], comm[4], comm[5]]) as usize;
    let bits = u16::from_be_bytes([comm[6], comm[7]]);
    let rate = extended_to_u32(comm[8..18].try_into().unwrap_or_default())
        .ok_or(AudioFileError::Unreadable("bad sample rate"))?;
    let little_endian = if aifc {
        match comm.get(18..22) {
            Some(b"NONE" | b"twos") => false,
            Some(b"sowt") => true,
            Some(other) => {
                return Err(AudioFileError::Unsupported(format!("AIFC compression {:?}", String::from_utf8_lossy(other))));
            }
            None => return Err(AudioFileError::Unreadable("AIFC COMM chunk without a compression type")),
        }
    } else {
        false
    };
    if frames == 0 {
        return Err(AudioFileError::Empty);
    }
    let ssnd = ssnd.ok_or(AudioFileError::Unreadable("no SSND chunk"))?;
    if ssnd.len() < 8 {
        return Err(AudioFileError::Unreadable("short SSND chunk"));
    }
    let offset = u32::from_be_bytes([ssnd[0], ssnd[1], ssnd[2], ssnd[3]]) as usize;
    let data = ssnd.get(8usize.saturating_add(offset)..).unwrap_or_default();
    if !(1..=32).contains(&bits) {
        return Err(AudioFileError::Unsupported(format!("{bits}-bit AIFF")));
    }
    // Samples are stored in whole bytes, left-justified.
    let bytes = usize::from(bits.div_ceil(8));
    let count = frames.saturating_mul(usize::from(channels)).min(data.len() / bytes);
    Ok(AiffInfo { channels, bits, rate, little_endian, bytes, count, data })
}

fn decode_aiff(file: &[u8]) -> Result<Audio, AudioFileError> {
    let AiffInfo { channels, bits, rate, little_endian, bytes, count, data } = aiff_info(file)?;
    let mut samples = buffer(count)?;
    samples.extend(data[..count * bytes].chunks_exact(bytes).map(|s| {
        let mut v = [0u8; 4];
        if little_endian {
            for (i, &b) in s.iter().rev().enumerate() {
                v[i] = b;
            }
        } else {
            v[..bytes].copy_from_slice(s);
        }
        i32::from_be_bytes(v)
    }));
    Ok(whole_frames(Audio { rate, channels, bits, samples }))
}

/// The integer part of an 80-bit IEEE extended float (AIFF's sample rate), if positive and in range.
fn extended_to_u32(b: [u8; 10]) -> Option<u32> {
    let exponent = i32::from(u16::from_be_bytes([b[0], b[1]]) & 0x7FFF) - 16383;
    let mantissa = u64::from_be_bytes(b[2..10].try_into().ok()?);
    if b[0] & 0x80 != 0 || !(0..32).contains(&exponent) {
        return None;
    }
    let value = (mantissa >> (63 - exponent)) as u32;
    (value > 0).then_some(value)
}

fn check_channels(channels: u16) -> Result<(), AudioFileError> {
    match channels {
        0 => Err(AudioFileError::Unreadable("0 channels")),
        1..=MAX_CHANNELS => Ok(()),
        n => Err(AudioFileError::TooManyChannels(n)),
    }
}

/// Drop a trailing partial frame.
fn whole_frames(mut audio: Audio) -> Audio {
    let whole = audio.samples.len() - audio.samples.len() % usize::from(audio.channels);
    audio.samples.truncate(whole);
    audio
}

fn from_float(v: f64) -> i32 {
    (v * 2_147_483_648.0).clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A WAV with the given `fmt ` body and data, plus any extra chunks before `data`.
    pub(crate) fn wav_with(fmt: &[u8], extra: &[(&[u8; 4], &[u8])], data: &[u8]) -> Vec<u8> {
        let mut body = b"WAVE".to_vec();
        let mut chunk = |id: &[u8; 4], c: &[u8]| {
            body.extend_from_slice(id);
            body.extend_from_slice(&(c.len() as u32).to_le_bytes());
            body.extend_from_slice(c);
            if c.len() % 2 == 1 {
                body.push(0);
            }
        };
        chunk(b"fmt ", fmt);
        for (id, c) in extra {
            chunk(id, c);
        }
        chunk(b"data", data);
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    pub(crate) fn fmt(tag: u16, channels: u16, rate: u32, bits: u16) -> Vec<u8> {
        let block = channels * bits / 8;
        let mut f = Vec::new();
        f.extend_from_slice(&tag.to_le_bytes());
        f.extend_from_slice(&channels.to_le_bytes());
        f.extend_from_slice(&rate.to_le_bytes());
        f.extend_from_slice(&(rate * u32::from(block)).to_le_bytes());
        f.extend_from_slice(&block.to_le_bytes());
        f.extend_from_slice(&bits.to_le_bytes());
        f
    }

    fn extensible(sub: u16, channels: u16, rate: u32, container: u16, valid: u16) -> Vec<u8> {
        let mut f = fmt(FORMAT_EXTENSIBLE, channels, rate, container);
        f.extend_from_slice(&22u16.to_le_bytes());
        f.extend_from_slice(&valid.to_le_bytes());
        f.extend_from_slice(&3u32.to_le_bytes());
        f.extend_from_slice(&sub.to_le_bytes());
        f.extend_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71]);
        f
    }

    /// A 16-bit PCM WAV of `samples`.
    pub(crate) fn wav16(channels: u16, rate: u32, samples: &[i16]) -> Vec<u8> {
        let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        wav_with(&fmt(FORMAT_PCM, channels, rate, 16), &[], &data)
    }

    /// An AIFF (or AIFC with `compression`) of big- or little-endian 16-bit samples.
    pub(crate) fn aiff16(channels: u16, rate: u32, samples: &[i16], compression: Option<&[u8; 4]>) -> Vec<u8> {
        let little = compression == Some(b"sowt");
        let mut comm = Vec::new();
        comm.extend_from_slice(&channels.to_be_bytes());
        comm.extend_from_slice(&((samples.len() / usize::from(channels)) as u32).to_be_bytes());
        comm.extend_from_slice(&16u16.to_be_bytes());
        comm.extend_from_slice(&rate_extended(rate));
        if let Some(c) = compression {
            comm.extend_from_slice(c);
            comm.extend_from_slice(&[0]); // empty Pascal string
        }
        let mut ssnd = vec![0u8; 8];
        for s in samples {
            ssnd.extend_from_slice(&if little { s.to_le_bytes() } else { s.to_be_bytes() });
        }
        let mut body = if compression.is_some() { b"AIFC".to_vec() } else { b"AIFF".to_vec() };
        for (id, c) in [(b"COMM", &comm), (b"SSND", &ssnd)] {
            body.extend_from_slice(id);
            body.extend_from_slice(&(c.len() as u32).to_be_bytes());
            body.extend_from_slice(c);
            if c.len() % 2 == 1 {
                body.push(0);
            }
        }
        let mut out = b"FORM".to_vec();
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        out.extend_from_slice(&body);
        out
    }

    fn rate_extended(rate: u32) -> [u8; 10] {
        let exponent = rate.ilog2();
        let mantissa = u64::from(rate) << (63 - exponent);
        let mut b = [0u8; 10];
        b[..2].copy_from_slice(&((16383 + exponent) as u16).to_be_bytes());
        b[2..].copy_from_slice(&mantissa.to_be_bytes());
        b
    }

    const RAMP: [i16; 6] = [0, 1000, -1000, i16::MAX, i16::MIN, 7];

    #[test]
    fn an_os_ready_wav_passes_through_with_its_extra_chunks() {
        let file = wav_with(&fmt(FORMAT_PCM, 2, 48_000, 24), &[(b"vpai", b"abc"), (b"LIST", b"INFOxyz!")], &[1, 2, 3, 4, 5, 6]);
        assert_eq!(to_os_wav(&file).unwrap(), file);
        let mono = wav16(1, 44_100, &RAMP);
        assert_eq!(to_os_wav(&mono).unwrap(), mono);
    }

    #[test]
    fn sixteen_bit_samples_survive_a_rewrite_exactly() {
        let audio = decode(&wav16(2, 44_100, &RAMP)).unwrap();
        assert_eq!((audio.channels, audio.bits, audio.frames()), (2, 16, 3));
        assert_eq!(audio.samples[3], i32::from(i16::MAX) << 16);
        assert_eq!(encode_wav(&audio), wav16(2, 44_100, &RAMP));
    }

    #[test]
    fn eight_bit_wav_becomes_16_bit() {
        let file = wav_with(&fmt(FORMAT_PCM, 1, 44_100, 8), &[], &[128, 255, 0, 192]);
        let out = decode(&to_os_wav(&file).unwrap()).unwrap();
        assert_eq!(out.bits, 16);
        assert_eq!(out.samples, [0, 127 << 24, -128 << 24, 64 << 24]);
    }

    #[test]
    fn deep_and_float_sources_become_24_bit() {
        let ints: Vec<u8> = [0x0123_4500i32, -0x0765_4300].iter().flat_map(|s| s.to_le_bytes()).collect();
        let out = to_os_wav(&wav_with(&fmt(FORMAT_PCM, 1, 48_000, 32), &[], &ints)).unwrap();
        let back = decode(&out).unwrap();
        assert_eq!((back.bits, back.rate), (24, 48_000));
        assert_eq!(back.samples, [0x0123_4500, -0x0765_4300]);

        let floats: Vec<u8> = [0.5f32, -1.0, 2.0].iter().flat_map(|s| s.to_le_bytes()).collect();
        let back = decode(&to_os_wav(&wav_with(&fmt(FORMAT_FLOAT, 1, 44_100, 32), &[], &floats)).unwrap()).unwrap();
        assert_eq!(back.bits, 24);
        assert_eq!(back.samples, [0x4000_0000, i32::MIN, 0x7FFF_FF00], "clipped at full scale");
    }

    #[test]
    fn extensible_wav_is_read_by_its_sub_format_and_rewritten_plain() {
        let data: Vec<u8> = [0x0011_2233_i32 << 8, -256].iter().flat_map(|s| s.to_le_bytes()).collect();
        let file = wav_with(&extensible(FORMAT_PCM, 1, 44_100, 32, 24), &[], &data);
        let out = to_os_wav(&file).unwrap();
        assert_ne!(out, file, "the OS is not trusted with extensible headers");
        let back = decode(&out).unwrap();
        assert_eq!((back.bits, back.samples.clone()), (24, vec![0x1122_3300, -256]));
        let unknown = wav_with(&extensible(0x55, 1, 44_100, 16, 16), &[], &[0, 0]);
        assert!(matches!(decode(&unknown), Err(AudioFileError::Unsupported(_))));
    }

    #[test]
    fn aiff_and_aifc_read_both_byte_orders() {
        for compression in [None, Some(b"NONE"), Some(b"sowt")] {
            let audio = decode(&aiff16(2, 44_100, &RAMP, compression)).unwrap();
            assert_eq!((audio.rate, audio.channels, audio.bits), (44_100, 2, 16), "{compression:?}");
            assert_eq!(encode_wav(&audio), wav16(2, 44_100, &RAMP), "{compression:?}");
        }
        assert!(matches!(decode(&aiff16(1, 44_100, &RAMP, Some(b"ima4"))), Err(AudioFileError::Unsupported(_))));
    }

    #[test]
    fn bad_files_are_refused_with_a_reason() {
        assert!(matches!(decode(b"OggS...."), Err(AudioFileError::Unreadable(_))));
        assert_eq!(decode(&wav16(1, 44_100, &[])), Err(AudioFileError::Empty));
        let odd_rate = wav_with(&fmt(FORMAT_PCM, 1, 4_000_000, 16), &[], &[0; 4]);
        assert!(matches!(to_os_wav(&odd_rate), Err(AudioFileError::Unsupported(_))));
        let four = wav_with(&fmt(FORMAT_PCM, 4, 44_100, 16), &[], &[0; 16]);
        assert_eq!(to_os_wav(&four), Err(AudioFileError::TooManyChannels(4)));
        assert!(matches!(decode(&wav_with(&fmt(2, 1, 44_100, 4), &[], &[0; 4])), Err(AudioFileError::Unsupported(_))));
        let mut cut = wav16(1, 44_100, &RAMP);
        cut.truncate(20);
        assert!(matches!(decode(&cut), Err(AudioFileError::Unreadable(_))));
        assert!(AudioFileError::TooManyChannels(6).to_string().contains("mono or stereo"));
    }

    #[test]
    fn other_rates_are_resampled_to_44k1_keeping_pitch_and_length() {
        // One second of a 1 kHz sine at 22.05 kHz.
        let samples: Vec<i16> =
            (0..22_050).map(|i| ((i as f64 * 1000.0 / 22_050.0 * std::f64::consts::TAU).sin() * 16_000.0) as i16).collect();
        let out = decode(&to_os_wav(&wav16(1, 22_050, &samples)).unwrap()).unwrap();
        assert_eq!(out.rate, 44_100);
        assert_eq!(out.frames(), 44_100);
        // Zero crossings: 2 per cycle, 1000 cycles.
        let crossings = out.samples[1000..43_000].windows(2).filter(|w| (w[0] < 0) != (w[1] < 0)).count();
        let expected = 2.0 * 1000.0 * 42_000.0 / 44_100.0;
        let crossings = f64::from(u32::try_from(crossings).unwrap());
        assert!((crossings - expected).abs() < 3.0, "{crossings} crossings, expected about {expected}");
        let peak = out.samples[1000..43_000].iter().map(|s| (s >> 16).abs()).max().unwrap();
        assert!((15_500..16_500).contains(&peak), "peak {peak}");
    }

    /// Headers that claim far more audio than the file holds are read for what is there: nothing
    /// is sized from the claim.
    #[test]
    fn a_header_claiming_a_huge_file_is_sized_by_what_is_there() {
        // A data chunk claiming 4 GB, holding 800 frames of 8-bit mono at 8 kHz.
        let mut wav = wav_with(&fmt(FORMAT_PCM, 1, 8_000, 8), &[], &[0x90; 800]);
        let at = wav.windows(4).rposition(|w| w == b"data").unwrap() + 4;
        wav[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(os_bytes(&wav), Ok(4_410 * 2));
        let out = to_os_wav(&wav).expect("converted");
        assert_eq!(decode(&out).unwrap().frames(), 4_410);
        // An AIFF whose COMM claims 4 G frames, holding 3.
        let mut aiff = aiff16(1, 22_050, &[1, 2, 3], None);
        let at = aiff.windows(4).position(|w| w == b"COMM").unwrap() + 10;
        aiff[at..at + 4].copy_from_slice(&u32::MAX.to_be_bytes());
        assert_eq!(os_bytes(&aiff), Ok(6 * 2));
        assert_eq!(decode(&to_os_wav(&aiff).unwrap()).unwrap().frames(), 6);
    }

    /// A long recording at a low rate grows when it is resampled to 44.1 kHz: refused from its
    /// header when the result could never fit sample memory, before anything is decoded.
    #[test]
    fn a_long_low_rate_file_is_refused_before_it_is_converted() {
        // 3.2 M frames (6.7 min) of 8-bit mono at 8 kHz: a 3.2 MB file, 35 MB at 44.1 kHz.
        let long = wav_with(&fmt(FORMAT_PCM, 1, 8_000, 8), &[], &vec![0x80; 3_200_000]);
        let refused = to_os_wav(&long).unwrap_err();
        assert_eq!(refused, AudioFileError::TooLong { bytes: 35_280_000, source: false });
        assert_eq!(
            refused.to_string(),
            "too long for the synth: it would take 33.6 MB of sample memory, which holds 22.9 MB"
        );
        // At 1 kHz a much shorter file is too long already.
        let low = wav_with(&fmt(FORMAT_PCM, 1, 1_000, 16), &[], &vec![0; 2 * 400_000]);
        assert!(matches!(os_bytes(&low), Err(AudioFileError::TooLong { source: false, .. })));
        // A high rate shrinks, but the decoded source is bounded too: 8-bit stereo at 384 kHz.
        let high = wav_with(&fmt(FORMAT_PCM, 2, 384_000, 8), &[], &vec![0x80; 2 * 17_000_000]);
        assert_eq!(os_bytes(&high), Err(AudioFileError::TooLong { bytes: 68_000_000, source: true }));
        // Just under the limits it converts.
        let fits = wav_with(&fmt(FORMAT_PCM, 1, 8_000, 8), &[], &vec![0x80; 1_000_000]);
        assert_eq!(os_bytes(&fits), Ok(11_025_000));
    }
}
