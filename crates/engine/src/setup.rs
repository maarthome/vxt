//! Machine construction shared by the batch runner, the engine and the plugin.

use anyhow::{Context, Result};
use machine::board::IrlSource;
use machine::{Machine, Model};

/// IRL level that carries the audio interrupt.
pub const AUDIO_IRL_LEVEL: u8 = 13;
/// CPU cycles between DMA audio blocks used by the engine (the period of `--irl 13:174150`).
pub const AUDIO_PERIOD_CYCLES: u64 = 174_150;

/// Model name mapping from the package reader to the machine.
#[must_use]
pub const fn machine_model(model: vsynth_pkg::Model) -> Model {
    match model {
        vsynth_pkg::Model::VSynth => Model::VSynth,
        vsynth_pkg::Model::VSynthXt => Model::VSynthXt,
    }
}

/// The internal NAND of a package, formatted as `SmartMedia`.
pub struct NandImage {
    /// Raw image as the XT bus sees it.
    pub raw: Vec<u8>,
    /// Geometry the raw image was formatted with.
    pub geometry: ssfdc::Geometry,
    /// Physical block holding the CIS, if one was found.
    pub cis_block: Option<u32>,
}

/// Format the package's internal disk as `SmartMedia`.
///
/// # Errors
/// Fails if the disk size matches no `SmartMedia` geometry or formatting fails.
pub fn nand_image(pkg: &vsynth_pkg::Package) -> Result<NandImage> {
    let geometry = ssfdc::Geometry::for_logical_size(pkg.disk.len())
        .with_context(|| format!("no SmartMedia geometry matches a {}-byte disk image", pkg.disk.len()))?;
    let raw = ssfdc::format(
        &pkg.disk,
        geometry,
        &ssfdc::FormatOptions { skip_first_physical_block: true, write_cis: true },
    )
    .context("formatting internal disk as SmartMedia")?;
    let cis_block = ssfdc::find_cis(&raw, geometry);
    Ok(NandImage { raw, geometry, cis_block })
}

/// The `SmartMedia` geometry of a machine's NAND array, from its raw size: the one place the engine
/// derives it after boot (a loaded snapshot carries the array but not how it was formatted).
#[must_use]
pub fn nand_geometry(raw_len: usize) -> Option<ssfdc::Geometry> {
    ssfdc::Geometry::for_raw_size(raw_len)
}

/// Switch on the DSP audio path exactly as `--irl 13:P --dma-latency P` does, with capture on.
pub fn enable_audio(m: &mut Machine, period: u64) {
    m.board.irl_sources.push(IrlSource::new(AUDIO_IRL_LEVEL, period));
    m.board.soc.dmac.latency_cycles = period;
    m.board.soc.dmac.enabled = true;
    if m.board.dsp_enabled {
        // The DSP output is drained from the chip each chunk; the raw slots are not needed.
        m.board.dsp.set_capture_limit(usize::MAX);
    } else {
        m.board.audio_capture_limit = LIVE_CAPTURE_LIMIT;
    }
}

/// Capture limit for the raw DMA slots when the DSP path is off.
const LIVE_CAPTURE_LIMIT: usize = 1 << 30;
