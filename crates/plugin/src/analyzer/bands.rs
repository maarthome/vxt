//! The 1/3-octave bands behind the HD ANALYZER's bars: 31 band-pass filters, each two cascaded
//! biquads. The filters run in f64, coefficients and state alike: a 25 Hz band at 192 kHz has a
//! pole too close to 1 for f32 to hold.

use std::f64::consts::{LN_2, TAU};

/// Bands on the 1/3-octave axis, 20 Hz to 20 kHz.
pub(crate) const BANDS: usize = 31;

/// Nominal centres in Hz, for the bars' labels.
pub(crate) const CENTRES: [f32; BANDS] = [
    20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0,
    1000.0, 1250.0, 1600.0, 2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0, 10000.0, 12500.0, 16000.0,
    20000.0,
];

/// The level a band reads when nothing reached it: the same floor as the meters.
const FLOOR_DB: f32 = -120.0;
/// Bandwidth of one band in octaves: a third.
const BANDWIDTH_OCTAVES: f64 = 1.0 / 3.0;
/// Biquads cascaded per band.
const STAGES: usize = 2;
/// A band whose upper edge is above this share of the sample rate is not run and reads the floor.
const EDGE_SHARE: f64 = 0.45;
/// Ratio between a band's centre and its upper edge: half a third-octave step is 2^(1/6).
const UPPER_EDGE: f64 = 1.122_462_048_309_373;

/// The shortest window a band's power is averaged over, in seconds.
const MIN_WINDOW_S: f64 = 0.1;
/// Periods of a band's centre frequency its power is averaged over: a low band's power is steady
/// over two of its cycles at least, so a 20 Hz tone does not swing the bar with the 15 ms advance.
const WINDOW_PERIODS: f64 = 2.0;
/// Filter registers and powers below this are set to zero on each take. Decay toward silence would
/// otherwise run into subnormal values, which are slow on x86.
const FLUSH_BELOW: f64 = 1e-20;

/// One band: its coefficients, two cascaded direct-form-II-transposed stages and the mean power of
/// its output.
#[derive(Clone, Copy)]
struct Filter {
    /// Whether the band lies below the rate's usable range.
    active: bool,
    /// Feed-forward gain; the zero at the second tap is `-b0`, and the first is zero.
    b0: f64,
    a1: f64,
    a2: f64,
    /// Per stage, the two state registers.
    state: [[f64; 2]; STAGES],
    /// Mean of the squared output, a one-pole with the band's window as its time constant.
    power: f64,
    /// The share of the squared output the mean takes in each sample.
    gain: f64,
}

impl Filter {
    const INERT: Self = Self {
        active: false,
        b0: 0.0,
        a1: 0.0,
        a2: 0.0,
        state: [[0.0; 2]; STAGES],
        power: 0.0,
        gain: 0.0,
    };

    /// A constant 0 dB peak-gain band-pass at `centre` Hz (RBJ cookbook). Alpha comes from the
    /// bandwidth in octaves, not a fixed Q: the bilinear transform warps frequency, so a fixed Q
    /// narrows the band as the centre nears Nyquist (the 16 kHz band at 44.1 kHz came out about
    /// 2.9 times too narrow). The RBJ form pre-warps the bandwidth with w0 / sin(w0). At low centres
    /// it reduces to Q of about 4.318.
    fn design(centre: f64, rate: f64) -> Self {
        let w0 = TAU * centre / rate;
        let sin = w0.sin();
        let alpha = sin * (LN_2 / 2.0 * BANDWIDTH_OCTAVES * w0 / sin).sinh();
        let a0 = 1.0 + alpha;
        let window = (WINDOW_PERIODS / centre).max(MIN_WINDOW_S);
        Self {
            active: true,
            b0: alpha / a0,
            a1: -2.0 * w0.cos() / a0,
            a2: (1.0 - alpha) / a0,
            gain: 1.0 - (-1.0 / (window * rate)).exp(),
            ..Self::INERT
        }
    }

    /// Runs one sample through both stages and returns the output.
    fn run(&mut self, x: f64) -> f64 {
        let (b0, a1, a2) = (self.b0, self.a1, self.a2);
        let mut sample = x;
        for [z1, z2] in &mut self.state {
            let y = b0 * sample + *z1;
            *z1 = -a1 * y + *z2;
            *z2 = -b0 * sample - a2 * y;
            sample = y;
        }
        sample
    }
}

/// The 31 band-pass filters and the frames they have run since the last take.
pub(crate) struct Bands {
    filters: [Filter; BANDS],
    frames: f64,
}

impl Bands {
    /// Filters for `rate`. Bands whose upper edge is above [`EDGE_SHARE`] of the rate stay inactive.
    pub(crate) fn new(rate: f32) -> Self {
        let rate = f64::from(rate);
        let mut filters = [Filter::INERT; BANDS];
        for (index, filter) in filters.iter_mut().enumerate() {
            let centre = centre_hz(index);
            if centre * UPPER_EDGE <= EDGE_SHARE * rate {
                *filter = Filter::design(centre, rate);
            }
        }
        Self { filters, frames: 0.0 }
    }

    /// Runs one sample through every active band.
    pub(crate) fn process(&mut self, sample: f32) {
        let x = f64::from(sample);
        self.frames += 1.0;
        for filter in self.filters.iter_mut().filter(|filter| filter.active) {
            let y = filter.run(x);
            filter.power += filter.gain * (y * y - filter.power);
        }
    }

    /// Clears the filter state and the power, as on a change of input.
    pub(crate) fn reset(&mut self) {
        for filter in &mut self.filters {
            filter.state = [[0.0; 2]; STAGES];
            filter.power = 0.0;
        }
        self.frames = 0.0;
    }

    /// Whether band `index` runs at this rate. A band above the rate's usable range does not.
    pub(crate) fn is_active(&self, index: usize) -> bool {
        self.filters[index].active
    }

    /// Whether any frame was processed since the last take.
    pub(crate) fn processed(&self) -> bool {
        self.frames > 0.0
    }

    /// The RMS level of each band in dB, over its window, at this call. A band with no frames since
    /// the last call, or one that is inactive at this rate, reads the floor. Takes flush the tiny
    /// values of silence to zero.
    pub(crate) fn take_levels_db(&mut self) -> [f32; BANDS] {
        let frames = self.frames;
        let mut levels = [FLOOR_DB; BANDS];
        for (level, filter) in levels.iter_mut().zip(&mut self.filters) {
            flush(&mut filter.power);
            for [z1, z2] in &mut filter.state {
                flush(z1);
                flush(z2);
            }
            if filter.active && frames > 0.0 {
                #[allow(clippy::cast_possible_truncation, reason = "the level is within the f32 range, at most 0 dB")]
                let db = (10.0 * (filter.power + 1e-12).log10()).max(f64::from(FLOOR_DB)) as f32;
                *level = db;
            }
        }
        self.frames = 0.0;
        levels
    }
}

/// Sets a value below [`FLUSH_BELOW`] in magnitude to zero.
fn flush(value: &mut f64) {
    if value.abs() < FLUSH_BELOW {
        *value = 0.0;
    }
}

/// The exact centre of band `index`: 1000 Hz times 10^(k/10), with k from -17 to 13.
#[allow(clippy::cast_precision_loss, reason = "band indices are below 31")]
fn centre_hz(index: usize) -> f64 {
    let exponent = index as f64 - 17.0;
    1000.0 * 10f64.powf(exponent / 10.0)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::TAU;

    use super::*;

    /// Runs `seconds` of a sine at `hz` and amplitude `amp` through `bands`, continuing from frame `from`.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "test frame counts and sample values stay far below their limits"
    )]
    fn run_tone(bands: &mut Bands, rate: f64, hz: f64, amp: f64, from: &mut usize, seconds: f64) {
        for _ in 0..(seconds * rate) as usize {
            let t = *from as f64 / rate;
            bands.process((amp * (TAU * hz * t).sin()) as f32);
            *from += 1;
        }
    }

    /// The steady band levels for a tone: two seconds to settle, then one measured second.
    fn steady(rate: f32, hz: f64, amp: f64) -> [f32; BANDS] {
        let mut bands = Bands::new(rate);
        let mut from = 0;
        run_tone(&mut bands, f64::from(rate), hz, amp, &mut from, 2.0);
        bands.take_levels_db();
        run_tone(&mut bands, f64::from(rate), hz, amp, &mut from, 1.0);
        bands.take_levels_db()
    }

    /// The level of the band whose nominal centre is `hz`.
    fn band_at(levels: &[f32; BANDS], hz: f32) -> f32 {
        let index = CENTRES.iter().position(|&c| (c - hz).abs() < 0.01).expect("a nominal band centre");
        levels[index]
    }

    #[test]
    fn a_tone_lights_its_own_band() {
        let levels = steady(48_000.0, 1000.0, 1.0);
        let own = band_at(&levels, 1000.0);
        assert!((own - -3.01).abs() < 1.0, "the 1 kHz band reads {own} dB");
        for hz in [500.0, 2000.0] {
            let other = band_at(&levels, hz);
            assert!(other <= own - 20.0, "the {hz} Hz band reads {other} dB, not 20 dB under {own}");
        }
    }

    #[test]
    fn the_low_bands_are_accurate() {
        let levels = steady(48_000.0, 25.0, 1.0);
        let own = band_at(&levels, 25.0);
        assert!((own - -3.01).abs() < 1.0, "the 25 Hz band reads {own} dB");
        for hz in [20.0, 31.5] {
            let neighbour = band_at(&levels, hz);
            assert!(own >= neighbour + 6.0, "the {hz} Hz band reads {neighbour} dB against {own} dB");
        }
    }

    #[test]
    fn the_top_bands_are_accurate() {
        // A 15 kHz tone sits 5.6 % under the 16 kHz band's exact centre. The analog band-pass of Q 4.318,
        // two cascaded stages, gives |H| = 1 / (1 + Q^2 x^2) at offset x; the tone's RMS is -3.01 dB.
        const ANALOG_Q: f64 = 4.318;
        let levels = steady(44_100.0, 15_000.0, 1.0);
        let centre = centre_hz(29);
        let x = 15_000.0 / centre - centre / 15_000.0;
        let expected = -3.01 - 20.0 * (1.0 + ANALOG_Q * ANALOG_Q * x * x).log10();
        let level = band_at(&levels, 16_000.0);
        assert!(
            (f64::from(level) - expected).abs() < 3.0,
            "the 16 kHz band reads {level} dB for a 15 kHz tone at 44.1 kHz, expected {expected} dB"
        );
    }

    /// After a tone and ten seconds of digital silence, taken every 1/60 s, no filter register is
    /// subnormal and every one has decayed to exactly zero.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "block sizes are small whole numbers")]
    #[test]
    fn silence_flushes_the_filter_state() {
        for rate in [48_000.0_f32, 192_000.0] {
            let mut bands = Bands::new(rate);
            let mut from = 0;
            run_tone(&mut bands, f64::from(rate), 25.0, 1.0, &mut from, 1.0);
            bands.take_levels_db();
            let per_block = (rate / 60.0).round() as usize;
            for _ in 0..600 {
                for _ in 0..per_block {
                    bands.process(0.0);
                }
                bands.take_levels_db();
            }
            for (index, filter) in bands.filters.iter().enumerate().filter(|(_, filter)| filter.active) {
                for [z1, z2] in filter.state {
                    for x in [z1, z2] {
                        assert!(x.is_normal() || x == 0.0, "band {index} at {rate} Hz holds a subnormal {x}");
                        assert_eq!(x, 0.0, "band {index} at {rate} Hz still holds {x} after ten seconds of silence");
                    }
                }
                assert_eq!(filter.power, 0.0, "band {index} at {rate} Hz still averages {} after ten seconds of silence", filter.power);
            }
        }
    }

    /// A 20 Hz tone at half scale holds its bar steady once the window has filled: every advance of
    /// 15 ms, from two seconds on, reads -9.03 dB within half a decibel.
    #[allow(clippy::cast_precision_loss, reason = "frame indices stay far below 2^24")]
    #[test]
    fn low_bands_hold_steady() {
        let rate = 48_000.0_f32;
        let mut a = crate::analyzer::analysis::Analyzer::new();
        let mut from = 0;
        let per_step = 720;
        for step in 0..200 {
            let frames: Vec<[f32; 2]> = (from..from + per_step)
                .map(|i| {
                    let s = 0.5 * (std::f32::consts::TAU * 20.0 * i as f32 / rate).sin();
                    [s, s]
                })
                .collect();
            from += per_step;
            for block in frames.chunks(512) {
                a.feed(block, crate::analyzer::tap::Read::Fresh { rate });
            }
            a.advance(0.015);
            if step >= 133 {
                let bar = a.view().bands[0];
                assert!((bar - -9.03).abs() < 0.5, "step {step}: the 20 Hz bar reads {bar} dB");
            }
        }
    }

    #[test]
    fn bands_above_nyquist_read_the_floor() {
        let levels = steady(44_100.0, 15_000.0, 1.0);
        let lit = band_at(&levels, 16_000.0);
        assert!(lit > -30.0, "the 16 kHz band reads {lit} dB for a 15 kHz tone at 44.1 kHz");
        assert_eq!(band_at(&levels, 20_000.0), -120.0, "the 20 kHz band at 44.1 kHz");
    }
}
