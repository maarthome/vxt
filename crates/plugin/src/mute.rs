//! The output mute raised while a random patch is written or anything loads (see `Hub::mute_wanted`),
//! with click-free ramps.
//!
//! The gain moves linearly: 1 to 0 over 10 ms when the mute starts, 0 to 1 over 30 ms when it
//! ends. The engine keeps running underneath, so its ring is still drained; only the level
//! changes.

/// Fade-out length when the mute starts, in seconds.
const FADE_OUT_S: f32 = 0.010;
/// Fade-in length when the mute ends, in seconds.
const FADE_IN_S: f32 = 0.030;

/// Gain of the host output, ramped by the mute. Owned by the audio thread.
pub struct OutputMute {
    gain: f32,
    /// Gain lost per frame while the mute is applied.
    step_down: f32,
    /// Gain gained per frame while the mute is released.
    step_up: f32,
}

impl OutputMute {
    #[must_use]
    pub fn new(sample_rate: f32) -> Self {
        let mut mute = Self { gain: 1.0, step_down: 1.0, step_up: 1.0 };
        mute.set_sample_rate(sample_rate);
        mute
    }

    /// Recompute the ramp steps for `sample_rate`. The gain is kept where it is.
    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.step_down = 1.0 / frames_in(FADE_OUT_S, sample_rate);
        self.step_up = 1.0 / frames_in(FADE_IN_S, sample_rate);
    }

    /// Scale `frames` by the ramped gain, moving the gain towards 0 while `muted` and towards 1
    /// otherwise. Returns `true` when the gain is 0 at the end of the block. Never allocates, and
    /// accepts a block of any length, including none.
    pub fn apply(&mut self, frames: &mut [[f32; 2]], muted: bool) -> bool {
        for frame in frames.iter_mut() {
            // Each ramp snaps its last fraction of a step onto its end, so a ramp ends on exactly 0
            // or 1 and never drifts. The snap is at most half a step, so it is never heard as a jump.
            self.gain = if muted {
                let next = self.gain - self.step_down;
                if next <= 0.5 * self.step_down { 0.0 } else { next }
            } else {
                let next = self.gain + self.step_up;
                if next >= 1.0 - 0.5 * self.step_up { 1.0 } else { next }
            };
            frame[0] *= self.gain;
            frame[1] *= self.gain;
        }
        self.gain == 0.0
    }
}

/// Whole frames in `seconds` at `sample_rate`, at least one.
fn frames_in(seconds: f32, sample_rate: f32) -> f32 {
    (seconds * sample_rate).round().max(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: f32 = 48_000.0;
    const EPS: f32 = 1e-6;

    /// Applies `total` frames of constant 1.0 in blocks of `block`, and returns the left channel and
    /// the value `apply` returned for the last block.
    fn render(mute: &mut OutputMute, muted: bool, total: usize, block: usize) -> (Vec<f32>, bool) {
        let mut out = Vec::with_capacity(total);
        let mut last = false;
        while out.len() < total {
            let n = block.min(total - out.len());
            let mut frames = vec![[1.0_f32, 1.0]; n];
            last = mute.apply(&mut frames, muted);
            out.extend(frames.iter().map(|f| f[0]));
        }
        (out, last)
    }

    /// The largest change between neighbouring samples, starting from `start`.
    fn largest_step(start: f32, samples: &[f32]) -> f32 {
        let mut prev = start;
        let mut largest = 0.0_f32;
        for &s in samples {
            largest = largest.max((s - prev).abs());
            prev = s;
        }
        largest
    }

    #[test]
    fn the_gain_reaches_zero_within_10_ms_and_never_jumps() {
        let mut mute = OutputMute::new(SR);
        let (out, zero_at_end) = render(&mut mute, true, 960, 64);

        let zero_at = out.iter().position(|&s| s == 0.0).expect("the gain reaches zero");
        assert!(zero_at <= 480, "the gain reached zero at frame {zero_at}, after 10 ms");
        assert!(zero_at_end, "apply reports the gain at zero once the fade is over");
        let step = largest_step(1.0, &out);
        assert!(step <= 1.0 / 480.0 + EPS, "the largest step is {step}, a click");
    }

    #[test]
    fn the_gain_returns_within_30_ms() {
        let mut mute = OutputMute::new(SR);
        render(&mut mute, true, 1000, 64);
        let (out, zero_at_end) = render(&mut mute, false, 1600, 64);

        let one_at = out.iter().position(|&s| s >= 1.0).expect("the gain returns to one");
        assert!(one_at <= 1440, "the gain returned at frame {one_at}, after 30 ms");
        assert!(!zero_at_end, "an unmuted block does not report the gain at zero");
        assert!(out.last() == Some(&1.0), "the gain stays at one after the fade");
        let step = largest_step(0.0, &out);
        assert!(step <= 1.0 / 1440.0 + EPS, "the largest step is {step}, a click");
    }

    #[test]
    fn frames_are_still_processed_while_muted() {
        let mut mute = OutputMute::new(SR);
        let mut frames = vec![[0.5_f32, -0.5]; 1000];
        mute.apply(&mut frames, true);
        assert_eq!(frames.len(), 1000, "the block keeps its length");
        assert!(frames[600..].iter().all(|f| *f == [0.0, 0.0]), "a muted block is silent");

        let mut empty: [[f32; 2]; 0] = [];
        assert!(mute.apply(&mut empty, true), "an empty block reports the gain at zero");
    }

    #[test]
    fn an_unmuted_block_passes_through_unchanged() {
        let mut mute = OutputMute::new(SR);
        let mut frames = vec![[1.0_f32, 1.0]; 4];
        assert!(!mute.apply(&mut frames, false), "an unmuted block is not at zero");
        assert_eq!(frames, vec![[1.0, 1.0]; 4], "the gain stays at one while unmuted");
    }

    /// With no mute ever asked for, the output is bit for bit what came in: the gain is exactly one,
    /// so every sample, sign of zero and subnormal included, is multiplied by one.
    #[test]
    fn with_no_mute_every_sample_passes_bit_identical() {
        let mut mute = OutputMute::new(SR);
        // A spread of bit patterns: every exponent, both signs, a few mantissas.
        let samples: Vec<f32> = (0..4096_u32)
            .map(|i| f32::from_bits((i.wrapping_mul(0x9E37_79B9) & !0x7F80_0000) | ((i % 255) << 23)))
            .chain([0.0, -0.0, f32::MIN_POSITIVE, -f32::MIN_POSITIVE, f32::from_bits(1), f32::MAX, f32::MIN, f32::INFINITY])
            .collect();
        let input: Vec<[f32; 2]> = samples.chunks(2).map(|c| [c[0], c.get(1).copied().unwrap_or(0.5)]).collect();
        for block in [1, 64, 511] {
            let mut frames = input.clone();
            for chunk in frames.chunks_mut(block) {
                assert!(!mute.apply(chunk, false));
            }
            let bits = |f: &[[f32; 2]]| f.iter().flat_map(|s| [s[0].to_bits(), s[1].to_bits()]).collect::<Vec<_>>();
            assert_eq!(bits(&frames), bits(&input), "block {block}: the output changed with no mute");
        }
    }

    #[test]
    fn a_new_sample_rate_rescales_the_ramps() {
        let mut mute = OutputMute::new(SR);
        mute.set_sample_rate(96_000.0);
        let (out, _) = render(&mut mute, true, 1920, 64);
        let zero_at = out.iter().position(|&s| s == 0.0).expect("the gain reaches zero");
        assert!(zero_at <= 960, "the gain reached zero at frame {zero_at} at 96 kHz");
    }
}
