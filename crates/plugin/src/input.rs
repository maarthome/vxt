//! The audio the plugin feeds the engine's input: the host's main input and the sidechain, summed.

/// The two channels of `source`, when it has exactly two.
fn stereo<'a>(source: Option<&'a [&mut [f32]]>) -> Option<(&'a [f32], &'a [f32])> {
    match source {
        Some([l, r]) => Some((l, r)),
        _ => None,
    }
}

/// Fills `dest[..n]` with (main + side) * gain per frame, where each source is present only with
/// exactly two channels. Returns the peak absolute level (NaN counts as above any level), or None
/// when neither source is present; `gain` is called once per frame either way, so the caller's
/// smoother advances in step with the host whether or not the engine takes input.
///
/// A source shorter than `dest` contributes only its own length; the frames past it keep the
/// other source's value alone.
pub fn fill_input(
    dest: &mut [[f32; 2]],
    main: Option<&[&mut [f32]]>,
    side: Option<&[&mut [f32]]>,
    mut gain: impl FnMut() -> f32,
) -> Option<f32> {
    let (main, side) = (stereo(main), stereo(side));
    if main.is_none() && side.is_none() {
        for _ in 0..dest.len() {
            gain();
        }
        return None;
    }
    let mut peak = 0.0f32;
    for (i, frame) in dest.iter_mut().enumerate() {
        let g = gain();
        // Starts at -0.0, the additive identity, so a main-only -0.0 sample stays -0.0.
        let mut sum = [-0.0f32; 2];
        for (l, r) in [main, side].into_iter().flatten() {
            if let (Some(l), Some(r)) = (l.get(i), r.get(i)) {
                sum[0] += l;
                sum[1] += r;
            }
        }
        *frame = sum.map(|s| s * g);
        for level in frame.map(f32::abs) {
            if level.is_nan() || level > peak {
                peak = level;
            }
        }
    }
    Some(peak)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs `fill_input` over owned channel data, returning the frames and the peak.
    fn run(
        main: Option<&mut [Vec<f32>]>,
        side: Option<&mut [Vec<f32>]>,
        n: usize,
        gain: f32,
    ) -> (Vec<[f32; 2]>, Option<f32>) {
        let mut dest = vec![[9.0; 2]; n];
        let mut main = main.map(|m| m.iter_mut().map(|c| c.as_mut_slice()).collect::<Vec<_>>());
        let mut side = side.map(|s| s.iter_mut().map(|c| c.as_mut_slice()).collect::<Vec<_>>());
        let peak = fill_input(&mut dest, main.as_deref_mut().map(|m| &*m), side.as_deref_mut().map(|s| &*s), || gain);
        (dest, peak)
    }

    #[test]
    fn main_only_matches_the_old_path() {
        let mut main = [vec![0.5, -0.25], vec![0.1, 0.2]];
        let (dest, peak) = run(Some(&mut main), None, 2, 2.0);
        assert_eq!(dest, [[1.0, 0.2], [-0.5, 0.4]]);
        assert_eq!(peak, Some(1.0));
    }

    #[test]
    fn the_sidechain_sums_with_the_main_input() {
        let mut main = [vec![0.1], vec![0.1]];
        let mut side = [vec![0.2], vec![0.3]];
        let (dest, _) = run(Some(&mut main), Some(&mut side), 1, 1.0);
        assert_eq!(dest, [[0.1 + 0.2, 0.1 + 0.3]]);
    }

    #[test]
    fn no_main_input_reads_only_the_sidechain() {
        let mut side = [vec![0.4], vec![0.4]];
        let (dest, peak) = run(None, Some(&mut side), 1, 1.0);
        assert_eq!(dest, [[0.4, 0.4]]);
        assert_eq!(peak, Some(0.4));
    }

    #[test]
    fn a_sidechain_without_two_channels_is_ignored() {
        let mut main = [vec![0.1, 0.2], vec![0.3, 0.4]];
        let (expected, _) = run(Some(&mut main), None, 2, 1.0);
        assert_eq!(expected, [[0.1, 0.3], [0.2, 0.4]]);
        let mut mono = [vec![0.7, 0.7]];
        let (dest, _) = run(Some(&mut main), Some(&mut mono), 2, 1.0);
        assert_eq!(dest, expected);
        let mut three = [vec![0.7, 0.7], vec![0.7, 0.7], vec![0.7, 0.7]];
        let (dest, _) = run(Some(&mut main), Some(&mut three), 2, 1.0);
        assert_eq!(dest, expected);
    }

    #[test]
    fn main_only_negative_zero_stays_negative_zero() {
        let mut main = [vec![-0.0], vec![-0.0]];
        let (dest, _) = run(Some(&mut main), None, 1, 1.0);
        assert_eq!(dest[0].map(f32::to_bits), [(-0.0f32).to_bits(); 2]);
    }

    #[test]
    fn a_shorter_source_contributes_only_its_own_length() {
        let mut main = [vec![0.5], vec![0.5]];
        let mut side = [vec![0.25, 0.25, 0.25], vec![0.25, 0.25, 0.25]];
        let (dest, _) = run(Some(&mut main), Some(&mut side), 3, 2.0);
        assert_eq!(dest, [[1.5; 2], [0.5; 2], [0.5; 2]]);
        let mut short = [vec![0.5], vec![0.5]];
        let (dest, _) = run(Some(&mut short), None, 3, 2.0);
        assert_eq!(dest, [[1.0; 2], [0.0; 2], [0.0; 2]]);
    }

    #[test]
    fn gain_is_called_once_per_frame_when_sources_are_present() {
        let mut main = [vec![0.1; 4], vec![0.1; 4]];
        let mut dest = [[0.0; 2]; 4];
        let mut calls = 0;
        let main_refs: Vec<&mut [f32]> = main.iter_mut().map(|c| c.as_mut_slice()).collect();
        fill_input(&mut dest, Some(&main_refs), None, || {
            calls += 1;
            1.0
        });
        assert_eq!(calls, dest.len());
    }

    #[test]
    fn no_source_returns_none_and_still_advances_the_gain() {
        let mut dest = [[0.0; 2]; 5];
        let mut calls = 0;
        let peak = fill_input(&mut dest, None, None, || {
            calls += 1;
            1.0
        });
        assert_eq!(peak, None);
        assert_eq!(calls, dest.len());
    }

    #[test]
    fn gain_is_applied_once_to_the_sum() {
        let mut main = [vec![0.1], vec![0.1]];
        let mut side = [vec![0.1], vec![0.1]];
        let (dest, _) = run(Some(&mut main), Some(&mut side), 1, 3.0);
        assert_eq!(dest, [[(0.1 + 0.1) * 3.0; 2]]);
    }

    #[test]
    fn a_nan_on_the_sidechain_counts_as_input() {
        let mut side = [vec![f32::NAN], vec![0.0]];
        let (_, peak) = run(None, Some(&mut side), 1, 1.0);
        assert!(peak.is_some_and(|p| p.is_nan() || p > 0.0));
    }
}
