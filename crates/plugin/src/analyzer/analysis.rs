//! The analysis behind the HD ANALYZER page: turns the copied output into a spectrum curve, meters,
//! an oscilloscope trace and a correlation value. It draws nothing; the page draws from its [`View`].
//!
//! The editor feeds it the frames it read from the copy ([`tap::Read`] says whether a break came
//! before them) and calls [`Analyzer::advance`] once per displayed frame. The algorithm follows the
//! handoff's `render.py`: `spectrum_db` for the spectrum, `render` for the rest.
//!
//! Nothing in [`Analyzer::feed`] or [`Analyzer::advance`] allocates once a rate is set: the history,
//! the FFT plan and every scratch buffer are sized in [`Analyzer::configure`], which runs on the
//! first feed and on a rate change.

use std::f32::consts::TAU;
use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use super::bands::{BANDS, Bands};
use super::tap;

/// Points on the log frequency axis, 20 Hz to 20 kHz.
pub(crate) const POINTS: usize = 220;
/// Points of the scope trace.
pub(crate) const SCOPE_POINTS: usize = 500;

/// The spectrum floor and its top, in dB. The page's range.
const DB_BOT: f32 = -84.0;
const DB_TOP: f32 = -6.0;
/// What silence reads on the meters and the subtitle. Minus infinity would never settle on screen.
const LEVEL_FLOOR_DB: f32 = -120.0;
/// The marker shows only when its point is above this: the spectrum floor plus 12 dB.
const MARKER_FLOOR_DB: f32 = DB_BOT + 12.0;

/// The frame rate the ballistics are quoted in: render.py runs at 60 frames a second.
const FRAMES_PER_SECOND: f32 = 60.0;
/// The longest step one advance takes. A longer gap between frames is one step of this length.
const MAX_STEP_S: f32 = 0.1;
/// Silence is fed only after this long with no frames. Longer than any host block (8192 samples at 44.1 kHz
/// is 186 ms), so the gap between blocks never splices zeros into live audio.
const STALL_SECONDS: f32 = 0.25;
/// Largest sample kept. Full scale is 1, so this is far above any signal, and it keeps the squares finite.
const SAMPLE_LIMIT: f32 = 1.0e6;
/// Differences below this snap to the target, so a value falling toward the floor reaches it
/// exactly instead of stalling a float short of it.
const SNAP: f32 = 0.001;

/// Spectrum and band rise per frame: a peak shows at once, as in render.py.
const SPECTRUM_RISE: f32 = 0.65;
/// Spectrum and band fall per frame: a band drops over about a third of a second, as in render.py.
const SPECTRUM_FALL: f32 = 0.18;
/// Hold line fall, dB per frame: slow enough to read the loudest recent level, as in render.py.
const HOLD_FALL_DB: f32 = 0.35;
/// Meter RMS release per frame. The attack is instant, as in render.py, so a level reads at once.
const METER_RELEASE: f32 = 0.12;
/// Peak dot fall, dB per frame, as in render.py.
const PEAK_DOT_FALL_DB: f32 = 0.4;
/// Subtitle RMS smoothing per frame (0.9 kept, 0.1 new), as in render.py.
const RMS_SMOOTHING: f32 = 0.1;
/// Correlation smoothing per frame (0.92 kept, 0.08 new), as in render.py.
const CORR_SMOOTHING: f32 = 0.08;
/// Scope scale decay per frame: a loud burst fades over about a second, as in render.py.
const SCOPE_SCALE_DECAY: f32 = 0.03;
/// The scope never zooms in past this amplitude, so quiet input shows as quiet.
const SCOPE_SCALE_FLOOR: f32 = 0.25;
/// Headroom above the largest scope sample, so the trace does not touch the frame.
const SCOPE_HEADROOM: f32 = 1.15;

/// The window RMS and correlation read: 200 ms, as in render.py.
const WINDOW_S: f32 = 0.2;
/// The meters' RMS window at 48 kHz: 800 samples, scaled to the host rate.
const METER_WINDOW_48K: f32 = 800.0;
/// The rate the scope's span and the look-around are quoted at.
const NOMINAL_RATE: f32 = 48_000.0;
/// The scope span at the nominal rate, multiplied by [`scope_multiple`] at higher rates.
const SCOPE_SPAN_48K: usize = 640;
/// How far either side of the newest-minus-span point the trigger is searched, at the nominal
/// rate. Scaled by [`scope_multiple`].
const TRIGGER_LOOK_48K: usize = 1200;
/// Taps of the low-passed copy the trigger is found in, as in render.py.
const TRIGGER_TAPS: usize = 24;
/// Taps of the scope's trace smoothing, centred, as in render.py.
const TRACE_TAPS: usize = 9;
/// Taps of the spectrum's smoothing across points, as in render.py.
const SPECTRUM_TAPS: usize = 7;
/// Extra history past the scope's needs, so every read stays inside the copy.
const SCOPE_MARGIN: usize = 64;

/// The spectrum's tilt, dB per octave, so music reads flat (render.py).
const TILT_DB_PER_OCTAVE: f32 = 3.0;

/// Which signal the spectrum, the bands and the scope show. The meters and the correlation always
/// read both channels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Input {
    #[default]
    Both,
    Left,
    Right,
}

/// Which way the scope's trigger crosses zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Edge {
    #[default]
    Rise,
    Fall,
}

/// One channel's levels, both in dB.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Meter {
    pub(crate) rms_db: f32,
    pub(crate) peak_db: f32,
}

/// Everything the page draws. Written by [`Analyzer::advance`], read by the page.
#[derive(Clone, Debug)]
pub(crate) struct View {
    pub(crate) rate: f32,
    pub(crate) fft_size: usize,
    pub(crate) curve: [f32; POINTS],
    pub(crate) hold: [f32; POINTS],
    /// The 1/3-octave bars, in dB, moving with the spectrum's ballistics.
    pub(crate) bands: [f32; BANDS],
    /// Whether each band runs at the current rate. A band past the rate's range is drawn absent.
    pub(crate) band_active: [bool; BANDS],
    /// The bars' hold line, in dB.
    pub(crate) band_hold: [f32; BANDS],
    /// Point index and its frequency in Hz, when the strongest point in 40 Hz to 12 kHz is above
    /// the marker floor.
    pub(crate) marker: Option<(usize, f32)>,
    pub(crate) rms_db: f32,
    pub(crate) peak_db: f32,
    pub(crate) meters: [Meter; 2],
    pub(crate) corr: f32,
    /// Scope samples normalised to -1..=1 about the centre line.
    pub(crate) scope: [f32; SCOPE_POINTS],
    /// Where the trigger sits across the scope, 0..=1.
    pub(crate) trigger: f32,
    pub(crate) scope_ms: f32,
}

/// The band of one spectrum point: the mean power of the bins in it, or, when no bin falls in it,
/// the power interpolated between two bins.
#[derive(Clone, Copy)]
enum Band {
    Bins { lo: usize, hi: usize },
    Interp { k: usize, frac: f32 },
}

pub(crate) struct Analyzer {
    input: Input,
    edge: Edge,
    view: View,
    /// The host sample rate of the current run; zero until the first feed that carries one.
    rate: f32,
    /// The newest frames, as a ring. `head` is the slot the next frame goes in, which holds the
    /// oldest frame.
    history: Vec<[f32; 2]>,
    head: usize,
    /// Whether a frame arrived since the last advance.
    pending: bool,
    /// Seconds advanced with no frame since the last one arrived.
    idle_s: f32,
    /// Largest absolute sample per channel since the last advance.
    frame_peak: [f32; 2],
    /// The peak each channel measured last, in dB. `reset_peaks` drops the dots to it.
    last_peak_db: [f32; 2],
    /// The scope's scale, decaying toward its floor.
    scope_amp: f32,
    /// Samples in the 200 ms window, and the scope's span and its look-around at the current rate.
    window_len: usize,
    span: usize,
    look: usize,
    fft: Option<Arc<dyn Fft<f32>>>,
    fft_buf: Vec<Complex<f32>>,
    fft_scratch: Vec<Complex<f32>>,
    window: Vec<f32>,
    power: Vec<f32>,
    bands: [Band; POINTS],
    /// The 1/3-octave filters, run on every frame of the chosen input that enters the history.
    filters: Bands,
    /// The bars' target in dB: the last band levels measured, kept across advances that process nothing.
    band_target: [f32; BANDS],
    /// The chosen input, oldest first, the length of the history.
    picked: Vec<f32>,
    lowpass: Vec<f32>,
    wave: Vec<f32>,
}

impl Default for Analyzer {
    fn default() -> Self {
        Self::new()
    }
}

impl Analyzer {
    pub(crate) fn new() -> Self {
        Self {
            input: Input::default(),
            edge: Edge::default(),
            view: silent_view(),
            rate: 0.0,
            history: Vec::new(),
            head: 0,
            pending: false,
            idle_s: 0.0,
            frame_peak: [0.0; 2],
            last_peak_db: [LEVEL_FLOOR_DB; 2],
            scope_amp: SCOPE_SCALE_FLOOR,
            window_len: 0,
            span: 0,
            look: 0,
            fft: None,
            fft_buf: Vec::new(),
            fft_scratch: Vec::new(),
            window: Vec::new(),
            power: Vec::new(),
            bands: [Band::Interp { k: 0, frac: 0.0 }; POINTS],
            filters: Bands::new(0.0),
            band_target: [DB_BOT; BANDS],
            picked: Vec::new(),
            lowpass: Vec::new(),
            wave: Vec::new(),
        }
    }

    /// Appends the frames the editor read. A rate change restarts the analysis, and so does an
    /// overrun that carries frames. An overrun with no frames drops only the meters' peaks.
    #[allow(clippy::needless_pass_by_value, reason = "the editor hands the read over by value, as the copy reports it")]
    pub(crate) fn feed(&mut self, frames: &[[f32; 2]], read: tap::Read) {
        let (rate, overrun) = match read {
            tap::Read::Fresh { rate } => (rate, false),
            tap::Read::Overrun { rate } => (rate, true),
        };
        if !(rate.is_finite() && rate > 0.0) {
            return;
        }
        if rate.to_bits() != self.rate.to_bits() {
            self.configure(rate);
        }
        if overrun && !frames.is_empty() {
            // Frames after a break are not the audio before it: the analysis starts again from them.
            self.restart();
        } else if overrun {
            for meter in &mut self.view.meters {
                meter.peak_db = LEVEL_FLOOR_DB;
            }
            self.refresh_peak_db();
        }
        let len = self.history.len();
        for frame in frames {
            let sample = [clean(frame[0]), clean(frame[1])];
            self.history[self.head] = sample;
            self.head = (self.head + 1) % len;
            for (peak, value) in self.frame_peak.iter_mut().zip(sample) {
                *peak = peak.max(value.abs());
            }
            self.filters.process(pick(self.input, sample));
        }
        self.pending |= !frames.is_empty();
    }

    /// Recomputes the display from the history and applies the ballistics for `dt` seconds. Once no
    /// frame has arrived for [`STALL_SECONDS`], each call first feeds `dt` seconds of silence, so a
    /// stalled copy decays to the floor instead of freezing. Shorter gaps leave the history alone.
    pub(crate) fn advance(&mut self, dt: f32) {
        if self.rate <= 0.0 {
            return;
        }
        let dt = if dt.is_finite() { dt.clamp(0.0, MAX_STEP_S) } else { 0.0 };
        if self.pending {
            self.idle_s = 0.0;
        } else {
            self.idle_s += dt;
            if self.idle_s >= STALL_SECONDS {
                let silence = samples_in(dt, self.rate);
                self.push_silence(silence);
            }
        }
        self.pending = false;
        self.fill_picked();
        self.update_spectrum(dt);
        self.update_bands(dt);
        self.update_levels(dt);
        self.update_scope(dt);
        self.frame_peak = [0.0; 2];
    }

    /// Sets the chosen input. A change clears the band filters, so they do not ring with the old
    /// channel, and drops the holds to the current values.
    pub(crate) fn set_input(&mut self, input: Input) {
        if input != self.input {
            self.input = input;
            self.filters.reset();
            self.view.hold = self.view.curve;
            self.view.band_hold = self.view.bands;
        }
    }

    pub(crate) fn set_edge(&mut self, edge: Edge) {
        self.edge = edge;
    }

    /// Drops the hold line and the band holds to the current curve, and the meters' peak dots to
    /// the peak each channel last measured.
    pub(crate) fn reset_peaks(&mut self) {
        self.view.hold = self.view.curve;
        self.view.band_hold = self.view.bands;
        for (meter, last) in self.view.meters.iter_mut().zip(self.last_peak_db) {
            meter.peak_db = last;
        }
        self.refresh_peak_db();
    }

    /// Starts a new run at the current rate: the history, band filters, holds and meter peaks go back
    /// to the floor, while the chosen input and edge stay. The page calls it when it goes live, so the
    /// display never shows audio from before it was last drawn. A no-op before the first feed. It
    /// clears the buffers in place and allocates nothing.
    pub(crate) fn restart(&mut self) {
        if self.rate > 0.0 {
            self.clear_run();
        }
    }

    pub(crate) fn input(&self) -> Input {
        self.input
    }

    pub(crate) fn edge(&self) -> Edge {
        self.edge
    }

    pub(crate) fn view(&self) -> &View {
        &self.view
    }

    /// Restarts the analysis at `rate`: a fresh history, FFT plan and scratch, and a display at the
    /// floor. The only place that allocates.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "window and span lengths are small non-negative products of the rate, rounded"
    )]
    fn configure(&mut self, rate: f32) {
        let fft_size = fft_size_for(rate);
        let multiple = scope_multiple(rate);
        let span = SCOPE_SPAN_48K * multiple;
        let look = TRIGGER_LOOK_48K * multiple;
        let window_len = (WINDOW_S * rate).round() as usize;
        let meter_window = (METER_WINDOW_48K * rate / NOMINAL_RATE).round() as usize;
        let scope_need = span + look + span / 4 + SCOPE_MARGIN;
        let len = fft_size.max(window_len).max(scope_need).max(meter_window);

        let fft = FftPlanner::new().plan_fft_forward(fft_size);
        let zero = Complex::new(0.0, 0.0);
        self.fft_buf = vec![zero; fft_size];
        self.fft_scratch = vec![zero; fft.get_inplace_scratch_len()];
        self.fft = Some(fft);
        self.window = (0..fft_size)
            .map(|i| 0.5 - 0.5 * (TAU * count_f32(i) / count_f32(fft_size - 1)).cos())
            .collect();
        self.power = vec![0.0; fft_size / 2 + 1];
        self.bands = bands_for(fft_size, rate);
        self.history = vec![[0.0; 2]; len];
        self.picked = vec![0.0; len];
        self.lowpass = vec![0.0; len];
        self.wave = vec![0.0; span];
        self.window_len = window_len;
        self.span = span;
        self.look = look;
        self.rate = rate;
        self.clear_run();
    }

    /// Puts the run back to the floor at the current rate, in place: the history, the filters, the
    /// holds and the meter peaks. The input and edge stay.
    fn clear_run(&mut self) {
        self.filters = Bands::new(self.rate);
        self.band_target = [DB_BOT; BANDS];
        self.history.fill([0.0; 2]);
        self.picked.fill(0.0);
        self.head = 0;
        self.pending = false;
        self.idle_s = 0.0;
        self.frame_peak = [0.0; 2];
        self.last_peak_db = [LEVEL_FLOOR_DB; 2];
        self.scope_amp = SCOPE_SCALE_FLOOR;
        self.view = silent_view();
        self.view.rate = self.rate;
        self.view.fft_size = self.fft_buf.len();
        self.view.scope_ms = count_f32(self.span) / self.rate * 1000.0;
        self.view.band_active = std::array::from_fn(|i| self.filters.is_active(i));
    }

    /// Adds `n` frames of silence to the history and runs them through the band filters.
    fn push_silence(&mut self, n: usize) {
        let len = self.history.len();
        for _ in 0..n {
            self.history[self.head] = [0.0; 2];
            self.head = (self.head + 1) % len;
            self.filters.process(0.0);
        }
    }

    /// Copies the chosen input into `picked`, oldest first.
    fn fill_picked(&mut self) {
        let len = self.history.len();
        let mut at = self.head;
        for slot in &mut self.picked {
            *slot = pick(self.input, self.history[at]);
            at = (at + 1) % len;
        }
    }

    /// The frame `back` frames before the newest one (0 is the newest).
    fn newest(&self, back: usize) -> [f32; 2] {
        let len = self.history.len();
        self.history[(self.head + len - 1 - back) % len]
    }

    /// The spectrum over the newest FFT-sized window, its bands and the marker.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "point indices and bin counts are small; the frequency tables are approximate by design"
    )]
    fn update_spectrum(&mut self, dt: f32) {
        let Some(fft) = self.fft.clone() else { return };
        let n = self.fft_buf.len();
        let start = self.picked.len() - n;
        for (i, slot) in self.fft_buf.iter_mut().enumerate() {
            *slot = Complex::new(self.picked[start + i] * self.window[i], 0.0);
        }
        fft.process_with_scratch(&mut self.fft_buf, &mut self.fft_scratch);
        let norm = n as f32 / 4.0;
        for (power, bin) in self.power.iter_mut().zip(&self.fft_buf) {
            let magnitude = bin.norm() / norm;
            *power = magnitude * magnitude;
        }

        let mut raw = [0.0_f32; POINTS];
        for (i, (db, band)) in raw.iter_mut().zip(&self.bands).enumerate() {
            let mean = match *band {
                Band::Bins { lo, hi } => {
                    let bins = &self.power[lo..=hi];
                    bins.iter().sum::<f32>() / bins.len() as f32
                }
                Band::Interp { k, frac } => self.power[k] * (1.0 - frac) + self.power[k + 1] * frac,
            };
            *db = 10.0 * (mean + 1e-12).log10() + TILT_DB_PER_OCTAVE * (point_hz(i) / 1000.0).log2();
        }

        let mut target = [0.0_f32; POINTS];
        for (i, out) in target.iter_mut().enumerate() {
            let sum: f32 = (0..SPECTRUM_TAPS)
                .map(|j| raw[(i + j).saturating_sub(SPECTRUM_TAPS / 2).min(POINTS - 1)])
                .sum();
            *out = (sum / SPECTRUM_TAPS as f32).clamp(DB_BOT, DB_TOP);
        }

        let rise = ease(SPECTRUM_RISE, dt);
        let fall = ease(SPECTRUM_FALL, dt);
        let hold_step = HOLD_FALL_DB * dt * FRAMES_PER_SECOND;
        for i in 0..POINTS {
            let value = self.view.curve[i];
            let coef = if target[i] > value { rise } else { fall };
            let curve = approach(value, target[i], coef);
            self.view.curve[i] = curve;
            self.view.hold[i] = (self.view.hold[i] - hold_step).max(curve);
        }

        let mut marker: Option<(usize, f32)> = None;
        let mut strongest = f32::NEG_INFINITY;
        for (i, &db) in self.view.curve.iter().enumerate() {
            let hz = point_hz(i);
            if hz > 40.0 && hz < 12_000.0 && db > strongest {
                strongest = db;
                marker = Some((i, hz));
            }
        }
        self.view.marker = marker.filter(|_| strongest > MARKER_FLOOR_DB);
    }

    /// Moves the bars toward their target with the spectrum's rise, fall and hold. The target is the
    /// band levels of the last advance that processed frames; an advance that processed none keeps
    /// it, so a gap between blocks does not drop the bars. Stall silence is processed, so the bars
    /// still fall once audio stops.
    fn update_bands(&mut self, dt: f32) {
        let processed = self.filters.processed();
        let levels = self.filters.take_levels_db();
        if processed {
            self.band_target = levels.map(|level| level.clamp(DB_BOT, DB_TOP));
        }
        let rise = ease(SPECTRUM_RISE, dt);
        let fall = ease(SPECTRUM_FALL, dt);
        let hold_step = HOLD_FALL_DB * dt * FRAMES_PER_SECOND;
        for (i, &target) in self.band_target.iter().enumerate() {
            let value = self.view.bands[i];
            let coef = if target > value { rise } else { fall };
            let bar = approach(value, target, coef);
            self.view.bands[i] = bar;
            self.view.band_hold[i] = (self.view.band_hold[i] - hold_step).max(bar);
        }
    }

    /// The subtitle's RMS, the meters and the correlation.
    fn update_levels(&mut self, dt: f32) {
        let picked = &self.picked[self.picked.len() - self.window_len..];
        let mean_square = picked.iter().map(|x| x * x).sum::<f32>() / count_f32(self.window_len);
        let rms = power_db(mean_square);
        self.view.rms_db = approach(self.view.rms_db, rms, ease(RMS_SMOOTHING, dt));

        let meter_len = self.meter_window();
        let peak_fall = PEAK_DOT_FALL_DB * dt * FRAMES_PER_SECOND;
        for c in 0..2 {
            let square: f32 = (0..meter_len).map(|back| self.newest(back)[c].powi(2)).sum();
            let level = power_db(square / count_f32(meter_len));
            let meter = &mut self.view.meters[c];
            meter.rms_db = if level > meter.rms_db {
                level
            } else {
                approach(meter.rms_db, level, ease(METER_RELEASE, dt))
            };
            let peak = amp_db(self.frame_peak[c]);
            self.last_peak_db[c] = peak;
            meter.peak_db = if peak > meter.peak_db { peak } else { (meter.peak_db - peak_fall).max(LEVEL_FLOOR_DB) };
        }
        self.refresh_peak_db();

        let window = self.window_len;
        let (mut sum_l, mut sum_r) = (0.0_f32, 0.0_f32);
        for back in 0..window {
            let [l, r] = self.newest(back);
            sum_l += l;
            sum_r += r;
        }
        let (mean_l, mean_r) = (sum_l / count_f32(window), sum_r / count_f32(window));
        let (mut cov, mut var_l, mut var_r) = (0.0_f32, 0.0_f32, 0.0_f32);
        for back in 0..window {
            let [l, r] = self.newest(back);
            let (dl, dr) = (l - mean_l, r - mean_r);
            cov += dl * dr;
            var_l += dl * dl;
            var_r += dr * dr;
        }
        // A silent side has no correlation to read; render.py reads it as 1.
        let mean_square_l = var_l / count_f32(window);
        let mean_square_r = var_r / count_f32(window);
        let target = if mean_square_l <= SILENT_VARIANCE || mean_square_r <= SILENT_VARIANCE {
            1.0
        } else {
            (cov / (var_l * var_r).sqrt()).clamp(-1.0, 1.0)
        };
        self.view.corr = approach(self.view.corr, target, ease(CORR_SMOOTHING, dt));
    }

    /// The meters' RMS window in samples at the current rate.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the window is a small non-negative product of the rate, rounded"
    )]
    fn meter_window(&self) -> usize {
        (METER_WINDOW_48K * self.rate / NOMINAL_RATE).round() as usize
    }

    /// The scope trace: the trigger is the zero crossing nearest the newest-minus-span point, the
    /// trace starts a quarter span before it and is normalised by a decaying scale.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "sample indices and the span are small; the trace is sampled at the nearest index"
    )]
    fn update_scope(&mut self, dt: f32) {
        let span = self.span;
        let quarter = span / 4;
        let len = self.picked.len();
        let anchor = len - span;
        let lo = anchor - self.look;
        let hi = anchor + quarter - 4;

        for i in lo..=hi + 1 {
            let taps = &self.picked[i - TRIGGER_TAPS / 2..i + TRIGGER_TAPS / 2];
            self.lowpass[i] = taps.iter().sum::<f32>() / TRIGGER_TAPS as f32;
        }
        let mut trig = anchor;
        let mut nearest = usize::MAX;
        for i in lo..=hi {
            let (a, b) = (self.lowpass[i], self.lowpass[i + 1]);
            let crosses = match self.edge {
                Edge::Rise => a <= 0.0 && b > 0.0,
                Edge::Fall => a >= 0.0 && b < 0.0,
            };
            let distance = i.abs_diff(anchor);
            if crosses && distance < nearest {
                nearest = distance;
                trig = i;
            }
        }

        let start = trig - quarter;
        let mut peak = 0.0_f32;
        for (k, value) in self.wave.iter_mut().enumerate() {
            let at = start + k;
            let taps = &self.picked[at - TRACE_TAPS / 2..=at + TRACE_TAPS / 2];
            *value = taps.iter().sum::<f32>() / TRACE_TAPS as f32;
            peak = peak.max(value.abs());
        }
        let target = (peak * SCOPE_HEADROOM).max(SCOPE_SCALE_FLOOR);
        let decayed = self.scope_amp * (1.0 - SCOPE_SCALE_DECAY).powf(dt * FRAMES_PER_SECOND);
        self.scope_amp = target.max(decayed);
        for (j, point) in self.view.scope.iter_mut().enumerate() {
            let index = j * (span - 1) / (SCOPE_POINTS - 1);
            *point = (self.wave[index] / self.scope_amp).clamp(-1.0, 1.0);
        }
        self.view.trigger = (trig - start) as f32 / span as f32;
    }

    /// Makes the view's peak subtitle the larger of the two peak dots.
    fn refresh_peak_db(&mut self) {
        self.view.peak_db = self.view.meters[0].peak_db.max(self.view.meters[1].peak_db);
    }
}

/// Below this mean square a channel counts as silent for the correlation (render.py: std 1e-6).
const SILENT_VARIANCE: f32 = 1e-12;

/// A display at the floor: silence on every meter and the spectrum at its bottom.
fn silent_view() -> View {
    View {
        rate: 0.0,
        fft_size: 0,
        curve: [DB_BOT; POINTS],
        hold: [DB_BOT; POINTS],
        bands: [DB_BOT; BANDS],
        band_hold: [DB_BOT; BANDS],
        band_active: [false; BANDS],
        marker: None,
        rms_db: LEVEL_FLOOR_DB,
        peak_db: LEVEL_FLOOR_DB,
        meters: [Meter { rms_db: LEVEL_FLOOR_DB, peak_db: LEVEL_FLOOR_DB }; 2],
        corr: 1.0,
        scope: [0.0; SCOPE_POINTS],
        trigger: 0.25,
        scope_ms: 0.0,
    }
}

/// A count as a float. Every count here stays far below 2^24, where f32 is exact.
#[allow(clippy::cast_precision_loss, reason = "counts here stay far below 2^24, where f32 is exact")]
fn count_f32(n: usize) -> f32 {
    n as f32
}

/// Replaces a non-finite sample with silence and limits the rest, so no displayed value can be NaN or
/// infinite.
fn clean(sample: f32) -> f32 {
    if sample.is_finite() { sample.clamp(-SAMPLE_LIMIT, SAMPLE_LIMIT) } else { 0.0 }
}

/// The signal the chosen input shows, from one frame.
fn pick(input: Input, frame: [f32; 2]) -> f32 {
    match input {
        Input::Both => frame[0].midpoint(frame[1]),
        Input::Left => frame[0],
        Input::Right => frame[1],
    }
}

/// The FFT size for a rate: a bin stays about 11.7 Hz wide at 48 kHz and the window about 85 ms.
fn fft_size_for(rate: f32) -> usize {
    if rate < 66_000.0 {
        4096
    } else if rate < 132_000.0 {
        8192
    } else {
        16_384
    }
}

/// The scope span's multiple of 640 samples: one at 44.1 and 48 kHz, two at 88.2 and 96 kHz.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "a small non-negative rounded ratio")]
fn scope_multiple(rate: f32) -> usize {
    (rate / NOMINAL_RATE).round().max(1.0) as usize
}

/// Samples in `seconds` at `rate`, rounded.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "a small non-negative rounded count")]
fn samples_in(seconds: f32, rate: f32) -> usize {
    (seconds * rate).round() as usize
}

/// The frequency of spectrum point `i`: log-spaced from 20 Hz to 20 kHz.
#[allow(clippy::cast_precision_loss, reason = "point indices are below 2^24")]
fn point_hz(i: usize) -> f32 {
    20.0 * 1000f32.powf(i as f32 / (POINTS - 1) as f32)
}

/// The band of each point: a seventh of an octave either side of its frequency.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "bin indices are small; a band with no bin interpolates between the two bins around it"
)]
fn bands_for(fft_size: usize, rate: f32) -> [Band; POINTS] {
    let half = fft_size / 2;
    let bin_hz = rate / fft_size as f32;
    let seventh = 2f32.powf(1.0 / 7.0);
    let mut bands = [Band::Interp { k: 0, frac: 0.0 }; POINTS];
    for (i, band) in bands.iter_mut().enumerate() {
        let hz = point_hz(i);
        let lo = (hz / seventh / bin_hz).ceil() as usize;
        let hi = ((hz * seventh / bin_hz).floor() as usize).min(half);
        *band = if lo <= hi {
            Band::Bins { lo, hi }
        } else {
            let position = hz / bin_hz;
            let k = (position.floor() as usize).min(half - 1);
            Band::Interp { k, frac: (position - k as f32).clamp(0.0, 1.0) }
        };
    }
    bands
}

/// The share of the way to `target` a value moves in one step with per-frame coefficient `coef`.
fn ease(coef: f32, dt: f32) -> f32 {
    1.0 - (1.0 - coef).powf(dt * FRAMES_PER_SECOND)
}

/// Moves `value` toward `target` by the share `coef`, snapping once it is within [`SNAP`].
fn approach(value: f32, target: f32, coef: f32) -> f32 {
    if !value.is_finite() {
        return target;
    }
    if (target - value).abs() < SNAP { target } else { value + (target - value) * coef }
}

/// Power in dB, never below the floor.
fn power_db(power: f32) -> f32 {
    (10.0 * (power + 1e-12).log10()).max(LEVEL_FLOOR_DB)
}

/// Amplitude in dB, never below the floor.
fn amp_db(amp: f32) -> f32 {
    (20.0 * (amp + 1e-9).log10()).max(LEVEL_FLOOR_DB)
}

#[cfg(test)]
mod tests {
    use std::f32::consts::TAU;

    use super::*;
    use crate::analyzer::bands::CENTRES;

    /// Plays `seconds` of `sample(t)` in 1/60 s blocks, advancing once per block, so the display
    /// settles. `from` is the frame index the next block starts at, so a tone keeps its phase.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "test rates and durations are small whole numbers"
    )]
    fn play(a: &mut Analyzer, rate: f32, from: &mut usize, seconds: f32, sample: impl Fn(f32) -> [f32; 2]) {
        let per_block = (rate / 60.0).round() as usize;
        for _ in 0..(seconds * 60.0) as usize {
            let frames: Vec<[f32; 2]> = (*from..*from + per_block).map(|i| sample(i as f32 / rate)).collect();
            a.feed(&frames, tap::Read::Fresh { rate });
            a.advance(1.0 / 60.0);
            *from += per_block;
        }
    }

    fn sine(hz: f32, amp: f32) -> impl Fn(f32) -> [f32; 2] {
        move |t| {
            let s = amp * (TAU * hz * t).sin();
            [s, s]
        }
    }

    /// Plays `seconds` of the tone at `rate` from frame 0.
    fn settle(a: &mut Analyzer, rate: f32, seconds: f32, sample: impl Fn(f32) -> [f32; 2]) {
        let mut from = 0;
        play(a, rate, &mut from, seconds, sample);
    }

    fn assert_all_at_floor(curve: &[f32]) {
        for (i, &db) in curve.iter().enumerate() {
            assert!((db - DB_BOT).abs() < 1e-3, "point {i} is {db} dB, not the floor");
        }
    }

    #[test]
    fn a_full_scale_sine_peaks_at_zero_and_reads_rms_minus_three() {
        let mut a = Analyzer::new();
        settle(&mut a, 48_000.0, 2.0, sine(1000.0, 1.0));
        for (c, m) in a.view().meters.iter().enumerate() {
            assert!(m.peak_db.abs() < 0.05, "channel {c} peak {} dB", m.peak_db);
            assert!((m.rms_db - -3.01).abs() < 0.1, "channel {c} RMS {} dB", m.rms_db);
        }
    }

    #[test]
    fn the_marker_finds_the_tone() {
        let mut a = Analyzer::new();
        settle(&mut a, 48_000.0, 2.0, sine(2000.0, 0.5));
        let (_, hz) = a.view().marker.expect("a 2 kHz tone has a marker");
        assert!((hz - 2000.0).abs() < 0.03 * 2000.0, "marker at {hz} Hz");
    }

    #[test]
    fn correlation_reads_plus_and_minus_one() {
        let mut same = Analyzer::new();
        settle(&mut same, 48_000.0, 2.0, sine(1000.0, 0.5));
        assert!(same.view().corr > 0.99, "L = R gives {}", same.view().corr);

        let mut opposite = Analyzer::new();
        settle(&mut opposite, 48_000.0, 2.0, |t| {
            let s = 0.5 * (TAU * 1000.0 * t).sin();
            [s, -s]
        });
        assert!(opposite.view().corr < -0.99, "L = -R gives {}", opposite.view().corr);
    }

    #[test]
    fn the_input_choice_picks_the_channel() {
        let left_only = |t: f32| [0.5 * (TAU * 1000.0 * t).sin(), 0.0];
        let mut a = Analyzer::new();
        a.set_input(Input::Right);
        settle(&mut a, 48_000.0, 1.0, left_only);
        assert_all_at_floor(&a.view().curve);

        a.set_input(Input::Left);
        settle(&mut a, 48_000.0, 1.0, left_only);
        assert!(a.view().marker.is_some(), "the left channel's tone is found");
    }

    /// A restart is a new run: the history, filters, holds and meter peaks of the earlier audio are
    /// gone, and the input and edge the page chose stay.
    #[test]
    fn restart_clears_history_holds_and_peaks() {
        let mut a = Analyzer::new();
        a.set_input(Input::Left);
        a.set_edge(Edge::Fall);
        settle(&mut a, 48_000.0, 1.0, sine(1000.0, 0.5));
        assert!(a.view().hold.iter().any(|&db| db > -20.0), "the tone is held before the restart");
        assert!(a.view().meters[0].peak_db > -20.0, "the tone set the meter peak before the restart");

        a.restart();
        a.advance(1.0 / 60.0);
        assert_all_at_floor(&a.view().curve);
        assert_all_at_floor(&a.view().hold);
        assert_all_at_floor(&a.view().bands);
        assert_all_at_floor(&a.view().band_hold);
        for meter in a.view().meters {
            assert!((meter.peak_db - LEVEL_FLOOR_DB).abs() < 1e-3, "peak {} is not the floor", meter.peak_db);
            assert!((meter.rms_db - LEVEL_FLOOR_DB).abs() < 1e-3, "rms {} is not the floor", meter.rms_db);
        }
        assert_eq!((a.input(), a.edge()), (Input::Left, Edge::Fall), "the page's choices stay");
    }

    #[test]
    fn silence_decays_to_the_floor() {
        let mut a = Analyzer::new();
        settle(&mut a, 48_000.0, 1.0, sine(1000.0, 0.5));
        for _ in 0..300 {
            a.advance(1.0 / 60.0);
        }
        assert_all_at_floor(&a.view().curve);
        assert_all_at_floor(&a.view().bands);
    }

    #[test]
    fn fft_size_and_scope_span_follow_the_rate() {
        for (rate, fft_size, scope_ms) in [
            (44_100.0, 4096, 14.5),
            (48_000.0, 4096, 13.3),
            (88_200.0, 8192, 14.5),
            (96_000.0, 8192, 13.3),
            (176_400.0, 16_384, 14.5),
            (192_000.0, 16_384, 13.3),
        ] {
            let mut a = Analyzer::new();
            a.feed(&vec![[0.0, 0.0]; 800], tap::Read::Fresh { rate });
            a.advance(1.0 / 60.0);
            let v = a.view();
            assert_eq!(v.rate, rate);
            assert_eq!(v.fft_size, fft_size, "FFT size at {rate} Hz");
            assert!((v.scope_ms - scope_ms).abs() < 0.05, "scope span {} ms at {rate} Hz", v.scope_ms);
        }
    }

    #[test]
    fn a_rate_change_restarts_the_analysis() {
        let mut a = Analyzer::new();
        settle(&mut a, 48_000.0, 2.0, sine(1000.0, 0.5));
        a.feed(&vec![[0.0, 0.0]; 1600], tap::Read::Fresh { rate: 96_000.0 });
        a.advance(1.0 / 60.0);
        assert_eq!(a.view().rate, 96_000.0);
        assert_all_at_floor(&a.view().curve);
    }

    #[test]
    fn non_finite_samples_stay_finite() {
        let mut a = Analyzer::new();
        settle(&mut a, 48_000.0, 1.0, sine(1000.0, 0.5));
        let poison = [[f32::NAN, f32::INFINITY], [f32::NEG_INFINITY, f32::NAN], [0.5, f32::NAN]];
        for _ in 0..30 {
            a.feed(&poison, tap::Read::Fresh { rate: 48_000.0 });
            a.advance(1.0 / 60.0);
        }
        let v = a.view();
        let mut all = vec![v.rate, count_f32(v.fft_size), v.rms_db, v.peak_db, v.corr, v.trigger, v.scope_ms];
        all.extend(v.curve);
        all.extend(v.hold);
        all.extend(v.bands);
        all.extend(v.band_hold);
        all.extend(v.scope);
        for m in v.meters {
            all.extend([m.rms_db, m.peak_db]);
        }
        assert!(all.iter().all(|x| x.is_finite()), "a View number is not finite");
    }

    #[test]
    fn ballistics_follow_time_not_frames() {
        let block = |from: usize, n: usize| -> Vec<[f32; 2]> {
            (from..from + n)
                .map(|i| {
                    let s = 0.5 * (TAU * 1000.0 * count_f32(i) / 48_000.0).sin();
                    [s, s]
                })
                .collect()
        };
        // Once: 1 s plus one block of audio, then a single advance of two blocks' worth of time.
        let mut once = Analyzer::new();
        once.feed(&block(0, 48_800), tap::Read::Fresh { rate: 48_000.0 });
        once.advance(2.0 / 60.0);
        // Twice: the same audio, advanced over two blocks of 1/60 s each.
        let mut twice = Analyzer::new();
        twice.feed(&block(0, 48_000), tap::Read::Fresh { rate: 48_000.0 });
        twice.advance(1.0 / 60.0);
        twice.feed(&block(48_000, 800), tap::Read::Fresh { rate: 48_000.0 });
        twice.advance(1.0 / 60.0);
        for (i, (a, b)) in once.view().curve.iter().zip(&twice.view().curve).enumerate() {
            assert!((a - b).abs() < 0.01, "point {i}: {a} dB advanced once, {b} dB twice");
        }
    }

    #[test]
    fn bars_follow_the_spectrum_ballistics() {
        let mut a = Analyzer::new();
        let mut from = 0;
        play(&mut a, 48_000.0, &mut from, 1.0, |_| [0.0, 0.0]);
        // A step from silence: one 1/60 s block of a 0.25 amplitude 1 kHz sine.
        let amp = 0.25_f32;
        let block: Vec<[f32; 2]> = (from..from + 800)
            .map(|i| {
                let s = amp * (TAU * 1000.0 * count_f32(i) / 48_000.0).sin();
                [s, s]
            })
            .collect();
        a.feed(&block, tap::Read::Fresh { rate: 48_000.0 });
        a.advance(1.0 / 60.0);
        let index = CENTRES.iter().position(|&hz| (hz - 1000.0).abs() < 0.01).expect("a 1 kHz band");
        // The band's power averages over 0.1 s, so one 800-sample block moves its mean 1 - e^(-800 / 4800)
        // of the way to the steady power, about 15 % in power and 56 % in dB. The bar then moves 0.65 of
        // the way to that level. The steady level is -15.05 dB, for a sine of 0.25 amplitude.
        let steady_db = 20.0 * (amp / std::f32::consts::SQRT_2).log10();
        let share = 1.0 - (-800.0_f32 / 4800.0).exp();
        let window_db = steady_db + 10.0 * share.log10();
        let expected = DB_BOT + 0.65 * (window_db - DB_BOT);
        let bar = a.view().bands[index];
        assert!((bar - expected).abs() < 1.0, "the 1 kHz bar is {bar} dB after one frame, expected {expected} dB");
    }

    /// The 1 kHz bar's index among the bars.
    fn kilohertz_bar() -> usize {
        CENTRES.iter().position(|&hz| (hz - 1000.0).abs() < 0.01).expect("a 1 kHz band")
    }

    /// A half-scale sine's 1 kHz band reads -9.03 dB, under the bars' -6 dB ceiling. A full-scale
    /// one would read -3.01 dB and clamp to -6.
    #[test]
    fn empty_reads_do_not_saw_the_bars() {
        const BLOCK: usize = 2048;
        let mut a = Analyzer::new();
        let mut from = 0;
        let bar = kilohertz_bar();
        for cycle in 0..200 {
            let frames: Vec<[f32; 2]> = (from..from + BLOCK)
                .map(|i| {
                    let s = 0.5 * (TAU * 1000.0 * count_f32(i) / 48_000.0).sin();
                    [s, s]
                })
                .collect();
            from += BLOCK;
            a.feed(&frames, tap::Read::Fresh { rate: 48_000.0 });
            a.advance(1.0 / 60.0);
            // Two or three advances with no frames, short of the stall, between feeds.
            for _ in 0..(2 + cycle % 2) {
                a.advance(1.0 / 60.0);
                if cycle >= 30 {
                    let level = a.view().bands[bar];
                    assert!((level - -9.03).abs() < 1.0, "cycle {cycle}: the 1 kHz bar reads {level} dB between feeds");
                }
            }
        }
    }

    #[test]
    fn changing_the_input_clears_the_filters() {
        let mut a = Analyzer::new();
        a.set_input(Input::Left);
        let mut from = 0;
        let bar = CENTRES.iter().position(|&hz| (hz - 25.0).abs() < 0.01).expect("a 25 Hz band");
        play(&mut a, 48_000.0, &mut from, 2.0, |t| [0.5 * (TAU * 25.0 * t).sin(), 0.0]);
        let before = a.view().bands[bar];
        a.set_input(Input::Right);
        // One 1/60 s block of the same audio: the left tone carries on, the right channel is silent.
        let block: Vec<[f32; 2]> = (from..from + 800)
            .map(|i| [0.5 * (TAU * 25.0 * count_f32(i) / 48_000.0).sin(), 0.0])
            .collect();
        a.feed(&block, tap::Read::Fresh { rate: 48_000.0 });
        a.advance(1.0 / 60.0);
        let after = a.view().bands[bar];
        assert!(after <= before - 10.0, "the 25 Hz bar fell from {before} to {after} dB after the switch to silent R");
    }

    #[test]
    fn reset_peaks_drops_the_holds() {
        let mut a = Analyzer::new();
        let mut from = 0;
        play(&mut a, 48_000.0, &mut from, 1.0, sine(1000.0, 1.0));
        play(&mut a, 48_000.0, &mut from, 1.0, sine(1000.0, 0.05));
        let v = a.view();
        assert!(
            v.hold.iter().zip(&v.curve).any(|(h, c)| h > &(c + 0.5)),
            "the hold line stays above the falling curve"
        );
        a.reset_peaks();
        let v = a.view();
        assert_eq!(v.hold, v.curve, "reset_peaks drops the holds to the curve");
    }

    /// An overrun that carries frames is a break: the analysis restarts, so the holds fall to the
    /// quiet frames that follow and the peaks drop with them.
    #[test]
    fn an_overrun_with_frames_restarts_the_analysis() {
        let mut a = Analyzer::new();
        let mut from = 0;
        play(&mut a, 48_000.0, &mut from, 1.0, sine(1000.0, 1.0));
        assert!(a.view().hold.iter().any(|&db| db > -20.0), "the loud tone is held");
        let quiet: Vec<[f32; 2]> = (from..from + 800)
            .map(|i| {
                let s = 0.001 * (TAU * 1000.0 * count_f32(i) / 48_000.0).sin();
                [s, s]
            })
            .collect();
        a.feed(&quiet, tap::Read::Overrun { rate: 48_000.0 });
        a.advance(1.0 / 60.0);
        let v = a.view();
        assert!(v.hold.iter().all(|&db| db < -40.0), "the holds fell to the quiet frames after the overrun");
        assert!(v.meters.iter().all(|m| m.peak_db < -40.0), "the meter peaks reset after the overrun");
    }

    /// A zero-frame overrun only resets the peaks, so the spectrum and its holds keep their state.
    #[test]
    fn an_empty_overrun_keeps_the_spectrum() {
        let mut a = Analyzer::new();
        let mut from = 0;
        play(&mut a, 48_000.0, &mut from, 1.0, sine(1000.0, 1.0));
        let before = a.view().hold.to_vec();
        a.feed(&[], tap::Read::Overrun { rate: 48_000.0 });
        a.advance(1.0 / 60.0);
        assert!(a.view().hold.iter().zip(&before).all(|(now, was)| (now - was).abs() < 1.0));
    }

    /// Changing the input drops the spectrum hold and the band holds to the current values.
    #[test]
    fn changing_the_input_drops_the_holds() {
        let mut a = Analyzer::new();
        let mut from = 0;
        play(&mut a, 48_000.0, &mut from, 1.0, sine(1000.0, 1.0));
        play(&mut a, 48_000.0, &mut from, 1.0, sine(1000.0, 0.05));
        assert_ne!(a.view().hold, a.view().curve, "the hold outlasts the falling curve");
        a.set_input(Input::Left);
        assert_eq!(a.view().hold, a.view().curve, "the spectrum hold drops on an input change");
        assert_eq!(a.view().band_hold, a.view().bands, "the band holds drop on an input change");
    }

    /// The bars past a rate's usable range are masked: at 44.1 and 48 kHz the 20 kHz band is absent,
    /// and the 16 kHz band is present.
    #[test]
    fn bands_past_the_rate_are_masked() {
        let mut a = Analyzer::new();
        let index_of = |hz: f32| CENTRES.iter().position(|&c| (c - hz).abs() < 0.01).expect("a centre");
        let (top, below) = (index_of(20_000.0), index_of(16_000.0));
        for rate in [44_100.0, 48_000.0] {
            a.feed(&vec![[0.0; 2]; 800], tap::Read::Fresh { rate });
            a.advance(1.0 / 60.0);
            let mask = a.view().band_active;
            assert!(!mask[top], "the 20 kHz band is absent at {rate} Hz");
            assert!(mask[below], "the 16 kHz band is present at {rate} Hz");
            assert!(mask[0], "the 20 Hz band is present at {rate} Hz");
        }
    }

    #[test]
    fn the_trigger_edge_is_honoured() {
        // The trigger sits a quarter of the way across the scope, so its point is near index 125.
        let mut rise = Analyzer::new();
        settle(&mut rise, 48_000.0, 2.0, sine(1000.0, 0.5));
        let v = rise.view();
        assert!(v.scope[120] < v.scope[130], "a rising trigger climbs through the centre");

        let mut fall = Analyzer::new();
        fall.set_edge(Edge::Fall);
        settle(&mut fall, 48_000.0, 2.0, sine(1000.0, 0.5));
        let v = fall.view();
        assert!(v.scope[120] > v.scope[130], "a falling trigger drops through the centre");
    }

    #[test]
    fn empty_reads_between_blocks_do_not_splice_silence() {
        const RATE: f32 = 48_000.0;
        const BLOCK: usize = 2048;
        // A continuous 1 kHz sine in blocks of BLOCK frames; `empty` advances with no frames follow each block.
        let run = |empty: usize| -> Analyzer {
            let mut a = Analyzer::new();
            let mut from = 0;
            for _ in 0..120 {
                let frames: Vec<[f32; 2]> = (from..from + BLOCK)
                    .map(|i| {
                        let s = (TAU * 1000.0 * count_f32(i) / RATE).sin();
                        [s, s]
                    })
                    .collect();
                a.feed(&frames, tap::Read::Fresh { rate: RATE });
                a.advance(1.0 / 60.0);
                for _ in 0..empty {
                    a.feed(&[], tap::Read::Fresh { rate: RATE });
                    a.advance(1.0 / 60.0);
                }
                from += BLOCK;
            }
            a
        };
        let control = run(0);
        for empty in [2, 3] {
            let gapped = run(empty);
            for (c, m) in gapped.view().meters.iter().enumerate() {
                assert!(
                    (m.rms_db - -3.01).abs() < 0.1,
                    "{empty} empty reads per block: channel {c} RMS {} dB",
                    m.rms_db
                );
            }
            assert_eq!(
                gapped.view().marker.map(|m| m.0),
                control.view().marker.map(|m| m.0),
                "{empty} empty reads per block move the marker"
            );
        }
    }

    #[test]
    fn a_silent_side_reads_full_correlation() {
        // R is a 3 kHz tone at -140 dB: silent by render.py's standard (std 1e-6), so the correlation reads 1.
        let mut a = Analyzer::new();
        settle(&mut a, 48_000.0, 2.0, |t| [0.5 * (TAU * 1000.0 * t).sin(), 1e-7 * (TAU * 3000.0 * t).sin()]);
        assert!(a.view().corr > 0.99, "a silent right side gives correlation {}", a.view().corr);
    }

    #[test]
    fn huge_samples_stay_finite() {
        let mut a = Analyzer::new();
        let loud = [[1e30_f32, -1e30_f32]; 2048];
        for _ in 0..10 {
            a.feed(&loud, tap::Read::Fresh { rate: 48_000.0 });
            a.advance(1.0 / 60.0);
        }
        assert_view_finite(a.view());

        let mut from = 0;
        play(&mut a, 48_000.0, &mut from, 2.0, sine(1000.0, 1.0));
        assert_view_finite(a.view());
        for (c, m) in a.view().meters.iter().enumerate() {
            assert!((m.rms_db - -3.01).abs() < 0.1, "channel {c} RMS {} dB two seconds after the sine", m.rms_db);
        }
        // The peak dot falls 0.4 dB a frame, so it takes about 5 s to come down from 120 dB.
        play(&mut a, 48_000.0, &mut from, 4.0, sine(1000.0, 1.0));
        for (c, m) in a.view().meters.iter().enumerate() {
            assert!(m.peak_db.abs() < 0.05, "channel {c} peak {} dB six seconds after the sine", m.peak_db);
        }
    }

    fn assert_view_finite(v: &View) {
        let mut all = vec![v.rate, count_f32(v.fft_size), v.rms_db, v.peak_db, v.corr, v.trigger, v.scope_ms];
        all.extend(v.curve);
        all.extend(v.hold);
        all.extend(v.bands);
        all.extend(v.band_hold);
        all.extend(v.scope);
        for m in v.meters {
            all.extend([m.rms_db, m.peak_db]);
        }
        assert!(all.iter().all(|x| x.is_finite()), "a View number is not finite");
    }
}
