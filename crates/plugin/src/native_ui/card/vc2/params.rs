//! The VC-2 temporary patch's parameter table: where each byte the editor shows or writes lives in
//! the card image, its raw range and how it is shown. Offsets are image offsets: the manual's
//! address `10 00 HI LO` is `HI * 128 + LO`, and the blocks start at `COMMON`, `CARRIER`,
//! `MODULATOR` and `VOCODER`. Pages place rings and segments from these tables and never do byte
//! arithmetic themselves.

use vxt_engine::card_sysex::{self, VC2_NAME_LEN, VC2_NAME_OFFSET};

use crate::native_ui::card::{CardUiState, Param, Show};
use crate::native_ui::NativeAction;

/// Common block base (the patch name, algorithm, tempo, effects switches and levels).
pub const COMMON: usize = 0x000;
/// Carrier block base (both oscillators, GROWL, EQ, TVA, portamento and vibrato).
pub const CARRIER: usize = 0x180;
/// Modulator block base.
pub const MODULATOR: usize = 0x200;
/// Vocoder block base.
pub const VOCODER: usize = 0x280;

/// Formant styles of the carrier oscillators (`0..=10`).
pub const FORMANT_STYLES: &[&str] = &[
    "FLAT", "OPERA", "CELESTL", "AMEN", "CLASSIC", "GIRLS", "CHILDREN", "WIDE", "BLUES", "MANHATTN", "IMPROV",
];
/// Formant types of the vocoder (`0..=15`).
pub const FORMANT_TYPES: &[&str] = &[
    "FLAT", "HARD", "MEDIUM", "SOFT", "SPEAK", "FAT", "CLEAR", "HUSKY", "CHILD", "MALE1", "MALE2", "STMALE1", "STMALE2", "STMALE3",
    "STFEM1", "STFEM2",
];
/// Sub oscillator choices (`0..=3`).
const SUBS: &[&str] = &["OFF", "-2", "-1", "0"];
/// EQ band frequencies (`0..=26`), as the card shows them.
pub const EQ_FREQS: &[&str] = &[
    "50", "63", "80", "100", "125", "160", "200", "250", "315", "400", "500", "630", "800", "1k", "1.25k", "1.6k", "2k", "2.5k", "3.15k",
    "4k", "5k", "6.3k", "8k", "10k", "12.5k", "16k", "20k",
];
/// EQ band frequencies in hertz, the same order as [`EQ_FREQS`].
pub const EQ_HZ: [f32; 27] = [
    50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0,
    3150.0, 4000.0, 5000.0, 6300.0, 8000.0, 10000.0, 12500.0, 16000.0, 20000.0,
];
/// EQ band Q choices (`0..=5`).
pub const EQ_QS: &[&str] = &["0.5", "0.7", "1.0", "2.0", "4.0", "8.0"];
/// EQ band Q values, the same order as [`EQ_QS`].
pub const EQ_Q_VALUES: [f32; 6] = [0.5, 0.7, 1.0, 2.0, 4.0, 8.0];

/// Tempo nibbles in the common block: `n0 << 12 | n1 << 8 | n2 << 4 | n3`, in tenths of a BPM.
pub const TEMPO_OFFSET: usize = COMMON + 0x0D;
/// Lowest and highest tempo the card takes, in tenths of a BPM (20.0 to 250.0).
pub const TEMPO_RANGE: (i32, i32) = (200, 2500);

/// A bipolar parameter whose centre (raw 64) is zero.
const fn signed(offset: usize, min: u8, max: u8) -> Param {
    Param::new(offset, min, max).default(64).show(Show::Signed(64))
}

/// A key-follow raw value (centre 64) shown as its amount in steps of ten: raw 44 is `-200`,
/// raw 84 is `+200`.
fn signed_x10(raw: i32) -> String {
    let v = (raw - 64) * 10;
    if v > 0 { format!("+{v}") } else { v.to_string() }
}

/// A key-follow parameter (raw 44 to 84) shown in ×10 steps.
const fn key_follow(offset: usize) -> Param {
    Param::new(offset, 44, 84).default(64).show(Show::Text(signed_x10))
}

// ---- Common block ---------------------------------------------------------------------------

pub const ALGORITHM: Param = Param::new(COMMON, 0, 11).show(Show::Plus(1));
pub const MFX_SW: Param = Param::new(COMMON + 0x2F, 0, 1);
pub const CHO_SW: Param = Param::new(COMMON + 0x30, 0, 1);
pub const REV_SW: Param = Param::new(COMMON + 0x31, 0, 1);
pub const MFX_TYPE: Param = Param::new(COMMON + 0x32, 0, 41).show(Show::Plus(1));
pub const MFX_LEVEL: Param = Param::new(COMMON + 0x33, 0, 127).default(100);
pub const MFX_CHO_SEND: Param = Param::new(COMMON + 0x34, 0, 127);
pub const MFX_REV_SEND: Param = Param::new(COMMON + 0x35, 0, 127);
pub const CHO_TYPE: Param = Param::new(COMMON + 0x80 + 0x36, 0, 8).show(Show::Plus(1));
pub const CHO_LEVEL: Param = Param::new(COMMON + 0x80 + 0x37, 0, 127).default(100);
pub const CHO_REV_SEND: Param = Param::new(COMMON + 0x80 + 0x38, 0, 127);
pub const REV_TYPE: Param = Param::new(COMMON + 0x80 + 0x69, 0, 14).show(Show::Plus(1));
pub const REV_LEVEL: Param = Param::new(COMMON + 0x80 + 0x6A, 0, 127).default(100);

// ---- Carrier block: portamento and vibrato ---------------------------------------------------

pub const PORTA_SW: Param = Param::new(CARRIER, 0, 1);
pub const PORTA_MODE: Param = Param::new(CARRIER + 0x01, 0, 1).show(Show::Words(&["NORMAL", "LEGATO"]));
pub const PORTA_TYPE: Param = Param::new(CARRIER + 0x02, 0, 1).show(Show::Words(&["RATE", "TIME"]));
pub const PORTA_TIME: Param = Param::new(CARRIER + 0x03, 0, 127);
pub const MONO_POLY: Param = Param::new(CARRIER + 0x04, 0, 1).show(Show::Words(&["MONO", "POLY"]));
pub const BENDER_RANGE: Param = Param::new(CARRIER + 0x06, 0, 48);
pub const GLIDE_TIME: Param = Param::new(CARRIER + 0x07, 0, 127);
pub const VIB_TYPE: Param = Param::new(CARRIER + 0x08, 0, 3).show(Show::Plus(1));
pub const VIB_RATE: Param = Param::new(CARRIER + 0x09, 0, 127);

// ---- Carrier block: oscillators --------------------------------------------------------------

/// One carrier oscillator's parameters. OSC 1 has an octave and no fine tune; OSC 2 has a switch,
/// a coarse and a fine tune.
pub struct Osc {
    pub switch: Option<Param>,
    pub level: Param,
    pub pan: Param,
    /// OSC 1 octave (`60..=68`), OSC 2 coarse tune (`16..=112`).
    pub tune: Param,
    /// OSC 2 fine tune (`14..=114`).
    pub fine: Option<Param>,
    pub glide: Param,
    pub pw: Param,
    pub sub: Param,
    pub sub_level: Param,
    pub detune: Param,
    pub style: Param,
    pub formant: Param,
    pub formant_kf: Param,
    pub vib: Param,
}

pub const OSC1: Osc = Osc {
    switch: None,
    level: Param::new(CARRIER + 0x0D, 0, 127).default(100),
    pan: signed(CARRIER + 0x0E, 0, 127),
    tune: signed(CARRIER + 0x0F, 60, 68),
    fine: None,
    glide: signed(CARRIER + 0x10, 1, 127),
    pw: signed(CARRIER + 0x11, 1, 127),
    sub: Param::new(CARRIER + 0x12, 0, 3).show(Show::Words(SUBS)),
    sub_level: Param::new(CARRIER + 0x13, 0, 127),
    detune: signed(CARRIER + 0x14, 1, 127),
    style: Param::new(CARRIER + 0x15, 0, 10).show(Show::Words(FORMANT_STYLES)),
    formant: signed(CARRIER + 0x16, 1, 127),
    formant_kf: key_follow(CARRIER + 0x17),
    vib: signed(CARRIER + 0x18, 1, 127),
};

pub const OSC2: Osc = Osc {
    switch: Some(Param::new(CARRIER + 0x1A, 0, 1)),
    level: Param::new(CARRIER + 0x1D, 0, 127).default(100),
    pan: signed(CARRIER + 0x1E, 0, 127),
    tune: signed(CARRIER + 0x1F, 16, 112),
    fine: Some(signed(CARRIER + 0x20, 14, 114)),
    glide: signed(CARRIER + 0x22, 1, 127),
    pw: signed(CARRIER + 0x23, 1, 127),
    sub: Param::new(CARRIER + 0x24, 0, 3).show(Show::Words(SUBS)),
    sub_level: Param::new(CARRIER + 0x25, 0, 127),
    detune: signed(CARRIER + 0x26, 1, 127),
    style: Param::new(CARRIER + 0x27, 0, 10).show(Show::Words(FORMANT_STYLES)),
    formant: signed(CARRIER + 0x28, 1, 127),
    formant_kf: key_follow(CARRIER + 0x29),
    vib: signed(CARRIER + 0x2A, 1, 127),
};

// ---- Carrier block: GROWL and EQ -------------------------------------------------------------

pub const GROWL_SW: Param = Param::new(CARRIER + 0x2C, 0, 1);
pub const GROWL_INTENSITY: Param = Param::new(CARRIER + 0x2D, 0, 127);
pub const GROWL_SPEED: Param = Param::new(CARRIER + 0x2E, 0, 127);
pub const GROWL_INTENSITY_MOD: Param = signed(CARRIER + 0x30, 1, 127);
pub const GROWL_SPEED_MOD: Param = signed(CARRIER + 0x31, 1, 127);

pub const EQ1_FREQ: Param = Param::new(CARRIER + 0x32, 0, 26).default(13).show(Show::Words(EQ_FREQS));
pub const EQ1_Q: Param = Param::new(CARRIER + 0x33, 0, 5).default(2).show(Show::Words(EQ_QS));
pub const EQ1_GAIN: Param = Param::new(CARRIER + 0x34, 0, 30).default(15).show(Show::Signed(15));
pub const EQ2_FREQ: Param = Param::new(CARRIER + 0x35, 0, 26).default(19).show(Show::Words(EQ_FREQS));
pub const EQ2_Q: Param = Param::new(CARRIER + 0x36, 0, 5).default(2).show(Show::Words(EQ_QS));
pub const EQ2_GAIN: Param = Param::new(CARRIER + 0x37, 0, 30).default(15).show(Show::Signed(15));

// The carrier's amplifier: level, velocity, attack and release times, pan.
pub const TVA_LEVEL: Param = Param::new(CARRIER + 0x38, 0, 127).default(100);
pub const TVA_VELO: Param = signed(CARRIER + 0x3A, 1, 127);
pub const TVA_ATTACK: Param = Param::new(CARRIER + 0x3B, 0, 127);
pub const TVA_ATTACK_VELO: Param = signed(CARRIER + 0x3C, 1, 127);
pub const TVA_RELEASE: Param = Param::new(CARRIER + 0x3D, 0, 127);
pub const TVA_PAN: Param = signed(CARRIER + 0x3E, 0, 127);

// ---- Modulator block -------------------------------------------------------------------------

pub const MOD_KEY_MODE: Param = Param::new(MODULATOR, 0, 1).show(Show::Words(&["NORMAL", "ALWAYS-ON"]));
pub const MOD_PITCH: Param = signed(MODULATOR + 0x02, 1, 127);
pub const MOD_TIME: Param = signed(MODULATOR + 0x03, 1, 127);
pub const MOD_FORMANT: Param = signed(MODULATOR + 0x04, 1, 127);
pub const MOD_SYNC: Param = Param::new(MODULATOR + 0x05, 0, 1);
pub const MOD_LEVEL: Param = Param::new(MODULATOR + 0x06, 0, 127).default(100);
pub const MOD_PITCH_DEPTH: Param = signed(MODULATOR + 0x08, 1, 127);
pub const MOD_TIME_DEPTH: Param = signed(MODULATOR + 0x0A, 1, 127);
pub const MOD_FORMANT_DEPTH: Param = signed(MODULATOR + 0x0C, 1, 127);
pub const MOD_LEVEL_DEPTH: Param = signed(MODULATOR + 0x0E, 1, 127);

// ---- Vocoder block ---------------------------------------------------------------------------

pub const VOC_NATURAL: Param = Param::new(VOCODER, 0, 127).default(100);
pub const VOC_NATURAL_REVERB: Param = Param::new(VOCODER + 0x01, 0, 127);
pub const VOC_LEVEL: Param = Param::new(VOCODER + 0x02, 0, 127).default(100);
pub const VOC_ATTACK: Param = Param::new(VOCODER + 0x06, 0, 100);
pub const VOC_RELEASE: Param = Param::new(VOCODER + 0x07, 0, 100);
pub const VOC_AUTO_NOTE_ON: Param = Param::new(VOCODER + 0x08, 0, 1);
pub const VOC_HOLD: Param = Param::new(VOCODER + 0x09, 0, 127);
pub const VOC_UNVOICE_DETECT: Param = Param::new(VOCODER + 0x0A, 1, 50).default(25);
pub const VOC_UNVOICE_LEVEL: Param = Param::new(VOCODER + 0x0B, 0, 127);
pub const VOC_FORMANT_TYPE: Param = Param::new(VOCODER + 0x0C, 0, 15).show(Show::Words(FORMANT_TYPES));
pub const VOC_TONE: Param = Param::new(VOCODER + 0x0D, 0, 127).default(64);

// ---- Helpers ---------------------------------------------------------------------------------

/// The patch name (12 characters at offset 1 of the common block), empty before the first image.
#[must_use]
pub fn name(st: &CardUiState) -> String {
    card_sysex::vc2_name(st.bytes(VC2_NAME_OFFSET, VC2_NAME_LEN))
}

/// The tempo in tenths of a BPM, from its four nibbles, clamped to the card's range.
#[must_use]
pub fn tempo_x10(st: &CardUiState) -> i32 {
    let raw = (0..4).fold(0_i32, |acc, i| (acc << 4) | i32::from(st.get(TEMPO_OFFSET + i) & 0x0F));
    raw.clamp(TEMPO_RANGE.0, TEMPO_RANGE.1)
}

/// The four tempo nibbles for `x10` (tenths of a BPM, clamped to the card's range).
#[must_use]
pub fn tempo_nibbles(x10: i32) -> [u8; 4] {
    let v = x10.clamp(TEMPO_RANGE.0, TEMPO_RANGE.1) as u32;
    [((v >> 12) & 0xF) as u8, ((v >> 8) & 0xF) as u8, ((v >> 4) & 0xF) as u8, (v & 0xF) as u8]
}

/// Write the tempo (tenths of a BPM) as its four nibbles in one `DT1`, when it changed.
pub fn set_tempo(st: &mut CardUiState, actions: &mut Vec<NativeAction>, x10: i32) {
    let next = x10.clamp(TEMPO_RANGE.0, TEMPO_RANGE.1);
    if next != tempo_x10(st) {
        st.set_bytes(actions, TEMPO_OFFSET, &tempo_nibbles(next));
    }
}

/// Every parameter of the VC-2 tables, for the tests that read every label back. A new
/// parameter goes in this list too.
#[cfg(test)]
pub(crate) fn all() -> Vec<Param> {
    SINGLES.to_vec()
}

/// The single-byte parameters of the VC-2 tables. [`all`] returns exactly these: the array
/// parameters are not in it.
#[cfg(test)]
const SINGLES: &[Param] = &[
    ALGORITHM, MFX_SW, CHO_SW, REV_SW, MFX_TYPE, MFX_LEVEL, MFX_CHO_SEND, MFX_REV_SEND,
    CHO_TYPE, CHO_LEVEL, CHO_REV_SEND, REV_TYPE, REV_LEVEL, PORTA_SW, PORTA_MODE, PORTA_TYPE,
    PORTA_TIME, MONO_POLY, BENDER_RANGE, GLIDE_TIME, VIB_TYPE, VIB_RATE, GROWL_SW,
    GROWL_INTENSITY, GROWL_SPEED, GROWL_INTENSITY_MOD, GROWL_SPEED_MOD, EQ1_FREQ, EQ1_Q,
    EQ1_GAIN, EQ2_FREQ, EQ2_Q, EQ2_GAIN, TVA_LEVEL, TVA_VELO, TVA_ATTACK, TVA_ATTACK_VELO,
    TVA_RELEASE, TVA_PAN, MOD_KEY_MODE, MOD_PITCH, MOD_TIME, MOD_FORMANT, MOD_SYNC, MOD_LEVEL,
    MOD_PITCH_DEPTH, MOD_TIME_DEPTH, MOD_FORMANT_DEPTH, MOD_LEVEL_DEPTH, VOC_NATURAL,
    VOC_NATURAL_REVERB, VOC_LEVEL, VOC_ATTACK, VOC_RELEASE, VOC_AUTO_NOTE_ON, VOC_HOLD,
    VOC_UNVOICE_DETECT, VOC_UNVOICE_LEVEL, VOC_FORMANT_TYPE, VOC_TONE,
];
