//! The VC-1 parameter table: each parameter's offset inside its block, raw range and display.
//!
//! Block bases in the card image: upper partial 1 = 0, upper partial 2 = 64, upper common = 128,
//! lower partial 1 = 192, lower partial 2 = 256, lower common = 320, patch = 384. A tone's common
//! block is `128 + 192 * tone`; partial `p` of tone `t` is `192 * t + 64 * p`.

use crate::native_ui::card::{Param, Show};

/// Base of a partial's block for tone `tone` (0 upper, 1 lower) and partial `partial` (0 or 1).
#[must_use]
pub const fn partial_base(tone: usize, partial: usize) -> usize {
    192 * tone + 64 * partial
}

/// Base of a tone's common block.
#[must_use]
pub const fn common_base(tone: usize) -> usize {
    128 + 192 * tone
}

/// Base of the patch block.
pub const PATCH_BASE: usize = 384;

/// Tone name offset inside the common block (10 characters).
pub const TONE_NAME: usize = 0x00;
/// Patch name offset inside the patch block (18 characters).
pub const PATCH_NAME: usize = 0x00;

const KEYFOLLOW: &[&str] = &["-1", "-1/2", "-1/4", "0", "1/8", "1/4", "3/8", "1/2", "5/8", "3/4", "7/8", "1", "5/4", "3/2", "2", "s1", "s2"];
/// The TVF keyfollow words: the first 15 of the list above.
const KEYFOLLOW_TVF: &[&str] = &["-1", "-1/2", "-1/4", "0", "1/8", "1/4", "3/8", "1/2", "5/8", "3/4", "7/8", "1", "5/4", "3/2", "2"];
const LFO_MODE: &[&str] = &["OFF", "+", "-", "A&L"];
const ENV_MODE: &[&str] = &["OFF", "+", "-"];
const BENDER_MODE: &[&str] = &["OFF", "KF", "NORM"];
const WAVE: &[&str] = &["SQU", "SAW"];
const PW_LFO: &[&str] = &["+1", "-1", "+2", "-2", "+3", "-3"];
const END: &[&str] = &["0", "100"];
const LFO_WAVE: &[&str] = &["TRI", "SAW", "SQU", "RND"];
const SYNC3: &[&str] = &["OFF", "ON", "KEY"];
const SYNC2: &[&str] = &["OFF", "ON"];
pub const EQ_LOW_FREQ: &[&str] = &["63", "75", "88", "105", "125", "150", "175", "210", "250", "300", "350", "420", "500", "600", "700", "840"];
pub const EQ_HIGH_FREQ: &[&str] = &[
    "250", "300", "350", "420", "500", "600", "700", "840", "1.0k", "1.2k", "1.4k", "1.7k", "2.0k", "2.4k", "2.8k", "3.4k", "4.0k", "4.8k", "5.7k", "6.7k", "8.0k", "9.5k",
];
pub const EQ_HIGH_Q: &[&str] = &["0.3", "0.5", "0.7", "1.0", "1.4", "2.0", "3.0", "4.2", "6.0"];
pub const KEY_MODE: &[&str] = &["WHOLE", "DUAL", "SPLIT", "SEP", "WHOLE-S", "DUAL-S", "SPLIT-US", "SPLIT-LS", "SEP-S"];
pub const PORTA_MODE: &[&str] = &["U", "L", "UL"];
pub const CHASE_MODE: &[&str] = &["UL", "ULL", "ULU"];

/// Tone structure: raw 0..=6 is structure 1..=7.
pub const STRUCTURE: Param = Param::new(0x0A, 0, 6).show(Show::Plus(1));

/// The bias point text: raw 0..=63 is `<` and a note from A1, 64..=127 is `>` (raw - 64 above it).
fn bias_text(raw: i32) -> String {
    if raw < 64 {
        format!("<{}", crate::native_ui::card::note_name(33 + raw))
    } else {
        format!(">{}", crate::native_ui::card::note_name(33 + raw - 64))
    }
}

// PARTIAL block offsets (relative to the partial's base).

/// WG coarse, raw 0 = C1 (MIDI 24), 0..=72.
pub const P_COARSE: Param = Param::new(0x00, 0, 72).show(Show::Note(24));
pub const P_FINE: Param = Param::new(0x01, 0, 100).default(50).show(Show::Signed(50));
pub const P_KEYFOLLOW: Param = Param::new(0x02, 0, 16).show(Show::Words(KEYFOLLOW));
pub const P_LFO_MODE: Param = Param::new(0x03, 0, 3).show(Show::Words(LFO_MODE));
pub const P_ENV_MODE: Param = Param::new(0x04, 0, 2).show(Show::Words(ENV_MODE));
pub const P_BENDER_MODE: Param = Param::new(0x05, 0, 2).show(Show::Words(BENDER_MODE));
pub const P_WAVE: Param = Param::new(0x06, 0, 1).show(Show::Words(WAVE));
pub const P_PCM: Param = Param::new(0x07, 0, 127).show(Show::Plus(1));
pub const P_PW: Param = Param::new(0x08, 0, 100);
pub const P_PW_VELO: Param = Param::new(0x09, 0, 14).default(7).show(Show::Signed(7));
pub const P_PW_LFO_SEL: Param = Param::new(0x0A, 0, 5).show(Show::Words(PW_LFO));
pub const P_PW_LFO_DEPTH: Param = Param::new(0x0B, 0, 100);
pub const P_PW_AFT: Param = Param::new(0x0C, 0, 14).default(7).show(Show::Signed(7));

// TVF
pub const P_CUTOFF: Param = Param::new(0x0D, 0, 100);
pub const P_RESO: Param = Param::new(0x0E, 0, 30);
pub const P_TVF_KF: Param = Param::new(0x0F, 0, 14).show(Show::Words(KEYFOLLOW_TVF));
pub const P_TVF_BIAS_PT: Param = Param::new(0x10, 0, 127).show(Show::Text(bias_text));
pub const P_TVF_BIAS_LV: Param = Param::new(0x11, 0, 14).default(7).show(Show::Signed(7));
pub const P_TVF_ENV_DEPTH: Param = Param::new(0x12, 0, 100);
pub const P_TVF_ENV_VELO: Param = Param::new(0x13, 0, 100);
pub const P_TVF_DEPTH_KF: Param = Param::new(0x14, 0, 4);
pub const P_TVF_TIME_KF: Param = Param::new(0x15, 0, 4);
/// TVF envelope: T1..T5 at 0x16..0x1A, L1..L3 at 0x1B..0x1D, sustain 0x1E, end 0x1F.
pub const P_TVF_T: [Param; 5] = [Param::new(0x16, 0, 100), Param::new(0x17, 0, 100), Param::new(0x18, 0, 100), Param::new(0x19, 0, 100), Param::new(0x1A, 0, 100)];
pub const P_TVF_L: [Param; 3] = [Param::new(0x1B, 0, 100), Param::new(0x1C, 0, 100), Param::new(0x1D, 0, 100)];
pub const P_TVF_SUSTAIN: Param = Param::new(0x1E, 0, 100);
pub const P_TVF_END: Param = Param::new(0x1F, 0, 1).show(Show::Words(END));
pub const P_TVF_LFO_SEL: Param = Param::new(0x20, 0, 5).show(Show::Words(PW_LFO));
pub const P_TVF_LFO_DEPTH: Param = Param::new(0x21, 0, 100);
pub const P_TVF_AFT: Param = Param::new(0x22, 0, 14).default(7).show(Show::Signed(7));

// TVA
pub const P_LEVEL: Param = Param::new(0x23, 0, 100);
pub const P_VELO: Param = Param::new(0x24, 0, 100).default(50).show(Show::Signed(50));
pub const P_TVA_BIAS_PT: Param = Param::new(0x25, 0, 127).show(Show::Text(bias_text));
pub const P_TVA_BIAS_LV: Param = Param::new(0x26, 0, 12).default(6).show(Show::Signed(12));
/// TVA envelope: T1..T5 at 0x27..0x2B, L1..L3 at 0x2C..0x2E, sustain 0x2F, end 0x30.
pub const P_TVA_T: [Param; 5] = [Param::new(0x27, 0, 100), Param::new(0x28, 0, 100), Param::new(0x29, 0, 100), Param::new(0x2A, 0, 100), Param::new(0x2B, 0, 100)];
pub const P_TVA_L: [Param; 3] = [Param::new(0x2C, 0, 100), Param::new(0x2D, 0, 100), Param::new(0x2E, 0, 100)];
pub const P_TVA_SUSTAIN: Param = Param::new(0x2F, 0, 100);
pub const P_TVA_END: Param = Param::new(0x30, 0, 1).show(Show::Words(END));
pub const P_TVA_VELO_FOLLOW: Param = Param::new(0x31, 0, 4);
pub const P_TVA_TIME_KF: Param = Param::new(0x32, 0, 4);
pub const P_TVA_LFO_SEL: Param = Param::new(0x33, 0, 5).show(Show::Words(PW_LFO));
pub const P_TVA_LFO_DEPTH: Param = Param::new(0x34, 0, 100);
pub const P_TVA_AFT: Param = Param::new(0x35, 0, 14).default(7).show(Show::Signed(7));

// COMMON block offsets.

pub const C_STRUCTURE: Param = STRUCTURE;
pub const C_PENV_VELO: Param = Param::new(0x0B, 0, 2).show(Show::Words(&["0", "1", "2"]));
pub const C_PENV_TIME_KF: Param = Param::new(0x0C, 0, 4);
/// P-ENV times T1..T4 at 0x0D..0x10.
pub const C_PENV_T: [Param; 4] = [Param::new(0x0D, 0, 50), Param::new(0x0E, 0, 50), Param::new(0x0F, 0, 50), Param::new(0x10, 0, 50)];
/// P-ENV levels L0, L1, L2 at 0x11..0x13, sustain 0x14, end 0x15 (centred on 50).
pub const C_PENV_L: [Param; 3] = [
    Param::new(0x11, 0, 100).default(50).show(Show::Signed(50)),
    Param::new(0x12, 0, 100).default(50).show(Show::Signed(50)),
    Param::new(0x13, 0, 100).default(50).show(Show::Signed(50)),
];
pub const C_PENV_SUSTAIN: Param = Param::new(0x14, 0, 100).default(50).show(Show::Signed(50));
pub const C_PENV_END: Param = Param::new(0x15, 0, 100).default(50).show(Show::Signed(50));
pub const C_PITCH_LFO_DEPTH: Param = Param::new(0x16, 0, 100);
pub const C_LEVER: Param = Param::new(0x17, 0, 100);
pub const C_AFT: Param = Param::new(0x18, 0, 100);
pub const C_LFO1_WAVE: Param = Param::new(0x19, 0, 3).show(Show::Words(LFO_WAVE));
pub const C_LFO1_RATE: Param = Param::new(0x1A, 0, 100);
pub const C_LFO1_DELAY: Param = Param::new(0x1B, 0, 100);
pub const C_LFO1_SYNC: Param = Param::new(0x1C, 0, 2).show(Show::Words(SYNC3));
/// LFO 2 (wave, rate, delay, sync at 0x1D..0x20) and LFO 3 (0x21..0x24). Their sync is a two-word
/// switch.
pub const C_LFO_WAVE: [Param; 3] = [C_LFO1_WAVE, Param::new(0x1D, 0, 3).show(Show::Words(LFO_WAVE)), Param::new(0x21, 0, 3).show(Show::Words(LFO_WAVE))];
pub const C_LFO_RATE: [Param; 3] = [C_LFO1_RATE, Param::new(0x1E, 0, 100), Param::new(0x22, 0, 100)];
pub const C_LFO_DELAY: [Param; 3] = [C_LFO1_DELAY, Param::new(0x1F, 0, 100), Param::new(0x23, 0, 100)];
pub const C_LFO_SYNC: [Param; 3] = [C_LFO1_SYNC, Param::new(0x20, 0, 1).show(Show::Words(SYNC2)), Param::new(0x24, 0, 1).show(Show::Words(SYNC2))];
pub const C_EQ_LOW_FREQ: Param = Param::new(0x25, 0, 15).show(Show::Words(EQ_LOW_FREQ));
pub const C_EQ_LOW_GAIN: Param = Param::new(0x26, 0, 24).default(12).show(Show::Signed(12));
pub const C_EQ_HIGH_FREQ: Param = Param::new(0x27, 0, 21).show(Show::Words(EQ_HIGH_FREQ));
pub const C_EQ_HIGH_Q: Param = Param::new(0x28, 0, 8).show(Show::Words(EQ_HIGH_Q));
pub const C_EQ_HIGH_GAIN: Param = Param::new(0x29, 0, 24).default(12).show(Show::Signed(12));
pub const C_CHORUS_TYPE: Param = Param::new(0x2A, 0, 7).show(Show::Plus(1));
pub const C_CHORUS_RATE: Param = Param::new(0x2B, 0, 100);
pub const C_CHORUS_DEPTH: Param = Param::new(0x2C, 0, 100);
pub const C_CHORUS_BALANCE: Param = Param::new(0x2D, 0, 100);
/// Partial mute: bit 0 partial 1 ON, bit 1 partial 2 ON.
pub const C_PARTIAL_MUTE: Param = Param::new(0x2E, 0, 3).default(3);
pub const C_PARTIAL_BALANCE: Param = Param::new(0x2F, 0, 100);

// PATCH block offsets.

pub const K_KEY_MODE: Param = Param::new(0x12, 0, 8).show(Show::Words(KEY_MODE));
pub const K_SPLIT: Param = Param::new(0x13, 0, 60).default(36).show(Show::Note(36));
pub const K_PORTA_MODE: Param = Param::new(0x14, 0, 2).show(Show::Words(PORTA_MODE));
pub const K_HOLD_MODE: Param = Param::new(0x15, 0, 2).show(Show::Words(PORTA_MODE));
pub const K_U_SHIFT: Param = Param::new(0x16, 0, 48).default(24).show(Show::Signed(24));
pub const K_L_SHIFT: Param = Param::new(0x17, 0, 48).default(24).show(Show::Signed(24));
pub const K_U_FINE: Param = Param::new(0x18, 0, 100).default(50).show(Show::Signed(50));
pub const K_L_FINE: Param = Param::new(0x19, 0, 100).default(50).show(Show::Signed(50));
pub const K_BENDER_RANGE: Param = Param::new(0x1A, 0, 12).default(2);
pub const K_AFT_BEND: Param = Param::new(0x1B, 0, 24).default(12).show(Show::Signed(12));
pub const K_PORTA_TIME: Param = Param::new(0x1C, 0, 100);
pub const K_OUTPUT_MODE: Param = Param::new(0x1D, 0, 3).show(Show::Plus(1));
pub const K_REVERB_TYPE: Param = Param::new(0x1E, 0, 31).show(Show::Plus(1));
pub const K_REVERB_BAL: Param = Param::new(0x1F, 0, 100);
pub const K_TOTAL_VOL: Param = Param::new(0x20, 0, 100);
pub const K_TONE_BAL: Param = Param::new(0x21, 0, 100);
pub const K_CHASE_MODE: Param = Param::new(0x22, 0, 2).show(Show::Words(CHASE_MODE));
pub const K_CHASE_LEVEL: Param = Param::new(0x23, 0, 100);
pub const K_CHASE_TIME: Param = Param::new(0x24, 0, 100);
pub const K_CHASE_SW: Param = Param::new(0x28, 0, 1);
pub const K_PORTA_SW: Param = Param::new(0x29, 0, 1);

/// Every parameter of the VC-1 tables, for the tests that read every label back. A new
/// parameter goes in this list too.
#[cfg(test)]
pub(crate) fn all() -> Vec<Param> {
    let mut all = SINGLES.to_vec();
    all.extend(P_TVF_T);
    all.extend(P_TVF_L);
    all.extend(P_TVA_T);
    all.extend(P_TVA_L);
    all.extend(C_PENV_T);
    all.extend(C_PENV_L);
    all.extend(C_LFO_WAVE);
    all.extend(C_LFO_RATE);
    all.extend(C_LFO_DELAY);
    all.extend(C_LFO_SYNC);
    all
}

/// The single-byte parameters of the VC-1 tables (the arrays are added by [`all`]).
#[cfg(test)]
const SINGLES: &[Param] = &[
    STRUCTURE, P_COARSE, P_FINE, P_KEYFOLLOW, P_LFO_MODE, P_ENV_MODE, P_BENDER_MODE, P_WAVE,
    P_PCM, P_PW, P_PW_VELO, P_PW_LFO_SEL, P_PW_LFO_DEPTH, P_PW_AFT, P_CUTOFF, P_RESO, P_TVF_KF,
    P_TVF_BIAS_PT, P_TVF_BIAS_LV, P_TVF_ENV_DEPTH, P_TVF_ENV_VELO, P_TVF_DEPTH_KF,
    P_TVF_TIME_KF, P_TVF_SUSTAIN, P_TVF_END, P_TVF_LFO_SEL, P_TVF_LFO_DEPTH, P_TVF_AFT,
    P_LEVEL, P_VELO, P_TVA_BIAS_PT, P_TVA_BIAS_LV, P_TVA_SUSTAIN, P_TVA_END, P_TVA_VELO_FOLLOW,
    P_TVA_TIME_KF, P_TVA_LFO_SEL, P_TVA_LFO_DEPTH, P_TVA_AFT, C_STRUCTURE, C_PENV_VELO,
    C_PENV_TIME_KF, C_PENV_SUSTAIN, C_PENV_END, C_PITCH_LFO_DEPTH, C_LEVER, C_AFT, C_LFO1_WAVE,
    C_LFO1_RATE, C_LFO1_DELAY, C_LFO1_SYNC, C_EQ_LOW_FREQ, C_EQ_LOW_GAIN, C_EQ_HIGH_FREQ,
    C_EQ_HIGH_Q, C_EQ_HIGH_GAIN, C_CHORUS_TYPE, C_CHORUS_RATE, C_CHORUS_DEPTH,
    C_CHORUS_BALANCE, C_PARTIAL_MUTE, C_PARTIAL_BALANCE, K_KEY_MODE, K_SPLIT, K_PORTA_MODE,
    K_HOLD_MODE, K_U_SHIFT, K_L_SHIFT, K_U_FINE, K_L_FINE, K_BENDER_RANGE, K_AFT_BEND,
    K_PORTA_TIME, K_OUTPUT_MODE, K_REVERB_TYPE, K_REVERB_BAL, K_TOTAL_VOL, K_TONE_BAL,
    K_CHASE_MODE, K_CHASE_LEVEL, K_CHASE_TIME, K_CHASE_SW, K_PORTA_SW,
];
