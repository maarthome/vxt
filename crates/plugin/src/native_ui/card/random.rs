//! Card RANDOM: the roll table of the VC-1 and VC-2 temporary patch, the seeded roll over it, and
//! the block `DT1` messages that carry a rolled image to the card.
//!
//! Every entry is a parameter of the card's own parameter tables, named by its absolute image
//! offset. A roll touches only listed offsets; the messages resend the bytes between two changes
//! as the target holds them, and never cross a block of the temporary area.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    reason = "parameter values are small bounded integers and the roll works in f32 fractions of them"
)]

use vxt_engine::card_sysex::{self, Model};

use super::vc1::params as v1;
use super::vc2::params as v2;
use super::Param;
use crate::native_ui::random::Rng;

/// The most data bytes one `DT1` of a block write carries.
pub(crate) const MAX_BLOCK: usize = 128;

/// How a roll moves one value.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Moves toward a uniform pick over `lo..=hi`, rounded and clamped into it.
    Cont { lo: u8, hi: u8 },
    /// With probability `amount / 2`, a uniform pick over the parameter's own range.
    Choice,
}

/// One rollable parameter: its absolute offset and range (in `param`), how it rolls, and whether it
/// is a type that the card resets its values on (VC-2, which then takes its values in a second pass).
#[derive(Clone, Copy)]
pub(crate) struct Entry {
    pub param: Param,
    pub kind: Kind,
    pub is_type: bool,
}

/// A continuous parameter over its own range.
const fn cont(param: Param) -> Entry {
    cont_in(param, param.min, param.max)
}

/// A continuous parameter over the safe range `lo..=hi`.
const fn cont_in(param: Param, lo: u8, hi: u8) -> Entry {
    Entry { param, kind: Kind::Cont { lo, hi }, is_type: false }
}

const fn choice(param: Param) -> Entry {
    Entry { param, kind: Kind::Choice, is_type: false }
}

const fn typed(param: Param) -> Entry {
    Entry { param, kind: Kind::Choice, is_type: true }
}

/// Every rollable entry of `model`, in roll order. Anything not listed is never rolled.
pub(crate) fn table(model: Model) -> Vec<Entry> {
    match model {
        Model::Vc1 => vc1_table(),
        Model::Vc2 => vc2_table(),
    }
}

/// The entries whose roll stage is a type (VC-2 only): a changed type makes the card reset values.
pub(crate) fn type_offsets(model: Model) -> Vec<usize> {
    table(model).iter().filter(|e| e.is_type).map(|e| e.param.offset).collect()
}

fn vc1_table() -> Vec<Entry> {
    let mut out = Vec::new();
    for tone in 0..2 {
        for partial in 0..2 {
            vc1_partial(&mut out, v1::partial_base(tone, partial));
        }
    }
    for tone in 0..2 {
        vc1_common(&mut out, v1::common_base(tone));
    }
    vc1_patch(&mut out, v1::PATCH_BASE);
    out
}

fn vc1_partial(out: &mut Vec<Entry>, b: usize) {
    out.extend([
        cont_in(v1::P_COARSE.at(b), 24, 48),
        cont_in(v1::P_FINE.at(b), 40, 60),
        choice(v1::P_LFO_MODE.at(b)),
        choice(v1::P_ENV_MODE.at(b)),
        choice(v1::P_BENDER_MODE.at(b)),
        choice(v1::P_WAVE.at(b)),
        choice(v1::P_PCM.at(b)),
        cont(v1::P_PW.at(b)),
        cont(v1::P_PW_VELO.at(b)),
        choice(v1::P_PW_LFO_SEL.at(b)),
        cont(v1::P_PW_LFO_DEPTH.at(b)),
        cont(v1::P_PW_AFT.at(b)),
        cont_in(v1::P_CUTOFF.at(b), 25, 100),
        cont_in(v1::P_RESO.at(b), 0, 24),
        choice(v1::P_TVF_KF.at(b)),
        cont(v1::P_TVF_BIAS_PT.at(b)),
        cont(v1::P_TVF_BIAS_LV.at(b)),
        cont(v1::P_TVF_ENV_DEPTH.at(b)),
        cont(v1::P_TVF_ENV_VELO.at(b)),
        cont(v1::P_TVF_DEPTH_KF.at(b)),
        cont(v1::P_TVF_TIME_KF.at(b)),
    ]);
    out.extend(v1::P_TVF_T.iter().map(|p| cont(p.at(b))));
    out.extend(v1::P_TVF_L.iter().map(|p| cont(p.at(b))));
    out.extend([
        cont(v1::P_TVF_SUSTAIN.at(b)),
        choice(v1::P_TVF_END.at(b)),
        choice(v1::P_TVF_LFO_SEL.at(b)),
        cont(v1::P_TVF_LFO_DEPTH.at(b)),
        cont(v1::P_TVF_AFT.at(b)),
        cont_in(v1::P_LEVEL.at(b), 60, 100),
        cont_in(v1::P_VELO.at(b), 40, 80),
        cont(v1::P_TVA_BIAS_PT.at(b)),
        cont(v1::P_TVA_BIAS_LV.at(b)),
        cont_in(v1::P_TVA_T[0].at(b), 0, 70),
    ]);
    out.extend(v1::P_TVA_T[1..].iter().map(|p| cont(p.at(b))));
    out.extend(v1::P_TVA_L.iter().map(|p| cont_in(p.at(b), 40, 100)));
    out.extend([
        cont_in(v1::P_TVA_SUSTAIN.at(b), 40, 100),
        cont(v1::P_TVA_VELO_FOLLOW.at(b)),
        cont(v1::P_TVA_TIME_KF.at(b)),
        choice(v1::P_TVA_LFO_SEL.at(b)),
        cont(v1::P_TVA_LFO_DEPTH.at(b)),
        cont(v1::P_TVA_AFT.at(b)),
    ]);
}

fn vc1_common(out: &mut Vec<Entry>, b: usize) {
    out.extend([choice(v1::C_STRUCTURE.at(b)), choice(v1::C_PENV_VELO.at(b)), cont(v1::C_PENV_TIME_KF.at(b))]);
    out.extend(v1::C_PENV_T.iter().map(|p| cont(p.at(b))));
    out.extend(v1::C_PENV_L.iter().map(|p| cont_in(p.at(b), 35, 65)));
    out.extend([cont(v1::C_PITCH_LFO_DEPTH.at(b)), cont(v1::C_LEVER.at(b)), cont(v1::C_AFT.at(b))]);
    out.extend(v1::C_LFO_WAVE.iter().map(|p| choice(p.at(b))));
    out.extend(v1::C_LFO_RATE.iter().map(|p| cont(p.at(b))));
    out.extend(v1::C_LFO_DELAY.iter().map(|p| cont(p.at(b))));
    out.extend(v1::C_LFO_SYNC.iter().map(|p| choice(p.at(b))));
    out.extend([
        choice(v1::C_EQ_LOW_FREQ.at(b)),
        cont_in(v1::C_EQ_LOW_GAIN.at(b), 6, 18),
        choice(v1::C_EQ_HIGH_FREQ.at(b)),
        choice(v1::C_EQ_HIGH_Q.at(b)),
        cont_in(v1::C_EQ_HIGH_GAIN.at(b), 6, 18),
        choice(v1::C_CHORUS_TYPE.at(b)),
        cont(v1::C_CHORUS_RATE.at(b)),
        cont(v1::C_CHORUS_DEPTH.at(b)),
        cont(v1::C_CHORUS_BALANCE.at(b)),
        cont_in(v1::C_PARTIAL_BALANCE.at(b), 20, 80),
    ]);
}

fn vc1_patch(out: &mut Vec<Entry>, b: usize) {
    out.extend([
        cont(v1::K_PORTA_TIME.at(b)),
        choice(v1::K_REVERB_TYPE.at(b)),
        cont(v1::K_REVERB_BAL.at(b)),
        cont_in(v1::K_TONE_BAL.at(b), 20, 80),
        choice(v1::K_CHASE_MODE.at(b)),
        cont(v1::K_CHASE_LEVEL.at(b)),
        cont(v1::K_CHASE_TIME.at(b)),
    ]);
}

fn vc2_table() -> Vec<Entry> {
    let mut out = vec![
        typed(v2::ALGORITHM),
        typed(v2::MFX_TYPE),
        typed(v2::CHO_TYPE),
        typed(v2::REV_TYPE),
        choice(v2::MFX_SW),
        choice(v2::CHO_SW),
        choice(v2::REV_SW),
        cont_in(v2::MFX_LEVEL, 64, 127),
        cont(v2::MFX_CHO_SEND),
        cont(v2::MFX_REV_SEND),
        cont_in(v2::CHO_LEVEL, 64, 127),
        cont(v2::CHO_REV_SEND),
        cont_in(v2::REV_LEVEL, 64, 127),
        choice(v2::MONO_POLY),
        cont(v2::GLIDE_TIME),
        cont(v2::PORTA_TIME),
        choice(v2::VIB_TYPE),
        cont(v2::VIB_RATE),
        cont_in(v2::OSC1.level, 64, 127),
        cont_in(v2::OSC1.pan, 32, 96),
        cont_in(v2::OSC1.tune, 62, 66),
        cont(v2::OSC1.glide),
        cont(v2::OSC1.pw),
        choice(v2::OSC1.sub),
        cont(v2::OSC1.sub_level),
        cont(v2::OSC1.detune),
        choice(v2::OSC1.style),
        cont(v2::OSC1.formant),
        cont(v2::OSC1.formant_kf),
        cont(v2::OSC1.vib),
    ];
    out.extend(v2::OSC2.switch.map(choice));
    out.extend([
        cont(v2::OSC2.level),
        cont_in(v2::OSC2.pan, 32, 96),
        cont_in(v2::OSC2.tune, 52, 76),
    ]);
    out.extend(v2::OSC2.fine.map(|p| cont_in(p, 54, 74)));
    out.extend([
        cont(v2::OSC2.glide),
        cont(v2::OSC2.pw),
        choice(v2::OSC2.sub),
        cont(v2::OSC2.sub_level),
        cont(v2::OSC2.detune),
        choice(v2::OSC2.style),
        cont(v2::OSC2.formant),
        cont(v2::OSC2.formant_kf),
        cont(v2::OSC2.vib),
        choice(v2::GROWL_SW),
        cont(v2::GROWL_INTENSITY),
        cont(v2::GROWL_SPEED),
        cont(v2::GROWL_INTENSITY_MOD),
        cont(v2::GROWL_SPEED_MOD),
        choice(v2::EQ1_FREQ),
        choice(v2::EQ1_Q),
        cont_in(v2::EQ1_GAIN, 9, 21),
        choice(v2::EQ2_FREQ),
        choice(v2::EQ2_Q),
        cont_in(v2::EQ2_GAIN, 9, 21),
        cont_in(v2::TVA_LEVEL, 80, 127),
        cont(v2::TVA_VELO),
        cont_in(v2::TVA_ATTACK, 0, 80),
        cont(v2::TVA_ATTACK_VELO),
        cont(v2::TVA_RELEASE),
        cont_in(v2::TVA_PAN, 32, 96),
        cont(v2::MOD_PITCH),
        cont(v2::MOD_TIME),
        cont(v2::MOD_FORMANT),
        choice(v2::MOD_SYNC),
        cont_in(v2::MOD_LEVEL, 64, 127),
        cont(v2::MOD_PITCH_DEPTH),
        cont(v2::MOD_TIME_DEPTH),
        cont(v2::MOD_FORMANT_DEPTH),
        cont(v2::MOD_LEVEL_DEPTH),
        cont(v2::VOC_NATURAL),
        cont(v2::VOC_NATURAL_REVERB),
        cont_in(v2::VOC_LEVEL, 80, 127),
        cont(v2::VOC_ATTACK),
        cont(v2::VOC_RELEASE),
        cont(v2::VOC_HOLD),
        cont(v2::VOC_UNVOICE_DETECT),
        cont(v2::VOC_UNVOICE_LEVEL),
        choice(v2::VOC_FORMANT_TYPE),
    ]);
    out
}

/// What one roll of `amount` (clamped to `0..=1`) does to `current`, drawing from `rng` in table
/// order. A NaN or non-positive amount returns `current` unchanged and draws nothing.
pub(crate) fn roll(model: Model, current: &[u8], amount: f32, rng: &mut Rng) -> Vec<u8> {
    let mut out = current.to_vec();
    if amount.is_nan() || amount <= 0.0 {
        return out;
    }
    let amount = amount.min(1.0);
    for entry in table(model) {
        let param = entry.param;
        match entry.kind {
            Kind::Cont { lo, hi } => {
                let (lo, hi) = (i32::from(lo), i32::from(hi));
                let cur = i32::from(current[param.offset]);
                let target = lo + rng.pick((hi - lo + 1) as usize) as i32;
                let moved = (cur as f32 + amount * (target - cur) as f32).round() as i32;
                out[param.offset] = moved.clamp(lo, hi) as u8;
            }
            Kind::Choice => {
                if rng.unit() < amount * 0.5 {
                    out[param.offset] = param.min + rng.pick(usize::from(param.max - param.min) + 1) as u8;
                }
            }
        }
    }
    out
}

/// The `DT1` messages that take `base` to `target`. In each block the run from the first to the last
/// changed byte is sent as the target holds it, cut into messages of at most [`MAX_BLOCK`] bytes, so
/// a message never crosses a block and never carries a byte the base does not hold unless it changed.
/// A run is also cut around a type byte it does not change: the card reloads a type's defaults over
/// the bytes after it whenever the type is written, even with the value it already has.
pub(crate) fn block_messages(model: Model, base: &[u8], target: &[u8]) -> Vec<Vec<u8>> {
    let types = type_offsets(model);
    let mut out = Vec::new();
    for block in model.blocks() {
        let changed: Vec<usize> = (block.offset..block.offset + block.len).filter(|&i| base[i] != target[i]).collect();
        for run in changed.chunk_by(|&a, &b| !types.iter().any(|&t| a < t && t < b)) {
            let (first, last) = (run[0], run[run.len() - 1]);
            let mut start = first;
            while start <= last {
                let end = (start + MAX_BLOCK - 1).min(last);
                out.push(card_sysex::dt1(model, model.address_of(start), &target[start..=end]));
                start = end + 1;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use vxt_engine::card_sysex::{Model, VC2_NAME_LEN, VC2_NAME_OFFSET};

    use super::*;

    const MODELS: [Model; 2] = [Model::Vc1, Model::Vc2];

    fn pattern(model: Model) -> Vec<u8> {
        (0..model.image_len()).map(|i| (i % 50) as u8).collect()
    }

    fn filled(model: Model, value: u8) -> Vec<u8> {
        vec![value; model.image_len()]
    }

    fn offsets(model: Model) -> Vec<usize> {
        table(model).iter().map(|e| e.param.offset).collect()
    }

    /// The image offset and the data bytes of one `DT1` built by [`block_messages`].
    fn decode(model: Model, msg: &[u8]) -> (usize, &[u8]) {
        let (head, width) = match model {
            Model::Vc1 => (5, 3),
            Model::Vc2 => (7, 4),
        };
        let addr = msg[head..head + width].iter().fold(0_u32, |acc, &b| (acc << 7) | u32::from(b));
        let offset = model.offset_of(addr).expect("address inside the image");
        (offset, &msg[head + width..msg.len() - 2])
    }

    /// Offsets that no roll may change: names, tempo, and the parameters the table leaves out.
    fn excluded(model: Model) -> Vec<usize> {
        match model {
            Model::Vc1 => {
                let mut out = Vec::new();
                for tone in 0..2 {
                    let common = v1::common_base(tone);
                    out.extend(common + v1::TONE_NAME..common + v1::TONE_NAME + 10);
                    out.push(common + v1::C_PARTIAL_MUTE.offset);
                    for partial in 0..2 {
                        let base = v1::partial_base(tone, partial);
                        out.push(base + v1::P_KEYFOLLOW.offset);
                        out.push(base + v1::P_TVA_END.offset);
                    }
                }
                out.extend(v1::PATCH_BASE + v1::PATCH_NAME..v1::PATCH_BASE + v1::PATCH_NAME + 18);
                out.push(v1::PATCH_BASE + v1::K_KEY_MODE.offset);
                out.push(v1::PATCH_BASE + v1::K_TOTAL_VOL.offset);
                out
            }
            Model::Vc2 => {
                let mut out: Vec<usize> = (VC2_NAME_OFFSET..).take(VC2_NAME_LEN).collect();
                out.extend(v2::TEMPO_OFFSET..v2::TEMPO_OFFSET + 4);
                out.extend(
                    [
                        v2::PORTA_SW,
                        v2::PORTA_MODE,
                        v2::PORTA_TYPE,
                        v2::BENDER_RANGE,
                        v2::MOD_KEY_MODE,
                        v2::VOC_AUTO_NOTE_ON,
                        v2::VOC_TONE,
                    ]
                    .map(|p| p.offset),
                );
                out
            }
        }
    }

    #[test]
    fn a_zero_amount_rolls_nothing() {
        for model in MODELS {
            let base = pattern(model);
            for amount in [0.0_f32, -0.5, f32::NAN] {
                assert_eq!(roll(model, &base, amount, &mut Rng::new(9)), base, "{model:?} amount {amount}");
            }
        }
    }

    #[test]
    fn an_amount_above_one_is_one() {
        for model in MODELS {
            let base = pattern(model);
            assert_eq!(roll(model, &base, 2.0, &mut Rng::new(5)), roll(model, &base, 1.0, &mut Rng::new(5)));
        }
    }

    #[test]
    fn the_same_seed_rolls_the_same_image() {
        for model in MODELS {
            let base = pattern(model);
            assert_eq!(roll(model, &base, 1.0, &mut Rng::new(42)), roll(model, &base, 1.0, &mut Rng::new(42)));
        }
    }

    #[test]
    fn another_seed_rolls_another_image() {
        for model in MODELS {
            let base = pattern(model);
            assert_ne!(roll(model, &base, 1.0, &mut Rng::new(1)), roll(model, &base, 1.0, &mut Rng::new(2)));
        }
    }

    #[test]
    fn a_roll_changes_only_table_offsets() {
        for model in MODELS {
            let base = pattern(model);
            let listed: HashSet<usize> = offsets(model).into_iter().collect();
            for seed in 0..50 {
                let out = roll(model, &base, 1.0, &mut Rng::new(seed));
                for (i, (a, b)) in out.iter().zip(&base).enumerate() {
                    if a != b {
                        assert!(listed.contains(&i), "{model:?} seed {seed}: offset {i:#x} changed but is not in the table");
                    }
                }
            }
        }
    }

    #[test]
    fn table_offsets_are_unique_and_inside_the_image() {
        for model in MODELS {
            let mut seen = HashSet::new();
            for e in table(model) {
                assert!(e.param.offset < model.image_len(), "{model:?} offset {:#x} outside the image", e.param.offset);
                assert!(seen.insert(e.param.offset), "{model:?} offset {:#x} listed twice", e.param.offset);
            }
        }
    }

    #[test]
    fn every_cont_entry_lands_in_its_safe_range() {
        for model in MODELS {
            for base in [filled(model, 0), filled(model, 127)] {
                for amount in [1.0_f32, 0.05] {
                    for seed in 0..50 {
                        let out = roll(model, &base, amount, &mut Rng::new(seed));
                        for e in table(model) {
                            if let Kind::Cont { lo, hi } = e.kind {
                                let v = out[e.param.offset];
                                assert!((lo..=hi).contains(&v), "{model:?} offset {:#x}: {v} outside {lo}..={hi}", e.param.offset);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn every_choice_lands_in_the_param_range() {
        for model in MODELS {
            let base = filled(model, 127);
            for seed in 0..50 {
                let out = roll(model, &base, 1.0, &mut Rng::new(seed));
                for e in table(model) {
                    if matches!(e.kind, Kind::Choice) {
                        let v = out[e.param.offset];
                        assert!(
                            v == 127 || (e.param.min..=e.param.max).contains(&v),
                            "{model:?} offset {:#x}: {v} outside {}..={}",
                            e.param.offset,
                            e.param.min,
                            e.param.max
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn excluded_params_never_move() {
        for model in MODELS {
            let excl = excluded(model);
            for base in [pattern(model), filled(model, 127)] {
                for seed in 0..50 {
                    let out = roll(model, &base, 1.0, &mut Rng::new(seed));
                    for &i in &excl {
                        assert_eq!(out[i], base[i], "{model:?} seed {seed}: excluded offset {i:#x} moved");
                    }
                }
            }
        }
    }

    #[test]
    fn only_vc2_has_type_entries() {
        assert_eq!(type_offsets(Model::Vc1), Vec::<usize>::new());
        assert_eq!(
            type_offsets(Model::Vc2),
            vec![v2::ALGORITHM.offset, v2::MFX_TYPE.offset, v2::CHO_TYPE.offset, v2::REV_TYPE.offset]
        );
        assert!(table(Model::Vc1).iter().all(|e| !e.is_type));
        let typed: Vec<usize> = table(Model::Vc2).iter().filter(|e| e.is_type).map(|e| e.param.offset).collect();
        assert_eq!(typed, type_offsets(Model::Vc2));
    }

    #[test]
    fn messages_cover_every_changed_byte_and_only_resend_unchanged_ones() {
        for model in MODELS {
            let base = pattern(model);
            let target = roll(model, &base, 1.0, &mut Rng::new(3));
            let msgs = block_messages(model, &base, &target);
            assert!(!msgs.is_empty(), "{model:?}: the roll changed nothing");
            let mut image = base.clone();
            for msg in &msgs {
                let (offset, data) = decode(model, msg);
                image[offset..offset + data.len()].copy_from_slice(data);
            }
            assert_eq!(image, target, "{model:?}");
        }
    }

    #[test]
    fn messages_stay_inside_one_block_and_under_128_bytes() {
        let model = Model::Vc2;
        let base = filled(model, 0);
        let mut target = base.clone();
        // 51..=181 lies between the MFX and chorus type bytes, so only the 128-byte limit cuts it.
        target[51] = 1;
        target[181] = 1;
        let spans: Vec<(usize, usize)> = block_messages(model, &base, &target)
            .iter()
            .map(|m| {
                let (offset, data) = decode(model, m);
                (offset, data.len())
            })
            .collect();
        assert_eq!(spans, vec![(51, 128), (179, 3)]);
    }

    #[test]
    fn a_run_never_crosses_a_block_boundary() {
        // Last byte of one block and first byte of the next: VC-1 Upper Partial-1 and -2 meet at 64,
        // VC-2 Common ends at 331 and Carrier starts at 384 (the gap between them is in no block).
        for (model, before, after) in [(Model::Vc1, 63, 64), (Model::Vc2, 330, 384)] {
            let base = filled(model, 0);
            let mut target = base.clone();
            target[before] = 1;
            target[after] = 1;
            let spans: Vec<(usize, usize)> = block_messages(model, &base, &target)
                .iter()
                .map(|m| {
                    let (offset, data) = decode(model, m);
                    (offset, data.len())
                })
                .collect();
            assert_eq!(spans, vec![(before, 1), (after, 1)], "{model:?}");
        }
    }

    #[test]
    fn no_change_sends_nothing() {
        for model in MODELS {
            let base = pattern(model);
            assert!(block_messages(model, &base, &base).is_empty(), "{model:?}");
        }
    }

    /// A type byte written again would reset the bytes after it, so no message carries one unchanged.
    #[test]
    fn no_message_carries_an_unchanged_type_byte() {
        let model = Model::Vc2;
        let base = pattern(model);
        let mut target = base.clone();
        let rev = crate::native_ui::card::vc2::params::REV_TYPE.offset;
        target[rev - 1] ^= 1;
        target[rev + 1] ^= 1;
        let spans: Vec<(usize, usize)> = block_messages(model, &base, &target)
            .iter()
            .map(|m| {
                let (at, data) = decode(model, m);
                (at, at + data.len())
            })
            .collect();
        assert_eq!(spans, vec![(rev - 1, rev), (rev + 1, rev + 2)]);
        target[rev] ^= 1;
        assert_eq!(block_messages(model, &base, &target).len(), 1, "a changed type is carried as usual");
    }
}
