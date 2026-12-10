//! OSC page: oscillator 1, oscillator 2 and MOD. The hero is a line-art waveform on a dotted grid,
//! the oscillator's parameters are value rings and its pitch envelope an editable line graph. MOD
//! shows the modulator's mode big with its rings and the patch-common performance controls.
//!
//! Every edit writes the same parameter address, range and `SysEx` as the old `views_modules` pages
//! (`draw_osc`, `draw_mod`): the emitters live in [`write`], [`env_write`], [`lfo_write`] and
//! [`mod_write`] so the tests can check them.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "OSC geometry and normalised waveform maths operate on small screen coordinates"
)]
#![allow(clippy::cast_possible_wrap, reason = "wave and LFO indices are small")]
#![allow(clippy::enum_glob_use, reason = "match arms read best with the bare variant names")]

use std::f32::consts::TAU;

use nih_plug_egui::egui::{self, Align2, Color32, Pos2, Rect, Sense, Stroke, Vec2};
use vxt_engine::synth_state::{
    ANALOG_WAVES, EnvState, LFO_WAVES, MOD_TYPES, OscState, SynthCatalog, addr_env, addr_lfo, addr_zone, dt1_biased, dt1_nib2,
    dt1_nib4_u16, dt1_u7,
};

use super::kit::{self, RingSize, RingSpec};
use super::theme::{self, font_ui_bold, with_alpha};
use super::{ActivePicker, NativeAction, NativeUiState, OscSel};

/// Vertical layout of the page, relative to its top edge (the selector row takes the first 24 px).
/// Rhythm: name and caption (50, 74), hero (92–168), the main rings (184), the depth rings (256) and
/// the pitch envelope band (328–384), with 16 px between the groups.
const NAME_Y: f32 = 50.0;
const CAPTION_Y: f32 = 74.0;
const HERO_Y: f32 = 92.0;
const HERO_H: f32 = 76.0;
const MAIN_Y: f32 = 184.0;
const DEPTH_Y: f32 = 256.0;
const SLOT_H: f32 = 60.0;
const ENV_Y: f32 = 328.0;
/// Height of the pitch envelope line graph in the bottom band.
const GRAPH_H: f32 = 44.0;
/// Waveform cycles shown across the hero.
const CYCLES: f32 = 2.0;
/// Left edge of the wave name (after the two chevrons).
const NAME_X: f32 = 44.0;

/// Oscillator value rings. Labels, ranges and defaults follow the old `draw_osc` knobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Param {
    Coarse,
    Fine,
    Pitch,
    Level,
    Pw,
    Fat,
    Detune,
    Impact,
    SubLvl,
    SubOct,
    Time,
    Formant,
    PitchLfo,
    PitchEnv,
    PwLfo,
    PwEnv,
    TimeLfo,
    TimeEnv,
    FormantLfo,
    FormantEnv,
    LfoRate,
    LfoDelay,
}

/// Caption, range, default and whether positive values carry a sign.
struct Spec {
    label: &'static str,
    min: i32,
    max: i32,
    default: i32,
    signed: bool,
}

fn spec(p: Param) -> Spec {
    use Param::*;
    let (label, min, max, default, signed) = match p {
        Coarse => ("COARSE", -48, 48, 0, true),
        Fine => ("FINE", -50, 50, 0, true),
        Pitch => ("PITCH", -63, 63, 0, true),
        Level => ("LEVEL", 0, 127, 127, false),
        Pw => ("PW / MOD", -63, 63, 0, true),
        Fat => ("FAT", 0, 127, 0, false),
        Detune => ("DETUNE", -63, 63, 0, true),
        Impact => ("IMPACT", 0, 40, 0, false),
        SubLvl => ("SUB LVL", 0, 127, 0, false),
        SubOct => ("SUB OCT", 0, 3, 0, false),
        Time => ("TIME", -63, 63, 0, true),
        Formant => ("FORMANT", -63, 63, 0, true),
        PitchLfo => ("PIT LFO", -63, 63, 0, true),
        PitchEnv => ("PIT ENV", -63, 63, 0, true),
        PwLfo => ("PW LFO", -63, 63, 0, true),
        PwEnv => ("PW ENV", -63, 63, 0, true),
        TimeLfo => ("TIME LFO", -63, 63, 0, true),
        TimeEnv => ("TIME ENV", -63, 63, 0, true),
        FormantLfo => ("FRMT LFO", -63, 63, 0, true),
        FormantEnv => ("FRMT ENV", -63, 63, 0, true),
        LfoRate => ("RATE", 0, 127, 64, false),
        LfoDelay => ("DELAY", 0, 127, 0, false),
    };
    Spec { label, min, max, default, signed }
}

/// Parameters in the main row: the pitch and level block, then the type's own.
fn main_params(osc_type: u8) -> &'static [Param] {
    use Param::*;
    match osc_type {
        0 => &[Coarse, Fine, Pitch, Level, Pw, Fat, Detune, Impact, SubLvl, SubOct],
        1 => &[Coarse, Fine, Pitch, Level, Time, Formant],
        _ => &[Coarse, Fine, Pitch, Level],
    }
}

/// LFO and envelope depths of the oscillator's type (the quieter row).
fn depth_params(osc_type: u8) -> &'static [Param] {
    use Param::*;
    match osc_type {
        0 => &[PitchLfo, PitchEnv, PwLfo, PwEnv],
        1 => &[PitchLfo, PitchEnv, TimeLfo, TimeEnv, FormantLfo, FormantEnv],
        _ => &[PitchLfo, PitchEnv],
    }
}

fn osc_of(state: &NativeUiState, osc2: bool) -> OscState {
    let z = &state.local.zones[usize::from(state.active_zone)];
    if osc2 { z.osc2 } else { z.osc1 }
}

pub(super) fn value(o: &OscState, p: Param) -> i32 {
    use Param::*;
    match p {
        Coarse => i32::from(o.coarse),
        Fine => i32::from(o.fine),
        Pitch => i32::from(o.pitch),
        Level => i32::from(o.level),
        Pw => i32::from(o.pw),
        Fat => i32::from(o.fat),
        Detune => i32::from(o.detune),
        Impact => i32::from(o.impact),
        SubLvl => i32::from(o.sub_lvl),
        SubOct => i32::from(o.sub_oct),
        Time => i32::from(o.time),
        Formant => i32::from(o.formant),
        PitchLfo => i32::from(o.pitch_lfo),
        PitchEnv => i32::from(o.pitch_env),
        PwLfo => i32::from(o.pw_lfo),
        PwEnv => i32::from(o.pw_env),
        TimeLfo => i32::from(o.time_lfo),
        TimeEnv => i32::from(o.time_env),
        FormantLfo => i32::from(o.formant_lfo),
        FormantEnv => i32::from(o.formant_env),
        LfoRate => i32::from(o.lfo.rate),
        LfoDelay => i32::from(o.lfo.delay),
    }
}

/// Write an oscillator value into the active zone (optimistic local copy) and return its `DT1` bytes.
pub(crate) fn write(state: &mut NativeUiState, osc2: bool, p: Param, v: i32) -> Vec<u8> {
    use Param::*;
    let z = state.active_zone;
    let dd: u8 = if osc2 { 0x34 } else { 0x00 };
    let det_dd: u8 = if osc2 { 0x7D } else { 0x7A };
    let lfo_off: u8 = if osc2 { 0x08 } else { 0x00 };
    let zs = &mut state.local.zones[usize::from(z)];
    let o = if osc2 { &mut zs.osc2 } else { &mut zs.osc1 };
    match p {
        Coarse => {
            o.coarse = v as i8;
            dt1_biased(addr_zone(z, 0x18 + dd), v, 64)
        }
        Fine => {
            o.fine = v as i8;
            dt1_biased(addr_zone(z, 0x19 + dd), v, 64)
        }
        Pitch => {
            o.pitch = v as i8;
            dt1_biased(addr_zone(z, 0x14 + dd), v, 64)
        }
        PitchLfo => {
            o.pitch_lfo = v as i8;
            dt1_biased(addr_zone(z, 0x16 + dd), v, 64)
        }
        PitchEnv => {
            o.pitch_env = v as i8;
            dt1_biased(addr_zone(z, 0x17 + dd), v, 64)
        }
        Level => {
            o.level = v as u8;
            dt1_u7(addr_zone(z, 0x1B + dd), v as u8)
        }
        Pw => {
            o.pw = v as i8;
            dt1_biased(addr_zone(z, 0x20 + dd), v, 64)
        }
        PwLfo => {
            o.pw_lfo = v as i8;
            dt1_biased(addr_zone(z, 0x22 + dd), v, 64)
        }
        PwEnv => {
            o.pw_env = v as i8;
            dt1_biased(addr_zone(z, 0x23 + dd), v, 64)
        }
        Fat => {
            o.fat = v as u8;
            dt1_u7(addr_zone(z, 0x24 + dd), v as u8)
        }
        Detune => {
            o.detune = v as i8;
            dt1_biased(addr_zone(z, det_dd), v, 64)
        }
        Impact => {
            o.impact = v as u8;
            dt1_u7(addr_zone(z, 0x1F + dd), v as u8)
        }
        SubLvl => {
            o.sub_lvl = v as u8;
            dt1_u7(addr_zone(z, det_dd + 2), v as u8)
        }
        SubOct => {
            o.sub_oct = v as u8;
            dt1_u7(addr_zone(z, det_dd + 1), v as u8)
        }
        Time => {
            o.time = v as i8;
            dt1_biased(addr_zone(z, 0x34 + dd), v, 64)
        }
        TimeLfo => {
            o.time_lfo = v as i8;
            dt1_biased(addr_zone(z, 0x36 + dd), v, 64)
        }
        TimeEnv => {
            o.time_env = v as i8;
            dt1_biased(addr_zone(z, 0x37 + dd), v, 64)
        }
        Formant => {
            o.formant = v as i8;
            dt1_biased(addr_zone(z, 0x39 + dd), v, 64)
        }
        FormantLfo => {
            o.formant_lfo = v as i8;
            dt1_biased(addr_zone(z, 0x3B + dd), v, 64)
        }
        FormantEnv => {
            o.formant_env = v as i8;
            dt1_biased(addr_zone(z, 0x3C + dd), v, 64)
        }
        LfoRate => {
            o.lfo.rate = v as u8;
            dt1_nib2(addr_lfo(z, lfo_off + 1), v as u8)
        }
        LfoDelay => {
            o.lfo.delay = v as u8;
            dt1_u7(addr_lfo(z, lfo_off + 4), v as u8)
        }
    }
}

/// LFO wave of an oscillator (`0..8`, `LFO_WAVES`): local copy and `DT1` bytes.
pub(crate) fn lfo_wave_write(state: &mut NativeUiState, osc2: bool, wave: u8) -> Vec<u8> {
    let z = state.active_zone;
    let lfo_off: u8 = if osc2 { 0x08 } else { 0x00 };
    let zs = &mut state.local.zones[usize::from(z)];
    if osc2 { zs.osc2.lfo.wave = wave } else { zs.osc1.lfo.wave = wave }
    dt1_u7(addr_lfo(z, lfo_off), wave)
}

/// LFO key sync of an oscillator: local copy and `DT1` bytes.
pub(crate) fn lfo_sync_write(state: &mut NativeUiState, osc2: bool, on: bool) -> Vec<u8> {
    let z = state.active_zone;
    let lfo_off: u8 = if osc2 { 0x08 } else { 0x00 };
    let zs = &mut state.local.zones[usize::from(z)];
    if osc2 { zs.osc2.lfo.key_sync = on } else { zs.osc1.lfo.key_sync = on }
    dt1_u7(addr_lfo(z, lfo_off + 7), u8::from(on))
}

/// Oscillator type (`0` analog, `1` PCM, `2` external): local copy and `DT1` bytes.
pub(super) fn type_write(state: &mut NativeUiState, osc2: bool, ty: u8) -> Vec<u8> {
    let z = state.active_zone;
    let dd: u8 = if osc2 { 0x34 } else { 0x00 };
    let zs = &mut state.local.zones[usize::from(z)];
    if osc2 { zs.osc2.osc_type = ty } else { zs.osc1.osc_type = ty }
    dt1_u7(addr_zone(z, 0x12 + dd), ty)
}

/// Analog wave of an oscillator (`0..ANALOG_WAVES.len()`): local copy and `DT1` bytes.
pub(super) fn ana_wave_write(state: &mut NativeUiState, osc2: bool, wave: u8) -> Vec<u8> {
    let z = state.active_zone;
    let dd: u8 = if osc2 { 0x34 } else { 0x00 };
    let zs = &mut state.local.zones[usize::from(z)];
    if osc2 { zs.osc2.ana_wave = wave } else { zs.osc1.ana_wave = wave }
    dt1_u7(addr_zone(z, 0x1E + dd), wave)
}

/// PCM wave of an oscillator (a catalog wave number): local copy and `DT1` bytes.
pub(super) fn pcm_wave_write(state: &mut NativeUiState, osc2: bool, wave: u16) -> Vec<u8> {
    let z = state.active_zone;
    let dd: u8 = if osc2 { 0x34 } else { 0x00 };
    let zs = &mut state.local.zones[usize::from(z)];
    if osc2 { zs.osc2.wave_num = wave } else { zs.osc1.wave_num = wave }
    dt1_nib4_u16(addr_zone(z, 0x28 + dd), wave)
}

/// Oscillator on/off: local copy and `DT1` bytes.
pub(super) fn switch_write(state: &mut NativeUiState, osc2: bool, on: bool) -> Vec<u8> {
    let z = state.active_zone;
    let dd: u8 = if osc2 { 0x34 } else { 0x00 };
    let zs = &mut state.local.zones[usize::from(z)];
    if osc2 { zs.osc2.sw = on } else { zs.osc1.sw = on }
    dt1_u7(addr_zone(z, 0x11 + dd), u8::from(on))
}

/// Step the wave of an oscillator by `delta`: analog waves wrap, PCM waves clamp to `0..=511`.
/// Returns the bytes to send, or `None` when the wave did not change.
fn wave_step(state: &mut NativeUiState, osc2: bool, delta: i32) -> Option<Vec<u8>> {
    let o = osc_of(state, osc2);
    match o.osc_type {
        0 => {
            let next = (i32::from(o.ana_wave) + delta).rem_euclid(ANALOG_WAVES.len() as i32) as u8;
            if next == o.ana_wave {
                return None;
            }
            Some(ana_wave_write(state, osc2, next))
        }
        1 => {
            let next = (i32::from(o.wave_num) + delta).clamp(0, 511) as u16;
            if next == o.wave_num {
                return None;
            }
            Some(pcm_wave_write(state, osc2, next))
        }
        _ => None,
    }
}

/// Mode switch of the active zone's modulator (`MOD ON`): local copy and `DT1` bytes.
pub(super) fn mod_switch_write(state: &mut NativeUiState, on: bool) -> Vec<u8> {
    let z = state.active_zone;
    state.local.zones[usize::from(z)].mod_sw = on;
    dt1_u7(addr_zone(z, 0x01), u8::from(on))
}

/// Modulator mode of the active zone (`0..MOD_TYPES.len()`): local copy and `DT1` bytes.
pub(super) fn mod_type_write(state: &mut NativeUiState, mode: u8) -> Vec<u8> {
    let z = state.active_zone;
    state.local.zones[usize::from(z)].mod_type = mode;
    dt1_u7(addr_zone(z, 0x02), mode)
}

/// Structure of the active zone (`0..STRUCTURES.len()`): local copy and `DT1` bytes.
pub(super) fn structure_write(state: &mut NativeUiState, structure: u8) -> Vec<u8> {
    let z = state.active_zone;
    state.local.zones[usize::from(z)].structure = structure;
    dt1_u7(addr_zone(z, 0x00), structure)
}

/// Mono (`0`) or poly (`1`), patch-wide: local copy and `DT1` bytes.
pub(super) fn mono_poly_write(state: &mut NativeUiState, mono_poly: u8) -> Vec<u8> {
    state.local.mono_poly = mono_poly;
    dt1_u7([0x10, 0x00, 0x00, 0x10], mono_poly)
}

// ============================================================================
// Pitch and level envelope (pitch ADSR), drawn as an editable line graph
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EnvField {
    Attack,
    Decay,
    Sustain,
    Release,
}

fn env_of(state: &NativeUiState, osc2: bool) -> EnvState {
    let z = &state.local.zones[usize::from(state.active_zone)];
    if osc2 { z.osc2.pitch_adsr } else { z.osc1.pitch_adsr }
}

fn env_field(e: EnvState, f: EnvField) -> i32 {
    match f {
        EnvField::Attack => i32::from(e.attack),
        EnvField::Decay => i32::from(e.decay),
        EnvField::Sustain => i32::from(e.sustain),
        EnvField::Release => i32::from(e.release),
    }
}

/// Write one envelope field of an oscillator's pitch ADSR: local copy and `DT1` bytes.
pub(crate) fn env_write(state: &mut NativeUiState, osc2: bool, f: EnvField, v: i32) -> Vec<u8> {
    let z = state.active_zone;
    let off: u8 = if osc2 { 0x34 } else { 0x00 };
    let zs = &mut state.local.zones[usize::from(z)];
    let e = if osc2 { &mut zs.osc2.pitch_adsr } else { &mut zs.osc1.pitch_adsr };
    match f {
        EnvField::Attack => {
            e.attack = v as u8;
            dt1_nib2(addr_env(z, off), v as u8)
        }
        EnvField::Decay => {
            e.decay = v as u8;
            dt1_nib2(addr_env(z, off + 2), v as u8)
        }
        EnvField::Sustain => {
            e.sustain = v as u8;
            dt1_u7(addr_env(z, off + 4), v as u8)
        }
        EnvField::Release => {
            e.release = v as u8;
            dt1_nib2(addr_env(z, off + 5), v as u8)
        }
    }
}

// ============================================================================
// Mod page
// ============================================================================

/// MOD-block value rings: the modulator's levels and envelope, then the patch-common performance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ModParam {
    OrigLevel,
    EnvAttack,
    EnvRelease,
    Octave,
    Coarse,
    Fine,
    PortaTime,
    BendUp,
    BendDown,
}

fn mod_spec(p: ModParam) -> Spec {
    use ModParam::*;
    let (label, min, max, default, signed) = match p {
        OrigLevel => ("ORIGINAL LEVEL", 0, 127, 64, false),
        EnvAttack => ("ENV RING ATTACK", 0, 127, 0, false),
        EnvRelease => ("ENV RING RELEASE", 0, 127, 64, false),
        Octave => ("OCTAVE", -3, 3, 0, true),
        Coarse => ("COARSE", -48, 48, 0, true),
        Fine => ("FINE", -50, 50, 0, true),
        PortaTime => ("PORTA TIME", 0, 127, 20, false),
        BendUp => ("BEND UP", 0, 48, 2, false),
        BendDown => ("BEND DOWN", 0, 48, 2, false),
    };
    Spec { label, min, max, default, signed }
}

fn mod_value(state: &NativeUiState, p: ModParam) -> i32 {
    use ModParam::*;
    let zs = &state.local.zones[usize::from(state.active_zone)];
    let l = &state.local;
    match p {
        OrigLevel => i32::from(zs.mod_orig_lvl),
        EnvAttack => i32::from(zs.mod_atk),
        EnvRelease => i32::from(zs.mod_rel),
        Octave => i32::from(l.octave_shift),
        Coarse => i32::from(l.coarse_tune),
        Fine => i32::from(l.fine_tune),
        PortaTime => i32::from(l.porta_time),
        BendUp => i32::from(l.bend_up),
        BendDown => i32::from(l.bend_down),
    }
}

/// Write a modulator or patch-common value: local copy and `DT1` bytes (the same as `draw_mod`).
pub(crate) fn mod_write(state: &mut NativeUiState, p: ModParam, v: i32) -> Vec<u8> {
    use ModParam::*;
    let z = state.active_zone;
    match p {
        OrigLevel => {
            state.local.zones[usize::from(z)].mod_orig_lvl = v as u8;
            dt1_u7(addr_zone(z, 0x03), v as u8)
        }
        EnvAttack => {
            state.local.zones[usize::from(z)].mod_atk = v as u8;
            dt1_u7(addr_zone(z, 0x04), v as u8)
        }
        EnvRelease => {
            state.local.zones[usize::from(z)].mod_rel = v as u8;
            dt1_u7(addr_zone(z, 0x05), v as u8)
        }
        Octave => {
            state.local.octave_shift = v as i8;
            dt1_biased([0x10, 0x00, 0x00, 0x0F], v, 4)
        }
        Coarse => {
            state.local.coarse_tune = v as i8;
            dt1_biased([0x10, 0x00, 0x00, 0x0D], v, 64)
        }
        Fine => {
            state.local.fine_tune = v as i8;
            dt1_biased([0x10, 0x00, 0x00, 0x0E], v, 64)
        }
        PortaTime => {
            state.local.porta_time = v as u8;
            dt1_u7([0x10, 0x00, 0x00, 0x15], v as u8)
        }
        BendUp => {
            state.local.bend_up = v as u8;
            dt1_u7([0x10, 0x00, 0x00, 0x1B], v as u8)
        }
        BendDown => {
            state.local.bend_down = v as u8;
            dt1_u7([0x10, 0x00, 0x00, 0x1C], v as u8)
        }
    }
}

// ============================================================================
// Drawing
// ============================================================================

/// Draw the OSC page inside `rect` (the 592 × 416 body with the selector row on top).
pub fn draw(ui: &mut egui::Ui, rect: Rect, state: &mut NativeUiState, catalog: Option<&SynthCatalog>, actions: &mut Vec<NativeAction>) {
    let (row, _) = super::selector_row(rect);
    let order = [OscSel::One, OscSel::Two, OscSel::Mod];
    let idx = order.iter().position(|&o| o == state.osc_sel).unwrap_or(0);
    if let Some(i) = kit::segment(ui, "osc_sel", Pos2::new(row.left(), row.center().y), &["1", "2", "MOD"], idx, 9.0) {
        state.osc_sel = order[i];
    }
    match state.osc_sel {
        OscSel::One => draw_osc(ui, rect, state, catalog, false, actions),
        OscSel::Two => draw_osc(ui, rect, state, catalog, true, actions),
        OscSel::Mod => draw_mod(ui, rect, state, actions),
    }
}

#[allow(clippy::too_many_lines, reason = "one page: type row, name, hero, rings and envelope in order")]
fn draw_osc(ui: &mut egui::Ui, rect: Rect, state: &mut NativeUiState, catalog: Option<&SynthCatalog>, osc2: bool, actions: &mut Vec<NativeAction>) {
    let o = osc_of(state, osc2);
    let n = if osc2 { "2" } else { "1" };
    let (left, top, right) = (rect.left(), rect.top(), rect.right());
    let width = rect.width();

    // Row 0: source type (segment), then the on/off toggle and the PCM VariPhrase flags at the right
    let row_c = top + 12.0;
    let type_idx = usize::from(o.osc_type).min(2);
    if let Some(t) = kit::segment(ui, if osc2 { "osc2_type" } else { "osc1_type" }, Pos2::new(left + 84.0, row_c), &["ANALOG", "PCM", "EXT IN"], type_idx, 9.0) {
        let bytes = type_write(state, osc2, t as u8);
        state.emit(actions, bytes);
    }
    let sw_r = Rect::from_min_size(Pos2::new(right - 64.0, top + 2.0), Vec2::new(64.0, 20.0));
    if kit::toggle(ui, &format!("osc{n}_sw"), sw_r, &format!("OSC {n}"), o.sw) {
        let bytes = switch_write(state, osc2, !o.sw);
        state.emit(actions, bytes);
    }
    if o.osc_type == 1 {
        let mut x = sw_r.left() - 8.0;
        for (label, w, flag) in [("ROBOT VOICE", 92.0, Flag::Robot), ("TEMPO SYNC", 84.0, Flag::Tempo), ("VARIPHRASE", 84.0, Flag::Vari)] {
            x -= w;
            let r = Rect::from_min_size(Pos2::new(x, top + 2.0), Vec2::new(w, 20.0));
            let on = match flag {
                Flag::Vari => o.vari_sw,
                Flag::Tempo => o.tempo_sync,
                Flag::Robot => o.robot,
            };
            if kit::toggle(ui, &format!("osc{n}_{flag:?}"), r, label, on) {
                let bytes = flag_write(state, osc2, flag, !on);
                state.emit(actions, bytes);
            }
            x -= 8.0;
        }
    }

    // Name row: the wave, big, with chevrons (analog and PCM) and scroll. PCM opens the picker.
    let name_r = Rect::from_min_max(Pos2::new(left + NAME_X, top + 34.0), Pos2::new(right, top + 66.0));
    let (name, caption, pickable) = match o.osc_type {
        0 => {
            let idx = usize::from(o.ana_wave);
            (
                ANALOG_WAVES.get(idx).copied().unwrap_or("SAW").to_owned(),
                format!("WAVE {:02} OF {}", idx + 1, ANALOG_WAVES.len()),
                false,
            )
        }
        1 => (
            pcm_name(o.wave_num, catalog),
            format!("WAVE {:03}  •  CLICK TO CHOOSE", o.wave_num),
            true,
        ),
        _ => ("EXTERNAL INPUT".to_owned(), "LIVE DAW STEREO AUDIO".to_owned(), false),
    };
    let mut step = 0;
    if o.osc_type != 2 {
        let prev = Rect::from_min_size(Pos2::new(left, top + 42.0), Vec2::new(16.0, 16.0));
        let next = Rect::from_min_size(Pos2::new(left + 22.0, top + 42.0), Vec2::new(16.0, 16.0));
        if chevron_button(ui, &format!("osc{n}_prev"), prev, -1) {
            step = -1;
        }
        if chevron_button(ui, &format!("osc{n}_next"), next, 1) {
            step = 1;
        }
    }
    let name_resp = ui.interact(name_r, ui.id().with(("osc_name", osc2)), Sense::click());
    if pickable && name_resp.clicked() {
        state.open_picker(ActivePicker::PcmWave { osc2 });
    }
    if o.osc_type != 2 && name_resp.hovered() {
        let scroll = ui.input_mut(|i| {
            let s = i.smooth_scroll_delta.y;
            if s.abs() > 0.01 {
                i.smooth_scroll_delta.y = 0.0;
            }
            s
        });
        if scroll.abs() > 0.5 {
            step = if scroll > 0.0 { 1 } else { -1 };
        }
    }
    if step != 0 && let Some(bytes) = wave_step(state, osc2, step) {
        state.emit(actions, bytes);
    }
    let painter = ui.painter();
    let (shown, size) = kit::fit_name(painter, &name, name_r.width(), 30.0, 18.0);
    let color = if pickable && name_resp.hovered() { theme::INK_SEC } else { theme::INK };
    painter.text(Pos2::new(name_r.left(), top + NAME_Y), Align2::LEFT_CENTER, shown, font_ui_bold(painter, size), color);
    let _ = kit::spaced_label(painter, Pos2::new(name_r.left(), top + CAPTION_Y), Align2::LEFT_CENTER, &caption, 7.5, 1.2, theme::INK_SEC);

    // Hero: the wave as line art on a dotted grid
    let hero = Rect::from_min_size(Pos2::new(left, top + HERO_Y), Vec2::new(width, HERO_H));
    draw_hero(ui.painter(), hero, &o);

    // Main row: pitch and level, then the type's own parameters
    let main = main_params(o.osc_type);
    let slot_w = width / main.len() as f32;
    for (i, &p) in main.iter().enumerate() {
        let slot = Rect::from_min_size(Pos2::new(left + slot_w * i as f32, top + MAIN_Y), Vec2::new(slot_w, SLOT_H));
        ring(ui, state, actions, osc2, p, slot);
    }

    // Quieter row: LFO wave, key sync, rate and delay, then the LFO and envelope depths
    let depth = depth_params(o.osc_type);
    let mut quiet: Vec<Param> = depth.to_vec();
    quiet.extend([Param::LfoRate, Param::LfoDelay]);
    let qw = width / (quiet.len() + 1) as f32;
    lfo_cluster(ui, Rect::from_min_size(Pos2::new(left, top + DEPTH_Y), Vec2::new(qw, SLOT_H)), state, actions, osc2);
    for (i, &p) in quiet.iter().enumerate() {
        let slot = Rect::from_min_size(Pos2::new(left + qw * (i + 1) as f32, top + DEPTH_Y), Vec2::new(qw, SLOT_H));
        ring(ui, state, actions, osc2, p, slot);
    }

    // Bottom band: the pitch envelope as a line graph (the shared envelope layout), with A D S R rings
    let band_top = top + ENV_Y;
    let _ = kit::spaced_label(ui.painter(), Pos2::new(left, band_top), Align2::LEFT_CENTER, "PITCH ENVELOPE", 7.5, 1.2, theme::INK_SEC);
    let graph = Rect::from_min_size(Pos2::new(left, band_top + 12.0), Vec2::new(300.0, GRAPH_H));
    let env = env_of(state, osc2);
    if let Some(new) = kit::env_graph(ui, &format!("osc{n}_env"), graph, env) {
        for f in [EnvField::Attack, EnvField::Decay, EnvField::Sustain, EnvField::Release] {
            let v = env_field(new, f);
            if env_field(env, f) != v {
                let bytes = env_write(state, osc2, f, v);
                state.emit(actions, bytes);
            }
        }
    }
    let env = env_of(state, osc2);
    let env_x = left + 316.0;
    let env_w = (right - env_x) / 4.0;
    let fields = [
        (EnvField::Attack, "ATTACK"),
        (EnvField::Decay, "DECAY"),
        (EnvField::Sustain, "SUSTAIN"),
        (EnvField::Release, "RELEASE"),
    ];
    for (i, (f, label)) in fields.into_iter().enumerate() {
        let slot = Rect::from_min_size(Pos2::new(env_x + env_w * i as f32, band_top), Vec2::new(env_w, SLOT_H));
        let spec = RingSpec { label, value: env_field(env, f), min: 0, max: 127, default: 64, signed: false };
        if let Some(nv) = kit::value_ring(ui, &format!("osc{n}_env_{i}"), slot, RingSize::Small, &spec) {
            let bytes = env_write(state, osc2, f, nv);
            state.emit(actions, bytes);
        }
    }
}

/// Flags of a PCM oscillator shown as toggles.
#[derive(Clone, Copy, Debug)]
pub(super) enum Flag {
    Vari,
    Tempo,
    Robot,
}

pub(super) fn flag_write(state: &mut NativeUiState, osc2: bool, flag: Flag, on: bool) -> Vec<u8> {
    let z = state.active_zone;
    let dd: u8 = if osc2 { 0x34 } else { 0x00 };
    let zs = &mut state.local.zones[usize::from(z)];
    let o = if osc2 { &mut zs.osc2 } else { &mut zs.osc1 };
    let (addr, flag_ref) = match flag {
        Flag::Vari => (0x41 + dd, &mut o.vari_sw),
        Flag::Tempo => (0x3D + dd, &mut o.tempo_sync),
        Flag::Robot => (0x3E + dd, &mut o.robot),
    };
    *flag_ref = on;
    dt1_u7(addr_zone(z, addr), u8::from(on))
}

fn ring(ui: &mut egui::Ui, state: &mut NativeUiState, actions: &mut Vec<NativeAction>, osc2: bool, p: Param, slot: Rect) {
    let s = spec(p);
    let o = osc_of(state, osc2);
    let rs = RingSpec { label: s.label, value: value(&o, p), min: s.min, max: s.max, default: s.default, signed: s.signed };
    let salt = format!("osc{}_{p:?}", u8::from(osc2) + 1);
    if let Some(nv) = kit::value_ring(ui, &salt, slot, RingSize::Small, &rs) {
        let bytes = write(state, osc2, p, nv);
        state.emit(actions, bytes);
    }
}

/// LFO cluster in the first slot of the quiet row: wave chevrons and the key sync toggle.
fn lfo_cluster(ui: &mut egui::Ui, slot: Rect, state: &mut NativeUiState, actions: &mut Vec<NativeAction>, osc2: bool) {
    let lfo = osc_of(state, osc2).lfo;
    let n = if osc2 { "2" } else { "1" };
    let row = Rect::from_min_size(slot.min, Vec2::new(slot.width(), 18.0));
    let prev = Rect::from_min_size(row.min, Vec2::new(14.0, 18.0));
    let next = Rect::from_min_max(Pos2::new(row.right() - 14.0, row.top()), row.max);
    let mid = Rect::from_min_max(Pos2::new(prev.right(), row.top()), Pos2::new(next.left(), row.bottom()));
    let mut step = 0i32;
    if chevron_button(ui, &format!("osc{n}_lfo_prev"), prev, -1) {
        step = -1;
    }
    if chevron_button(ui, &format!("osc{n}_lfo_next"), next, 1) {
        step = 1;
    }
    let wave_name = LFO_WAVES.get(usize::from(lfo.wave)).copied().unwrap_or("TRI");
    let _ = kit::spaced_label(ui.painter(), mid.center(), Align2::CENTER_CENTER, &format!("LFO {wave_name}"), 7.5, 1.0, theme::INK_SEC);
    if step != 0 {
        let next_wave = (i32::from(lfo.wave) + step).rem_euclid(LFO_WAVES.len() as i32) as u8;
        let bytes = lfo_wave_write(state, osc2, next_wave);
        state.emit(actions, bytes);
    }

    let sync_r = Rect::from_min_size(Pos2::new(slot.left(), slot.top() + 26.0), Vec2::new(slot.width() - 6.0, 18.0));
    if kit::toggle(ui, &format!("osc{n}_sync"), sync_r, "KEY SYNC", lfo.key_sync) {
        let bytes = lfo_sync_write(state, osc2, !lfo.key_sync);
        state.emit(actions, bytes);
    }
}

fn draw_mod(ui: &mut egui::Ui, rect: Rect, state: &mut NativeUiState, actions: &mut Vec<NativeAction>) {
    let z = state.active_zone;
    let zs = state.local.zones[usize::from(z)];
    let (left, top, right) = (rect.left(), rect.top(), rect.right());

    // Mode name, big, and the MOD ON toggle at the right
    let on_r = Rect::from_min_size(Pos2::new(right - 84.0, top + 36.0), Vec2::new(84.0, 22.0));
    if kit::toggle(ui, "mod_sw", on_r, "MOD ON", zs.mod_sw) {
        let bytes = mod_switch_write(state, !zs.mod_sw);
        state.emit(actions, bytes);
    }
    let mode_idx = usize::from(zs.mod_type).min(MOD_TYPES.len() - 1);
    let name = MOD_TYPES[mode_idx].to_uppercase();
    let name_r = Rect::from_min_max(Pos2::new(left, top + 30.0), Pos2::new(on_r.left() - 12.0, top + 70.0));
    let painter = ui.painter();
    let (shown, size) = kit::fit_name(painter, &name, name_r.width(), 34.0, 18.0);
    painter.text(Pos2::new(left, top + NAME_Y), Align2::LEFT_CENTER, shown, font_ui_bold(painter, size), theme::INK);
    let _ = kit::spaced_label(painter, Pos2::new(left, top + CAPTION_Y), Align2::LEFT_CENTER, "MODULATOR", 7.5, 1.2, theme::INK_SEC);

    // Mode choice (the five modes of the old pill selector) and the structure choice
    let labels: Vec<String> = MOD_TYPES.iter().map(|m| m.to_uppercase()).collect();
    let label_refs: Vec<&str> = labels.iter().map(String::as_str).collect();
    if let Some(i) = kit::segment(ui, "mod_mode", Pos2::new(left, top + 104.0), &label_refs, mode_idx, 8.5) {
        let bytes = mod_type_write(state, i as u8);
        state.emit(actions, bytes);
    }
    let _ = kit::spaced_label(ui.painter(), Pos2::new(left, top + 128.0), Align2::LEFT_CENTER, "STRUCTURE", 7.5, 1.2, theme::INK_SEC);
    if let Some(i) = kit::segment(ui, "mod_struct", Pos2::new(left + 92.0, top + 128.0), &["1 SERIES", "2 DUAL", "3 PARALLEL"], usize::from(zs.structure).min(2), 8.5) {
        let bytes = structure_write(state, i as u8);
        state.emit(actions, bytes);
    }

    // Modulator rings
    let big = Vec2::new(rect.width() / 3.0, RingSize::Large.slot_height());
    for (i, p) in [ModParam::OrigLevel, ModParam::EnvAttack, ModParam::EnvRelease].into_iter().enumerate() {
        let slot = Rect::from_min_size(Pos2::new(left + big.x * i as f32, top + 150.0), big);
        mod_ring(ui, state, actions, p, slot, RingSize::Large);
    }

    // Patch common: mono/poly, legato, portamento, arp hold, then the tuning and bend rings
    let divider_y = top + 246.0;
    ui.painter().line_segment([Pos2::new(left, divider_y), Pos2::new(right, divider_y)], Stroke::new(1.0_f32, theme::HAIRLINE));
    let _ = kit::spaced_label(ui.painter(), Pos2::new(left, top + 258.0), Align2::LEFT_CENTER, "PATCH COMMON", 7.5, 1.2, theme::INK_SEC);
    if let Some(i) = kit::segment(ui, "mod_poly", Pos2::new(left, top + 284.0), &["MONO", "POLY"], usize::from(state.local.mono_poly).min(1), 9.0) {
        let bytes = mono_poly_write(state, i as u8);
        state.emit(actions, bytes);
    }
    let flags = [
        ("LEGATO", "com_leg", state.local.legato, [0x10, 0x00, 0x00, 0x11]),
        ("PORTAMENTO", "com_prt", state.local.porta_sw, [0x10, 0x00, 0x00, 0x12]),
        ("ARP HOLD", "com_arph", state.local.arp_hold, [0x10, 0x00, 0x08, 0x04]),
    ];
    for (i, (label, id, on, addr)) in flags.into_iter().enumerate() {
        let r = Rect::from_min_size(Pos2::new(left + 124.0 + i as f32 * 118.0, top + 274.0), Vec2::new(110.0, 20.0));
        if kit::toggle(ui, id, r, label, on) {
            let bytes = {
                match i {
                    0 => state.local.legato = !on,
                    1 => state.local.porta_sw = !on,
                    _ => state.local.arp_hold = !on,
                }
                dt1_u7(addr, u8::from(!on))
            };
            state.emit(actions, bytes);
        }
    }

    let common = [ModParam::Octave, ModParam::Coarse, ModParam::Fine, ModParam::PortaTime, ModParam::BendUp, ModParam::BendDown];
    let cw = rect.width() / common.len() as f32;
    for (i, p) in common.into_iter().enumerate() {
        let slot = Rect::from_min_size(Pos2::new(left + cw * i as f32, top + 306.0), Vec2::new(cw, SLOT_H));
        mod_ring(ui, state, actions, p, slot, RingSize::Small);
    }
}

fn mod_ring(ui: &mut egui::Ui, state: &mut NativeUiState, actions: &mut Vec<NativeAction>, p: ModParam, slot: Rect, size: RingSize) {
    let s = mod_spec(p);
    let rs = RingSpec { label: s.label, value: mod_value(state, p), min: s.min, max: s.max, default: s.default, signed: s.signed };
    if let Some(nv) = kit::value_ring(ui, &format!("mod_{p:?}"), slot, size, &rs) {
        let bytes = mod_write(state, p, nv);
        state.emit(actions, bytes);
    }
}

// ============================================================================
// Waveforms
// ============================================================================

fn pcm_name(wave_num: u16, catalog: Option<&SynthCatalog>) -> String {
    if wave_num == 0 {
        return "OFF".to_owned();
    }
    catalog
        .and_then(|c| c.waves.iter().find(|w| w.index == wave_num))
        .map_or_else(|| format!("WAVE {wave_num:03}"), |w| w.name.clone())
}

/// Draw the hero: a dotted grid with the oscillator's wave as a white line.
fn draw_hero(painter: &egui::Painter, rect: Rect, o: &OscState) {
    let cols = 37.0_f32;
    let rows = 5.0_f32;
    for i in 0..=cols as i32 {
        for j in 0..=rows as i32 {
            let p = Pos2::new(rect.left() + rect.width() * i as f32 / cols, rect.top() + rect.height() * j as f32 / rows);
            painter.circle_filled(p, 0.8, theme::GRID);
        }
    }
    let center = rect.center().y;
    match o.osc_type {
        0 => {
            let name = ANALOG_WAVES.get(usize::from(o.ana_wave)).copied().unwrap_or("SAW");
            let duty = (0.5 + f32::from(o.pw) / 63.0 * 0.35).clamp(0.08, 0.92);
            let spread = 0.004 + f32::from(o.fat) / 127.0 * 0.012;
            let amp = rect.height() * 0.42;
            let trace = |shift: f32| -> Vec<Pos2> {
                let n = 296usize;
                (0..=n)
                    .map(|i| {
                        let t = i as f32 / n as f32;
                        let s = analog_sample(name, (t * CYCLES + shift).fract(), duty, spread);
                        Pos2::new(rect.left() + t * rect.width(), center - s * amp)
                    })
                    .collect()
            };
            // Fat thickens the line: a second, slightly shifted copy in grey
            let fat = f32::from(o.fat) / 127.0;
            if fat > 0.05 {
                painter.add(egui::Shape::line(trace(fat * 0.012), Stroke::new(1.0_f32, with_alpha(theme::INK_SEC, 110))));
            }
            painter.add(egui::Shape::line(trace(0.0), Stroke::new(1.5_f32, theme::INK)));
        }
        1 => {
            if o.wave_num == 0 {
                painter.line_segment([Pos2::new(rect.left(), center), Pos2::new(rect.right(), center)], Stroke::new(1.5_f32, theme::INK));
            } else {
                pcm_hero(painter, rect, o.wave_num);
            }
        }
        _ => {
            painter.line_segment([Pos2::new(rect.left(), center), Pos2::new(rect.right(), center)], Stroke::new(1.0_f32, theme::INK_MUTED));
        }
    }
}

/// One cycle of an analog wave at phase `p` (0..1), in -1..1. `duty` is the pulse width of the
/// square-type waves; `spread` the detune of the super-saw stack.
fn analog_sample(name: &str, p: f32, duty: f32, spread: f32) -> f32 {
    let saw = |q: f32| 2.0 * q.fract() - 1.0;
    let pulse = |q: f32| if q.fract() < duty { 1.0 } else { -1.0 };
    match name {
        "SQUARE" | "HQ-SQUARE" | "LA-SQUARE" => pulse(p),
        "TRIANGLE" => {
            let q = p.fract();
            if q < 0.5 { 4.0 * q - 1.0 } else { 3.0 - 4.0 * q }
        }
        "SINE" => (TAU * p).sin(),
        "RAMP" => -saw(p),
        "JUNO" => 0.6 * saw(p) + 0.4 * pulse(p),
        "NOISE" => hash01((p * 512.0) as u32) * 2.0 - 1.0,
        "SUPER-SAW" => {
            let stack = [-2.0_f32, -1.0, 0.0, 1.0, 2.0];
            stack.iter().map(|k| saw(p * (1.0 + k * spread))).sum::<f32>() / stack.len() as f32
        }
        "FEEDBACK-OSC" => (TAU * p + 2.0 * (TAU * p).sin()).sin(),
        "X-MOD-OSC" => (TAU * p + 3.0 * (TAU * 2.0 * p).sin()).sin(),
        _ => saw(p),
    }
}

/// PCM wave as a symmetric, stylised audio waveform: vertical strokes about the centre line. The
/// shape is derived from the wave number only, so a wave always looks the same.
fn pcm_hero(painter: &egui::Painter, rect: Rect, wave_num: u16) {
    let seed = u32::from(wave_num).wrapping_mul(2_654_435_761).wrapping_add(0x9E37_79B9);
    let r = |k: u32| hash01(seed.wrapping_add(k.wrapping_mul(0x85EB_CA6B)));
    let (f1, f2, f3) = (1.0 + 6.0 * r(1), 3.0 + 11.0 * r(2), 7.0 + 17.0 * r(3));
    let (p1, p2, p3) = (TAU * r(4), TAU * r(5), TAU * r(6));
    let decay = 0.8 + 1.4 * r(7);
    let center = rect.center().y;
    let amp = rect.height() * 0.45;
    let bars = 148usize;
    for i in 0..bars {
        let t = (i as f32 + 0.5) / bars as f32;
        let x = rect.left() + t * rect.width();
        let env = (t * 14.0).min(1.0) * (1.0 - t).powf(decay);
        let tone = ((TAU * f1 * t + p1).sin() * 0.55 + (TAU * f2 * t + p2).sin() * 0.3 + (TAU * f3 * t + p3).sin() * 0.15).abs();
        let grain = 0.7 + 0.3 * hash01(seed ^ (i as u32).wrapping_mul(7919));
        let v = (env * tone * grain).clamp(0.02, 1.0);
        painter.line_segment([Pos2::new(x, center - v * amp), Pos2::new(x, center + v * amp)], Stroke::new(1.2_f32, theme::INK));
    }
}

/// Deterministic hash of `x` mapped to `0..=1`.
fn hash01(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x as f32 / u32::MAX as f32
}

// ============================================================================
// Small helpers
// ============================================================================


fn chevron_button(ui: &mut egui::Ui, id: &str, rect: Rect, dir: i8) -> bool {
    let resp = ui.interact(rect, ui.id().with(("osc_chev", id)), Sense::click());
    let color = if resp.hovered() { theme::INK } else { theme::INK_SEC };
    draw_chevron(ui.painter(), rect.center(), dir, color);
    resp.clicked()
}

/// Thin two-stroke chevron (`dir`: `-1` left, `1` right) centred at `c`.
fn draw_chevron(painter: &egui::Painter, c: Pos2, dir: i8, color: Color32) {
    let s = 5.0_f32;
    let d = if dir < 0 { 1.0 } else { -1.0 };
    let pts = vec![Pos2::new(c.x + d * s * 0.5, c.y - s), Pos2::new(c.x - d * s * 0.5, c.y), Pos2::new(c.x + d * s * 0.5, c.y + s)];
    painter.add(egui::Shape::line(pts, Stroke::new(1.2_f32, color)));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Analog oscillator 1 and PCM oscillator 2 in zone 0.
    fn sample() -> NativeUiState {
        let mut st = NativeUiState { active_zone: 0, ..NativeUiState::default() };
        st.local.zones[0].osc1.osc_type = 0;
        st.local.zones[0].osc2.osc_type = 1;
        st
    }

    /// The OSC parameters send the same `SysEx` as the old `draw_osc` edits (same address, encoding).
    #[test]
    fn osc_parameters_send_the_same_sysex_as_the_old_osc_page() {
        let mut st = sample();
        assert_eq!(write(&mut st, false, Param::Pw, -5), dt1_biased(addr_zone(0, 0x20), -5, 64));
        assert_eq!(write(&mut st, false, Param::Fat, 90), dt1_u7(addr_zone(0, 0x24), 90));
        assert_eq!(write(&mut st, false, Param::Detune, 7), dt1_biased(addr_zone(0, 0x7A), 7, 64));
        assert_eq!(write(&mut st, true, Param::Detune, 7), dt1_biased(addr_zone(0, 0x7D), 7, 64));
        assert_eq!(write(&mut st, false, Param::LfoRate, 12), dt1_nib2(addr_lfo(0, 0x01), 12));
        assert_eq!(write(&mut st, true, Param::Formant, 9), dt1_biased(addr_zone(0, 0x39 + 0x34), 9, 64));
        assert_eq!(write(&mut st, false, Param::Level, 100), dt1_u7(addr_zone(0, 0x1B), 100));
        assert_eq!(write(&mut st, true, Param::PitchEnv, -20), dt1_biased(addr_zone(0, 0x17 + 0x34), -20, 64));
        assert_eq!(st.local.zones[0].osc1.pw, -5);
        assert_eq!(st.local.zones[0].osc1.fat, 90);
        assert_eq!(st.local.zones[0].osc2.formant, 9);
        assert_eq!(st.local.zones[0].osc1.lfo.rate, 12);
    }

    /// The pitch envelope sends the same bytes as the old `draw_env_card` (A/D/R nibbles, S as 7 bit).
    #[test]
    fn pitch_envelope_fields_send_the_same_sysex_as_the_old_envelope() {
        let mut st = sample();
        assert_eq!(env_write(&mut st, false, EnvField::Attack, 14), dt1_nib2(addr_env(0, 0x00), 14));
        assert_eq!(env_write(&mut st, false, EnvField::Decay, 40), dt1_nib2(addr_env(0, 0x02), 40));
        assert_eq!(env_write(&mut st, false, EnvField::Sustain, 94), dt1_u7(addr_env(0, 0x04), 94));
        assert_eq!(env_write(&mut st, true, EnvField::Release, 52), dt1_nib2(addr_env(0, 0x34 + 5), 52));
    }

    /// Dragging a graph node back onto its own position keeps the envelope.
    #[test]
    fn envelope_graph_round_trips() {
        let e = EnvState { attack: 14, decay: 62, sustain: 94, release: 52 };
        let (_, nodes) = kit::env_points(e);
        for (node, p) in nodes.into_iter().enumerate() {
            let new = kit::env_drag(e, node, p);
            for f in [EnvField::Attack, EnvField::Decay, EnvField::Sustain, EnvField::Release] {
                assert!((env_field(e, f) - env_field(new, f)).abs() <= 1, "node {node} field {f:?}: {} vs {}", env_field(e, f), env_field(new, f));
            }
        }
    }

    /// The modulator sends the same bytes as the old `draw_mod` rings and the patch-common controls.
    #[test]
    fn modulator_and_patch_common_send_the_same_sysex_as_the_old_mod_page() {
        let mut st = sample();
        assert_eq!(mod_write(&mut st, ModParam::OrigLevel, 70), dt1_u7(addr_zone(0, 0x03), 70));
        assert_eq!(mod_write(&mut st, ModParam::EnvRelease, 30), dt1_u7(addr_zone(0, 0x05), 30));
        assert_eq!(mod_write(&mut st, ModParam::Coarse, -12), dt1_biased([0x10, 0x00, 0x00, 0x0D], -12, 64));
        assert_eq!(mod_write(&mut st, ModParam::BendUp, 7), dt1_u7([0x10, 0x00, 0x00, 0x1B], 7));
        assert_eq!(st.local.zones[0].mod_orig_lvl, 70);
        assert_eq!(st.local.coarse_tune, -12);
    }

    /// Every analog wave stays within -1..1 across its cycle.
    #[test]
    fn analog_shapes_stay_in_range() {
        for name in ANALOG_WAVES {
            for i in 0..64 {
                let s = analog_sample(name, i as f32 / 64.0, 0.3, 0.01);
                assert!((-1.01..=1.01).contains(&s), "{name} at {i}: {s}");
            }
        }
    }
}
