//! WG: the selected partial's oscillator. A synth partial shows its wave (SQU or SAW) drawn with
//! its pulse width as the hero, and the PW rings; a PCM partial shows its wave number huge. Rings
//! for coarse, fine and keyfollow, and the LFO, P-ENV and BENDER modes as small segments.

use nih_plug_egui::egui::{self, Align2, Pos2, Rect, Shape, Stroke, Vec2};

use super::page_home::{P1_PCM, P2_PCM};
use super::params::{self as p};
use super::{band, caption, ROW_RING};
use crate::native_ui::card::{ring_row, words, CardUiState};
use crate::native_ui::kit;
use crate::native_ui::page_amp;
use crate::native_ui::theme::{self, font_mono};
use crate::native_ui::typed;
use crate::native_ui::NativeAction;

/// Draw WG inside `content`.
pub fn draw(ui: &mut egui::Ui, content: Rect, st: &mut CardUiState, actions: &mut Vec<NativeAction>) {
    let tone = st.vc1.tone;
    let partial = st.vc1.partial;
    let base = p::partial_base(tone, partial);
    let common = p::common_base(tone);
    let s = usize::from(st.value(&p::C_STRUCTURE.at(common)).min(6));
    let pcm = if partial == 0 { P1_PCM[s] } else { P2_PCM[s] };

    if pcm {
        pcm_hero(ui, content, st, actions, base);
    } else {
        synth_hero(ui, content, st, actions, base);
    }

    let items = [
        ("COARSE", p::P_COARSE.at(base)),
        ("FINE", p::P_FINE.at(base)),
        ("KEYFOLLOW", p::P_KEYFOLLOW.at(base)),
    ];
    let mut rows = items.to_vec();
    if !pcm {
        rows.push(("PW", p::P_PW.at(base)));
        rows.push(("PW VELO", p::P_PW_VELO.at(base)));
        rows.push(("PW AFT", p::P_PW_AFT.at(base)));
    }
    ring_row(ui, "vc1_wg_rings", band(content, 272.0, ROW_RING.slot_height()), ROW_RING, st, actions, &rows);

    if !pcm {
        let lfo = [("PW LFO", p::P_PW_LFO_SEL.at(base)), ("PW LFO DEPTH", p::P_PW_LFO_DEPTH.at(base))];
        ring_row(ui, "vc1_wg_pwlfo", band(content, 412.0, ROW_RING.slot_height()), ROW_RING, st, actions, &lfo);
    }

    // The three modulation modes, as segments on one row.
    let cy = content.top() + 600.0;
    let modes = [("LFO", p::P_LFO_MODE.at(base)), ("P-ENV", p::P_ENV_MODE.at(base)), ("BENDER", p::P_BENDER_MODE.at(base))];
    let mut x = content.left();
    for (i, (label, param)) in modes.into_iter().enumerate() {
        caption(ui, Pos2::new(x, cy - 24.0), label);
        let w = words(ui, &format!("vc1_wg_mode{i}"), Pos2::new(x, cy + 16.0), zerosize_ui::Type::SEGMENT, st, actions, &param);
        x += w.max(240.0) + 80.0;
    }
}

/// A synth partial: the wave segment and the waveform drawn from it and the pulse width.
fn synth_hero(ui: &mut egui::Ui, content: Rect, st: &mut CardUiState, actions: &mut Vec<NativeAction>, base: usize) {
    let painter = ui.painter().clone();
    let wave_p = p::P_WAVE.at(base);
    let square = st.value(&wave_p) == 0;
    caption(ui, Pos2::new(content.left(), content.top() + 16.0), "WAVE");
    let _ = words(ui, "vc1_wg_wave", Pos2::new(content.left() + 112.0, content.top() + 16.0), zerosize_ui::Type::SEGMENT, st, actions, &wave_p);

    let well = Rect::from_min_max(Pos2::new(content.left(), content.top() + 56.0), Pos2::new(content.right(), content.top() + 232.0));
    let pw = f32::from(st.value(&p::P_PW.at(base))) / 100.0;
    let duty = 0.1 + 0.8 * pw;
    let pts: Vec<Pos2> = wave_points(square, duty)
        .into_iter()
        .map(|(x, y)| Pos2::new(well.left() + x * well.width(), well.bottom() - y * well.height()))
        .collect();
    painter.line_segment([Pos2::new(well.left(), well.bottom()), Pos2::new(well.right(), well.bottom())], Stroke::new(1.0_f32, theme::HAIRLINE));
    painter.add(Shape::line(pts, Stroke::new(1.5_f32, theme::INK)));
    let pw_text = format!("PW {}", st.value(&p::P_PW.at(base)));
    painter.text(Pos2::new(well.right(), content.top() + 16.0), Align2::RIGHT_CENTER, pw_text, font_mono(&painter, 18.0), theme::INK_SEC);
}

/// Two periods of the wave, x and y in 0..=1 (y 1 is high). A square is a pulse of width `duty`;
/// a saw is a ramp with a drop.
fn wave_points(square: bool, duty: f32) -> Vec<(f32, f32)> {
    let mut v = Vec::with_capacity(10);
    for k in 0..2 {
        let x0 = k as f32 * 0.5;
        if square {
            v.extend([(x0, 0.0), (x0, 1.0), (x0 + 0.5 * duty, 1.0), (x0 + 0.5 * duty, 0.0), (x0 + 0.5, 0.0)]);
        } else {
            v.extend([(x0, 0.0), (x0 + 0.5, 1.0), (x0 + 0.5, 0.0)]);
        }
    }
    v
}

/// A PCM partial: the wave number huge (1–128, shown from 1).
fn pcm_hero(ui: &mut egui::Ui, content: Rect, st: &mut CardUiState, actions: &mut Vec<NativeAction>, base: usize) {
    let painter = ui.painter().clone();
    caption(ui, Pos2::new(content.left(), content.top() + 16.0), "PCM WAVE");
    let param = p::P_PCM.at(base);
    let value = i32::from(st.value(&param));
    let hit = Rect::from_min_size(Pos2::new(content.left(), content.top() + 48.0), Vec2::new(400.0, 184.0));
    let loaded = st.reference_value(&param).map_or(0, i32::from);
    let d = page_amp::drag_value(ui, "vc1_pcm", hit, value, 0, 127, loaded);
    // The wave is drawn and typed as 1..=128.
    let label = |v: i32| (v + 1).to_string();
    let numeral = Pos2::new(content.left(), content.top() + 140.0);
    let at = kit::numeral_rect(&painter, numeral, Align2::LEFT_CENTER, &label(value), 160.0);
    let typed_value = page_amp::numeral_entry(ui, "vc1_pcm", at, value, (0, 127), &label, d.double_clicked);
    let new = typed_value.or(d.value);
    if let Some(v) = new {
        st.set(actions, param.offset, v as u8);
    }
    let shown = new.unwrap_or(value);
    let color = if d.dragging { theme::ACCENT } else { theme::INK };
    if !typed::is_open(ui.ctx(), page_amp::drag_key(ui, "vc1_pcm")) {
        painter.text(numeral, Align2::LEFT_CENTER, label(shown), font_mono(&painter, 160.0), color);
    }
    caption(ui, Pos2::new(content.left() + 440.0, content.top() + 120.0), "1 TO 128");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_ui::card::sample_state;
    use crate::native_ui::typed::harness::{click, enter, text, Screen};
    use nih_plug_egui::egui::Modifiers;
    use vxt_engine::card_sysex::Model;

    /// The PCM hero's content rect, and the wave's value field's point on the drawn numeral.
    fn content() -> Rect {
        Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 400.0))
    }

    fn numeral_point() -> Pos2 {
        Pos2::new(content().left() + 40.0, content().top() + 140.0)
    }

    /// Typing `1` into the PCM wave's field and pressing Enter writes wave 0: the field reads the wave as
    /// it is drawn, 1..=128.
    #[test]
    fn typing_the_pcm_wave_writes_the_wave_it_reads() {
        let mut s = Screen::new();
        let mut st = sample_state(Model::Vc1, |_| 50);
        let mut actions = Vec::new();
        let param = p::P_PCM.at(PCM_BASE);
        s.frame(vec![], Modifiers::NONE, |ui| pcm_hero(ui, content(), &mut st, &mut actions, PCM_BASE));
        s.frame(click(numeral_point(), Modifiers::NONE), Modifiers::NONE, |ui| pcm_hero(ui, content(), &mut st, &mut actions, PCM_BASE));
        s.frame(click(numeral_point(), Modifiers::NONE), Modifiers::NONE, |ui| pcm_hero(ui, content(), &mut st, &mut actions, PCM_BASE));
        assert!(actions.is_empty(), "the double-click sends nothing");
        s.frame(vec![text("1")], Modifiers::NONE, |ui| pcm_hero(ui, content(), &mut st, &mut actions, PCM_BASE));
        s.frame(vec![enter()], Modifiers::NONE, |ui| pcm_hero(ui, content(), &mut st, &mut actions, PCM_BASE));
        assert_eq!(st.value(&param), 0, "typed 1 is wave 0");
        assert!(!actions.is_empty(), "the wave is written to the card");
    }

    /// The base of the partial the PCM test edits.
    const PCM_BASE: usize = 0;

    /// Alt-click on the PCM wave returns it to the reference byte the card loaded with, not to 0.
    #[test]
    fn alt_click_returns_the_pcm_wave_to_the_loaded_byte() {
        let mut s = Screen::new();
        let mut st = sample_state(Model::Vc1, |_| 40);
        let mut actions = Vec::new();
        let param = p::P_PCM.at(PCM_BASE);
        st.set(&mut actions, param.offset, 90);
        actions.clear();
        s.frame(vec![], Modifiers::NONE, |ui| pcm_hero(ui, content(), &mut st, &mut actions, PCM_BASE));
        s.frame(click(numeral_point(), Modifiers::ALT), Modifiers::ALT, |ui| pcm_hero(ui, content(), &mut st, &mut actions, PCM_BASE));
        assert_eq!(st.value(&param), 40);
        assert!(!actions.is_empty(), "the reset is sent to the card");
    }
}
