//! The editor window's scale. Each skin is laid out at a fixed design size (see
//! [`crate::editor_size`]); the window may be any multiple of it, kept at the skin's aspect ratio,
//! and the whole UI is zoomed to fill it. Hosts cannot resize the window themselves (nih-plug
//! reports it as fixed), so a grip in the window's bottom-right corner asks the host for a new
//! size. The window's size is part of the saved plugin state, so the scale is too; the scale a drag
//! settles on is also kept for new instances (see `crate::settings`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "window sizes are a few thousand logical px, and scales are clamped positive"
)]

use std::sync::Arc;

use nih_plug_egui::egui::{self, Color32, CursorIcon, Id, Pos2, Rect, Sense, Stroke, Ui, Vec2};
use nih_plug_egui::EguiState;

use crate::skin::layout::SkinMode;

/// The smallest scale the grip goes down to on the LCD skin's panel.
pub const MIN_SCALE: f32 = 0.6;
/// The largest scale the grip goes up to on the LCD skin's panel.
pub const MAX_SCALE: f32 = 2.5;
/// The HD skin's range: its canvas is the UI kit's 1280 × 960, twice the 640 × 480 screen it
/// was, so the same windows (384 × 288 up to 1600 × 1200) are half the scale.
pub const HD_MIN_SCALE: f32 = MIN_SCALE / 2.0;
pub const HD_MAX_SCALE: f32 = MAX_SCALE / 2.0;

/// The scale range of a skin laid out at `design`: [`HD_MIN_SCALE`]..=[`HD_MAX_SCALE`] for the
/// HD canvas, [`MIN_SCALE`]..=[`MAX_SCALE`] otherwise.
#[must_use]
pub fn scale_range(design: (u32, u32)) -> (f32, f32) {
    if design == crate::EDITOR_SIZE { (HD_MIN_SCALE, HD_MAX_SCALE) } else { (MIN_SCALE, MAX_SCALE) }
}
/// How far a saved size's aspect ratio may be from the skin's before it is not taken as a scale.
const ASPECT_TOLERANCE: f32 = 0.02;
/// The grip's square, in design points.
const GRIP: f32 = 16.0;

/// The scale `skin` opens at, and the grip's double-click returns to: the HD canvas at 62.5 %
/// (800 x 600), the LCD skin's wide panel at two thirds (1040 x 381), so it fits beside a DAW.
#[must_use]
pub const fn default_scale(skin: SkinMode) -> f32 {
    match skin {
        SkinMode::Hd => 0.625,
        SkinMode::Lcd => 2.0 / 3.0,
    }
}

/// The window size, in logical points, for `design` at `scale`.
#[must_use]
pub fn scaled_size(design: (u32, u32), scale: f32) -> (u32, u32) {
    let (min, max) = scale_range(design);
    let scale = scale.clamp(min, max);
    ((design.0 as f32 * scale).round() as u32, (design.1 as f32 * scale).round() as u32)
}

/// The scale a window of `window` points has over `design`, or `None` when the window is not the
/// design's shape or is outside the scale range (a size left behind by another skin or build).
#[must_use]
pub fn scale_of(window: (u32, u32), design: (u32, u32)) -> Option<f32> {
    let sx = window.0 as f32 / design.0 as f32;
    let sy = window.1 as f32 / design.1 as f32;
    let shaped = (sx - sy).abs() <= ASPECT_TOLERANCE * sx.max(sy);
    let scale = f32::midpoint(sx, sy);
    // A rounded size can sit a hair outside the range it was made from.
    let (min, max) = scale_range(design);
    let in_range = (min - 0.005..=max + 0.005).contains(&scale);
    (shaped && in_range).then_some(scale.clamp(min, max))
}

/// The largest scale at which `design` fits in `window`: used when the window is not the design's
/// shape (a host that refused a resize), so the panel is shown whole, with spare space around it.
#[must_use]
pub fn fit_scale(window: (u32, u32), design: (u32, u32)) -> f32 {
    let sx = window.0 as f32 / design.0 as f32;
    let sy = window.1 as f32 / design.1 as f32;
    sx.min(sy).max(0.1)
}

/// The scale shown for the editor's current window and `skin`: the window's scale over the
/// skin's design size, or the scale that fits the design in it when the window is another shape.
#[must_use]
pub fn current_scale(state: &EguiState, skin: SkinMode) -> f32 {
    let design = crate::editor_size(skin);
    scale_of(state.size(), design).unwrap_or_else(|| fit_scale(state.size(), design))
}

/// Where the panel of `design` size (in points) sits in a `screen` zoomed to fit it: centred.
#[must_use]
pub fn panel_rect(screen: Rect, design: (u32, u32)) -> Rect {
    let size = Vec2::new(design.0 as f32, design.1 as f32);
    Rect::from_center_size(screen.center(), size.min(screen.size()))
}

/// The scale that puts the window's bottom-right corner under a pointer at `pointer` logical
/// points from the window's top-left: the mean of the two axes, so a diagonal drag follows the
/// pointer and a drag along one edge still resizes.
#[must_use]
pub fn scale_for_pointer(pointer: Vec2, design: (u32, u32)) -> f32 {
    let sx = pointer.x / design.0 as f32;
    let sy = pointer.y / design.1 as f32;
    let (min, max) = scale_range(design);
    f32::midpoint(sx, sy).clamp(min, max)
}

/// Zoom the UI so the skin's design size fills the window. Called once per frame, before drawing.
/// The new factor takes effect at once, and the pass is asked to be laid out again, so the frame
/// shown is laid out for the window it is drawn into (not the previous one).
pub fn apply_zoom(ctx: &egui::Context, state: &EguiState, skin: SkinMode) {
    let scale = current_scale(state, skin);
    if (ctx.zoom_factor() - scale).abs() > 1e-4 {
        ctx.options_mut(|options| options.zoom_factor = scale);
        ctx.request_discard("window scale changed");
    }
}

/// The zoom the current pass is laid out at: its pixels per point over the display's own. Unlike
/// `Context::zoom_factor`, it does not change when a zoom is set in the middle of a pass.
fn pass_zoom(ctx: &egui::Context) -> f32 {
    let pixels_per_point = ctx.input(|i| i.pixels_per_point);
    match ctx.input(|i| i.viewport().native_pixels_per_point) {
        Some(native) if native > 0.0 => pixels_per_point / native,
        _ => pixels_per_point / ctx.zoom_factor(),
    }
}

/// Settings for a window that scales by its own grip: egui's keyboard zoom would zoom the UI
/// without resizing the window, so it is turned off.
pub fn configure(ctx: &egui::Context) {
    ctx.options_mut(|options| options.zoom_with_keyboard = false);
}

/// The resize grip in the bottom-right corner of `ui`'s rect. Dragging it asks the host for a
/// window at the scale under the pointer; a double-click asks for the skin's default scale.
///
/// Returns the scale the user settled on: at the end of a drag (not on every frame of it) or on a
/// double-click, and `None` otherwise.
pub fn resize_grip(ui: &mut Ui, editor_state: &Arc<EguiState>, skin: SkinMode) -> Option<f32> {
    let corner = ui.max_rect().max;
    let rect = Rect::from_min_max(corner - Vec2::splat(GRIP), corner);
    let id = Id::new("vxt_resize_grip");
    let response = ui.interact(rect, id, Sense::click_and_drag());
    let design = crate::editor_size(skin);

    let wanted = if response.double_clicked() {
        Some(default_scale(skin))
    } else if response.dragged() {
        // Pointer positions are in this pass's zoomed points; the window is sized in logical points.
        // The pass's own zoom may already be the new one set earlier in the pass, so it is taken
        // from the pass's pixels per point over the native ones.
        let ctx = ui.ctx();
        let zoom = pass_zoom(ctx);
        response.interact_pointer_pos().map(|pos| scale_for_pointer(pos.to_vec2() * zoom, design))
    } else {
        None
    };
    if let Some(scale) = wanted {
        let size = scaled_size(design, scale);
        if size != editor_state.size() {
            editor_state.set_requested_size(size);
        }
        if response.dragged() {
            ui.ctx().data_mut(|data| data.insert_temp(id, scale));
        }
    }
    let settled = if response.double_clicked() {
        wanted
    } else if response.drag_stopped() {
        // The scale of the drag's last frame (the pointer may be gone on the release frame); none
        // when the drag asked for no size.
        ui.ctx().data_mut(|data| data.remove_temp::<f32>(id))
    } else {
        None
    };

    let response = response.on_hover_cursor(CursorIcon::ResizeNwSe);
    let alpha = if response.hovered() || response.dragged() { 150 } else { 70 };
    paint_grip(ui, rect, Color32::from_white_alpha(alpha));
    settled
}

/// Three short diagonal lines in the corner, like a window's size box.
fn paint_grip(ui: &Ui, rect: Rect, color: Color32) {
    let painter = ui.painter();
    let corner = rect.max - Vec2::splat(3.0);
    for step in [4.0_f32, 8.0, 12.0] {
        painter.line_segment(
            [Pos2::new(corner.x - step, corner.y), Pos2::new(corner.x, corner.y - step)],
            Stroke::new(1.0_f32, color),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DESIGN: (u32, u32) = crate::EDITOR_SIZE;

    #[test]
    fn the_design_size_is_scale_one() {
        assert!(scale_of(DESIGN, DESIGN).is_some_and(|s| (s - 1.0).abs() < 1e-6));
        assert_eq!(scaled_size(DESIGN, 1.0), DESIGN);
    }

    #[test]
    fn a_scaled_size_reads_back_as_its_scale() {
        for scale in [HD_MIN_SCALE, 0.5, 0.625, 0.75, 1.0, HD_MAX_SCALE] {
            let size = scaled_size(DESIGN, scale);
            let back = scale_of(size, DESIGN).expect("a scaled size has a scale");
            assert!((back - scale).abs() < 0.005, "{scale} came back as {back}");
        }
    }

    #[test]
    fn a_size_of_another_shape_or_out_of_range_has_no_scale() {
        assert_eq!(scale_of((760, 700), DESIGN), None);
        assert_eq!(scale_of(scaled_size(DESIGN, 1.0), (1200, 600)), None);
        assert_eq!(scale_of((DESIGN.0 * 4, DESIGN.1 * 4), DESIGN), None);
        assert_eq!(scale_of((DESIGN.0 / 4, DESIGN.1 / 4), DESIGN), None);
    }

    #[test]
    fn a_window_of_another_shape_shows_the_whole_panel_centred() {
        // The LCD skin's wide window holding the HD screen: fitted by height, centred across.
        let scale = fit_scale((1560, 572), DESIGN);
        assert!((scale - 572.0 / DESIGN.1 as f32).abs() < 1e-6);
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1560.0, 572.0) / scale);
        let panel = panel_rect(screen, DESIGN);
        assert!((panel.width() - DESIGN.0 as f32).abs() < 1e-3 && (panel.height() - DESIGN.1 as f32).abs() < 1e-3);
        assert!((panel.center().x - screen.center().x).abs() < 1e-3 && panel.top().abs() < 1e-3);
        // A window of the design's shape: the panel is the whole screen.
        let exact = Rect::from_min_size(Pos2::ZERO, Vec2::new(DESIGN.0 as f32, DESIGN.1 as f32));
        assert_eq!(panel_rect(exact, DESIGN), exact);
    }

    #[test]
    fn the_pointer_scale_follows_a_diagonal_drag_and_stops_at_the_ends() {
        let at = |scale: f32| Vec2::new(DESIGN.0 as f32 * scale, DESIGN.1 as f32 * scale);
        assert!((scale_for_pointer(at(0.75), DESIGN) - 0.75).abs() < 1e-4);
        assert!((scale_for_pointer(at(0.1), DESIGN) - HD_MIN_SCALE).abs() < 1e-6);
        assert!((scale_for_pointer(at(9.0), DESIGN) - HD_MAX_SCALE).abs() < 1e-6);
        // Dragging only to the right still grows the window.
        let right = Vec2::new(DESIGN.0 as f32 * 1.2, DESIGN.1 as f32);
        assert!(scale_for_pointer(right, DESIGN) > 1.05);
        // The LCD skin's panel keeps the wider range.
        let lcd = crate::editor_size(SkinMode::Lcd);
        let lcd_at = |scale: f32| Vec2::new(lcd.0 as f32 * scale, lcd.1 as f32 * scale);
        assert!((scale_for_pointer(lcd_at(9.0), lcd) - MAX_SCALE).abs() < 1e-6);
        assert!((scale_for_pointer(lcd_at(0.1), lcd) - MIN_SCALE).abs() < 1e-6);
    }

    /// Dragging the grip asks for sizes as it goes but settles on a scale only at the release.
    #[test]
    fn the_grip_settles_on_a_scale_when_the_drag_ends() {
        use egui::{Event, PointerButton, RawInput};
        let ctx = egui::Context::default();
        let state = EguiState::from_size(DESIGN.0, DESIGN.1);
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(DESIGN.0 as f32, DESIGN.1 as f32));
        let button = |pos: Pos2, pressed: bool| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        let frame = |events: Vec<Event>| {
            let input = RawInput { screen_rect: Some(screen), events, ..RawInput::default() };
            let mut settled = None;
            let _ = ctx.run(input, |ctx| {
                egui::CentralPanel::default().frame(egui::Frame::NONE).show(ctx, |ui| {
                    settled = settled.or(resize_grip(ui, &state, SkinMode::Hd));
                });
            });
            settled
        };
        let grip = Pos2::new(DESIGN.0 as f32 - 4.0, DESIGN.1 as f32 - 4.0);
        let target = Pos2::new(DESIGN.0 as f32 * 0.75, DESIGN.1 as f32 * 0.75);
        let halfway = Pos2::new(DESIGN.0 as f32 * 0.9, DESIGN.1 as f32 * 0.9);
        assert_eq!(frame(vec![Event::PointerMoved(grip)]), None);
        assert_eq!(frame(vec![button(grip, true)]), None);
        assert_eq!(frame(vec![Event::PointerMoved(halfway)]), None, "no scale while dragging");
        assert_eq!(frame(vec![Event::PointerMoved(target)]), None, "no scale while dragging");
        let settled = frame(vec![button(target, false)]).expect("the release settles a scale");
        assert!((settled - 0.75).abs() < 0.01, "{settled}");
        assert_eq!(frame(vec![Event::PointerMoved(grip)]), None);
    }

    #[test]
    fn the_ui_is_zoomed_to_the_window_scale() {
        let ctx = egui::Context::default();
        let state = EguiState::from_size(scaled_size(DESIGN, 0.75).0, scaled_size(DESIGN, 0.75).1);
        // The zoom is set at once, within the pass that asked for it, and that pass is laid out
        // again (`Context::run` runs a second pass) at the new zoom.
        let passes = std::cell::Cell::new(0_u32);
        let first_zoom = std::cell::Cell::new(0.0_f32);
        let run = |state: &EguiState| {
            let _ = ctx.run(egui::RawInput::default(), |ctx| {
                apply_zoom(ctx, state, SkinMode::Hd);
                if passes.get() == 0 {
                    first_zoom.set(ctx.zoom_factor());
                }
                passes.set(passes.get() + 1);
            });
        };
        run(&state);
        assert!((ctx.zoom_factor() - 0.75).abs() < 0.005);
        assert_eq!(passes.get(), 2, "the pass that changed the zoom is discarded and run again");
        assert!((first_zoom.get() - 0.75).abs() < 0.005, "the new zoom applies in the same pass");
        // A window of another shape: the design is fitted inside it.
        run(&EguiState::from_size(1560, 572));
        assert!((ctx.zoom_factor() - 572.0 / DESIGN.1 as f32).abs() < 1e-4);
        // A window already at the zoom needs no second pass.
        passes.set(0);
        run(&EguiState::from_size(1560, 572));
        assert_eq!(passes.get(), 1);
    }
}
