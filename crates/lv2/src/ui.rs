//! The X11 editor: upstream's own HD pages hosted in an LV2 X11UI.
//!
//! Rather than redraw them, this reuses `vxt_plugin::native_ui` — the HOME, PATCHES, OSC, FILTER,
//! AMP, FX and MATRIX pages the standalone shows — and gives it an egui window of its own,
//! parented into the host's. The pages talk to the engine directly through the instance-access
//! feature, which is how they reach the same `EngineHandle` the audio side is using; parameter
//! moves go back out as ordinary control-port writes, queued here and flushed on the host's
//! thread in `idle`.
//!
//! Hosts: jalv (so the Zynthian) and anything else that offers `instance-access`. MOD-UI does not
//! use X11 UIs at all; the pi-Stomp gets the MOD GUI in the bundle's `modgui/` instead.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use baseview::gl::{GlConfig, Profile};
use baseview::{Size, WindowOpenOptions, WindowScalePolicy};
use egui_baseview::{EguiWindow, GraphicsConfig, Queue, egui};
use raw_window_handle::{HasRawWindowHandle, RawWindowHandle, XlibWindowHandle};
use vxt_engine::controllers::Controller;
use vxt_engine::{CardMode, SynthCatalog};
use vxt_plugin::controller::ControllerEdit;
use vxt_plugin::gain::{Gain, GainEdit};
use vxt_plugin::native_ui::{self, EngineInfo, EngineLight, Level, NativeAction, NativeUiState};

use crate::lv2_sys::Feature;
use crate::lv2ui_sys::{UiController, UiDescriptor, UiHandle, UiIdleInterface, UiWidget, UiWriteFunction};
use crate::{
	EngineSlot, Meters, PORT_BEAM, PORT_C1, PORT_INPUT_LEVEL, PORT_OUTPUT_LEVEL, Plugin, STATUS_COMPILING,
	STATUS_FAILED, STATUS_READY,
};

const UI_URI: &CStr = c"https://github.com/maarthome/vxt#x11ui";
const UI_PARENT_URI: &CStr = c"http://lv2plug.in/ns/extensions/ui#parent";
const INSTANCE_ACCESS_URI: &CStr = c"http://lv2plug.in/ns/ext/instance-access";
const UI_IDLE_URI: &CStr = c"http://lv2plug.in/ns/extensions/ui#idleInterface";

/// The editor upstream draws at this logical size; `native_ui::draw` lays out to it, against
/// zerosize-ui's CANVAS_W and CANVAS_H. Taken from upstream rather than written out, because it
/// has changed once already: it was 640x480, upstream doubled it, and a rect half the size the
/// pages lay themselves out for drew every row on top of the one above it.
const UI_W: f64 = vxt_plugin::EDITOR_SIZE.0 as f64;
const UI_H: f64 = vxt_plugin::EDITOR_SIZE.1 as f64;

/// How far the scale may be pushed by hand before it stops helping.
const MIN_ZOOM: f32 = 0.75;
const MAX_ZOOM: f32 = 6.0;
/// What the + and - keys and buttons move the scale by.
const ZOOM_STEP: f32 = 0.25;

/// Levels then controllers, in the order the editor wants them.
const CONTROL_COUNT: usize = 7;

/// Decibel range of the two level ports, matching `vxt.ttl`.
const LEVEL_DB: f32 = 12.0;

/// What the editor thread and the LV2 thread share.
struct Shared {
	slot: Arc<EngineSlot>,
	meters: Arc<Meters>,
	/// The values the host last sent, as `[input, output, c1, c2, pad_x, pad_y, beam]`.
	controls: Mutex<[f32; CONTROL_COUNT]>,
	/// Port writes the editor has asked for, flushed in `idle` on the host's thread.
	writes: Mutex<Vec<(u32, f32)>>,
}

impl Shared {
	fn control(&self, slot: usize) -> f32 {
		self.controls.lock().map_or(0.0, |c| c[slot])
	}

	fn queue_write(&self, index: u32, value: f32) {
		if let Ok(mut writes) = self.writes.lock() {
			writes.push((index, value));
		}
		// Show the move at once rather than waiting for the host to echo it back.
		let slot = (index - PORT_INPUT_LEVEL) as usize;
		if let Ok(mut controls) = self.controls.lock()
			&& slot < CONTROL_COUNT
		{
			controls[slot] = value;
		}
	}

	/// What the screens show about the engine in their status line.
	fn engine_info(&self) -> EngineInfo {
		let status = Meters::get(&self.meters.status);
		let speed = Meters::get(&self.meters.speed);
		let dropouts = Meters::get(&self.meters.dropouts);
		let light = if (status - STATUS_READY).abs() < 0.5 {
			if dropouts > 0.0 { EngineLight::Warn } else { EngineLight::Ready }
		} else if (status - STATUS_FAILED).abs() < 0.5 {
			EngineLight::Warn
		} else {
			EngineLight::Busy
		};
		let levels = [Gain::Input, Gain::Output].map(|g| {
			let db = self.control(if matches!(g, Gain::Input) { 0 } else { 1 });
			Level { normalized: (db + LEVEL_DB) / (2.0 * LEVEL_DB), default: 0.5, text: format!("{db:.1} dB") }
		});
		let controllers = [0, 1, 2, 3, 4].map(|i| self.control(i + 2).clamp(0.0, 127.0) as u8);
		// While the status port says compiling, the boot port carries that progress, so the
		// COMPILING pill shows the same figure a host's own readout does.
		let compiling =
			((status - STATUS_COMPILING).abs() < 0.5).then(|| Meters::get(&self.meters.boot));
		EngineInfo {
			light,
			summary: format!("speed {speed:.2}x · dropouts {dropouts:.0}"),
			levels,
			controllers,
			compiling,
		}
	}

	/// Carry out what the screens asked for.
	fn apply(&self, actions: Vec<NativeAction>) {
		for action in actions {
			match action {
				NativeAction::MidiRaw(bytes) => {
					if let Ok(guard) = self.slot.engine.lock()
						&& let Some(engine) = guard.as_ref()
					{
						engine.send_midi_raw(bytes);
					}
				}
				NativeAction::Panic => {
					if let Ok(guard) = self.slot.engine.lock()
						&& let Some(engine) = guard.as_ref()
					{
						for channel in 0..16u8 {
							engine.send_midi_raw(vec![0xB0 | channel, 123, 0]);
						}
					}
				}
				NativeAction::Gain(GainEdit::Set(gain, normalized)) => {
					let index = if matches!(gain, Gain::Input) { PORT_INPUT_LEVEL } else { PORT_OUTPUT_LEVEL };
					self.queue_write(index, normalized.mul_add(2.0 * LEVEL_DB, -LEVEL_DB));
				}
				NativeAction::Controller(ControllerEdit::Set(controller, normalized)) => {
					let slot = Controller::ALL.iter().position(|c| *c == controller).unwrap_or(0) as u32;
					self.queue_write(PORT_C1 + slot, (normalized * 127.0).round().clamp(0.0, 127.0));
				}
				// Begin and End mark a host gesture, which a plain LV2 control port has no notion
				// of; the LCD skin, the setup window and the mute hints belong to the standalone.
				_ => {}
			}
		}
	}
}

/// Editor-side state, owned by the egui window.
struct Editor {
	shared: Arc<Shared>,
	state: NativeUiState,
	catalog: Option<Arc<SynthCatalog>>,
	/// `None` keeps the editor filling the window; `Some` is a scale the user chose.
	zoom: Option<f32>,
	show_setup: bool,
}

/// The editor is laid out in points against a 640x480 design, and every size in it — type, key
/// caps, knob rings, the envelope and wave graphs — is in those units. Left alone, a bigger
/// window just shows more background: the drawing keeps its pixel size and reads as small, which
/// is what the first build looked like.
///
/// Two things fix that together. The window's size sets egui's points-per-pixel, so the whole
/// editor grows as one and text grows with it; and the editor is then given the *whole* window
/// rather than a 640x480 box inside it, so whatever room is left over after the type is legible
/// goes to the pages — the graphs and knob rows stretch into it instead of sitting in a border.
///
/// The scale that makes 640x480 fill the window is the largest that keeps all of it on screen,
/// so it is the default: biggest readable text. A smaller scale set by hand (the setup panel,
/// Ctrl −, or `VXT_UI_ZOOM`) trades type size for layout area and makes the drawings larger
/// again. That trade is the only one there is: both come out of the same pixels.
fn apply_scale(ctx: &egui::Context, zoom: Option<f32>) -> egui::Rect {
	let points_per_pixel = ctx.pixels_per_point();
	let window = ctx.screen_rect();
	let pixels = window.size() * points_per_pixel;
	let fit = (pixels.x / UI_W as f32).min(pixels.y / UI_H as f32);
	let wanted = zoom.unwrap_or(fit).clamp(MIN_ZOOM, MAX_ZOOM);
	if (wanted - points_per_pixel).abs() > 0.005 {
		ctx.set_pixels_per_point(wanted);
		ctx.request_repaint();
	}
	window
}

/// How long to wait before drawing again while something is happening. `VXT_UI_FPS=30` for a
/// smoother editor on a machine with cores to spare, `VXT_UI_FPS=10` to leave more to the
/// emulator.
fn frame_interval() -> Duration {
	let fps = std::env::var("VXT_UI_FPS").ok().and_then(|v| v.parse::<f64>().ok()).filter(|f| *f >= 1.0).unwrap_or(20.0);
	Duration::from_secs_f64(1.0 / fps.min(60.0))
}

/// How long to wait when nothing is. Redrawing an idle editor is pure cost: on a Pi it is a
/// core taken off the emulator to paint pixels that did not change. The meters still move, so
/// it is a slower rate rather than no rate at all.
fn idle_interval() -> Duration {
	let fps = std::env::var("VXT_UI_IDLE_FPS").ok().and_then(|v| v.parse::<f64>().ok()).filter(|f| *f >= 0.5).unwrap_or(4.0);
	Duration::from_secs_f64(1.0 / fps)
}

/// The status port's number as the setup panel words it.
fn status_name(status: f32) -> &'static str {
	match status as i32 {
		1 => "booting",
		2 => "loading",
		3 => "ready",
		4 => "failed",
		_ => "starting",
	}
}

impl Editor {
	/// Ctrl with `+`, `-` or `0`: bigger, smaller, back to filling the window.
	fn zoom_keys(&mut self, ctx: &egui::Context) {
		let (bigger, smaller, reset) = ctx.input(|i| {
			let held = i.modifiers.ctrl || i.modifiers.command;
			(
				held && (i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals)),
				held && i.key_pressed(egui::Key::Minus),
				held && i.key_pressed(egui::Key::Num0),
			)
		});
		let current = ctx.pixels_per_point();
		if reset {
			self.zoom = None;
		} else if bigger {
			self.zoom = Some((current + ZOOM_STEP).min(MAX_ZOOM));
		} else if smaller {
			self.zoom = Some((current - ZOOM_STEP).max(MIN_ZOOM));
		}
	}

	/// The gear in the status line. The standalone opens its own setup window there; in a plugin
	/// the host owns the parameters, so this shows what the LV2 side knows and the scale controls.
	fn setup_panel(&mut self, ctx: &egui::Context) {
		let mut open = self.show_setup;
		let scale = ctx.pixels_per_point();
		let fitting = self.zoom.is_none();
		let mut zoom = self.zoom;
		let package = self.shared.slot.package().map_or_else(|| "none found".to_owned(), |p| p.display().to_string());
		let meters = Arc::clone(&self.shared.meters);
		let slot = Arc::clone(&self.shared.slot);
		let card = slot.card();
		egui::Window::new("VXT setup")
			.open(&mut open)
			.collapsible(false)
			.resizable(false)
			.default_width(440.0)
			.show(ctx, |ui| {
				ui.label("PACKAGE");
				ui.label(&package);
				ui.horizontal(|ui| {
					if ui.button("Restart engine").clicked() {
						slot.restart(card);
					}
					ui.label("set it in ~/.local/share/VXT Emulator/config.txt or VXT_PACKAGE");
				});
				ui.separator();

				ui.label("V-CARD");
				ui.horizontal(|ui| {
					for (label, mode) in [("V-Synth", CardMode::VSynth), ("VC-1", CardMode::Vc1), ("VC-2", CardMode::Vc2)] {
						if ui.selectable_label(card == mode, label).clicked() && card != mode {
							slot.restart(mode);
						}
					}
					ui.label("reboots the emulator");
				});
				ui.separator();

				let auto = slot.auto_fill();
				let fill = slot.current_fill();
				ui.label("BUFFER");
				ui.horizontal(|ui| {
					if ui.selectable_label(auto, "Auto").clicked() {
						slot.set_auto_fill(true);
					}
					for (label, frames) in [("93 ms", 4096_usize), ("46 ms", 2048), ("23 ms", 1024), ("12 ms", 512)] {
						if ui.selectable_label(!auto && fill == frames, label).clicked() {
							slot.set_auto_fill(false);
							slot.request_fill(frames);
						}
					}
				});
				let blocked = slot.blocked_fill();
				ui.label(format!(
					"Now {fill} frames, {:.0} ms.{}",
					fill as f64 * 1000.0 / 44_100.0,
					if blocked > 0 {
						format!(" {blocked} ran dry, so auto stays above it; pick Auto again to let it retry.")
					} else {
						" Auto walks down while nothing drops out and steps up the moment something does.".to_owned()
					}
				));
				ui.separator();

				ui.label("ENGINE");
				ui.label(format!(
					"Status {} · boot {:.0}% · speed {:.2}x · dropouts {:.0}",
					status_name(Meters::get(&meters.status)),
					Meters::get(&meters.boot),
					Meters::get(&meters.speed),
					Meters::get(&meters.dropouts),
				));
				ui.label("Speed is the emulator against the hardware's 240 MHz CPU. Below 1.0 it cannot keep up.");
				ui.separator();
				ui.horizontal(|ui| {
					ui.label(format!("Scale {scale:.2}x"));
					if ui.button("−").clicked() {
						zoom = Some((scale - ZOOM_STEP).max(MIN_ZOOM));
					}
					if ui.button("+").clicked() {
						zoom = Some((scale + ZOOM_STEP).min(MAX_ZOOM));
					}
					if ui.selectable_label(fitting, "Fit window").clicked() {
						zoom = None;
					}
				});
				ui.label("Ctrl + and Ctrl − do the same, Ctrl 0 goes back to filling the window.");
				ui.label("VXT_UI_SCALE sets the size the editor opens at, VXT_UI_ZOOM a fixed scale.");
				ui.separator();
				ui.label("Not in the plugin: SKIN and BACKLIGHT (the LCD skin is the standalone's), DAW SYNC (the host's transport is not wired to the synth yet) and UPDATES (a plugin does not check for its own releases).");
			});
		self.zoom = zoom;
		self.show_setup = open;
	}

	/// Carry out the screens' actions, keeping the ones the editor itself owns.
	fn dispatch(&mut self, actions: Vec<NativeAction>) {
		let mut engine_actions = Vec::with_capacity(actions.len());
		for action in actions {
			match action {
				NativeAction::ToggleSetup => self.show_setup = !self.show_setup,
				other => engine_actions.push(other),
			}
		}
		self.shared.apply(engine_actions);
	}

	fn frame(&mut self, ctx: &egui::Context) {
		let screen = apply_scale(ctx, self.zoom);
		// VXT_UI_DEBUG=1 prints what native_ui is being handed. It lays its pages out against
		// fixed metrics and absolute font sizes, so it wants a rect of 640x480 points: wider
		// and the rows spread out under small text, narrower and they overlap under full-size
		// text. The first frames are the interesting ones, before the scale settles.
		if std::env::var_os("VXT_UI_DEBUG").is_some() {
			static FRAME: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
			let n = FRAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
			if n < 6 {
				eprintln!(
					"VXT UI frame {n}: ppp {:.3}, screen_rect {:.1}x{:.1} pt, passed {:.1}x{:.1} pt (want {UI_W}x{UI_H})",
					ctx.pixels_per_point(),
					ctx.screen_rect().width(),
					ctx.screen_rect().height(),
					screen.width(),
					screen.height(),
				);
			}
		}
		self.zoom_keys(ctx);
		let pointer_down = ctx.input(|i| i.pointer.any_down());

		// Pull what the engine has, if it is running.
		let mut incoming = None;
		if let Ok(guard) = self.shared.slot.engine.lock()
			&& let Some(engine) = guard.as_ref()
		{
			if self.catalog.is_none() {
				self.catalog = engine.synth_catalog();
			}
			// The generation the pages have already drawn. Passing anything older makes the
			// engine clone the whole synth state again, every frame, with its lock held.
			incoming = engine.synth_state(self.state.engine_generation);
		}
		// Nothing new from the synth and no one touching the editor: draw slowly.
		let busy = incoming.is_some() || pointer_down || ctx.input(|i| !i.events.is_empty());
		self.state.sync_from_engine(incoming, pointer_down);
		self.state.engine = self.shared.engine_info();

		let mut actions = Vec::new();
		egui::CentralPanel::default().frame(egui::Frame::NONE).show(ctx, |ui| {
			// backdrop: nothing paints behind the editor here, unlike the standalone's 3D
			// background, so the editor draws its own. setup: false keeps the body drawn
			// under this fork's own SETUP panel, as it was before upstream added the flag.
			let (acts, _body) =
				native_ui::draw(ui, screen, &mut self.state, self.catalog.as_deref(), true, false);
			actions = acts;
		});
		self.dispatch(actions);
		if self.show_setup {
			self.setup_panel(ctx);
		}

		// The engine's screen state changes on its own, so keep asking for frames — but no
		// faster than needed: every frame here is a core the emulator is not getting.
		ctx.request_repaint_after(if busy { frame_interval() } else { idle_interval() });
	}
}

/// The handle the host holds.
struct Ui {
	shared: Arc<Shared>,
	window: Option<baseview::WindowHandle>,
	write: UiWriteFunction,
	controller: UiController,
}

/// The host's window, wrapped so baseview can parent to it.
struct ParentWindow(std::ffi::c_ulong);

// SAFETY: the handle describes the X11 window the host passed as the ui:parent feature, which is
// valid for as long as the UI lives.
unsafe impl HasRawWindowHandle for ParentWindow {
	fn raw_window_handle(&self) -> RawWindowHandle {
		let mut handle = XlibWindowHandle::empty();
		handle.window = self.0;
		RawWindowHandle::Xlib(handle)
	}
}

/// What to ask the X server for.
///
/// Two things in baseview's default are more than a Pi can give. It wants OpenGL 3.2 core, and
/// the Pi 5's V3D driver stops at 3.1 (`glxinfo -B`: "Max core profile version: 3.1", GLSL
/// 1.40); and it wants an sRGB-capable framebuffer with alpha, depth and stencil. Either one
/// makes GLX answer GLXBadFBConfig, and baseview panics before the editor draws a pixel.
///
/// So: 3.1, colour only. egui draws flat 2D and needs no depth, stencil or multisampling, and
/// it does its own gamma when the framebuffer is not sRGB. `VXT_UI_GL=3.3` and the two flags
/// below put any of it back on a machine whose driver is happier.
fn gl_config() -> GlConfig {
	let version = std::env::var("VXT_UI_GL").ok().and_then(|v| {
		let (major, minor) = v.split_once('.')?;
		Some((major.trim().parse().ok()?, minor.trim().parse().ok()?))
	});
	let env_on = |name: &str| std::env::var(name).is_ok_and(|v| v != "0" && !v.eq_ignore_ascii_case("false"));
	GlConfig {
		version: version.unwrap_or((3, 1)),
		profile: if env_on("VXT_UI_GL_COMPAT") { Profile::Compatibility } else { Profile::Core },
		red_bits: 8,
		green_bits: 8,
		blue_bits: 8,
		alpha_bits: 0,
		depth_bits: 0,
		stencil_bits: 0,
		samples: None,
		srgb: env_on("VXT_UI_GL_SRGB"),
		double_buffer: true,
		vsync: false,
	}
}

unsafe extern "C" fn instantiate(
	_descriptor: *const UiDescriptor,
	_plugin_uri: *const c_char,
	_bundle_path: *const c_char,
	write_function: UiWriteFunction,
	controller: UiController,
	widget: *mut UiWidget,
	features: *const *const Feature,
) -> UiHandle {
	let mut parent: Option<std::ffi::c_ulong> = None;
	let mut instance: *mut c_void = std::ptr::null_mut();
	if !features.is_null() {
		let mut i = 0;
		loop {
			// SAFETY: the host's feature array is NULL-terminated.
			let feature = unsafe { *features.add(i) };
			if feature.is_null() {
				break;
			}
			// SAFETY: a non-null entry points at a feature the host owns for this call.
			let feature = unsafe { &*feature };
			if !feature.uri.is_null() {
				// SAFETY: a feature's URI is a NUL-terminated string.
				let uri = unsafe { CStr::from_ptr(feature.uri) };
				if uri == UI_PARENT_URI {
					parent = Some(feature.data as usize as std::ffi::c_ulong);
				} else if uri == INSTANCE_ACCESS_URI {
					instance = feature.data;
				}
			}
			i += 1;
		}
	}

	let Some(parent) = parent.filter(|p| *p != 0) else {
		eprintln!("VXT LV2 UI: the host gave no ui:parent window");
		return std::ptr::null_mut();
	};
	if instance.is_null() {
		eprintln!("VXT LV2 UI: this editor needs the instance-access feature, which the host did not offer");
		return std::ptr::null_mut();
	}

	// SAFETY: instance-access hands back the LV2_Handle of our own DSP instance, which is the
	// `Plugin` this crate allocated in its `instantiate`.
	let plugin = unsafe { &*instance.cast::<Plugin>() };
	let (slot, meters) = plugin.ui_links();

	let shared = Arc::new(Shared {
		slot,
		meters,
		controls: Mutex::new([0.0, 0.0, 0.0, 0.0, 64.0, 64.0, 0.0]),
		writes: Mutex::new(Vec::new()),
	});

	let editor = Editor {
		shared: Arc::clone(&shared),
		state: NativeUiState::default(),
		catalog: None,
		zoom: std::env::var("VXT_UI_ZOOM").ok().and_then(|v| v.parse::<f32>().ok()).filter(|z| *z > 0.0),
		show_setup: false,
	};

	// VXT_UI_SCALE is the size the window asks the host for, in editors: 1.0 is the editor's own
	// 1280x960, 0.75 is 960x720. Hosts are free to ignore it and resize, which the scaling above
	// then follows. The default is 1.0 now that the editor is 1280x960 rather than 640x480.
	let open_scale = std::env::var("VXT_UI_SCALE").ok().and_then(|v| v.parse::<f64>().ok()).filter(|s| *s > 0.0).unwrap_or(1.0);
	let options = WindowOpenOptions {
		title: "VXT Emulator".to_owned(),
		size: Size::new(UI_W * open_scale, UI_H * open_scale),
		scale: WindowScalePolicy::ScaleFactor(1.0),
		gl_config: Some(gl_config()),
	};

	let window = EguiWindow::open_parented(
		&ParentWindow(parent),
		options,
		GraphicsConfig::default(),
		editor,
		|ctx: &egui::Context, _queue: &mut Queue, _editor: &mut Editor| {
			// The context setup the other editors do, in their order. The kit's skin sets the
			// widgets' colours and egui's own visuals and metrics, which native_ui's pages lay
			// themselves out against: without it the knob rows sit on top of each other and the
			// navigation line runs together. The fonts bind the zerosize-ui families native_ui
			// measures text in; egui panics on the first family nothing is bound to.
			native_ui::theme::SKIN.install(ctx);
			ctx.style_mut(|style| {
				style.visuals.panel_fill = egui::Color32::from_rgb(0x17, 0x19, 0x1d);
				style.visuals.window_fill = egui::Color32::from_rgb(0x22, 0x25, 0x2b);
			});
			ctx.set_fonts(vxt_plugin::skin::fonts());
			// This editor has its own zoom keys, so egui's built-in keyboard zoom stays off.
			vxt_plugin::window_scale::configure(ctx);
		},
		|ctx: &egui::Context, _queue: &mut Queue, editor: &mut Editor| editor.frame(ctx),
	);

	let handle = match window.raw_window_handle() {
		RawWindowHandle::Xlib(h) => h.window as usize,
		RawWindowHandle::Xcb(h) => h.window as usize,
		_ => {
			eprintln!("VXT LV2 UI: the window baseview opened is not an X11 window");
			return std::ptr::null_mut();
		}
	};
	// SAFETY: the host gives a valid place to put the widget.
	unsafe { *widget = handle as UiWidget };

	let ui = Box::new(Ui { shared, window: Some(window), write: write_function, controller });
	Box::into_raw(ui).cast()
}

unsafe extern "C" fn cleanup(handle: UiHandle) {
	if handle.is_null() {
		return;
	}
	// SAFETY: the handle `instantiate` returned, given back exactly once.
	let mut ui = unsafe { Box::from_raw(handle.cast::<Ui>()) };
	if let Some(window) = ui.window.as_mut() {
		window.close();
	}
	drop(ui);
}

unsafe extern "C" fn port_event(handle: UiHandle, port_index: u32, buffer_size: u32, format: u32, buffer: *const c_void) {
	if handle.is_null() || buffer.is_null() || format != 0 || buffer_size != 4 {
		return;
	}
	// SAFETY: the handle `instantiate` returned.
	let ui = unsafe { &*handle.cast::<Ui>() };
	// SAFETY: format 0 with a size of four bytes is a float, as the UI extension specifies.
	let value = unsafe { *buffer.cast::<f32>() };
	if (PORT_INPUT_LEVEL..=PORT_BEAM).contains(&port_index)
		&& let Ok(mut controls) = ui.shared.controls.lock()
	{
		controls[(port_index - PORT_INPUT_LEVEL) as usize] = value;
	}
}

unsafe extern "C" fn idle(handle: UiHandle) -> c_int {
	if handle.is_null() {
		return 1;
	}
	// SAFETY: the handle `instantiate` returned. The host calls this on its own thread, which is
	// the only thread allowed to write ports.
	let ui = unsafe { &*handle.cast::<Ui>() };
	let Some(write) = ui.write else { return 0 };
	let Ok(mut writes) = ui.shared.writes.lock() else { return 0 };
	for (index, value) in writes.drain(..) {
		// SAFETY: the host's write function, given four bytes of float in protocol 0.
		unsafe { write(ui.controller, index, 4, 0, (&raw const value).cast()) };
	}
	0
}

static IDLE_INTERFACE: UiIdleInterface = UiIdleInterface { idle: Some(idle) };

unsafe extern "C" fn extension_data(uri: *const c_char) -> *const c_void {
	if uri.is_null() {
		return std::ptr::null();
	}
	// SAFETY: the host passes a NUL-terminated URI.
	if unsafe { CStr::from_ptr(uri) } == UI_IDLE_URI {
		return std::ptr::from_ref(&IDLE_INTERFACE).cast();
	}
	std::ptr::null()
}

/// Read-only, and its only pointer is to a `'static` C string.
struct SyncUiDescriptor(UiDescriptor);
// SAFETY: every field is a function pointer or a pointer to a `'static` C string.
unsafe impl Sync for SyncUiDescriptor {}

static UI_DESCRIPTOR: SyncUiDescriptor = SyncUiDescriptor(UiDescriptor {
	uri: UI_URI.as_ptr(),
	instantiate: Some(instantiate),
	cleanup: Some(cleanup),
	port_event: Some(port_event),
	extension_data: Some(extension_data),
});

/// The LV2 UI entry point.
#[unsafe(no_mangle)]
pub extern "C" fn lv2ui_descriptor(index: u32) -> *const UiDescriptor {
	if index == 0 { std::ptr::from_ref(&UI_DESCRIPTOR.0) } else { std::ptr::null() }
}
