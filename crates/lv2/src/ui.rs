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
use vxt_engine::{EngineHandle, Status, SynthCatalog};
use vxt_plugin::controller::ControllerEdit;
use vxt_plugin::gain::{Gain, GainEdit};
use vxt_plugin::native_ui::{self, EngineInfo, EngineLight, Level, NativeAction, NativeUiState};

use crate::lv2_sys::Feature;
use crate::lv2ui_sys::{UiController, UiDescriptor, UiHandle, UiIdleInterface, UiWidget, UiWriteFunction};
use crate::{Meters, PORT_BEAM, PORT_C1, PORT_INPUT_LEVEL, PORT_OUTPUT_LEVEL, Plugin, STATUS_FAILED, STATUS_READY};

const UI_URI: &CStr = c"https://github.com/maarthome/vxt#x11ui";
const UI_PARENT_URI: &CStr = c"http://lv2plug.in/ns/extensions/ui#parent";
const INSTANCE_ACCESS_URI: &CStr = c"http://lv2plug.in/ns/ext/instance-access";
const UI_IDLE_URI: &CStr = c"http://lv2plug.in/ns/extensions/ui#idleInterface";

/// The editor upstream draws at this logical size; `native_ui::draw` lays out to it.
const UI_W: f64 = 640.0;
const UI_H: f64 = 480.0;

/// Levels then controllers, in the order the editor wants them.
const CONTROL_COUNT: usize = 7;

/// Decibel range of the two level ports, matching `vxt.ttl`.
const LEVEL_DB: f32 = 12.0;

/// What the editor thread and the LV2 thread share.
struct Shared {
	engine: Arc<Mutex<Option<EngineHandle>>>,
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
		EngineInfo {
			light,
			summary: format!("speed {speed:.2}x · dropouts {dropouts:.0}"),
			levels,
			controllers,
			update: None,
		}
	}

	/// Carry out what the screens asked for.
	fn apply(&self, actions: Vec<NativeAction>) {
		for action in actions {
			match action {
				NativeAction::MidiRaw(bytes) => {
					if let Ok(slot) = self.engine.lock()
						&& let Some(engine) = slot.as_ref()
					{
						engine.send_midi_raw(bytes);
					}
				}
				NativeAction::Panic => {
					if let Ok(slot) = self.engine.lock()
						&& let Some(engine) = slot.as_ref()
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
	seen_generation: u64,
}

impl Editor {
	fn frame(&mut self, ctx: &egui::Context) {
		let pointer_down = ctx.input(|i| i.pointer.any_down());

		// Pull what the engine has, if it is running.
		let mut incoming = None;
		if let Ok(slot) = self.shared.engine.lock()
			&& let Some(engine) = slot.as_ref()
		{
			if self.catalog.is_none() {
				self.catalog = engine.synth_catalog();
			}
			incoming = engine.synth_state(self.seen_generation);
			if matches!(engine.status(), Status::Ready { .. }) {
				self.seen_generation = self.seen_generation.max(1);
			}
		}
		self.state.sync_from_engine(incoming, pointer_down);
		self.state.engine = self.shared.engine_info();

		egui::CentralPanel::default().frame(egui::Frame::NONE).show(ctx, |ui| {
			let rect = ui.max_rect();
			let actions = native_ui::draw(ui, rect, &mut self.state, self.catalog.as_deref());
			self.shared.apply(actions);
		});

		// The engine's screen state changes on its own, so keep asking for frames.
		ctx.request_repaint_after(Duration::from_millis(33));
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

/// The scale the window opens at. `VXT_UI_SCALE=1.5` for a 960x720 editor on a big screen.
fn scale_policy() -> WindowScalePolicy {
	match std::env::var("VXT_UI_SCALE").ok().and_then(|v| v.parse::<f64>().ok()) {
		Some(scale) if scale > 0.0 => WindowScalePolicy::ScaleFactor(scale),
		_ => WindowScalePolicy::SystemScaleFactor,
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
	let (engine, meters) = plugin.ui_links();

	let shared = Arc::new(Shared {
		engine,
		meters,
		controls: Mutex::new([0.0, 0.0, 0.0, 0.0, 64.0, 64.0, 0.0]),
		writes: Mutex::new(Vec::new()),
	});

	let editor = Editor {
		shared: Arc::clone(&shared),
		state: NativeUiState::default(),
		catalog: None,
		seen_generation: 0,
	};

	let options = WindowOpenOptions {
		title: "VXT Emulator".to_owned(),
		size: Size::new(UI_W, UI_H),
		scale: scale_policy(),
		gl_config: Some(gl_config()),
	};

	let window = EguiWindow::open_parented(
		&ParentWindow(parent),
		options,
		GraphicsConfig::default(),
		editor,
		|_ctx: &egui::Context, _queue: &mut Queue, _editor: &mut Editor| {},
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
