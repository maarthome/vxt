//! The LV2 UI C ABI, written out here for the same reason as `lv2_sys`: no bindings crate.

use std::ffi::{c_char, c_int, c_void};

use crate::lv2_sys::Feature;

pub type UiHandle = *mut c_void;
/// For an X11 UI this is the window id, widened to a pointer.
pub type UiWidget = *mut c_void;
pub type UiController = *mut c_void;

pub type UiWriteFunction = Option<
	unsafe extern "C" fn(controller: UiController, port_index: u32, buffer_size: u32, port_protocol: u32, buffer: *const c_void),
>;

/// `LV2UI_Descriptor`.
#[repr(C)]
pub struct UiDescriptor {
	pub uri: *const c_char,
	pub instantiate: Option<
		unsafe extern "C" fn(
			descriptor: *const UiDescriptor,
			plugin_uri: *const c_char,
			bundle_path: *const c_char,
			write_function: UiWriteFunction,
			controller: UiController,
			widget: *mut UiWidget,
			features: *const *const Feature,
		) -> UiHandle,
	>,
	pub cleanup: Option<unsafe extern "C" fn(ui: UiHandle)>,
	pub port_event:
		Option<unsafe extern "C" fn(ui: UiHandle, port_index: u32, buffer_size: u32, format: u32, buffer: *const c_void)>,
	pub extension_data: Option<unsafe extern "C" fn(uri: *const c_char) -> *const c_void>,
}

/// `LV2UI_Idle_Interface`: the host calls `idle` from its own thread, which is where port writes
/// have to happen.
#[repr(C)]
pub struct UiIdleInterface {
	pub idle: Option<unsafe extern "C" fn(ui: UiHandle) -> c_int>,
}
