//! The pieces of the LV2 C ABI this plugin uses, written out here so the crate needs no
//! bindings crate. Field order and layout follow the LV2 headers exactly; changing either
//! breaks the ABI.

use std::ffi::{c_char, c_void};

pub type LV2Handle = *mut c_void;
pub type Urid = u32;

/// `LV2_Feature` from lv2core.
#[repr(C)]
pub struct Feature {
	pub uri: *const c_char,
	pub data: *mut c_void,
}

/// `LV2_URID_Map` from the urid extension.
#[repr(C)]
pub struct UridMap {
	pub handle: *mut c_void,
	pub map: Option<unsafe extern "C" fn(handle: *mut c_void, uri: *const c_char) -> Urid>,
}

/// `LV2_Descriptor` from lv2core.
#[repr(C)]
pub struct Descriptor {
	pub uri: *const c_char,
	pub instantiate: Option<
		unsafe extern "C" fn(
			descriptor: *const Descriptor,
			sample_rate: f64,
			bundle_path: *const c_char,
			features: *const *const Feature,
		) -> LV2Handle,
	>,
	pub connect_port: Option<unsafe extern "C" fn(instance: LV2Handle, port: u32, data: *mut c_void)>,
	pub activate: Option<unsafe extern "C" fn(instance: LV2Handle)>,
	pub run: Option<unsafe extern "C" fn(instance: LV2Handle, n_samples: u32)>,
	pub deactivate: Option<unsafe extern "C" fn(instance: LV2Handle)>,
	pub cleanup: Option<unsafe extern "C" fn(instance: LV2Handle)>,
	pub extension_data: Option<unsafe extern "C" fn(uri: *const c_char) -> *const c_void>,
}

/// `LV2_Atom`: a size and a type, followed by `size` bytes of body.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Atom {
	pub size: u32,
	pub atom_type: Urid,
}

/// `LV2_Atom_Event`: a time stamp (frames, in the sequence's unit) and an atom.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AtomEvent {
	pub time_frames: i64,
	pub body: Atom,
}

/// `LV2_Atom_Sequence_Body`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AtomSequenceBody {
	pub unit: Urid,
	pub pad: u32,
}

/// `LV2_Atom_Sequence`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AtomSequence {
	pub atom: Atom,
	pub body: AtomSequenceBody,
}

/// Atom bodies are padded to a multiple of eight bytes.
#[must_use]
pub const fn pad_size(size: usize) -> usize {
	(size + 7) & !7
}

pub type StateHandle = *mut c_void;

pub type StateStoreFunction = Option<
	unsafe extern "C" fn(handle: StateHandle, key: Urid, value: *const c_void, size: usize, value_type: Urid, flags: u32) -> u32,
>;

pub type StateRetrieveFunction = Option<
	unsafe extern "C" fn(handle: StateHandle, key: Urid, size: *mut usize, value_type: *mut Urid, flags: *mut u32) -> *const c_void,
>;

/// `LV2_State_Interface`, returned from `extension_data`.
#[repr(C)]
pub struct StateInterface {
	pub save: Option<
		unsafe extern "C" fn(
			instance: LV2Handle,
			store: StateStoreFunction,
			handle: StateHandle,
			flags: u32,
			features: *const *const Feature,
		) -> u32,
	>,
	pub restore: Option<
		unsafe extern "C" fn(
			instance: LV2Handle,
			retrieve: StateRetrieveFunction,
			handle: StateHandle,
			flags: u32,
			features: *const *const Feature,
		) -> u32,
	>,
}

/// `LV2_STATE_IS_POD | LV2_STATE_IS_PORTABLE`: what a saved string is.
pub const STATE_POD_PORTABLE: u32 = 1 | 2;

/// `LV2_STATE_SUCCESS`.
pub const STATE_SUCCESS: u32 = 0;
/// `LV2_STATE_ERR_NO_PROPERTY`.
pub const STATE_ERR_NO_PROPERTY: u32 = 4;
