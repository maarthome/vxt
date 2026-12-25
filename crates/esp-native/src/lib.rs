// SPDX-License-Identifier: GPL-3.0-only
//! Native ESP engine: gearmulator's C++ `esp::Dispatcher` (interpreter plus asmjit kernels)
//! behind a safe wrapper with the board-facing methods of `esp_dsp::Esp`.
//!
//! Upstream: <https://github.com/dsp56300/gearmulator>, `source/ronaldo/custom_chips/esp`,
//! commit `39caafa2c8ff1681d312a2991a919d8f35aa91ab`. The sources are vendored under
//! `upstream/` together with asmjit (see `README.md`).
//!
//! ```no_run
//! use esp_native::{Compile, Engine, NativeEsp};
//!
//! let mut esp = NativeEsp::new(19, Engine::Native, Compile::Background).unwrap();
//! esp.set_external_clock(true);
//! esp.run_frame(esp_native::FRAME_CLOCKS);
//! ```

#![allow(unsafe_code, reason = "this crate is the FFI boundary; every unsafe block carries a SAFETY comment")]

use std::ffi::{c_char, c_int, c_void};
use std::fmt;
use std::ptr::NonNull;

/// DSP clocks per sample on the board.
pub const FRAME_CLOCKS: u32 = 768;

/// How clocks are executed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    /// The C++ interpreter (bit-exact reference), no kernels.
    Interpreter,
    /// Interpreter, switching to asmjit kernels once a program is stable. A program whose cores
    /// share state within a frame (GRAM slots, coefficient registers, varOffset, mailbox, DINT
    /// latches) stays on the lockstep interpreter: upstream's kernel schedule is not exact for it.
    Native,
}

/// Where kernels are compiled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compile {
    /// On the calling thread. Deterministic timing; used by the differential replay.
    Synchronous,
    /// On the chip's worker thread. The output does not depend on compile speed.
    Background,
}

/// One IRQ pin transition in the last frame, with the DSP clock it happened at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DintEdge {
    pub cycle: u32,
    pub before: u8,
    pub after: u8,
}

/// Kernel bookkeeping of the native engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Statistics {
    /// Frames run by the interpreter.
    pub interpreted: u64,
    /// Frames run by a kernel.
    pub native: u64,
    /// Compile requests.
    pub compiles: u64,
    /// Kernels installed.
    pub adopted: u64,
    /// Compiles that produced no kernel.
    pub failed: u64,
    /// Frames of `native` run by a second-tier kernel (`upstream/esp/esp_specialize.h`).
    pub specialized: u64,
    /// Second-tier compile requests.
    pub specialized_compiles: u64,
    /// Machine code bytes of the last second-tier kernel.
    pub specialized_code: u64,
    /// State slots the last second-tier kernel takes as constant.
    pub specialized_constants: u64,
}

/// Error from [`NativeEsp::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The ERAM size is not one the boards use (0, 17, 18 or 19).
    UnsupportedEram(u32),
    /// The chip state image was rejected; the code is the one `esp_native_import_image` returned.
    BadImage(u32),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedEram(lg2) => write!(f, "unsupported ERAM size 2^{lg2} (expected 0, 17, 18 or 19)"),
            Self::BadImage(code) => {
                let reason = match code {
                    1 => "unsupported version",
                    2 => "ERAM size mismatch",
                    3 => "empty or short header",
                    4 => "length mismatch or more than eight DINT edges",
                    _ => "unknown error",
                };
                write!(f, "chip state image rejected: {reason} (code {code})")
            }
        }
    }
}

impl std::error::Error for Error {}

type ReceiveClosure = Box<dyn FnMut(u8) -> i32 + Send>;

/// One native ESP chip.
pub struct NativeEsp {
    raw: NonNull<ffi::EspNativeChip>,
    lg2_eram: u32,
    // Owned here so the pointer handed to C stays valid until the registration is replaced
    // or the chip is destroyed (Drop runs before the fields are dropped).
    receive: Option<Box<ReceiveClosure>>,
}

// SAFETY: the chip owns all of its state; the only thread besides the caller is the compile
// worker, which the C++ destructor joins. Nothing in the wrapper is shared by reference, so
// moving the handle to another thread is sound. `!Sync` is kept (raw pointer).
#[allow(unsafe_code)]
unsafe impl Send for NativeEsp {}

impl NativeEsp {
    /// A chip with `2^lg2_eram` words of delay memory (0 for no ERAM, 17, 18 or 19).
    pub fn new(lg2_eram: u32, engine: Engine, compile: Compile) -> Result<Self, Error> {
        let engine = c_int::from(engine == Engine::Native);
        let background = c_int::from(compile == Compile::Background);
        // SAFETY: plain C ABI constructor; a null return is handled below.
        let raw = unsafe { ffi::esp_native_create(lg2_eram, engine, background) };
        NonNull::new(raw).map(|raw| Self { raw, lg2_eram, receive: None }).ok_or(Error::UnsupportedEram(lg2_eram))
    }

    /// The 2^19-word board configuration with kernels compiled in the background.
    pub fn esp19() -> Self {
        Self::new(19, Engine::Native, Compile::Background).expect("19 is a supported ERAM size")
    }

    /// The ERAM size this chip was created with (log2 of its word count).
    pub const fn lg2_eram(&self) -> u32 {
        self.lg2_eram
    }

    pub fn reset(&mut self) {
        // SAFETY: raw is valid until Drop; the call only touches the chip.
        unsafe { ffi::esp_native_reset(self.raw.as_ptr()) }
    }

    /// Host-bus write (MCU side), between frames.
    pub fn host_write(&mut self, address: u32, value: u8) {
        // SAFETY: raw is valid until Drop.
        unsafe { ffi::esp_native_host_write(self.raw.as_ptr(), address, value) }
    }

    pub fn host_read(&self, address: u32) -> u8 {
        // SAFETY: raw is valid until Drop; read-only call.
        unsafe { ffi::esp_native_host_read(self.raw.as_ptr(), address) }
    }

    pub fn read_host_reg(&self) -> u32 {
        // SAFETY: raw is valid until Drop; read-only call.
        unsafe { ffi::esp_native_read_host_reg(self.raw.as_ptr()) }
    }

    pub fn write_pmem(&mut self, byte_address: u16, value: u8) {
        // SAFETY: raw is valid until Drop.
        unsafe { ffi::esp_native_write_pmem(self.raw.as_ptr(), byte_address, value) }
    }

    pub fn write_pmem32(&mut self, word_index: u16, value: u32) {
        // SAFETY: raw is valid until Drop.
        unsafe { ffi::esp_native_write_pmem32(self.raw.as_ptr(), word_index, value) }
    }

    pub fn config(&self, index: u32) -> u8 {
        // SAFETY: raw is valid until Drop; read-only call.
        unsafe { ffi::esp_native_config(self.raw.as_ptr(), index) }
    }

    pub fn set_external_clock(&mut self, present: bool) {
        // SAFETY: raw is valid until Drop.
        unsafe { ffi::esp_native_set_external_clock(self.raw.as_ptr(), c_int::from(present)) }
    }

    pub fn set_dint_frame_cycles(&mut self, cycles: u32) {
        // SAFETY: raw is valid until Drop.
        unsafe { ffi::esp_native_set_dint_frame_cycles(self.raw.as_ptr(), cycles) }
    }

    pub fn set_eram_compression(&mut self, compress: bool) {
        // SAFETY: raw is valid until Drop.
        unsafe { ffi::esp_native_set_eram_compression(self.raw.as_ptr(), c_int::from(compress)) }
    }

    pub fn set_inhibit_fast_path(&mut self, enable: bool) {
        // SAFETY: raw is valid until Drop.
        unsafe { ffi::esp_native_set_inhibit_fast_path(self.raw.as_ptr(), c_int::from(enable)) }
    }

    /// Installs the receive-input provider, called once per operand slot per clock.
    pub fn set_receive_input(&mut self, input: impl FnMut(u8) -> i32 + Send + 'static) {
        let boxed: Box<ReceiveClosure> = Box::new(Box::new(input));
        let ctx: *mut c_void = std::ptr::from_ref::<ReceiveClosure>(&*boxed).cast_mut().cast();
        // SAFETY: raw is valid until Drop; ctx points into `boxed`, which is stored in
        // self.receive below and is not moved or dropped while C holds the registration.
        unsafe { ffi::esp_native_set_receive(self.raw.as_ptr(), receive_trampoline, ctx) };
        // The previous closure is dropped only after C has been pointed at the new one.
        self.receive = Some(boxed);
    }

    pub fn clear_receive_input(&mut self) {
        // SAFETY: raw is valid until Drop.
        unsafe { ffi::esp_native_clear_receive(self.raw.as_ptr()) };
        self.receive = None;
    }

    pub fn write_gram(&mut self, value: i32, offset: u8) {
        // SAFETY: raw is valid until Drop.
        unsafe { ffi::esp_native_write_gram(self.raw.as_ptr(), value, offset) }
    }

    pub fn read_gram(&self, offset: u8) -> i32 {
        // SAFETY: raw is valid until Drop; read-only call.
        unsafe { ffi::esp_native_read_gram(self.raw.as_ptr(), offset) }
    }

    /// `core` is 0 or 1.
    pub fn write_iram(&mut self, core: u32, value: i32, offset: u8) {
        // SAFETY: raw is valid until Drop.
        unsafe { ffi::esp_native_write_iram(self.raw.as_ptr(), core, value, offset) }
    }

    /// `core` is 0 or 1.
    pub fn read_iram(&self, core: u32, offset: u8) -> i32 {
        // SAFETY: raw is valid until Drop; read-only call.
        unsafe { ffi::esp_native_read_iram(self.raw.as_ptr(), core, offset) }
    }

    /// Runs one complete board audio frame in a single FFI call: `run_program(clocks)`, read the
    /// 8 DAC taps (`0xa0..0xae`) and 8 DMA return taps (`0x90..0x9e`) left-justified, write the 8
    /// input words (`0x20..0x2e`, zeros when `in_words` is `None`) and optional external stereo
    /// inputs (`0x10..0x12`), `sync()`, and drain/count DINT `(edges, falls)`.
    pub fn run_audio_frame(
        &mut self,
        clocks: u32,
        in_words: Option<&[i32; 8]>,
        ext_in: Option<&[i32; 2]>,
    ) -> ([i32; 8], [i32; 8], u64, u64) {
        let mut dac_outs = [0i32; 8];
        let mut dma_outs = [0i32; 8];
        let mut edges = 0u64;
        let mut falls = 0u64;
        let in_ptr = in_words.map_or(std::ptr::null(), |a| a.as_ptr());
        let ext_ptr = ext_in.map_or(std::ptr::null(), |a| a.as_ptr());
        // SAFETY: raw is valid until Drop; output arrays and counters are stack-allocated with exact sizes.
        unsafe {
            ffi::esp_native_run_audio_frame(
                self.raw.as_ptr(),
                clocks,
                in_ptr,
                ext_ptr,
                dac_outs.as_mut_ptr(),
                dma_outs.as_mut_ptr(),
                &raw mut edges,
                &raw mut falls,
            );
        }
        (dac_outs, dma_outs, edges, falls)
    }

    /// [`run_audio_frame`](Self::run_audio_frame) for each frame of `in_words` in a row, in one FFI
    /// call. Returns the DINT `(edges, falls)` of all of them.
    ///
    /// # Panics
    ///
    /// When the slices do not all hold the same number of frames.
    pub fn run_audio_frames(
        &mut self,
        clocks: u32,
        in_words: &[[i32; 8]],
        ext_in: Option<&[[i32; 2]]>,
        dac_outs: &mut [[i32; 8]],
        dma_outs: &mut [[i32; 8]],
    ) -> (u64, u64) {
        let n = in_words.len();
        assert!(dac_outs.len() == n && dma_outs.len() == n && ext_in.is_none_or(|e| e.len() == n), "frame counts differ");
        let frames = u32::try_from(n).expect("a batch of frames fits 32 bits");
        let (mut edges, mut falls) = (0u64, 0u64);
        // SAFETY: raw is valid until Drop; every slice holds `frames` arrays of the size the call uses.
        unsafe {
            ffi::esp_native_run_audio_frames(
                self.raw.as_ptr(),
                frames,
                clocks,
                in_words.as_ptr().cast(),
                ext_in.map_or(std::ptr::null(), |e| e.as_ptr().cast()),
                dac_outs.as_mut_ptr().cast(),
                dma_outs.as_mut_ptr().cast(),
                &raw mut edges,
                &raw mut falls,
            );
        }
        (edges, falls)
    }

    /// Runs `clocks` DSP clocks. Follow with [`sync`](Self::sync) before reading outputs.
    pub fn run_program(&mut self, clocks: u32) {
        // SAFETY: raw is valid until Drop. The receive trampoline may run inside this call;
        // the closure it calls is owned by self, which is borrowed mutably here.
        unsafe { ffi::esp_native_run_program(self.raw.as_ptr(), clocks) }
    }

    pub fn sync(&mut self) {
        // SAFETY: raw is valid until Drop.
        unsafe { ffi::esp_native_sync(self.raw.as_ptr()) }
    }

    /// One board sample: `run_program(clocks)` then `sync()`.
    pub fn run_frame(&mut self, clocks: u32) {
        self.run_program(clocks);
        self.sync();
    }

    pub fn read_dint(&self) -> u8 {
        // SAFETY: raw is valid until Drop; read-only call.
        unsafe { ffi::esp_native_read_dint(self.raw.as_ptr()) }
    }

    /// The DINT edges of the last frame.
    pub fn dint_edges(&self) -> Vec<DintEdge> {
        // SAFETY: raw is valid until Drop; read-only call.
        let count = unsafe { ffi::esp_native_dint_edge_count(self.raw.as_ptr()) };
        (0..count)
            .map(|i| {
                let mut out = [0u32; 3];
                // SAFETY: i < count; out has room for the three fields.
                unsafe { ffi::esp_native_dint_edge(self.raw.as_ptr(), i, out.as_mut_ptr()) };
                DintEdge { cycle: out[0], before: out[1] as u8, after: out[2] as u8 }
            })
            .collect()
    }

    /// Takes the DINT edges of the last frame, clearing them.
    pub fn drain_dint_edges(&mut self) -> Vec<DintEdge> {
        let edges = self.dint_edges();
        // SAFETY: raw is valid until Drop.
        unsafe { ffi::esp_native_drain_dint_edges(self.raw.as_ptr()) };
        edges
    }

    pub fn inhibited_frames(&self) -> u64 {
        // SAFETY: raw is valid until Drop; read-only call.
        unsafe { ffi::esp_native_inhibited_frames(self.raw.as_ptr()) }
    }

    pub fn statistics(&self) -> Statistics {
        let mut out = [0u64; 9];
        // SAFETY: raw is valid until Drop; out has room for the nine counters.
        unsafe { ffi::esp_native_stats(self.raw.as_ptr(), out.as_mut_ptr()) };
        Statistics {
            interpreted: out[0],
            native: out[1],
            compiles: out[2],
            adopted: out[3],
            failed: out[4],
            specialized: out[5],
            specialized_compiles: out[6],
            specialized_code: out[7],
            specialized_constants: out[8],
        }
    }

    /// Full state dump in the reference harness's text format (see `shim/esp_native.cpp`).
    pub fn dump_state(&self, frame: u32, clocks: u32) -> String {
        let mut buf = vec![0u8; 1 << 16];
        loop {
            // SAFETY: raw is valid until Drop; buf is writable for buf.len() bytes.
            let needed = unsafe {
                ffi::esp_native_dump_state(self.raw.as_ptr(), frame, clocks, buf.as_mut_ptr().cast::<c_char>(), buf.len())
            };
            if needed < buf.len() {
                buf.truncate(needed);
                return String::from_utf8_lossy(&buf).into_owned();
            }
            buf.resize(needed + 1, 0);
        }
    }

    /// The kernel gate's last decision: the probe's counts and whether the core-major schedule
    /// matches lockstep for that frame (empty before the first decision).
    pub fn gate_report(&self) -> String {
        let mut buf = vec![0u8; 1 << 12];
        loop {
            // SAFETY: raw is valid until Drop; buf is writable for buf.len() bytes.
            let needed = unsafe { ffi::esp_native_gate_report(self.raw.as_ptr(), buf.as_mut_ptr().cast::<c_char>(), buf.len()) };
            if needed < buf.len() {
                buf.truncate(needed);
                return String::from_utf8_lossy(&buf).into_owned();
            }
            buf.resize(needed + 1, 0);
        }
    }

    /// The complete chip state in the layout of `esp_dsp::image` (version 1).
    pub fn export_image(&self) -> Vec<u8> {
        let mut buf = vec![0u8; 4 << 20];
        loop {
            // SAFETY: raw is valid until Drop; buf is writable for buf.len() bytes.
            let needed = unsafe { ffi::esp_native_export_image(self.raw.as_ptr(), buf.as_mut_ptr(), buf.len()) };
            let needed = (needed != usize::MAX).then_some(needed).expect("upstream keeps at most eight DINT edges");
            if needed <= buf.len() {
                buf.truncate(needed);
                return buf;
            }
            buf.resize(needed, 0);
        }
    }

    /// Replaces the chip state with `image`. On error the chip is not usable as a copy of the
    /// image; discard it or import a valid image again.
    ///
    /// # Errors
    /// [`Error::BadImage`] with the code of the shim check that failed (see `shim/esp_native.h`).
    pub fn import_image(&mut self, image: &[u8]) -> Result<(), Error> {
        // SAFETY: raw is valid until Drop; the C side reads at most image.len() bytes from image.
        let code = unsafe { ffi::esp_native_import_image(self.raw.as_ptr(), image.as_ptr(), image.len()) };
        if code == 0 { Ok(()) } else { Err(Error::BadImage(code.unsigned_abs())) }
    }
}

impl Drop for NativeEsp {
    fn drop(&mut self) {
        // SAFETY: raw came from esp_native_create and is destroyed exactly once, here.
        unsafe { ffi::esp_native_destroy(self.raw.as_ptr()) }
    }
}

extern "C" fn receive_trampoline(ctx: *mut c_void, operand: u8) -> i32 {
    // SAFETY: ctx is the address of the boxed closure registered by set_receive_input. That
    // box is owned by the NativeEsp that made the registration and is alive whenever C calls
    // back (the C side is only entered from methods taking &mut self).
    let closure = unsafe { &mut *ctx.cast::<ReceiveClosure>() };
    closure(operand)
}

#[allow(unsafe_code)]
mod ffi {
    use std::ffi::{c_char, c_int, c_void};

    #[repr(C)]
    pub struct EspNativeChip {
        _private: [u8; 0],
    }

    pub type ReceiveFn = extern "C" fn(ctx: *mut c_void, operand: u8) -> i32;

    unsafe extern "C" {
        pub fn esp_native_create(lg2_eram: u32, engine: c_int, background_compile: c_int) -> *mut EspNativeChip;
        pub fn esp_native_destroy(chip: *mut EspNativeChip);
        pub fn esp_native_reset(chip: *mut EspNativeChip);
        pub fn esp_native_host_write(chip: *mut EspNativeChip, address: u32, value: u8);
        pub fn esp_native_host_read(chip: *const EspNativeChip, address: u32) -> u8;
        pub fn esp_native_read_host_reg(chip: *const EspNativeChip) -> u32;
        pub fn esp_native_write_pmem(chip: *mut EspNativeChip, byte_address: u16, value: u8);
        pub fn esp_native_write_pmem32(chip: *mut EspNativeChip, word_index: u16, value: u32);
        pub fn esp_native_config(chip: *const EspNativeChip, index: u32) -> u8;
        pub fn esp_native_set_external_clock(chip: *mut EspNativeChip, present: c_int);
        pub fn esp_native_set_dint_frame_cycles(chip: *mut EspNativeChip, cycles: u32);
        pub fn esp_native_set_eram_compression(chip: *mut EspNativeChip, compress: c_int);
        pub fn esp_native_set_inhibit_fast_path(chip: *mut EspNativeChip, enable: c_int);
        pub fn esp_native_set_receive(chip: *mut EspNativeChip, f: ReceiveFn, ctx: *mut c_void);
        pub fn esp_native_clear_receive(chip: *mut EspNativeChip);
        pub fn esp_native_write_gram(chip: *mut EspNativeChip, value: i32, offset: u8);
        pub fn esp_native_read_gram(chip: *const EspNativeChip, offset: u8) -> i32;
        pub fn esp_native_write_iram(chip: *mut EspNativeChip, core: u32, value: i32, offset: u8);
        pub fn esp_native_read_iram(chip: *const EspNativeChip, core: u32, offset: u8) -> i32;
        pub fn esp_native_run_program(chip: *mut EspNativeChip, clocks: u32);
        pub fn esp_native_sync(chip: *mut EspNativeChip);
        pub fn esp_native_run_audio_frames(
            chip: *mut EspNativeChip,
            frames: u32,
            clocks: u32,
            in_words: *const i32,
            ext_in: *const i32,
            dac_outs: *mut i32,
            dma_outs: *mut i32,
            out_edges: *mut u64,
            out_falls: *mut u64,
        );
        pub fn esp_native_run_audio_frame(
            chip: *mut EspNativeChip,
            clocks: u32,
            in_words: *const i32,
            ext_in: *const i32,
            dac_outs: *mut i32,
            dma_outs: *mut i32,
            out_edges: *mut u64,
            out_falls: *mut u64,
        );
        pub fn esp_native_read_dint(chip: *const EspNativeChip) -> u8;
        pub fn esp_native_dint_edge_count(chip: *const EspNativeChip) -> u32;
        pub fn esp_native_dint_edge(chip: *const EspNativeChip, i: u32, out: *mut u32);
        pub fn esp_native_drain_dint_edges(chip: *mut EspNativeChip);
        pub fn esp_native_inhibited_frames(chip: *const EspNativeChip) -> u64;
        pub fn esp_native_stats(chip: *const EspNativeChip, out: *mut u64);
        pub fn esp_native_gate_report(chip: *const EspNativeChip, buf: *mut c_char, cap: usize) -> usize;
        pub fn esp_native_dump_state(
            chip: *const EspNativeChip,
            frame: u32,
            clocks: u32,
            buf: *mut c_char,
            cap: usize,
        ) -> usize;
        pub fn esp_native_export_image(chip: *const EspNativeChip, buf: *mut u8, cap: usize) -> usize;
        pub fn esp_native_import_image(chip: *mut EspNativeChip, buf: *const u8, len: usize) -> c_int;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_round_trips_and_rejects_a_bad_version() {
        let mut chip = NativeEsp::new(19, Engine::Native, Compile::Synchronous).expect("19 is a supported ERAM size");
        chip.write_gram(5, 3);
        chip.write_pmem32(0, 0x0012_3456);
        chip.run_frame(FRAME_CLOCKS);
        let image = chip.export_image();

        let mut copy = NativeEsp::new(19, Engine::Native, Compile::Synchronous).expect("19 is a supported ERAM size");
        copy.import_image(&image).expect("an exported image imports");
        assert_eq!(copy.export_image(), image, "export, import, export must be byte-identical");

        let mut bad = image.clone();
        bad[0] = 9;
        assert_eq!(copy.import_image(&bad), Err(Error::BadImage(1)));
    }
}
