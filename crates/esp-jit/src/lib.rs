// Native engine for esp-dsp: one Cranelift function per decoded program, running the frame's clock
// loop over the esp-dsp runtime image. Upstream: the Dispatcher of gearmulator's esp.h and the
// native kernels of esp_jit.h, esp_jit_emitter.h, esp_jit_backend.h, esp_core_program.h,
// esp_program.h (commit 39caafa2c8ff1681d312a2991a919d8f35aa91ab,
// https://github.com/dsp56300/gearmulator, source/ronaldo/custom_chips/esp).
// SPDX-License-Identifier: GPL-3.0-only
//! A native engine for the ESP interpreter in `esp-dsp`.
//!
//! [`Dispatcher`] runs frames through a compiled kernel and everything else through the
//! interpreter. A kernel is compiled for one decoded program (the 2 x 1024 program words, as
//! decoded by `esp-dsp`); the coefficient registers, IRAM, GRAM, ERAM and the cores' state live in
//! the runtime image the kernel reads and writes. When a host write changes a program word the next
//! frame compiles a new kernel, synchronously. See `README.md` for the design and the exactness
//! rules.
//!
//! ```no_run
//! use esp_jit::Dispatcher;
//!
//! let mut chip: Dispatcher<19> = Dispatcher::new();
//! chip.set_external_clock(true);
//! chip.write_pmem32(0, 0);
//! chip.run_program(esp_dsp::FRAME_CLOCKS); // compiles, then runs the kernel
//! chip.sync();
//! ```

mod codegen;

use std::ops::{Deref, DerefMut};
use std::time::{Duration, Instant};

use codegen::{Helpers, Meta};
use cranelift_codegen::ir::{AbiParam, types};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};
use esp_dsp::{Esp, FramePlan, Instr, PRAM_WORDS, Runtime};

/// Symbols the compiled code calls.
const CLOCK_SYMBOL: &str = "esp_jit_clock";
const PULSE_SYMBOL: &str = "esp_jit_pulse";
const ERAM_SYMBOL: &str = "esp_jit_eram";

/// The context block a kernel reads its frame from (offsets are taken with `offset_of!`).
#[repr(C)]
pub struct Ctx {
    /// The `Esp<L>` the frame runs on (only the helpers dereference it).
    esp: *mut u8,
    /// The runtime image, `Runtime<L>`.
    rt: *mut u8,
    /// Per-PC metadata of core 0 and core 1.
    meta: [*const Meta; 2],
    /// Scratch word that a non-publishing store is redirected to.
    dummy: *mut u32,
    start: u32,
    end: u32,
    fall: u32,
    rise: u32,
    run: [u8; 2],
    receive: u8,
    cond: u8,
}

/// The entry point of a compiled frame.
type Entry = unsafe extern "C" fn(*mut Ctx);

/// One DSP clock with the interpreter (receive inputs, then `step_clock`). Returns the runtime image.
extern "C" fn clock_helper<const L: u32>(esp: *mut u8, run0: u32, run1: u32) -> *mut u8 {
    // SAFETY: `esp` is the `Esp<L>` that `Kernel::run` borrowed mutably and derived the kernel's
    // pointers from. Every other access during the call goes through the pointer this function
    // returns, so no other reference to the chip is alive here.
    let chip = unsafe { &mut *esp.cast::<Esp<L>>() };
    chip.clock_once([run0 != 0, run1 != 0]);
    chip.runtime_mut() as *mut Runtime<L> as *mut u8
}

/// The IRQ1 pulse check at a pulse edge. Returns the runtime image.
extern "C" fn pulse_helper<const L: u32>(esp: *mut u8, fall: u32, rise: u32) -> *mut u8 {
    // SAFETY: as in `clock_helper`.
    let chip = unsafe { &mut *esp.cast::<Esp<L>>() };
    chip.pulse_edge(fall, rise);
    chip.runtime_mut() as *mut Runtime<L> as *mut u8
}

/// The ERAM controller clock for one cycle that is not idle (`EramRuntime::clock`).
extern "C" fn eram_helper<const L: u32>(rt: *mut u8, field: u32, accept: u32) {
    // SAFETY: `rt` is the runtime image pointer the kernel holds; the helper is the only code
    // running while it is borrowed.
    let rt = unsafe { &mut *rt.cast::<Runtime<L>>() };
    rt.eram.clock(field as u8, accept != 0, true);
}

/// A compiled frame for one program. Owns its code; the kernel is valid for the program
/// generation it was compiled for.
pub struct Kernel<const L: u32> {
    #[allow(dead_code, reason = "owns the compiled code that `entry` points into")]
    module: JITModule,
    entry: Entry,
    meta: Box<[[Meta; PRAM_WORDS]; 2]>,
    dummy: Box<u32>,
    generation: u64,
    /// Instruction bodies generated (distinct words per core, plus the NOP bodies).
    pub bodies: usize,
    /// Machine-code size of the frame function, in bytes.
    pub code_bytes: usize,
    /// Wall-clock time of the compile (IR generation, Cranelift, linking).
    pub compile_time: Duration,
}

impl<const L: u32> Kernel<L> {
    /// Compile the kernel for the program of `esp` (generation `generation`).
    ///
    /// # Errors
    /// Fails when Cranelift cannot target this host or rejects the generated IR.
    pub fn compile(esp: &Esp<L>, generation: u64) -> Result<Self, String> {
        let started = Instant::now();
        let instrs: Box<[[Instr; PRAM_WORDS]; 2]> = Box::new(std::array::from_fn(|c| {
            std::array::from_fn(|pc| *esp.instruction(c, pc))
        }));
        let meta: Box<[[Meta; PRAM_WORDS]; 2]> = Box::new(std::array::from_fn(|c| {
            std::array::from_fn(|pc| Meta::of(&instrs[c][pc]))
        }));

        let mut flags = settings::builder();
        flags.set("opt_level", "speed").map_err(|e| e.to_string())?;
        // The verifier checks every generated function. It is on in tests and debug builds only.
        let verifier = if cfg!(any(test, debug_assertions)) { "true" } else { "false" };
        flags.set("enable_verifier", verifier).map_err(|e| e.to_string())?;
        let isa = cranelift_native::builder()?
            .finish(settings::Flags::new(flags))
            .map_err(|e| e.to_string())?;
        let mut jit = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
        jit.symbol(CLOCK_SYMBOL, clock_helper::<L> as *const u8);
        jit.symbol(PULSE_SYMBOL, pulse_helper::<L> as *const u8);
        jit.symbol(ERAM_SYMBOL, eram_helper::<L> as *const u8);
        let mut module = JITModule::new(jit);

        let ptr = module.target_config().pointer_type();
        let mut with_ptr_ret = module.make_signature();
        with_ptr_ret.params.push(AbiParam::new(ptr));
        with_ptr_ret.params.push(AbiParam::new(types::I32));
        with_ptr_ret.params.push(AbiParam::new(types::I32));
        with_ptr_ret.returns.push(AbiParam::new(ptr));
        let mut eram_sig = module.make_signature();
        eram_sig.params.push(AbiParam::new(ptr));
        eram_sig.params.push(AbiParam::new(types::I32));
        eram_sig.params.push(AbiParam::new(types::I32));
        let mut entry_sig = module.make_signature();
        entry_sig.params.push(AbiParam::new(ptr));

        let helpers = Helpers {
            clock: module.declare_function(CLOCK_SYMBOL, Linkage::Import, &with_ptr_ret).map_err(|e| e.to_string())?,
            pulse: module.declare_function(PULSE_SYMBOL, Linkage::Import, &with_ptr_ret).map_err(|e| e.to_string())?,
            eram: module.declare_function(ERAM_SYMBOL, Linkage::Import, &eram_sig).map_err(|e| e.to_string())?,
        };
        let (id, bodies, code_bytes) = codegen::build::<L>(&mut module, &helpers, &entry_sig, &instrs)?;
        module.finalize_definitions().map_err(|e| e.to_string())?;
        let code = module.get_finalized_function(id);
        // SAFETY: `code` is the finalised function `build` defined with the signature `Entry`
        // (one pointer argument, no result); the module that owns the code is kept in the kernel.
        let entry: Entry = unsafe { std::mem::transmute::<*const u8, Entry>(code) };
        let dummy = Box::new(0u32);
        Ok(Self {
            module,
            entry,
            meta,
            dummy,
            generation,
            bodies,
            code_bytes,
            compile_time: started.elapsed(),
        })
    }

    /// Run one frame (`plan` from `Esp::begin_frame`) on `esp`, the chip this kernel was compiled
    /// for. Leaves the frame cycle at the frame end, as `run_program` does.
    pub fn run(&mut self, esp: &mut Esp<L>, plan: FramePlan) {
        let esp_ptr: *mut Esp<L> = esp;
        let start = esp.runtime().frame_cycle;
        // SAFETY: `esp_ptr` is the chip borrowed mutably for this call; the runtime image lives
        // inside it and does not move. The pointer is re-derived by the helpers after each call.
        let rt = unsafe { (*esp_ptr).runtime_mut() as *mut Runtime<L> as *mut u8 };
        let mut ctx = Ctx {
            esp: esp_ptr.cast(),
            rt,
            meta: [self.meta[0].as_ptr(), self.meta[1].as_ptr()],
            dummy: self.dummy.as_mut() as *mut u32,
            start,
            end: plan.end,
            fall: plan.fall,
            rise: plan.rise,
            run: [u8::from(plan.run[0]), u8::from(plan.run[1])],
            receive: u8::from(plan.receive),
            cond: u8::from(plan.conditional_branches),
        };
        // SAFETY: the kernel was compiled for `Esp<L>` with this program generation (see
        // `Dispatcher::ensure_kernel`); `ctx` lives for the call and every pointer in it is valid.
        unsafe { (self.entry)(&mut ctx) };
    }

    /// The program generation this kernel was compiled for.
    pub fn generation(&self) -> u64 {
        self.generation
    }
}

/// Counters of one dispatcher.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Frames run by a kernel.
    pub kernel_frames: u64,
    /// Frames run by the interpreter (native engine off, clock stopped, output-cleared core, or a
    /// compile failure).
    pub interpreted_frames: u64,
    /// Kernels compiled.
    pub compiles: u64,
    /// Total time spent compiling.
    pub compile_time: Duration,
    /// Instruction bodies and machine-code bytes of the last kernel compiled.
    pub last_bodies: usize,
    pub last_code_bytes: usize,
}

/// The chip with a native engine: `run_program` runs a kernel when one is compiled for the current
/// program, and compiles one first when the program changed. Everything else is `Esp`'s API
/// (through `Deref`), so a host uses it like the interpreter.
pub struct Dispatcher<const L: u32> {
    esp: Esp<L>,
    kernel: Option<Kernel<L>>,
    failed_generation: Option<u64>,
    native: bool,
    stats: Stats,
}

impl<const L: u32> Default for Dispatcher<L> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const L: u32> Dispatcher<L> {
    /// A chip in its power-on state with the native engine on.
    pub fn new() -> Self {
        Self { esp: Esp::new(), kernel: None, failed_generation: None, native: true, stats: Stats::default() }
    }

    /// Selects the native engine (`true`) or the interpreter only (`false`) for later frames.
    pub fn set_native(&mut self, native: bool) {
        self.native = native;
    }

    /// Counters since construction.
    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// The interpreter chip under this dispatcher.
    pub fn esp(&self) -> &Esp<L> {
        &self.esp
    }

    /// Runs `clocks` DSP clocks of the current frame: the kernel when available, else the interpreter.
    pub fn run_program(&mut self, clocks: u32) {
        if self.native
            && let Some(plan) = self.esp.begin_frame(clocks)
            && self.ensure_kernel()
        {
            if let Some(kernel) = self.kernel.as_mut() {
                kernel.run(&mut self.esp, plan);
            }
            self.stats.kernel_frames += 1;
            return;
        }
        self.esp.run_program(clocks);
        self.stats.interpreted_frames += 1;
    }

    /// Compiles a kernel for the current program generation unless one is in place. Returns false
    /// when the program cannot be compiled (the frame then runs in the interpreter).
    fn ensure_kernel(&mut self) -> bool {
        let generation = self.esp.program_generation();
        if self.kernel.as_ref().is_some_and(|k| k.generation == generation) {
            return true;
        }
        if self.failed_generation == Some(generation) {
            return false;
        }
        match Kernel::compile(&self.esp, generation) {
            Ok(kernel) => {
                self.stats.compiles += 1;
                self.stats.compile_time += kernel.compile_time;
                self.stats.last_bodies = kernel.bodies;
                self.stats.last_code_bytes = kernel.code_bytes;
                self.kernel = Some(kernel);
                self.failed_generation = None;
                true
            }
            Err(_) => {
                self.failed_generation = Some(generation);
                self.kernel = None;
                false
            }
        }
    }
}

impl<const L: u32> Deref for Dispatcher<L> {
    type Target = Esp<L>;
    fn deref(&self) -> &Esp<L> {
        &self.esp
    }
}

impl<const L: u32> DerefMut for Dispatcher<L> {
    fn deref_mut(&mut self) -> &mut Esp<L> {
        &mut self.esp
    }
}
