//! The register cache: the guest registers that a block's inline code touches live in Cranelift
//! variables while the block runs, and are written back to the CPU before anything else can read
//! them.
//!
//! The registers are R0–R15, T (SR bit 0, as a 0/1 value), PR, FPUL, and FR0–FR15 of both
//! physical banks (the key says which bank the code addresses). Every other field stays in memory.
//!
//! Per compiled block, the protocol is:
//!
//! * **Entry**: [`RegCache::load_held`] defines every held variable from the CPU.
//! * **Inline code**: [`RegCache::get`] and [`RegCache::set`] read and write the variables.
//! * **Before a helper call, an exit or a chain**: [`RegCache::flush`] stores the dirty registers
//!   (the ones the inline code writes) back to the CPU. T is merged into SR.
//! * **After a helper call**: [`RegCache::load_held`] again, because the helper may have changed
//!   any register it can reach.
//! * **Native loop back-edges**: nothing. The variables stay live through the SSA phis.
//!
//! The held and dirty sets come from a first emission of the block with nothing held, which
//! records every register the inline code reads and writes (see `codegen::compile_block`). An
//! access to a register that is not held goes to memory, so the sets only decide what is cached,
//! never what is computed. A second emission must record exactly the same accesses, which the
//! code generator checks.
//!
//! The invariants a compiled function loads once in its entry block ([`Consts`]) are the CPU
//! pointer, the run's context (which holds the RAM map and the code-page bitmap) and the budgets.
//! They come from the run's [`BlockCtx`], which `runtime::execute` fills once per run; the RAM
//! banks do not move or change size during a run, so the values hold for the whole call.

use cranelift_codegen::ir::{InstBuilder, MemFlagsData, Value, types};
use cranelift_frontend::{FunctionBuilder, Variable};
use sh4::cpu::jit_layout as cpu_off;
use std::mem::offset_of;

use crate::runtime::BlockCtx;

/// Number of cacheable registers: R0–R15, T, PR, FPUL, FR0–FR15 of two banks.
pub const NREG: usize = 51;

/// A cacheable guest register, as an index into [`NREG`] registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reg(u8);

impl Reg {
    /// The T bit (SR bit 0).
    pub const T: Self = Self(16);
    /// The procedure register PR.
    pub const PR: Self = Self(17);
    /// The FPU communication register FPUL.
    pub const FPUL: Self = Self(18);

    /// Guest register `i` (0–15).
    #[must_use]
    pub const fn r(i: usize) -> Self {
        Self(i as u8)
    }

    /// FR`i` of physical bank `bank` (0 or 1), as raw bits.
    #[must_use]
    pub const fn fr(bank: usize, i: usize) -> Self {
        Self((19 + bank * 16 + i) as u8)
    }

    /// Whether this is an FR register, held as an f32 value (see [`RegCache`]).
    #[must_use]
    pub const fn is_fr(self) -> bool {
        self.0 >= 19 && self.0 <= 50
    }

    /// The bit of this register in a register mask.
    #[must_use]
    pub const fn bit(self) -> u64 {
        1 << self.0
    }

    /// The register's position in `0..NREG`.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Byte offset of the register in the CPU struct. T has none: it is bit 0 of SR.
    fn offset(self) -> i32 {
        match self.0 {
            0..=15 => cpu_off::R as i32 + 4 * i32::from(self.0),
            17 => cpu_off::PR as i32,
            18 => offset_of!(sh4::Cpu, fpul) as i32,
            19..=50 => offset_of!(sh4::Cpu, fr) as i32 + 4 * i32::from(self.0 - 19),
            _ => unreachable!("T has no own offset"),
        }
    }

    /// Every cacheable register, in index order.
    fn all() -> impl Iterator<Item = Self> {
        (0..NREG as u8).map(Self)
    }
}

/// Registers the inline code of one emission accesses: the registers it reads, and the registers
/// it writes. A register that is only written is in `wrote` alone; the held set is `read | wrote`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Touch {
    /// Bit `i` set when the inline code reads register `i`.
    pub read: u64,
    /// Bit `i` set when the inline code writes register `i`.
    pub wrote: u64,
}

/// Per-function invariants, defined in the entry block and used everywhere in the function.
#[derive(Clone, Copy)]
pub struct Consts {
    /// The CPU the steps run on (I64 pointer).
    pub cpu: Value,
    /// The RAM map of the run (I64 pointer to its 16 MiB entries). Inline loads read it.
    pub ram_map: Value,
    /// The 1 MiB write map of the run (I64 pointer). Inline stores read it; clean chunks skip `code_bits`.
    pub write_map: Value,
    /// The run's cycle limit (I64) when held in a register (exact timing checks it on every step);
    /// in block timing it is loaded lazily from `ctx` at edges/loops/chains to free a register.
    pub cycle_limit: Option<Value>,
}

impl Consts {
    /// Load the invariants from the context. Call once, in the entry block.
    pub fn load(b: &mut FunctionBuilder, ctx: Value, hold_cycle_limit: bool) -> Self {
        let t = MemFlagsData::trusted();
        let ctx_off = |field: usize| field as i32;
        let cpu = b.ins().load(types::I64, t, ctx, ctx_off(offset_of!(BlockCtx, cpu)));
        let ram_map = b.ins().load(types::I64, t, ctx, ctx_off(offset_of!(BlockCtx, ram_map)));
        let write_map = b.ins().load(types::I64, t, ctx, ctx_off(offset_of!(BlockCtx, write_map)));
        let cycle_limit =
            hold_cycle_limit.then(|| b.ins().load(types::I64, t, ctx, ctx_off(offset_of!(BlockCtx, cycle_limit))));
        Self { cpu, ram_map, write_map, cycle_limit }
    }

    /// Return the cycle limit, using the cached register in exact timing or loading from `ctx`.
    pub fn cycle_limit(self, b: &mut FunctionBuilder, ctx: Value) -> Value {
        self.cycle_limit.unwrap_or_else(|| {
            b.ins().load(types::I64, MemFlagsData::trusted(), ctx, offset_of!(BlockCtx, cycle_limit) as i32)
        })
    }

    /// Load the step limit from `ctx` (only checked at edges, loop-backs, and chains).
    pub fn step_limit(b: &mut FunctionBuilder, ctx: Value) -> Value {
        b.ins().load(types::I64, MemFlagsData::trusted(), ctx, offset_of!(BlockCtx, step_limit) as i32)
    }
}

/// Select the subset of touched registers to hold in Cranelift SSA variables for Pass 2, capped to
/// the host's comfortable register budget so large multi-unit regions do not spill hot registers.
#[must_use]
pub fn select_held(touch: Touch, counts: &[u32; NREG]) -> u64 {
    let all = touch.read | touch.wrote;
    let max_int: usize = if cfg!(target_arch = "aarch64") { 14 } else { 8 };
    let max_fr: usize = if cfg!(target_arch = "aarch64") { 24 } else { 12 };

    let int_mask = all & ((1u64 << 19) - 1);
    let held_int = if (int_mask.count_ones() as usize) <= max_int {
        int_mask
    } else {
        let mut mask = 0u64;
        let mut rem = max_int;
        // Always prioritize T (avoids SR read-modify-write on every branch/compare).
        if int_mask & Reg::T.bit() != 0 {
            mask |= Reg::T.bit();
            rem -= 1;
        }
        let mut cand: [(u32, u8); 19] = [(0, 0); 19];
        let mut n = 0usize;
        for i in 0..19u8 {
            if i == Reg::T.0 {
                continue;
            }
            if int_mask & (1u64 << i) != 0 {
                cand[n] = (counts[usize::from(i)], i);
                n += 1;
            }
        }
        cand[..n].sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, i) in cand[..n].iter().take(rem) {
            mask |= 1u64 << i;
        }
        mask
    };

    let fr_mask = all & !((1u64 << 19) - 1);
    let held_fr = if (fr_mask.count_ones() as usize) <= max_fr {
        fr_mask
    } else {
        let mut cand: [(u32, u8); 32] = [(0, 0); 32];
        let mut n = 0usize;
        for i in 19..NREG as u8 {
            if fr_mask & (1u64 << i) != 0 {
                cand[n] = (counts[usize::from(i)], i);
                n += 1;
            }
        }
        cand[..n].sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut mask = 0u64;
        for &(_, i) in cand[..n].iter().take(max_fr) {
            mask |= 1u64 << i;
        }
        mask
    };

    held_int | held_fr
}

/// The cached registers of one function: which are held in variables, which of those are dirty,
/// and the accesses recorded so far.
pub struct RegCache {
    /// The function's invariants.
    pub k: Consts,
    /// Held registers the inline code writes: what a flush stores.
    dirty: u64,
    /// The variable of each held register.
    vars: [Option<Variable>; NREG],
    /// Registers read or written by the inline code so far.
    read: u64,
    /// Registers written by the inline code so far.
    wrote: u64,
    /// Access count per register during this emission (used to rank registers in [`select_held`]).
    counts: [u32; NREG],
    /// Registers whose value is known to be unaffected by the DN flush: its exponent is not zero,
    /// or it is a signed zero (see `inline::flush`). A compile-time fact about the value, valid
    /// whether the register is cached or in memory. It is set by the code that produces such a
    /// value, cleared by the code that may produce any other, and reset wherever control can enter
    /// from more than one path (see [`RegCache::forget_all`]).
    unflushed: u64,
}

impl RegCache {
    /// Declare variables for the `held` registers. `dirty` must be a subset of `held`.
    pub fn new(b: &mut FunctionBuilder, k: Consts, held: u64, dirty: u64) -> Self {
        debug_assert_eq!(dirty & !held, 0, "dirty registers must be held");
        let mut vars = [None; NREG];
        for reg in Reg::all() {
            if held & reg.bit() != 0 {
                let ty = if reg.is_fr() { types::F32 } else { types::I32 };
                vars[reg.index()] = Some(b.declare_var(ty));
            }
        }
        Self { k, dirty, vars, read: 0, wrote: 0, counts: [0; NREG], unflushed: 0 }
    }

    /// The registers recorded so far.
    #[must_use]
    pub fn touch(&self) -> Touch {
        Touch { read: self.read, wrote: self.wrote }
    }

    /// Access counts recorded per register during this emission.
    #[must_use]
    pub const fn counts(&self) -> [u32; NREG] {
        self.counts
    }

    /// Define every held variable from the CPU. Used at entry and after every helper call.
    pub fn load_held(&self, b: &mut FunctionBuilder) {
        for reg in Reg::all() {
            let Some(var) = self.vars[reg.index()] else { continue };
            let v = mem_var(b, self.k.cpu, reg);
            b.def_var(var, v);
        }
    }

    /// Store every dirty register back to the CPU. T is merged into SR.
    pub fn flush(&self, b: &mut FunctionBuilder) {
        self.flush_regs(b, u64::MAX);
    }

    /// Store the dirty registers in `mask` back to the CPU (T is merged into SR). The others stay
    /// in their variables, which remain the authority for them.
    pub fn flush_regs(&self, b: &mut FunctionBuilder, mask: u64) {
        let mask = self.dirty & mask;
        for reg in Reg::all() {
            if reg == Reg::T || mask & reg.bit() == 0 {
                continue;
            }
            let Some(var) = self.vars[reg.index()] else { continue };
            let v = b.use_var(var);
            mem_set(b, self.k.cpu, reg, v);
        }
        if mask & Reg::T.bit() != 0 {
            let Some(var) = self.vars[Reg::T.index()] else { return };
            let t = b.use_var(var);
            mem_set_t(b, self.k.cpu, t);
        }
    }

    /// Define from the CPU the held variables in `mask`. Used after a helper call that may have
    /// written those registers; the others keep their variables.
    pub fn reload_regs(&self, b: &mut FunctionBuilder, mask: u64) {
        for reg in Reg::all() {
            if mask & reg.bit() == 0 {
                continue;
            }
            let Some(var) = self.vars[reg.index()] else { continue };
            let v = mem_var(b, self.k.cpu, reg);
            b.def_var(var, v);
        }
    }

    /// Whether the value of `reg` is known to be unaffected by the DN flush (see `unflushed`).
    #[must_use]
    pub fn is_unflushed(&self, reg: Reg) -> bool {
        self.unflushed & reg.bit() != 0
    }

    /// Record whether the value of `reg` is unaffected by the DN flush. Call after the write.
    pub fn set_unflushed(&mut self, reg: Reg, unflushed: bool) {
        if unflushed {
            self.unflushed |= reg.bit();
        } else {
            self.unflushed &= !reg.bit();
        }
    }

    /// Forget the facts of the registers in `mask`: a helper step may have changed them.
    pub fn forget(&mut self, mask: u64) {
        self.unflushed &= !mask;
    }

    /// Forget every fact. Used where control can enter a block from more than one path.
    pub fn forget_all(&mut self) {
        self.unflushed = 0;
    }

    /// The facts, as a mask (for merging the two paths of a branch).
    #[must_use]
    pub fn unflushed_mask(&self) -> u64 {
        self.unflushed
    }

    /// Replace the facts by `mask` (the facts of one path, or the merge of two).
    pub fn set_unflushed_mask(&mut self, mask: u64) {
        self.unflushed = mask;
    }

    /// The current value of `reg` as bits (I32; T is 0 or 1).
    pub fn get(&mut self, b: &mut FunctionBuilder, reg: Reg) -> Value {
        self.read |= reg.bit();
        self.counts[reg.index()] = self.counts[reg.index()].saturating_add(1);
        match self.vars[reg.index()] {
            Some(var) => {
                let v = b.use_var(var);
                var_to_bits(b, reg, v)
            }
            None if reg == Reg::T => mem_get_t(b, self.k.cpu),
            None => mem_get(b, self.k.cpu, reg),
        }
    }

    /// The current value of the FR register `reg` as an f32 (the same bits as [`RegCache::get`]).
    pub fn get_f32(&mut self, b: &mut FunctionBuilder, reg: Reg) -> Value {
        debug_assert!(reg.is_fr(), "f32 view of a non-FR register");
        self.read |= reg.bit();
        self.counts[reg.index()] = self.counts[reg.index()].saturating_add(1);
        match self.vars[reg.index()] {
            Some(var) => b.use_var(var),
            None => mem_get_f32(b, self.k.cpu, reg),
        }
    }

    /// Set `reg` to `value` as bits (I32; for T a 0 or 1 value).
    pub fn set(&mut self, b: &mut FunctionBuilder, reg: Reg, value: Value) {
        self.wrote |= reg.bit();
        self.counts[reg.index()] = self.counts[reg.index()].saturating_add(1);
        match self.vars[reg.index()] {
            Some(var) => {
                debug_assert!(self.dirty & reg.bit() != 0, "held write not in the dirty set");
                let v = bits_to_var(b, reg, value);
                b.def_var(var, v);
            }
            None if reg == Reg::T => mem_set_t(b, self.k.cpu, value),
            None => mem_set(b, self.k.cpu, reg, value),
        }
    }

    /// Set the FR register `reg` to `value` as an f32 (the bits are kept exactly).
    pub fn set_f32(&mut self, b: &mut FunctionBuilder, reg: Reg, value: Value) {
        debug_assert!(reg.is_fr(), "f32 view of a non-FR register");
        self.wrote |= reg.bit();
        self.counts[reg.index()] = self.counts[reg.index()].saturating_add(1);
        match self.vars[reg.index()] {
            Some(var) => {
                debug_assert!(self.dirty & reg.bit() != 0, "held write not in the dirty set");
                b.def_var(var, value);
            }
            None => mem_set(b, self.k.cpu, reg, value),
        }
    }
}

/// A register's memory bits as its variable's value: FR registers are f32 variables, so that the
/// FP arithmetic keeps them in FP registers (the bits are moved, never changed).
fn bits_to_var(b: &mut FunctionBuilder, reg: Reg, bits: Value) -> Value {
    if reg.is_fr() { b.ins().bitcast(types::F32, MemFlagsData::new(), bits) } else { bits }
}

/// A register's variable value as its memory bits (see [`bits_to_var`]).
fn var_to_bits(b: &mut FunctionBuilder, reg: Reg, v: Value) -> Value {
    if reg.is_fr() { b.ins().bitcast(types::I32, MemFlagsData::new(), v) } else { v }
}

/// A register's variable value loaded from the CPU (T is merged from SR and is not a variable of
/// its own here: its variable holds 0 or 1 from SR bit 0).
fn mem_var(b: &mut FunctionBuilder, cpu: Value, reg: Reg) -> Value {
    if reg == Reg::T {
        mem_get_t(b, cpu)
    } else if reg.is_fr() {
        mem_get_f32(b, cpu, reg)
    } else {
        mem_get(b, cpu, reg)
    }
}

/// Load a register from the CPU (not T) as bits.
fn mem_get(b: &mut FunctionBuilder, cpu: Value, reg: Reg) -> Value {
    b.ins().load(types::I32, MemFlagsData::trusted(), cpu, reg.offset())
}

/// Load an FR register from the CPU as an f32 variable value: the same four bytes, loaded into an
/// FP register.
fn mem_get_f32(b: &mut FunctionBuilder, cpu: Value, reg: Reg) -> Value {
    b.ins().load(types::F32, MemFlagsData::trusted(), cpu, reg.offset())
}

/// Store a register to the CPU (not T). The value may be bits or an f32: the four bytes are the same.
fn mem_set(b: &mut FunctionBuilder, cpu: Value, reg: Reg, v: Value) {
    b.ins().store(MemFlagsData::trusted(), v, cpu, reg.offset());
}

/// T from SR bit 0, as 0 or 1.
fn mem_get_t(b: &mut FunctionBuilder, cpu: Value) -> Value {
    let sr = b.ins().load(types::I32, MemFlagsData::trusted(), cpu, cpu_off::SR as i32);
    b.ins().band_imm_u(sr, 1)
}

/// Write T (0 or 1) into SR bit 0, keeping the other bits.
fn mem_set_t(b: &mut FunctionBuilder, cpu: Value, t: Value) {
    let sr = b.ins().load(types::I32, MemFlagsData::trusted(), cpu, cpu_off::SR as i32);
    let cleared = b.ins().band_imm_u(sr, !1i64 & 0xFFFF_FFFF);
    let new = b.ins().bor(cleared, t);
    b.ins().store(MemFlagsData::trusted(), new, cpu, cpu_off::SR as i32);
}
