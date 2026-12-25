//! Inline code for the common SH-4 instructions: moves, integer ALU, compares, shifts, stack and
//! displacement loads and stores, the branches with their delay slots, and single-precision FPU
//! arithmetic, compares, moves and conversions.
//!
//! Every inline step has the same effect as [`sh4::Cpu::step_at`] on that step: the registers,
//! the T bit, FPU registers and FPUL, memory, `pc`, `cur_pc`, `in_slot`, `retired`, and the run
//! totals (`cycles`, `steps`, `last_pc`) all end with the values the interpreter gives. A memory
//! access is inline only when the address is aligned and lies in a RAM bank, and a store only when
//! its page holds no compiled code. These checks come before any effect of the step, so when one
//! fails the step runs through the helper from the start, as it would have without inlining.
//! Anything else (MMIO, flash, P4, misalignment, exceptions, double precision, system and other
//! instructions) is the helper.
//!
//! The block key fixes FPSCR.PR, SZ, FR and DN, and SR.FD, so the FPU code is specialised at
//! compile time for the visible register bank, single precision, the FMOV transfer size and the
//! denormal flush. With SZ = 1 the FMOV family moves register pairs (`DRn`, or `XDn` for an odd
//! register number) and its memory forms are one 8-byte access, inline only when the address is
//! 8-byte aligned.

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::immediates::Ieee32;
use cranelift_codegen::ir::{Block, BlockArg, FuncRef, InstBuilder, MemFlagsData, Type, Value, types};
use cranelift_frontend::{FunctionBuilder, Variable};
use sh4::cpu::{jit_layout as cpu_off, sr};
use sh4::decode::{Op, d4, decode, m, n, s8imm, s12, u8imm};
use std::collections::HashMap;
use std::mem::offset_of;

use crate::Key;
use crate::discover::StepInfo;
use crate::footprint::Footprint;
use crate::regcache::{Consts, Reg, RegCache};
use crate::runtime::{BlockCtx, RAM_MAP_CODE, RAM_MAP_INVALID};

/// What the block key lets the inline code assume about the CPU.
#[derive(Clone, Copy, Debug)]
#[allow(clippy::struct_excessive_bools, reason = "one flag per key bit the code depends on")]
pub struct Mode {
    /// The visible FR bank (FPSCR.FR).
    pub bank: usize,
    /// FPU instructions may run inline: FPU enabled and single precision (FPSCR.PR = 0). This
    /// covers the FMOV family with either transfer size.
    pub fpu: bool,
    /// FPSCR.SZ: the FMOV family moves 64-bit register pairs (DRn/XDn) and its memory forms
    /// access 8 bytes.
    pub fmov_pairs: bool,
    /// FPSCR.DN: denormal inputs and results are flushed to zero.
    pub dn: bool,
    /// SR.FD: the FPU is disabled (FPU instructions raise).
    pub fd: bool,
    /// SR.MD: privileged mode (privileged instructions do not raise).
    pub md: bool,
}

impl Mode {
    /// The mode of a block key.
    #[must_use]
    pub fn of(key: Key) -> Self {
        let bits = key.bits();
        let (pr, sz, fr, fd) = (bits & 1 != 0, bits & 2 != 0, bits & 4 != 0, bits & 8 != 0);
        Self {
            bank: usize::from(fr),
            fpu: !fd && !pr,
            fmov_pairs: sz,
            dn: bits & 0x40 != 0,
            fd,
            md: bits & 0x20 != 0,
        }
    }
}

/// What an inline step does.
#[derive(Clone, Copy, Debug)]
pub enum Plan {
    /// One instruction that is not a branch.
    Simple(Op),
    /// A branch: non-delayed (`slot == None`), or delayed with the slot's instruction.
    Branch { op: Op, slot: Option<Op> },
}

/// Integer instructions without a memory access that the inline emitter handles.
const fn is_int_simple(op: Op) -> bool {
    matches!(
        op,
        Op::Nop
            | Op::MovRR
            | Op::MovI
            | Op::AddI
            | Op::Add
            | Op::Sub
            | Op::And
            | Op::Or
            | Op::Xor
            | Op::Neg
            | Op::Not
            | Op::Movt
            | Op::Tst
            | Op::TstI
            | Op::CmpEq
            | Op::CmpEqI
            | Op::CmpHs
            | Op::CmpHi
            | Op::CmpGe
            | Op::CmpGt
            | Op::CmpPz
            | Op::CmpPl
            | Op::Shll
            | Op::Shal
            | Op::Shlr
            | Op::Shar
            | Op::Shll2
            | Op::Shll8
            | Op::Shll16
            | Op::Shlr2
            | Op::Shlr8
            | Op::Shlr16
            | Op::Rotl
            | Op::Rotr
            | Op::Rotcl
            | Op::Rotcr
            | Op::MulL
            | Op::MulsW
            | Op::MuluW
            | Op::Dmuls
            | Op::Dmulu
            | Op::Div0u
            | Op::Div0s
            | Op::Div1
            | Op::LdsMach
            | Op::LdsMacl
            | Op::LdsPr
            | Op::StsMach
            | Op::StsMacl
            | Op::StsPr
            | Op::Dt
            | Op::ExtsB
            | Op::ExtsW
            | Op::ExtuB
            | Op::ExtuW
            | Op::SwapB
            | Op::SwapW
            | Op::Xtrct
            | Op::AndI
            | Op::OrI
            | Op::XorI
            | Op::Mova
            | Op::Shad
            | Op::Shld
    )
}

/// Integer instructions with one memory access (inline when the access is plain RAM): the longword
/// forms, the byte and word forms, the R0-indexed and GBR-relative forms, and the system-register
/// `.L` moves that touch MACH, MACL, GBR.
pub(crate) const fn is_int_mem(op: Op) -> bool {
    matches!(
        op,
        Op::MovLPc
            | Op::MovWPc
            | Op::MovLLoad
            | Op::MovLStore
            | Op::MovLPush
            | Op::MovLPop
            | Op::LdsLPr
            | Op::StsLPr
            | Op::MovLLoadDisp
            | Op::MovLStoreDisp
            | Op::MovLLoadR0
            | Op::MovLStoreR0
            | Op::MovLLoadGbr
            | Op::MovLStoreGbr
            | Op::MovBLoad
            | Op::MovWLoad
            | Op::MovBLoadDisp
            | Op::MovWLoadDisp
            | Op::MovBLoadR0
            | Op::MovWLoadR0
            | Op::MovBLoadGbr
            | Op::MovWLoadGbr
            | Op::MovBStore
            | Op::MovWStore
            | Op::MovBStoreDisp
            | Op::MovWStoreDisp
            | Op::MovBStoreR0
            | Op::MovWStoreR0
            | Op::MovBStoreGbr
            | Op::MovWStoreGbr
            | Op::MovBPush
            | Op::MovWPush
            | Op::MovBPop
            | Op::MovWPop
            | Op::LdsLMach
            | Op::LdsLMacl
            | Op::StsLMach
            | Op::StsLMacl
            | Op::LdcLGbr
            | Op::StcLGbr
    )
}

/// Memory forms of the system moves that only exist in privileged mode (user mode raises).
pub(crate) const fn is_priv_mem(op: Op) -> bool {
    matches!(
        op,
        Op::LdcLSsr
            | Op::LdcLSpc
            | Op::LdcLVbr
            | Op::LdcLDbr
            | Op::StcLSsr
            | Op::StcLSpc
            | Op::StcLVbr
            | Op::StcLDbr
            | Op::StcLSgr
    )
}

/// FPSCR and FPUL memory and register forms. They are FPU instructions, so they raise when SR.FD is set.
const fn is_fpu_sys(op: Op) -> bool {
    matches!(op, Op::LdsFpscr | Op::StsFpscr | Op::LdsLFpscr | Op::StsLFpscr | Op::LdsLFpul | Op::StsLFpul)
}

/// FPU instructions without a memory access, in single precision with the FPU enabled.
const fn is_fpu_simple(op: Op) -> bool {
    matches!(
        op,
        Op::Fadd
            | Op::Fsub
            | Op::Fmul
            | Op::Fdiv
            | Op::Fmac
            | Op::Fipr
            | Op::FcmpEq
            | Op::FcmpGt
            | Op::Fabs
            | Op::Fneg
            | Op::Fldi0
            | Op::Fldi1
            | Op::Flds
            | Op::Fsts
            | Op::Float
            | Op::Ftrc
            | Op::LdsFpul
            | Op::StsFpul
    )
}

/// The first registers of `FVn` and `FVm` of the FIPR `raw`.
pub(crate) const fn fipr_vectors(raw: u16) -> (usize, usize) {
    (((raw >> 10) & 3) as usize * 4, ((raw >> 8) & 3) as usize * 4)
}

/// FMOV-family memory instructions: 4-byte accesses with FPSCR.SZ = 0, 8-byte with SZ = 1.
const fn is_fpu_mem(op: Op) -> bool {
    matches!(op, Op::FmovLoad | Op::FmovStore | Op::FmovPop | Op::FmovPush | Op::FmovLoadR0 | Op::FmovStoreR0)
}

/// Whether the inline emitter runs `op` in this mode.
pub(crate) fn supported(op: Op, mode: Mode) -> bool {
    is_int_simple(op)
        || is_int_mem(op)
        || (mode.md && (is_priv_mem(op) || op == Op::StcSr))
        || (!mode.fd && is_fpu_sys(op))
        || (mode.fpu && is_fpu_simple(op))
        || (mode.fpu && (is_fpu_mem(op) || op == Op::Fmov))
}

/// Plan for a step, or `None` when the helper must run it.
#[must_use]
pub fn plan(step: StepInfo, key: Key) -> Option<Plan> {
    let mode = Mode::of(key);
    let op = decode(step.raw);
    // FRCHG and FSCHG toggle FPSCR in memory and do not depend on the FPU mode. In a FD block
    // they raise the FPU-disabled exception, which the helper gives.
    if matches!(op, Op::Frchg | Op::Fschg) {
        return (!key.fpu_disabled()).then_some(Plan::Simple(op));
    }
    if supported(op, mode) {
        return Some(Plan::Simple(op));
    }
    // A delay slot that writes FPSCR changes the key of the block's successor, so it stays a
    // helper step (the block ends after it, as it does for the step itself).
    let slot_ok = |slot: Op| supported(slot, mode) && !matches!(slot, Op::LdsFpscr | Op::LdsLFpscr);
    match op {
        Op::Bt | Op::Bf => Some(Plan::Branch { op, slot: None }),
        Op::BtS | Op::BfS | Op::Bra | Op::Bsr | Op::Braf | Op::Bsrf | Op::Jmp | Op::Jsr | Op::Rts => {
            let slot = decode(step.slot);
            slot_ok(slot).then_some(Plan::Branch { op, slot: Some(slot) })
        }
        _ => None,
    }
}

/// Field offsets of the context and the CPU, as the generated code uses them.
mod off {
    use super::{BlockCtx, offset_of};

    pub const CTX_CYCLES: i32 = offset_of!(BlockCtx, cycles) as i32;
    pub const CTX_STEPS: i32 = offset_of!(BlockCtx, steps) as i32;
    pub const CTX_LAST_PC: i32 = offset_of!(BlockCtx, last_pc) as i32;
    pub const CTX_CODE_BITS: i32 = offset_of!(BlockCtx, code_bits) as i32;
    pub const FPSCR: i32 = offset_of!(sh4::Cpu, fpscr) as i32;
}

/// The run state a block keeps in Cranelift variables: the run's totals (`cycles`, `steps`,
/// `last_pc` in the context) and the CPU's PC / slot fields. Straight-line inline steps defer
/// updates in [`InlineEmitter`]'s pending state and materialize them into these variables only at
/// control-flow merges, helper calls, and exits. `Cpu::retired` is accounted in `runtime::execute`.
#[derive(Clone, Copy)]
pub struct Vars {
    /// Cycles of the completed steps of the run (`BlockCtx::cycles`).
    pub cycles: Variable,
    /// Completed steps of the run (`BlockCtx::steps`).
    pub steps: Variable,
    /// PC of the last completed step (`BlockCtx::last_pc`).
    pub last_pc: Variable,
    /// `Cpu::pc`.
    pub pc: Variable,
    /// `Cpu::cur_pc`.
    pub cur_pc: Variable,
    /// `Cpu::in_slot`.
    pub in_slot: Variable,
}

/// Where the next PC lives when a step's metadata is known at compile time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PcVal {
    /// Known compile-time constant PC.
    Const(u32),
    /// Held in [`Vars::pc`].
    Var,
}

/// Where `pc`, `last_pc`, `cur_pc` and `in_slot` currently live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetaState {
    /// Memory already holds the exact `last_pc`, `cur_pc`, `in_slot` and `pc` (at entry before any
    /// inline step has completed, or right after a non-exiting helper call).
    Unchanged,
    /// Known from the most recently completed inline step; not yet written to [`Vars`] or memory.
    Known { next_pc: PcVal, cur_pc: u32, in_slot: bool, last_pc: u32 },
    /// Live in [`Vars`] (at merge points: loop heads, region unit heads, after `BT/S`/`BF/S`).
    InVars,
}

impl Vars {
    /// Declare the variables in `b`. Call once per block, before any use.
    pub fn declare(b: &mut FunctionBuilder) -> Self {
        Self {
            cycles: b.declare_var(types::I64),
            steps: b.declare_var(types::I64),
            last_pc: b.declare_var(types::I32),
            pc: b.declare_var(types::I32),
            cur_pc: b.declare_var(types::I32),
            in_slot: b.declare_var(types::I8),
        }
    }

    /// Load `cycles` and `steps` from `ctx` (always needed at function entry).
    pub fn load_counts(self, b: &mut FunctionBuilder, ctx: Value) {
        let trusted = MemFlagsData::trusted();
        let v = b.ins().load(types::I64, trusted, ctx, off::CTX_CYCLES);
        b.def_var(self.cycles, v);
        let v = b.ins().load(types::I64, trusted, ctx, off::CTX_STEPS);
        b.def_var(self.steps, v);
    }

    /// Load the metadata fields (`last_pc`, `cur_pc`, `in_slot`, and optionally `pc`) from memory.
    pub fn load_meta(self, b: &mut FunctionBuilder, ctx: Value, cpu: Value, const_pc: Option<u32>) -> Value {
        let trusted = MemFlagsData::trusted();
        let v = b.ins().load(types::I32, trusted, ctx, off::CTX_LAST_PC);
        b.def_var(self.last_pc, v);
        let pc = match const_pc {
            Some(pc) => b.ins().iconst(types::I32, i64::from(pc)),
            None => b.ins().load(types::I32, trusted, cpu, cpu_off::PC as i32),
        };
        b.def_var(self.pc, pc);
        let v = b.ins().load(types::I32, trusted, cpu, cpu_off::CUR_PC as i32);
        b.def_var(self.cur_pc, v);
        let v = b.ins().load(types::I8, trusted, cpu, cpu_off::IN_SLOT as i32);
        b.def_var(self.in_slot, v);
        pc
    }
}

/// A memory access of an inline step: how its guest address is formed and whether it is a store.
#[derive(Clone, Copy)]
struct Access {
    /// Guest address representation.
    kind: AddrKind,
    write: bool,
    /// Bytes accessed: 1, 2 or 4, or 8 for the FMOV family with FPSCR.SZ = 1 (two longwords).
    width: u8,
}

#[derive(Clone, Copy)]
enum AddrKind {
    /// Compile-time constant guest address (e.g. `MovLPc`, `MovWPc`, `Mova` + `@r0`).
    Const(u32),
    /// Base register `r[reg]` plus signed constant byte offset `disp` (from `r[reg]`'s current
    /// value, before `base_delta`).
    Affine { reg: usize, disp: i32 },
    /// Arbitrary runtime address (e.g. `@(r0, rm)` with non-constant `r0`, or GBR-relative).
    Dynamic(Value),
}

/// Intra-block validated host base pointer for one guest general register `r[i]`, relative to the
/// value `origin` that `r[i]` held when validated (`r[i]_now == origin + base_delta[i]`). `H` is how
/// the backend holds the host address: a Cranelift value here, a frame slot in the hand-written
/// backend.
#[derive(Clone, Copy)]
pub(crate) struct ValidatedBase<H> {
    /// Host address corresponding to `origin` (`base_delta == 0`).
    pub(crate) host_origin: H,
    /// Alignment (1, 2, 4, or 8) verified for `origin + min_off`.
    pub(crate) align: u8,
    /// Verified same-chunk byte range `[min_off ..= max_end]` relative to `origin`.
    pub(crate) min_off: i32,
    pub(crate) max_end: i32,
    /// Whether `code_bits` has been verified clean over `[min_w_off ..= max_w_end]`.
    pub(crate) code_checked: bool,
    pub(crate) min_w_off: i32,
    pub(crate) max_w_end: i32,
}

impl<H> ValidatedBase<H> {
    /// The validated range of `scan`, its origin's host address held as `host_origin`.
    pub(crate) fn of(host_origin: H, scan: BaseScan) -> Self {
        Self {
            host_origin,
            align: scan.max_align,
            min_off: scan.min_off,
            max_end: scan.max_end,
            code_checked: scan.has_write,
            min_w_off: scan.min_w_off,
            max_w_end: scan.max_w_end,
        }
    }

    /// Whether an access of `width` bytes at `off` from the origin (a store when `write`) lies in
    /// the validated range, with the validated alignment and, for a store, a clean code range.
    fn covers(&self, off: i32, width: u8, write: bool) -> bool {
        let end = off.saturating_add(i32::from(width) - 1);
        let in_chunk = off >= self.min_off && end <= self.max_end;
        let aligned = self.align >= width && ((off - self.min_off) & (i32::from(width) - 1)) == 0;
        let code_ok = !write || (self.code_checked && off >= self.min_w_off && end <= self.max_w_end);
        in_chunk && aligned && code_ok
    }
}

/// Forward pre-scan summary for a base register over upcoming straight-line steps.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BaseScan {
    pub(crate) count: u32,
    pub(crate) min_off: i32,
    pub(crate) max_end: i32,
    pub(crate) max_align: u8,
    pub(crate) has_write: bool,
    pub(crate) min_w_off: i32,
    pub(crate) max_w_end: i32,
}

/// What the inline code knows about the guest registers' values within a straight-line segment,
/// for its memory accesses: constants (`const_r`) and validated base pointers (`valid_base`, with
/// the register's affine drift since validation in `base_delta`). Both backends keep it with the
/// same rules: [`AddrTrack::update`] after each inline instruction, [`AddrTrack::reset`] at unit and
/// native-loop heads and after helper steps.
#[derive(Clone, Copy)]
pub(crate) struct AddrTrack<H> {
    /// Known compile-time constant values of `r0..r15`.
    pub(crate) const_r: [Option<u32>; 16],
    /// Validated host base pointers for `r0..r15`.
    pub(crate) valid_base: [Option<ValidatedBase<H>>; 16],
    /// Current affine offset `r[i] - origin` for each register with `valid_base[i].is_some()`.
    pub(crate) base_delta: [i32; 16],
}

impl<H: Copy> AddrTrack<H> {
    /// Nothing known.
    pub(crate) const fn new() -> Self {
        Self { const_r: [None; 16], valid_base: [None; 16], base_delta: [0; 16] }
    }

    /// Forget everything (at unit and loop heads and after helper calls).
    pub(crate) fn reset(&mut self) {
        *self = Self::new();
    }

    fn invalidate_reg(&mut self, i: usize) {
        self.const_r[i] = None;
        self.valid_base[i] = None;
        self.base_delta[i] = 0;
    }

    fn advance_reg(&mut self, i: usize, delta: i32) {
        self.const_r[i] = self.const_r[i].map(|v| v.wrapping_add(delta as u32));
        if self.valid_base[i].is_some() {
            if let Some(next) = self.base_delta[i].checked_add(delta) {
                self.base_delta[i] = next;
            } else {
                self.valid_base[i] = None;
                self.base_delta[i] = 0;
            }
        }
    }

    /// `r[i]` now holds the constant `val` (a folded literal-pool load).
    pub(crate) fn set_const(&mut self, i: usize, val: u32) {
        self.const_r[i] = Some(val);
        self.valid_base[i] = None;
        self.base_delta[i] = 0;
    }

    /// The validated host base of `r[reg]` and the offset from its origin of an access of `width`
    /// bytes at `r[reg] + disp`, when the validated range covers the access.
    pub(crate) fn reuse(&self, reg: usize, disp: i32, width: u8, write: bool) -> Option<(H, i32)> {
        let vb = self.valid_base[reg]?;
        let off = self.base_delta[reg].checked_add(disp)?;
        vb.covers(off, width, write).then_some((vb.host_origin, off))
    }

    /// `r[reg]`'s current value is the origin of the validated range `vb`.
    pub(crate) fn validate(&mut self, reg: usize, vb: ValidatedBase<H>) {
        self.valid_base[reg] = Some(vb);
        self.base_delta[reg] = 0;
    }

    /// Update `const_r`, `valid_base`, and `base_delta` after the effect of `op` (raw `raw` at `pc`).
    #[allow(clippy::too_many_lines, reason = "one arm per SH-4 opcode family")]
    pub(crate) fn update(&mut self, op: Op, raw: u16, pc: u32, mode: Mode) {
        let (ni, mi) = (n(raw), m(raw));
        match op {
            Op::Nop
            | Op::Tst
            | Op::TstI
            | Op::CmpEq
            | Op::CmpEqI
            | Op::CmpHs
            | Op::CmpHi
            | Op::CmpGe
            | Op::CmpGt
            | Op::CmpPz
            | Op::CmpPl
            | Op::MulL
            | Op::MulsW
            | Op::MuluW
            | Op::Dmuls
            | Op::Dmulu
            | Op::Div0u
            | Op::Div0s
            | Op::LdsMach
            | Op::LdsMacl
            | Op::LdsPr
            | Op::Fadd
            | Op::Fsub
            | Op::Fmul
            | Op::Fdiv
            | Op::Fmac
            | Op::Fipr
            | Op::FcmpEq
            | Op::FcmpGt
            | Op::Fabs
            | Op::Fneg
            | Op::Fldi0
            | Op::Fldi1
            | Op::Flds
            | Op::Fsts
            | Op::Float
            | Op::Ftrc
            | Op::LdsFpul
            | Op::LdsFpscr
            | Op::Frchg
            | Op::Fschg
            | Op::Fmov
            | Op::FmovLoad
            | Op::FmovLoadR0
            | Op::FmovStore
            | Op::FmovStoreR0
            | Op::MovBStore
            | Op::MovWStore
            | Op::MovLStore
            | Op::MovBStoreDisp
            | Op::MovWStoreDisp
            | Op::MovLStoreDisp
            | Op::MovBStoreR0
            | Op::MovWStoreR0
            | Op::MovLStoreR0
            | Op::MovBStoreGbr
            | Op::MovWStoreGbr
            | Op::MovLStoreGbr => {}
            Op::MovI => {
                self.const_r[ni] = Some(s8imm(raw));
                self.valid_base[ni] = None;
                self.base_delta[ni] = 0;
            }
            Op::Mova => {
                let a = (pc & !3).wrapping_add(4).wrapping_add(u8imm(raw) * 4);
                self.const_r[0] = Some(a);
                self.valid_base[0] = None;
                self.base_delta[0] = 0;
            }
            Op::AddI => {
                self.advance_reg(ni, s8imm(raw) as i32);
            }
            Op::MovRR => {
                self.const_r[ni] = self.const_r[mi];
                self.valid_base[ni] = self.valid_base[mi];
                self.base_delta[ni] = self.base_delta[mi];
            }
            Op::ExtuB => {
                self.const_r[ni] = self.const_r[mi].map(|v| v & 0xFF);
                self.valid_base[ni] = None;
                self.base_delta[ni] = 0;
            }
            Op::ExtuW => {
                self.const_r[ni] = self.const_r[mi].map(|v| v & 0xFFFF);
                self.valid_base[ni] = None;
                self.base_delta[ni] = 0;
            }
            Op::ExtsB => {
                self.const_r[ni] = self.const_r[mi].map(|v| (v as i8) as i32 as u32);
                self.valid_base[ni] = None;
                self.base_delta[ni] = 0;
            }
            Op::ExtsW => {
                self.const_r[ni] = self.const_r[mi].map(|v| (v as i16) as i32 as u32);
                self.valid_base[ni] = None;
                self.base_delta[ni] = 0;
            }
            Op::MovBPop | Op::MovWPop | Op::MovLPop => {
                let w = i32::from(mem_width(op));
                if ni == mi {
                    self.invalidate_reg(ni);
                } else {
                    self.invalidate_reg(ni);
                    self.advance_reg(mi, w);
                }
            }
            Op::FmovPop => {
                let w = if mode.fmov_pairs { 8 } else { 4 };
                self.advance_reg(mi, w);
            }
            Op::MovBPush | Op::MovWPush | Op::MovLPush | Op::StsLPr | Op::FmovPush => {
                let w = if mode.fmov_pairs && is_fpu_mem(op) { 8 } else { i32::from(mem_width(op)) };
                self.advance_reg(ni, -w);
            }
            Op::LdsLPr
            | Op::LdsLMach
            | Op::LdsLMacl
            | Op::LdcLGbr
            | Op::LdsLFpul
            | Op::LdsLFpscr
            | Op::LdcLSsr
            | Op::LdcLSpc
            | Op::LdcLVbr
            | Op::LdcLDbr => {
                self.advance_reg(ni, 4);
            }
            Op::StsLMach
            | Op::StsLMacl
            | Op::StcLGbr
            | Op::StcLSsr
            | Op::StcLSpc
            | Op::StcLVbr
            | Op::StcLDbr
            | Op::StcLSgr
            | Op::StsLFpul
            | Op::StsLFpscr => {
                self.advance_reg(ni, -4);
            }
            Op::AndI
            | Op::OrI
            | Op::XorI
            | Op::MovBLoadDisp
            | Op::MovWLoadDisp
            | Op::MovBLoadGbr
            | Op::MovWLoadGbr
            | Op::MovLLoadGbr => {
                self.invalidate_reg(0);
            }
            _ => {
                self.invalidate_reg(ni);
            }
        }
    }
}

/// Emits the inline code for the steps of one block; the helper handles the rest.
pub struct InlineEmitter<'a> {
    /// The block's run state variables.
    pub vars: Vars,
    /// The step helper, called for steps the inline code does not handle.
    pub helper: FuncRef,
    /// The block's key: it fixes the FPU mode and the register bank.
    pub key: Key,
    /// The cached guest registers (see [`RegCache`]).
    pub regs: RegCache,
    /// Optional same-page literal-pool map for the current unit (multi-unit regions only).
    pool: Option<&'a HashMap<(u32, u8), u32>>,
    /// Shared cold exit block `(cycles, steps, pc, last_pc, cur_pc, in_slot)` for exact-timing
    /// cycle-limit exits. Flushes dirty registers and stores run state once per function.
    cap_exit: Option<Block>,
    /// Shared cold exit block for exact-timing cycle-limit exits when memory already holds the
    /// current run state (`MetaState::Unchanged`).
    cap_exit_unchanged: Option<Block>,
    /// Shared cold tail block `(cycles, steps, pc, last_pc, cur_pc, in_slot, step_pc)` for memory
    /// slow paths. Flushes dirty registers, stores state, invokes `helper(ctx, step_pc)` and
    /// returns 0. Created lazily so pure-ALU blocks stay leaf functions.
    slow_exit: Option<Block>,
    /// Shared cold tail block `(step_pc)` for memory slow paths when memory already holds the
    /// current run state (`MetaState::Unchanged`).
    slow_exit_unchanged: Option<Block>,
    /// Deferred cycle delta since `vars.cycles`.
    pub pending_cycles: u64,
    /// Deferred step delta since `vars.steps`.
    pub pending_steps: u64,
    /// Where `pc`, `last_pc`, `cur_pc` and `in_slot` currently live.
    pub meta: MetaState,
    /// Constants and validated base pointers of `r0..r15` within the current straight-line segment.
    addr: AddrTrack<Value>,
    /// Validated constant RAM chunk deltas `(chunk_idx, delta_val)` in the current straight-line
    /// segment (eliminates repeated `ram_map` loads on PC-relative constant pool sequences).
    valid_const_chunks: Vec<(u8, Value)>,
}

impl<'a> InlineEmitter<'a> {
    /// Construct a new emitter for one compiled function.
    pub fn new(vars: Vars, helper: FuncRef, key: Key, regs: RegCache, meta: MetaState) -> Self {
        Self {
            vars,
            helper,
            key,
            regs,
            pool: None,
            cap_exit: None,
            cap_exit_unchanged: None,
            slow_exit: None,
            slow_exit_unchanged: None,
            pending_cycles: 0,
            pending_steps: 0,
            meta,
            addr: AddrTrack::new(),
            valid_const_chunks: Vec::new(),
        }
    }

    /// Set the current unit's same-page literal-pool constants (empty/None for single blocks).
    pub fn set_pool(&mut self, pool: &'a HashMap<(u32, u8), u32>) {
        self.pool = (!pool.is_empty()).then_some(pool);
    }

    /// Look up a compile-time constant literal-pool value for `MovLPc` / `MovWPc`.
    fn pool_const(&self, op: Op, pc: u32, raw: u16) -> Option<u32> {
        let pool = self.pool?;
        match op {
            Op::MovLPc => {
                let a = (pc & !3).wrapping_add(4).wrapping_add(u8imm(raw) * 4);
                pool.get(&(a, 4)).copied()
            }
            Op::MovWPc => {
                let a = pc.wrapping_add(4).wrapping_add(u8imm(raw) * 2);
                pool.get(&(a, 2)).copied()
            }
            _ => None,
        }
    }

    /// Clear all intra-block constant-register and validated-base caches (at unit/loop heads and
    /// after helper calls).
    pub fn reset_addr_cache(&mut self) {
        self.addr.reset();
        self.valid_const_chunks.clear();
    }

    /// Current run cycles (`vars.cycles + pending_cycles`).
    pub fn current_cycles(&self, b: &mut FunctionBuilder) -> Value {
        let c = b.use_var(self.vars.cycles);
        if self.pending_cycles == 0 { c } else { b.ins().iadd_imm_u(c, self.pending_cycles as i64) }
    }

    /// Current run steps (`vars.steps + pending_steps`).
    pub fn current_steps(&self, b: &mut FunctionBuilder) -> Value {
        let s = b.use_var(self.vars.steps);
        if self.pending_steps == 0 { s } else { b.ins().iadd_imm_u(s, self.pending_steps as i64) }
    }

    /// Current next PC as `(Some(const_pc), value)` when known at compile time, else `(None, value)`.
    pub fn current_pc(&self, b: &mut FunctionBuilder) -> (Option<u32>, Value) {
        match self.meta {
            MetaState::Known { next_pc: PcVal::Const(pc), .. } => {
                (Some(pc), b.ins().iconst(types::I32, i64::from(pc)))
            }
            MetaState::Known { next_pc: PcVal::Var, .. } | MetaState::InVars => (None, b.use_var(self.vars.pc)),
            MetaState::Unchanged => {
                let pc = b.ins().load(types::I32, MemFlagsData::trusted(), self.regs.k.cpu, cpu_off::PC as i32);
                (None, pc)
            }
        }
    }

    /// Materialize pending deltas and metadata into [`Vars`] (for merge points: loop heads, region
    /// edges, conditional delayed branches).
    pub fn materialize(&mut self, b: &mut FunctionBuilder, ctx: Value) {
        if self.pending_cycles != 0 {
            let c = self.current_cycles(b);
            b.def_var(self.vars.cycles, c);
            self.pending_cycles = 0;
        }
        if self.pending_steps != 0 {
            let s = self.current_steps(b);
            b.def_var(self.vars.steps, s);
            self.pending_steps = 0;
        }
        match self.meta {
            MetaState::InVars => {}
            MetaState::Unchanged => {
                self.vars.load_meta(b, ctx, self.regs.k.cpu, None);
                self.meta = MetaState::InVars;
            }
            MetaState::Known { next_pc, cur_pc, in_slot, last_pc } => {
                if let PcVal::Const(pc) = next_pc {
                    let v = b.ins().iconst(types::I32, i64::from(pc));
                    b.def_var(self.vars.pc, v);
                }
                let cur = b.ins().iconst(types::I32, i64::from(cur_pc));
                b.def_var(self.vars.cur_pc, cur);
                let slot = b.ins().iconst(types::I8, i64::from(in_slot));
                b.def_var(self.vars.in_slot, slot);
                let last = b.ins().iconst(types::I32, i64::from(last_pc));
                b.def_var(self.vars.last_pc, last);
                self.meta = MetaState::InVars;
            }
        }
    }

    /// Store the run state to `ctx` and `cpu`. When `full` is false (chaining into another block),
    /// `cpu.cur_pc` and `cpu.in_slot` are deferred to [`Self::store_tail_meta`] on the no-chain
    /// exit, because the chained block's first step always overwrites them before returning.
    /// Returns `(cycles, steps, const_pc, pc_val)`.
    pub fn store_state(&self, b: &mut FunctionBuilder, ctx: Value, full: bool) -> (Value, Value, Option<u32>, Value) {
        let trusted = MemFlagsData::trusted();
        let cpu = self.regs.k.cpu;
        let cycles = self.current_cycles(b);
        let steps = self.current_steps(b);
        let (const_pc, pc_val) = self.current_pc(b);
        if self.meta == MetaState::Unchanged && self.pending_cycles == 0 && self.pending_steps == 0 {
            // Memory already holds every field; nothing to store.
            return (cycles, steps, const_pc, pc_val);
        }
        b.ins().store(trusted, cycles, ctx, off::CTX_CYCLES);
        b.ins().store(trusted, steps, ctx, off::CTX_STEPS);
        match self.meta {
            MetaState::Unchanged => {}
            MetaState::Known { cur_pc, in_slot, last_pc, .. } => {
                let last = b.ins().iconst(types::I32, i64::from(last_pc));
                b.ins().store(trusted, last, ctx, off::CTX_LAST_PC);
                b.ins().store(trusted, pc_val, cpu, cpu_off::PC as i32);
                if full {
                    let cur = b.ins().iconst(types::I32, i64::from(cur_pc));
                    b.ins().store(trusted, cur, cpu, cpu_off::CUR_PC as i32);
                    let slot = b.ins().iconst(types::I8, i64::from(in_slot));
                    b.ins().store(trusted, slot, cpu, cpu_off::IN_SLOT as i32);
                }
            }
            MetaState::InVars => {
                let last = b.use_var(self.vars.last_pc);
                b.ins().store(trusted, last, ctx, off::CTX_LAST_PC);
                b.ins().store(trusted, pc_val, cpu, cpu_off::PC as i32);
                if full {
                    let cur = b.use_var(self.vars.cur_pc);
                    b.ins().store(trusted, cur, cpu, cpu_off::CUR_PC as i32);
                    let slot = b.use_var(self.vars.in_slot);
                    b.ins().store(trusted, slot, cpu, cpu_off::IN_SLOT as i32);
                }
            }
        }
        (cycles, steps, const_pc, pc_val)
    }

    /// Store `cpu.cur_pc` and `cpu.in_slot` on the no-chain path (when `store_state(..., false)`
    /// omitted them).
    pub fn store_tail_meta(&self, b: &mut FunctionBuilder) {
        let trusted = MemFlagsData::trusted();
        let cpu = self.regs.k.cpu;
        match self.meta {
            MetaState::Unchanged => {}
            MetaState::Known { cur_pc, in_slot, .. } => {
                let cur = b.ins().iconst(types::I32, i64::from(cur_pc));
                b.ins().store(trusted, cur, cpu, cpu_off::CUR_PC as i32);
                let slot = b.ins().iconst(types::I8, i64::from(in_slot));
                b.ins().store(trusted, slot, cpu, cpu_off::IN_SLOT as i32);
            }
            MetaState::InVars => {
                let cur = b.use_var(self.vars.cur_pc);
                b.ins().store(trusted, cur, cpu, cpu_off::CUR_PC as i32);
                let slot = b.use_var(self.vars.in_slot);
                b.ins().store(trusted, slot, cpu, cpu_off::IN_SLOT as i32);
            }
        }
    }

    /// Collect the six run-state values `(cycles, steps, pc, last_pc, cur_pc, in_slot)` for a
    /// shared cold exit when `self.meta != MetaState::Unchanged`.
    fn state_args(&self, b: &mut FunctionBuilder) -> [BlockArg; 6] {
        let cycles = self.current_cycles(b);
        let steps = self.current_steps(b);
        let (_, pc) = self.current_pc(b);
        let (last_pc, cur_pc, in_slot) = match self.meta {
            MetaState::Known { cur_pc, in_slot, last_pc, .. } => (
                b.ins().iconst(types::I32, i64::from(last_pc)),
                b.ins().iconst(types::I32, i64::from(cur_pc)),
                b.ins().iconst(types::I8, i64::from(in_slot)),
            ),
            MetaState::InVars => (
                b.use_var(self.vars.last_pc),
                b.use_var(self.vars.cur_pc),
                b.use_var(self.vars.in_slot),
            ),
            MetaState::Unchanged => unreachable!("state_args called with MetaState::Unchanged"),
        };
        [cycles.into(), steps.into(), pc.into(), last_pc.into(), cur_pc.into(), in_slot.into()]
    }

    /// Get or create the shared cold exit block for exact-timing cycle-limit exits.
    fn cap_exit_block(&mut self, b: &mut FunctionBuilder) -> Block {
        if let Some(blk) = self.cap_exit {
            return blk;
        }
        let blk = b.create_block();
        for ty in [types::I64, types::I64, types::I32, types::I32, types::I32, types::I8] {
            b.append_block_param(blk, ty);
        }
        b.set_cold_block(blk);
        self.cap_exit = Some(blk);
        blk
    }

    /// Get or create the shared cold exit block for exact-timing exits with unchanged state.
    fn cap_exit_unchanged_block(&mut self, b: &mut FunctionBuilder) -> Block {
        if let Some(blk) = self.cap_exit_unchanged {
            return blk;
        }
        let blk = b.create_block();
        b.set_cold_block(blk);
        self.cap_exit_unchanged = Some(blk);
        blk
    }

    /// Get or create the shared cold tail block for memory slow paths with updated run state.
    fn slow_exit_block(&mut self, b: &mut FunctionBuilder) -> Block {
        if let Some(blk) = self.slow_exit {
            return blk;
        }
        let blk = b.create_block();
        for ty in [types::I64, types::I64, types::I32, types::I32, types::I32, types::I8, types::I32] {
            b.append_block_param(blk, ty);
        }
        b.set_cold_block(blk);
        self.slow_exit = Some(blk);
        blk
    }

    /// Get or create the shared cold tail block `(step_pc: I32)` for memory slow paths with
    /// unchanged run state.
    fn slow_exit_unchanged_block(&mut self, b: &mut FunctionBuilder) -> Block {
        if let Some(blk) = self.slow_exit_unchanged {
            return blk;
        }
        let blk = b.create_block();
        b.append_block_param(blk, types::I32);
        b.set_cold_block(blk);
        self.slow_exit_unchanged = Some(blk);
        blk
    }

    /// Emit a branch to the shared exact-timing cycle-limit exit when `over` is true, leaving the
    /// builder in the continuation block.
    pub fn emit_cap_branch(&mut self, b: &mut FunctionBuilder, over: Value) {
        let go = b.create_block();
        if self.meta == MetaState::Unchanged && self.pending_cycles == 0 && self.pending_steps == 0 {
            let bail = self.cap_exit_unchanged_block(b);
            b.ins().brif(over, bail, &[], go, &[]);
        } else {
            let stub = b.create_block();
            b.set_cold_block(stub);
            b.ins().brif(over, stub, &[], go, &[]);
            b.switch_to_block(stub);
            let bail = self.cap_exit_block(b);
            let args = self.state_args(b);
            b.ins().jump(bail, &args);
        }
        b.switch_to_block(go);
    }

    /// Emit the body of a cold memory slow path: jump to the shared cold tail block (which flushes
    /// dirty registers, writes pre-step run state, runs `jit_step`, and returns 0 without rejoining
    /// the hot path).
    ///
    /// If the current block is already terminated, the caller must switch to its own continuation
    /// block after this returns; this function does not switch back to a terminated block.
    fn emit_slow_tail(&mut self, b: &mut FunctionBuilder, _ctx: Value, slow: Block, step_pc: u32) {
        let cur = b.current_block().expect("hot block active");
        // Cranelift forbids leaving a block that has instructions but no terminator. If the hot
        // block already holds code, end it with a jump to a fresh block and resume there. The jump
        // targets the block laid out next, so it is dropped and the hot path gains no instruction.
        let last = b.func.layout.last_inst(cur);
        let resume = match last {
            None => Some(cur),
            Some(inst) if !b.func.dfg.insts[inst].opcode().is_terminator() => {
                let next = b.create_block();
                b.ins().jump(next, &[]);
                Some(next)
            }
            Some(_) => None,
        };
        b.switch_to_block(slow);
        let pc_val = b.ins().iconst(types::I32, i64::from(step_pc));
        if self.meta == MetaState::Unchanged && self.pending_cycles == 0 && self.pending_steps == 0 {
            let bail = self.slow_exit_unchanged_block(b);
            b.ins().jump(bail, &[pc_val.into()]);
        } else {
            let bail = self.slow_exit_block(b);
            let s = self.state_args(b);
            b.ins().jump(bail, &[s[0], s[1], s[2], s[3], s[4], s[5], pc_val.into()]);
        }
        if let Some(resume) = resume {
            b.switch_to_block(resume);
        }
    }

    /// Emit all lazily created shared cold exit blocks at the end of the function.
    pub fn finish_cold_exits(&self, b: &mut FunctionBuilder, ctx: Value) {
        let trusted = MemFlagsData::trusted();
        let cpu = self.regs.k.cpu;
        let store_params = |b: &mut FunctionBuilder, blk: Block| {
            let p = b.block_params(blk);
            let (cycles, steps, pc, last_pc, cur_pc, in_slot) = (p[0], p[1], p[2], p[3], p[4], p[5]);
            b.ins().store(trusted, cycles, ctx, off::CTX_CYCLES);
            b.ins().store(trusted, steps, ctx, off::CTX_STEPS);
            b.ins().store(trusted, last_pc, ctx, off::CTX_LAST_PC);
            b.ins().store(trusted, pc, cpu, cpu_off::PC as i32);
            b.ins().store(trusted, cur_pc, cpu, cpu_off::CUR_PC as i32);
            b.ins().store(trusted, in_slot, cpu, cpu_off::IN_SLOT as i32);
        };
        if let Some(blk) = self.cap_exit_unchanged {
            b.switch_to_block(blk);
            self.regs.flush(b);
            let zero = b.ins().iconst(types::I64, 0);
            b.ins().return_(&[zero]);
        }
        if let Some(blk) = self.cap_exit {
            b.switch_to_block(blk);
            self.regs.flush(b);
            store_params(b, blk);
            let zero = b.ins().iconst(types::I64, 0);
            b.ins().return_(&[zero]);
        }
        if let Some(blk) = self.slow_exit_unchanged {
            b.switch_to_block(blk);
            self.regs.flush(b);
            let step_pc = b.block_params(blk)[0];
            b.ins().call(self.helper, &[ctx, step_pc]);
            let zero = b.ins().iconst(types::I64, 0);
            b.ins().return_(&[zero]);
        }
        if let Some(blk) = self.slow_exit {
            b.switch_to_block(blk);
            self.regs.flush(b);
            store_params(b, blk);
            let step_pc = b.block_params(blk)[6];
            b.ins().call(self.helper, &[ctx, step_pc]);
            let zero = b.ins().iconst(types::I64, 0);
            b.ins().return_(&[zero]);
        }
    }

    /// Validate `access` and return its host pointer, reusing cached constant chunks or validated
    /// base registers when possible (and hoisting multi-access base checks using `tail_steps`).
    fn resolve_access(
        &mut self,
        b: &mut FunctionBuilder,
        ctx: Value,
        access: Access,
        step_pc: u32,
        tail_steps: &[StepInfo],
        tail_keys: &[Key],
    ) -> Value {
        match access.kind {
            AddrKind::Const(addr) => {
                // Check alignment at compile time.
                if addr & (u32::from(access.width) - 1) != 0 {
                    let slow = b.create_block();
                    b.set_cold_block(slow);
                    b.ins().jump(slow, &[]);
                    let dead = b.create_block();
                    b.switch_to_block(dead);
                    self.emit_slow_tail(b, ctx, slow, step_pc);
                    return b.ins().iconst(types::I64, 0);
                }
                let chunk = (addr >> 24) as u8;
                let delta = if let Some(&(_, d)) = self.valid_const_chunks.iter().find(|&&(c, _)| c == chunk) {
                    d
                } else {
                    let slow = b.create_block();
                    b.set_cold_block(slow);
                    let d = b.ins().load(types::I64, MemFlagsData::trusted(), self.regs.k.ram_map, i32::from(chunk) * 8);
                    let invalid = b.ins().icmp_imm_s(IntCC::SignedLessThan, d, 0);
                    let ok = b.create_block();
                    b.ins().brif(invalid, slow, &[], ok, &[]);
                    b.switch_to_block(ok);
                    self.emit_slow_tail(b, ctx, slow, step_pc);
                    self.valid_const_chunks.push((chunk, d));
                    d
                };
                if access.write {
                    let slow = b.create_block();
                    b.set_cold_block(slow);
                    check_code_page_const(b, ctx, addr, slow);
                    self.emit_slow_tail(b, ctx, slow, step_pc);
                }
                b.ins().iadd_imm_u(delta, i64::from(addr))
            }
            AddrKind::Affine { reg: base_r, disp } => {
                // Fast path: reuse an already-validated base pointer for `base_r`.
                if let Some((host_origin, off)) = self.addr.reuse(base_r, disp, access.width, access.write) {
                    return if off == 0 { host_origin } else { b.ins().iadd_imm_u(host_origin, i64::from(off)) };
                }
                // Check if upcoming steps reuse `base_r` affinely; if so, validate the whole range once.
                let scan =
                    scan_base_uses(base_r, disp, access.width, access.write, self.addr.const_r, tail_steps, tail_keys);
                if scan.count >= 2 {
                    let origin = reg(b, &mut self.regs, base_r);
                    let slow = b.create_block();
                    b.set_cold_block(slow);
                    let (host_origin, vb) = check_ram_range(b, ctx, self.regs.k, origin, scan, slow);
                    self.emit_slow_tail(b, ctx, slow, step_pc);
                    self.addr.validate(base_r, vb);
                    return if disp == 0 { host_origin } else { b.ins().iadd_imm_u(host_origin, i64::from(disp)) };
                }
                // Single access to `base_r`: emit fast combined delta + align (+ code_bits) check.
                let base_val = reg(b, &mut self.regs, base_r);
                let addr = if disp == 0 { base_val } else { b.ins().iadd_imm_u(base_val, i64::from(disp)) };
                let slow = b.create_block();
                b.set_cold_block(slow);
                let ptr = check_ram_fast(b, ctx, self.regs.k, addr, access.width, access.write, slow);
                self.emit_slow_tail(b, ctx, slow, step_pc);
                ptr
            }
            AddrKind::Dynamic(addr) => {
                let slow = b.create_block();
                b.set_cold_block(slow);
                let ptr = check_ram_fast(b, ctx, self.regs.k, addr, access.width, access.write, slow);
                self.emit_slow_tail(b, ctx, slow, step_pc);
                ptr
            }
        }
    }

    /// Inline fast path for `LDC Rm, SR` in privileged mode (`MD = 1`, non-delayed, last step of
    /// its unit). When `(new_sr ^ old_sr) & (MD | RB | BL | FD) == 0`, updates `cpu.sr` and `Reg::T`
    /// inline without calling `jit_step`:
    /// - if `new_imask < old_imask` (interrupts may have become unmasked), flushes and returns 0
    ///   so the host checks `pending_interrupt`;
    /// - if `new_imask >= old_imask` (raising or keeping IMASK, e.g. `disable_irq`), continues into
    ///   the unit's normal exit / region edge / chain!
    ///
    /// Any bank/mode/BL/FD change takes the cold `jit_step` slow tail from the pre-step state.
    pub fn emit_ldc_sr_fast(&mut self, b: &mut FunctionBuilder, ctx: Value, step: StepInfo) {
        let trusted = MemFlagsData::trusted();
        let cpu = self.regs.k.cpu;
        let rn = n(step.raw);
        let val = reg(b, &mut self.regs, rn);
        let new_sr = b.ins().band_imm_u(val, i64::from(sr::VALID));
        let old_sr = b.ins().load(types::I32, trusted, cpu, cpu_off::SR as i32);
        let xor = b.ins().bxor(old_sr, new_sr);
        let mode_mask = sr::MD | sr::RB | sr::BL | sr::FD;
        let mode_changed = b.ins().band_imm_u(xor, i64::from(mode_mask));
        let slow = b.create_block();
        b.set_cold_block(slow);
        let fast = b.create_block();
        b.ins().brif(mode_changed, slow, &[], fast, &[]);
        self.emit_slow_tail(b, ctx, slow, step.pc);

        b.switch_to_block(fast);
        b.ins().store(trusted, new_sr, cpu, cpu_off::SR as i32);
        let t_bit = b.ins().band_imm_u(new_sr, 1);
        self.regs.set(b, Reg::T, t_bit);
        self.pending_cycles += 1;
        self.pending_steps += 1;
        self.meta = MetaState::Known {
            next_pc: PcVal::Const(step.pc.wrapping_add(2)),
            cur_pc: step.pc,
            in_slot: false,
            last_pc: step.pc,
        };

        let old_imask = b.ins().band_imm_u(old_sr, i64::from(sr::IMASK));
        let new_imask = b.ins().band_imm_u(new_sr, i64::from(sr::IMASK));
        let unmasked = b.ins().icmp(IntCC::UnsignedLessThan, new_imask, old_imask);
        let exit_blk = b.create_block();
        b.set_cold_block(exit_blk);
        let cont_blk = b.create_block();
        b.ins().brif(unmasked, exit_blk, &[], cont_blk, &[]);

        let saved_mask = self.regs.unflushed_mask();
        b.switch_to_block(exit_blk);
        self.regs.flush(b);
        let _ = self.store_state(b, ctx, true);
        let zero = b.ins().iconst(types::I64, 0);
        b.ins().return_(&[zero]);

        b.switch_to_block(cont_blk);
        self.regs.set_unflushed_mask(saved_mask);
    }

    /// Emit one step (the first step of `tail_steps`, with corresponding keys `tail_keys`). Inline
    /// steps never exit on their fast path (a failed memory check takes a non-rejoining cold tail
    /// exit); non-inline helper steps branch to a cold exit block if `jit_step` signals exit.
    pub fn emit(&mut self, b: &mut FunctionBuilder, ctx: Value, tail_steps: &[StepInfo], tail_keys: &[Key]) {
        let step = tail_steps[0];
        let is_last = tail_steps.len() == 1;
        let mode = Mode::of(self.key);
        let fp = Footprint::of_step(step, self.key);
        let Some(plan) = plan(step, self.key) else {
            self.emit_helper_step(b, ctx, step.pc, fp, is_last);
            return;
        };
        let next_pc = step.pc.wrapping_add(2);
        match plan {
            Plan::Simple(op) => {
                if let Some(val) = self.pool_const(op, step.pc, step.raw) {
                    let v = b.ins().iconst(types::I32, i64::from(val));
                    let ni = n(step.raw);
                    set_reg(b, &mut self.regs, ni, v);
                    self.addr.set_const(ni, val);
                } else {
                    let access = mem_access(b, &mut self.regs, &self.addr.const_r, op, step.pc, step.raw, mode);
                    let ptr = access.map(|acc| self.resolve_access(b, ctx, acc, step.pc, tail_steps, tail_keys));
                    effect(b, &mut self.regs, op, step.raw, step.pc, ptr, mode);
                    self.addr.update(op, step.raw, step.pc, mode);
                }
                self.pending_cycles += 1;
                self.pending_steps += 1;
                self.meta = MetaState::Known {
                    next_pc: PcVal::Const(next_pc),
                    cur_pc: step.pc,
                    in_slot: false,
                    last_pc: step.pc,
                };
            }
            Plan::Branch { op, slot: None } => {
                // BT/BF at the end of a unit: taken jumps to the target, not taken falls through.
                let t = t_bit(b, &mut self.regs);
                let taken = if op == Op::Bt { t } else { b.ins().bxor_imm_u(t, 1) };
                let target = b.ins().iconst(types::I32, i64::from(branch_target(step.pc, step.raw, false)));
                let fall = b.ins().iconst(types::I32, i64::from(next_pc));
                let pc_next = b.ins().select(taken, target, fall);
                b.def_var(self.vars.pc, pc_next);
                self.pending_cycles += 1;
                self.pending_steps += 1;
                self.meta = MetaState::Known {
                    next_pc: PcVal::Var,
                    cur_pc: step.pc,
                    in_slot: false,
                    last_pc: step.pc,
                };
            }
            Plan::Branch { op: op @ (Op::BtS | Op::BfS), slot: Some(slot) } => {
                self.emit_cond_slot(b, ctx, step, op, slot, mode);
            }
            Plan::Branch { op, slot: Some(slot) } => {
                // Unconditional delayed branch. Its target is read before the slot runs.
                let slot_pc = next_pc;
                let slot_access = mem_access(b, &mut self.regs, &self.addr.const_r, slot, slot_pc, step.slot, mode);
                let ptr =
                    slot_access.map(|acc| self.resolve_access(b, ctx, acc, step.pc, &tail_steps[..1], &tail_keys[..1]));
                let const_target = match op {
                    Op::Bra | Op::Bsr => Some(branch_target(step.pc, step.raw, true)),
                    Op::Jmp | Op::Jsr => self.addr.const_r[n(step.raw)],
                    Op::Braf | Op::Bsrf => {
                        self.addr.const_r[n(step.raw)].map(|v| step.pc.wrapping_add(4).wrapping_add(v))
                    }
                    _ => None,
                };
                let target = if const_target.is_none() {
                    Some(unconditional_target(b, &mut self.regs, op, step.pc, step.raw))
                } else {
                    None
                };
                if matches!(op, Op::Bsr | Op::Jsr | Op::Bsrf) {
                    let link = b.ins().iconst(types::I32, i64::from(step.pc.wrapping_add(4)));
                    self.regs.set(b, Reg::PR, link);
                }
                effect(b, &mut self.regs, slot, step.slot, slot_pc, ptr, mode);
                self.addr.update(slot, step.slot, slot_pc, mode);
                self.pending_cycles += 2;
                self.pending_steps += 1;
                let next_pc = match (const_target, target) {
                    (Some(c), _) => PcVal::Const(c),
                    (None, Some(v)) => {
                        b.def_var(self.vars.pc, v);
                        PcVal::Var
                    }
                    _ => unreachable!(),
                };
                self.meta = MetaState::Known {
                    next_pc,
                    cur_pc: slot_pc,
                    in_slot: true,
                    last_pc: step.pc,
                };
            }
        }
    }

    /// Emit a non-inline step via `jit_step`. If `jit_step` signals exit, a cold exit block
    /// flushes only the remaining dirty registers (those outside `fp`) and returns 0 without
    /// touching `ctx`/`cpu` run state (already written by `jit_step`).
    fn emit_helper_step(&mut self, b: &mut FunctionBuilder, ctx: Value, pc: u32, fp: Footprint, is_last: bool) {
        let flush_mask = fp.read | fp.write;
        self.regs.flush_regs(b, flush_mask);
        let _ = self.store_state(b, ctx, true);
        let pc_val = b.ins().iconst(types::I32, i64::from(pc));
        let call = b.ins().call(self.helper, &[ctx, pc_val]);
        let packed = b.inst_results(call)[0];
        let leave = b.ins().band_imm_u(packed, 1);
        let exit_blk = b.create_block();
        b.set_cold_block(exit_blk);
        let cont = b.create_block();
        b.ins().brif(leave, exit_blk, &[], cont, &[]);

        b.switch_to_block(exit_blk);
        self.regs.flush_regs(b, !flush_mask);
        let zero = b.ins().iconst(types::I64, 0);
        b.ins().return_(&[zero]);

        b.switch_to_block(cont);
        self.vars.load_counts(b, ctx);
        self.pending_cycles = 0;
        self.pending_steps = 0;
        if is_last {
            self.vars.load_meta(b, ctx, self.regs.k.cpu, None);
            self.meta = MetaState::InVars;
        } else {
            self.meta = MetaState::Unchanged;
        }
        self.regs.reload_regs(b, fp.write);
        self.regs.forget(fp.write);
        self.reset_addr_cache();
    }

    /// Emit the delay slot of a conditional branch (`BT/S`, `BF/S`) on its taken path. Called with
    /// pre-step `pending_cycles`, `pending_steps` and `meta` so a failed slot memory check hands
    /// the whole step back to `jit_step`.
    pub fn emit_branch_slot(&mut self, b: &mut FunctionBuilder, ctx: Value, step: StepInfo, slot: Op) {
        let mode = Mode::of(self.key);
        let slot_pc = step.pc.wrapping_add(2);
        let access = mem_access(b, &mut self.regs, &self.addr.const_r, slot, slot_pc, step.slot, mode);
        let ptr = access.map(|acc| self.resolve_access(b, ctx, acc, step.pc, &[step], &[self.key]));
        effect(b, &mut self.regs, slot, step.slot, slot_pc, ptr, mode);
        self.addr.update(slot, step.slot, slot_pc, mode);
    }

    /// BT/S and BF/S: when taken, the branch and its slot run in this step (2 cycles); when not
    /// taken, the step is the branch alone (1 cycle) and the slot is the next step. A failed slot
    /// memory check takes the cold tail exit with the pre-step state so `jit_step` runs the whole
    /// step from the start.
    fn emit_cond_slot(&mut self, b: &mut FunctionBuilder, ctx: Value, step: StepInfo, op: Op, slot: Op, mode: Mode) {
        let t = t_bit(b, &mut self.regs);
        let taken_flag = if op == Op::BtS { t } else { b.ins().bxor_imm_u(t, 1) };
        let taken = b.create_block();
        let not_taken = b.create_block();
        let end = b.create_block();
        b.ins().brif(taken_flag, taken, &[], not_taken, &[]);

        let before_unflushed = self.regs.unflushed_mask();
        let saved_cyc = self.pending_cycles;
        let saved_stp = self.pending_steps;

        b.switch_to_block(taken);
        let slot_pc = step.pc.wrapping_add(2);
        let access = mem_access(b, &mut self.regs, &self.addr.const_r, slot, slot_pc, step.slot, mode);
        let ptr = access.map(|acc| self.resolve_access(b, ctx, acc, step.pc, &[step], &[self.key]));
        effect(b, &mut self.regs, slot, step.slot, slot_pc, ptr, mode);
        let cyc = b.use_var(self.vars.cycles);
        let cyc = b.ins().iadd_imm_u(cyc, (saved_cyc + 2) as i64);
        b.def_var(self.vars.cycles, cyc);
        let count = b.use_var(self.vars.steps);
        let count = b.ins().iadd_imm_u(count, (saved_stp + 1) as i64);
        b.def_var(self.vars.steps, count);
        let target = b.ins().iconst(types::I32, i64::from(branch_target(step.pc, step.raw, false)));
        b.def_var(self.vars.pc, target);
        let cur = b.ins().iconst(types::I32, i64::from(slot_pc));
        b.def_var(self.vars.cur_pc, cur);
        let sl = b.ins().iconst(types::I8, 1);
        b.def_var(self.vars.in_slot, sl);
        let last = b.ins().iconst(types::I32, i64::from(step.pc));
        b.def_var(self.vars.last_pc, last);
        let taken_mask = self.regs.unflushed_mask();
        b.ins().jump(end, &[]);

        b.switch_to_block(not_taken);
        self.regs.set_unflushed_mask(before_unflushed);
        let cyc = b.use_var(self.vars.cycles);
        let cyc = b.ins().iadd_imm_u(cyc, (saved_cyc + 1) as i64);
        b.def_var(self.vars.cycles, cyc);
        let count = b.use_var(self.vars.steps);
        let count = b.ins().iadd_imm_u(count, (saved_stp + 1) as i64);
        b.def_var(self.vars.steps, count);
        let next = b.ins().iconst(types::I32, i64::from(slot_pc));
        b.def_var(self.vars.pc, next);
        let cur = b.ins().iconst(types::I32, i64::from(step.pc));
        b.def_var(self.vars.cur_pc, cur);
        let sl = b.ins().iconst(types::I8, 0);
        b.def_var(self.vars.in_slot, sl);
        let last = b.ins().iconst(types::I32, i64::from(step.pc));
        b.def_var(self.vars.last_pc, last);
        b.ins().jump(end, &[]);

        b.switch_to_block(end);
        self.regs.set_unflushed_mask(taken_mask & before_unflushed);
        self.pending_cycles = 0;
        self.pending_steps = 0;
        self.meta = MetaState::InVars;
        self.reset_addr_cache();
    }
}

/// The branch target of a PC-relative branch: `pc + 4 + disp * 2` for BT/BF/S forms and
/// `pc + 4 + disp12 * 2` for BRA/BSR (delayed), both relative to the branch's own PC.
pub(crate) const fn branch_target(pc: u32, raw: u16, long: bool) -> u32 {
    if long {
        pc.wrapping_add(4).wrapping_add(s12(raw).wrapping_mul(2))
    } else {
        pc.wrapping_add(4).wrapping_add(s8imm(raw).wrapping_mul(2))
    }
}

/// The T bit as a 0/1 `i32` value.
fn t_bit(b: &mut FunctionBuilder, rc: &mut RegCache) -> Value {
    rc.get(b, Reg::T)
}

/// The target of an unconditional delayed branch, read before the slot runs.
fn unconditional_target(b: &mut FunctionBuilder, rc: &mut RegCache, op: Op, pc: u32, raw: u16) -> Value {
    match op {
        Op::Bra | Op::Bsr => b.ins().iconst(types::I32, i64::from(branch_target(pc, raw, true))),
        Op::Braf | Op::Bsrf => {
            let off = reg(b, rc, n(raw));
            b.ins().iadd_imm_u(off, i64::from(pc.wrapping_add(4)))
        }
        Op::Jmp | Op::Jsr => reg(b, rc, n(raw)),
        Op::Rts => rc.get(b, Reg::PR),
        _ => unreachable!("not an unconditional delayed branch: {op:?}"),
    }
}

/// Bytes a memory operation of `op` accesses with FPSCR.SZ = 0: 1, 2 or 4. With SZ = 1 the FMOV
/// family accesses 8 (see `mem_access`).
pub(crate) const fn mem_width(op: Op) -> u8 {
    match op {
        Op::MovBLoad
        | Op::MovBLoadDisp
        | Op::MovBLoadR0
        | Op::MovBLoadGbr
        | Op::MovBStore
        | Op::MovBStoreDisp
        | Op::MovBStoreR0
        | Op::MovBStoreGbr
        | Op::MovBPush
        | Op::MovBPop => 1,
        Op::MovWPc
        | Op::MovWLoad
        | Op::MovWLoadDisp
        | Op::MovWLoadR0
        | Op::MovWLoadGbr
        | Op::MovWStore
        | Op::MovWStoreDisp
        | Op::MovWStoreR0
        | Op::MovWStoreGbr
        | Op::MovWPush
        | Op::MovWPop => 2,
        _ => 4,
    }
}

/// The Cranelift integer type of a `width`-byte memory value (1, 2 or 4). The 8-byte FMOV
/// accesses are two I32 words and never ask for a type here.
const fn mem_ty(width: u8) -> Type {
    match width {
        1 => types::I8,
        2 => types::I16,
        4 => types::I32,
        _ => panic!("no integer memory type for this width"),
    }
}

/// Load a `width`-byte value from `ptr`, sign-extended to I32.
fn load_sx(b: &mut FunctionBuilder, ptr: Value, width: u8) -> Value {
    let v = b.ins().load(mem_ty(width), MemFlagsData::trusted(), ptr, 0);
    if width == 4 { v } else { b.ins().sextend(types::I32, v) }
}

/// Store the low `width` bytes of the I32 value `v` to `ptr`.
fn store_w(b: &mut FunctionBuilder, ptr: Value, width: u8, v: Value) {
    let x = if width == 4 { v } else { b.ins().ireduce(mem_ty(width), v) };
    b.ins().store(MemFlagsData::trusted(), x, ptr, 0);
}

/// The address `GBR + offset`, with GBR read from the CPU (GBR is not cached).
fn gbr_addr(b: &mut FunctionBuilder, rc: &RegCache, offset: i64) -> Value {
    let gbr = b.ins().load(types::I32, MemFlagsData::trusted(), rc.k.cpu, offset_of!(sh4::Cpu, gbr) as i32);
    b.ins().iadd_imm_u(gbr, offset)
}

/// Offset in `Cpu` of the field a memory-form system move reads or writes.
fn sys_field(op: Op) -> i32 {
    (match op {
        Op::LdcLGbr | Op::StcLGbr => offset_of!(sh4::Cpu, gbr),
        Op::LdcLVbr | Op::StcLVbr => offset_of!(sh4::Cpu, vbr),
        Op::LdcLSsr | Op::StcLSsr => offset_of!(sh4::Cpu, ssr),
        Op::LdcLSpc | Op::StcLSpc => offset_of!(sh4::Cpu, spc),
        Op::LdcLDbr | Op::StcLDbr => offset_of!(sh4::Cpu, dbr),
        Op::StcLSgr => offset_of!(sh4::Cpu, sgr),
        Op::LdsLMach | Op::StsLMach => offset_of!(sh4::Cpu, mach),
        Op::LdsLMacl | Op::StsLMacl => offset_of!(sh4::Cpu, macl),
        _ => unreachable!("not a system memory move: {op:?}"),
    }) as i32
}

/// Classify a memory instruction statically (without emitting IR) into `(base_reg, disp, width, write)`
/// when it is affine in a general register, or `None` if not affine (PC-relative, GBR, or dynamic R0).
fn classify_affine(op: Op, raw: u16, mode: Mode, const_r: &[Option<u32>; 16]) -> Option<(usize, i32, u8, bool)> {
    let (ni, mi) = (n(raw), m(raw));
    let width = if mode.fmov_pairs && is_fpu_mem(op) { 8 } else { mem_width(op) };
    let disp = d4(raw).cast_signed() * i32::from(width);
    match op {
        Op::MovLLoad | Op::MovBLoad | Op::MovWLoad | Op::MovLPop | Op::MovBPop | Op::MovWPop | Op::FmovPop | Op::FmovLoad => {
            Some((mi, 0, width, false))
        }
        Op::MovLLoadDisp | Op::MovBLoadDisp | Op::MovWLoadDisp => Some((mi, disp, width, false)),
        Op::MovLLoadR0 | Op::MovBLoadR0 | Op::MovWLoadR0 | Op::FmovLoadR0 => {
            if mi != 0 {
                const_r[0].map(|c| (mi, c.cast_signed(), width, false))
            } else {
                None
            }
        }
        Op::MovLStore | Op::MovBStore | Op::MovWStore | Op::FmovStore => Some((ni, 0, width, true)),
        Op::MovLStoreDisp => Some((ni, disp, width, true)),
        Op::MovBStoreDisp | Op::MovWStoreDisp => Some((mi, disp, width, true)),
        Op::MovLStoreR0 | Op::MovBStoreR0 | Op::MovWStoreR0 | Op::FmovStoreR0 => {
            if ni != 0 {
                const_r[0].map(|c| (ni, c as i32, width, true))
            } else {
                None
            }
        }
        Op::MovLPush | Op::MovBPush | Op::MovWPush | Op::StsLPr | Op::FmovPush => Some((ni, -i32::from(width), width, true)),
        Op::LdsLPr
        | Op::LdsLMach
        | Op::LdsLMacl
        | Op::LdcLGbr
        | Op::LdsLFpul
        | Op::LdsLFpscr
        | Op::LdcLSsr
        | Op::LdcLSpc
        | Op::LdcLVbr
        | Op::LdcLDbr => Some((ni, 0, 4, false)),
        Op::StsLMach
        | Op::StsLMacl
        | Op::StcLGbr
        | Op::StcLSsr
        | Op::StcLSpc
        | Op::StcLVbr
        | Op::StcLDbr
        | Op::StcLSgr
        | Op::StsLFpul
        | Op::StsLFpscr => Some((ni, -4, 4, true)),
        _ => None,
    }
}

/// Scan forward through `tail_steps` to find consecutive affine accesses to `base_r` before it is
/// overwritten non-affinely, keeping the combined range within 2048 bytes (<= 2 4 KiB pages).
#[allow(clippy::too_many_lines, reason = "forward affine abstract interpreter over SH-4 opcodes")]
pub(crate) fn scan_base_uses(
    base_r: usize,
    first_disp: i32,
    first_width: u8,
    first_write: bool,
    mut const_r: [Option<u32>; 16],
    tail_steps: &[StepInfo],
    tail_keys: &[Key],
) -> BaseScan {
    const MAX_SPAN: i32 = 2048;
    let first_end = first_disp + i32::from(first_width) - 1;
    let mut scan = BaseScan {
        count: 1,
        min_off: first_disp,
        max_end: first_end,
        max_align: first_width,
        has_write: first_write,
        min_w_off: if first_write { first_disp } else { i32::MAX },
        max_w_end: if first_write { first_end } else { i32::MIN },
    };
    let mut delta: i32 = 0;

    // Advance `delta` and `const_r` for step 0's own effect before scanning step 1..
    let step_op_update = |op: Op, raw: u16, pc: u32, mode: Mode, const_r: &mut [Option<u32>; 16], delta: &mut i32| -> bool {
        let (ni, mi) = (n(raw), m(raw));
        match op {
            Op::Nop
            | Op::Tst
            | Op::TstI
            | Op::CmpEq
            | Op::CmpEqI
            | Op::CmpHs
            | Op::CmpHi
            | Op::CmpGe
            | Op::CmpGt
            | Op::CmpPz
            | Op::CmpPl
            | Op::MulL
            | Op::MulsW
            | Op::MuluW
            | Op::Dmuls
            | Op::Dmulu
            | Op::Div0u
            | Op::Div0s
            | Op::LdsMach
            | Op::LdsMacl
            | Op::LdsPr
            | Op::Fadd
            | Op::Fsub
            | Op::Fmul
            | Op::Fdiv
            | Op::Fmac
            | Op::Fipr
            | Op::FcmpEq
            | Op::FcmpGt
            | Op::Fabs
            | Op::Fneg
            | Op::Fldi0
            | Op::Fldi1
            | Op::Flds
            | Op::Fsts
            | Op::Float
            | Op::Ftrc
            | Op::LdsFpul
            | Op::LdsFpscr
            | Op::Frchg
            | Op::Fschg
            | Op::Fmov
            | Op::FmovLoad
            | Op::FmovLoadR0
            | Op::FmovStore
            | Op::FmovStoreR0
            | Op::MovBStore
            | Op::MovWStore
            | Op::MovLStore
            | Op::MovBStoreDisp
            | Op::MovWStoreDisp
            | Op::MovLStoreDisp
            | Op::MovBStoreR0
            | Op::MovWStoreR0
            | Op::MovLStoreR0
            | Op::MovBStoreGbr
            | Op::MovWStoreGbr
            | Op::MovLStoreGbr => true,
            Op::MovI => {
                if ni == base_r {
                    return false;
                }
                const_r[ni] = Some(s8imm(raw));
                true
            }
            Op::Mova => {
                if base_r == 0 {
                    return false;
                }
                const_r[0] = Some((pc & !3).wrapping_add(4).wrapping_add(u8imm(raw) * 4));
                true
            }
            Op::AddI => {
                let k = s8imm(raw) as i32;
                const_r[ni] = const_r[ni].map(|v| v.wrapping_add(k as u32));
                if ni == base_r {
                    if let Some(d) = delta.checked_add(k) {
                        *delta = d;
                    } else {
                        return false;
                    }
                }
                true
            }
            Op::MovRR => {
                if ni == base_r {
                    return false;
                }
                const_r[ni] = const_r[mi];
                true
            }
            Op::ExtuB | Op::ExtuW | Op::ExtsB | Op::ExtsW => {
                if ni == base_r {
                    return false;
                }
                const_r[ni] = const_r[mi].map(|v| match op {
                    Op::ExtuB => v & 0xFF,
                    Op::ExtuW => v & 0xFFFF,
                    Op::ExtsB => (v as i8) as i32 as u32,
                    _ => (v as i16) as i32 as u32,
                });
                true
            }
            Op::MovBPop | Op::MovWPop | Op::MovLPop => {
                let w = i32::from(mem_width(op));
                if ni == base_r {
                    return false;
                }
                const_r[ni] = None;
                if mi == base_r {
                    if let Some(d) = delta.checked_add(w) {
                        *delta = d;
                    } else {
                        return false;
                    }
                } else {
                    const_r[mi] = const_r[mi].map(|v| v.wrapping_add(w as u32));
                }
                true
            }
            Op::FmovPop => {
                let w = if mode.fmov_pairs { 8 } else { 4 };
                if mi == base_r {
                    if let Some(d) = delta.checked_add(w) {
                        *delta = d;
                    } else {
                        return false;
                    }
                } else {
                    const_r[mi] = const_r[mi].map(|v| v.wrapping_add(w as u32));
                }
                true
            }
            Op::MovBPush | Op::MovWPush | Op::MovLPush | Op::StsLPr | Op::FmovPush => {
                let w = if mode.fmov_pairs && is_fpu_mem(op) { 8 } else { i32::from(mem_width(op)) };
                if ni == base_r {
                    if let Some(d) = delta.checked_add(-w) {
                        *delta = d;
                    } else {
                        return false;
                    }
                } else {
                    const_r[ni] = const_r[ni].map(|v| v.wrapping_sub(w as u32));
                }
                true
            }
            Op::LdsLPr
            | Op::LdsLMach
            | Op::LdsLMacl
            | Op::LdcLGbr
            | Op::LdsLFpul
            | Op::LdsLFpscr
            | Op::LdcLSsr
            | Op::LdcLSpc
            | Op::LdcLVbr
            | Op::LdcLDbr => {
                if ni == base_r {
                    if let Some(d) = delta.checked_add(4) {
                        *delta = d;
                    } else {
                        return false;
                    }
                } else {
                    const_r[ni] = const_r[ni].map(|v| v.wrapping_add(4));
                }
                true
            }
            Op::StsLMach
            | Op::StsLMacl
            | Op::StcLGbr
            | Op::StcLSsr
            | Op::StcLSpc
            | Op::StcLVbr
            | Op::StcLDbr
            | Op::StcLSgr
            | Op::StsLFpul
            | Op::StsLFpscr => {
                if ni == base_r {
                    if let Some(d) = delta.checked_add(-4) {
                        *delta = d;
                    } else {
                        return false;
                    }
                } else {
                    const_r[ni] = const_r[ni].map(|v| v.wrapping_sub(4));
                }
                true
            }
            Op::AndI
            | Op::OrI
            | Op::XorI
            | Op::MovBLoadDisp
            | Op::MovWLoadDisp
            | Op::MovBLoadGbr
            | Op::MovWLoadGbr
            | Op::MovLLoadGbr => {
                if base_r == 0 {
                    return false;
                }
                const_r[0] = None;
                true
            }
            _ => {
                if ni == base_r {
                    return false;
                }
                const_r[ni] = None;
                true
            }
        }
    };

    // Process step 0's own effect first.
    let s0 = tail_steps[0];
    let m0 = Mode::of(tail_keys[0]);
    if let Some(Plan::Simple(op0)) = plan(s0, tail_keys[0]) {
        if !step_op_update(op0, s0.raw, s0.pc, m0, &mut const_r, &mut delta) {
            return scan;
        }
    } else {
        return scan;
    }

    for (&st, &key) in tail_steps[1..].iter().zip(&tail_keys[1..]) {
        let mode = Mode::of(key);
        let Some(pl) = plan(st, key) else {
            break;
        };
        match pl {
            Plan::Simple(op) => {
                if let Some((r, disp, w, wr)) = classify_affine(op, st.raw, mode, &const_r)
                    && r == base_r
                    && let Some(off) = delta.checked_add(disp)
                {
                    let end = off.saturating_add(i32::from(w) - 1);
                    let new_min = scan.min_off.min(off);
                    let new_max = scan.max_end.max(end);
                    let new_align = scan.max_align.max(w);
                    // Only merge if span stays within MAX_SPAN and offset alignment matches.
                    let align_ok = ((first_disp - new_min) & (i32::from(first_width) - 1)) == 0
                        && ((off - new_min) & (i32::from(w) - 1)) == 0
                        && ((new_min - scan.min_off) & (i32::from(scan.max_align) - 1)) == 0;
                    if new_max - new_min <= MAX_SPAN && align_ok {
                        scan.count += 1;
                        scan.min_off = new_min;
                        scan.max_end = new_max;
                        scan.max_align = new_align;
                        if wr {
                            scan.has_write = true;
                            scan.min_w_off = scan.min_w_off.min(off);
                            scan.max_w_end = scan.max_w_end.max(end);
                        }
                    }
                }
                if !step_op_update(op, st.raw, st.pc, mode, &mut const_r, &mut delta) {
                    break;
                }
            }
            Plan::Branch { slot: None, .. } => {
                // Mid-unit BT/BF: fall-through keeps the same registers.
            }
            Plan::Branch { slot: Some(slot), .. } => {
                // Last step of the unit (or BRA/BSR continuation): check the delay slot too.
                if let Some((r, disp, w, wr)) = classify_affine(slot, st.slot, mode, &const_r)
                    && r == base_r
                    && let Some(off) = delta.checked_add(disp)
                {
                    let end = off.saturating_add(i32::from(w) - 1);
                    let new_min = scan.min_off.min(off);
                    let new_max = scan.max_end.max(end);
                    let new_align = scan.max_align.max(w);
                    let align_ok = ((first_disp - new_min) & (i32::from(first_width) - 1)) == 0
                        && ((off - new_min) & (i32::from(w) - 1)) == 0
                        && ((new_min - scan.min_off) & (i32::from(scan.max_align) - 1)) == 0;
                    if new_max - new_min <= MAX_SPAN && align_ok {
                        scan.count += 1;
                        scan.min_off = new_min;
                        scan.max_end = new_max;
                        scan.max_align = new_align;
                        if wr {
                            scan.has_write = true;
                            scan.min_w_off = scan.min_w_off.min(off);
                            scan.max_w_end = scan.max_w_end.max(end);
                        }
                    }
                }
                if !step_op_update(slot, st.slot, st.pc.wrapping_add(2), mode, &mut const_r, &mut delta) {
                    break;
                }
            }
        }
    }
    scan
}

/// How a memory instruction forms its guest address, from the registers as they are before it and
/// what `const_r` knows of them (see [`access_form`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AddrForm {
    /// A compile-time constant address.
    Const(u32),
    /// `r[reg] + disp`.
    Affine { reg: usize, disp: i32 },
    /// `R0 + r[reg]`, neither known at compile time (`reg` may be 0).
    R0Plus(usize),
    /// `GBR + off`.
    Gbr(u32),
}

/// The memory access of an instruction, if it has one: its address form, whether it is a store,
/// and its width. The address is from the registers and `const_r` as they are before the
/// instruction; `pc` is the instruction's own PC (PC-relative forms). With FPSCR.SZ = 1 an FMOV
/// memory form is one 8-byte access (the push and pop step Rn/Rm by 8). Both backends classify
/// accesses with this.
pub(crate) fn access_form(
    op: Op,
    pc: u32,
    raw: u16,
    mode: Mode,
    const_r: &[Option<u32>; 16],
) -> Option<(AddrForm, bool, u8)> {
    let (ni, mi) = (n(raw), m(raw));
    let width = if mode.fmov_pairs && is_fpu_mem(op) { 8 } else { mem_width(op) };
    let imm = u8imm(raw);
    let scaled = imm * u32::from(width);
    let disp = d4(raw).cast_signed() * i32::from(width);
    let affine_or_const = |base_r: usize, d: i32| -> AddrForm {
        if let Some(c) = const_r[base_r] {
            AddrForm::Const(c.wrapping_add(d.cast_unsigned()))
        } else {
            AddrForm::Affine { reg: base_r, disp: d }
        }
    };
    let r0_plus = |r: usize| -> AddrForm {
        if let (Some(c0), Some(cr)) = (const_r[0], const_r[r]) {
            AddrForm::Const(c0.wrapping_add(cr))
        } else if r != 0
            && let Some(c0) = const_r[0]
        {
            AddrForm::Affine { reg: r, disp: c0 as i32 }
        } else {
            AddrForm::R0Plus(r)
        }
    };
    let (form, write) = match op {
        Op::MovLPc => (AddrForm::Const((pc & !3).wrapping_add(4).wrapping_add(imm * 4)), false),
        Op::MovWPc => (AddrForm::Const(pc.wrapping_add(4).wrapping_add(imm * 2)), false),
        Op::MovLLoad
        | Op::MovBLoad
        | Op::MovWLoad
        | Op::MovLPop
        | Op::MovBPop
        | Op::MovWPop
        | Op::FmovPop
        | Op::FmovLoad => (affine_or_const(mi, 0), false),
        Op::MovLLoadDisp | Op::MovBLoadDisp | Op::MovWLoadDisp => (affine_or_const(mi, disp), false),
        Op::MovLLoadR0 | Op::MovBLoadR0 | Op::MovWLoadR0 | Op::FmovLoadR0 => (r0_plus(mi), false),
        Op::MovLLoadGbr | Op::MovBLoadGbr | Op::MovWLoadGbr => (AddrForm::Gbr(scaled), false),
        Op::MovLStore | Op::MovBStore | Op::MovWStore | Op::FmovStore => (affine_or_const(ni, 0), true),
        Op::MovLStoreDisp => (affine_or_const(ni, disp), true),
        Op::MovBStoreDisp | Op::MovWStoreDisp => (affine_or_const(mi, disp), true),
        Op::MovLStoreR0 | Op::MovBStoreR0 | Op::MovWStoreR0 | Op::FmovStoreR0 => (r0_plus(ni), true),
        Op::MovLStoreGbr | Op::MovBStoreGbr | Op::MovWStoreGbr => (AddrForm::Gbr(scaled), true),
        Op::MovLPush | Op::MovBPush | Op::MovWPush | Op::StsLPr | Op::FmovPush => {
            (affine_or_const(ni, -i32::from(width)), true)
        }
        Op::LdsLPr
        | Op::LdsLMach
        | Op::LdsLMacl
        | Op::LdcLGbr
        | Op::LdsLFpul
        | Op::LdsLFpscr
        | Op::LdcLSsr
        | Op::LdcLSpc
        | Op::LdcLVbr
        | Op::LdcLDbr => (affine_or_const(ni, 0), false),
        Op::StsLMach
        | Op::StsLMacl
        | Op::StcLGbr
        | Op::StcLSsr
        | Op::StcLSpc
        | Op::StcLVbr
        | Op::StcLDbr
        | Op::StcLSgr
        | Op::StsLFpul
        | Op::StsLFpscr => (affine_or_const(ni, -4), true),
        _ => return None,
    };
    Some((form, write, width))
}

/// Memory access of an instruction, if it has one (see [`access_form`]), with the address of the
/// forms that are not constant or affine computed into a value.
fn mem_access(
    b: &mut FunctionBuilder,
    rc: &mut RegCache,
    const_r: &[Option<u32>; 16],
    op: Op,
    pc: u32,
    raw: u16,
    mode: Mode,
) -> Option<Access> {
    let (form, write, width) = access_form(op, pc, raw, mode, const_r)?;
    let kind = match form {
        AddrForm::Const(a) => AddrKind::Const(a),
        AddrForm::Affine { reg, disp } => AddrKind::Affine { reg, disp },
        AddrForm::R0Plus(r) => {
            let r0 = reg(b, rc, 0);
            let rr = reg(b, rc, r);
            AddrKind::Dynamic(b.ins().iadd(r0, rr))
        }
        AddrForm::Gbr(off) => AddrKind::Dynamic(gbr_addr(b, rc, i64::from(off))),
    };
    Some(Access { kind, write, width })
}

/// Emit the single-bit code-page test for a guest address `addr`: returns 1-bit-in-low-bit value
/// (non-zero if the page holds compiled code).
fn load_code_page_bit(b: &mut FunctionBuilder, code_bits: Value, addr: Value) -> Value {
    let trusted = MemFlagsData::trusted();
    // Physical page index is `(addr & 0x1FFF_FFFF) >> 12`: 17 bits, word = bits 16..6 (11 bits).
    let word = b.ins().ushr_imm_u(addr, 18);
    let word = b.ins().band_imm_u(word, 0x7FF);
    let word64 = b.ins().uextend(types::I64, word);
    let byte = b.ins().ishl_imm_u(word64, 3);
    let slot_addr = b.ins().iadd(code_bits, byte);
    let word_val = b.ins().load(types::I64, trusted, slot_addr, 0);
    let shift = b.ins().ushr_imm_u(addr, 12);
    let shift64 = b.ins().uextend(types::I64, shift);
    let shifted = b.ins().ushr(word_val, shift64);
    b.ins().band_imm_u(shifted, 1)
}

/// Check that the code-page bit of compile-time constant address `addr` is clear.
fn check_code_page_const(b: &mut FunctionBuilder, ctx: Value, addr: u32, slow: Block) {
    let trusted = MemFlagsData::trusted();
    let code_bits = b.ins().load(types::I64, trusted, ctx, off::CTX_CODE_BITS);
    let phys = addr & 0x1FFF_FFFF;
    let word_off = ((phys >> 18) * 8) as i32;
    let bit_mask = 1i64 << ((phys >> 12) & 63);
    let word_val = b.ins().load(types::I64, trusted, code_bits, word_off);
    let hit = b.ins().band_imm_u(word_val, bit_mask);
    let clean = b.create_block();
    b.ins().brif(hit, slow, &[], clean, &[]);
    b.switch_to_block(clean);
}

/// Fast single-access RAM + alignment (+ clean-chunk write) check:
/// - Loads use the 16 MiB `ram_map`: `ptr = ram_map[addr >> 24] + zext(addr)`, testing
///   `RAM_MAP_INVALID | (width - 1)` in one instruction.
/// - Stores use the 1 MiB `write_map`: `ptr = write_map[addr >> 20] + zext(addr)`, testing
///   `RAM_MAP_INVALID | RAM_MAP_CODE | (width - 1)` in one instruction. Clean data chunks skip
///   `code_bits` completely; code-bearing chunks verify `code_bits` in a cold out-of-line block.
fn check_ram_fast(b: &mut FunctionBuilder, ctx: Value, k: Consts, addr: Value, width: u8, write: bool, slow: Block) -> Value {
    let trusted = MemFlagsData::trusted();
    if !write {
        let chunk = b.ins().ushr_imm_u(addr, 24);
        let chunk = b.ins().uextend(types::I64, chunk);
        let entry = b.ins().ishl_imm_u(chunk, 3);
        let entry = b.ins().iadd(k.ram_map, entry);
        let delta = b.ins().load(types::I64, trusted, entry, 0);
        let addr64 = b.ins().uextend(types::I64, addr);
        let ptr = b.ins().iadd(delta, addr64);
        let mask = (RAM_MAP_INVALID | u64::from(width - 1)) as i64;
        let bad = b.ins().band_imm_u(ptr, mask);
        let proceed = b.create_block();
        b.ins().brif(bad, slow, &[], proceed, &[]);
        b.switch_to_block(proceed);
        return ptr;
    }

    let chunk = b.ins().ushr_imm_u(addr, 20);
    let chunk = b.ins().uextend(types::I64, chunk);
    let entry = b.ins().ishl_imm_u(chunk, 3);
    let entry = b.ins().iadd(k.write_map, entry);
    let delta = b.ins().load(types::I64, trusted, entry, 0);
    let addr64 = b.ins().uextend(types::I64, addr);
    let ptr = b.ins().iadd(delta, addr64);

    let mask = (RAM_MAP_INVALID | RAM_MAP_CODE | u64::from(width - 1)) as i64;
    let bad = b.ins().band_imm_u(ptr, mask);
    let cold = b.create_block();
    b.set_cold_block(cold);
    let ok = b.create_block();
    b.append_block_param(ok, types::I64);
    b.ins().brif(bad, cold, &[], ok, &[BlockArg::Value(ptr)]);

    b.switch_to_block(cold);
    let hard_mask = (RAM_MAP_INVALID | u64::from(width - 1)) as i64;
    let hard_bad = b.ins().band_imm_u(ptr, hard_mask);
    let check_code = b.create_block();
    b.set_cold_block(check_code);
    b.ins().brif(hard_bad, slow, &[], check_code, &[]);
    b.switch_to_block(check_code);
    let code_bits = b.ins().load(types::I64, trusted, ctx, off::CTX_CODE_BITS);
    let code = load_code_page_bit(b, code_bits, addr);
    let clean_code = b.create_block();
    b.set_cold_block(clean_code);
    b.ins().brif(code, slow, &[], clean_code, &[]);
    b.switch_to_block(clean_code);
    let clean_ptr = b.ins().band_imm_u(ptr, !(RAM_MAP_CODE as i64));
    b.ins().jump(ok, &[BlockArg::Value(clean_ptr)]);

    b.switch_to_block(ok);
    b.block_params(ok)[0]
}

/// Validate a whole contiguous offset range `[scan.min_off ..= scan.max_end]` around `origin`
/// once: RAM chunk + alignment + same-chunk span (and clean-chunk write check via `write_map` when
/// `scan.has_write`, falling back to a cold 4 KiB `code_bits` check only on code-bearing 1 MiB
/// chunks). Returns `(host_origin, ValidatedBase)`.
fn check_ram_range(
    b: &mut FunctionBuilder,
    ctx: Value,
    k: Consts,
    origin: Value,
    scan: BaseScan,
    slow: Block,
) -> (Value, ValidatedBase<Value>) {
    let trusted = MemFlagsData::trusted();
    let addr_min = if scan.min_off == 0 { origin } else { b.ins().iadd_imm_u(origin, i64::from(scan.min_off)) };
    let range_span = (scan.max_end - scan.min_off) as u32;

    let ptr_min = if scan.has_write {
        let chunk = b.ins().ushr_imm_u(addr_min, 20);
        let chunk = b.ins().uextend(types::I64, chunk);
        let entry = b.ins().ishl_imm_u(chunk, 3);
        let entry = b.ins().iadd(k.write_map, entry);
        let delta = b.ins().load(types::I64, trusted, entry, 0);
        let addr_min64 = b.ins().uextend(types::I64, addr_min);
        let ptr_min = b.ins().iadd(delta, addr_min64);

        let mask = (RAM_MAP_INVALID | RAM_MAP_CODE | u64::from(scan.max_align - 1)) as i64;
        let bad = b.ins().band_imm_u(ptr_min, mask);
        let cold = b.create_block();
        b.set_cold_block(cold);
        let ok_ram = b.create_block();
        b.append_block_param(ok_ram, types::I64);
        b.ins().brif(bad, cold, &[], ok_ram, &[BlockArg::Value(ptr_min)]);

        // Cold path: invalid/unaligned -> slow; code-bearing 1 MiB chunk -> check 4 KiB code_bits.
        b.switch_to_block(cold);
        let hard_mask = (RAM_MAP_INVALID | u64::from(scan.max_align - 1)) as i64;
        let hard_bad = b.ins().band_imm_u(ptr_min, hard_mask);
        let check_code = b.create_block();
        b.set_cold_block(check_code);
        b.ins().brif(hard_bad, slow, &[], check_code, &[]);
        b.switch_to_block(check_code);
        let code_bits = b.ins().load(types::I64, trusted, ctx, off::CTX_CODE_BITS);
        let w_lo = if scan.min_w_off == 0 { origin } else { b.ins().iadd_imm_u(origin, i64::from(scan.min_w_off)) };
        let mut code = load_code_page_bit(b, code_bits, w_lo);
        // `max_w_end` is the last byte written: any two bytes can straddle a page boundary.
        if scan.max_w_end > scan.min_w_off {
            let w_hi = if scan.max_w_end == 0 { origin } else { b.ins().iadd_imm_u(origin, i64::from(scan.max_w_end)) };
            let code_hi = load_code_page_bit(b, code_bits, w_hi);
            code = b.ins().bor(code, code_hi);
        }
        let clean_code = b.create_block();
        b.set_cold_block(clean_code);
        b.ins().brif(code, slow, &[], clean_code, &[]);
        b.switch_to_block(clean_code);
        let clean_ptr = b.ins().band_imm_u(ptr_min, !(RAM_MAP_CODE as i64));
        b.ins().jump(ok_ram, &[BlockArg::Value(clean_ptr)]);

        b.switch_to_block(ok_ram);
        let ptr_min = b.block_params(ok_ram)[0];
        if range_span > 0 {
            let within = b.ins().band_imm_u(addr_min, 0x000F_FFFF);
            let over = b.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, within, i64::from(0x000F_FFFFu32 - range_span));
            let in_chunk = b.create_block();
            b.ins().brif(over, slow, &[], in_chunk, &[]);
            b.switch_to_block(in_chunk);
        }
        ptr_min
    } else {
        let chunk = b.ins().ushr_imm_u(addr_min, 24);
        let chunk = b.ins().uextend(types::I64, chunk);
        let entry = b.ins().ishl_imm_u(chunk, 3);
        let entry = b.ins().iadd(k.ram_map, entry);
        let delta = b.ins().load(types::I64, trusted, entry, 0);
        let addr_min64 = b.ins().uextend(types::I64, addr_min);
        let ptr_min = b.ins().iadd(delta, addr_min64);
        let mask = (RAM_MAP_INVALID | u64::from(scan.max_align - 1)) as i64;
        let bad = b.ins().band_imm_u(ptr_min, mask);
        let ok_ram = b.create_block();
        b.ins().brif(bad, slow, &[], ok_ram, &[]);
        b.switch_to_block(ok_ram);
        if range_span > 0 {
            let within = b.ins().band_imm_u(addr_min, 0x00FF_FFFF);
            let over = b.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, within, i64::from(0x00FF_FFFFu32 - range_span));
            let in_chunk = b.create_block();
            b.ins().brif(over, slow, &[], in_chunk, &[]);
            b.switch_to_block(in_chunk);
        }
        ptr_min
    };

    let host_origin = if scan.min_off == 0 { ptr_min } else { b.ins().iadd_imm_u(ptr_min, -i64::from(scan.min_off)) };
    (host_origin, ValidatedBase::of(host_origin, scan))
}

/// Read guest register `i`.
fn reg(b: &mut FunctionBuilder, rc: &mut RegCache, i: usize) -> Value {
    rc.get(b, Reg::r(i))
}

/// Write guest register `i`.
fn set_reg(b: &mut FunctionBuilder, rc: &mut RegCache, i: usize, v: Value) {
    rc.set(b, Reg::r(i), v);
}

/// Raw bits of FR`i` in `bank`.
fn load_fr(b: &mut FunctionBuilder, rc: &mut RegCache, bank: usize, i: usize) -> Value {
    rc.get(b, Reg::fr(bank, i))
}

/// Store raw bits to FR`i` in `bank`, whose value is not known to be unaffected by the flush.
fn store_fr(b: &mut FunctionBuilder, rc: &mut RegCache, bank: usize, i: usize, v: Value) {
    rc.set(b, Reg::fr(bank, i), v);
    rc.set_unflushed(Reg::fr(bank, i), false);
}

/// Toggle the FPSCR bit `bit` in memory (FRCHG, FSCHG). FPSCR is not cached: it is read only by
/// the helpers and by the key, which the block does not change inside a step.
fn toggle_fpscr(b: &mut FunctionBuilder, cpu: Value, bit: u32) {
    let v = b.ins().load(types::I32, MemFlagsData::trusted(), cpu, off::FPSCR);
    let v = b.ins().bxor_imm_u(v, i64::from(bit));
    b.ins().store(MemFlagsData::trusted(), v, cpu, off::FPSCR);
}

/// Set the T bit from an `i32` holding 0 or 1.
fn set_t(b: &mut FunctionBuilder, rc: &mut RegCache, t: Value) {
    rc.set(b, Reg::T, t);
}

/// Set the T bit from a comparison result (`i8`, 0 or 1).
fn set_t_cond(b: &mut FunctionBuilder, rc: &mut RegCache, cond: Value) {
    let t = b.ins().uextend(types::I32, cond);
    set_t(b, rc, t);
}

/// Whether the host hardware flushes subnormals on `FPSCR.DN = 1` runs (`FPCR.FZ` on aarch64,
/// `MXCSR.FTZ|DAZ` on `x86_64`), eliminating software `flush_f32` sequences in generated code.
pub(crate) const HW_DN_FLUSH: bool = cfg!(any(target_arch = "aarch64", target_arch = "x86_64"));

/// Apply FPSCR.DN to an f32 value: with DN set, a denormal (0 < |x| < 2^-126) becomes the zero of
/// its sign. DN is part of the block key, so the caller decides whether this applies at compile
/// time. The product of a denormal and +0 is the signed zero and no other value changes: a zero
/// is already its own signed zero, a NaN fails the comparison (it is unordered) and an infinity
/// is not below the smallest normal. The whole flush stays in FP registers.
#[cfg_attr(any(target_arch = "aarch64", target_arch = "x86_64"), allow(dead_code, reason = "used on hosts without hardware DN flush"))]
/// FADD's and FMUL's result `r` of `a op c` (FRn, FRm): a NaN result takes the first NaN of FRn and
/// FRm, quieted, as the interpreter's `first_nan` defines it. Which input NaN the host returns
/// depends on the operand order, and Cranelift's x86 backend swaps an addition or multiplication
/// whose left operand is a load it can fold. The fix-up is a cold block; the common path costs
/// one compare and branch.
fn first_nan_f32(b: &mut FunctionBuilder, r: Value, a: Value, c: Value) -> Value {
    let fix = b.create_block();
    let join = b.create_block();
    b.append_block_param(join, types::F32);
    b.set_cold_block(fix);
    let nan = b.ins().fcmp(FloatCC::Unordered, r, r);
    b.ins().brif(nan, fix, &[], join, &[r.into()]);
    b.switch_to_block(fix);
    // Widening quiets a signalling NaN and keeps its payload; narrowing keeps both.
    let a_wide = b.ins().fpromote(types::F64, a);
    let c_wide = b.ins().fpromote(types::F64, c);
    let r_wide = b.ins().fpromote(types::F64, r);
    let c_nan = b.ins().fcmp(FloatCC::Unordered, c, c);
    let pick = b.ins().select(c_nan, c_wide, r_wide);
    let a_nan = b.ins().fcmp(FloatCC::Unordered, a, a);
    let pick = b.ins().select(a_nan, a_wide, pick);
    let pick = b.ins().fdemote(types::F32, pick);
    b.ins().jump(join, &[pick.into()]);
    b.switch_to_block(join);
    b.block_params(join)[0]
}

fn flush_f32(b: &mut FunctionBuilder, x: Value) -> Value {
    let mag = b.ins().fabs(x);
    let tiny = b.ins().f32const(Ieee32::with_float(f32::MIN_POSITIVE));
    let small = b.ins().fcmp(FloatCC::LessThan, mag, tiny);
    let zero = b.ins().f32const(Ieee32::with_float(0.0));
    let signed_zero = b.ins().fmul(x, zero);
    b.ins().select(small, signed_zero, x)
}

/// FR`i` of `bank` as f32 after the DN flush (the operand the interpreter reads). A value known to
/// be unaffected by the flush is used as it is (see `RegCache::is_unflushed`). On hosts with
/// [`HW_DN_FLUSH`], the FP hardware flushes subnormal inputs automatically when `DN = 1`.
fn fr_in(b: &mut FunctionBuilder, rc: &mut RegCache, bank: usize, i: usize, dn: bool) -> Value {
    let reg = Reg::fr(bank, i);
    let x = rc.get_f32(b, reg);
    if dn && !HW_DN_FLUSH && !rc.is_unflushed(reg) { flush_f32(b, x) } else { x }
}

/// The f32 result of an operation after the DN flush: the value the interpreter stores.
fn result_f32(b: &mut FunctionBuilder, dn: bool, r: Value) -> Value {
    if dn && !HW_DN_FLUSH { flush_f32(b, r) } else { r }
}

/// Store an f32 value to FR`i` of `bank`, and record whether the flush leaves it unchanged.
fn store_fr_f32(b: &mut FunctionBuilder, rc: &mut RegCache, bank: usize, i: usize, v: Value, unflushed: bool) {
    rc.set_f32(b, Reg::fr(bank, i), v);
    rc.set_unflushed(Reg::fr(bank, i), unflushed);
}

/// The register a 64-bit FMOV transfer (FPSCR.SZ = 1) names as register number `i`: the bank and
/// the index of the pair's high word. An even `i` is `DRi` of the visible `bank`, an odd `i` is
/// `XD(i - 1)` of the other bank; the low word is the next index.
const fn pair(bank: usize, i: usize) -> (usize, usize) {
    (bank ^ (i & 1), i & !1)
}

/// The register part of an FMOV load from `ptr` into register number `i`: `FRi` (SZ = 0), or the
/// pair `i` names (SZ = 1, high word first). Returns the bytes read.
fn fmov_load(b: &mut FunctionBuilder, rc: &mut RegCache, mode: Mode, i: usize, ptr: Value) -> i64 {
    let trusted = MemFlagsData::trusted();
    if mode.fmov_pairs {
        let (pb, pi) = pair(mode.bank, i);
        let hi = b.ins().load(types::F32, trusted, ptr, 0);
        let lo = b.ins().load(types::F32, trusted, ptr, 4);
        store_fr_f32(b, rc, pb, pi, hi, false);
        store_fr_f32(b, rc, pb, pi + 1, lo, false);
        8
    } else {
        let v = b.ins().load(types::F32, trusted, ptr, 0);
        store_fr_f32(b, rc, mode.bank, i, v, false);
        4
    }
}

/// The memory part of an FMOV store of register number `i` to `ptr`: `FRi` (SZ = 0), or the pair
/// `i` names (SZ = 1, high word at `ptr`, low word after it). Returns the bytes written.
fn fmov_store(b: &mut FunctionBuilder, rc: &mut RegCache, mode: Mode, i: usize, ptr: Value) -> i64 {
    let trusted = MemFlagsData::trusted();
    if mode.fmov_pairs {
        let (pb, pi) = pair(mode.bank, i);
        let hi = rc.get_f32(b, Reg::fr(pb, pi));
        let lo = rc.get_f32(b, Reg::fr(pb, pi + 1));
        b.ins().store(trusted, hi, ptr, 0);
        b.ins().store(trusted, lo, ptr, 4);
        8
    } else {
        let v = rc.get_f32(b, Reg::fr(mode.bank, i));
        b.ins().store(trusted, v, ptr, 0);
        4
    }
}

/// The register-and-T effect of an instruction (no pc, cycle or count updates). `ptr` is the host
/// pointer of its memory access, when it has one.
#[allow(clippy::too_many_lines, reason = "one arm per instruction, which is the table")]
#[allow(clippy::many_single_char_names, reason = "the emitter's short local names")]
fn effect(b: &mut FunctionBuilder, rc: &mut RegCache, op: Op, raw: u16, pc: u32, ptr: Option<Value>, mode: Mode) {
    let (ni, mi) = (n(raw), m(raw));
    let trusted = MemFlagsData::trusted();
    let bank = mode.bank;
    let dn = mode.dn;
    let cpu = rc.k.cpu;
    let host = || ptr.expect("memory op has a host pointer");
    match op {
        Op::Nop => {}
        Op::MovRR => {
            let v = reg(b, rc, mi);
            set_reg(b, rc, ni, v);
        }
        Op::MovI => {
            let v = b.ins().iconst(types::I32, i64::from(s8imm(raw)));
            set_reg(b, rc, ni, v);
        }
        Op::AddI => {
            let v = reg(b, rc, ni);
            let k = b.ins().iconst(types::I32, i64::from(s8imm(raw)));
            let v = b.ins().iadd(v, k);
            set_reg(b, rc, ni, v);
        }
        Op::Add | Op::Sub | Op::And | Op::Or | Op::Xor => {
            let a = reg(b, rc, ni);
            let c = reg(b, rc, mi);
            let v = match op {
                Op::Add => b.ins().iadd(a, c),
                Op::Sub => b.ins().isub(a, c),
                Op::And => b.ins().band(a, c),
                Op::Or => b.ins().bor(a, c),
                _ => b.ins().bxor(a, c),
            };
            set_reg(b, rc, ni, v);
        }
        Op::Neg => {
            let c = reg(b, rc, mi);
            let v = b.ins().ineg(c);
            set_reg(b, rc, ni, v);
        }
        Op::Not => {
            let c = reg(b, rc, mi);
            let v = b.ins().bnot(c);
            set_reg(b, rc, ni, v);
        }
        Op::Movt => {
            let t = t_bit(b, rc);
            set_reg(b, rc, ni, t);
        }
        Op::ExtsB | Op::ExtsW => {
            let v = reg(b, rc, mi);
            let bits = if op == Op::ExtsB { 24 } else { 16 };
            let s = b.ins().ishl_imm_u(v, bits);
            let r = b.ins().sshr_imm_u(s, bits);
            set_reg(b, rc, ni, r);
        }
        Op::ExtuB => {
            let v = reg(b, rc, mi);
            let r = b.ins().band_imm_u(v, 0xFF);
            set_reg(b, rc, ni, r);
        }
        Op::ExtuW => {
            let v = reg(b, rc, mi);
            let r = b.ins().band_imm_u(v, 0xFFFF);
            set_reg(b, rc, ni, r);
        }
        Op::SwapB => {
            // Rn = Rm with its two low bytes exchanged.
            let v = reg(b, rc, mi);
            let hi = b.ins().band_imm_u(v, 0xFFFF_0000);
            let lo = b.ins().band_imm_u(v, 0xFF);
            let lo = b.ins().ishl_imm_u(lo, 8);
            let mid = b.ins().ushr_imm_u(v, 8);
            let mid = b.ins().band_imm_u(mid, 0xFF);
            let hi = b.ins().bor(hi, lo);
            let r = b.ins().bor(hi, mid);
            set_reg(b, rc, ni, r);
        }
        Op::SwapW => {
            // Rn = Rm rotated by 16 bits.
            let v = reg(b, rc, mi);
            let up = b.ins().ishl_imm_u(v, 16);
            let down = b.ins().ushr_imm_u(v, 16);
            let r = b.ins().bor(up, down);
            set_reg(b, rc, ni, r);
        }
        Op::Xtrct => {
            // Rn = the middle 32 bits of Rm:Rn.
            let m_v = reg(b, rc, mi);
            let n_v = reg(b, rc, ni);
            let up = b.ins().ishl_imm_u(m_v, 16);
            let down = b.ins().ushr_imm_u(n_v, 16);
            let r = b.ins().bor(up, down);
            set_reg(b, rc, ni, r);
        }
        Op::AndI | Op::OrI | Op::XorI => {
            // R0 op zero-extended imm8.
            let a = reg(b, rc, 0);
            let k = i64::from(u8imm(raw));
            let r = match op {
                Op::AndI => b.ins().band_imm_u(a, k),
                Op::OrI => b.ins().bor_imm_u(a, k),
                _ => b.ins().bxor_imm_u(a, k),
            };
            set_reg(b, rc, 0, r);
        }
        Op::Dt => {
            let v = reg(b, rc, ni);
            let v = b.ins().iadd_imm_u(v, -1);
            set_reg(b, rc, ni, v);
            let zero = b.ins().icmp_imm_u(IntCC::Equal, v, 0);
            set_t_cond(b, rc, zero);
        }
        Op::Tst => {
            let a = reg(b, rc, ni);
            let c = reg(b, rc, mi);
            let and = b.ins().band(a, c);
            let zero = b.ins().icmp_imm_u(IntCC::Equal, and, 0);
            set_t_cond(b, rc, zero);
        }
        Op::TstI => {
            let a = reg(b, rc, 0);
            let and = b.ins().band_imm_u(a, i64::from(u8imm(raw)));
            let zero = b.ins().icmp_imm_u(IntCC::Equal, and, 0);
            set_t_cond(b, rc, zero);
        }
        Op::CmpEq | Op::CmpHs | Op::CmpHi | Op::CmpGe | Op::CmpGt => {
            let a = reg(b, rc, ni);
            let c = reg(b, rc, mi);
            let cc = match op {
                Op::CmpEq => IntCC::Equal,
                Op::CmpHs => IntCC::UnsignedGreaterThanOrEqual,
                Op::CmpHi => IntCC::UnsignedGreaterThan,
                Op::CmpGe => IntCC::SignedGreaterThanOrEqual,
                _ => IntCC::SignedGreaterThan,
            };
            let cond = b.ins().icmp(cc, a, c);
            set_t_cond(b, rc, cond);
        }
        Op::CmpEqI => {
            let a = reg(b, rc, 0);
            let k = b.ins().iconst(types::I32, i64::from(s8imm(raw)));
            let cond = b.ins().icmp(IntCC::Equal, a, k);
            set_t_cond(b, rc, cond);
        }
        Op::CmpPz | Op::CmpPl => {
            let a = reg(b, rc, ni);
            let zero = b.ins().iconst(types::I32, 0);
            let cc = if op == Op::CmpPz { IntCC::SignedGreaterThanOrEqual } else { IntCC::SignedGreaterThan };
            let cond = b.ins().icmp(cc, a, zero);
            set_t_cond(b, rc, cond);
        }
        Op::Shll | Op::Shal | Op::Shlr | Op::Shar => {
            let v = reg(b, rc, ni);
            let (t, r) = match op {
                Op::Shll | Op::Shal => (b.ins().ushr_imm_u(v, 31), b.ins().ishl_imm_u(v, 1)),
                Op::Shlr => (b.ins().band_imm_u(v, 1), b.ins().ushr_imm_u(v, 1)),
                _ => (b.ins().band_imm_u(v, 1), b.ins().sshr_imm_u(v, 1)),
            };
            set_t(b, rc, t);
            set_reg(b, rc, ni, r);
        }
        Op::Rotl | Op::Rotr => {
            let v = reg(b, rc, ni);
            let (t, r) = if op == Op::Rotl {
                (b.ins().ushr_imm_u(v, 31), b.ins().rotl_imm_u(v, 1))
            } else {
                (b.ins().band_imm_u(v, 1), b.ins().rotr_imm_u(v, 1))
            };
            set_t(b, rc, t);
            set_reg(b, rc, ni, r);
        }
        Op::Rotcl | Op::Rotcr => {
            let v = reg(b, rc, ni);
            let old_t = t_bit(b, rc);
            let (new_t, r) = if op == Op::Rotcl {
                let s = b.ins().ishl_imm_u(v, 1);
                (b.ins().ushr_imm_u(v, 31), b.ins().bor(s, old_t))
            } else {
                let s = b.ins().ushr_imm_u(v, 1);
                let hi = b.ins().ishl_imm_u(old_t, 31);
                (b.ins().band_imm_u(v, 1), b.ins().bor(s, hi))
            };
            set_t(b, rc, new_t);
            set_reg(b, rc, ni, r);
        }
        Op::Shll2 | Op::Shll8 | Op::Shll16 | Op::Shlr2 | Op::Shlr8 | Op::Shlr16 => {
            let v = reg(b, rc, ni);
            let r = match op {
                Op::Shll2 => b.ins().ishl_imm_u(v, 2),
                Op::Shll8 => b.ins().ishl_imm_u(v, 8),
                Op::Shll16 => b.ins().ishl_imm_u(v, 16),
                Op::Shlr2 => b.ins().ushr_imm_u(v, 2),
                Op::Shlr8 => b.ins().ushr_imm_u(v, 8),
                _ => b.ins().ushr_imm_u(v, 16),
            };
            set_reg(b, rc, ni, r);
        }
        // Q and M are kept in SR in memory; its T bit there may be stale, as everywhere.
        Op::Div0u => {
            let sr = b.ins().load(types::I32, trusted, cpu, cpu_off::SR as i32);
            let sr = b.ins().band_imm_u(sr, i64::from(!(sr::M | sr::Q)));
            b.ins().store(trusted, sr, cpu, cpu_off::SR as i32);
            let zero = b.ins().iconst(types::I32, 0);
            set_t(b, rc, zero);
        }
        Op::Div0s => {
            let (a, c) = (reg(b, rc, ni), reg(b, rc, mi));
            let sr = b.ins().load(types::I32, trusted, cpu, cpu_off::SR as i32);
            let sr = b.ins().band_imm_u(sr, i64::from(!(sr::M | sr::Q)));
            let q = b.ins().ushr_imm_u(a, 31);
            let m = b.ins().ushr_imm_u(c, 31);
            let qs = b.ins().ishl_imm_u(q, i64::from(sr::Q.trailing_zeros()));
            let ms = b.ins().ishl_imm_u(m, i64::from(sr::M.trailing_zeros()));
            let sr = b.ins().bor(sr, qs);
            let sr = b.ins().bor(sr, ms);
            b.ins().store(trusted, sr, cpu, cpu_off::SR as i32);
            let t = b.ins().bxor(q, m);
            set_t(b, rc, t);
        }
        // As `Cpu::div1`. `add` is all ones when Q and M differ (Rm is added), else zero.
        Op::Div1 => {
            let (a, c) = (reg(b, rc, ni), reg(b, rc, mi));
            let old_t = t_bit(b, rc);
            let sr = b.ins().load(types::I32, trusted, cpu, cpu_off::SR as i32);
            let old_q = b.ins().ushr_imm_u(sr, i64::from(sr::Q.trailing_zeros()));
            let m = b.ins().ushr_imm_u(sr, i64::from(sr::M.trailing_zeros()));
            let differ = b.ins().bxor(old_q, m);
            let differ = b.ins().band_imm_u(differ, 1);
            let add = b.ins().ineg(differ);
            let shifted = b.ins().ishl_imm_u(a, 1);
            let before = b.ins().bor(shifted, old_t);
            let operand = b.ins().bxor(c, add);
            let operand = b.ins().isub(operand, add);
            let r = b.ins().isub(before, operand);
            let (x, y) = (b.ins().bxor(r, add), b.ins().bxor(before, add));
            let carry = b.ins().icmp(IntCC::UnsignedGreaterThan, x, y);
            let carry = b.ins().uextend(types::I32, carry);
            let sign = b.ins().ushr_imm_u(a, 31);
            let q_m = b.ins().bxor(carry, sign);
            let q = b.ins().bxor(q_m, m);
            let q = b.ins().band_imm_u(q, 1);
            let q = b.ins().ishl_imm_u(q, i64::from(sr::Q.trailing_zeros()));
            let sr = b.ins().band_imm_u(sr, i64::from(!sr::Q));
            let sr = b.ins().bor(sr, q);
            b.ins().store(trusted, sr, cpu, cpu_off::SR as i32);
            set_reg(b, rc, ni, r);
            let t = b.ins().bxor_imm_u(q_m, 1);
            set_t(b, rc, t);
        }
        Op::MulL => {
            let a = reg(b, rc, ni);
            let c = reg(b, rc, mi);
            let p = b.ins().imul(a, c);
            b.ins().store(trusted, p, cpu, offset_of!(sh4::Cpu, macl) as i32);
        }
        Op::MulsW | Op::MuluW => {
            let a = reg(b, rc, ni);
            let c = reg(b, rc, mi);
            let (a, c) = if op == Op::MulsW {
                let a16 = b.ins().ireduce(types::I16, a);
                let c16 = b.ins().ireduce(types::I16, c);
                (b.ins().sextend(types::I32, a16), b.ins().sextend(types::I32, c16))
            } else {
                (b.ins().band_imm_u(a, 0xFFFF), b.ins().band_imm_u(c, 0xFFFF))
            };
            let p = b.ins().imul(a, c);
            b.ins().store(trusted, p, cpu, offset_of!(sh4::Cpu, macl) as i32);
        }
        Op::Dmuls | Op::Dmulu => {
            let a = reg(b, rc, ni);
            let c = reg(b, rc, mi);
            let (a64, c64) = if op == Op::Dmuls {
                (b.ins().sextend(types::I64, a), b.ins().sextend(types::I64, c))
            } else {
                (b.ins().uextend(types::I64, a), b.ins().uextend(types::I64, c))
            };
            let prod = b.ins().imul(a64, c64);
            let lo = b.ins().ireduce(types::I32, prod);
            let hi64 = b.ins().ushr_imm_u(prod, 32);
            let hi = b.ins().ireduce(types::I32, hi64);
            b.ins().store(trusted, hi, cpu, offset_of!(sh4::Cpu, mach) as i32);
            b.ins().store(trusted, lo, cpu, offset_of!(sh4::Cpu, macl) as i32);
        }
        Op::LdsMach => {
            let v = reg(b, rc, ni);
            b.ins().store(trusted, v, cpu, offset_of!(sh4::Cpu, mach) as i32);
        }
        Op::LdsMacl => {
            let v = reg(b, rc, ni);
            b.ins().store(trusted, v, cpu, offset_of!(sh4::Cpu, macl) as i32);
        }
        Op::LdsPr => {
            let v = reg(b, rc, ni);
            rc.set(b, Reg::PR, v);
        }
        Op::StsMach => {
            let v = b.ins().load(types::I32, trusted, cpu, offset_of!(sh4::Cpu, mach) as i32);
            set_reg(b, rc, ni, v);
        }
        Op::StsMacl => {
            let v = b.ins().load(types::I32, trusted, cpu, offset_of!(sh4::Cpu, macl) as i32);
            set_reg(b, rc, ni, v);
        }
        Op::StsPr => {
            let v = rc.get(b, Reg::PR);
            set_reg(b, rc, ni, v);
        }
        Op::MovLPc | Op::MovLLoad | Op::MovLLoadDisp | Op::MovLLoadR0 => {
            let v = b.ins().load(types::I32, trusted, host(), 0);
            set_reg(b, rc, ni, v);
        }
        Op::MovLPop => {
            let v = b.ins().load(types::I32, trusted, host(), 0);
            if ni != mi {
                let a = reg(b, rc, mi);
                let a = b.ins().iadd_imm_u(a, 4);
                set_reg(b, rc, mi, a);
            }
            set_reg(b, rc, ni, v);
        }
        Op::MovLStore | Op::MovLStoreDisp => {
            let v = reg(b, rc, mi);
            b.ins().store(trusted, v, host(), 0);
        }
        Op::MovLPush => {
            let v = reg(b, rc, mi);
            b.ins().store(trusted, v, host(), 0);
            let base = reg(b, rc, ni);
            let addr = b.ins().iadd_imm_u(base, -4);
            set_reg(b, rc, ni, addr);
        }
        Op::LdsLPr => {
            let base = reg(b, rc, ni);
            let v = b.ins().load(types::I32, trusted, host(), 0);
            let next = b.ins().iadd_imm_u(base, 4);
            set_reg(b, rc, ni, next);
            rc.set(b, Reg::PR, v);
        }
        Op::StsLPr => {
            let v = rc.get(b, Reg::PR);
            b.ins().store(trusted, v, host(), 0);
            let base = reg(b, rc, ni);
            let addr = b.ins().iadd_imm_u(base, -4);
            set_reg(b, rc, ni, addr);
        }
        Op::Fadd | Op::Fsub | Op::Fmul | Op::Fdiv => {
            // One IEEE single operation on the flushed operands, then the flushed result: the
            // interpreter's `Cpu::binary` with PR = 0 (FDIV included: x / 0, 0 / 0 and the NaN
            // results come from the same host operation).
            let a = fr_in(b, rc, bank, ni, dn);
            let c = fr_in(b, rc, bank, mi, dn);
            let r = match op {
                Op::Fadd => b.ins().fadd(a, c),
                Op::Fsub => b.ins().fsub(a, c),
                Op::Fdiv => b.ins().fdiv(a, c),
                _ => b.ins().fmul(a, c),
            };
            let r = if matches!(op, Op::Fadd | Op::Fmul) { first_nan_f32(b, r, a, c) } else { r };
            let r = result_f32(b, dn, r);
            store_fr_f32(b, rc, bank, ni, r, dn);
        }
        Op::Fmac => {
            // FRn = FR0 * FRm + FRn, the product and sum in f64 and then rounded to f32, as the
            // interpreter computes it. A multiply and an add, not Cranelift's `fma`: on x86_64
            // without FMA3 `fma` becomes a call to the C runtime, and on aarch64 it measured no
            // faster. A NaN result takes the first NaN of FR0, FRm, the product and FRn in
            // the cold fix-up.
            let a = fr_in(b, rc, bank, 0, dn);
            let c = fr_in(b, rc, bank, mi, dn);
            let acc = fr_in(b, rc, bank, ni, dn);
            let a = b.ins().fpromote(types::F64, a);
            let c = b.ins().fpromote(types::F64, c);
            let acc = b.ins().fpromote(types::F64, acc);
            let product = b.ins().fmul(a, c);
            let sum = b.ins().fadd(product, acc);
            let fix = b.create_block();
            let join = b.create_block();
            b.append_block_param(join, types::F64);
            b.set_cold_block(fix);
            let nan = b.ins().fcmp(FloatCC::Unordered, sum, sum);
            b.ins().brif(nan, fix, &[], join, &[sum.into()]);
            b.switch_to_block(fix);
            let c_nan = b.ins().fcmp(FloatCC::Unordered, acc, acc);
            let pick = b.ins().select(c_nan, acc, sum);
            let p_nan = b.ins().fcmp(FloatCC::Unordered, product, product);
            let pick = b.ins().select(p_nan, product, pick);
            let m_nan = b.ins().fcmp(FloatCC::Unordered, c, c);
            let pick = b.ins().select(m_nan, c, pick);
            let a_nan = b.ins().fcmp(FloatCC::Unordered, a, a);
            let pick = b.ins().select(a_nan, a, pick);
            b.ins().jump(join, &[pick.into()]);
            b.switch_to_block(join);
            let sum = b.block_params(join)[0];
            let r = b.ins().fdemote(types::F32, sum);
            let r = result_f32(b, dn, r);
            store_fr_f32(b, rc, bank, ni, r, dn);
        }
        Op::Fipr => {
            // The interpreter's `Cpu::fipr`: a sum from +0 in f64, rounded to f32 at the end. A NaN result
            // takes the first NaN met in the cold fix-up.
            let (vn, vm) = fipr_vectors(raw);
            let mut acc = b.ins().f64const(0.0);
            let mut terms = Vec::with_capacity(4);
            for i in 0..4 {
                let x = fr_in(b, rc, bank, vm + i, dn);
                let y = fr_in(b, rc, bank, vn + i, dn);
                let x = b.ins().fpromote(types::F64, x);
                let y = b.ins().fpromote(types::F64, y);
                let product = b.ins().fmul(x, y);
                acc = b.ins().fadd(acc, product);
                terms.push((x, y, acc));
            }
            let fix = b.create_block();
            let join = b.create_block();
            b.append_block_param(join, types::F64);
            b.set_cold_block(fix);
            let nan = b.ins().fcmp(FloatCC::Unordered, acc, acc);
            b.ins().brif(nan, fix, &[], join, &[acc.into()]);
            b.switch_to_block(fix);
            // Backwards, so that the first sum that is a NaN decides.
            let mut pick = acc;
            for (x, y, sum) in terms.into_iter().rev() {
                let y_nan = b.ins().fcmp(FloatCC::Unordered, y, y);
                let here = b.ins().select(y_nan, y, sum);
                let x_nan = b.ins().fcmp(FloatCC::Unordered, x, x);
                let here = b.ins().select(x_nan, x, here);
                let sum_nan = b.ins().fcmp(FloatCC::Unordered, sum, sum);
                pick = b.ins().select(sum_nan, here, pick);
            }
            b.ins().jump(join, &[pick.into()]);
            b.switch_to_block(join);
            let sum = b.block_params(join)[0];
            let r = b.ins().fdemote(types::F32, sum);
            let r = result_f32(b, dn, r);
            store_fr_f32(b, rc, bank, vn + 3, r, dn);
        }
        Op::FcmpEq | Op::FcmpGt => {
            let a = fr_in(b, rc, bank, ni, dn);
            let c = fr_in(b, rc, bank, mi, dn);
            let cc = if op == Op::FcmpEq { FloatCC::Equal } else { FloatCC::GreaterThan };
            let cond = b.ins().fcmp(cc, a, c);
            set_t_cond(b, rc, cond);
        }
        Op::Fabs => {
            // Clearing the sign keeps the exponent, so the value's flush fact is kept. fabs and fneg
            // change only the sign bit, NaN payloads included.
            let unflushed = rc.is_unflushed(Reg::fr(bank, ni));
            let x = rc.get_f32(b, Reg::fr(bank, ni));
            let y = b.ins().fabs(x);
            store_fr_f32(b, rc, bank, ni, y, unflushed);
        }
        Op::Fneg => {
            let unflushed = rc.is_unflushed(Reg::fr(bank, ni));
            let x = rc.get_f32(b, Reg::fr(bank, ni));
            let y = b.ins().fneg(x);
            store_fr_f32(b, rc, bank, ni, y, unflushed);
        }
        Op::Fldi0 => {
            let zero = b.ins().f32const(Ieee32::with_float(0.0));
            store_fr_f32(b, rc, bank, ni, zero, true);
        }
        Op::Fldi1 => {
            let one = b.ins().f32const(Ieee32::with_float(1.0));
            store_fr_f32(b, rc, bank, ni, one, true);
        }
        Op::Flds => {
            let bits = load_fr(b, rc, bank, ni);
            rc.set(b, Reg::FPUL, bits);
        }
        Op::Fsts => {
            let fpul = rc.get(b, Reg::FPUL);
            store_fr(b, rc, bank, ni, fpul);
        }
        Op::Fmov if mode.fmov_pairs => {
            // Pair m to pair n, both words read before either is written. A raw bit copy through
            // the f32 view, as the 32-bit FMOV below: the cache holds FR values as f32 variables,
            // and a move of an f32 value never changes its bits (no arithmetic, NaN payloads
            // kept), so no bitcast is needed. Each word keeps its own flush fact.
            let (sb, si) = pair(bank, mi);
            let (db, di) = pair(bank, ni);
            let words: [(Value, bool); 2] = std::array::from_fn(|w| {
                let reg = Reg::fr(sb, si + w);
                (rc.get_f32(b, reg), rc.is_unflushed(reg))
            });
            for (w, (x, unflushed)) in words.into_iter().enumerate() {
                store_fr_f32(b, rc, db, di + w, x, unflushed);
            }
        }
        Op::Fmov => {
            let unflushed = rc.is_unflushed(Reg::fr(bank, mi));
            let x = rc.get_f32(b, Reg::fr(bank, mi));
            store_fr_f32(b, rc, bank, ni, x, unflushed);
        }
        Op::Float => {
            // Every i32 is exact in f64, so direct i32 -> f32 matches `(f64::from(i32)) as f32`
            // bit for bit and never produces a subnormal.
            let fpul = rc.get(b, Reg::FPUL);
            let r = b.ins().fcvt_from_sint(types::F32, fpul);
            store_fr_f32(b, rc, bank, ni, r, true);
        }
        Op::Ftrc => {
            // Saturating truncation; NaN gives 0x8000_0000 (the SH-4 integer indefinite).
            // Subnormals truncate to 0 regardless of DN, and finite f32 values are exact in f64.
            let x = rc.get_f32(b, Reg::fr(bank, ni));
            let nan = b.ins().fcmp(FloatCC::Unordered, x, x);
            let sat = b.ins().fcvt_to_sint_sat(types::I32, x);
            let indefinite = b.ins().iconst(types::I32, i64::from(0x8000_0000u32));
            let value = b.ins().select(nan, indefinite, sat);
            rc.set(b, Reg::FPUL, value);
        }
        Op::LdsFpul => {
            let v = reg(b, rc, ni);
            rc.set(b, Reg::FPUL, v);
        }
        Op::StsFpul => {
            let v = rc.get(b, Reg::FPUL);
            set_reg(b, rc, ni, v);
        }
        Op::FmovLoad | Op::FmovLoadR0 | Op::FmovPop => {
            // The bytes go straight into the FR registers' f32 values (no bit move). With SZ = 1
            // the longword at the address is the pair's high word and the next one its low word.
            let width = fmov_load(b, rc, mode, ni, host());
            if op == Op::FmovPop {
                let a = reg(b, rc, mi);
                let a = b.ins().iadd_imm_u(a, width);
                set_reg(b, rc, mi, a);
            }
        }
        Op::FmovStore | Op::FmovStoreR0 | Op::FmovPush => {
            let width = fmov_store(b, rc, mode, mi, host());
            if op == Op::FmovPush {
                let base = reg(b, rc, ni);
                let addr = b.ins().iadd_imm_u(base, -width);
                set_reg(b, rc, ni, addr);
            }
        }
        Op::MovBLoad | Op::MovWLoad | Op::MovBLoadR0 | Op::MovWLoadR0 | Op::MovWPc => {
            let v = load_sx(b, host(), mem_width(op));
            set_reg(b, rc, ni, v);
        }
        Op::MovBLoadDisp | Op::MovWLoadDisp | Op::MovBLoadGbr | Op::MovWLoadGbr => {
            let v = load_sx(b, host(), mem_width(op));
            set_reg(b, rc, 0, v);
        }
        Op::MovLLoadGbr => {
            let v = b.ins().load(types::I32, trusted, host(), 0);
            set_reg(b, rc, 0, v);
        }
        Op::MovBPop | Op::MovWPop => {
            let w = mem_width(op);
            let v = load_sx(b, host(), w);
            if ni != mi {
                let a = reg(b, rc, mi);
                let a = b.ins().iadd_imm_u(a, i64::from(w));
                set_reg(b, rc, mi, a);
            }
            set_reg(b, rc, ni, v);
        }
        Op::MovBStore | Op::MovWStore | Op::MovBStoreR0 | Op::MovWStoreR0 | Op::MovLStoreR0 => {
            let v = reg(b, rc, mi);
            store_w(b, host(), mem_width(op), v);
        }
        Op::MovBStoreDisp | Op::MovWStoreDisp | Op::MovBStoreGbr | Op::MovWStoreGbr | Op::MovLStoreGbr => {
            let v = reg(b, rc, 0);
            store_w(b, host(), mem_width(op), v);
        }
        Op::MovBPush | Op::MovWPush => {
            let w = mem_width(op);
            let v = reg(b, rc, mi);
            store_w(b, host(), w, v);
            let base = reg(b, rc, ni);
            let addr = b.ins().iadd_imm_u(base, -i64::from(w));
            set_reg(b, rc, ni, addr);
        }
        Op::Mova => {
            let a = (pc & !3).wrapping_add(4).wrapping_add(u8imm(raw) * 4);
            let v = b.ins().iconst(types::I32, i64::from(a));
            set_reg(b, rc, 0, v);
        }
        Op::Shad | Op::Shld => {
            // The count is the low five bits of Rm, its sign selects the direction. Left: v << k.
            // Right by 32 - k, written as (v >> 1) >> (31 - k), which is 32 - k for k = 1..31 and
            // the sign fill (SHAD) or zero (SHLD) for k = 0.
            let v = reg(b, rc, ni);
            let s = reg(b, rc, mi);
            let k = b.ins().band_imm_u(s, 31);
            let left = b.ins().ishl(v, k);
            let rk = b.ins().bxor_imm_u(k, 31);
            let half = if op == Op::Shad { b.ins().sshr_imm_u(v, 1) } else { b.ins().ushr_imm_u(v, 1) };
            let right = if op == Op::Shad { b.ins().sshr(half, rk) } else { b.ins().ushr(half, rk) };
            let negative = b.ins().icmp_imm_u(IntCC::SignedLessThan, s, 0);
            let r = b.ins().select(negative, right, left);
            set_reg(b, rc, ni, r);
        }
        Op::StcSr => {
            // T is cached: the SR in memory may hold a stale T bit.
            let sr = b.ins().load(types::I32, trusted, cpu, cpu_off::SR as i32);
            let sr = b.ins().band_imm_u(sr, !1i64 & 0xFFFF_FFFF);
            let t = rc.get(b, Reg::T);
            let v = b.ins().bor(sr, t);
            set_reg(b, rc, ni, v);
        }
        Op::LdcLGbr | Op::LdcLVbr | Op::LdcLSsr | Op::LdcLSpc | Op::LdcLDbr | Op::LdsLMach | Op::LdsLMacl => {
            let v = b.ins().load(types::I32, trusted, host(), 0);
            b.ins().store(trusted, v, cpu, sys_field(op));
            let base = reg(b, rc, ni);
            let next = b.ins().iadd_imm_u(base, 4);
            set_reg(b, rc, ni, next);
        }
        Op::StcLGbr | Op::StcLVbr | Op::StcLSsr | Op::StcLSpc | Op::StcLDbr | Op::StcLSgr | Op::StsLMach | Op::StsLMacl => {
            let v = b.ins().load(types::I32, trusted, cpu, sys_field(op));
            b.ins().store(trusted, v, host(), 0);
            let base = reg(b, rc, ni);
            let next = b.ins().iadd_imm_u(base, -4);
            set_reg(b, rc, ni, next);
        }
        Op::LdsLFpul => {
            let v = b.ins().load(types::I32, trusted, host(), 0);
            rc.set(b, Reg::FPUL, v);
            let base = reg(b, rc, ni);
            let next = b.ins().iadd_imm_u(base, 4);
            set_reg(b, rc, ni, next);
        }
        Op::StsLFpul => {
            let v = rc.get(b, Reg::FPUL);
            b.ins().store(trusted, v, host(), 0);
            let base = reg(b, rc, ni);
            let next = b.ins().iadd_imm_u(base, -4);
            set_reg(b, rc, ni, next);
        }
        Op::LdsFpscr => {
            let v = reg(b, rc, ni);
            let v = b.ins().band_imm_u(v, i64::from(sh4::cpu::fpscr::VALID));
            b.ins().store(trusted, v, cpu, off::FPSCR);
        }
        Op::StsFpscr => {
            let v = b.ins().load(types::I32, trusted, cpu, off::FPSCR);
            set_reg(b, rc, ni, v);
        }
        Op::LdsLFpscr => {
            let v = b.ins().load(types::I32, trusted, host(), 0);
            let v = b.ins().band_imm_u(v, i64::from(sh4::cpu::fpscr::VALID));
            b.ins().store(trusted, v, cpu, off::FPSCR);
            let base = reg(b, rc, ni);
            let next = b.ins().iadd_imm_u(base, 4);
            set_reg(b, rc, ni, next);
        }
        Op::StsLFpscr => {
            let v = b.ins().load(types::I32, trusted, cpu, off::FPSCR);
            b.ins().store(trusted, v, host(), 0);
            let base = reg(b, rc, ni);
            let next = b.ins().iadd_imm_u(base, -4);
            set_reg(b, rc, ni, next);
        }
        Op::Frchg => toggle_fpscr(b, cpu, sh4::cpu::fpscr::FR),
        Op::Fschg => toggle_fpscr(b, cpu, sh4::cpu::fpscr::SZ),
        _ => unreachable!("no inline effect for {op:?} at {pc:08x}"),
    }
}
