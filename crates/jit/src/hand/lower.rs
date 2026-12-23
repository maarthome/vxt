//! The SH-4 instructions the hand-written backend emits inline, with the semantics of `inline.rs`
//! and the interpreter: the branches (BT, BF, BT/S, BF/S, BRA, BSR, BRAF, BSRF, JMP, JSR, RTS), the
//! integer instructions without a memory access that `inline::plan` runs inline (moves, ALU,
//! compares, shifts and rotates, multiplies, extensions, SWAP/XTRCT, the MACH/MACL/PR moves, MOVT,
//! MOVA and, in privileged mode, STC SR) here, the integer loads and stores in `lower_mem`, and the
//! FPU instructions `inline::plan` runs inline in `lower_fp`. Every other step runs on the helper
//! (see `region`). The `LDC Rm,SR` fast path is the region's (`region::Gen::ldc_sr_fast`).
//!
//! T lives in its home as 0 or 1: every instruction that sets it leaves exactly 0 or 1. On x86-64
//! most guest registers live in `Cpu`; when both operands of an instruction would be memory words,
//! one is moved into a scratch register first ([`Emit::in_memory`]), so the emitter never has to
//! save one around the operation.
//!
//! The run state a step leaves (PC, `cur_pc`, `in_slot`, the counters) is the region's business:
//! these functions emit only the step's effect on the guest registers, and for a delayed branch
//! with a target read at run time, the target into `cpu.pc`.

use std::mem::offset_of;

use sh4::cpu::{jit_layout as cpu_off, sr};
use sh4::decode::{Op, decode, m, n, s8imm, u8imm};

use super::emit::{Alu, Cond, Emit, Un, V};
use super::lowered;
use super::regmap::Gr;
use super::{lower_fp, lower_mem};
use crate::Key;
use crate::discover::StepInfo;
use crate::inline::{Mode, Plan, branch_target, plan};

/// The plan of `step` under `key` when this backend emits it inline: `inline::plan`'s, when
/// [`lowered`] accepts every instruction in it (the branch and its slot). `None` sends the step to
/// the helper.
pub(crate) fn hand_plan(step: StepInfo, key: Key) -> Option<Plan> {
    let mode = Mode::of(key);
    // A slot that is FRCHG or FSCHG is inline here (`inline::plan` leaves it to the helper): the
    // region continues under the key after it.
    if step.delayed && !key.fpu_disabled() {
        let (op, slot) = (decode(step.raw), decode(step.slot));
        if matches!(slot, Op::Frchg | Op::Fschg) && crate::codegen::may_continue_after(step) {
            return Some(Plan::Branch { op, slot: Some(slot) });
        }
    }
    let p = plan(step, key)?;
    let ok = match p {
        Plan::Simple(op) => lowered(op, mode),
        Plan::Branch { op, slot } => lowered(op, mode) && slot.is_none_or(|s| lowered(s, mode)),
    };
    ok.then_some(p)
}

const MACH: i32 = offset_of!(sh4::Cpu, mach) as i32;
const MACL: i32 = offset_of!(sh4::Cpu, macl) as i32;
const SR: i32 = cpu_off::SR as i32;

/// `v`, or `S(s)` holding its value when `v` and `other` both live in memory.
fn split(e: &mut impl Emit, v: V, other: V, s: u8) -> V {
    if e.in_memory(v) && e.in_memory(other) {
        e.mov(V::S(s), v);
        V::S(s)
    } else {
        v
    }
}

/// `dst = src`, through `S(0)` when both live in memory.
pub(crate) fn mov(e: &mut impl Emit, dst: V, src: V) {
    let src = split(e, src, dst, 0);
    e.mov(dst, src);
}

/// `dst = *(cpu + off)`, through `S(0)` when `dst` lives in memory.
pub(crate) fn load_cpu(e: &mut impl Emit, dst: V, off: i32) {
    if e.in_memory(dst) {
        e.load_cpu(V::S(0), off);
        e.mov(dst, V::S(0));
    } else {
        e.load_cpu(dst, off);
    }
}

/// `*(cpu + off) = src`, through `S(0)` when `src` lives in memory.
fn store_cpu(e: &mut impl Emit, off: i32, src: V) {
    let src = if e.in_memory(src) {
        e.mov(V::S(0), src);
        V::S(0)
    } else {
        src
    };
    e.store_cpu(off, src);
}

/// `dst = op src`: a move first when `dst` is in memory (so the operation works there in place),
/// through `S(0)` for the extensions, which cannot write memory.
fn un(e: &mut impl Emit, op: Un, dst: V, src: V) {
    if !e.in_memory(dst) {
        e.un(op, dst, src);
    } else if matches!(op, Un::Not | Un::Neg | Un::SwapB) {
        mov(e, dst, src);
        e.un(op, dst, dst);
    } else {
        e.un(op, V::S(0), src);
        e.mov(dst, V::S(0));
    }
}

/// Emit the effect of the non-branch instruction `op` (raw `raw` at `pc`, in `mode`) on the guest
/// state, as `inline::effect` gives it. Only instructions [`lowered`] accepts reach here, and every
/// one of them has an arm below or in `lower_fp::simple` (the FPU instructions without a memory
/// access; the branches are emitted by the region's control flow, the memory instructions by
/// `lower_mem`, never here): widening `lowered` without an arm panics when the guest code is
/// compiled instead of emitting nothing. Every scratch register may change.
#[allow(clippy::too_many_lines, reason = "flat opcode dispatch; the arms are the table")]
pub(crate) fn simple(e: &mut impl Emit, op: Op, raw: u16, pc: u32, mode: Mode) {
    let rn = V::G(Gr::R(n(raw) as u8));
    let rm = V::G(Gr::R(m(raw) as u8));
    let r0 = V::G(Gr::R(0));
    let t = V::G(Gr::T);
    let pr = V::G(Gr::Pr);
    match op {
        Op::Nop => {}
        Op::MovRR => mov(e, rn, rm),
        Op::MovI => e.mov(rn, V::Imm(s8imm(raw))),
        Op::Mova => e.mov(r0, V::Imm((pc & !3).wrapping_add(4).wrapping_add(u8imm(raw) * 4))),
        Op::AddI => e.alu(Alu::Add, rn, rn, V::Imm(s8imm(raw))),
        Op::Add | Op::Sub | Op::And | Op::Or | Op::Xor => {
            let alu = match op {
                Op::Add => Alu::Add,
                Op::Sub => Alu::Sub,
                Op::And => Alu::And,
                Op::Or => Alu::Or,
                _ => Alu::Xor,
            };
            let b = split(e, rm, rn, 0);
            e.alu(alu, rn, rn, b);
        }
        Op::AndI | Op::OrI | Op::XorI => {
            let alu = match op {
                Op::AndI => Alu::And,
                Op::OrI => Alu::Or,
                _ => Alu::Xor,
            };
            e.alu(alu, r0, r0, V::Imm(u8imm(raw)));
        }
        Op::Neg => un(e, Un::Neg, rn, rm),
        Op::Not => un(e, Un::Not, rn, rm),
        Op::ExtsB => un(e, Un::ExtsB, rn, rm),
        Op::ExtsW => un(e, Un::ExtsW, rn, rm),
        Op::ExtuB => un(e, Un::ExtuB, rn, rm),
        Op::ExtuW => un(e, Un::ExtuW, rn, rm),
        Op::SwapB => un(e, Un::SwapB, rn, rm),
        // Rm rotated by 16 bits.
        Op::SwapW => {
            if e.in_memory(rn) {
                mov(e, rn, rm);
                e.alu(Alu::Ror, rn, rn, V::Imm(16));
            } else {
                e.alu(Alu::Ror, rn, rm, V::Imm(16));
            }
        }
        // The middle 32 bits of Rm:Rn.
        Op::Xtrct => {
            e.alu(Alu::Shl, V::S(1), rm, V::Imm(16));
            e.alu(Alu::Shr, rn, rn, V::Imm(16));
            e.alu(Alu::Or, rn, rn, V::S(1));
        }
        Op::Movt => mov(e, rn, t),
        Op::Dt => {
            e.alu(Alu::Sub, rn, rn, V::Imm(1));
            e.set_cond(Cond::Eq, t, rn, V::Imm(0));
        }
        Op::Tst => e.set_test(t, rn, rm),
        Op::TstI => e.set_test(t, r0, V::Imm(u8imm(raw))),
        Op::CmpEq | Op::CmpHs | Op::CmpHi | Op::CmpGe | Op::CmpGt => {
            let c = match op {
                Op::CmpEq => Cond::Eq,
                Op::CmpHs => Cond::Uge,
                Op::CmpHi => Cond::Ugt,
                Op::CmpGe => Cond::Sge,
                _ => Cond::Sgt,
            };
            let b = split(e, rm, rn, 0);
            e.set_cond(c, t, rn, b);
        }
        Op::CmpEqI => e.set_cond(Cond::Eq, t, r0, V::Imm(s8imm(raw))),
        Op::CmpPz => e.set_cond(Cond::Sge, t, rn, V::Imm(0)),
        Op::CmpPl => e.set_cond(Cond::Sgt, t, rn, V::Imm(0)),
        // T takes the bit shifted (or rotated) out.
        Op::Shll | Op::Shal => {
            e.alu(Alu::Shr, t, rn, V::Imm(31));
            e.alu(Alu::Shl, rn, rn, V::Imm(1));
        }
        Op::Shlr | Op::Shar => {
            e.alu(Alu::And, t, rn, V::Imm(1));
            e.alu(if op == Op::Shlr { Alu::Shr } else { Alu::Sar }, rn, rn, V::Imm(1));
        }
        Op::Rotl => {
            e.alu(Alu::Shr, t, rn, V::Imm(31));
            e.alu(Alu::Ror, rn, rn, V::Imm(31));
        }
        Op::Rotr => {
            e.alu(Alu::And, t, rn, V::Imm(1));
            e.alu(Alu::Ror, rn, rn, V::Imm(1));
        }
        // Rotates through T: the old T enters, the bit rotated out is the new T.
        Op::Rotcl => {
            e.alu(Alu::Shr, V::S(0), rn, V::Imm(31));
            e.alu(Alu::Shl, rn, rn, V::Imm(1));
            e.alu(Alu::Or, rn, rn, t);
            e.mov(t, V::S(0));
        }
        Op::Rotcr => {
            e.alu(Alu::And, V::S(0), rn, V::Imm(1));
            e.alu(Alu::Shl, V::S(1), t, V::Imm(31));
            e.alu(Alu::Shr, rn, rn, V::Imm(1));
            e.alu(Alu::Or, rn, rn, V::S(1));
            e.mov(t, V::S(0));
        }
        Op::Shll2 | Op::Shll8 | Op::Shll16 | Op::Shlr2 | Op::Shlr8 | Op::Shlr16 => {
            let (alu, k) = match op {
                Op::Shll2 => (Alu::Shl, 2),
                Op::Shll8 => (Alu::Shl, 8),
                Op::Shll16 => (Alu::Shl, 16),
                Op::Shlr2 => (Alu::Shr, 2),
                Op::Shlr8 => (Alu::Shr, 8),
                _ => (Alu::Shr, 16),
            };
            e.alu(alu, rn, rn, V::Imm(k));
        }
        // The count is the low five bits of Rm, its sign selects the direction. Left: v << k. Right
        // by 32 - k, written as (v >> 1) >> (k ^ 31), which is 32 - k for k = 1..31 and the sign
        // fill (SHAD) or zero (SHLD) for k = 0. Shift counts are taken modulo 32, so Rm itself is
        // the left count and Rm ^ 31 the right one. The count is in S(1) (cl on x86-64).
        Op::Shad | Op::Shld => e.shift_dynamic(op == Op::Shad, rn, rm),
        Op::MulL => {
            e.alu(Alu::Mul, V::S(0), rn, rm);
            e.store_cpu(MACL, V::S(0));
        }
        // The low halfwords, sign- or zero-extended.
        Op::MulsW | Op::MuluW => {
            let ext = if op == Op::MulsW { Un::ExtsW } else { Un::ExtuW };
            e.un(ext, V::S(0), rn);
            e.un(ext, V::S(1), rm);
            e.alu(Alu::Mul, V::S(0), V::S(0), V::S(1));
            e.store_cpu(MACL, V::S(0));
        }
        Op::Dmuls | Op::Dmulu => {
            e.mul_wide(op == Op::Dmuls, rn, rm);
            e.store_cpu(MACH, V::S(1));
            e.store_cpu(MACL, V::S(0));
        }
        // Q and M are kept in SR in memory; its T bit there may be stale, as everywhere.
        Op::Div0u => {
            e.load_cpu(V::S(0), SR);
            e.alu(Alu::And, V::S(0), V::S(0), V::Imm(!(sr::M | sr::Q)));
            e.store_cpu(SR, V::S(0));
            e.mov(t, V::Imm(0));
        }
        Op::Div0s => {
            const { assert!(sr::M == sr::Q << 1) };
            e.alu(Alu::Shr, V::S(1), rm, V::Imm(31));
            e.alu(Alu::Shr, V::S(2), rn, V::Imm(31));
            e.mov(t, V::S(1));
            e.alu(Alu::Xor, t, t, V::S(2));
            e.alu(Alu::Shl, V::S(1), V::S(1), V::Imm(1));
            e.alu(Alu::Or, V::S(1), V::S(1), V::S(2));
            e.alu(Alu::Shl, V::S(1), V::S(1), V::Imm(sr::Q.trailing_zeros()));
            e.load_cpu(V::S(0), SR);
            e.alu(Alu::And, V::S(0), V::S(0), V::Imm(!(sr::M | sr::Q)));
            e.alu(Alu::Or, V::S(0), V::S(0), V::S(1));
            e.store_cpu(SR, V::S(0));
        }
        // As `Cpu::div1`: Rn:T shifted left, then Rm subtracted when Q and M are equal, else added.
        Op::Div1 => {
            // S(1): all ones to add, else zero. S(2): what to subtract, Rm or -Rm. S(0): the sign
            // shifted out.
            e.load_cpu(V::S(0), SR);
            e.alu(Alu::Shr, V::S(1), V::S(0), V::Imm(1));
            e.alu(Alu::Xor, V::S(1), V::S(1), V::S(0));
            e.alu(Alu::Shr, V::S(1), V::S(1), V::Imm(sr::Q.trailing_zeros()));
            e.alu(Alu::And, V::S(1), V::S(1), V::Imm(1));
            e.un(Un::Neg, V::S(1), V::S(1));
            e.alu(Alu::Xor, V::S(2), rm, V::S(1));
            e.alu(Alu::Sub, V::S(2), V::S(2), V::S(1));
            e.alu(Alu::Shr, V::S(0), rn, V::Imm(31));
            e.alu(Alu::Shl, rn, rn, V::Imm(1));
            e.alu(Alu::Or, rn, rn, t);
            // The carry or borrow: the result passed the value before, up or down (S(1) flips both
            // sides of the comparison for an addition).
            e.mov(t, rn);
            e.alu(Alu::Xor, t, t, V::S(1));
            e.alu(Alu::Sub, rn, rn, V::S(2));
            e.alu(Alu::Xor, V::S(2), rn, V::S(1));
            e.set_cond(Cond::Ugt, t, V::S(2), t);
            // T: the carry equals the sign shifted out. Q: M when T, else not M.
            e.alu(Alu::Xor, t, t, V::S(0));
            e.load_cpu(V::S(0), SR);
            e.alu(Alu::Shr, V::S(1), V::S(0), V::Imm(1));
            e.alu(Alu::Shl, V::S(2), t, V::Imm(sr::Q.trailing_zeros()));
            e.alu(Alu::Xor, V::S(1), V::S(1), V::S(2));
            e.alu(Alu::And, V::S(1), V::S(1), V::Imm(sr::Q));
            e.alu(Alu::And, V::S(0), V::S(0), V::Imm(!sr::Q));
            e.alu(Alu::Or, V::S(0), V::S(0), V::S(1));
            e.store_cpu(SR, V::S(0));
            e.alu(Alu::Xor, t, t, V::Imm(1));
        }
        Op::LdsMach => store_cpu(e, MACH, rn),
        Op::LdsMacl => store_cpu(e, MACL, rn),
        Op::LdsPr => mov(e, pr, rn),
        Op::StsMach => load_cpu(e, rn, MACH),
        Op::StsMacl => load_cpu(e, rn, MACL),
        Op::StsPr => mov(e, rn, pr),
        // SR with the T bit of the run (the one in memory may be stale).
        Op::StcSr => {
            e.load_cpu(V::S(0), SR);
            e.alu(Alu::And, V::S(0), V::S(0), V::Imm(!1));
            e.alu(Alu::Or, V::S(0), V::S(0), t);
            e.mov(rn, V::S(0));
        }
        Op::Fadd
        | Op::Fsub
        | Op::Fmul
        | Op::Fdiv
        | Op::Fmac
        | Op::FcmpEq
        | Op::FcmpGt
        | Op::Fabs
        | Op::Fneg
        | Op::Fldi0
        | Op::Fldi1
        | Op::Flds
        | Op::Fsts
        | Op::Fmov
        | Op::Float
        | Op::Ftrc
        | Op::LdsFpul
        | Op::StsFpul
        | Op::LdsFpscr
        | Op::StsFpscr
        | Op::Frchg
        | Op::Fschg => lower_fp::simple(e, op, raw, mode),
        Op::Bt | Op::Bf | Op::BtS | Op::BfS | Op::Bra | Op::Bsr | Op::Braf | Op::Bsrf | Op::Jmp | Op::Jsr | Op::Rts => {
            unreachable!("{op:?} is a branch: the region emits it, not lower::simple")
        }
        _ if lower_mem::is_mem(op) => unreachable!("{op:?} accesses memory: lower_mem emits it, not lower::simple"),
        _ => unreachable!("{op:?} is not lowered: lower::simple has no arm for it"),
    }
}

/// Where an unconditional delayed branch leaves the next PC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Target {
    /// A PC known at compile time (BRA, BSR).
    Const(u32),
    /// Read at run time and already stored in `cpu.pc` (BRAF, BSRF, JMP, JSR, RTS).
    InCpu,
}

/// Emit an unconditional delayed branch `op` with its slot `slot` (the step `step`): the target is
/// read first (a register target goes to `cpu.pc` before the slot runs, as the interpreter reads
/// it before the slot), then a call sets PR to the return point, then the slot runs.
///
/// A memory slot (`lower_mem`) runs its RAM check before all of that, as `inline.rs` does; the
/// region emits it before this: when the access is not plain RAM it jumps out with nothing
/// of the step done (`cpu.pc` and PR as before the step), and the region runs the whole step on
/// the helper. Between the check and the access only `S(0)` is used, so the host pointer stays in
/// `S(2)`. A register target whose value is known at compile time (`known`, the target itself) is
/// not stored: the region keeps it, as `inline.rs` does.
pub(crate) fn delayed(e: &mut impl Emit, step: StepInfo, op: Op, slot: Op, mode: Mode, known: Option<u32>) -> Target {
    let pc = step.pc;
    let slot_pc = pc.wrapping_add(2);
    let rn = V::G(Gr::R(n(step.raw) as u8));
    let pc_off = cpu_off::PC as i32;
    let memory = lower_mem::is_mem(slot);
    let target = match (op, known) {
        (Op::Bra | Op::Bsr, _) => Target::Const(branch_target(pc, step.raw, true)),
        (Op::Braf | Op::Bsrf | Op::Jmp | Op::Jsr, Some(target)) => Target::Const(target),
        (Op::Braf | Op::Bsrf, None) => {
            e.alu(Alu::Add, V::S(0), rn, V::Imm(pc.wrapping_add(4)));
            e.store_cpu(pc_off, V::S(0));
            Target::InCpu
        }
        (Op::Jmp | Op::Jsr, None) => {
            e.store_cpu(pc_off, rn);
            Target::InCpu
        }
        (Op::Rts, _) => {
            e.store_cpu(pc_off, V::G(Gr::Pr));
            Target::InCpu
        }
        _ => unreachable!("not an unconditional delayed branch: {op:?}"),
    };
    if matches!(op, Op::Bsr | Op::Jsr | Op::Bsrf) {
        e.mov(V::G(Gr::Pr), V::Imm(pc.wrapping_add(4)));
    }
    if memory {
        lower_mem::effect(e, slot, step.slot, mode);
    } else {
        simple(e, slot, step.slot, slot_pc, mode);
    }
    target
}
