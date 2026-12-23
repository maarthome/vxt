//! The FPU instructions the hand-written backend emits inline: the ones `inline::plan` runs inline
//! (single precision, LDS/STS FPUL included, with the FPU enabled and PR clear; LDS/STS FPSCR,
//! LDS.L/STS.L FPSCR and FPUL, FRCHG and FSCHG whenever the FPU is enabled), with the semantics of
//! `inline::effect` and the interpreter.
//!
//! The arithmetic works on the pinned FR registers (`Emit::fbin`, `Emit::fcmp`, `Emit::float`,
//! `Emit::ftrc`: one host instruction each and an out-of-line fix-up; `Emit::fmac`: f64 multiply,
//! f64 add and one rounding to f32, never a fused multiply-add), carrying the interpreter's NaN
//! choice and FTRC's saturation. Everything else moves bits: FABS and FNEG clear or flip the sign
//! with bit operations (`Emit::fr_sign`); FLDS and FSTS go through an integer register; FMOV and
//! the FMOV loads and stores of the visible bank use the host's FP moves (`Emit::fr_copy`,
//! `Emit::fr_load_ptr`, `Emit::fr_store_ptr`: loads, stores and register moves, which no FP control
//! register affects), and those of the other bank go through an integer register. No FP arithmetic
//! touches them, so neither the DN flush of the hardware nor a NaN quieting can.
//!
//! With `FPSCR.SZ` set the FMOV family moves register pairs: an even register number is `DRn` of
//! the visible bank, an odd one `XD(n - 1)` of the other bank, which lives in `Cpu` (only the
//! visible bank is pinned). In memory the pair's high word (the lower register) comes first.
//!
//! A write to FPSCR (LDS, LDS.L, FRCHG) may select the other bank: the pinned FR registers go to
//! the bank they belong to before the write and come from the new one after it, so the pinned
//! registers always hold the bank `cpu.fpscr` selects (what helper calls and the exit assume). LDS
//! and LDS.L end the block. FRCHG and FSCHG do not: the unit's key after them has FR or SZ toggled
//! (`codegen::key_after`), so the steps after them are emitted in the new mode, with the new bank
//! for the FR registers that live in `Cpu` (`Emit::set_fr_bank`), as Cranelift emits them.
//!
//! The memory forms are split like `lower_mem`'s: [`check`] computes the address and runs the RAM
//! check, [`effect`] makes the access through the pointer in `S(2)` and updates the registers.

use sh4::cpu::fpscr;
use sh4::decode::{Op, m, n};

use super::emit::{Alu, Emit, FBin, Label, V};
use super::lower;
use super::regmap::{FPSCR, FR, Gr};
use crate::inline::{Mode, fipr_vectors};

/// Whether `op` is one of the FPU memory instructions this module emits.
pub(crate) const fn is_mem(op: Op) -> bool {
    matches!(
        op,
        Op::FmovLoad
            | Op::FmovStore
            | Op::FmovPop
            | Op::FmovPush
            | Op::FmovLoadR0
            | Op::FmovStoreR0
            | Op::LdsLFpul
            | Op::StsLFpul
            | Op::LdsLFpscr
            | Op::StsLFpscr
    )
}

/// Whether `op` moves FR registers through memory (the FMOV family).
const fn is_fmov_mem(op: Op) -> bool {
    matches!(op, Op::FmovLoad | Op::FmovStore | Op::FmovPop | Op::FmovPush | Op::FmovLoadR0 | Op::FmovStoreR0)
}

/// The bytes the memory instruction `op` accesses: 8 for the FMOV family with `FPSCR.SZ` set.
fn width(op: Op, mode: Mode) -> u8 {
    if mode.fmov_pairs && is_fmov_mem(op) { 8 } else { 4 }
}

/// The bank and index of the high word of the pair register number `i` names (`FPSCR.SZ = 1`):
/// `DRi` of the visible bank for an even `i`, `XD(i - 1)` of the other bank for an odd one. The low
/// word is the next index.
const fn pair(bank: usize, i: u8) -> (usize, u8) {
    (bank ^ (i as usize & 1), i & !1)
}

/// `dst` = the bits of word `i` of FR bank `bank`: a pinned register for the visible bank, `Cpu` for
/// the other. `dst` is a scratch register.
fn get_word(e: &mut impl Emit, mode: Mode, bank: usize, i: u8, dst: V) {
    if bank == mode.bank {
        e.fr_bits(dst, i);
    } else {
        e.load_cpu(dst, FR + 64 * bank as i32 + 4 * i32::from(i));
    }
}

/// Word `i` of FR bank `bank` = the bits of `src`, a scratch register.
fn set_word(e: &mut impl Emit, mode: Mode, bank: usize, i: u8, src: V) {
    if bank == mode.bank {
        e.set_fr_bits(i, src);
    } else {
        e.store_cpu(FR + 64 * bank as i32 + 4 * i32::from(i), src);
    }
}

/// `cpu.fpscr = S(0)` (already masked with `fpscr::VALID`), the pinned FR registers stored to the
/// old bank (the key's) before and loaded from the new one (read from `cpu.fpscr`) after.
fn set_fpscr(e: &mut impl Emit) {
    e.spill_fr();
    e.store_cpu(FPSCR, V::S(0));
    e.reload_fr();
}

/// Emit the FPU instruction `op` (raw `raw`) without a memory access, in `mode` (whose bank must be
/// the emitter's, `Emit::set_fr_bank`). Only instructions `super::lowered` accepts reach here.
/// Every scratch register may change.
pub(crate) fn simple(e: &mut impl Emit, op: Op, raw: u16, mode: Mode) {
    let (ni, mi) = (n(raw) as u8, m(raw) as u8);
    let rn = V::G(Gr::R(ni));
    let fpul = V::G(Gr::Fpul);
    match op {
        Op::Fadd => e.fbin(FBin::Add, ni, mi),
        Op::Fsub => e.fbin(FBin::Sub, ni, mi),
        Op::Fmul => e.fbin(FBin::Mul, ni, mi),
        Op::Fdiv => e.fbin(FBin::Div, ni, mi),
        Op::Fmac => e.fmac(ni, mi),
        Op::Fipr => {
            let (vn, vm) = fipr_vectors(raw);
            e.fipr(vn as u8, vm as u8);
        }
        Op::FcmpEq => e.fcmp(false, ni, mi),
        Op::FcmpGt => e.fcmp(true, ni, mi),
        // The sign bit alone, by bit operations: NaN payloads and denormals stay as they are.
        Op::Fabs | Op::Fneg => e.fr_sign(ni, op == Op::Fabs),
        Op::Fldi0 => e.set_fr_bits(ni, V::Imm(0)),
        Op::Fldi1 => e.set_fr_bits(ni, V::Imm(1.0f32.to_bits())),
        Op::Flds => e.fr_bits(fpul, ni),
        Op::Fsts => e.set_fr_bits(ni, fpul),
        // Pair m to pair n, both words read before either is written (two pairs are the same
        // registers or none of them).
        Op::Fmov if mode.fmov_pairs && pair(mode.bank, mi).0 == mode.bank && pair(mode.bank, ni).0 == mode.bank => {
            let (si, di) = (mi & !1, ni & !1);
            e.fr_copy(di, si);
            e.fr_copy(di + 1, si + 1);
        }
        Op::Fmov if mode.fmov_pairs => {
            let (sb, si) = pair(mode.bank, mi);
            let (db, di) = pair(mode.bank, ni);
            if e.places().is_some() {
                e.fr_word_copy((db, di), (sb, si));
                return e.fr_word_copy((db, di + 1), (sb, si + 1));
            }
            get_word(e, mode, sb, si, V::S(0));
            get_word(e, mode, sb, si + 1, V::S(1));
            set_word(e, mode, db, di, V::S(0));
            set_word(e, mode, db, di + 1, V::S(1));
        }
        Op::Fmov => e.fr_copy(ni, mi),
        Op::Float => e.float(ni),
        Op::Ftrc => e.ftrc(ni),
        Op::LdsFpul => lower::mov(e, fpul, rn),
        Op::StsFpul => lower::mov(e, rn, fpul),
        Op::LdsFpscr => {
            e.alu(Alu::And, V::S(0), rn, V::Imm(fpscr::VALID));
            set_fpscr(e);
        }
        Op::StsFpscr => lower::load_cpu(e, rn, FPSCR),
        // The banks are the key's and the other one: both rows are known at compile time.
        Op::Frchg => {
            e.frchg(mode.bank as u8);
        }
        Op::Fschg => {
            e.load_cpu(V::S(0), FPSCR);
            e.alu(Alu::Xor, V::S(0), V::S(0), V::Imm(fpscr::SZ));
            e.store_cpu(FPSCR, V::S(0));
        }
        _ => unreachable!("{op:?} is not an FPU instruction lower_fp emits without memory"),
    }
}

/// The RAM check of the FPU memory instruction `op` (raw `raw`) in `mode`: its address (computed
/// into `S(1)` where it is not a register), then `Emit::access`, which jumps to `miss` when the
/// access is not plain RAM and otherwise leaves the host pointer in `S(2)`. Nothing of the guest
/// state changes.
pub(crate) fn check(e: &mut impl Emit, op: Op, raw: u16, mode: Mode, miss: Label) {
    let rn = V::G(Gr::R(n(raw) as u8));
    let rm = V::G(Gr::R(m(raw) as u8));
    let r0 = V::G(Gr::R(0));
    let w = width(op, mode);
    let (addr, write) = match op {
        Op::FmovLoad | Op::FmovPop => (rm, false),
        Op::FmovLoadR0 => return e.access_sum(w, false, r0, rm, miss),
        Op::FmovStore => (rn, true),
        Op::FmovStoreR0 => return e.access_sum(w, true, r0, rn, miss),
        Op::LdsLFpul | Op::LdsLFpscr => (rn, false),
        Op::FmovPush | Op::StsLFpul | Op::StsLFpscr => {
            return e.access_sum(w, true, rn, V::Imm(u32::from(w).wrapping_neg()), miss);
        }
        _ => unreachable!("{op:?} is not an FPU memory instruction lower_fp emits"),
    };
    e.access(w, write, addr, miss);
}

/// The access of the FPU memory instruction `op` through the pointer [`check`] left in `S(2)`, and
/// its register updates, as `inline::effect` gives them. A pair's high word is at the pointer, its
/// low word four bytes after it. Every scratch register but `S(3)` may change.
pub(crate) fn effect(e: &mut impl Emit, op: Op, raw: u16, mode: Mode) {
    let (ni, mi) = (n(raw) as u8, m(raw) as u8);
    let rn = V::G(Gr::R(ni));
    let rm = V::G(Gr::R(mi));
    let fpul = V::G(Gr::Fpul);
    let w = width(op, mode);
    let step = V::Imm(u32::from(w));
    match op {
        Op::FmovLoad | Op::FmovLoadR0 | Op::FmovPop => {
            if mode.fmov_pairs && pair(mode.bank, ni).0 == mode.bank {
                let i = ni & !1;
                e.fr_load_ptr(i, 0);
                e.fr_load_ptr(i + 1, 4);
            } else if mode.fmov_pairs {
                let (b, i) = pair(mode.bank, ni);
                e.fr_word_load(b, i, 0);
                e.fr_word_load(b, i + 1, 4);
            } else {
                e.fr_load_ptr(ni, 0);
            }
            if op == Op::FmovPop {
                e.alu(Alu::Add, rm, rm, step);
            }
        }
        Op::FmovStore | Op::FmovStoreR0 | Op::FmovPush => {
            if mode.fmov_pairs && pair(mode.bank, mi).0 == mode.bank {
                let i = mi & !1;
                e.fr_store_ptr(i, 0);
                e.fr_store_ptr(i + 1, 4);
            } else if mode.fmov_pairs {
                let (b, i) = pair(mode.bank, mi);
                e.fr_word_store(b, i, 0);
                e.fr_word_store(b, i + 1, 4);
            } else {
                e.fr_store_ptr(mi, 0);
            }
            if op == Op::FmovPush {
                e.alu(Alu::Sub, rn, rn, step);
            }
        }
        Op::LdsLFpul => {
            e.load_ptr(4, false, fpul);
            e.alu(Alu::Add, rn, rn, step);
        }
        Op::StsLFpul => {
            e.store_ptr(4, fpul);
            e.alu(Alu::Sub, rn, rn, step);
        }
        Op::LdsLFpscr => {
            e.load_ptr(4, false, V::S(0));
            e.alu(Alu::And, V::S(0), V::S(0), V::Imm(fpscr::VALID));
            set_fpscr(e);
            e.alu(Alu::Add, rn, rn, step);
        }
        Op::StsLFpscr => {
            e.load_cpu(V::S(0), FPSCR);
            e.store_ptr(4, V::S(0));
            e.alu(Alu::Sub, rn, rn, step);
        }
        _ => unreachable!("{op:?} is not an FPU memory instruction lower_fp emits"),
    }
}
