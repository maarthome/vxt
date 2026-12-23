//! The emitter interface the hand-written backend's lowering is written against, implemented once
//! per host architecture (`a64.rs`, `x64.rs`).
//!
//! Operands are 32-bit guest values ([`V`]): a guest register wherever its home is, a scratch
//! register, or a constant. The run counters are 64-bit and are named with [`V64`]. Every method
//! accepts every operand combination unless its documentation says otherwise; a combination the
//! host cannot encode directly borrows a scratch register through the stack and gives it back, so
//! no operand that the method does not write ever changes. Operations the emitter cannot encode
//! (an unknown scratch index, a constant destination) make [`Emit::finish`] fail.

use std::mem::offset_of;

use sh4::cpu::fpscr;

use super::places::{Look, Places};
use super::regmap::{FPSCR, FR, Gr};
use crate::runtime::BlockCtx;
#[cfg(target_arch = "x86_64")]
use crate::runtime::WindowMap;

/// A dynamic label of the emitted code.
pub(crate) type Label = dynasmrt::DynamicLabel;

/// A 32-bit operand: a guest register, scratch register `S(0..=3)` (`S(0)` also holds the helper's
/// result) or a constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum V {
    G(Gr),
    S(u8),
    Imm(u32),
}

/// A 64-bit operand for compares: a run counter, a scratch register or a zero-extended constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum V64 {
    Cycles,
    Steps,
    S(u8),
    Imm(u32),
}

/// A two-operand integer operation on 32-bit values. Shift and rotate counts are taken modulo 32;
/// `Mul` keeps the low 32 bits of the product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Alu {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Sar,
    /// Rotate right.
    Ror,
    Mul,
}

impl Alu {
    #[cfg(test)]
    pub(crate) const ALL: [Alu; 10] =
        [Alu::Add, Alu::Sub, Alu::And, Alu::Or, Alu::Xor, Alu::Shl, Alu::Shr, Alu::Sar, Alu::Ror, Alu::Mul];

    /// The result of `a op b`.
    pub(crate) fn eval(self, a: u32, b: u32) -> u32 {
        match self {
            Alu::Add => a.wrapping_add(b),
            Alu::Sub => a.wrapping_sub(b),
            Alu::And => a & b,
            Alu::Or => a | b,
            Alu::Xor => a ^ b,
            Alu::Shl => a << (b & 31),
            Alu::Shr => a >> (b & 31),
            Alu::Sar => ((a as i32) >> (b & 31)) as u32,
            Alu::Ror => a.rotate_right(b & 31),
            Alu::Mul => a.wrapping_mul(b),
        }
    }

    /// Whether `a op b == b op a`.
    pub(crate) fn commutes(self) -> bool {
        matches!(self, Alu::Add | Alu::And | Alu::Or | Alu::Xor | Alu::Mul)
    }

    /// Whether this is a shift or a rotate (the count is the second operand).
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn shifts(self) -> bool {
        matches!(self, Alu::Shl | Alu::Shr | Alu::Sar | Alu::Ror)
    }
}

/// A one-operand integer operation on a 32-bit value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Un {
    Not,
    Neg,
    /// Sign-extend the low byte.
    ExtsB,
    /// Sign-extend the low halfword.
    ExtsW,
    /// Zero-extend the low byte.
    ExtuB,
    /// Zero-extend the low halfword.
    ExtuW,
    /// Exchange the two low bytes (SWAP.B); the high halfword stays.
    SwapB,
}

impl Un {
    #[cfg(test)]
    pub(crate) const ALL: [Un; 7] = [Un::Not, Un::Neg, Un::ExtsB, Un::ExtsW, Un::ExtuB, Un::ExtuW, Un::SwapB];

    /// The result of the operation on `a`.
    pub(crate) fn eval(self, a: u32) -> u32 {
        match self {
            Un::Not => !a,
            Un::Neg => a.wrapping_neg(),
            Un::ExtsB => a as u8 as i8 as i32 as u32,
            Un::ExtsW => a as u16 as i16 as i32 as u32,
            Un::ExtuB => a & 0xFF,
            Un::ExtuW => a & 0xFFFF,
            Un::SwapB => (a & 0xFFFF_0000) | ((a & 0xFF) << 8) | ((a >> 8) & 0xFF),
        }
    }
}

/// A single-precision arithmetic operation `FRn = FRn op FRm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FBin {
    Add,
    Sub,
    Mul,
    Div,
}

/// A comparison of `a` with `b`, unsigned (`U*`) or signed (`S*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cond {
    Eq,
    Ne,
    Ult,
    Ule,
    Ugt,
    Uge,
    Slt,
    Sle,
    Sgt,
    Sge,
}

impl Cond {
    #[cfg(test)]
    pub(crate) const ALL: [Cond; 10] =
        [Cond::Eq, Cond::Ne, Cond::Ult, Cond::Ule, Cond::Ugt, Cond::Uge, Cond::Slt, Cond::Sle, Cond::Sgt, Cond::Sge];

    /// The condition that holds when this one does not.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn invert(self) -> Cond {
        match self {
            Cond::Eq => Cond::Ne,
            Cond::Ne => Cond::Eq,
            Cond::Ult => Cond::Uge,
            Cond::Ule => Cond::Ugt,
            Cond::Ugt => Cond::Ule,
            Cond::Uge => Cond::Ult,
            Cond::Slt => Cond::Sge,
            Cond::Sle => Cond::Sgt,
            Cond::Sgt => Cond::Sle,
            Cond::Sge => Cond::Slt,
        }
    }

    /// The condition with its operands exchanged: `a c b == b c.swap() a`.
    pub(crate) fn swap(self) -> Cond {
        match self {
            Cond::Eq => Cond::Eq,
            Cond::Ne => Cond::Ne,
            Cond::Ult => Cond::Ugt,
            Cond::Ule => Cond::Uge,
            Cond::Ugt => Cond::Ult,
            Cond::Uge => Cond::Ule,
            Cond::Slt => Cond::Sgt,
            Cond::Sle => Cond::Sge,
            Cond::Sgt => Cond::Slt,
            Cond::Sge => Cond::Sle,
        }
    }

    /// Whether `a c b` holds for 32-bit operands.
    pub(crate) fn eval(self, a: u32, b: u32) -> bool {
        self.eval64(u64::from(a), u64::from(b), a as i32 as i64, b as i32 as i64)
    }

    /// Whether `a c b` holds for 64-bit operands given unsigned (`a`, `b`) and signed (`sa`, `sb`).
    pub(crate) fn eval64(self, a: u64, b: u64, sa: i64, sb: i64) -> bool {
        match self {
            Cond::Eq => a == b,
            Cond::Ne => a != b,
            Cond::Ult => a < b,
            Cond::Ule => a <= b,
            Cond::Ugt => a > b,
            Cond::Uge => a >= b,
            Cond::Slt => sa < sb,
            Cond::Sle => sa <= sb,
            Cond::Sgt => sa > sb,
            Cond::Sge => sa >= sb,
        }
    }
}

/// Offsets of the `BlockCtx` fields the stubs and helper calls use.
pub(crate) const CTX_CPU: i32 = offset_of!(BlockCtx, cpu) as i32;
pub(crate) const CTX_RAM_MAP: i32 = offset_of!(BlockCtx, ram_map) as i32;
pub(crate) const CTX_CYCLES: i32 = offset_of!(BlockCtx, cycles) as i32;
pub(crate) const CTX_STEPS: i32 = offset_of!(BlockCtx, steps) as i32;
pub(crate) const CTX_ENTRY: i32 = offset_of!(BlockCtx, entry) as i32;
pub(crate) const CTX_HELPER: i32 = offset_of!(BlockCtx, helper) as i32;
/// Offset of `BlockCtx::cycle_limit`, which the exact-timing step checks compare against.
pub(crate) const CTX_CYCLE_LIMIT: i32 = offset_of!(BlockCtx, cycle_limit) as i32;
/// Offsets of the `BlockCtx` fields the budget tests, the stop test and the chain read or write.
#[cfg(all(test, target_arch = "aarch64"))]
pub(crate) const CTX_STEP_LIMIT: i32 = offset_of!(BlockCtx, step_limit) as i32;
pub(crate) const CTX_LAST_PC: i32 = offset_of!(BlockCtx, last_pc) as i32;
pub(crate) const CTX_LINKS: i32 = offset_of!(BlockCtx, links) as i32;
pub(crate) const CTX_JUMPS: i32 = offset_of!(BlockCtx, jumps) as i32;
pub(crate) const CTX_LINK_HITS: i32 = offset_of!(BlockCtx, link_hits) as i32;
pub(crate) const CTX_IRQ: i32 = offset_of!(BlockCtx, irq) as i32;
pub(crate) const CTX_STOPS: i32 = offset_of!(BlockCtx, stops) as i32;
pub(crate) const CTX_CHAINS: i32 = offset_of!(BlockCtx, chains) as i32;
/// Offsets of the `BlockCtx` fields the store check reads: the write map and the code-page bitmap.
#[cfg(target_arch = "x86_64")]
pub(crate) const CTX_WINDOW: i32 = (offset_of!(BlockCtx, window) + offset_of!(WindowMap, host)) as i32;
#[cfg(target_arch = "x86_64")]
pub(crate) const CTX_WINDOW_CODE: i32 = (offset_of!(BlockCtx, window) + offset_of!(WindowMap, code)) as i32;
#[cfg(target_arch = "x86_64")]
pub(crate) const CTX_ONE: i32 = offset_of!(BlockCtx, one) as i32;
#[cfg(target_arch = "x86_64")]
pub(crate) const CTX_SIGN: i32 = offset_of!(BlockCtx, sign) as i32;
#[cfg(target_arch = "x86_64")]
pub(crate) const CTX_NO_SIGN: i32 = offset_of!(BlockCtx, no_sign) as i32;
pub(crate) const CTX_WRITE_MAP: i32 = offset_of!(BlockCtx, write_map) as i32;
pub(crate) const CTX_CODE_BITS: i32 = offset_of!(BlockCtx, code_bits) as i32;

/// Every guest integer register as a [`Saves`] mask (bit `i` is `Gr::ALL[i]`).
pub(crate) const ALL_GR: u32 = (1 << Gr::ALL.len()) - 1;
/// T in a [`Saves`] mask.
pub(crate) const T_BIT: u32 = 1 << 16;
const _: () = assert!(matches!(Gr::ALL[16], Gr::T));

/// What a helper call stores before it and reloads after it (see [`Emit::call_helper`]), from the
/// step's footprint (`footprint.rs`). Bit `i` of a mask is `Gr::ALL[i]`, the same bit as
/// `regcache::Reg` for R0–R15, T, PR and FPUL.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Saves {
    /// The registers the step may read or write: stored to `Cpu` before the call (T merged into
    /// `sr`).
    pub(crate) stored: u32,
    /// The registers the step may write: reloaded from `Cpu` after the call (T from `sr`).
    pub(crate) reloaded: u32,
    /// The visible FR bank at the step (the block key's), whose row of `Cpu::fr` the FR registers
    /// go to; `None` for the row `cpu.fpscr` selects at run time.
    pub(crate) bank: Option<u8>,
    /// The step may change `FPSCR.FR`: the FR registers come back from the row `cpu.fpscr` selects
    /// after the call, not from `bank`'s.
    pub(crate) bank_changes: bool,
}

impl Saves {
    /// Everything, with the FR rows `cpu.fpscr` selects: the step may do anything.
    pub(crate) const ALL: Saves = Saves { stored: ALL_GR, reloaded: ALL_GR, bank: None, bank_changes: true };
}

/// A RAM range check of a base register ([`Emit::check_range`]), as `inline::check_ram_range`
/// makes it: the guest addresses `base + min_off ..= base + min_off + span` lie in one RAM chunk
/// (16 MiB for loads, the 1 MiB write chunk when `write`) and `base + min_off` is `align`-aligned;
/// with `write`, the pages of `base + w_lo` and (when `two_pages`) `base + w_hi` hold no compiled
/// code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Range {
    pub(crate) min_off: i32,
    pub(crate) span: u32,
    pub(crate) align: u8,
    pub(crate) write: bool,
    pub(crate) w_lo: i32,
    pub(crate) w_hi: i32,
    pub(crate) two_pages: bool,
}

/// Frame slots for the origins of [`Emit::check_range`]: one per guest register is always enough.
pub(crate) const HOIST_SLOTS: u8 = 16;

/// Where the guest registers are, and the visible FR bank.
pub(crate) type Spot = (Places, u8);

/// Code generation for one fragment. Fragments run between the entry stub's call and their `leave`;
/// see `regmap` for where every register lives and `stubs` for the calling convention.
pub(crate) trait Emit {
    /// Whether guest registers move between host registers and `Cpu` inside a unit (x86-64, see
    /// `places`). Where every register has a host register of its own they never do.
    const MOVES: bool = false;
    /// A new, unbound label.
    fn label(&mut self) -> Label;
    /// Bind `l` to the current position.
    fn bind(&mut self, l: Label);
    /// Jump to `l`.
    fn jump(&mut self, l: Label);
    /// Jump to `l` if `a c b` (32-bit).
    fn branch(&mut self, c: Cond, a: V, b: V, l: Label);
    /// Jump to `l` if `a c b` (64-bit).
    fn branch64(&mut self, c: Cond, a: V64, b: V64, l: Label);
    /// Jump to `l` if `(a + extra) c *(ctx + off)` (64-bit, no overflow): the test of a run counter
    /// against its limit. Uses `S(0)` and `S(2)`.
    fn branch_limit(&mut self, c: Cond, a: V64, extra: u32, off: i32, l: Label) {
        self.load_ctx64(V::S(2), off);
        if extra == 0 {
            self.branch64(c, a, V64::S(2), l);
        } else {
            self.add64(V::S(0), a, extra);
            self.branch64(c, V64::S(0), V64::S(2), l);
        }
    }
    /// Jump to `l` if any bit of `bits` is set in the byte at `base + off` (the operands of
    /// [`Emit::load_mem`]). May use `S(2)`.
    fn branch_bits(&mut self, base: V, off: i32, bits: u8, l: Label) {
        self.load_mem(1, V::S(2), base, off);
        self.alu(Alu::And, V::S(2), V::S(2), V::Imm(u32::from(bits)));
        self.branch(Cond::Ne, V::S(2), V::Imm(0), l);
    }
    /// Jump to `l` unless the `width` bytes (1, 4 or 8) at `base + off` (the operands of
    /// [`Emit::load_mem`]) are `k`, or with `equal`, if they are. May use `S(2)`.
    fn branch_word(&mut self, width: u8, base: V, off: i32, k: u32, equal: bool, l: Label) {
        self.load_mem(width, V::S(2), base, off);
        self.branch64(if equal { Cond::Eq } else { Cond::Ne }, V64::S(2), V64::Imm(k), l);
    }
    /// `dst = src`.
    fn mov(&mut self, dst: V, src: V);
    /// `dst = a op b`.
    fn alu(&mut self, op: Alu, dst: V, a: V, b: V);
    /// `dst = op src`.
    fn un(&mut self, op: Un, dst: V, src: V);
    /// The 64-bit product of `a` and `b` (sign-extended when `signed`, else zero-extended): the low
    /// word in `S(0)`, the high word in `S(1)`. `a` and `b` are guest registers or constants; every
    /// scratch register may change.
    fn mul_wide(&mut self, signed: bool, a: V, b: V);
    /// `dst = (a c b) as u32`.
    fn set_cond(&mut self, c: Cond, dst: V, a: V, b: V);
    /// `dst = ((a & b) == 0) as u32` (TST). `dst` is a guest register that is neither `a` nor `b`;
    /// may use `S(0)`.
    fn set_test(&mut self, dst: V, a: V, b: V) {
        set_test_generic(self, dst, a, b);
    }
    /// SHAD (`arith`) or SHLD: `n` shifted left by `m & 31` when `m >= 0`, else right (arithmetic
    /// for SHAD) by `32 - (m & 31)` (a count of 32 gives all sign bits, or zero). `n` and `m` are
    /// guest registers, possibly the same; may use `S(0)` and `S(1)`. arm64 overrides it with a
    /// branch-free form; x86-64 keeps this one, since without BMI2 (not in the baseline) the count
    /// must sit in cl and the branch-free form takes more instructions than it saves.
    fn shift_dynamic(&mut self, arith: bool, n: V, m: V) {
        let (done, negative) = (self.label(), self.label());
        let right = if arith { Alu::Sar } else { Alu::Shr };
        self.mov(V::S(1), m);
        self.branch(Cond::Slt, V::S(1), V::Imm(0), negative);
        self.alu(Alu::Shl, n, n, V::S(1));
        self.jump(done);
        self.bind(negative);
        // The count is 32 - (m & 31): one, then (m & 31) ^ 31.
        self.alu(Alu::Xor, V::S(1), V::S(1), V::Imm(31));
        self.alu(right, n, n, V::Imm(1));
        self.alu(right, n, n, V::S(1));
        self.bind(done);
    }
    /// Whether `v` lives in memory (a guest register with a `Cpu` home, or x86-64's `S(3)` slot).
    /// The lowering moves one of two memory operands into a scratch register first, which the
    /// emitter could only do by saving one around the operation.
    fn in_memory(&self, v: V) -> bool;
    /// `dst = *(ctx + off) as u32`.
    #[cfg_attr(not(test), allow(dead_code, reason = "used by the emitter tests only"))]
    fn load_ctx(&mut self, dst: V, off: i32);
    /// `*(ctx + off) as u32 = src`.
    fn store_ctx(&mut self, off: i32, src: V);
    /// 64-bit load of a `BlockCtx` field into scratch register `dst`.
    fn load_ctx64(&mut self, dst: V, off: i32);
    /// 64-bit store of scratch register (or zero-extended constant) `src` into a `BlockCtx` field.
    fn store_ctx64(&mut self, off: i32, src: V);
    /// `dst = *(cpu + off) as u32`.
    fn load_cpu(&mut self, dst: V, off: i32);
    /// `*(cpu + off) as u32 = src`.
    fn store_cpu(&mut self, off: i32, src: V);
    /// `*(cpu + off) as u8 = src as u8`.
    fn store_cpu8(&mut self, off: i32, src: V);
    /// Set the FR bank the block runs in (the key's `FPSCR.FR`): it places FR registers whose home
    /// is in `Cpu`. FRCHG inside a block changes it.
    ///
    /// The bank is a compile-time value: after a `call_helper` whose step may toggle `FPSCR.FR`
    /// (FRCHG, LDS or LDS.L to FPSCR), the lowering must call this again with the new bank or end
    /// the block. `call_helper` itself reloads the pinned FR from the bank in effect at run time.
    fn set_fr_bank(&mut self, bank: u8);
    /// Where the guest registers are now and the visible FR bank, where they move inside a unit
    /// ([`Emit::MOVES`]); `None` where every register stays in its home.
    fn places(&self) -> Option<Spot> {
        None
    }
    /// Ask the next [`Emit::set_cond`], [`Emit::set_test`], [`Emit::shift_out`] or [`Emit::fcmp`] of T
    /// to leave T in the host's flags alone, for a [`Emit::branch_t`] with only moves and FP arithmetic
    /// in between. An emitter that cannot sets T as usual.
    fn t_to_flags(&mut self) {}
    /// Whether T is in the host's flags only.
    fn t_in_flags(&self) -> bool {
        false
    }
    /// Jump to `l` when T is `set`. T is in its home or in the flags, and in neither after the latter
    /// (see [`Emit::know_t`]).
    fn branch_t(&mut self, set: bool, l: Label) {
        self.branch(if set { Cond::Ne } else { Cond::Eq }, V::G(Gr::T), V::Imm(0), l);
    }
    /// T is `t` from here on: its host register gets the value once something needs it.
    fn know_t(&mut self, _t: bool) {}
    /// Put a T given by [`Emit::know_t`] into its host register.
    fn settle_t(&mut self) {}
    /// `n = n << 1` (`left`) or `n >> 1` (arithmetic for `arith`), `t` the bit shifted out.
    fn shift_out(&mut self, left: bool, arith: bool, n: V, t: V) {
        if left {
            self.alu(Alu::Shr, t, n, V::Imm(31));
            self.alu(Alu::Shl, n, n, V::Imm(1));
        } else {
            self.alu(Alu::And, t, n, V::Imm(1));
            self.alu(if arith { Alu::Sar } else { Alu::Shr }, n, n, V::Imm(1));
        }
    }
    /// `n = n - 1`, `t` whether that is zero (DT).
    fn count_down(&mut self, n: V, t: V) {
        self.alu(Alu::Sub, n, n, V::Imm(1));
        self.set_cond(Cond::Eq, t, n, V::Imm(0));
    }
    /// From here on the guest registers are where `spot` says (another path leads here): no code.
    fn set_places(&mut self, _spot: Option<Spot>) {}
    /// The guest registers with a home in a host register while FR bank `bank` is visible, as bits
    /// of `regcache::Reg`.
    fn homes(_bank: u8) -> u64
    where
        Self: Sized,
    {
        0
    }
    /// Load every guest register from `Cpu` into its home, FR from the row `cpu.fpscr` selects. Uses
    /// `S(0)`.
    fn load_homes(&mut self) {}
    /// A unit head: the guest registers are in their homes, with FR bank `bank` visible. No code.
    fn at_homes(&mut self, bank: u8) {
        self.set_fr_bank(bank);
    }
    /// Whether every guest register is in its home, as unit heads, chains and exits need it.
    fn is_home(&self) -> bool {
        true
    }
    /// Move every guest register to its home. Uses `S(0)` and the FP scratch registers.
    fn go_home(&mut self) {}
    /// Move the guest registers to where `to` says. Uses `S(0)` and the FP scratch registers.
    fn go_to(&mut self, _to: &Places) {}
    /// Before an inline step that reads the guest registers `reads` and writes `writes` (bits of
    /// `regcache::Reg`): bring those worth it into host registers. `now` and `after` are the accesses
    /// ahead of the step and after it.
    fn need(&mut self, _reads: u64, _writes: u64, _now: &Look, _after: &Look) {}
    /// The second part of [`Emit::need`], once nothing can leave the step any more and before it
    /// writes a guest register. Uses `S(0)`.
    fn define(&mut self, _reads: u64, _writes: u64, _now: &Look, _after: &Look) {}
    /// FRCHG from bank `bank`: flip `FPSCR.FR`, and the visible bank with it. Uses the scratch
    /// registers.
    fn frchg(&mut self, bank: u8) {
        self.load_cpu(V::S(0), FPSCR);
        self.alu(Alu::Xor, V::S(0), V::S(0), V::Imm(fpscr::FR));
        self.spill_fr();
        self.store_cpu(FPSCR, V::S(0));
        self.reload_fr_bank(bank ^ 1);
    }
    /// `dst = bits of FRn` (visible bank).
    fn fr_bits(&mut self, dst: V, n: u8);
    /// `FRn = bits of src` (visible bank).
    fn set_fr_bits(&mut self, n: u8, src: V);
    /// `FRn` (visible bank) = the word at the host pointer in `S(2)` plus `off` (0 or 4), bit for
    /// bit: a move, never an FP operation, so NaN payloads, signs and denormals stay as they are.
    /// `S(2)` is unchanged; may use `S(0)`.
    fn fr_load_ptr(&mut self, n: u8, off: i32) {
        self.ptr_add(off);
        self.load_ptr(4, false, V::S(0));
        self.set_fr_bits(n, V::S(0));
        self.ptr_add(-off);
    }
    /// The word at the host pointer in `S(2)` plus `off` (0 or 4) = `FRn` (visible bank), bit for
    /// bit, as [`Emit::fr_load_ptr`]. `S(2)` is unchanged; may use `S(0)`.
    fn fr_store_ptr(&mut self, n: u8, off: i32) {
        self.ptr_add(off);
        self.fr_bits(V::S(0), n);
        self.store_ptr(4, V::S(0));
        self.ptr_add(-off);
    }
    /// [`Emit::fr_load_ptr`] into word `i` of FR bank `bank`, whichever bank is visible.
    fn fr_word_load(&mut self, bank: usize, i: u8, off: i32) {
        self.ptr_add(off);
        self.load_ptr(4, false, V::S(0));
        self.store_cpu(FR + 64 * bank as i32 + 4 * i32::from(i), V::S(0));
        self.ptr_add(-off);
    }
    /// [`Emit::fr_store_ptr`] of word `i` of FR bank `bank`, whichever bank is visible.
    fn fr_word_store(&mut self, bank: usize, i: u8, off: i32) {
        self.ptr_add(off);
        self.load_cpu(V::S(0), FR + 64 * bank as i32 + 4 * i32::from(i));
        self.store_ptr(4, V::S(0));
        self.ptr_add(-off);
    }
    /// Word `d.1` of FR bank `d.0` = word `s.1` of bank `s.0`, bit for bit. Only on a host with
    /// [`Emit::places`].
    fn fr_word_copy(&mut self, _d: (usize, u8), _s: (usize, u8)) {
        debug_assert!(false, "no register places");
    }
    /// FABS (`abs`) or FNEG of `FRn` (visible bank): bit 31 cleared or flipped, every other bit as
    /// it was (NaN payloads included), never an FP operation. May use `S(0)` and the FP scratch
    /// registers.
    fn fr_sign(&mut self, n: u8, abs: bool) {
        self.fr_bits(V::S(0), n);
        if abs {
            self.alu(Alu::And, V::S(0), V::S(0), V::Imm(0x7FFF_FFFF));
        } else {
            self.alu(Alu::Xor, V::S(0), V::S(0), V::Imm(0x8000_0000));
        }
        self.set_fr_bits(n, V::S(0));
    }
    /// `FRd = FRs` (visible bank), bit for bit, as [`Emit::fr_load_ptr`]. May use `S(0)`.
    fn fr_copy(&mut self, d: u8, s: u8) {
        self.fr_bits(V::S(0), s);
        self.set_fr_bits(d, V::S(0));
    }
    /// `FRn = FRn op FRm` (visible bank, single precision): one host instruction with `FRn` as its
    /// first operand, the interpreter's order (which decides the NaN an FSUB or FDIV returns). For
    /// FADD and FMUL a NaN result then becomes the first NaN of `FRn` and `FRm` with the quiet bit
    /// set, when either is one (the interpreter's `first_nan`), out of line; x86 CPUs return that
    /// NaN themselves, so x86-64 does it on macOS only (Rosetta). Never fused, never a different
    /// precision. May change `S(0)`, `S(1)` and the FP scratch registers.
    fn fbin(&mut self, op: FBin, n: u8, m: u8);
    /// FMAC: `FRn = FR0 * FRm + FRn`, as the interpreter computes it: the three operands widened to
    /// f64, an f64 multiply, then an f64 add (never a fused multiply-add), then one rounding to f32.
    /// A NaN sum is the first NaN of `FR0`, `FRm`, the product and `FRn` (widened, so quieted), which x86
    /// CPUs give by themselves for these operand orders. May
    /// change `S(0)`, `S(1)` and the FP scratch registers.
    fn fmac(&mut self, n: u8, m: u8);
    /// FIPR: `FR[n + 3] = FR[m..m + 4] . FR[n..n + 4]`, as the interpreter computes it: a sum of f64
    /// products from +0 in the order of the elements, rounded to f32 once, a NaN result the first one met.
    /// Only on a host whose `super::lowered` takes it. May change the FP scratch registers.
    fn fipr(&mut self, _n: u8, _m: u8) {
        unreachable!("FIPR runs on the helper on this host");
    }
    /// FCMP/EQ (`gt` false) or FCMP/GT: `T = FRn == FRm` or `T = FRn > FRm`, an ordered comparison
    /// (a NaN gives 0). May change `S(0)`, `S(1)` and the FP scratch registers.
    fn fcmp(&mut self, gt: bool, n: u8, m: u8);
    /// FLOAT: `FRn = FPUL as i32 as f32` (one rounding, to nearest). May change `S(0)`, `S(1)` and
    /// the FP scratch registers.
    fn float(&mut self, n: u8);
    /// FTRC: `FPUL = FRn` truncated to an i32, saturating (`0x7FFF_FFFF` above the range,
    /// `0x8000_0000` below it), with a NaN giving `0x8000_0000`. May change `S(0)`, `S(1)` and the
    /// FP scratch registers.
    fn ftrc(&mut self, n: u8);
    /// Store the pinned FR registers to the row of `Cpu::fr` of the bank of [`Emit::set_fr_bank`]
    /// (the one `cpu.fpscr` selects: before an FPSCR write that may select the other bank). Uses
    /// `S(1)`.
    fn spill_fr(&mut self);
    /// Load the pinned FR registers from the row of `Cpu::fr` that `cpu.fpscr` selects now (after an
    /// FPSCR write). Uses `S(1)`.
    fn reload_fr(&mut self);
    /// Load the pinned FR registers from the row of `Cpu::fr` of `bank` (after FRCHG, which selects
    /// the bank other than the block key's). Uses `S(1)`.
    fn reload_fr_bank(&mut self, bank: u8);
    /// Add `n` to the run's cycle counter.
    fn add_cycles(&mut self, n: u32);
    /// Add `n` to the run's step counter.
    fn add_steps(&mut self, n: u32);
    /// `dst = a + k` (64-bit); `dst` must be a scratch register.
    fn add64(&mut self, dst: V, a: V64, k: u32);
    /// `dst = base + (zero-extended idx << shift)` (64-bit, `shift <= 4`). `dst` is a scratch
    /// register (not the x86-64 `S(3)` slot), `base` a run counter or such a scratch register, and
    /// `idx` any 32-bit register operand.
    fn add_index64(&mut self, dst: V, base: V64, idx: V, shift: u8);
    /// `dst = k` (64-bit); `dst` is a scratch register.
    fn mov64(&mut self, dst: V, k: u64);
    /// `dst = *(base + off)`, zero-extended from `width` bytes (1, 4 or 8). `base` holds a host
    /// address; `dst` and `base` are scratch registers (not the x86-64 `S(3)` slot); `off >= 0`.
    fn load_mem(&mut self, width: u8, dst: V, base: V, off: i32);
    /// 64-bit `*(base + off) = src`, with the operands of [`Emit::load_mem`].
    fn store_mem64(&mut self, base: V, off: i32, src: V);
    /// The run's cycle counter, as a compare operand.
    #[cfg_attr(not(test), allow(dead_code, reason = "used by the emitter tests only"))]
    fn cycles(&self) -> V64 {
        V64::Cycles
    }
    /// The run's step counter, as a compare operand.
    #[cfg_attr(not(test), allow(dead_code, reason = "used by the emitter tests only"))]
    fn steps(&self) -> V64 {
        V64::Steps
    }
    /// Run the step at `pc` on the interpreter: store the pinned guest registers of `saves.stored`
    /// (T into `sr`), every pinned FR register (into the row of `saves.bank`) and the run counters
    /// into `ctx.cycles` / `ctx.steps`, call `ctx.helper(ctx, pc)`, then reload the counters, the
    /// registers of `saves.reloaded` and the FR registers (from the row `cpu.fpscr` selects when
    /// `saves.bank_changes`). Every other pinned register whose host register the call may clobber
    /// is kept: stored to its home in `Cpu` and reloaded (T, which `sr` holds only when the masks
    /// name it, in a frame slot). The packed result `(cycles << 1) | exit` is left in `S(0)`;
    /// portable code must treat the other scratch registers as clobbered (x86-64's `S(3)` frame
    /// slot happens to survive).
    fn call_helper(&mut self, pc: u32, saves: Saves);
    /// As [`Emit::call_helper`] with [`Saves::ALL`], for the step at the PC in `cpu.pc`.
    fn call_helper_at_cpu_pc(&mut self);
    /// The RAM check of a guest access of `width` bytes (1, 2, 4 or 8) at the 32-bit address `addr`
    /// (any operand). Inside the region's window (see `runtime::Window`, x86-64 only) one test of the
    /// address decides, and for a store one of its 1 MiB chunk's code flag. Elsewhere, as `inline.rs`
    /// does it: a load takes `ptr = ram_map[addr >> 24] + addr` and
    /// tests `RAM_MAP_INVALID | (width - 1)`; a store (`write`) takes `ptr = write_map[addr >> 20] +
    /// addr` and tests `RAM_MAP_INVALID | RAM_MAP_CODE | (width - 1)`, and where only `RAM_MAP_CODE`
    /// is set, out of line, the address's 4 KiB page in `code_bits`. When the access is not plain
    /// RAM (outside RAM, misaligned, or a store to a page with compiled code) it jumps to `miss`;
    /// otherwise the host pointer is in `S(2)`. Uses `S(0)` to `S(2)`; nothing else changes. When
    /// `addr` is a scratch register, a 32-bit operation wrote it last (its upper half is zero).
    fn access(&mut self, width: u8, write: bool, addr: V, miss: Label);
    /// [`Emit::access`] at `a + b`. Leaves nothing in `S(1)` to rely on.
    fn access_sum(&mut self, width: u8, write: bool, a: V, b: V, miss: Label) {
        self.alu(Alu::Add, V::S(1), a, b);
        self.access(width, write, V::S(1), miss);
    }
    /// The RAM check of an access of `width` bytes at the constant guest address `addr` (aligned to
    /// `width`), as `inline.rs` resolves `AddrKind::Const`: `ptr = ram_map[addr >> 24] + addr`, a
    /// miss when the entry is invalid (not tested when `known`: an earlier check of the chunk in
    /// the same straight-line code passed), and for a store, a miss when the page holds compiled
    /// code. The host pointer is left in `S(2)`. Uses `S(0)` to `S(2)`.
    fn access_const(&mut self, width: u8, write: bool, addr: u32, known: bool, miss: Label);
    /// The check of a whole range of accesses off the guest register `base` (see [`Range`] and
    /// `inline::check_ram_range`): when it holds, the host address of `base`'s current value (the
    /// range's origin) is left in `S(2)` and in frame slot `slot` (`0..HOIST_SLOTS`); otherwise it
    /// jumps to `miss`. Uses `S(0)` to `S(2)`; `S(3)` too on arm64.
    fn check_range(&mut self, base: V, range: Range, slot: u8, miss: Label);
    /// `S(2) = slot + off` (64-bit): the host address `off` bytes from the origin in frame slot
    /// `slot`.
    fn slot_ptr(&mut self, slot: u8, off: i32);
    /// `S(2) += off` (64-bit, signed).
    fn ptr_add(&mut self, off: i32);
    /// `dst` = the `width`-byte value (1, 2 or 4) at the host pointer in `S(2)`, sign-extended when
    /// `signed`, else zero-extended. `dst` is not `S(2)`; may use `S(0)`.
    fn load_ptr(&mut self, width: u8, signed: bool, dst: V);
    /// The low `width` bytes (1, 2 or 4) of `val` to the host pointer in `S(2)`. `val` is not `S(2)`;
    /// may use `S(0)`.
    fn store_ptr(&mut self, width: u8, val: V);
    /// `dst` = the guest value of `width` bytes at `addr` ([`Emit::access`], then
    /// [`Emit::load_ptr`]); jumps to `miss` with nothing changed when the access is not plain RAM.
    #[cfg_attr(not(test), allow(dead_code, reason = "used by the emitter tests only"))]
    fn load(&mut self, width: u8, signed: bool, dst: V, addr: V, miss: Label) {
        self.access(width, false, addr, miss);
        self.load_ptr(width, signed, dst);
    }
    /// Store the low `width` bytes of `val` at the guest address `addr` ([`Emit::access`], then
    /// [`Emit::store_ptr`]); jumps to `miss` with nothing changed when the access is not plain RAM.
    /// `val` is not one of `S(0)` to `S(2)`, which the check uses.
    #[cfg_attr(not(test), allow(dead_code, reason = "used by the emitter tests only"))]
    fn store(&mut self, width: u8, addr: V, val: V, miss: Label) {
        self.access(width, true, addr, miss);
        self.store_ptr(width, val);
    }
    /// Leave the run: return to the entry stub, which stores the pinned state.
    fn leave(&mut self);
    /// Jump to the fragment whose address is in scratch register `target` (64-bit).
    fn jump_to(&mut self, target: V);
    /// The offset of the next instruction from the start of the fragment.
    fn offset(&self) -> usize;
    /// The fragment's bytes (position-independent), or what went wrong.
    fn finish(self) -> Result<Vec<u8>, String>
    where
        Self: Sized;
}

/// [`Emit::set_test`] as an AND into `S(0)` and a compare.
pub(crate) fn set_test_generic<E: Emit + ?Sized>(e: &mut E, dst: V, a: V, b: V) {
    e.alu(Alu::And, V::S(0), a, b);
    e.set_cond(Cond::Eq, dst, V::S(0), V::Imm(0));
}

/// The emitter of the host architecture.
#[cfg(target_arch = "aarch64")]
pub(crate) type HostEmitter = super::a64::A64;
/// The emitter of the host architecture.
#[cfg(target_arch = "x86_64")]
pub(crate) type HostEmitter = super::x64::X64;
