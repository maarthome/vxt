//! Footprints of helper-executed steps: which cacheable guest registers a step may read and which
//! it may write (see `regcache`).
//!
//! A helper call goes through `Cpu::step_at`, which reads and writes the CPU. Before the call the
//! register cache stores only the dirty registers the step may read or write; after it, only the
//! registers the step may write are read back. A step that can raise an exception has a footprint
//! of every register: the exception path swaps R0–R7 with their bank copies and reads R15, so it
//! must see the full state, and every register may change.
//!
//! The table is by opcode, and the register fields come from the instruction word. It is
//! conservative where the exact set is not worth the detail: FR registers of double precision
//! (PR = 1) use every FR register, and the FPU group uses every FR register when SR.FD is set
//! (the exception path). FMOV FRm,FRn with SZ = 1 moves a register pair, and its footprint is the
//! two words of each pair (in the other bank for an odd register number). The FMOV memory forms
//! can raise an address error with either SZ (each longword must be 4-byte aligned), so they are
//! the full footprint, which covers the pair, Rm/Rn and the exception path. The test at the end
//! of this file runs every instruction word on random state and checks the two claims the
//! protocol depends on: registers outside the write set keep their values, and the result does
//! not depend on registers outside the read set. It also checks that a step that raises an
//! exception has the full footprint.

use sh4::decode::{Group, Op, decode, m, n};

use crate::Key;
use crate::discover::StepInfo;
use crate::regcache::{NREG, Reg};

/// Every cacheable register.
const ALL: u64 = (1 << NREG) - 1;
/// R0–R7: the registers `Cpu::set_sr` swaps with their bank copies when SR.RB changes.
const BANK: u64 = 0xFF;
/// Every FR register of both banks (the bits from FR0 of bank 0 upwards).
const FR_ALL: u64 = ALL & !((1 << 19) - 1);

/// Guest register `i` as a mask bit (R0–R15).
const fn rr(i: usize) -> u64 {
    Reg::r(i).bit()
}

/// The FR registers an FPU instruction addresses: FR`i` of the visible `bank`, or every FR
/// register in double precision (PR = 1), where the operands are register pairs of both banks.
const fn fr_of(pr: bool, bank: usize, i: usize) -> u64 {
    if pr { FR_ALL } else { Reg::fr(bank, i).bit() }
}

/// The two FR registers of the 64-bit FMOV register number `i` (FPSCR.SZ = 1) in the visible
/// `bank`: the words of `DRi` for an even `i`, of `XD(i - 1)`, in the other bank, for an odd `i`.
const fn fr_pair(bank: usize, i: usize) -> u64 {
    let (b, w) = (bank ^ (i & 1), i & !1);
    Reg::fr(b, w).bit() | Reg::fr(b, w + 1).bit()
}

/// The cacheable registers a step may read (`read`) and may write (`write`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Footprint {
    /// Registers the step may read, or whose value it may pass into its result.
    pub read: u64,
    /// Registers the step may change.
    pub write: u64,
}

impl Footprint {
    /// Every register, read and written: the footprint of a step that may raise an exception.
    pub const FULL: Self = Self { read: ALL, write: ALL };

    /// The footprint of one step: its instruction, and its delay slot when it is a delayed branch.
    /// A slot that is itself a branch is an illegal slot, which raises an exception.
    #[must_use]
    pub fn of_step(step: StepInfo, key: Key) -> Self {
        let fp = of_op(decode(step.raw), step.raw, key);
        if !step.delayed {
            return fp;
        }
        let slot = decode(step.slot);
        if slot.is_branch() {
            return Self::FULL;
        }
        let sfp = of_op(slot, step.slot, key);
        Self { read: fp.read | sfp.read, write: fp.write | sfp.write }
    }
}

/// Whether `op` is privileged (it raises an exception in user mode). Must match
/// `sh4::cpu` (see the test at the end of this file).
const fn is_privileged(op: Op) -> bool {
    matches!(
        op,
        Op::Rte
            | Op::Sleep
            | Op::Ldtlb
            | Op::LdcSr
            | Op::LdcVbr
            | Op::LdcSsr
            | Op::LdcSpc
            | Op::LdcDbr
            | Op::LdcBank
            | Op::LdcLSr
            | Op::LdcLVbr
            | Op::LdcLSsr
            | Op::LdcLSpc
            | Op::LdcLDbr
            | Op::LdcLBank
            | Op::StcSr
            | Op::StcVbr
            | Op::StcSsr
            | Op::StcSpc
            | Op::StcSgr
            | Op::StcDbr
            | Op::StcBank
            | Op::StcLSr
            | Op::StcLVbr
            | Op::StcLSsr
            | Op::StcLSpc
            | Op::StcLSgr
            | Op::StcLDbr
            | Op::StcLBank
    )
}

/// The footprint of one instruction (not counting a delay slot) run under `key`.
#[must_use]
pub fn of_op(op: Op, raw: u16, key: Key) -> Footprint {
    let (fp, raises) = table(op, raw, key);
    if raises { Footprint::FULL } else { fp }
}

/// The registers `step` (its slot included) reads and writes when it completes without an exception:
/// what its inline code uses.
#[must_use]
pub fn of_inline(step: StepInfo, key: Key) -> Footprint {
    let fp = inline_op(decode(step.raw), step.raw, key);
    if !step.delayed {
        return fp;
    }
    let sfp = inline_op(decode(step.slot), step.slot, key);
    Footprint { read: fp.read | sfp.read, write: fp.write | sfp.write }
}

/// [`of_inline`] of one instruction.
#[must_use]
pub fn inline_op(op: Op, raw: u16, key: Key) -> Footprint {
    let bits = key.bits();
    let bank = usize::from(bits & 4 != 0);
    let (rn, rm, r0) = (rr(n(raw)), rr(m(raw)), rr(0));
    let fr = |i: usize| if bits & 2 != 0 { fr_pair(bank, i) } else { Reg::fr(bank, i).bit() };
    let (read, write) = match op {
        Op::FmovLoad => (rm, fr(n(raw))),
        Op::FmovLoadR0 => (rm | r0, fr(n(raw))),
        Op::FmovPop => (rm, rm | fr(n(raw))),
        Op::FmovStore => (rn | fr(m(raw)), 0),
        Op::FmovStoreR0 => (rn | r0 | fr(m(raw)), 0),
        Op::FmovPush => (rn | fr(m(raw)), rn),
        _ => return table(op, raw, key).0,
    };
    Footprint { read, write }
}

/// The registers an instruction reads and writes when it raises no exception (none for the FMOV
/// family's memory forms, see [`inline_op`]), and whether it may raise one.
#[allow(clippy::too_many_lines, reason = "one arm per instruction, which is the table")]
#[allow(clippy::match_same_arms, reason = "one arm per opcode, so that the table reads by opcode")]
fn table(op: Op, raw: u16, key: Key) -> (Footprint, bool) {
    let bits = key.bits();
    let pr = bits & 1 != 0;
    let sz = bits & 2 != 0;
    let bank = usize::from(bits & 4 != 0);
    let md = bits & 0x20 != 0;
    let fd = bits & 0x08 != 0;
    let (ni, mi) = (n(raw), m(raw));
    let rn = rr(ni);
    let rm = rr(mi);
    let r0 = rr(0);
    let t = Reg::T.bit();
    let pr_bit = Reg::PR.bit();
    let fpul = Reg::FPUL.bit();
    let fr_n = fr_of(pr, bank, ni);
    let fr_m = fr_of(pr, bank, mi);
    let fr0 = fr_of(pr, bank, 0);

    // (read, write, faults). A faulting instruction, or a privileged one in user mode, is FULL.
    let (read, write, faults) = match op {
        // ---- data transfer ----
        Op::MovRR => (rm, rn, false),
        Op::MovI => (0, rn, false),
        Op::Mova => (0, r0, false),
        // The PC-relative addresses are even and aligned by construction.
        Op::MovWPc | Op::MovLPc => (0, rn, false),
        Op::MovBStore => (rn | rm, 0, false),
        Op::MovWStore | Op::MovLStore => (rn | rm, 0, true),
        Op::MovBLoad => (rm, rn, false),
        Op::MovWLoad | Op::MovLLoad => (rm, rn, true),
        Op::MovBPush => (rn | rm, rn, false),
        Op::MovWPush | Op::MovLPush => (rn | rm, rn, true),
        Op::MovBPop => (rm, rn | rm, false),
        Op::MovWPop | Op::MovLPop => (rm, rn | rm, true),
        Op::MovBStoreDisp => (rm | r0, 0, false),
        Op::MovWStoreDisp => (rm | r0, 0, true),
        Op::MovLStoreDisp => (rn | rm, 0, true),
        Op::MovBLoadDisp => (rm, r0, false),
        Op::MovWLoadDisp => (rm, r0, true),
        Op::MovLLoadDisp => (rm, rn, true),
        Op::MovBStoreR0 => (r0 | rn | rm, 0, false),
        Op::MovWStoreR0 | Op::MovLStoreR0 => (r0 | rn | rm, 0, true),
        Op::MovBLoadR0 => (r0 | rm, rn, false),
        Op::MovWLoadR0 | Op::MovLLoadR0 => (r0 | rm, rn, true),
        Op::MovBStoreGbr => (r0, 0, false),
        Op::MovWStoreGbr | Op::MovLStoreGbr => (r0, 0, true),
        Op::MovBLoadGbr => (0, r0, false),
        Op::MovWLoadGbr | Op::MovLLoadGbr => (0, r0, true),
        Op::Movt => (t, rn, false),
        Op::SwapB | Op::SwapW => (rm, rn, false),
        Op::Xtrct => (rn | rm, rn, false),
        Op::Movca => (r0 | rn, 0, true),

        // ---- arithmetic ----
        Op::Add | Op::Sub | Op::And | Op::Or | Op::Xor => (rn | rm, rn, false),
        Op::AddI => (rn, rn, false),
        Op::Addc | Op::Subc => (rn | rm | t, rn | t, false),
        Op::Addv | Op::Subv => (rn | rm, rn | t, false),
        Op::Neg | Op::Not => (rm, rn, false),
        Op::Negc => (rm | t, rn | t, false),
        Op::CmpEqI => (r0, t, false),
        Op::CmpEq | Op::CmpHs | Op::CmpGe | Op::CmpHi | Op::CmpGt | Op::CmpStr => (rn | rm, t, false),
        Op::CmpPz | Op::CmpPl => (rn, t, false),
        Op::Div1 => (rn | rm | t, rn | t, false),
        Op::Div0s => (rn | rm, t, false),
        Op::Div0u => (0, t, false),
        Op::Dmuls | Op::Dmulu | Op::MulL | Op::MulsW | Op::MuluW => (rn | rm, 0, false),
        Op::MacL | Op::MacW => (rn | rm, rn | rm, true),
        Op::Dt => (rn, rn | t, false),
        Op::ExtsB | Op::ExtsW | Op::ExtuB | Op::ExtuW => (rm, rn, false),

        // ---- logic ----
        Op::Tas => (rn, t, false),
        Op::AndI | Op::OrI | Op::XorI => (r0, r0, false),
        Op::AndB | Op::OrB | Op::XorB => (r0, 0, false),
        Op::Tst => (rn | rm, t, false),
        Op::TstI | Op::TstB => (r0, t, false),

        // ---- shifts ----
        Op::Rotl | Op::Rotr | Op::Shal | Op::Shar | Op::Shll | Op::Shlr => (rn, rn | t, false),
        Op::Rotcl | Op::Rotcr => (rn | t, rn | t, false),
        Op::Shll2 | Op::Shll8 | Op::Shll16 | Op::Shlr2 | Op::Shlr8 | Op::Shlr16 => (rn, rn, false),
        Op::Shad | Op::Shld => (rn | rm, rn, false),

        // ---- branches (the delay slot is added by `Footprint::of_step`) ----
        Op::Bf | Op::Bt | Op::BfS | Op::BtS => (t, 0, false),
        Op::Bra => (0, 0, false),
        Op::Braf | Op::Jmp => (rn, 0, false),
        Op::Bsr => (0, pr_bit, false),
        Op::Bsrf | Op::Jsr => (rn, pr_bit, false),
        Op::Rts => (pr_bit, 0, false),
        // RTE swaps R0–R7 and sets T from SSR.
        Op::Rte => (BANK, BANK | t, false),

        // ---- system ----
        Op::Clrmac | Op::Clrs | Op::Sets | Op::Nop => (0, 0, false),
        Op::Clrt | Op::Sett => (0, t, false),
        Op::Sleep | Op::Ldtlb => (0, 0, false),
        Op::Trapa | Op::Illegal => (0, 0, true),
        Op::Ocbi | Op::Ocbp | Op::Ocbwb | Op::Pref => (rn, 0, false),
        Op::LdcSr => (rn | BANK, BANK | t, false),
        Op::LdcGbr | Op::LdcVbr | Op::LdcSsr | Op::LdcSpc | Op::LdcDbr => (rn, 0, false),
        Op::LdcBank => (rn, BANK, false),
        Op::LdcLSr => (rn | BANK, rn | BANK | t, true),
        Op::LdcLGbr | Op::LdcLVbr | Op::LdcLSsr | Op::LdcLSpc | Op::LdcLDbr => (rn, rn, true),
        Op::LdcLBank => (rn | BANK, rn | BANK, true),
        Op::LdsMach | Op::LdsMacl => (rn, 0, false),
        Op::LdsPr => (rn, pr_bit, false),
        Op::LdsLMach | Op::LdsLMacl => (rn, rn, true),
        Op::LdsLPr => (rn, rn | pr_bit, true),
        Op::StcSr => (t, rn, false),
        Op::StcGbr | Op::StcVbr | Op::StcSsr | Op::StcSpc | Op::StcSgr | Op::StcDbr | Op::StcBank => {
            (0, rn, false)
        }
        Op::StcLSr => (rn | t, rn, true),
        Op::StcLGbr | Op::StcLVbr | Op::StcLSsr | Op::StcLSpc | Op::StcLSgr | Op::StcLDbr | Op::StcLBank => {
            (rn, rn, true)
        }
        Op::StsMach | Op::StsMacl => (0, rn, false),
        Op::StsPr => (pr_bit, rn, false),
        Op::StsLMach | Op::StsLMacl => (rn, rn, true),
        Op::StsLPr => (rn | pr_bit, rn, true),

        // ---- FPU (FPSCR is in memory and is not cached; FPUL and FR are) ----
        // With SZ = 1 the move is of pairs whatever PR is (the interpreter tests SZ first).
        Op::Fmov => {
            if sz {
                (fr_pair(bank, mi), fr_pair(bank, ni), false)
            } else {
                (fr_m, fr_n, false)
            }
        }
        // The FMOV family accesses memory with 4-byte alignment per longword (a misaligned
        // address faults), with SZ = 0 and with SZ = 1 (8 bytes, two longwords).
        Op::FmovLoad | Op::FmovLoadR0 | Op::FmovPop | Op::FmovStore | Op::FmovStoreR0 | Op::FmovPush => {
            (0, 0, true)
        }
        Op::Fldi0 | Op::Fldi1 => (0, fr_n, false),
        Op::Flds => (fr_n, fpul, false),
        Op::Fsts => (fpul, fr_n, false),
        Op::Fabs | Op::Fneg | Op::Fsqrt => (fr_n, fr_n, false),
        Op::Fadd | Op::Fsub | Op::Fmul | Op::Fdiv => (fr_n | fr_m, fr_n, false),
        Op::Fmac => (fr0 | fr_m | fr_n, fr_n, false),
        Op::FcmpEq | Op::FcmpGt => (fr_n | fr_m, t, false),
        Op::Float => (fpul, fr_n, false),
        Op::Ftrc => (fr_n, fpul, false),
        Op::Fipr => {
            let (vn, vm) = crate::inline::fipr_vectors(raw);
            let read = (0..4).fold(0, |r, i| r | Reg::fr(bank, vn + i).bit() | Reg::fr(bank, vm + i).bit());
            (read, Reg::fr(bank, vn + 3).bit(), false)
        }
        Op::Ftrv => (FR_ALL, FR_ALL, false),
        Op::Fcnvds => (FR_ALL, fpul, false),
        Op::Fcnvsd => (fpul, FR_ALL, false),
        Op::Frchg | Op::Fschg => (0, 0, false),
        Op::LdsFpul => (rn, fpul, false),
        Op::StsFpul => (fpul, rn, false),
        Op::LdsFpscr => (rn, 0, false),
        Op::StsFpscr => (0, rn, false),
        Op::LdsLFpul => (rn, rn | fpul, true),
        Op::StsLFpul => (rn | fpul, rn, true),
        Op::LdsLFpscr | Op::StsLFpscr => (rn, rn, true),
    };
    // Group::Fpu raises FPU-disabled when SR.FD is set; in user mode a privileged op raises too.
    let fpu_disabled = fd && op.group() == Group::Fpu;
    let privileged = is_privileged(op) && !md;
    (Footprint { read, write }, faults || fpu_disabled || privileged)
}

#[cfg(test)]
mod tests {
    use sh4::cpu::{Cpu, fpscr, sr};
    use sh4::decode::{Op, decode};
    use sh4::{Bus, RamRegion};

    use super::Footprint;
    use crate::Key;
    use crate::discover::StepInfo;
    use crate::regcache::{NREG, Reg};

    /// Size of the test memory in bytes (a power of two; addresses are masked into it).
    const MEM: usize = 1 << 20;
    /// Where the instruction word and its delay slot sit.
    const PC: u32 = 0x0001_0000;
    /// Random states per instruction word.
    const TRIALS: u32 = 3;

    /// A flat memory with an undo log: each write first records the byte it replaces, so that a
    /// step can run and be undone without copying the memory.
    struct Mem {
        bytes: Vec<u8>,
        log: Vec<(usize, u8)>,
    }

    impl Mem {
        fn idx(addr: u32) -> usize {
            (addr as usize) & (MEM - 1)
        }
        /// Record the bytes `i..i+len` before they change.
        fn note(&mut self, i: usize, len: usize) {
            for k in i..i + len {
                self.log.push((k & (MEM - 1), self.bytes[k & (MEM - 1)]));
            }
        }
        /// Restore every byte written after the log had `mark` entries.
        fn undo(&mut self, mark: usize) {
            while self.log.len() > mark {
                let (k, v) = self.log.pop().expect("entry above the mark");
                self.bytes[k] = v;
            }
        }
        /// Store an instruction word without logging (outside a step).
        fn poke16(&mut self, addr: u32, v: u16) {
            let i = Self::idx(addr);
            self.bytes[i..i + 2].copy_from_slice(&v.to_le_bytes());
        }
    }

    impl Bus for Mem {
        fn read8(&mut self, addr: u32) -> u8 {
            self.bytes[Self::idx(addr)]
        }
        fn read16(&mut self, addr: u32) -> u16 {
            let i = Self::idx(addr);
            u16::from_le_bytes([self.bytes[i], self.bytes[(i + 1) & (MEM - 1)]])
        }
        fn read32(&mut self, addr: u32) -> u32 {
            let i = Self::idx(addr);
            let b = |k: usize| self.bytes[(i + k) & (MEM - 1)];
            u32::from_le_bytes([b(0), b(1), b(2), b(3)])
        }
        fn write8(&mut self, addr: u32, v: u8) {
            let i = Self::idx(addr);
            self.note(i, 1);
            self.bytes[i] = v;
        }
        fn write16(&mut self, addr: u32, v: u16) {
            let i = Self::idx(addr);
            self.note(i, 2);
            for (k, b) in v.to_le_bytes().into_iter().enumerate() {
                self.bytes[(i + k) & (MEM - 1)] = b;
            }
        }
        fn write32(&mut self, addr: u32, v: u32) {
            let i = Self::idx(addr);
            self.note(i, 4);
            for (k, b) in v.to_le_bytes().into_iter().enumerate() {
                self.bytes[(i + k) & (MEM - 1)] = b;
            }
        }
        fn pending_interrupt(&mut self) -> Option<(u8, u32)> {
            None
        }
        fn ram_regions(&mut self) -> [RamRegion; 2] {
            [RamRegion::EMPTY; 2]
        }
    }

    /// Small deterministic generator (xorshift64).
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        fn bit(&mut self) -> u32 {
            (self.next() & 1) as u32
        }
    }

    /// A register value: an aligned or unaligned address in the test memory, a small number, or
    /// arbitrary bits.
    fn random_word(rng: &mut Rng) -> u32 {
        match rng.below(10) {
            0..=3 => (rng.below(MEM as u64) as u32) & !3,
            4 | 5 => rng.below(MEM as u64) as u32,
            6 | 7 => rng.below(64) as u32,
            _ => rng.next() as u32,
        }
    }

    /// FPU bits: normal, denormal, zero, infinite, NaN and arbitrary.
    fn random_fr(rng: &mut Rng) -> u32 {
        match rng.below(6) {
            0 => ((rng.below(64) as u32) << 23) | (rng.next() as u32 & 0x807F_FFFF),
            1 => rng.next() as u32 & 0x007F_FFFF,
            2 => 0x7F80_0000 | (rng.next() as u32 & 0x8000_0000),
            _ => rng.next() as u32,
        }
    }

    /// A random CPU state: registers, both banks, SR (MD, RB, FD and T vary), FPSCR and FPU.
    fn random_cpu(rng: &mut Rng) -> Cpu {
        let mut cpu = Cpu::new();
        for r in &mut cpu.r {
            *r = random_word(rng);
        }
        for r in &mut cpu.r_bank {
            *r = random_word(rng);
        }
        let mut s = rng.bit() * sr::RB + rng.bit() * sr::T;
        if rng.below(3) != 0 {
            s |= sr::MD;
        }
        if rng.below(4) == 0 {
            s |= sr::FD;
        }
        cpu.set_sr(s);
        cpu.fpscr = rng.next() as u32 & fpscr::VALID;
        cpu.fpul = random_fr(rng);
        cpu.pr = random_word(rng);
        cpu.gbr = random_word(rng);
        cpu.vbr = random_word(rng);
        cpu.ssr = random_word(rng);
        cpu.spc = random_word(rng);
        cpu.sgr = random_word(rng);
        cpu.dbr = random_word(rng);
        cpu.mach = random_word(rng);
        cpu.macl = random_word(rng);
        for bank in &mut cpu.fr {
            for r in bank {
                *r = random_fr(rng);
            }
        }
        cpu.pc = PC;
        cpu
    }

    /// Whether register `i` is in `mask`.
    const fn in_mask(mask: u64, i: usize) -> bool {
        (mask >> i) & 1 != 0
    }

    /// Value of cacheable register `i` (T: the low bit of SR).
    fn get(cpu: &Cpu, i: usize) -> u32 {
        if i < 16 {
            return cpu.r[i];
        }
        match i {
            _ if i == Reg::T.index() => cpu.sr & 1,
            _ if i == Reg::PR.index() => cpu.pr,
            _ if i == Reg::FPUL.index() => cpu.fpul,
            _ => {
                let k = i - Reg::fr(0, 0).index();
                cpu.fr[k / 16][k % 16]
            }
        }
    }

    /// Set cacheable register `i` to `v` (T: the low bit).
    fn set(cpu: &mut Cpu, i: usize, v: u32) {
        if i < 16 {
            cpu.r[i] = v;
            return;
        }
        match i {
            _ if i == Reg::T.index() => cpu.sr = (cpu.sr & !sr::T) | (v & 1),
            _ if i == Reg::PR.index() => cpu.pr = v,
            _ if i == Reg::FPUL.index() => cpu.fpul = v,
            _ => {
                let k = i - Reg::fr(0, 0).index();
                cpu.fr[k / 16][k % 16] = v;
            }
        }
    }

    /// Run the step at `PC` on `cpu`, and return the result, the memory writes (address and the
    /// value left there), and undo the writes.
    fn run_step(cpu: &mut Cpu, mem: &mut Mem) -> (sh4::StepResult, Vec<(usize, u8)>) {
        let mark = mem.log.len();
        let result = cpu.step_at(mem, PC);
        let writes: Vec<(usize, u8)> = mem.log[mark..].iter().map(|&(k, _)| (k, mem.bytes[k])).collect();
        mem.undo(mark);
        (result, writes)
    }

    #[test]
    fn helper_footprints_hold_on_random_state() {
        let mut rng = Rng(0x5EED_F007_0000_0001);
        let mut mem = Mem { bytes: (0..MEM).map(|_| rng.next() as u8).collect(), log: Vec::new() };
        let mut raised = 0u64;
        let mut failures: Vec<String> = Vec::new();
        for raw in 0..=u16::MAX {
            let op = decode(raw);
            let delayed = matches!(
                op,
                Op::Bra | Op::Bsr | Op::Braf | Op::Bsrf | Op::Jmp | Op::Jsr | Op::Rts | Op::Rte | Op::BtS | Op::BfS
            );
            for _ in 0..TRIALS {
                let slot = rng.next() as u16;
                mem.poke16(PC, raw);
                mem.poke16(PC + 2, slot);
                let state = random_cpu(&mut rng);
                let key = Key::of(state.sr, state.fpscr);
                let fp = Footprint::of_step(StepInfo { pc: PC, raw, delayed, slot }, key);

                // Run A: the state as generated.
                let mut a = state.clone();
                let (ra, writes_a) = run_step(&mut a, &mut mem);
                if ra.ended_block {
                    raised += 1;
                    if fp != Footprint::FULL {
                        failures.push(format!("raw {raw:04x} {op:?} raised an exception with footprint {fp:?}"));
                    }
                }
                for i in 0..NREG {
                    if !in_mask(fp.write, i) && get(&a, i) != get(&state, i) {
                        failures.push(format!("raw {raw:04x} {op:?}: register {i} changed outside its write set"));
                    }
                }

                // Run B: the registers outside the read set get new values. The result, the
                // writes to memory and the registers in the write set must not change.
                let mut b = state.clone();
                for i in 0..NREG {
                    if !in_mask(fp.read, i) {
                        set(&mut b, i, random_word(&mut rng));
                    }
                }
                let b_init = b.clone();
                let (rb, writes_b) = run_step(&mut b, &mut mem);
                if rb.ended_block != ra.ended_block || rb.cycles != ra.cycles || writes_a != writes_b {
                    failures.push(format!("raw {raw:04x} {op:?}: result depends on registers outside the read set"));
                    continue;
                }
                // A register that both runs leave as it came in is not compared: it passes through,
                // and its input differs between the runs when it is outside the read set. Every
                // other register, and all the other state, must end the same in both runs.
                let (mut ao, mut bo) = (a.clone(), b.clone());
                for i in 0..NREG {
                    if get(&a, i) == get(&state, i) && get(&b, i) == get(&b_init, i) {
                        set(&mut ao, i, 0);
                        set(&mut bo, i, 0);
                    }
                }
                if format!("{ao:?}") != format!("{bo:?}") {
                    failures.push(format!("raw {raw:04x} {op:?}: state depends on registers outside the read set"));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "{} footprint violations, first: {:#?}",
            failures.len(),
            &failures[..failures.len().min(20)]
        );
        assert!(raised > 0, "no random state raised an exception");
    }
}
