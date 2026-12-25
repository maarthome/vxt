//! Register effects of one instruction: which general registers it reads and writes, and which
//! other state it touches, as the executors (`exec_int.rs`, `exec_ctrl.rs`, `exec_fpu.rs`)
//! implement it.
//!
//! The idle-loop skipper uses this to tell which parts of the CPU state a loop iteration depends
//! on and which it overwrites (see `machine::idle`). The guarantees are those of [`Effects`]; the
//! exhaustive test at the bottom checks them against the interpreter for every opcode.

use crate::decode::{Op, m, n};

/// What one instruction may read and write. Bit `i` of [`Effects::reads`] and
/// [`Effects::writes`] stands for `Ri` of the visible bank.
///
/// The guarantees hold for an instruction that completes without an exception (an exception
/// writes SSR, SPC, SGR, EXPEVT and more, whatever the instruction; the caller detects it with
/// [`crate::Cpu::exceptions`]) and that is not [`Effects::strict`]:
/// - every general register the instruction may read is in `reads` (it may hold more);
/// - the registers in `writes` are exactly the ones it writes, for this raw opcode;
/// - when `fpu` is false, it neither reads nor writes `fr`, `fpul` or `fpscr`;
/// - when `exc` is false, it neither reads nor writes `ssr`, `spc`, `sgr` or `dbr`;
/// - it does not write SR other than its T, S, Q and M flags, and does not touch the other
///   register bank.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools, reason = "independent facts about one opcode")]
pub struct Effects {
    /// General registers the instruction may read (an over-approximation).
    pub reads: u16,
    /// General registers the instruction writes (exact).
    pub writes: u16,
    /// Reads or writes the FPU state (`fr`, `fpul`, `fpscr`).
    pub fpu: bool,
    /// Reads or writes `ssr`, `spc`, `sgr` or `dbr`.
    pub exc: bool,
    /// Reads or writes `mach` or `macl`.
    pub mac: bool,
    /// Reads the store queues (`PREF`).
    pub pref: bool,
    /// Not covered by the guarantees above: RTE, writes to SR, the banked-register forms,
    /// TRAPA, SLEEP and illegal opcodes. Nothing can be assumed about such an instruction.
    pub strict: bool,
    /// A delayed branch (taken or not): the step may also execute the slot at `pc + 2`.
    pub delayed: bool,
}

impl Effects {
    /// No register effects at all.
    pub const NONE: Self =
        Self { reads: 0, writes: 0, fpu: false, exc: false, mac: false, pref: false, strict: false, delayed: false };
    /// An instruction nothing is known about.
    pub const STRICT: Self = Self {
        reads: 0xFFFF,
        writes: 0,
        fpu: true,
        exc: true,
        mac: true,
        pref: true,
        strict: true,
        delayed: false,
    };

    const fn rw(reads: u16, writes: u16) -> Self {
        Self { reads, writes, ..Self::NONE }
    }

    const fn fpu(self) -> Self {
        Self { fpu: true, ..self }
    }

    const fn exc(self) -> Self {
        Self { exc: true, ..self }
    }

    const fn mac(self) -> Self {
        Self { mac: true, ..self }
    }

    const fn pref(self) -> Self {
        Self { pref: true, ..self }
    }

    const fn delayed(self) -> Self {
        Self { delayed: true, ..self }
    }
}

/// The effects of the instruction `raw`, decoded as `op` (see [`Effects`]).
#[must_use]
#[allow(
    clippy::too_many_lines,
    clippy::enum_glob_use,
    clippy::match_same_arms,
    reason = "one arm per opcode family, grouped as in `decode`; the table reads best flat"
)]
pub const fn effects(op: Op, raw: u16) -> Effects {
    use Op::*;
    let rn: u16 = 1 << n(raw);
    let rm: u16 = 1 << m(raw);
    let r0: u16 = 1;
    match op {
        // ---- data transfer ----
        MovRR | MovBLoad | MovWLoad | MovLLoad | SwapB | SwapW | MovLLoadDisp => Effects::rw(rm, rn),
        MovI | MovWPc | MovLPc | Movt => Effects::rw(0, rn),
        Mova | MovBLoadGbr | MovWLoadGbr | MovLLoadGbr => Effects::rw(0, r0),
        MovBStore | MovWStore | MovLStore | MovLStoreDisp => Effects::rw(rn | rm, 0),
        MovBPush | MovWPush | MovLPush => Effects::rw(rn | rm, rn),
        // `@Rm+,Rn`: Rn gets the loaded value; Rm is incremented unless it is Rn.
        MovBPop | MovWPop | MovLPop => Effects::rw(rm, rn | rm),
        // `R0,@(disp,Rn)` and `@(disp,Rm),R0`: the base register is bits 7..4.
        MovBStoreDisp | MovWStoreDisp => Effects::rw(r0 | rm, 0),
        MovBLoadDisp | MovWLoadDisp => Effects::rw(rm, r0),
        MovBStoreR0 | MovWStoreR0 | MovLStoreR0 => Effects::rw(r0 | rn | rm, 0),
        MovBLoadR0 | MovWLoadR0 | MovLLoadR0 => Effects::rw(r0 | rm, rn),
        MovBStoreGbr | MovWStoreGbr | MovLStoreGbr => Effects::rw(r0, 0),
        Xtrct => Effects::rw(rn | rm, rn),
        Movca => Effects::rw(r0 | rn, 0),

        // ---- arithmetic ----
        Add | Addc | Addv | Sub | Subc | Subv | Div1 => Effects::rw(rn | rm, rn),
        AddI | Dt => Effects::rw(rn, rn),
        Neg | Negc | ExtsB | ExtsW | ExtuB | ExtuW => Effects::rw(rm, rn),
        CmpEqI => Effects::rw(r0, 0),
        CmpEq | CmpHs | CmpGe | CmpHi | CmpGt | CmpStr | Div0s => Effects::rw(rn | rm, 0),
        Dmuls | Dmulu | MulL | MulsW | MuluW => Effects::rw(rn | rm, 0).mac(),
        CmpPz | CmpPl => Effects::rw(rn, 0),
        Div0u => Effects::NONE,
        MacL | MacW => Effects::rw(rn | rm, rn | rm).mac(),

        // ---- logic ----
        And | Or | Xor => Effects::rw(rn | rm, rn),
        Not => Effects::rw(rm, rn),
        AndI | OrI | XorI => Effects::rw(r0, r0),
        Tst => Effects::rw(rn | rm, 0),
        TstI | AndB | OrB | XorB | TstB => Effects::rw(r0, 0),
        Tas => Effects::rw(rn, 0),

        // ---- shifts ----
        Rotl | Rotr | Rotcl | Rotcr | Shal | Shar | Shll | Shll2 | Shll8 | Shll16 | Shlr | Shlr2
        | Shlr8 | Shlr16 => Effects::rw(rn, rn),
        Shad | Shld => Effects::rw(rn | rm, rn),

        // ---- branches ----
        Bt | Bf => Effects::NONE,
        BtS | BfS | Bra | Bsr | Rts => Effects::NONE.delayed(),
        Braf | Bsrf | Jmp | Jsr => Effects::rw(rn, 0).delayed(),

        // ---- system ----
        Clrmac => Effects::NONE.mac(),
        Clrs | Clrt | Sets | Sett | Nop | Ldtlb => Effects::NONE,
        Pref => Effects::rw(rn, 0).pref(),
        Ocbi | Ocbp | Ocbwb | LdcGbr | LdcVbr | LdsPr => Effects::rw(rn, 0),
        LdsMach | LdsMacl => Effects::rw(rn, 0).mac(),
        LdcSsr | LdcSpc | LdcDbr => Effects::rw(rn, 0).exc(),
        LdcLGbr | LdcLVbr | LdsLPr => Effects::rw(rn, rn),
        LdsLMach | LdsLMacl => Effects::rw(rn, rn).mac(),
        LdcLSsr | LdcLSpc | LdcLDbr => Effects::rw(rn, rn).exc(),
        StcSr | StcGbr | StcVbr | StsPr => Effects::rw(0, rn),
        StsMach | StsMacl => Effects::rw(0, rn).mac(),
        StcSsr | StcSpc | StcSgr | StcDbr => Effects::rw(0, rn).exc(),
        StcLSr | StcLGbr | StcLVbr | StsLPr => Effects::rw(rn, rn),
        StsLMach | StsLMacl => Effects::rw(rn, rn).mac(),
        StcLSsr | StcLSpc | StcLSgr | StcLDbr => Effects::rw(rn, rn).exc(),

        // ---- floating point ----
        LdsFpul | LdsFpscr => Effects::rw(rn, 0).fpu(),
        LdsLFpul | LdsLFpscr | StsLFpul | StsLFpscr | FmovPush => Effects::rw(rn, rn).fpu(),
        StsFpul | StsFpscr => Effects::rw(0, rn).fpu(),
        FmovLoad => Effects::rw(rm, 0).fpu(),
        FmovStore => Effects::rw(rn, 0).fpu(),
        FmovPop => Effects::rw(rm, rm).fpu(),
        FmovLoadR0 => Effects::rw(r0 | rm, 0).fpu(),
        FmovStoreR0 => Effects::rw(r0 | rn, 0).fpu(),
        Fmov | Fldi0 | Fldi1 | Flds | Fsts | Fabs | Fadd | FcmpEq | FcmpGt | Fdiv | Float | Fmac
        | Fmul | Fneg | Fsqrt | Fsub | Ftrc | Fcnvds | Fcnvsd | Fipr | Ftrv | Frchg | Fschg => {
            Effects::NONE.fpu()
        }

        // ---- not covered: banking, SR writes, exceptions, sleep ----
        Rte => Effects::STRICT.delayed(),
        Trapa | Sleep | LdcSr | LdcLSr | LdcBank | LdcLBank | StcBank | StcLBank | Illegal => Effects::STRICT,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::sr;
    use crate::decode::decode;
    use crate::testutil::TestBus;
    use crate::{Bus, Cpu};

    /// Where the instruction under test sits (P0, physical).
    const CODE: u32 = 0x0000_1000;
    /// Register values point into `[LO, LO + SPAN)`; sums of two stay below 16 MiB.
    const LO: u32 = 0x0010_0000;
    const SPAN: u32 = 0x0060_0000;

    /// xorshift64, so the samples are the same at every run.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// An address in RAM, 8-byte aligned (aligned for every access size, FMOV pairs included).
        fn ptr(&mut self) -> u32 {
            LO + ((self.next() as u32 % SPAN) & !7)
        }
    }

    /// One bus access: `(address, size, write, value)`.
    type Access = (u32, u8, bool, u32);

    /// [`TestBus`] that logs every access and keeps the old bytes of every store, to undo them.
    struct LogBus<'a> {
        bus: &'a mut TestBus,
        log: Vec<Access>,
        undo: Vec<(u32, u8)>,
    }

    impl LogBus<'_> {
        fn store(&mut self, addr: u32, size: u8, value: u32) {
            for i in 0..u32::from(size) {
                let a = (addr + i) & 0x00FF_FFFF;
                self.undo.push((a, self.bus.mem[a as usize]));
            }
            self.log.push((addr, size, true, value));
        }
        fn restore(self) -> Vec<Access> {
            for &(a, b) in self.undo.iter().rev() {
                self.bus.mem[a as usize] = b;
            }
            self.log
        }
    }

    impl Bus for LogBus<'_> {
        fn read8(&mut self, addr: u32) -> u8 {
            let v = self.bus.read8(addr);
            self.log.push((addr, 1, false, u32::from(v)));
            v
        }
        fn read16(&mut self, addr: u32) -> u16 {
            let v = self.bus.read16(addr);
            self.log.push((addr, 2, false, u32::from(v)));
            v
        }
        fn read32(&mut self, addr: u32) -> u32 {
            let v = self.bus.read32(addr);
            self.log.push((addr, 4, false, v));
            v
        }
        fn write8(&mut self, addr: u32, v: u8) {
            self.store(addr, 1, u32::from(v));
            self.bus.write8(addr, v);
        }
        fn write16(&mut self, addr: u32, v: u16) {
            self.store(addr, 2, u32::from(v));
            self.bus.write16(addr, v);
        }
        fn write32(&mut self, addr: u32, v: u32) {
            self.store(addr, 4, v);
            self.bus.write32(addr, v);
        }
        fn pending_interrupt(&mut self) -> Option<(u8, u32)> {
            None
        }
    }

    /// Run one step of `cpu` on `bus` and undo its stores. Returns the CPU after the step, its
    /// cycles and the access log, or `None` when the step raised an exception.
    fn run(cpu: &Cpu, bus: &mut TestBus) -> Option<(Cpu, u32, Vec<Access>)> {
        let mut after = cpu.clone();
        let mut log = LogBus { bus, log: Vec::new(), undo: Vec::new() };
        let raised = after.exceptions();
        let cycles = after.step(&mut log);
        let log = log.restore();
        (after.exceptions() == raised).then_some((after, cycles, log))
    }

    fn same_fpu(a: &Cpu, b: &Cpu) -> bool {
        a.fr == b.fr && a.fpul == b.fpul && a.fpscr == b.fpscr
    }

    fn same_exc(a: &Cpu, b: &Cpu) -> bool {
        (a.ssr, a.spc, a.sgr, a.dbr) == (b.ssr, b.spc, b.sgr, b.dbr)
    }

    /// Whether the instruction may write its destination with the value it already holds
    /// whatever the state: `mov rn,rn`, `and rn,rn`, `or rn,rn`, an immediate of 0, or a shift by a
    /// multiple of 32 (the amount comes from a register).
    fn may_keep(op: Op, raw: u16) -> bool {
        match op {
            Op::MovRR | Op::And | Op::Or => n(raw) == m(raw),
            Op::AddI | Op::XorI | Op::OrI => raw as u8 == 0,
            Op::Shad | Op::Shld => true,
            _ => false,
        }
    }

    /// Every opcode that is not strict, from several random states, against the interpreter.
    #[test]
    fn effects_match_the_interpreter_for_every_opcode() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut bus = TestBus::new();
        // Random memory, so that a load from a different address almost surely differs.
        for chunk in bus.mem.chunks_mut(8) {
            chunk.copy_from_slice(&rng.next().to_le_bytes());
        }
        let (mut checked, mut skipped) = (0u32, 0u32);
        // `writes` must not name a register the instruction does not write: each one must
        // change in some sample, unless the instruction can leave it as it was (see `may_keep`).
        let mut never = Vec::new();
        for raw in 0..=u16::MAX {
            let op = decode(raw);
            let e = effects(op, raw);
            if e.strict {
                continue;
            }
            bus.load_code(CODE, &[raw, 0x0009]);
            let mut changed = 0u16;
            for _ in 0..4 {
                let mut cpu = Cpu::new();
                cpu.set_sr(sr::MD | sr::BL | (rng.next() as u32 & (sr::T | sr::S | sr::Q | sr::M | sr::IMASK)));
                cpu.pc = CODE;
                for r in &mut cpu.r {
                    *r = rng.ptr();
                }
                for r in &mut cpu.r_bank {
                    *r = rng.next() as u32;
                }
                cpu.gbr = rng.ptr();
                (cpu.vbr, cpu.ssr, cpu.spc, cpu.sgr, cpu.dbr) = (rng.ptr(), rng.ptr(), rng.ptr(), rng.ptr(), rng.ptr());
                (cpu.mach, cpu.macl, cpu.pr) = (rng.next() as u32, rng.next() as u32, rng.ptr());
                cpu.fpscr = rng.next() as u32 & 0x003C_0003; // RM, DN, PR, SZ, FR; no enables
                cpu.fpul = rng.next() as u32;
                for b in &mut cpu.fr {
                    for f in b.iter_mut() {
                        *f = rng.next() as u32;
                    }
                }
                let mut other = cpu.clone();
                for i in 0..16 {
                    if e.reads & (1 << i) == 0 {
                        other.r[i] = rng.ptr();
                    }
                }
                let (Some((a, ca, la)), Some((b, cb, lb))) = (run(&cpu, &mut bus), run(&other, &mut bus)) else {
                    skipped += 1;
                    continue;
                };
                checked += 1;
                let what = format!("{raw:#06x} {op:?}");
                for i in 0..16 {
                    if e.writes & (1 << i) == 0 {
                        assert_eq!(a.r[i], cpu.r[i], "{what}: R{i} changed but is not in writes");
                    } else {
                        assert_eq!(a.r[i], b.r[i], "{what}: R{i} depends on a register not in reads");
                        if a.r[i] != cpu.r[i] {
                            changed |= 1 << i;
                        }
                    }
                }
                assert_eq!(a.r_bank, cpu.r_bank, "{what}: the other bank changed");
                let fixed = !(sr::T | sr::S | sr::Q | sr::M);
                assert_eq!(a.sr & fixed, cpu.sr & fixed, "{what}: SR beyond T, S, Q, M changed");
                assert_eq!(
                    (a.pc, a.sr, a.mach, a.macl, a.pr, a.gbr, a.vbr, ca),
                    (b.pc, b.sr, b.mach, b.macl, b.pr, b.gbr, b.vbr, cb),
                    "{what}: depends on a register not in reads"
                );
                assert!(same_fpu(&a, &b), "{what}: FPU result depends on a register not in reads");
                assert!(same_exc(&a, &b), "{what}: SSR..DBR depend on a register not in reads");
                assert_eq!(la, lb, "{what}: memory accesses depend on a register not in reads");
                if !e.fpu {
                    assert!(same_fpu(&a, &cpu), "{what}: touches the FPU state but is not fpu");
                }
                if !e.exc {
                    assert!(same_exc(&a, &cpu), "{what}: touches SSR..DBR but is not exc");
                }
                if !e.mac {
                    assert_eq!((a.mach, a.macl), (cpu.mach, cpu.macl), "{what}: touches MACH/MACL but is not mac");
                }
                // An FPU, SSR..DBR, r_bank, MAC, or SQ state that differs must not change anything else
                // when not declared.
                let mut moved = cpu.clone();
                for r in &mut moved.r_bank {
                    *r ^= 0xA5A5_5A5A;
                }
                if !e.fpu {
                    moved.fpul ^= 0x5A5A_5A5A;
                    moved.fr[0][3] ^= 0x0101_0101;
                    moved.fpscr ^= 0x0000_0001;
                }
                if !e.exc {
                    (moved.ssr, moved.spc, moved.sgr, moved.dbr) = (rng.ptr(), rng.ptr(), rng.ptr(), rng.ptr());
                }
                if !e.mac {
                    moved.mach ^= 0x1234_5678;
                    moved.macl ^= 0x8765_4321;
                }
                if !e.pref {
                    moved.sq[0][0] ^= 0x55;
                }
                if let Some((c, cc, lc)) = run(&moved, &mut bus) {
                    assert_eq!(
                        (c.r, c.pc, c.sr, c.pr, c.gbr, cc),
                        (a.r, a.pc, a.sr, a.pr, a.gbr, ca),
                        "{what}: depends on state it does not declare"
                    );
                    if e.mac {
                        assert_eq!((c.mach, c.macl), (a.mach, a.macl), "{what}: MAC depends on undeclared state");
                    }
                    assert_eq!(lc, la, "{what}: memory depends on state it does not declare");
                }
            }
            if e.writes & !changed != 0 && !may_keep(op, raw) {
                never.push((raw, op, e.writes & !changed));
            }
        }
        assert!(never.is_empty(), "registers in writes that are never written: {never:x?}");
        assert!(checked > 200_000, "too few samples checked: {checked} (skipped {skipped})");
    }

    #[test]
    fn same_state_except_lets_only_the_named_fields_differ() {
        use crate::MayDiffer;
        let base = Cpu::new();
        let all = MayDiffer { r: 0xFFFF, fpu: true, exc: true, events: true, bank: true, mac: true, sq: true };
        let cases: [(fn(&mut Cpu), MayDiffer); 8] = [
            (|c| c.r[6] = 1, MayDiffer { r: 1 << 6, ..MayDiffer::NOTHING }),
            (|c| c.fpul = 1, MayDiffer { fpu: true, ..MayDiffer::NOTHING }),
            (|c| c.fr[1][15] = 1, MayDiffer { fpu: true, ..MayDiffer::NOTHING }),
            (|c| c.spc = 1, MayDiffer { exc: true, ..MayDiffer::NOTHING }),
            (|c| c.ccn.intevt = 1, MayDiffer { events: true, ..MayDiffer::NOTHING }),
            (|c| c.r_bank[6] = 1, MayDiffer { bank: true, ..MayDiffer::NOTHING }),
            (|c| c.macl = 1, MayDiffer { mac: true, ..MayDiffer::NOTHING }),
            (|c| c.sq[1][7] = 1, MayDiffer { sq: true, ..MayDiffer::NOTHING }),
        ];
        for (change, may) in cases {
            let mut c = base.clone();
            change(&mut c);
            assert!(!c.same_architectural_state(&base));
            assert!(!c.same_state_except(&base, MayDiffer::NOTHING));
            assert!(c.same_state_except(&base, may), "{may:?}");
            let others = MayDiffer {
                r: !may.r,
                fpu: !may.fpu,
                exc: !may.exc,
                events: !may.events,
                bank: !may.bank,
                mac: !may.mac,
                sq: !may.sq,
            };
            assert!(!c.same_state_except(&base, others), "{may:?}: only its own field may differ");
        }
        for change in [|c: &mut Cpu| c.sr ^= sr::T, |c: &mut Cpu| c.pr = 1, |c: &mut Cpu| c.gbr = 1] {
            let mut c = base.clone();
            change(&mut c);
            assert!(!c.same_state_except(&base, all), "always compared");
        }
    }

    #[test]
    fn ccn_loads_and_exceptions_are_counted() {
        // mov.l @r1,r2 (r1 = INTEVT), then mov.l @r3,r2 (r3 = RAM), then an illegal opcode.
        let mut bus = TestBus::new();
        bus.load_code(CODE, &[0x6212, 0x6232, 0xFFFF]);
        let mut cpu = Cpu::new();
        cpu.pc = CODE;
        (cpu.r[1], cpu.r[3]) = (0xFF00_0028, LO);
        cpu.step(&mut bus);
        assert_eq!((cpu.ccn_reads(), cpu.exceptions()), (1, 0));
        cpu.step(&mut bus);
        assert_eq!((cpu.ccn_reads(), cpu.exceptions()), (1, 0), "a RAM load is not counted");
        cpu.step(&mut bus);
        assert_eq!((cpu.ccn_reads(), cpu.exceptions()), (1, 1));
    }

    #[test]
    fn spot_checks() {
        let e = |raw| effects(decode(raw), raw);
        // mov.l @r4+,r4: the loaded value wins; r4 is read and written.
        assert_eq!(e(0x6446), Effects::rw(1 << 4, 1 << 4));
        // mov.l @(4,gbr),r0 and mova: R0 is implicit.
        assert_eq!(e(0xC601), Effects::rw(0, 1));
        assert_eq!(e(0xC701), Effects::rw(0, 1));
        // mov.b @(1,r5),r0.
        assert_eq!(e(0x8451), Effects::rw(1 << 5, 1));
        // cmp/eq #1,r0.
        assert_eq!(e(0x8801), Effects::rw(1, 0));
        // bra: delayed, no registers.
        assert!(e(0xAFFE).delayed);
        // ldc r1,sr, rte, trapa, sleep, stc r0_bank,r1 and an illegal opcode are strict.
        for raw in [0x410E, 0x002B, 0xC301, 0x001B, 0x0182, 0xFFFF] {
            assert!(e(raw).strict, "{raw:#06x}");
        }
        // stc spc,r1 and lds r1,fpul.
        assert!(e(0x0142).exc && !e(0x0142).fpu);
        assert!(e(0x415A).fpu && !e(0x415A).exc);
    }
}
