//! The entry stub of the hand-written backend.
//!
//! A run is one native call: `runtime::execute` calls the entry stub as its `BlockFn`. The stub
//! saves the host's callee-saved registers, sets up an aligned frame, loads the pinned
//! infrastructure from `BlockCtx` and every pinned guest register from `Cpu` (T = `sr & 1`; FR from
//! `fr[(fpscr >> 21) & 1]`), and **calls** `ctx.entry`, the run's first fragment.
//!
//! Fragments are not functions: they share the stub's frame and the fixed register assignment of
//! `regmap`, chain to each other with indirect jumps (so the return address into the stub stays
//! valid), and leave the run with `ret`. On x86-64 a fragment keeps rsp where the stub's call left it
//! (16-byte aligned, return address at `[rsp]`). On arm64 the stub stores the return point of its
//! `blr` in a frame slot, and a fragment leaves with `ldr x30, [sp, #slot]; ret`: x30 is free for
//! the emitter inside fragments (helper calls clobber it), and every `ret` still pairs with the
//! stub's call, so the return-address stack predicts it.
//!
//! After the call the stub stores every pinned guest register back (`sr = sr & !1 | T`; FR into the
//! bank `cpu.fpscr` selects), stores `ctx.cycles` / `ctx.steps`, restores the frame and returns 0,
//! which ends `execute`'s loop.

use super::arena::Arena;
use super::emit::HostEmitter;

/// The published stubs of an arena.
pub(crate) struct Stubs {
    /// The entry stub: a `BlockFn`.
    pub entry: usize,
}

impl Stubs {
    /// Assemble the stubs and publish them in `arena`.
    pub(crate) fn new(arena: &mut Arena) -> Result<Stubs, String> {
        let entry = arena.publish(&HostEmitter::entry_stub()?, 16)?;
        Ok(Stubs { entry })
    }
}

#[cfg(test)]
mod tests {
    use std::mem::offset_of;

    use sh4::cpu::{fpscr, jit_layout as cpu_off, sr};
    use sh4::{Bus, Cpu};

    use super::Stubs;
    use crate::hand::arena::Arena;
    use crate::hand::emit::{Alu, Cond, Emit, HostEmitter, Saves, Un, V, V64};
    use crate::hand::regmap::Gr;
    use crate::runtime::{self, BlockCtx, BlockFn, Link, STOP_BYTES};
    use crate::tests::{TestBus, TestHost, start_state};
    use crate::{Chain, JitHost, RunOutcome, Start};

    /// An arena with the entry stub, for running hand-built fragments through `runtime::execute`.
    struct Rig {
        arena: Arena,
        stubs: Stubs,
    }

    impl Rig {
        fn new() -> Self {
            let mut arena = Arena::new().expect("arena");
            let stubs = Stubs::new(&mut arena).expect("entry stub");
            Self { arena, stubs }
        }

        /// Assemble a fragment compiled for FR bank `bank`.
        fn build(bank: u8, body: impl FnOnce(&mut HostEmitter)) -> Vec<u8> {
            let mut e = HostEmitter::new(None);
            e.set_fr_bank(bank);
            body(&mut e);
            e.finish().expect("fragment assembles")
        }

        /// Publish `code` and run it as the first fragment of one run.
        fn run<H: JitHost>(&mut self, code: &[u8], cpu: &mut Cpu, host: &mut H, chain: Chain) -> RunOutcome {
            let fragment = self.arena.publish(code, 16).expect("publish fragment");
            let regions = host.bus().ram_regions();
            let map = runtime::ram_map(&regions);
            let write_map = runtime::write_map(&regions, host.bus().code_page_bits());
            let window = runtime::WindowMap::of(&regions, host.bus().code_page_bits());
            let mut links = vec![Link::default(); 1];
            let mut hits = vec![0u64; 1];
            let stops = vec![0u8; STOP_BYTES];
            // SAFETY: `stubs.entry` is the published entry stub, which has the `BlockFn` signature.
            let entry = unsafe { std::mem::transmute::<usize, BlockFn>(self.stubs.entry) };
            runtime::execute(
                entry,
                cpu,
                host,
                Start { cycles: 0, steps: 0 },
                chain,
                &mut links,
                &mut hits,
                &[runtime::NO_JUMP],
                &raw const map,
                &raw const *write_map,
                &window,
                stops.as_ptr(),
                false,
                fragment,
                0,
            )
        }
    }

    const FREE: Chain = Chain { cycle_limit: u64::MAX, step_limit: u64::MAX };

    fn host() -> TestHost {
        TestHost { bus: TestBus::new(), advances: Vec::new() }
    }

    /// A CPU whose every register holds a distinct pattern; the FR banks include a signalling NaN,
    /// a denormal and -0.0 in pinned and (on x86-64) memory homes of both banks.
    fn patterned_cpu(fr_bank: u8, dn: bool, t: bool) -> Cpu {
        let mut cpu = Cpu::new();
        cpu.pc = 0x0001_0000;
        // Every SR bit the run must leave alone is set, with BL and FD clear.
        cpu.set_sr(sr::MD | sr::RB | sr::S | sr::Q | sr::M | (0xA << 4) | if t { sr::T } else { 0 });
        for i in 0..16u32 {
            cpu.r[i as usize] = 0x1357_9BDF ^ i.wrapping_mul(0x0101_0101) ^ (i << 28);
        }
        for i in 0..8u32 {
            cpu.r_bank[i as usize] = 0xA5A5_0000 | i;
        }
        cpu.pr = 0x8C00_1234;
        cpu.fpul = 0x4049_0FDB;
        cpu.gbr = 0x0C00_0040;
        cpu.mach = 0x0000_0012;
        cpu.macl = 0x3456_789A;
        for b in 0..2u32 {
            for i in 0..16u32 {
                cpu.fr[b as usize][i as usize] = 0x3F80_0000 + (b * 16 + i) * 0x1235;
            }
        }
        cpu.fr[0][0] = 0x7F80_0001;
        cpu.fr[0][1] = 0x0000_0001;
        cpu.fr[0][2] = 0x8000_0000;
        cpu.fr[0][13] = 0x7F80_0001;
        cpu.fr[0][15] = 0x0000_0001;
        cpu.fr[1][0] = 0x8000_0000;
        cpu.fr[1][5] = 0x0000_0001;
        cpu.fr[1][11] = 0x7F80_0001;
        cpu.fr[1][12] = 0x8000_0000;
        cpu.fr[1][14] = 0x0000_0001;
        cpu.fpscr = (if fr_bank == 1 { fpscr::FR } else { 0 }) | if dn { fpscr::DN } else { 0 } | 1;
        cpu
    }

    fn same(cpu: &Cpu, expect: &Cpu, what: &str) {
        assert_eq!(format!("{cpu:?}"), format!("{expect:?}"), "{what}");
    }

    #[test]
    fn pinned_registers_round_trip_bit_exact() {
        let mut rig = Rig::new();
        for bank in 0..2u8 {
            for dn in [false, true] {
                for t in [false, true] {
                    let mut cpu = patterned_cpu(bank, dn, t);
                    let expect = cpu.clone();
                    let code = Rig::build(bank, Emit::leave);
                    let out = rig.run(&code, &mut cpu, &mut host(), FREE);
                    assert_eq!((out.steps, out.cycles), (0, 0));
                    same(&cpu, &expect, &format!("bank {bank} dn {dn} t {t}"));
                }
            }
        }
    }

    #[test]
    fn each_pinned_register_maps_to_its_guest_register() {
        let mut rig = Rig::new();
        for g in Gr::ALL {
            let mut cpu = patterned_cpu(0, false, false);
            let mut expect = cpu.clone();
            match g {
                Gr::R(n) => expect.r[usize::from(n)] = expect.r[usize::from(n)].wrapping_add(1),
                Gr::T => expect.sr |= sr::T,
                Gr::Pr => expect.pr += 1,
                Gr::Fpul => expect.fpul += 1,
            }
            let code = Rig::build(0, |e| {
                e.alu(Alu::Add, V::G(g), V::G(g), V::Imm(1));
                e.leave();
            });
            rig.run(&code, &mut cpu, &mut host(), FREE);
            same(&cpu, &expect, &format!("{g:?}"));
        }
        for bank in 0..2u8 {
            for n in 0..16u8 {
                let mut cpu = patterned_cpu(bank, false, false);
                let mut expect = cpu.clone();
                let fr = &mut expect.fr[usize::from(bank)][usize::from(n)];
                *fr = fr.wrapping_add(1);
                let code = Rig::build(bank, |e| {
                    e.fr_bits(V::S(0), n);
                    e.alu(Alu::Add, V::S(0), V::S(0), V::Imm(1));
                    e.set_fr_bits(n, V::S(0));
                    e.leave();
                });
                rig.run(&code, &mut cpu, &mut host(), FREE);
                same(&cpu, &expect, &format!("bank {bank} FR{n}"));
            }
        }
    }

    /// The stack pointer, read where the compiler guarantees a call-aligned stack (an `asm!` block
    /// without `nostack`). It is misaligned there only when a caller broke the ABI alignment.
    #[inline(never)]
    fn stack_pointer() -> usize {
        let sp: usize;
        // SAFETY: reads the stack pointer into a register; touches no memory.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::asm!("mov {}, rsp", out(reg) sp);
        }
        // SAFETY: reads the stack pointer into a register; touches no memory.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            std::arch::asm!("mov {}, sp", out(reg) sp);
        }
        sp
    }

    /// A host that checks the stack alignment on every call. `set_position` is reached only from
    /// a helper step that touches a device (a non-RAM address), so `synced` counts those.
    struct AlignHost {
        bus: TestBus,
        synced: u32,
        misaligned: u32,
    }

    impl AlignHost {
        fn check(&mut self) {
            if !stack_pointer().is_multiple_of(16) {
                self.misaligned += 1;
            }
        }
    }

    impl JitHost for AlignHost {
        type Bus = TestBus;
        fn bus(&mut self) -> &mut TestBus {
            self.check();
            &mut self.bus
        }
        fn set_position(&mut self, _pc: u32, _step: u64) {
            self.synced += 1;
            self.check();
        }
        fn advance(&mut self, _from: u64, _to: u64) {
            self.check();
        }
    }

    #[test]
    fn helper_sees_an_aligned_stack() {
        let mut rig = Rig::new();
        // mov.l @r1,r2 with R1 past the test bus's RAM: the helper syncs the devices.
        let program = vec![0x6212, 0x6212];
        let (mut cpu, bus) = start_state(&[(0x0001_0000, program)], &|cpu, _| cpu.r[1] = 0x0100_0000);
        let mut host = AlignHost { bus, synced: 0, misaligned: 0 };
        let code = Rig::build(0, |e| {
            e.call_helper(0x0001_0000, Saves::ALL);
            e.mov(V::S(3), V::Imm(0x5A5A_1234));
            e.call_helper(0x0001_0002, Saves::ALL);
            // On x86-64 S(3) is a frame slot, which a helper call leaves alone.
            if cfg!(target_arch = "x86_64") {
                e.mov(V::G(Gr::R(9)), V::S(3));
            }
            e.leave();
        });
        let out = rig.run(&code, &mut cpu, &mut host, FREE);
        assert_eq!(out.steps, 2);
        if cfg!(target_arch = "x86_64") {
            assert_eq!(cpu.r[9], 0x5A5A_1234, "S(3) survives a helper call on x86-64");
        }
        assert!(host.synced >= 2, "both helper steps reached the host");
        assert_eq!(host.misaligned, 0, "the helper ran on a misaligned stack");
    }

    /// Helper calls between operations that need a temporary (x30 on arm64, which the calls
    /// clobber): each call returns into the fragment, the operations after it run, and `leave`
    /// returns to the stub, which stores the state. Interpreter steps on the same start give the rest.
    #[test]
    fn helper_calls_return_into_the_fragment_and_leave_returns_to_the_stub() {
        let program = vec![
            0xE37B, // mov #0x7b,r3
            0xE0F1, // mov #-15,r0
            0xE57F, // mov #0x7f,r5
        ];
        let setup = |cpu: &mut Cpu, _: &mut TestBus| {
            let pattern = patterned_cpu(0, false, false);
            cpu.r = pattern.r;
        };
        let (mut cpu_i, mut bus_i) = start_state(&[(0x0001_0000, program.clone())], &setup);
        let mut cycles_i = 0u64;
        for _ in 0..3 {
            cycles_i += u64::from(cpu_i.step(&mut bus_i));
        }
        let r = |n| V::G(Gr::R(n));
        let mut expect = cpu_i.clone();
        expect.r[9] = expect.r[9].wrapping_add(0x0012_3457);
        expect.r[10] = expect.r[10].wrapping_sub(0x0045_6789);
        expect.r[11] ^= 0x1234_5678;
        expect.r[12] = expect.r[9] | 0x0F0F_0F0F;
        let (mut cpu, bus) = start_state(&[(0x0001_0000, program)], &setup);
        let mut host = TestHost { bus, advances: Vec::new() };
        let mut rig = Rig::new();
        let code = Rig::build(0, |e| {
            e.alu(Alu::Add, r(9), r(9), V::Imm(0x0012_3457));
            e.call_helper(0x0001_0000, Saves::ALL);
            e.alu(Alu::Sub, r(10), r(10), V::Imm(0x0045_6789));
            e.call_helper(0x0001_0002, Saves::ALL);
            e.alu(Alu::Xor, r(11), r(11), V::Imm(0x1234_5678));
            e.call_helper(0x0001_0004, Saves::ALL);
            e.alu(Alu::Or, r(12), r(9), V::Imm(0x0F0F_0F0F));
            e.leave();
        });
        let out = rig.run(&code, &mut cpu, &mut host, FREE);
        assert_eq!((out.steps, out.cycles), (3, cycles_i));
        same(&cpu, &expect, "after the helper steps");
    }

    #[test]
    fn helper_reloads_what_it_changed() {
        let program = vec![
            0xE37B, // mov #0x7b,r3
            0xE0F1, // mov #-15,r0
            0xEF40, // mov #0x40,r15
            0x4E2A, // lds r14,pr
            0x4D5A, // lds r13,fpul
            0xF56C, // fmov fr6,fr5
            0xFD6C, // fmov fr6,fr13
            0x0018, // sett
            0xFBFD, // frchg
            0xF1AC, // fmov fr10,fr1 (in the other bank)
            0xE57F, // mov #0x7f,r5
        ];
        let steps = program.len() as u32;
        let setup = |cpu: &mut Cpu, _: &mut TestBus| {
            let pattern = patterned_cpu(0, false, false);
            cpu.r = pattern.r;
            cpu.pr = pattern.pr;
            cpu.fpul = pattern.fpul;
            cpu.fr = pattern.fr;
        };
        let (mut cpu_i, mut bus_i) = start_state(&[(0x0001_0000, program.clone())], &setup);
        let mut cycles_i = 0u64;
        for _ in 0..steps {
            cycles_i += u64::from(cpu_i.step(&mut bus_i));
        }

        let (mut cpu, bus) = start_state(&[(0x0001_0000, program)], &setup);
        let mut host = TestHost { bus, advances: Vec::new() };
        let mut rig = Rig::new();
        let code = Rig::build(0, |e| {
            for i in 0..steps {
                e.call_helper(0x0001_0000 + 2 * i, Saves::ALL);
            }
            e.leave();
        });
        let out = rig.run(&code, &mut cpu, &mut host, FREE);
        assert_eq!((out.steps, out.cycles), (u64::from(steps), cycles_i));
        assert_eq!(cpu.fpscr & fpscr::FR, fpscr::FR, "FRCHG ran");
        same(&cpu, &cpu_i, "after the helper steps");
    }

    /// Operand shapes for binary operations: `(dst, a, b)`. Each register operand gets its role's
    /// value; when `a` and `b` name the same register both read `b`'s value.
    fn shapes(a: u32, b: u32) -> Vec<(V, V, V)> {
        use V::{G, Imm, S};
        let r = |n| G(Gr::R(n));
        vec![
            (r(1), r(2), r(3)),
            (r(2), r(2), r(3)),
            (r(3), r(2), r(3)),
            (r(0), r(4), r(5)),
            (r(4), r(4), r(5)),
            (r(5), r(4), r(5)),
            (r(0), r(2), r(5)),
            (r(1), r(4), r(3)),
            (r(6), r(6), r(6)),
            (r(7), r(7), r(7)),
            (S(0), S(1), S(2)),
            (S(1), S(1), S(0)),
            (S(2), S(3), S(2)),
            (S(3), S(3), S(1)),
            (S(0), r(1), S(3)),
            (r(1), r(2), Imm(b)),
            (r(4), r(4), Imm(b)),
            (r(2), r(2), Imm(b)),
            (S(3), S(3), Imm(b)),
            (S(0), Imm(a), r(3)),
            (r(5), Imm(a), r(5)),
            (r(3), Imm(a), r(3)),
            (r(1), Imm(a), Imm(b)),
        ]
    }

    const SAMPLES: [(u32, u32); 9] = [
        (0, 0),
        (1, 31),
        (0x8000_0000, 1),
        (0xFFFF_FFFF, 0x7FFF_FFFF),
        (0x1234_5678, 0x0000_1000),
        (0x00FF_00FF, 33),
        (5, 0xFFFF_FFFB),
        (0x7FFF_FFFF, 0x8000_0000),
        (0xDEAD_BEEF, 0x1234_5678),
    ];

    /// Set the guest registers `a` and `b` name to their values in `cpu`, and return the effective
    /// operand values and the moves that load scratch operands.
    fn place(cpu: &mut Cpu, a: V, b: V, av: u32, bv: u32) -> (u32, u32, Vec<(V, u32)>) {
        let mut moves = Vec::new();
        for (v, x) in [(a, av), (b, bv)] {
            match v {
                V::G(Gr::R(n)) => cpu.r[usize::from(n)] = x,
                V::S(_) => moves.push((v, x)),
                _ => {}
            }
        }
        let ea = if a == b { bv } else { av };
        (ea, bv, moves)
    }

    /// Scratch registers that none of `ops` names: each gets a witness value before the operation
    /// and is copied to R11 + n after it, so a clobbered scratch register shows in the CPU state.
    fn witnesses(ops: &[V]) -> Vec<u8> {
        (0..4u8).filter(|&n| !ops.contains(&V::S(n))).collect()
    }

    fn witness_value(n: u8) -> u32 {
        0x5A5A_0000 | u32::from(n)
    }

    fn set_witnesses(e: &mut HostEmitter, ws: &[u8]) {
        for &n in ws {
            e.mov(V::S(n), V::Imm(witness_value(n)));
        }
    }

    fn check_witnesses(e: &mut HostEmitter, ws: &[u8]) {
        for &n in ws {
            e.mov(V::G(Gr::R(11 + n)), V::S(n));
        }
    }

    fn expect_witnesses(expect: &mut Cpu, ws: &[u8]) {
        for &n in ws {
            expect.r[usize::from(11 + n)] = witness_value(n);
        }
    }

    /// Write `value` into `dst` of `expect`; a scratch result is moved to R9 by the fragment.
    fn expect_result(expect: &mut Cpu, dst: V, value: u32) {
        match dst {
            V::G(Gr::R(n)) => expect.r[usize::from(n)] = value,
            V::S(_) => expect.r[9] = value,
            _ => unreachable!(),
        }
    }

    #[test]
    fn alu_ops_match_rust_for_every_operand_shape() {
        let mut rig = Rig::new();
        for op in Alu::ALL {
            for (av, bv) in SAMPLES {
                for (dst, a, b) in shapes(av, bv) {
                    let mut cpu = patterned_cpu(0, false, false);
                    let (ea, eb, moves) = place(&mut cpu, a, b, av, bv);
                    let ws = witnesses(&[dst, a, b]);
                    let mut expect = cpu.clone();
                    expect_witnesses(&mut expect, &ws);
                    expect_result(&mut expect, dst, op.eval(ea, eb));
                    let code = Rig::build(0, |e| {
                        set_witnesses(e, &ws);
                        for (s, x) in &moves {
                            e.mov(*s, V::Imm(*x));
                        }
                        e.alu(op, dst, a, b);
                        check_witnesses(e, &ws);
                        if let V::S(_) = dst {
                            e.mov(V::G(Gr::R(9)), dst);
                        }
                        e.leave();
                    });
                    rig.run(&code, &mut cpu, &mut host(), FREE);
                    same(&cpu, &expect, &format!("{op:?} {dst:?} {a:?} {b:?} a={av:#x} b={bv:#x}"));
                }
            }
        }
    }

    #[test]
    fn compares_match_rust_for_every_operand_shape() {
        let mut rig = Rig::new();
        for c in Cond::ALL {
            for (av, bv) in SAMPLES {
                for (dst, a, b) in shapes(av, bv) {
                    let mut cpu = patterned_cpu(0, false, false);
                    let (ea, eb, moves) = place(&mut cpu, a, b, av, bv);
                    let ws = witnesses(&[dst, a, b]);
                    let mut expect = cpu.clone();
                    expect_witnesses(&mut expect, &ws);
                    let hit = c.eval(ea, eb);
                    expect_result(&mut expect, dst, u32::from(hit));
                    expect.r[10] = u32::from(hit);
                    let code = Rig::build(0, |e| {
                        set_witnesses(e, &ws);
                        for (s, x) in &moves {
                            e.mov(*s, V::Imm(*x));
                        }
                        let taken = e.label();
                        let end = e.label();
                        e.branch(c, a, b, taken);
                        e.mov(V::G(Gr::R(10)), V::Imm(0));
                        e.jump(end);
                        e.bind(taken);
                        e.mov(V::G(Gr::R(10)), V::Imm(1));
                        e.bind(end);
                        e.set_cond(c, dst, a, b);
                        check_witnesses(e, &ws);
                        if let V::S(_) = dst {
                            e.mov(V::G(Gr::R(9)), dst);
                        }
                        e.leave();
                    });
                    rig.run(&code, &mut cpu, &mut host(), FREE);
                    same(&cpu, &expect, &format!("{c:?} {dst:?} {a:?} {b:?} a={av:#x} b={bv:#x}"));
                }
            }
        }
    }

    #[test]
    fn counters_context_and_jumps() {
        let mut rig = Rig::new();
        let r = |n| V::G(Gr::R(n));
        let off = |o: usize| o as i32;
        let code = Rig::build(0, |e| {
            // R1 counts the passes through an indirect jump back to the start of this fragment.
            let body = e.label();
            e.alu(Alu::Add, r(1), r(1), V::Imm(1));
            e.branch(Cond::Uge, r(1), V::Imm(5), body);
            e.load_ctx64(V::S(3), off(offset_of!(BlockCtx, entry)));
            e.jump_to(V::S(3));
            e.bind(body);
            e.add_cycles(7);
            e.add_steps(3);
            e.add_cycles(0x0012_3456);
            // R9: cycles < cycle_limit; R10: steps == 3; R11: cycles < 0x9000_0000.
            e.load_ctx64(V::S(1), off(offset_of!(BlockCtx, cycle_limit)));
            for (dst, c, a, b) in [
                (9, Cond::Ult, e.cycles(), V64::S(1)),
                (10, Cond::Eq, e.steps(), V64::Imm(3)),
                (11, Cond::Ult, e.cycles(), V64::Imm(0x9000_0000)),
            ] {
                let taken = e.label();
                let end = e.label();
                e.branch64(c, a, b, taken);
                e.mov(r(dst), V::Imm(0));
                e.jump(end);
                e.bind(taken);
                e.mov(r(dst), V::Imm(1));
                e.bind(end);
            }
            // Context and CPU fields.
            e.store_ctx(off(offset_of!(BlockCtx, last_pc)), r(2));
            e.load_ctx(r(12), off(offset_of!(BlockCtx, last_pc)));
            e.store_cpu(off(offset_of!(sh4::Cpu, gbr)), r(3));
            e.load_cpu(r(13), off(offset_of!(sh4::Cpu, macl)));
            e.store_cpu8(off(cpu_off::IN_SLOT), V::Imm(1));
            e.load_ctx64(V::S(3), off(offset_of!(BlockCtx, cycle_limit)));
            e.store_ctx64(off(offset_of!(BlockCtx, step_limit)), V::S(3));
            e.load_ctx(r(14), off(offset_of!(BlockCtx, step_limit)));
            e.load_ctx(r(0), off(offset_of!(BlockCtx, step_limit)) + 4);
            e.leave();
        });
        for limit in [0x0012_345E, 0x0012_345D] {
            let mut cpu = patterned_cpu(0, false, false);
            cpu.r[1] = 0;
            let chain = Chain { cycle_limit: 0x1_0000_0000_0000 | limit, step_limit: u64::MAX };
            let mut expect = cpu.clone();
            let cycles = 7 + 0x0012_3456;
            expect.r[9] = u32::from(cycles < chain.cycle_limit);
            expect.r[10] = 1;
            expect.r[11] = 1;
            expect.r[12] = cpu.r[2];
            expect.gbr = cpu.r[3];
            expect.r[13] = cpu.macl;
            expect.r[14] = chain.cycle_limit as u32;
            expect.r[0] = (chain.cycle_limit >> 32) as u32;
            expect.r[1] = 5;
            expect.retired += cycles;
            let out = rig.run(&code, &mut cpu, &mut host(), chain);
            assert_eq!((out.cycles, out.steps, out.last_pc), (cycles, 3, cpu.r[2]));
            assert!(format!("{cpu:?}").contains("in_slot: true"), "IN_SLOT stored");
            let shown = format!("{cpu:?}").replace("in_slot: true", "in_slot: false");
            assert_eq!(shown, format!("{expect:?}"), "limit {limit:#x}");
        }
    }

    /// `add64` from each operand kind into each scratch register (the x86-64 `S(3)` frame slot
    /// included), with constants that do and do not encode and a carry out of the low word; and
    /// `offset` counts the bytes emitted so far.
    #[test]
    fn add64_and_offset() {
        let mut rig = Rig::new();
        let r = |n| V::G(Gr::R(n));
        let limit = offset_of!(BlockCtx, step_limit) as i32;
        let cycle_limit = offset_of!(BlockCtx, cycle_limit) as i32;
        let cases: [(u8, Option<V64>, u32); 6] = [
            (0, Some(V64::Cycles), 5),
            (1, Some(V64::Cycles), 0xFFFF_FFFF),
            (2, Some(V64::Imm(0xFFFF_FFF0)), 0x20),
            (3, Some(V64::Steps), 4097),
            (0, None, 0x0001_2345),
            (3, None, 0x8000_0000),
        ];
        let mut len = 0;
        let code = Rig::build(0, |e| {
            assert_eq!(e.offset(), 0);
            e.add_cycles(0x1234);
            e.add_steps(3);
            for (i, &(s, a, k)) in cases.iter().enumerate() {
                // `None`: from the register itself, loaded with the cycle limit.
                let a = a.unwrap_or_else(|| {
                    e.load_ctx64(V::S(s), cycle_limit);
                    V64::S(s)
                });
                e.add64(V::S(s), a, k);
                e.store_ctx64(limit, V::S(s));
                e.load_ctx(r(2 * i as u8), limit);
                e.load_ctx(r(2 * i as u8 + 1), limit + 4);
            }
            e.leave();
            len = e.offset();
        });
        assert_eq!(code.len(), len, "offset is the length of the code");
        let mut cpu = patterned_cpu(0, false, false);
        let chain = Chain { cycle_limit: 0x0000_0007_FFFF_FFF0, step_limit: u64::MAX };
        let want: [u64; 6] = [
            0x1234 + 5,
            0x1234 + 0xFFFF_FFFF,
            0x1_0000_0010,
            3 + 4097,
            chain.cycle_limit + 0x0001_2345,
            chain.cycle_limit + 0x8000_0000,
        ];
        let mut expect = cpu.clone();
        for (i, w) in want.iter().enumerate() {
            expect.r[2 * i] = *w as u32;
            expect.r[2 * i + 1] = (*w >> 32) as u32;
        }
        expect.retired += 0x1234;
        let out = rig.run(&code, &mut cpu, &mut host(), chain);
        assert_eq!((out.cycles, out.steps), (0x1234, 3));
        assert_eq!(format!("{cpu:?}"), format!("{expect:?}"));
    }

    /// The pointer operations of the chain: `load_mem` of each width (to the register that holds
    /// the base, too), `add_index64` from a register, an immediate and the x86-64 `S(3)` slot (into
    /// its own base, too), `mov64` with all four halves set, and `store_mem64`. The data is in
    /// `r_bank`, which no guest register has as its home on either architecture.
    #[test]
    fn pointer_operations() {
        let mut rig = Rig::new();
        let r = |n| V::G(Gr::R(n));
        let limit = offset_of!(BlockCtx, step_limit) as i32;
        let bank = offset_of!(Cpu, r_bank) as i32;
        let code = Rig::build(0, |e| {
            e.load_ctx64(V::S(1), crate::hand::emit::CTX_CPU);
            e.load_mem(4, V::S(0), V::S(1), bank + 4 * 3);
            e.mov(r(0), V::S(0));
            e.load_mem(1, V::S(2), V::S(1), bank + 4 * 5 + 1);
            e.mov(r(1), V::S(2));
            e.load_mem(8, V::S(0), V::S(1), bank + 4 * 6);
            e.store_ctx64(limit, V::S(0));
            e.load_ctx(r(2), limit);
            e.load_ctx(r(3), limit + 4);
            e.add_index64(V::S(0), V64::S(1), V::Imm(3), 2);
            e.load_mem(4, V::S(0), V::S(0), bank);
            e.mov(r(4), V::S(0));
            e.mov(V::S(3), V::Imm(2));
            e.add_index64(V::S(2), V64::S(1), V::S(3), 3);
            e.load_mem(4, V::S(2), V::S(2), bank);
            e.mov(r(5), V::S(2));
            e.mov(V::S(0), V::Imm(5));
            e.add_index64(V::S(2), V64::S(1), V::S(0), 1);
            e.load_mem(4, V::S(2), V::S(2), bank);
            e.mov(r(6), V::S(2));
            e.add_index64(V::S(1), V64::S(1), V::Imm(1), 4);
            e.load_mem(4, V::S(0), V::S(1), bank);
            e.mov(r(7), V::S(0));
            e.load_ctx64(V::S(1), crate::hand::emit::CTX_CPU);
            e.mov64(V::S(2), 0x1234_5678_9ABC_DEF0);
            e.store_mem64(V::S(1), bank + 8, V::S(2));
            e.leave();
        });
        let mut cpu = patterned_cpu(0, false, false);
        for (i, b) in cpu.r_bank.iter_mut().enumerate() {
            *b = 0x0102_0304u32.wrapping_mul(i as u32 + 3) ^ 0x8040_2010;
        }
        let rb = cpu.r_bank;
        let mut expect = cpu.clone();
        expect.r[0] = rb[3];
        expect.r[1] = (rb[5] >> 8) & 0xFF;
        expect.r[2] = rb[6];
        expect.r[3] = rb[7];
        expect.r[4] = rb[3];
        expect.r[5] = rb[4];
        expect.r[6] = rb[2] >> 16 | rb[3] << 16;
        expect.r[7] = rb[4];
        expect.r_bank[2] = 0x9ABC_DEF0;
        expect.r_bank[3] = 0x1234_5678;
        let chain = Chain { cycle_limit: u64::MAX, step_limit: u64::MAX };
        rig.run(&code, &mut cpu, &mut host(), chain);
        assert_eq!(format!("{cpu:?}"), format!("{expect:?}"));
    }

    /// Operand shapes for one-operand operations: `(dst, src)`, with every pairing of pinned and (on
    /// x86-64) memory homes, the scratch registers (the `S(3)` slot included) and a constant.
    fn unary_shapes(a: u32) -> Vec<(V, V)> {
        use V::{G, Imm, S};
        let r = |n| G(Gr::R(n));
        vec![
            (r(1), r(2)),
            (r(2), r(2)),
            (r(0), r(4)),
            (r(4), r(4)),
            (r(0), r(2)),
            (r(1), r(4)),
            (S(0), S(1)),
            (S(1), S(1)),
            (S(3), S(3)),
            (S(3), S(1)),
            (S(0), S(3)),
            (r(1), S(3)),
            (S(2), r(5)),
            (S(3), r(3)),
            (r(1), Imm(a)),
            (r(5), Imm(a)),
            (S(0), Imm(a)),
        ]
    }

    #[test]
    fn unary_ops_match_rust_for_every_operand_shape() {
        let mut rig = Rig::new();
        for op in Un::ALL {
            for (av, _) in SAMPLES.into_iter().chain([(0x0000_8180, 0), (0xA5C3_7F80, 0), (0x1234_00FF, 0)]) {
                for (dst, src) in unary_shapes(av) {
                    let mut cpu = patterned_cpu(0, false, false);
                    let (_, ea, moves) = place(&mut cpu, src, src, av, av);
                    let ws = witnesses(&[dst, src]);
                    let mut expect = cpu.clone();
                    expect_witnesses(&mut expect, &ws);
                    expect_result(&mut expect, dst, op.eval(ea));
                    let code = Rig::build(0, |e| {
                        set_witnesses(e, &ws);
                        for (s, x) in &moves {
                            e.mov(*s, V::Imm(*x));
                        }
                        e.un(op, dst, src);
                        check_witnesses(e, &ws);
                        if let V::S(_) = dst {
                            e.mov(V::G(Gr::R(9)), dst);
                        }
                        e.leave();
                    });
                    rig.run(&code, &mut cpu, &mut host(), FREE);
                    same(&cpu, &expect, &format!("{op:?} {dst:?} {src:?} a={av:#x}"));
                }
            }
        }
    }

    /// `mul_wide`, signed and unsigned, of pinned and (on x86-64) memory registers, the same register
    /// twice, and constants: the low word in `S(0)`, the high word in `S(1)`, every guest register
    /// unchanged.
    #[test]
    fn mul_wide_matches_rust_for_every_operand_shape() {
        use V::{G, Imm};
        let mut rig = Rig::new();
        let r = |n| G(Gr::R(n));
        for signed in [false, true] {
            for (av, bv) in SAMPLES {
                let shapes = [
                    (r(1), r(2)),
                    (r(2), r(2)),
                    (r(0), r(4)),
                    (r(4), r(4)),
                    (r(0), r(2)),
                    (r(3), Imm(bv)),
                    (Imm(av), r(5)),
                    (Imm(av), Imm(bv)),
                ];
                for (a, b) in shapes {
                    let mut cpu = patterned_cpu(0, false, false);
                    let (ea, eb, _) = place(&mut cpu, a, b, av, bv);
                    let p = if signed {
                        (i64::from(ea as i32) * i64::from(eb as i32)) as u64
                    } else {
                        u64::from(ea) * u64::from(eb)
                    };
                    let mut expect = cpu.clone();
                    expect.r[9] = p as u32;
                    expect.r[10] = (p >> 32) as u32;
                    let code = Rig::build(0, |e| {
                        e.mul_wide(signed, a, b);
                        e.mov(r(9), V::S(0));
                        e.mov(r(10), V::S(1));
                        e.leave();
                    });
                    rig.run(&code, &mut cpu, &mut host(), FREE);
                    same(&cpu, &expect, &format!("signed {signed} {a:?} {b:?} a={av:#x} b={bv:#x}"));
                }
            }
        }
    }

    /// Where [`access_case`] puts its data: plain RAM, in a page and chunk with no code.
    const DATA: u32 = 0x0020_0100;
    /// A page of the chunk at `0x0010_0000` marked as holding compiled code; the chunk's other pages
    /// are clean.
    const CODE_PAGE: u32 = 0x0010_4000;

    /// What a guest access at `addr` of `width` bytes does: `None` when it misses (outside the RAM
    /// bank, misaligned, or a store to [`CODE_PAGE`]), else the host offset into the test RAM.
    fn access_case(addr: u32, width: u8, write: bool) -> Option<usize> {
        let phys = addr & 0x1FFF_FFFF;
        let code = write && phys >> 12 == CODE_PAGE >> 12;
        let plain = addr < 0xE000_0000 && phys < 0x0100_0000;
        (plain && addr.is_multiple_of(u32::from(width)) && !code).then_some(phys as usize)
    }

    /// Guest addresses for the memory-access tests: hits in a clean chunk and its P1/P2/P3 aliases,
    /// in a clean page of a chunk with code and its aliases, and misses outside the RAM bank,
    /// misaligned (in a clean chunk, and in a clean page of a chunk with code, where a store passes
    /// the page check and only the alignment re-check catches it), in P4, and (stores only) in the
    /// code page itself, directly and through an alias.
    const ADDRS: [u32; 16] = [
        DATA,
        DATA + 6,
        DATA | 0x8000_0000,
        DATA | 0xA000_0000,
        DATA + 0x0100_0000,
        DATA + 1,
        DATA + 2,
        0xE000_0100,
        CODE_PAGE + 0x1000 + 0x40,
        (CODE_PAGE + 0x1000 + 0x40) | 0x8000_0000,
        CODE_PAGE + 0x1000 + 0x41,
        CODE_PAGE + 0x1000 + 0x42,
        (CODE_PAGE + 0x1000 + 0x43) | 0xC000_0000,
        (CODE_PAGE + 0x1000 + 0x42) | 0xA000_0000,
        CODE_PAGE + 0x40,
        (CODE_PAGE + 0x40) | 0xA000_0000,
    ];

    /// Address operand shapes: pinned and (on x86-64) memory guest registers, every scratch register
    /// and a constant. The register shapes take the address; a scratch shape is loaded first.
    fn addr_shapes(addr: u32) -> [V; 9] {
        let r = |n| V::G(Gr::R(n));
        [r(4), r(2), r(0), r(13), V::S(0), V::S(1), V::S(2), V::S(3), V::Imm(addr)]
    }

    /// `load` of every width, signed and not, from every address operand shape into every
    /// destination shape: a hit leaves the value in the destination and every other register as it
    /// was (the scratch registers the check does not use included), a miss jumps to the label with
    /// nothing changed.
    #[test]
    fn loads_check_ram_like_inline_rs_for_every_operand_shape() {
        let mut rig = Rig::new();
        let r = |n| V::G(Gr::R(n));
        for width in [1u8, 2, 4] {
            for signed in [false, true] {
                for addr in ADDRS {
                    for a in addr_shapes(addr) {
                        for dst in [r(1), r(4), r(5), r(0), V::S(0), V::S(1), V::S(3), a] {
                            if matches!(dst, V::S(2) | V::Imm(_)) {
                                continue;
                            }
                            let mut cpu = patterned_cpu(0, false, false);
                            let mut h = host();
                            for (i, b) in h.bus.mem[(DATA & 0xFF_FFFF) as usize..][..16].iter_mut().enumerate() {
                                *b = 0x81u8.wrapping_add(0x11 * i as u8);
                            }
                            if let V::G(Gr::R(n)) = a {
                                cpu.r[usize::from(n)] = addr;
                            }
                            let ws: Vec<u8> = [3u8].into_iter().filter(|&n| ![a, dst].contains(&V::S(n))).collect();
                            let mut expect = cpu.clone();
                            expect_witnesses(&mut expect, &ws);
                            match access_case(addr, width, false) {
                                Some(at) => {
                                    let bytes = &h.bus.mem[at..at + usize::from(width)];
                                    let mut v = 0u32;
                                    for (i, b) in bytes.iter().enumerate() {
                                        v |= u32::from(*b) << (8 * i);
                                    }
                                    let bits = 8 * u32::from(width);
                                    if signed && bits < 32 {
                                        v = ((v << (32 - bits)) as i32 >> (32 - bits)) as u32;
                                    }
                                    expect_result(&mut expect, dst, v);
                                }
                                None => expect.r[10] = 0xBAD,
                            }
                            let code = Rig::build(0, |e| {
                                set_witnesses(e, &ws);
                                if let V::S(_) = a {
                                    e.mov(a, V::Imm(addr));
                                }
                                let miss = e.label();
                                e.load(width, signed, dst, a, miss);
                                check_witnesses(e, &ws);
                                if let V::S(_) = dst {
                                    e.mov(r(9), dst);
                                }
                                e.leave();
                                e.bind(miss);
                                check_witnesses(e, &ws);
                                e.mov(r(10), V::Imm(0xBAD));
                                e.leave();
                            });
                            rig.run(&code, &mut cpu, &mut h, FREE);
                            same(&cpu, &expect, &format!("load{width} signed={signed} {dst:?} @{a:?} = {addr:#x}"));
                        }
                    }
                }
            }
        }
    }

    /// `store` of every width from every value shape to every address operand shape, with the code
    /// page marked: a hit writes exactly the value's low bytes and changes no register but the
    /// check's scratch registers; a miss (the code page included, though its chunk's other pages
    /// hit) jumps to the label with RAM unchanged.
    #[test]
    fn stores_check_ram_and_code_pages_like_inline_rs_for_every_operand_shape() {
        let mut rig = Rig::new();
        let r = |n| V::G(Gr::R(n));
        for width in [1u8, 2, 4] {
            for addr in ADDRS {
                for a in addr_shapes(addr) {
                    for val in [r(1), r(4), r(5), r(0), V::S(3), V::Imm(0), V::Imm(0x8899_AABB), a] {
                        if matches!(val, V::S(0..=2)) {
                            continue;
                        }
                        let mut cpu = patterned_cpu(0, false, false);
                        let mut h = host();
                        h.bus.mark_code_page(CODE_PAGE);
                        if let V::G(Gr::R(n)) = a {
                            cpu.r[usize::from(n)] = addr;
                        }
                        let value = match val {
                            _ if val == a => addr,
                            V::Imm(x) => x,
                            V::S(3) => 0xC3D4_E5F6,
                            V::G(Gr::R(n)) => cpu.r[usize::from(n)],
                            _ => unreachable!(),
                        };
                        let ws: Vec<u8> = [3u8].into_iter().filter(|&n| ![a, val].contains(&V::S(n))).collect();
                        let mut expect = cpu.clone();
                        expect_witnesses(&mut expect, &ws);
                        let mut ram = h.bus.mem.clone();
                        match access_case(addr, width, true) {
                            Some(at) => {
                                ram[at..at + usize::from(width)]
                                    .copy_from_slice(&value.to_le_bytes()[..usize::from(width)]);
                            }
                            None => expect.r[10] = 0xBAD,
                        }
                        let code = Rig::build(0, |e| {
                            set_witnesses(e, &ws);
                            if let V::S(_) = a {
                                e.mov(a, V::Imm(addr));
                            }
                            if val == V::S(3) && a != val {
                                e.mov(val, V::Imm(value));
                            }
                            let miss = e.label();
                            e.store(width, a, val, miss);
                            check_witnesses(e, &ws);
                            e.leave();
                            e.bind(miss);
                            check_witnesses(e, &ws);
                            e.mov(r(10), V::Imm(0xBAD));
                            e.leave();
                        });
                        rig.run(&code, &mut cpu, &mut h, FREE);
                        let what = format!("store{width} {val:?} @{a:?} = {addr:#x}");
                        same(&cpu, &expect, &what);
                        assert!(h.bus.mem == ram, "RAM differs after {what}");
                    }
                }
            }
        }
    }
}
