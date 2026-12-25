#![allow(deprecated, reason = "the `_imm` forms are only used at I8..I64, where `_imm`, `_imm_s` and `_imm_u` agree")]

// Lowers one frame of both ESP cores to Cranelift IR. The semantics are those of esp-dsp's clock
// loop (`Esp::step_clock` with its per-instruction `step`, `idle_clock` and the batched tail in
// `interp.rs`), transcribed to IR cycle by cycle:
//
//   prelude      branch redirects, next-instruction publication, ERAM clock, PC stores
//   core 0       stall (GRAM arbitration), or dispatch to the instruction body at its PC
//   core 1       dispatch to the instruction body at its PC
//   after        frame cycle, IRQ1 pulse edges
//
// The per-core state (PCs, branch registers, pipelines, CMP predicates, accumulators, IRQ latches) is
// kept in SSA variables for the whole frame. It is loaded from the runtime image at frame entry and
// stored back at frame exit, and around the one helper that runs the interpreter (receive inputs and
// the batched tail). IRAM, GRAM, the coefficient registers, the mailbox and the ERAM controller stay
// in memory, since the interpreter and the ERAM helper read them there.
//
// Upstream design (esp_jit_emitter.h, esp_core_program.h): a frame compiled to one native function per
// program structure, with the ERAM controller and CMP predicates lowered from a symbolic graph of
// timing contexts. This port keeps the controller as runtime state mutated by the same code as the
// interpreter (`EramRuntime::clock`, through a helper) and compiles the instruction semantics: each
// distinct program word becomes its own IR body with its operands baked in.
//
// Upstream: https://github.com/dsp56300/gearmulator (commit 39caafa2c8ff1681d312a2991a919d8f35aa91ab),
// source/ronaldo/custom_chips/esp/esp_jit_emitter.h, esp_jit.h, esp_core_program.h.
// SPDX-License-Identifier: GPL-3.0-only

use std::collections::HashMap;
use std::mem::{offset_of, size_of};

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{Block, BlockCall, Function, InstBuilder, JumpTableData, MemFlagsData, Signature, Type, Value, types};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_module::FuncId;
use esp_dsp::{Accumulator, CoreRuntime, EramRuntime, Instr, Op, Runtime};

use crate::Ctx;

/// Byte offsets of the runtime image the kernel addresses directly, for one `Runtime<L>`.
pub struct Layout {
    rt_core: i32,
    rt_gram: i32,
    rt_mulcoeffs: i32,
    rt_mailbox: i32,
    rt_frame_cycle: i32,
    eram_read_latch: i32,
    eram_write_latch: i32,
    eram_var_offset: i32,
    eram_cycle: i32,
    eram_deferred: i32,
    eram_active_cur: i32,
    eram_active_next: i32,
    core_stride: i32,
}

#[derive(Clone, Copy)]
enum AccField {
    Acc,
    Hist,
    Head,
    OutputClear,
}

impl Layout {
    pub fn new<const L: u32>() -> Self {
        let eram = offset_of!(Runtime<L>, eram) as i32;
        Self {
            rt_core: offset_of!(Runtime<L>, core) as i32,
            rt_gram: offset_of!(Runtime<L>, gram) as i32,
            rt_mulcoeffs: offset_of!(Runtime<L>, mulcoeffs) as i32,
            rt_mailbox: offset_of!(Runtime<L>, mailbox) as i32,
            rt_frame_cycle: offset_of!(Runtime<L>, frame_cycle) as i32,
            eram_read_latch: eram + offset_of!(EramRuntime<L>, read_latch) as i32,
            eram_write_latch: eram + offset_of!(EramRuntime<L>, write_latch) as i32,
            eram_var_offset: eram + offset_of!(EramRuntime<L>, var_offset) as i32,
            eram_cycle: eram + offset_of!(EramRuntime<L>, cycle) as i32,
            eram_deferred: eram + offset_of!(EramRuntime<L>, deferred_command) as i32,
            eram_active_cur: eram + offset_of!(EramRuntime<L>, active_current) as i32,
            eram_active_next: eram + offset_of!(EramRuntime<L>, active_next) as i32,
            core_stride: size_of::<CoreRuntime>() as i32,
        }
    }

    /// Offset of a `CoreRuntime` field of core `c`.
    fn core(&self, c: usize, field: usize) -> i32 {
        self.rt_core + c as i32 * self.core_stride + field as i32
    }
    fn pc(&self, c: usize) -> i32 {
        self.core(c, offset_of!(CoreRuntime, pc))
    }
    fn pcjumpat(&self, c: usize) -> i32 {
        self.core(c, offset_of!(CoreRuntime, pcjumpat))
    }
    fn pcjumpto(&self, c: usize) -> i32 {
        self.core(c, offset_of!(CoreRuntime, pcjumpto))
    }
    fn iram_pos(&self, c: usize) -> i32 {
        self.core(c, offset_of!(CoreRuntime, iram_pos))
    }
    fn iram(&self, c: usize) -> i32 {
        self.core(c, offset_of!(CoreRuntime, iram))
    }
    fn lmi(&self, c: usize) -> i32 {
        self.core(c, offset_of!(CoreRuntime, last_mul_input_a))
    }
    fn lct(&self, c: usize) -> i32 {
        self.core(c, offset_of!(CoreRuntime, last_coefficient_transform))
    }
    fn lm30(&self, c: usize) -> i32 {
        self.core(c, offset_of!(CoreRuntime, last_mul30))
    }
    fn skp(&self, c: usize) -> i32 {
        self.core(c, offset_of!(CoreRuntime, skipfield_pos))
    }
    fn skn(&self, c: usize) -> i32 {
        self.core(c, offset_of!(CoreRuntime, skipfield_neg))
    }
    fn prr(&self, c: usize) -> i32 {
        self.core(c, offset_of!(CoreRuntime, predicate_ready))
    }
    fn prv(&self, c: usize) -> i32 {
        self.core(c, offset_of!(CoreRuntime, predicate_values))
    }
    fn cpend(&self, c: usize) -> i32 {
        self.core(c, offset_of!(CoreRuntime, compare_pending))
    }
    fn cneg(&self, c: usize) -> i32 {
        self.core(c, offset_of!(CoreRuntime, compare_negative))
    }
    fn dint(&self, c: usize) -> i32 {
        self.core(c, offset_of!(CoreRuntime, dint_pin))
    }
    fn irq1(&self, c: usize) -> i32 {
        self.core(c, offset_of!(CoreRuntime, irq1_sign))
    }
    /// Offset of accumulator `x` (0 = A, 1 = B) field `field` of core `c`.
    fn acc(&self, c: usize, x: usize, field: AccField) -> i32 {
        let base = offset_of!(CoreRuntime, acc_a) + x * size_of::<Accumulator>();
        let inner = match field {
            AccField::Acc => offset_of!(Accumulator, acc),
            AccField::Hist => offset_of!(Accumulator, hist),
            AccField::Head => offset_of!(Accumulator, head),
            AccField::OutputClear => offset_of!(Accumulator, output_clear),
        };
        self.core(c, base + inner)
    }
}

/// Per-PC metadata the prelude reads (one 8-byte record per PC, both cores).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Meta {
    pub requests_gram: u8,
    pub coef_write_mask: u8,
    pub coef_from_b: u8,
    pub coef_index: u8,
    pub field: u8,
    pub pad: [u8; 3],
}

impl Meta {
    pub fn of(i: &Instr) -> Self {
        Self {
            requests_gram: u8::from(i.requests_gram),
            coef_write_mask: i.coef_write_mask,
            coef_from_b: u8::from(i.coef_from_b),
            coef_index: i.coef_index,
            field: i.field,
            pad: [0; 3],
        }
    }
}

/// Helper functions the kernel calls. The clock and pulse helpers return the runtime image pointer
/// (the chip may be re-borrowed by them); the ERAM helper touches only the ERAM controller.
pub struct Helpers {
    pub clock: FuncId,
    pub pulse: FuncId,
    pub eram: FuncId,
}

fn ld(b: &mut FunctionBuilder, ty: Type, base: Value, off: i32) -> Value {
    b.ins().load(ty, MemFlagsData::trusted(), base, off)
}

fn st(b: &mut FunctionBuilder, v: Value, base: Value, off: i32) {
    b.ins().store(MemFlagsData::trusted(), v, base, off);
}

/// Sign-extend the low 24 bits (`esp_dsp::se::<24>`).
fn se24(b: &mut FunctionBuilder, x: Value) -> Value {
    let s = b.ins().ishl_imm(x, 8);
    b.ins().sshr_imm(s, 8)
}

fn se8(b: &mut FunctionBuilder, x: Value) -> Value {
    let s = b.ins().ishl_imm(x, 24);
    b.ins().sshr_imm(s, 24)
}

fn se30(b: &mut FunctionBuilder, x: Value) -> Value {
    let s = b.ins().ishl_imm(x, 2);
    b.ins().sshr_imm(s, 2)
}

/// Saturate to the signed 24-bit range (`Accumulator::pipeline_sat24`).
fn sat24(b: &mut FunctionBuilder, x: Value) -> Value {
    let lo = b.ins().iconst(types::I32, -0x80_0000);
    let hi = b.ins().iconst(types::I32, 0x7f_ffff);
    let under = b.ins().icmp(IntCC::SignedLessThan, x, lo);
    let x1 = b.ins().select(under, lo, x);
    let over = b.ins().icmp(IntCC::SignedGreaterThan, x1, hi);
    b.ins().select(over, hi, x1)
}

/// The final fold of `coefficient_value` (transform 16) on an I32 value.
fn fold16(b: &mut FunctionBuilder, v: Value) -> Value {
    let nonneg = b.ins().icmp_imm(IntCC::SignedGreaterThanOrEqual, v, 0);
    let a0 = b.ins().bxor_imm(v, -1);
    let a = b.ins().band_imm(a0, 0x7f_ffff);
    let m = b.ins().band_imm(v, 0x7f_ffff);
    let bb = b.ins().bxor_imm(m, -1);
    b.ins().select(nonneg, a, bb)
}

#[derive(Clone, Copy)]
enum Transform {
    Const(u8),
    Dyn(Value),
}

/// One core's state, as SSA variables for the whole frame.
#[derive(Clone, Copy)]
struct CoreVars {
    pc: Variable,
    pjat: Variable,
    pjto: Variable,
    lmi: Variable,
    lct: Variable,
    lm30: Variable,
    skp: Variable,
    skn: Variable,
    prr: Variable,
    prv: Variable,
    cpend: Variable,
    cneg: Variable,
    dint: Variable,
    irq1: Variable,
    acc: [Variable; 2],
    /// Delay line of accumulator `x`: `hist[x][0]` is the output, `[1]` and `[2]` the older-to-newer
    /// values that follow it (the ring read from `head0[x] + nst` onwards).
    hist: [[Variable; 3]; 2],
    head0: [Variable; 2],
    /// Pipeline steps since the variables were loaded (both accumulators step together).
    nst: Variable,
}

impl CoreVars {
    fn declare(b: &mut FunctionBuilder) -> Self {
        let mut v = |ty: Type| b.declare_var(ty);
        Self {
            pc: v(types::I32),
            pjat: v(types::I32),
            pjto: v(types::I32),
            lmi: v(types::I32),
            lct: v(types::I8),
            lm30: v(types::I8),
            skp: v(types::I16),
            skn: v(types::I16),
            prr: v(types::I8),
            prv: v(types::I8),
            cpend: v(types::I8),
            cneg: v(types::I8),
            dint: v(types::I8),
            irq1: v(types::I8),
            acc: [v(types::I32), v(types::I32)],
            hist: [[v(types::I32), v(types::I32), v(types::I32)], [v(types::I32), v(types::I32), v(types::I32)]],
            head0: [v(types::I64), v(types::I64)],
            nst: v(types::I64),
        }
    }
}

/// Loads core `c` from the runtime image into its variables (frame entry, and after a spill).
fn fill_core(b: &mut FunctionBuilder, rt: Value, lay: &Layout, c: usize, cv: &CoreVars) {
    let v = ld(b, types::I32, rt, lay.pc(c));
    b.def_var(cv.pc, v);
    let v = ld(b, types::I32, rt, lay.pcjumpat(c));
    b.def_var(cv.pjat, v);
    let v = ld(b, types::I32, rt, lay.pcjumpto(c));
    b.def_var(cv.pjto, v);
    let v = ld(b, types::I32, rt, lay.lmi(c));
    b.def_var(cv.lmi, v);
    let v = ld(b, types::I8, rt, lay.lct(c));
    b.def_var(cv.lct, v);
    let v = ld(b, types::I8, rt, lay.lm30(c));
    b.def_var(cv.lm30, v);
    let v = ld(b, types::I16, rt, lay.skp(c));
    b.def_var(cv.skp, v);
    let v = ld(b, types::I16, rt, lay.skn(c));
    b.def_var(cv.skn, v);
    let v = ld(b, types::I8, rt, lay.prr(c));
    b.def_var(cv.prr, v);
    let v = ld(b, types::I8, rt, lay.prv(c));
    b.def_var(cv.prv, v);
    let v = ld(b, types::I8, rt, lay.cpend(c));
    b.def_var(cv.cpend, v);
    let v = ld(b, types::I8, rt, lay.cneg(c));
    b.def_var(cv.cneg, v);
    let v = ld(b, types::I8, rt, lay.dint(c));
    b.def_var(cv.dint, v);
    let v = ld(b, types::I8, rt, lay.irq1(c));
    b.def_var(cv.irq1, v);
    for x in 0..2 {
        let acc = ld(b, types::I32, rt, lay.acc(c, x, AccField::Acc));
        b.def_var(cv.acc[x], acc);
        // Ring to registers: hist[x][i] = ring[(head + i) % 3].
        let head = ld(b, types::I64, rt, lay.acc(c, x, AccField::Head));
        let m: [Value; 3] = std::array::from_fn(|j| ld(b, types::I32, rt, lay.acc(c, x, AccField::Hist) + 4 * j as i32));
        for i in 0..3 {
            let idx = b.ins().iadd_imm(head, i as i64);
            let idx = b.ins().urem_imm(idx, 3);
            let is0 = b.ins().icmp_imm(IntCC::Equal, idx, 0);
            let is1 = b.ins().icmp_imm(IntCC::Equal, idx, 1);
            let s1 = b.ins().select(is1, m[1], m[2]);
            let pick = b.ins().select(is0, m[0], s1);
            b.def_var(cv.hist[x][i], pick);
        }
        b.def_var(cv.head0[x], head);
    }
    let zero = b.ins().iconst(types::I64, 0);
    b.def_var(cv.nst, zero);
}

/// Stores core `c`'s variables into the runtime image (frame exit, and before a helper that runs the
/// interpreter). The ring is written back from the register order and the pipeline steps taken.
fn spill_core(b: &mut FunctionBuilder, rt: Value, lay: &Layout, c: usize, cv: &CoreVars) {
    let v = b.use_var(cv.pc);
    st(b, v, rt, lay.pc(c));
    let v = b.use_var(cv.pjat);
    st(b, v, rt, lay.pcjumpat(c));
    let v = b.use_var(cv.pjto);
    st(b, v, rt, lay.pcjumpto(c));
    let v = b.use_var(cv.lmi);
    st(b, v, rt, lay.lmi(c));
    let v = b.use_var(cv.lct);
    st(b, v, rt, lay.lct(c));
    let v = b.use_var(cv.lm30);
    st(b, v, rt, lay.lm30(c));
    let v = b.use_var(cv.skp);
    st(b, v, rt, lay.skp(c));
    let v = b.use_var(cv.skn);
    st(b, v, rt, lay.skn(c));
    let v = b.use_var(cv.prr);
    st(b, v, rt, lay.prr(c));
    let v = b.use_var(cv.prv);
    st(b, v, rt, lay.prv(c));
    let v = b.use_var(cv.cpend);
    st(b, v, rt, lay.cpend(c));
    let v = b.use_var(cv.cneg);
    st(b, v, rt, lay.cneg(c));
    let v = b.use_var(cv.dint);
    st(b, v, rt, lay.dint(c));
    let v = b.use_var(cv.irq1);
    st(b, v, rt, lay.irq1(c));
    let steps = b.use_var(cv.nst);
    for x in 0..2 {
        let acc = b.use_var(cv.acc[x]);
        st(b, acc, rt, lay.acc(c, x, AccField::Acc));
        let h0 = b.use_var(cv.head0[x]);
        let sum = b.ins().iadd(h0, steps);
        let head = b.ins().urem_imm(sum, 3);
        st(b, head, rt, lay.acc(c, x, AccField::Head));
        for i in 0..3 {
            let j = b.ins().iadd_imm(head, i as i64);
            let j = b.ins().urem_imm(j, 3);
            let byte = b.ins().ishl_imm(j, 2);
            let addr = b.ins().iadd(rt, byte);
            let val = b.use_var(cv.hist[x][i]);
            st(b, val, addr, lay.acc(c, x, AccField::Hist));
        }
    }
}

/// Key of an instruction body: the core and the raw program word.
type BodyKey = (usize, u32);

/// Everything the instruction bodies and the prelude need: layout, the runtime image variable, the
/// per-core variables and the frame's conditional-branch flag.
struct Gen<'a> {
    lay: &'a Layout,
    rt: Variable,
    cvs: [CoreVars; 2],
    cond: Value,
}

impl Gen<'_> {
    fn rt(&self, b: &mut FunctionBuilder) -> Value {
        b.use_var(self.rt)
    }

    /// `pipeline_output_full` (`raw == false`) or `pipeline_raw_full` (`raw == true`) of accumulator `x`.
    fn acc_out(&self, b: &mut FunctionBuilder, c: usize, x: usize, raw: bool) -> Value {
        let v = b.use_var(self.cvs[c].hist[x][0]);
        if raw {
            return v;
        }
        let rt = self.rt(b);
        let oc = ld(b, types::I8, rt, self.lay.acc(c, x, AccField::OutputClear));
        let zero = b.ins().iconst(types::I32, 0);
        let is_clear = b.ins().icmp_imm(IntCC::NotEqual, oc, 0);
        b.ins().select(is_clear, zero, v)
    }

    /// Both accumulators' `store_pipeline` (the delay line of each takes its accumulator value).
    fn store_both(&self, b: &mut FunctionBuilder, c: usize) {
        let cv = self.cvs[c];
        for x in 0..2 {
            let acc = b.use_var(cv.acc[x]);
            let x1 = b.use_var(cv.hist[x][1]);
            let x2 = b.use_var(cv.hist[x][2]);
            b.def_var(cv.hist[x][0], x1);
            b.def_var(cv.hist[x][1], x2);
            b.def_var(cv.hist[x][2], acc);
        }
        let n = b.use_var(cv.nst);
        let n1 = b.ins().iadd_imm(n, 1);
        b.def_var(cv.nst, n1);
    }

    /// `finish_condition(core, new_compare)`: the CMP predicate pipeline. Idle predicates with no
    /// new compare are unchanged (the interpreter returns early), which is the common case.
    fn finish_condition(&self, b: &mut FunctionBuilder, c: usize, new_compare: bool) {
        let cv = self.cvs[c];
        let skp0 = b.use_var(cv.skp);
        let skn0 = b.use_var(cv.skn);
        let prr0 = b.use_var(cv.prr);
        let cpend0 = b.use_var(cv.cpend);
        if !new_compare {
            let any_s = b.ins().bor(skp0, skn0);
            let any_p = b.ins().bor(prr0, cpend0);
            let any_s8 = b.ins().ireduce(types::I8, any_s);
            let busy = b.ins().bor(any_s8, any_p);
            let idle_blk = b.create_block();
            let busy_blk = b.create_block();
            let done = b.create_block();
            b.ins().brif(busy, busy_blk, &[], idle_blk, &[]);
            b.switch_to_block(idle_blk);
            b.ins().jump(done, &[]);
            b.switch_to_block(busy_blk);
            self.finish_condition_full(b, c, new_compare);
            b.ins().jump(done, &[]);
            b.switch_to_block(done);
        } else {
            self.finish_condition_full(b, c, new_compare);
        }
    }

    fn finish_condition_full(&self, b: &mut FunctionBuilder, c: usize, new_compare: bool) {
        let cv = self.cvs[c];
        let skp = b.use_var(cv.skp);
        let skn = b.use_var(cv.skn);
        let prr = b.use_var(cv.prr);
        let prv = b.use_var(cv.prv);
        let cpend = b.use_var(cv.cpend);
        let cneg = b.use_var(cv.cneg);

        let skp2 = b.ins().ushr_imm(skp, 1);
        let skn2 = b.ins().ushr_imm(skn, 1);
        // compare_negative follows the predicate that leaves the ready window.
        let rdy = b.ins().band_imm(prr, 1);
        let rdy_set = b.ins().icmp_imm(IntCC::NotEqual, rdy, 0);
        let val1 = b.ins().band_imm(prv, 1);
        let cneg2 = b.ins().select(rdy_set, val1, cneg);
        let prr2 = b.ins().ushr_imm(prr, 1);
        let prv2 = b.ins().ushr_imm(prv, 1);
        // A pending compare enters the window.
        let pending = b.ins().icmp_imm(IntCC::NotEqual, cpend, 0);
        let prr_p = b.ins().bor_imm(prr2, 4);
        let prr3 = b.ins().select(pending, prr_p, prr2);
        let acc_a = b.use_var(cv.acc[0]);
        let neg = b.ins().icmp_imm(IntCC::SignedLessThan, acc_a, 0);
        let set_val = b.ins().band(pending, neg);
        let prv_p = b.ins().bor_imm(prv2, 4);
        let prv3 = b.ins().select(set_val, prv_p, prv2);
        let skp_p = b.ins().bor_imm(skp2, 0x18);
        let skp3 = b.ins().select(pending, skp_p, skp2);
        let skn_p = b.ins().bor_imm(skn2, 0x1e0);
        let skn3 = b.ins().select(pending, skn_p, skn2);

        b.def_var(cv.skp, skp3);
        b.def_var(cv.skn, skn3);
        b.def_var(cv.prr, prr3);
        b.def_var(cv.prv, prv3);
        b.def_var(cv.cneg, cneg2);
        let new_pending = b.ins().iconst(types::I8, i64::from(new_compare));
        b.def_var(cv.cpend, new_pending);
    }

    /// `idle_clock`: predicates advance, `last_mul30` clears, both delay lines step.
    fn idle_clock(&self, b: &mut FunctionBuilder, c: usize) {
        self.finish_condition(b, c, false);
        let zero = b.ins().iconst(types::I8, 0);
        b.def_var(self.cvs[c].lm30, zero);
        self.store_both(b, c);
    }

    /// `coefficient_value(index, transform)`: the register or the variable offset, then the transform.
    fn coef_value(&self, b: &mut FunctionBuilder, index: u8, transform: Transform) -> Value {
        let rt = self.rt(b);
        let mut v = match index {
            6 => {
                let vo = ld(b, types::I32, rt, self.lay.eram_var_offset);
                let sh = b.ins().ishl_imm(vo, 11);
                b.ins().band_imm(sh, 0x7f_ffff)
            }
            7 => ld(b, types::I32, rt, self.lay.rt_mulcoeffs + 5 * 4),
            k => ld(b, types::I32, rt, self.lay.rt_mulcoeffs + i32::from(k) * 4),
        };
        match transform {
            Transform::Const(t) => {
                if t == 8 {
                    v = b.ins().bxor_imm(v, -1);
                }
                if t == 16 {
                    v = fold16(b, v);
                }
            }
            Transform::Dyn(t) => {
                let is8 = b.ins().icmp_imm(IntCC::Equal, t, 8);
                let inv = b.ins().bxor_imm(v, -1);
                v = b.ins().select(is8, inv, v);
                let is16 = b.ins().icmp_imm(IntCC::Equal, t, 16);
                let folded = fold16(b, v);
                v = b.ins().select(is16, folded, v);
            }
        }
        v
    }

    /// Address of IRAM slot `pos + k` of core `c`, and the offset to add to it.
    fn iram_addr(&self, b: &mut FunctionBuilder, c: usize, k: u32) -> (Value, i32) {
        let rt = self.rt(b);
        let pos = ld(b, types::I32, rt, self.lay.iram_pos(c));
        let pos64 = b.ins().uextend(types::I64, pos);
        let slot = b.ins().iadd_imm(pos64, i64::from(k));
        let byte = b.ins().ishl_imm(slot, 2);
        (b.ins().iadd(rt, byte), self.lay.iram(c))
    }

    /// Address of GRAM slot `pos + k` (GRAM follows the ring position of the core, as in the interpreter).
    fn gram_addr(&self, b: &mut FunctionBuilder, c: usize, k: u32) -> (Value, i32) {
        let rt = self.rt(b);
        let pos = ld(b, types::I32, rt, self.lay.iram_pos(c));
        let pos64 = b.ins().uextend(types::I64, pos);
        let slot = b.ins().iadd_imm(pos64, i64::from(k));
        let byte = b.ins().ishl_imm(slot, 2);
        (b.ins().iadd(rt, byte), self.lay.rt_gram)
    }

    fn store_iram(&self, b: &mut FunctionBuilder, c: usize, k: u32, v: Value) {
        let (addr, off) = self.iram_addr(b, c, k);
        st(b, v, addr, off);
    }

    fn load_iram(&self, b: &mut FunctionBuilder, c: usize, k: u32) -> Value {
        let (addr, off) = self.iram_addr(b, c, k);
        ld(b, types::I32, addr, off)
    }

    /// `jump_to` after the PC increment: a redirect to `target`, taken at `pc + 2`, when `taken`.
    fn jump_to(&self, b: &mut FunctionBuilder, c: usize, pc_after: Value, target: Value, taken: Value) {
        let cv = self.cvs[c];
        let old_to = b.use_var(cv.pjto);
        let new_to = b.ins().select(taken, target, old_to);
        b.def_var(cv.pjto, new_to);
        let at = b.ins().iadd_imm(pc_after, 2);
        let old_at = b.use_var(cv.pjat);
        let new_at = b.ins().select(taken, at, old_at);
        b.def_var(cv.pjat, new_at);
    }

    /// One executed instruction of core `c`: `Esp::step` after the PC has been brought to the
    /// executing slot. The operand semantics of `ins` are baked in.
    fn step(&self, b: &mut FunctionBuilder, c: usize, ins: &Instr) {
        let cv = self.cvs[c];
        let mem = u32::from(ins.mem);
        let pc = b.use_var(cv.pc);
        let pc_after = b.ins().iadd_imm(pc, 1);
        b.def_var(cv.pc, pc_after);

        if ins.op == Op::Nop {
            self.idle_clock(b, c);
            return;
        }

        // Operand 1: the constant, or the IRAM slot.
        let mut mul_a = if ins.use_constant {
            b.ins().iconst(types::I32, i64::from(ins.constant))
        } else {
            self.load_iram(b, c, mem)
        };
        // Multiplier: the baked coefficient byte (sign-extended), or a computed value.
        let mut mul_b: Option<Value> = None;
        let coef_const = i64::from(ins.coef);
        let mut set_condition = false;
        let store_b = usize::from(ins.store_b);
        let acc_b = usize::from(ins.acc_b);
        let word = ins.word;

        match ins.op {
            Op::Nop | Op::Mac | Op::Op54 => {}
            Op::StoreSat => {
                let v = self.acc_out(b, c, store_b, false);
                mul_a = sat24(b, v);
                self.store_iram(b, c, mem, mul_a);
            }
            Op::GramRead => {
                let (addr, off) = self.gram_addr(b, c, mem);
                mul_a = ld(b, types::I32, addr, off);
            }
            Op::GramStoreReplace => {
                let v = self.acc_out(b, c, store_b, false);
                let v = sat24(b, v);
                let (addr, off) = self.gram_addr(b, c, mem);
                st(b, v, addr, off);
            }
            Op::GramStoreAdd => {
                let v = self.acc_out(b, c, store_b, false);
                mul_a = sat24(b, v);
                let (addr, off) = self.gram_addr(b, c, mem);
                st(b, mul_a, addr, off);
            }
            Op::Mul30 => {
                let flags = ins.coef as u8;
                if flags & 4 != 0 {
                    let v = self.acc_out(b, c, acc_b, false);
                    mul_a = sat24(b, v);
                    if flags & 0x1c == 0x1c {
                        let nonneg = b.ins().icmp_imm(IntCC::SignedGreaterThanOrEqual, mul_a, 0);
                        let hi = b.ins().iconst(types::I32, 0x7f_ffff);
                        let lo = b.ins().iconst(types::I32, -0x80_0000);
                        mul_a = b.ins().select(nonneg, hi, lo);
                    }
                    self.store_iram(b, c, mem, mul_a);
                }
                let transform = flags & 0x18;
                let t = b.ins().iconst(types::I8, i64::from(transform));
                b.def_var(cv.lct, t);
                let v = self.coef_value(b, flags >> 5, Transform::Const(transform));
                mul_b = Some(b.ins().sshr_imm(v, 16));
            }
            Op::Special if ins.control => {
                let t1 = b.ins().iconst(types::I32, i64::from(word & 0x3ff));
                let t0 = b.ins().iconst(types::I32, i64::from(word & 0xff));
                let target = b.ins().select(self.cond, t1, t0);
                match ins.sub {
                    0..=2 => {
                        let v = self.acc_out(b, c, acc_b, true);
                        let is_zero = b.ins().icmp_imm(IntCC::Equal, v, 0);
                        let is_neg = b.ins().icmp_imm(IntCC::SignedLessThan, v, 0);
                        let is_nonneg = b.ins().icmp_imm(IntCC::SignedGreaterThanOrEqual, v, 0);
                        let pred = match ins.sub {
                            0 => is_zero,
                            1 => is_neg,
                            _ => is_nonneg,
                        };
                        let uncond = b.ins().icmp_imm(IntCC::Equal, self.cond, 0);
                        let taken = b.ins().bor(uncond, pred);
                        self.jump_to(b, c, pc_after, target, taken);
                    }
                    3 => {
                        let taken = b.ins().iconst(types::I8, 1);
                        self.jump_to(b, c, pc_after, target, taken);
                    }
                    4 => {
                        let v = self.acc_out(b, c, acc_b, false);
                        let neg = b.ins().icmp_imm(IntCC::SignedLessThan, v, 0);
                        b.def_var(cv.dint, neg);
                    }
                    5 => {
                        let v = self.acc_out(b, c, acc_b, false);
                        let neg = b.ins().icmp_imm(IntCC::SignedLessThan, v, 0);
                        b.def_var(cv.irq1, neg);
                    }
                    6 => {
                        let lmi = b.use_var(cv.lmi);
                        mul_a = b.ins().sshr_imm(lmi, 7);
                        let lm30 = b.use_var(cv.lm30);
                        let lct = b.use_var(cv.lct);
                        let v = self.coef_value(b, (ins.coef as u8) >> 5, Transform::Dyn(lct));
                        let v = b.ins().sshr_imm(v, 9);
                        let v = b.ins().band_imm(v, 0x7f);
                        let plain = b.ins().iconst(types::I32, coef_const);
                        let pick = b.ins().icmp_imm(IntCC::NotEqual, lm30, 0);
                        mul_b = Some(b.ins().select(pick, v, plain));
                    }
                    7 => {
                        if c == 1 {
                            let v = self.acc_out(b, c, acc_b, true);
                            let rt = self.rt(b);
                            st(b, v, rt, self.lay.eram_var_offset);
                        }
                    }
                    0xa => {
                        let v = self.acc_out(b, c, acc_b, false);
                        let v = sat24(b, v);
                        let rt = self.rt(b);
                        st(b, v, rt, self.lay.rt_mailbox);
                    }
                    0xb => {
                        if c == 1 {
                            let v = self.acc_out(b, c, acc_b, false);
                            let v = sat24(b, v);
                            let rt = self.rt(b);
                            st(b, v, rt, self.lay.eram_write_latch);
                        }
                    }
                    0xc..=0xf => {
                        mul_a = if c == 1 {
                            let rt = self.rt(b);
                            ld(b, types::I32, rt, self.lay.eram_read_latch)
                        } else {
                            b.ins().iconst(types::I32, 0)
                        };
                        self.store_iram(b, c, mem | 0xf0, mul_a);
                    }
                    _ => {}
                }
            }
            Op::Special => {}
            Op::StoreRaw => {
                let v = self.acc_out(b, c, 0, false);
                mul_a = se24(b, v);
                self.store_iram(b, c, mem, mul_a);
            }
            Op::StoreRect => {
                let v = self.acc_out(b, c, 0, false);
                let v = sat24(b, v);
                let neg = b.ins().icmp_imm(IntCC::SignedLessThan, v, 0);
                let zero = b.ins().iconst(types::I32, 0);
                mul_a = b.ins().select(neg, zero, v);
                self.store_iram(b, c, mem, mul_a);
            }
            Op::Cmp => set_condition = true,
            Op::Invert => {
                let n = b.ins().bxor_imm(mul_a, -1);
                mul_a = b.ins().band_imm(n, 0x7f_ffff);
            }
            Op::StoreFoldPos => {
                let v = self.acc_out(b, c, 0, false);
                mul_a = sat24(b, v);
                self.store_iram(b, c, mem, mul_a);
                let nonneg = b.ins().icmp_imm(IntCC::SignedGreaterThanOrEqual, mul_a, 0);
                let n = b.ins().bxor_imm(mul_a, -1);
                let f = b.ins().select(nonneg, n, mul_a);
                mul_a = b.ins().band_imm(f, 0x7f_ffff);
            }
            Op::StoreFoldNeg => {
                let v = self.acc_out(b, c, 0, false);
                mul_a = sat24(b, v);
                self.store_iram(b, c, mem, mul_a);
                let neg = b.ins().icmp_imm(IntCC::SignedLessThan, mul_a, 0);
                let n = b.ins().bxor_imm(mul_a, -1);
                let f = b.ins().select(neg, n, mul_a);
                mul_a = b.ins().band_imm(f, 0x7f_ffff);
            }
        }

        // A set skip bit (CMP predicate window) zeroes the operand.
        let skn = b.use_var(cv.skn);
        let skp = b.use_var(cv.skp);
        let cneg = b.use_var(cv.cneg);
        let neg_sel = b.ins().icmp_imm(IntCC::NotEqual, cneg, 0);
        let skip_word = b.ins().select(neg_sel, skn, skp);
        let skip_bit = b.ins().band_imm(skip_word, 1);
        let skip = b.ins().icmp_imm(IntCC::NotEqual, skip_bit, 0);
        let zero = b.ins().iconst(types::I32, 0);
        mul_a = b.ins().select(skip, zero, mul_a);

        // product = (sext24(mul_a) * sext8(mul_b)) >> shift, accumulated into A or B.
        let a24 = se24(b, mul_a);
        let product = match mul_b {
            Some(v) => {
                let v8 = se8(b, v);
                b.ins().imul(a24, v8)
            }
            None => b.ins().imul_imm(a24, coef_const),
        };
        let product = b.ins().sshr_imm(product, i64::from(ins.shift));
        let base = if ins.replace {
            b.ins().iconst(types::I32, 0)
        } else {
            b.use_var(cv.acc[acc_b])
        };
        let sum = b.ins().iadd(base, product);
        let sum = se30(b, sum);
        b.def_var(cv.acc[acc_b], sum);

        self.finish_condition(b, c, set_condition);
        b.def_var(cv.lmi, mul_a);
        let is_mul30 = b.ins().iconst(types::I8, i64::from(ins.op == Op::Mul30));
        b.def_var(cv.lm30, is_mul30);
        self.store_both(b, c);
    }
}

/// Generates the kernel function for the program `instrs` (both cores, decoded) into `module`.
/// Returns the function id, the number of instruction bodies and the machine-code size in bytes.
#[allow(clippy::too_many_lines, reason = "one block per stage of the clock loop; kept in one place for review")]
pub fn build<const L: u32>(
    module: &mut cranelift_jit::JITModule,
    helpers: &Helpers,
    entry_sig: &Signature,
    instrs: &[[Instr; 1024]; 2],
) -> Result<(FuncId, usize, usize), String> {
    use cranelift_module::{Linkage, Module};
    let lay = Layout::new::<L>();
    let frontend = module.target_config();

    let mut func = Function::with_name_signature(Default::default(), entry_sig.clone());
    let mut fb_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut func, &mut fb_ctx);

    let clock_ref = module.declare_func_in_func(helpers.clock, b.func);
    let pulse_ref = module.declare_func_in_func(helpers.pulse, b.func);
    let eram_ref = module.declare_func_in_func(helpers.eram, b.func);

    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let ctx = b.block_params(entry)[0];

    // The context block (see `Ctx`).
    let esp = ld(&mut b, types::I64, ctx, offset_of!(Ctx, esp) as i32);
    let rt0 = ld(&mut b, types::I64, ctx, offset_of!(Ctx, rt) as i32);
    let meta0 = ld(&mut b, types::I64, ctx, offset_of!(Ctx, meta) as i32);
    let meta1 = ld(&mut b, types::I64, ctx, offset_of!(Ctx, meta) as i32 + 8);
    let dummy = ld(&mut b, types::I64, ctx, offset_of!(Ctx, dummy) as i32);
    let start = ld(&mut b, types::I32, ctx, offset_of!(Ctx, start) as i32);
    let end = ld(&mut b, types::I32, ctx, offset_of!(Ctx, end) as i32);
    let fall = ld(&mut b, types::I32, ctx, offset_of!(Ctx, fall) as i32);
    let rise = ld(&mut b, types::I32, ctx, offset_of!(Ctx, rise) as i32);
    let run0 = ld(&mut b, types::I8, ctx, offset_of!(Ctx, run) as i32);
    let run1 = ld(&mut b, types::I8, ctx, offset_of!(Ctx, run) as i32 + 1);
    let receive = ld(&mut b, types::I8, ctx, offset_of!(Ctx, receive) as i32);
    let cond = ld(&mut b, types::I8, ctx, offset_of!(Ctx, cond) as i32);

    let v_cyc: Variable = b.declare_var(types::I32);
    let v_rt: Variable = b.declare_var(types::I64);
    let cvs = [CoreVars::declare(&mut b), CoreVars::declare(&mut b)];
    fill_core(&mut b, rt0, &lay, 0, &cvs[0]);
    fill_core(&mut b, rt0, &lay, 1, &cvs[1]);
    b.def_var(v_cyc, start);
    b.def_var(v_rt, rt0);
    let g = Gen { lay: &lay, rt: v_rt, cvs, cond };

    let head = b.create_block();
    let check = b.create_block();
    let delegate = b.create_block();
    let native = b.create_block();
    let after = b.create_block();
    let pulse_blk = b.create_block();
    let exit = b.create_block();
    let advance = b.create_block();

    b.ins().jump(head, &[]);

    // head: while cyc < end
    b.switch_to_block(head);
    let cyc = b.use_var(v_cyc);
    let more = b.ins().icmp(IntCC::UnsignedLessThan, cyc, end);
    b.ins().brif(more, check, &[], exit, &[]);

    // check: receive inputs and the batched tail are the interpreter's clock.
    b.switch_to_block(check);
    let cyc = b.use_var(v_cyc);
    let tail = b.ins().icmp_imm(IntCC::UnsignedGreaterThanOrEqual, cyc, 756);
    let recv = b.ins().icmp_imm(IntCC::NotEqual, receive, 0);
    let delegated = b.ins().bor(tail, recv);
    b.ins().brif(delegated, delegate, &[], native, &[]);

    // delegate: spill, the interpreter's clock, fill.
    b.switch_to_block(delegate);
    let rt = b.use_var(v_rt);
    let cyc = b.use_var(v_cyc);
    st(&mut b, cyc, rt, lay.rt_frame_cycle);
    spill_core(&mut b, rt, &lay, 0, &cvs[0]);
    spill_core(&mut b, rt, &lay, 1, &cvs[1]);
    let run0_32 = b.ins().uextend(types::I32, run0);
    let run1_32 = b.ins().uextend(types::I32, run1);
    let call = b.ins().call(clock_ref, &[esp, run0_32, run1_32]);
    let new_rt = b.inst_results(call)[0];
    b.def_var(v_rt, new_rt);
    fill_core(&mut b, new_rt, &lay, 0, &cvs[0]);
    fill_core(&mut b, new_rt, &lay, 1, &cvs[1]);
    b.ins().jump(after, &[]);

    // native: one cycle of both cores (`step_clock` with normal = true).
    b.switch_to_block(native);
    let raw = [b.use_var(cvs[0].pc), b.use_var(cvs[1].pc)];
    let pj = [b.use_var(cvs[0].pjat), b.use_var(cvs[1].pjat)];
    let pt = [b.use_var(cvs[0].pjto), b.use_var(cvs[1].pjto)];
    let run = [run0, run1];
    let mut n = [Value::from_u32(0); 2];
    let mut eff = [Value::from_u32(0); 2];
    for c in 0..2 {
        let in_range = b.ins().icmp_imm(IntCC::UnsignedLessThan, raw[c], 768);
        let running = b.ins().icmp_imm(IntCC::NotEqual, run[c], 0);
        n[c] = b.ins().band(running, in_range);
        let hit = b.ins().icmp(IntCC::Equal, raw[c], pj[c]);
        let redir = b.ins().band(n[c], hit);
        eff[c] = b.ins().select(redir, pt[c], raw[c]);
    }
    // The next instruction of each core (its metadata row; row 0 when the core does not execute).
    let mut next_meta = [Value::from_u32(0); 2];
    for c in 0..2 {
        let zero = b.ins().iconst(types::I32, 0);
        let idx = b.ins().select(n[c], eff[c], zero);
        let i64_idx = b.ins().uextend(types::I64, idx);
        let scaled = b.ins().ishl_imm(i64_idx, 3);
        next_meta[c] = b.ins().iadd(if c == 0 { meta0 } else { meta1 }, scaled);
    }
    // Stall: both cores want GRAM this cycle, core 0 waits.
    let req0 = ld(&mut b, types::I8, next_meta[0], 0);
    let req1 = ld(&mut b, types::I8, next_meta[1], 0);
    let r0 = b.ins().icmp_imm(IntCC::NotEqual, req0, 0);
    let r1 = b.ins().icmp_imm(IntCC::NotEqual, req1, 0);
    let both = b.ins().band(n[0], n[1]);
    let both_r = b.ins().band(r0, r1);
    let stall0 = b.ins().band(both, both_r);

    // Coefficient publication, core 0 then core 1 (ownership by mask bit). Most cycles publish nothing.
    let mut pub_flags = [Value::from_u32(0); 2];
    for c in 0..2 {
        let mask = ld(&mut b, types::I8, next_meta[c], 1);
        let bit = b.ins().band_imm(mask, 1 << c);
        let owns = b.ins().icmp_imm(IntCC::NotEqual, bit, 0);
        pub_flags[c] = b.ins().band(n[c], owns);
    }
    let any_pub = b.ins().bor(pub_flags[0], pub_flags[1]);
    let pub_blk = b.create_block();
    let pub_done = b.create_block();
    b.ins().brif(any_pub, pub_blk, &[], pub_done, &[]);
    b.switch_to_block(pub_blk);
    let rt_p = b.use_var(v_rt);
    for c in 0..2 {
        let from_b = ld(&mut b, types::I8, next_meta[c], 2);
        let cidx = ld(&mut b, types::I8, next_meta[c], 3);
        let va = g.acc_out(&mut b, c, 0, false);
        let va = sat24(&mut b, va);
        let vb = g.acc_out(&mut b, c, 1, false);
        let vb = sat24(&mut b, vb);
        let pick_b = b.ins().icmp_imm(IntCC::NotEqual, from_b, 0);
        let v = b.ins().select(pick_b, vb, va);
        let ci = b.ins().uextend(types::I64, cidx);
        let ci4 = b.ins().ishl_imm(ci, 2);
        let mul_base = b.ins().iadd_imm(rt_p, i64::from(lay.rt_mulcoeffs));
        let real = b.ins().iadd(mul_base, ci4);
        let addr = b.ins().select(pub_flags[c], real, dummy);
        st(&mut b, v, addr, 0);
    }
    b.ins().jump(pub_done, &[]);
    b.switch_to_block(pub_done);

    // ERAM controller: core 1's field at its raw PC (before any redirect), then its clock.
    if L != 0 {
        let rt = b.use_var(v_rt);
        let cyc = b.use_var(v_cyc);
        let raw1_ok = b.ins().icmp_imm(IntCC::UnsignedLessThan, raw[1], 768);
        let run1_set = b.ins().icmp_imm(IntCC::NotEqual, run1, 0);
        let ok = b.ins().band(raw1_ok, run1_set);
        let zero = b.ins().iconst(types::I32, 0);
        let fidx = b.ins().select(ok, raw[1], zero);
        let fi = b.ins().uextend(types::I64, fidx);
        let fscaled = b.ins().ishl_imm(fi, 3);
        let fmeta = b.ins().iadd(meta1, fscaled);
        let fld = ld(&mut b, types::I8, fmeta, 4);
        let zero8 = b.ins().iconst(types::I8, 0);
        let field = b.ins().select(ok, fld, zero8);
        let field32 = b.ins().uextend(types::I32, field);
        let before_755 = b.ins().icmp_imm(IntCC::UnsignedLessThan, cyc, 755);
        let accept_run = b.ins().band(run1_set, before_755);
        let accept32 = b.ins().uextend(types::I32, accept_run);

        let ac = ld(&mut b, types::I8, rt, lay.eram_active_cur);
        let an = ld(&mut b, types::I8, rt, lay.eram_active_next);
        let dc = ld(&mut b, types::I8, rt, lay.eram_deferred);
        let fz = b.ins().icmp_imm(IntCC::Equal, field, 0);
        let ia = b.ins().bor(ac, an);
        let ia_z = b.ins().icmp_imm(IntCC::Equal, ia, 0);
        let dz = b.ins().icmp_imm(IntCC::Equal, dc, 0);
        let idle1 = b.ins().band(fz, ia_z);
        let idle = b.ins().band(idle1, dz);
        let idle_blk = b.create_block();
        let tick_blk = b.create_block();
        let eram_join = b.create_block();
        b.ins().brif(idle, idle_blk, &[], tick_blk, &[]);
        b.switch_to_block(idle_blk);
        let cyc64 = ld(&mut b, types::I64, rt, lay.eram_cycle);
        let cyc64 = b.ins().iadd_imm(cyc64, 1);
        st(&mut b, cyc64, rt, lay.eram_cycle);
        b.ins().jump(eram_join, &[]);
        b.switch_to_block(tick_blk);
        b.ins().call(eram_ref, &[rt, field32, accept32]);
        b.ins().jump(eram_join, &[]);
        b.switch_to_block(eram_join);
    }

    // Next PCs. A redirect applies when the core executes (not halted, not stalled); a halted core
    // below 768 steps; a stalled core0 counts its pending branch down (pcjumpat > pc + 1).
    for c in 0..2 {
        let cv = g.cvs[c];
        let stall_c = if c == 0 { stall0 } else { b.ins().iconst(types::I8, 0) };
        let hit = b.ins().icmp(IntCC::Equal, raw[c], pj[c]);
        let not_stall = b.ins().icmp_imm(IntCC::Equal, stall_c, 0);
        let exec = b.ins().band(n[c], not_stall);
        let redir = b.ins().band(exec, hit);
        let neg1 = b.ins().iconst(types::I32, -1);
        let pj_base = b.ins().select(redir, neg1, pj[c]);
        let raw1 = b.ins().iadd_imm(raw[c], 1);
        let gt = b.ins().icmp(IntCC::SignedGreaterThan, pj[c], raw1);
        let dec_c = b.ins().band(stall_c, gt);
        let pj_m1 = b.ins().iadd_imm(pj[c], -1);
        let pj_new = b.ins().select(dec_c, pj_m1, pj_base);
        b.def_var(cv.pjat, pj_new);
        let inc_halt = b.ins().icmp_imm(IntCC::UnsignedLessThan, raw[c], 768);
        let not_run = b.ins().icmp_imm(IntCC::Equal, run[c], 0);
        let halt_inc = b.ins().band(not_run, inc_halt);
        let pc_inc = b.ins().select(halt_inc, raw1, raw[c]);
        let pc_new = b.ins().select(redir, pt[c], pc_inc);
        b.def_var(cv.pc, pc_new);
    }

    // Core 0: stall, or dispatch. Core 1: dispatch.
    let c0_stall_blk = b.create_block();
    let c0_chk = b.create_block();
    let c0_disp = b.create_block();
    let c1_chk = b.create_block();
    let c1_disp = b.create_block();
    let native_done = b.create_block();
    b.ins().brif(stall0, c0_stall_blk, &[], c0_chk, &[]);
    b.switch_to_block(c0_stall_blk);
    g.idle_clock(&mut b, 0);
    b.ins().jump(c1_chk, &[]);
    b.switch_to_block(c0_chk);
    b.ins().brif(n[0], c0_disp, &[], c1_chk, &[]);
    b.switch_to_block(c1_chk);
    b.ins().brif(n[1], c1_disp, &[], native_done, &[]);

    // Instruction bodies, keyed by (core, word). Every body steps, then joins.
    let mut bodies: HashMap<BodyKey, Block> = HashMap::new();
    let mut pending: Vec<(Block, usize, Instr)> = Vec::new();
    let mut core_table: [Vec<Block>; 2] = [Vec::with_capacity(1024), Vec::with_capacity(1024)];
    let mut nop_block = [Block::from_u32(0); 2];
    for (c, slot) in nop_block.iter_mut().enumerate() {
        *slot = b.create_block();
        pending.push((*slot, c, Instr::decode(0)));
    }
    for c in 0..2 {
        for pc in 0..1024 {
            let ins = instrs[c][pc];
            if ins.op == Op::Nop {
                core_table[c].push(nop_block[c]);
                continue;
            }
            let key = (c, ins.word);
            let blk = if let Some(blk) = bodies.get(&key) {
                *blk
            } else {
                let blk = b.create_block();
                bodies.insert(key, blk);
                pending.push((blk, c, ins));
                blk
            };
            core_table[c].push(blk);
        }
    }
    let body_count = pending.len();

    // Dispatch: one br_table per core over its 1024 PCs.
    for c in 0..2 {
        b.switch_to_block(if c == 0 { c0_disp } else { c1_disp });
        let pc_now = b.use_var(g.cvs[c].pc);
        let default = b.func.dfg.block_call(nop_block[c], &[]);
        let calls: Vec<BlockCall> = core_table[c].iter().map(|blk| b.func.dfg.block_call(*blk, &[])).collect();
        let jt = b.create_jump_table(JumpTableData::new(default, &calls));
        b.ins().br_table(pc_now, jt);
    }
    for (blk, c, ins) in pending {
        b.switch_to_block(blk);
        if ins.op == Op::Nop {
            // An all-zero word: the PC advance and the idle clock.
            let cv = g.cvs[c];
            let pc = b.use_var(cv.pc);
            let pc1 = b.ins().iadd_imm(pc, 1);
            b.def_var(cv.pc, pc1);
            g.idle_clock(&mut b, c);
        } else {
            g.step(&mut b, c, &ins);
        }
        let join = if c == 0 { c1_chk } else { native_done };
        b.ins().jump(join, &[]);
    }

    // native_done: the native cycle is over.
    b.switch_to_block(native_done);
    b.ins().jump(after, &[]);

    // after: advance the frame cycle, pulse edges.
    b.switch_to_block(after);
    let cyc = b.use_var(v_cyc);
    let next = b.ins().iadd_imm(cyc, 1);
    b.def_var(v_cyc, next);
    let is_fall = b.ins().icmp(IntCC::Equal, next, fall);
    let is_rise = b.ins().icmp(IntCC::Equal, next, rise);
    let edge = b.ins().bor(is_fall, is_rise);
    b.ins().brif(edge, pulse_blk, &[], advance, &[]);

    b.switch_to_block(pulse_blk);
    let rt = b.use_var(v_rt);
    let next = b.use_var(v_cyc);
    st(&mut b, next, rt, lay.rt_frame_cycle);
    let call = b.ins().call(pulse_ref, &[esp, fall, rise]);
    let new_rt = b.inst_results(call)[0];
    b.def_var(v_rt, new_rt);
    b.ins().jump(advance, &[]);

    b.switch_to_block(advance);
    b.ins().jump(head, &[]);

    // exit: spill the core state, the frame cycle is the end of the frame.
    b.switch_to_block(exit);
    let rt = b.use_var(v_rt);
    let cyc = b.use_var(v_cyc);
    st(&mut b, cyc, rt, lay.rt_frame_cycle);
    spill_core(&mut b, rt, &lay, 0, &cvs[0]);
    spill_core(&mut b, rt, &lay, 1, &cvs[1]);
    b.ins().return_(&[]);

    b.seal_all_blocks();
    b.finalize(frontend);

    let id = module
        .declare_function(ENTRY_SYMBOL, Linkage::Export, entry_sig)
        .map_err(|e| e.to_string())?;
    let mut context = module.make_context();
    context.func = func;
    module.define_function(id, &mut context).map_err(|e| format!("{e:?}"))?;
    let code_size = context.compiled_code().map_or(0, |c| c.code_info().total_size as usize);
    module.clear_context(&mut context);
    Ok((id, body_count, code_size))
}

/// Symbol of the compiled frame function.
pub const ENTRY_SYMBOL: &str = "esp_jit_frame";
