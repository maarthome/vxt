// Rust port of gearmulator source/ronaldo/custom_chips/esp/esp_interpreter.h (the batched,
// clock-accurate interpreter) and of the interpreter branch of esp.h.
// Upstream: https://github.com/dsp56300/gearmulator (commit 39caafa2c8ff1681d312a2991a919d8f35aa91ab)
// SPDX-License-Identifier: GPL-3.0-only
//
// Batched-frame interpreter, clock accurate within a frame. The host is not serviced inside a
// frame, so the configuration is hoisted and empty slots are skipped. Upstream's native-kernel
// scheduling (runSequential) and its compile contract are not part of this port.

use crate::common::{Instr, NORMAL_DECODE_END, Op, PRAM_SIZE, PRAM_WORDS, se, shift_amount};
use crate::esp::{DintEdge, Esp, FramePlan};
use crate::runtime::{Accumulator, CoreRuntime};

/// Kind of one zero export of an output-cleared frame (see `Esp::build_inhibited_frame`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InhibitKind {
    Gram,
    Coefficient,
    Dint,
    Irq1,
    VarOffset,
    Mailbox,
    WriteLatch,
}

#[derive(Clone, Copy, Debug)]
struct InhibitEvent {
    cycle: u16,
    kind: InhibitKind,
    core: u8,
    arg: u8,
}

fn event(cycle: u32, kind: InhibitKind, core: usize, arg: u8) -> InhibitEvent {
    InhibitEvent { cycle: cycle as u16, kind, core: core as u8, arg }
}

/// What an output-cleared frame does, for the program it was built from. Valid for one clock
/// count and one program (any program write invalidates it).
#[derive(Default)]
pub struct InhibitCache {
    events: Vec<InhibitEvent>,
    pc: [u32; 2],
    clocks: Option<u32>,
}

impl InhibitCache {
    pub fn invalidate(&mut self) {
        self.clocks = None;
    }
}

/// Scalar helpers of the CMP predicate pipeline (see `finish_condition`).
fn finish_condition(core: &mut CoreRuntime, new_compare: bool) {
    // Idle pipeline: every shift below is of zeros (predicate values only exist with their ready
    // bits) and compare_pending stays false.
    if !new_compare
        && !core.compare_pending
        && (core.skipfield_pos | core.skipfield_neg | u16::from(core.predicate_ready)) == 0
    {
        return;
    }
    core.skipfield_pos >>= 1;
    core.skipfield_neg >>= 1;
    if core.predicate_ready & 1 != 0 {
        core.compare_negative = core.predicate_values & 1 != 0;
    }
    core.predicate_ready >>= 1;
    core.predicate_values >>= 1;
    if core.compare_pending {
        core.predicate_ready |= 4;
        if core.acc_a.raw_full() < 0 {
            core.predicate_values |= 4;
        }
        core.skipfield_pos |= 0x18;
        core.skipfield_neg |= 0x1e0;
    }
    core.compare_pending = new_compare;
}

/// A clock without arithmetic: the predicate and accumulator pipelines advance.
#[inline(always)]
fn idle_clock(core: &mut CoreRuntime) {
    finish_condition(core, false);
    core.last_mul30 = false;
    core.acc_a.store_pipeline();
    core.acc_b.store_pipeline();
}

#[inline(always)]
fn jump_to(core: &mut CoreRuntime, target: u16) {
    core.pcjumpto = i32::from(target);
    core.pcjumpat = core.pc as i32 + 2;
}

impl<const LG2_ERAM: u32> Esp<LG2_ERAM> {
    /// Run `clocks` DSP clocks of the current frame. A board calls this once per sample (768, or
    /// 384 on the JP boards) and then `sync`.
    pub fn run_program(&mut self, clocks: u32) {
        for core in &mut self.rt.core {
            core.acc_a.normalize_head();
            core.acc_b.normalize_head();
        }
        if self.program_dirty {
            self.refresh_program_caches();
        }
        let end = self.rt.frame_cycle.wrapping_add(clocks);
        // Frame constants: nothing below can change until the next host write, and the host only
        // writes between frames.
        if self.rt.frame_cycle == 0 {
            self.rt.frame_paused = self.configuration[2] & 0x40 != 0;
        }
        let clock = self.dsp_clock_running();
        let run0 = self.core_running(0);
        let run1 = self.core_running(1);
        let (fall, rise) = self.pulse_edges(clock);
        let skippable = clock && self.receive_input.is_none() && self.iram_inhibit == 0;
        // An inhibited core's IRAM reads zero. Host and board writes land between frames, so it is
        // cleared once here, and the core's stores go to a scratch ring for the rest of the call.
        for c in 0..2 {
            let inhibit = self.iram_inhibit & (1 << c) != 0;
            if inhibit {
                self.rt.core[c].iram.fill(0);
            }
            self.inhibited[c] = inhibit;
        }
        if self.inhibit_fast_path
            && self.iram_inhibit == 3
            && clock
            && run0
            && run1
            && self.rt.frame_cycle == 0
            && !self.has_branch[0]
            && !self.has_branch[1]
            && self.rt.core[0].pc == 0
            && self.rt.core[1].pc == 0
            && self.rt.core[0].pcjumpat < 0
            && self.rt.core[1].pcjumpat < 0
        {
            self.run_inhibited_frame(clocks);
            return;
        }

        while self.rt.frame_cycle < end {
            let cycle = self.rt.frame_cycle;
            // Cheap probe first: both running cores sit on an all-zero word.
            if skippable && cycle < NORMAL_DECODE_END {
                let pc0 = self.rt.core[0].pc as usize;
                let pc1 = self.rt.core[1].pc as usize;
                if (!run0 || self.nop_runs[0][pc0] != 0) && (!run1 || self.nop_runs[1][pc1] != 0) {
                    let k = self.empty_run(cycle, end, run0, run1, fall, rise);
                    if k != 0 {
                        self.fast_forward(0, k, run0);
                        self.fast_forward(1, k, run1);
                        if LG2_ERAM != 0 {
                            self.rt.eram.cycle += u64::from(k);
                        }
                        self.rt.frame_cycle += k;
                        // The pulse level can only change at its two boundaries.
                        if self.rt.frame_cycle == fall || self.rt.frame_cycle == rise {
                            self.publish_pulse(fall, rise);
                        }
                        continue;
                    }
                }
            }
            if clock {
                if self.receive_input.is_some() {
                    self.receive_inputs(self.rt.frame_cycle);
                }
                self.step_clock(run0, run1);
            }
            self.rt.frame_cycle += 1;
            if self.rt.frame_cycle == fall || self.rt.frame_cycle == rise {
                self.publish_pulse(fall, rise);
            }
        }
    }

    /// Starts a frame for an external engine that runs the clock loop itself (`esp-jit`). Performs
    /// the prologue of `run_program` and returns the loop's constants. Returns `None` when the frame
    /// must go through `run_program`: no DSP clock, or output-cleared cores (2005 bits 5/6), whose
    /// IRAM handling and fast path belong to `run_program`. The caller then runs `clock_once` for
    /// each cycle from the frame cycle to `end`, calling `pulse_edge` where the cycle reaches
    /// `fall` or `rise`, and `sync` after the frame.
    pub fn begin_frame(&mut self, clocks: u32) -> Option<FramePlan> {
        // The kernel's frames start from the same phase as the interpreter's.
        for core in &mut self.rt.core {
            core.acc_a.normalize_head();
            core.acc_b.normalize_head();
        }
        if self.program_dirty {
            self.refresh_program_caches();
        }
        if self.rt.frame_cycle == 0 {
            self.rt.frame_paused = self.configuration[2] & 0x40 != 0;
        }
        if !self.dsp_clock_running() || self.iram_inhibit != 0 {
            return None;
        }
        self.inhibited = [false; 2];
        let (fall, rise) = self.pulse_edges(true);
        Some(FramePlan {
            end: self.rt.frame_cycle.wrapping_add(clocks),
            run: [self.core_running(0), self.core_running(1)],
            fall,
            rise,
            receive: self.receive_input.is_some(),
            conditional_branches: self.conditional_branches,
        })
    }

    /// One DSP clock at the frame cycle, as `run_program` performs it: receive inputs, then the
    /// clock. `run` is the frame's `FramePlan::run`.
    pub fn clock_once(&mut self, run: [bool; 2]) {
        if self.receive_input.is_some() {
            self.receive_inputs(self.rt.frame_cycle);
        }
        self.step_clock(run[0], run[1]);
    }

    /// The IRQ1 pulse check `run_program` makes after a cycle: publishes the pin level when the
    /// frame cycle is one of the pulse edges.
    pub fn pulse_edge(&mut self, fall: u32, rise: u32) {
        self.publish_pulse(fall, rise);
    }

    /// Frame boundary: IRQ1 history, program counters, circular memories and DINT.
    pub fn sync(&mut self) {
        if self.dsp_clock_running() {
            let sign = if self.irq1_select_core1 { self.rt.core[1].irq1_sign } else { self.rt.core[0].irq1_sign };
            self.rt.irq1_request = sign != self.rt.irq1_history;
            self.rt.irq1_history = sign;
            if let Some(input) = self.receive_input.as_mut() {
                let value = input(0x60);
                self.rt.write_gram(se::<24>(value), 0x5f);
            }
            let advance_memory = self.configuration[1] & 0x40 == 0;
            self.rt.sync_cores(advance_memory);
            if LG2_ERAM != 0 && advance_memory {
                self.rt.eram.tick_sample();
            }
        }
        let level = if self.irq0_select_core1 { self.rt.core[1].dint_pin } else { self.rt.core[0].dint_pin };
        self.publish_dint(level | 2);
        self.rt.frame_cycle = 0;
    }

    /// Rebuild the caches that depend on the program: NOP run lengths and branch presence, and
    /// the output-cleared frame (invalidated by any program write).
    fn refresh_program_caches(&mut self) {
        for c in 0..2 {
            let mut run: u16 = 0;
            self.has_branch[c] = false;
            for pc in (0..PRAM_WORDS).rev() {
                let inn = self.instr[c * PRAM_WORDS + pc];
                run = if inn.op == Op::Nop { run + 1 } else { 0 };
                self.nop_runs[c][pc] = run;
                if pc < PRAM_SIZE && inn.is_branch() {
                    self.has_branch[c] = true;
                }
            }
        }
        self.inhibit.invalidate();
        self.program_dirty = false;
    }

    /// IRQ1 pulse window in frame cycles, low on [fall, rise): a function of the clock source and
    /// the frame length only.
    fn pulse_edges(&self, clock: bool) -> (u32, u32) {
        let frame_clocks: u64 = if clock { 768 } else { 1024 };
        let begin: u64 = if clock { 38 } else { 294 };
        let frame_cycles = u64::from(self.dint_frame_cycles);
        let fall = (begin * frame_cycles).div_ceil(frame_clocks) as u32;
        let rise = ((begin + 512) * frame_cycles).div_ceil(frame_clocks) as u32;
        (fall, rise)
    }

    fn publish_pulse(&mut self, fall: u32, rise: u32) {
        let low = self.rt.irq1_request && self.rt.frame_cycle >= fall && self.rt.frame_cycle < rise;
        let value = (self.rt.published_dint & 1) | if low { 0 } else { 2 };
        self.publish_dint(value);
    }

    fn publish_dint(&mut self, value: u8) {
        let previous = self.rt.published_dint;
        if previous == value {
            return;
        }
        self.rt.published_dint = value;
        self.dint_edges.push(DintEdge { cycle: self.rt.frame_cycle as u16, before: previous, after: value });
    }

    /// After an output-cleared frame ran without the per-clock loop: advance the frame envelope
    /// (IRQ1 pulse edges at their cycles, frame cycle).
    fn finish_batched_frame(&mut self, clocks: u32) {
        let (fall, rise) = self.pulse_edges(self.dsp_clock_running());
        for edge in [fall, rise] {
            if edge > self.rt.frame_cycle && edge <= clocks {
                self.rt.frame_cycle = edge;
                self.publish_pulse(fall, rise);
            }
        }
        self.rt.frame_cycle = clocks;
    }

    fn receive_word(&mut self, operand: u8) {
        let value = match self.receive_input.as_mut() {
            Some(input) => input(operand),
            None => return,
        };
        self.rt.write_gram(se::<24>(value), u32::from(operand));
    }

    fn receive_inputs(&mut self, cycle: u32) {
        if self.configuration[2] & 0x10 == 0 && (2..=754).contains(&cycle) && (cycle - 2).is_multiple_of(16) {
            self.receive_word(((cycle - 2) / 8) as u8);
        }
        if cycle == 10 || cycle == 26 || cycle == 42 {
            self.receive_word((0x62 + (cycle - 10) / 8) as u8);
        }
        if (378..=426).contains(&cycle) && (cycle - 378).is_multiple_of(16) {
            self.receive_word((0x68 + (cycle - 378) / 8) as u8);
        }
    }

    /// How many clocks from `cycle` both cores would spend on all-zero words with nothing else
    /// pending: no branch redirect, idle predicates, idle ERAM controller, no IRQ edge, inside
    /// normal decode and this call.
    fn empty_run(&self, cycle: u32, end: u32, run0: bool, run1: bool, fall: u32, rise: u32) -> u32 {
        if LG2_ERAM != 0 && (self.rt.eram.active() || self.rt.eram.deferred_command != 0) {
            return 0;
        }
        let mut k = end.min(NORMAL_DECODE_END) - cycle;
        if cycle < fall {
            k = k.min(fall - cycle);
        } else if cycle < rise {
            k = k.min(rise - cycle);
        }
        for (c, running) in [(0usize, run0), (1, run1)] {
            if !running {
                // A halted core only advances its PC.
                continue;
            }
            let core = &self.rt.core[c];
            if core.pc as usize >= PRAM_SIZE || !core.predicate_idle() {
                return 0;
            }
            // A core that ran off the end sits at PRAM_SIZE without clocking its pipeline: the skip
            // may bring it there, never beyond.
            k = k.min(PRAM_SIZE as u32 - core.pc);
            if core.pcjumpat >= 0 {
                if core.pcjumpat <= core.pc as i32 {
                    return 0;
                }
                k = k.min(core.pcjumpat as u32 - core.pc);
            }
            k = k.min(u32::from(self.nop_runs[c][core.pc as usize]));
        }
        k
    }

    /// Advance one core over `k` NOP clocks (see `empty_run`).
    fn fast_forward(&mut self, c: usize, k: u32, run: bool) {
        let core = &mut self.rt.core[c];
        if !run {
            core.pc = (core.pc + k).min(PRAM_SIZE as u32);
            return;
        }
        core.pc += k;
        // k NOP finish_condition() calls with idle predicates; the fields are 16 bits wide.
        if k >= 16 {
            core.skipfield_pos = 0;
            core.skipfield_neg = 0;
        } else {
            core.skipfield_pos >>= k;
            core.skipfield_neg >>= k;
        }
        core.last_mul30 = false;
        if k >= 3 {
            core.acc_a.fast_forward(k);
            core.acc_b.fast_forward(k);
        } else {
            for _ in 0..k {
                core.acc_a.store_pipeline();
                core.acc_b.store_pipeline();
            }
        }
    }

    fn step_clock(&mut self, run0: bool, run1: bool) {
        let cycle = self.rt.frame_cycle;
        let normal = cycle < NORMAL_DECODE_END;
        // The instruction each running core is about to execute, with a pending branch redirect
        // applied. Used for arbitration, coefficient publication and execution alike.
        let next0 = self.next_instr(0, run0);
        let next1 = self.next_instr(1, run1);
        let stall0 = normal && matches!((next0, next1), (Some(a), Some(b)) if a.requests_gram && b.requests_gram);
        if normal {
            // Both cores can consume a coefficient published in this cycle.
            if let Some(n) = next0.filter(|n| n.coef_write_mask & 1 != 0) {
                let value = self.acc(0, n.coef_from_b).pipeline_sat24();
                self.rt.mulcoeffs[usize::from(n.coef_index)] = value;
            }
            if let Some(n) = next1.filter(|n| n.coef_write_mask & 2 != 0) {
                let value = self.acc(1, n.coef_from_b).pipeline_sat24();
                self.rt.mulcoeffs[usize::from(n.coef_index)] = value;
            }
        }
        if LG2_ERAM != 0 {
            // The controller samples the field at core1's PC before any branch redirect.
            let pc1 = self.rt.core[1].pc as usize;
            let field = if run1 && normal && pc1 < PRAM_SIZE { self.instr[PRAM_WORDS + pc1].field } else { 0 };
            self.rt.eram.clock(field, run1 && cycle < 755, cycle != 757);
        }
        // core0, then core1: shared exports are ordered core0 then core1.
        if stall0 {
            self.stall_gram(0);
        } else {
            self.execute_core(0, run0, normal, next0);
        }
        self.execute_core(1, run1, normal, next1);
    }

    fn next_instr(&self, c: usize, run: bool) -> Option<Instr> {
        let core = &self.rt.core[c];
        if !run || core.pc as usize >= PRAM_SIZE {
            return None;
        }
        let pc = if core.pc as i32 == core.pcjumpat { core.pcjumpto as usize } else { core.pc as usize };
        Some(self.instr[c * PRAM_WORDS + pc])
    }

    fn execute_core(&mut self, c: usize, run: bool, normal: bool, next: Option<Instr>) {
        if !run {
            let core = &mut self.rt.core[c];
            if (core.pc as usize) < PRAM_SIZE {
                core.pc += 1;
            }
            return;
        }
        if normal {
            if let Some(inn) = next {
                self.step(c, inn);
            }
        } else {
            let tail_cycle = self.rt.frame_cycle - NORMAL_DECODE_END;
            let advance_memory = self.configuration[1] & 0x40 == 0;
            self.step_tail(c, tail_cycle, advance_memory);
        }
    }

    fn stall_gram(&mut self, c: usize) {
        // The instruction waits, but the delay lines keep clocking and a pending branch ages with them.
        let core = &mut self.rt.core[c];
        if core.pcjumpat > core.pc as i32 + 1 {
            core.pcjumpat -= 1;
        }
        idle_clock(core);
    }

    #[inline(always)]
    fn acc(&self, c: usize, b: bool) -> &Accumulator {
        if b { &self.rt.core[c].acc_b } else { &self.rt.core[c].acc_a }
    }

    #[inline(always)]
    fn store_iram(&mut self, c: usize, index: usize, value: i32) {
        if self.inhibited[c] {
            self.scratch[c][index] = value;
        } else {
            self.rt.core[c].iram[index] = value;
        }
    }

    fn coefficient_value(&self, index: u8, transform: u8) -> i32 {
        let rt = &self.rt;
        let mut value = rt.mulcoeffs[usize::from(if index == 7 { 5 } else { index })];
        if index == 6 {
            value = ((rt.eram.var_offset as u32) << 11 & 0x7f_ffff) as i32;
        }
        if transform == 8 {
            value = !value;
        }
        if transform == 16 {
            value = if value >= 0 { (!value) & 0x7f_ffff } else { !(value & 0x7f_ffff) };
        }
        value
    }

    /// Execute `inn`, the instruction at the (branch-resolved) PC of core `c`.
    #[inline(always)]
    fn step(&mut self, c: usize, inn: Instr) {
        {
            let core = &mut self.rt.core[c];
            if core.pc as i32 == core.pcjumpat {
                core.pc = core.pcjumpto as u32;
                core.pcjumpat = -1;
            }
            core.pc += 1;
        }
        if inn.op == Op::Nop {
            idle_clock(&mut self.rt.core[c]);
            return;
        }
        let mempos = self.rt.core[c].ring_index(u32::from(inn.mem));
        let mut mul_a = if inn.use_constant { inn.constant } else { self.rt.core[c].iram[mempos] };
        let mut mul_b = i32::from(inn.coef as u8);
        let mut set_condition = false;
        match inn.op {
            Op::Nop | Op::Mac | Op::Op54 => {}
            Op::StoreSat => {
                mul_a = self.acc(c, inn.store_b).pipeline_sat24();
                self.store_iram(c, mempos, mul_a);
            }
            Op::GramRead => mul_a = self.rt.gram[mempos],
            Op::GramStoreReplace => {
                let value = self.acc(c, inn.store_b).pipeline_sat24();
                self.rt.gram[mempos] = value;
            }
            Op::GramStoreAdd => {
                mul_a = self.acc(c, inn.store_b).pipeline_sat24();
                self.rt.gram[mempos] = mul_a;
            }
            Op::Mul30 => {
                let flags = inn.coef as u8;
                if flags & 4 != 0 {
                    mul_a = self.acc(c, inn.acc_b).pipeline_sat24();
                    if (flags & 0x1c) == 0x1c {
                        mul_a = if mul_a >= 0 { 0x7f_ffff } else { -0x80_0000 };
                    }
                    self.store_iram(c, mempos, mul_a);
                }
                let transform = flags & 0x18;
                self.rt.core[c].last_coefficient_transform = transform;
                mul_b = self.coefficient_value(flags >> 5, transform) >> 16;
            }
            Op::Special => {
                if inn.control {
                    let target = (inn.word & if self.conditional_branches { 0x3ff } else { 0xff }) as u16;
                    match inn.sub {
                        0..=2 => {
                            let v = self.acc(c, inn.acc_b).pipeline_raw_full();
                            let taken = !self.conditional_branches
                                || match inn.sub {
                                    0 => v == 0,
                                    1 => v < 0,
                                    _ => v >= 0,
                                };
                            if taken {
                                jump_to(&mut self.rt.core[c], target);
                            }
                        }
                        3 => jump_to(&mut self.rt.core[c], target),
                        4 => {
                            let negative = self.acc(c, inn.acc_b).pipeline_output_full() < 0;
                            self.rt.core[c].dint_pin = u8::from(negative);
                        }
                        5 => {
                            let negative = self.acc(c, inn.acc_b).pipeline_output_full() < 0;
                            self.rt.core[c].irq1_sign = negative;
                        }
                        6 => {
                            let last_mul_input_a = self.rt.core[c].last_mul_input_a;
                            let last_transform = self.rt.core[c].last_coefficient_transform;
                            mul_a = last_mul_input_a >> 7;
                            if self.rt.core[c].last_mul30 {
                                mul_b = (self.coefficient_value((inn.coef as u8) >> 5, last_transform) >> 9) & 0x7f;
                            }
                        }
                        7 => {
                            let v = self.acc(c, inn.acc_b).pipeline_raw_full();
                            if c == 1 {
                                self.rt.eram.var_offset = v;
                            }
                        }
                        0xa => {
                            let v = self.acc(c, inn.acc_b).pipeline_sat24();
                            self.rt.mailbox = v.to_le_bytes();
                        }
                        0xb => {
                            let v = self.acc(c, inn.acc_b).pipeline_sat24();
                            if c == 1 {
                                self.rt.eram.write_latch = v;
                            }
                        }
                        0xc..=0xf => {
                            mul_a = if c == 1 { self.rt.eram.read_latch } else { 0 };
                            let index = self.rt.core[c].ring_index(u32::from(inn.mem | 0xf0));
                            self.store_iram(c, index, mul_a);
                        }
                        _ => {}
                    }
                }
            }
            Op::StoreRaw => {
                mul_a = self.rt.core[c].acc_a.pipeline_raw24();
                self.store_iram(c, mempos, mul_a);
            }
            Op::StoreRect => {
                mul_a = self.rt.core[c].acc_a.pipeline_sat24().max(0);
                self.store_iram(c, mempos, mul_a);
            }
            Op::Cmp => set_condition = true,
            Op::Invert => mul_a = (!mul_a) & 0x7f_ffff,
            Op::StoreFoldPos => {
                mul_a = self.rt.core[c].acc_a.pipeline_sat24();
                self.store_iram(c, mempos, mul_a);
                if mul_a >= 0 {
                    mul_a = !mul_a;
                }
                mul_a &= 0x7f_ffff;
            }
            Op::StoreFoldNeg => {
                mul_a = self.rt.core[c].acc_a.pipeline_sat24();
                self.store_iram(c, mempos, mul_a);
                if mul_a < 0 {
                    mul_a = !mul_a;
                }
                mul_a &= 0x7f_ffff;
            }
        }
        let skip_bits = {
            let core = &self.rt.core[c];
            if core.compare_negative { core.skipfield_neg } else { core.skipfield_pos }
        };
        if skip_bits & 1 != 0 {
            mul_a = 0;
        }

        let product = (se::<24>(mul_a) * se::<8>(mul_b)) >> inn.shift;
        let dest = if inn.acc_b { &mut self.rt.core[c].acc_b } else { &mut self.rt.core[c].acc_a };
        if inn.replace {
            dest.set(0);
        }
        dest.add(product);

        let core = &mut self.rt.core[c];
        finish_condition(core, set_condition);
        core.last_mul_input_a = mul_a;
        core.last_mul30 = inn.op == Op::Mul30;
        core.acc_a.store_pipeline();
        core.acc_b.store_pipeline();
    }

    /// Slots 756/757 multiply raw IRAM at relative 00/FF (00/00 when frozen) into A; 758..767
    /// multiply the retained source by the five words at the last committed host address, twice
    /// each.
    fn step_tail(&mut self, c: usize, tail_cycle: u32, advance_memory: bool) {
        let pc = self.rt.core[c].pc as usize;
        if pc < PRAM_SIZE {
            let word = self.words[c][pc];
            self.rt.core[c].pc += 1;
            if tail_cycle < 2 {
                let mem = if tail_cycle == 0 || !advance_memory { 0 } else { 0xff };
                let core = &mut self.rt.core[c];
                core.last_mul_input_a = se::<24>(core.read_iram(mem));
                let product = i64::from(core.last_mul_input_a) * i64::from(se::<8>((word & 255) as i32));
                core.acc_a.add((product >> shift_amount((word >> 8) & 3)) as i32);
            } else if tail_cycle < 12 && self.host_tail_address[c] >= 0 {
                let host_tail = self.host_tail_address[c] as u32;
                let address = host_tail + (tail_cycle - 2) / 2;
                let index = if host_tail < PRAM_SIZE as u32 {
                    address.min(PRAM_SIZE as u32 - 1)
                } else {
                    address & 0x3ff
                };
                let host_word = self.words[c][index as usize];
                let core = &mut self.rt.core[c];
                let product = i64::from(core.last_mul_input_a) * i64::from(se::<8>((host_word & 255) as i32));
                core.acc_a.add((product >> shift_amount((host_word >> 8) & 3)) as i32);
            }
        }
        idle_clock(&mut self.rt.core[c]);
    }

    /// The output-cleared frame (2005 bits 5/6 = 60 on both cores, at frame start, with the
    /// program on the fast-path conditions of `run_program`). Every export is zero and IRAM reads
    /// zero, so what the frame leaves behind is its zero stores into GRAM, the coefficient
    /// registers, the mailbox, the IRQ latches and the ERAM write latch, plus the ERAM controller
    /// writing that latch. Those run clock by clock in `step_clock`'s order, GRAM stalls included;
    /// the arithmetic is skipped and the accumulators and predicates are left at zero.
    fn run_inhibited_frame(&mut self, clocks: u32) {
        if self.inhibit.clocks != Some(clocks) {
            self.build_inhibited_frame(clocks);
        }
        self.rt.frame_paused = self.configuration[2] & 0x40 != 0;
        for core in &mut self.rt.core {
            core.acc_a.acc = 0;
            core.acc_b.acc = 0;
            core.acc_a.hist = [0; 3];
            core.acc_b.hist = [0; 3];
            core.skipfield_pos = 0;
            core.skipfield_neg = 0;
            core.predicate_ready = 0;
            core.predicate_values = 0;
            core.compare_pending = false;
            core.compare_negative = false;
            core.last_mul_input_a = 0;
            core.last_mul30 = false;
        }
        // The controller clocks every cycle, reading core1's field live; an idle controller only
        // counts. The zero exports land after it in their cycle, as in step_clock.
        let events = std::mem::take(&mut self.inhibit.events);
        let field_end = clocks.min(NORMAL_DECODE_END).min(PRAM_SIZE as u32);
        let mut next_event = 0usize;
        let mut cycle = 0u32;
        while cycle < clocks {
            if LG2_ERAM != 0 {
                if !self.rt.eram.active() && self.rt.eram.deferred_command == 0 {
                    // Idle: count up to the next field or event.
                    let limit = match events.get(next_event) {
                        Some(e) => u32::from(e.cycle).min(clocks),
                        None => clocks,
                    };
                    let mut next = cycle;
                    while next < limit && (next >= field_end || self.instr[PRAM_WORDS + next as usize].field == 0) {
                        next += 1;
                    }
                    self.rt.eram.cycle += u64::from(next - cycle);
                    cycle = next;
                    if cycle >= clocks {
                        break;
                    }
                }
                let field = if cycle < field_end { self.instr[PRAM_WORDS + cycle as usize].field } else { 0 };
                self.rt.eram.clock(field, cycle < 755, cycle != 757);
            } else if let Some(e) = events.get(next_event).filter(|e| u32::from(e.cycle) > cycle) {
                cycle = u32::from(e.cycle).min(clocks);
                continue;
            }
            while let Some(e) = events.get(next_event).copied() {
                if u32::from(e.cycle) != cycle {
                    break;
                }
                self.apply_inhibit_event(e);
                next_event += 1;
            }
            cycle += 1;
        }
        self.inhibit.events = events;
        self.rt.core[0].pc = self.inhibit.pc[0];
        self.rt.core[1].pc = self.inhibit.pc[1];
        self.inhibited_frames += 1;
        self.finish_batched_frame(clocks);
    }

    /// The zero exports of an output-cleared frame of the current program, by cycle, in the order
    /// `step_clock` performs them (core0, then core1), with core0 waiting on GRAM collisions, and
    /// the PCs the frame ends on.
    fn build_inhibited_frame(&mut self, clocks: u32) {
        let mut events = std::mem::take(&mut self.inhibit.events);
        events.clear();
        let mut pc = [0u32; 2];
        for cycle in 0..clocks {
            let normal = cycle < NORMAL_DECODE_END;
            let next: [Option<Instr>; 2] = [0usize, 1].map(|c| {
                (normal && (pc[c] as usize) < PRAM_SIZE).then(|| self.instr[c * PRAM_WORDS + pc[c] as usize])
            });
            let stall0 = matches!((next[0], next[1]), (Some(a), Some(b)) if a.requests_gram && b.requests_gram);
            for (c, inn) in next.iter().enumerate() {
                if let Some(inn) = inn.filter(|n| n.coef_write_mask & (1 << c) != 0) {
                    events.push(event(cycle, InhibitKind::Coefficient, c, inn.coef_index));
                }
            }
            for c in 0..2 {
                if c == 0 && stall0 {
                    continue;
                }
                if let Some(inn) = next[c] {
                    if inn.op == Op::GramStoreReplace || inn.op == Op::GramStoreAdd {
                        events.push(event(cycle, InhibitKind::Gram, c, inn.mem));
                    } else if inn.control {
                        match inn.sub {
                            0x4 => events.push(event(cycle, InhibitKind::Dint, c, 0)),
                            0x5 => events.push(event(cycle, InhibitKind::Irq1, c, 0)),
                            0x7 if c == 1 => events.push(event(cycle, InhibitKind::VarOffset, c, 0)),
                            0xa => events.push(event(cycle, InhibitKind::Mailbox, c, 0)),
                            0xb if c == 1 => events.push(event(cycle, InhibitKind::WriteLatch, c, 0)),
                            _ => {}
                        }
                    }
                }
                if (pc[c] as usize) < PRAM_SIZE && (next[c].is_some() || !normal) {
                    pc[c] += 1;
                }
            }
        }
        self.inhibit.events = events;
        self.inhibit.pc = pc;
        self.inhibit.clocks = Some(clocks);
    }

    fn apply_inhibit_event(&mut self, e: InhibitEvent) {
        let c = usize::from(e.core);
        match e.kind {
            InhibitKind::Gram => {
                let index = self.rt.core[c].ring_index(u32::from(e.arg));
                self.rt.gram[index] = 0;
            }
            InhibitKind::Coefficient => self.rt.mulcoeffs[usize::from(e.arg)] = 0,
            InhibitKind::Dint => self.rt.core[c].dint_pin = 0,
            InhibitKind::Irq1 => self.rt.core[c].irq1_sign = false,
            InhibitKind::VarOffset => self.rt.eram.var_offset = 0,
            InhibitKind::Mailbox => self.rt.mailbox = [0; 4],
            InhibitKind::WriteLatch => self.rt.eram.write_latch = 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::Esp17;

    /// Sets both accumulators of both cores to a non-zero head with distinct history, so a
    /// normalization that rotates the line is observable.
    fn set_rings(e: &mut Esp17) {
        for core in &mut e.runtime_mut().core {
            core.acc_a.head = 1;
            core.acc_a.hist = [10, 20, 30];
            core.acc_b.head = 2;
            core.acc_b.hist = [40, 50, 60];
        }
    }

    fn assert_normalized(e: &Esp17) {
        for core in &e.runtime().core {
            assert_eq!(core.acc_a.head, 0);
            assert_eq!(core.acc_a.hist, [20, 30, 10]);
            assert_eq!(core.acc_b.head, 0);
            assert_eq!(core.acc_b.hist, [60, 40, 50]);
        }
    }

    #[test]
    fn begin_frame_normalizes_the_accumulator_rings() {
        let mut e = Esp17::new();
        e.configuration[2] |= 0x80;
        set_rings(&mut e);
        assert!(e.begin_frame(768).is_some());
        assert_normalized(&e);
    }

    #[test]
    fn begin_frame_normalizes_the_accumulator_rings_when_the_clock_is_stopped() {
        let mut e = Esp17::new();
        e.iram_inhibit = 1;
        set_rings(&mut e);
        assert!(e.begin_frame(768).is_none());
        assert_normalized(&e);
    }
}
