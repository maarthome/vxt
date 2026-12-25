//! Region formation: the guest blocks one compiled function is built from.
//!
//! A region starts at a hot block `(pc, key)` and follows the static successors of its units
//! breadth first:
//!
//! * the taken side of a BT or BF in the middle of a unit (a side exit),
//! * the end of a unit: both sides of BT, BF, BT/S and BF/S, the target of BRA and BSR, the
//!   fall-through of a unit that ended on a length or page limit,
//! * the return point of every call (BSR, JSR, BSRF) in a unit. An RTS in the region returns to one
//!   of these, so each one is a unit, and an RTS compares its target against them at run time.
//!
//! Each successor is a unit keyed by `(pc, key)`: a PC reached under two keys is two units. A
//! successor that does not fit the bounds ([`MAX_REGION_UNITS`], [`MAX_REGION_STEPS`]) or that
//! discovers no steps is left out; its edge then takes the normal exit. A region of fewer than
//! two units is not formed (a block already covers it).
//!
//! The successors are only a plan. The code generator resolves each edge against the units that
//! exist and compares the CPU's PC at run time, so an edge that is missing or wrong can only be
//! taken into the exit path, never into a wrong block.

use std::collections::HashMap;

use sh4::Bus;
use sh4::decode::{Op, decode, m, n, s8imm, u8imm};

use crate::Key;
use crate::codegen::{key_after, key_after_slot, may_chain_after, may_continue_after};
use crate::discover::{StepInfo, discover_with_stops};
use crate::inline::branch_target;
use crate::runtime::Window;

/// Most units in one region.
pub const MAX_REGION_UNITS: usize = 64;
/// Most steps in one region, over all its units.
pub const MAX_REGION_STEPS: usize = 1024;

/// One block of a region: its steps and the keys they run under.
#[derive(Clone, Debug)]
pub struct Unit {
    /// PC of the first step.
    pub pc: u32,
    /// Key the unit is entered under.
    pub key: Key,
    /// The steps, in order.
    pub steps: Vec<StepInfo>,
    /// The key each step runs under (`keys[i]` is the key of `steps[i]`).
    pub keys: Vec<Key>,
    /// The key after the last step: the key of every successor the unit's end can reach, except the
    /// taken side of BT/S and BF/S (see `end_taken`).
    pub end: Key,
    /// The key of the taken side of a BT/S or BF/S that ends the unit, whose slot may toggle it; equal
    /// to `end` for every other last step.
    pub end_taken: Key,
    /// Same-page literal-pool constants `((addr, width) -> value)` for `MovLPc`/`MovWPc` in this
    /// unit (empty for single-unit blocks so code-cache keys stay pure). Safe because the code
    /// page is marked in `code_bits` and any write to it invalidates the region.
    pub pool: HashMap<(u32, u8), u32>,
    /// Statically resolved target of a trailing `JSR @Rn` or `JMP @Rn` loaded from `pool`, if any.
    pub static_call_target: Option<u32>,
}

impl Unit {
    fn new(pc: u32, key: Key, steps: Vec<StepInfo>) -> Self {
        let mut keys = Vec::with_capacity(steps.len());
        let mut cur = key;
        for step in &steps {
            keys.push(cur);
            cur = key_after(*step, cur);
        }
        // The slot of a conditional branch runs on the taken side only (the other side executes it
        // as the next step).
        let (mut end, mut end_taken) = (cur, cur);
        if let (Some(&last), Some(&key)) = (steps.last(), keys.last())
            && last.delayed
        {
            end_taken = key_after_slot(last, key);
            if !matches!(decode(last.raw), Op::BtS | Op::BfS) {
                end = end_taken;
            }
        }
        Self { pc, key, steps, keys, end, end_taken, pool: HashMap::new(), static_call_target: None }
    }

    fn with_pool<B: Bus>(pc: u32, key: Key, steps: Vec<StepInfo>, bus: &mut B) -> Self {
        let mut unit = Self::new(pc, key, steps);
        for step in &unit.steps {
            let page = step.pc & !0xFFF;
            match decode(step.raw) {
                Op::MovLPc => {
                    let a = (step.pc & !3).wrapping_add(4).wrapping_add(u8imm(step.raw) * 4);
                    let phys = a & 0x1FFF_FFFF;
                    if (a & !0xFFF) == page && bus.is_plain_memory(phys, false) {
                        unit.pool.insert((a, 4), bus.read32(phys));
                    }
                }
                Op::MovWPc => {
                    let a = step.pc.wrapping_add(4).wrapping_add(u8imm(step.raw) * 2);
                    let phys = a & 0x1FFF_FFFF;
                    if (a & !0xFFF) == page && bus.is_plain_memory(phys, false) {
                        let raw16 = bus.read16(phys);
                        unit.pool.insert((a, 2), i32::from(raw16.cast_signed()).cast_unsigned());
                    }
                }
                _ => {}
            }
        }
        // Track constant registers through the unit to statically resolve `mov.l @(disp,pc),rN; jsr/jmp @rN`.
        let mut const_r: [Option<u32>; 16] = [None; 16];
        let last_idx = unit.steps.len().saturating_sub(1);
        for (i, step) in unit.steps.iter().enumerate() {
            let op = decode(step.raw);
            if i == last_idx && matches!(op, Op::Jsr | Op::Jmp) && may_chain_after(*step) {
                unit.static_call_target = const_r[n(step.raw)].filter(|&t| t & 1 == 0);
            }
            match op {
                Op::MovLPc => {
                    let a = (step.pc & !3).wrapping_add(4).wrapping_add(u8imm(step.raw) * 4);
                    const_r[n(step.raw)] = unit.pool.get(&(a, 4)).copied();
                }
                Op::MovWPc => {
                    let a = step.pc.wrapping_add(4).wrapping_add(u8imm(step.raw) * 2);
                    const_r[n(step.raw)] = unit.pool.get(&(a, 2)).copied();
                }
                Op::MovI => const_r[n(step.raw)] = Some(s8imm(step.raw)),
                Op::MovRR => const_r[n(step.raw)] = const_r[m(step.raw)],
                Op::AddI => const_r[n(step.raw)] = const_r[n(step.raw)].map(|v| v.wrapping_add(s8imm(step.raw))),
                Op::Mova => {
                    let a = (step.pc & !3).wrapping_add(4).wrapping_add(u8imm(step.raw) * 4);
                    const_r[0] = Some(a);
                }
                _ => {
                    let eff = sh4::effects(op, step.raw);
                    if eff.strict {
                        const_r = [None; 16];
                    } else {
                        for (r, slot) in const_r.iter_mut().enumerate() {
                            if eff.writes & (1 << r) != 0 {
                                *slot = None;
                            }
                        }
                    }
                }
            }
            if step.delayed {
                let sop = decode(step.slot);
                let eff = sh4::effects(sop, step.slot);
                if eff.strict {
                    const_r = [None; 16];
                } else {
                    for (r, slot) in const_r.iter_mut().enumerate() {
                        if eff.writes & (1 << r) != 0 {
                            *slot = None;
                        }
                    }
                }
            }
        }
        unit
    }
}

/// The units of one compiled function. Unit 0 is the entry.
#[derive(Clone, Debug)]
pub struct Region {
    /// The units, entry first.
    pub units: Vec<Unit>,
    index: HashMap<(u32, Key), usize>,
    /// Return points of the calls in the region: the PC after a call's slot, with the key the call
    /// runs under. An RTS in the region is guarded by these.
    pub returns: Vec<(u32, Key)>,
    /// The part of RAM the code checks first (see [`Window`]).
    pub window: Option<Window>,
}

/// Whether a step is a call: a delayed BSR, JSR or BSRF, which returns to `pc + 4`.
fn is_call(step: StepInfo) -> bool {
    step.delayed && matches!(decode(step.raw), Op::Bsr | Op::Jsr | Op::Bsrf)
}

/// The static successors of a unit's end, with the key each is entered under. Empty when the last
/// step cannot continue (sleep, trap, illegal, a slot that writes SR or FPSCR) and for dynamic
/// targets (JMP, JSR, BRAF, BSRF, RTS, RTE). RTS is handled by the code generator from
/// [`Region::returns`]. A load of SR or FPSCR continues under the key it had: the code generator
/// compares the new value.
fn end_successors(unit: &Unit) -> Vec<(u32, Key)> {
    let Some(&last) = unit.steps.last() else {
        return Vec::new();
    };
    if !may_continue_after(last) {
        return Vec::new();
    }
    match decode(last.raw) {
        Op::Bt | Op::Bf | Op::BtS | Op::BfS => {
            vec![(branch_target(last.pc, last.raw, false), unit.end_taken), (last.pc.wrapping_add(2), unit.end)]
        }
        Op::Bra | Op::Bsr => vec![(branch_target(last.pc, last.raw, true), unit.end)],
        Op::Jmp => unit
            .static_call_target
            .into_iter()
            .map(|pc| (pc, unit.end))
            .collect(),
        Op::Rts | Op::Jsr | Op::Braf | Op::Bsrf | Op::Rte => Vec::new(),
        _ if last.delayed => Vec::new(),
        _ => vec![(last.pc.wrapping_add(2), unit.end)],
    }
}

impl Region {
    /// A region of one unit, the block at `pc` under `key` with `steps`.
    #[must_use]
    pub fn single(pc: u32, key: Key, steps: Vec<StepInfo>) -> Self {
        let unit = Unit::new(pc, key, steps);
        let mut index = HashMap::new();
        index.insert((pc, key), 0);
        let mut region = Self { units: vec![unit], index, returns: Vec::new(), window: None };
        region.collect_returns();
        region
    }

    /// The region for the RAM of `bus`.
    #[must_use]
    pub fn on<B: Bus>(mut self, bus: &mut B) -> Self {
        self.window = Window::of(&bus.ram_regions());
        self
    }

    /// The region formed from the block at `pc` under `key`, or `None` when fewer than two units
    /// are reachable (a block already covers that case).
    pub fn form<B: Bus>(bus: &mut B, pc: u32, key: Key) -> Option<Self> {
        Self::form_with_stops(bus, pc, key, &[])
    }

    /// Like [`Region::form`], but never inlines a non-entry unit at any PC in `stops` (so control
    /// always exits to the host dispatcher before entering those PCs).
    pub fn form_with_stops<B: Bus>(bus: &mut B, pc: u32, key: Key, stops: &[u32]) -> Option<Self> {
        let window = Window::of(&bus.ram_regions());
        let mut region = Self { units: Vec::new(), index: HashMap::new(), returns: Vec::new(), window };
        let mut total = 0;
        region.add(bus, pc, key, stops, &mut total)?;
        let mut next = 0;
        while next < region.units.len() {
            for (succ_pc, succ_key) in region.successors(next) {
                region.add(bus, succ_pc, succ_key, stops, &mut total);
            }
            next += 1;
        }
        if region.units.len() < 2 {
            return None;
        }
        region.collect_returns();
        Some(region)
    }

    /// The unit entered at `pc` under `key`, if the region has one.
    #[must_use]
    pub fn target(&self, pc: u32, key: Key) -> Option<usize> {
        self.index.get(&(pc, key)).copied()
    }

    /// Unit indices that can serve as direct entry points into this region: always unit 0, plus
    /// each later unit whose `pc` is distinct from all earlier entry units (so `cpu.pc` uniquely
    /// selects the unit's `(pc, key)` at entry).
    #[must_use]
    pub fn entry_units(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.units.len());
        for (u, unit) in self.units.iter().enumerate() {
            if !out.iter().any(|&prev: &usize| self.units[prev].pc == unit.pc) {
                out.push(u);
            }
        }
        out
    }

    /// The PCs a unit's end may continue at under the unit's end key, for the code generator:
    /// [`end_successors`], and for an RTS the return points.
    #[must_use]
    pub fn end_candidates(&self, u: usize) -> Vec<u32> {
        let unit = &self.units[u];
        let mut out: Vec<u32> = end_successors(unit)
            .into_iter()
            .filter(|&(_, k)| k == unit.end)
            .map(|(pc, _)| pc)
            .collect();
        if let Some(&last) = unit.steps.last()
            && may_continue_after(last)
            && decode(last.raw) == Op::Rts
        {
            out.extend(self.returns.iter().filter(|(_, k)| *k == unit.end).map(|(pc, _)| *pc));
        }
        out
    }

    /// The successors of unit `u` as `(pc, key)` pairs, for formation.
    fn successors(&self, u: usize) -> Vec<(u32, Key)> {
        let unit = &self.units[u];
        let last = unit.steps.len().saturating_sub(1);
        let mut out = Vec::new();
        for (i, step) in unit.steps.iter().enumerate() {
            if i < last && matches!(decode(step.raw), Op::Bt | Op::Bf) {
                out.push((branch_target(step.pc, step.raw, false), unit.keys[i]));
            }
            if is_call(*step) && may_continue_after(*step) {
                out.push((step.pc.wrapping_add(4), key_after_slot(*step, unit.keys[i])));
            }
        }
        out.extend(end_successors(unit));
        out
    }

    /// Add the unit at `pc` under `key` if it is new and fits the bounds. Returns its index, or
    /// `None` when it is not in the region.
    fn add<B: Bus>(&mut self, bus: &mut B, pc: u32, key: Key, stop_pcs: &[u32], total: &mut usize) -> Option<usize> {
        if !self.units.is_empty() && stop_pcs.contains(&pc) {
            return None;
        }
        if let Some(&u) = self.index.get(&(pc, key)) {
            return Some(u);
        }
        if self.units.len() >= MAX_REGION_UNITS {
            return None;
        }
        let steps = discover_with_stops(bus, pc, key, stop_pcs);
        if steps.is_empty() || *total + steps.len() > MAX_REGION_STEPS {
            return None;
        }
        *total += steps.len();
        let u = self.units.len();
        self.units.push(Unit::with_pool(pc, key, steps, bus));
        self.index.insert((pc, key), u);
        Some(u)
    }

    /// The return points of the calls in the region, with their keys.
    fn collect_returns(&mut self) {
        let mut out = Vec::new();
        for unit in &self.units {
            for (i, step) in unit.steps.iter().enumerate() {
                if is_call(*step) && may_continue_after(*step) {
                    let point = (step.pc.wrapping_add(4), key_after_slot(*step, unit.keys[i]));
                    if !out.contains(&point) {
                        out.push(point);
                    }
                }
            }
        }
        self.returns = out;
    }
}
