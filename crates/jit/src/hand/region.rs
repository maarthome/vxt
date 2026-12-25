//! Code generation of a region for the hand-written backend: one fragment with a head per unit.
//!
//! The control flow follows `codegen` rule for rule (see its module docs): a unit runs its steps,
//! then continues in a native loop, along a region edge, or through the link table (a chain), or
//! leaves the run. Every head is an entry of its own (the region's aliases enter at theirs), and
//! the guest registers stay in their host registers across all of it.
//!
//! Steps that [`lower::hand_plan`] accepts are emitted inline; the others are one helper call each
//! (`Emit::call_helper`), which runs the interpreter's step on the state in memory. An inline load
//! or store whose access is not plain RAM jumps out of line, where the whole step runs on the helper
//! from its state before the step. The run then goes on through the link table, or leaves when the helper
//! says so.
//!
//! **Run state.** The run counters live in host registers. The CPU's `pc`, `cur_pc`, `in_slot` and
//! the context's `last_pc` live in memory, but inline steps defer them, as `inline::MetaState` does:
//! [`St`] holds the cycles and steps not yet added to the counters and, after an inline step, the
//! values of the four fields at compile time ([`Meta::Known`]). The first entry of a native loop's
//! head and every helper call see them materialized (memory exact); an exit stores them; a chain
//! stores `pc` and `last_pc` but leaves `cur_pc` and `in_slot` to the successor's first step (which
//! always sets both), and the path that does not chain stores them. A unit head is entered in the
//! state [`Meta::Head`]: its `pc` is known at compile time, and its first step sets `cur_pc`,
//! `in_slot` and `last_pc` before anything reads them, so a region edge stores none of the four and
//! only settles the counts, unless the head's first step may run on the helper, whose device sync
//! reads `last_pc` first (see [`head_reads_last_pc`]): then the edge stores `last_pc`, and the
//! helper path stores `pc`. A native loop's later passes run a copy of the loop that starts from the
//! fields the back edge leaves (known at compile time), so a pass stores none of them, as Cranelift
//! keeps them in variables.
//!
//! **Memory checks.** The RAM checks follow `inline::InlineEmitter::resolve_access` rule for rule,
//! with the same tracking of constant registers and validated base registers
//! (`inline::AddrTrack`): a constant address checks its chunk once per straight-line stretch, a
//! base register with more accesses ahead in the unit checks the whole range of them once and keeps
//! the range's host origin in a frame slot, and the other accesses check alone. The literal-pool
//! constants and the other constants the tracking knows feed it, and the delayed register branches
//! whose target is known. The tracking starts over at unit and loop heads, after helper steps and
//! on the not-taken side of a conditional unit end, as Cranelift's does.
//!
//! **Register places.** Where the host moves guest registers between host registers and `Cpu`
//! ([`Emit::MOVES`]), they are in their homes at every unit head, chain and exit. Inside a unit each
//! inline step first brings in the registers it needs, an exit in the middle of a unit moves them
//! home out of line, a native loop's back edge moves them to where the loop's head has them, and a
//! helper step finds and leaves them in memory. The same code path always has one [`Spot`], so every
//! label that is jumped to remembers the one it was reached with.
//!
//! **Helper calls** store and reload the pinned registers the step's footprint (`footprint.rs`)
//! reads or writes, the ones the call would clobber, and the FR registers in the row of the key's
//! bank (see `Emit::call_helper`).
//!
//! **Budgets.** Region edges, native loop passes and chains enter only while `cycles + margin <
//! cycle_limit` (`codegen::entry_margin`), which the run keeps low enough for the step limit too (see
//! `runtime::BlockCtx::step_limit`); native loops and
//! chains also leave when the target's stop bit is set. In exact timing every step after a unit's
//! first leaves before it runs when its worst case would reach the cycle limit
//! (`codegen::emit_step_fits`).

use std::cell::Cell;
use std::mem::{offset_of, size_of};

use sh4::cpu::{fpscr, jit_layout as cpu_off, sr};
use sh4::decode::{Op, decode, n};

use super::HandCode;
use super::emit::{
    ALL_GR, Alu, CTX_CHAINS, CTX_CYCLE_LIMIT, CTX_IRQ, CTX_JUMPS, CTX_LAST_PC, CTX_LINK_HITS, CTX_LINKS, CTX_STOPS,
    Cond, Emit, HOIST_SLOTS, HostEmitter, Label, Range, Saves, Spot, V, V64,
};
use super::lower::{self, Target, hand_plan};
use super::lower_mem;
use super::places::{Look, Places};
use super::regmap::{FPSCR, Gr};
use crate::codegen::{SITE_EDGE, SITE_EXIT, SITE_UNIT, entry_margin, may_continue_after, step_cycles, unit_loop_head};
use crate::discover::StepInfo;
use crate::footprint::{Footprint, inline_op, of_inline};
use crate::inline::{AddrForm, AddrTrack, Mode, Plan, ValidatedBase, access_form, branch_target, scan_base_uses};
use crate::regcache::Reg;
use crate::region::{Region, Unit};
use crate::runtime::{Link, STOP_BITS, jump_slot};
use crate::{DIRECT_SLOTS, Key};

/// Alignment of a fragment in the arena.
const ALIGN: usize = 16;

// The chain scales a slot index by 16 to reach its link.
const _: () = assert!(size_of::<Link>() == 16);

const PC: i32 = cpu_off::PC as i32;
const CUR_PC: i32 = cpu_off::CUR_PC as i32;
const IN_SLOT: i32 = cpu_off::IN_SLOT as i32;
const SR: i32 = cpu_off::SR as i32;

/// Where the next PC is after an inline step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pc {
    /// Known at compile time, not stored yet.
    Const(u32),
    /// Already in `cpu.pc` (a branch target read at run time).
    Mem,
}

/// Where `pc`, `cur_pc`, `in_slot` and `last_pc` are (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Meta {
    /// Memory holds all four.
    Mem,
    /// The values after the last inline step, not stored yet (`pc` may be, see [`Pc`]).
    Known { next: Pc, cur_pc: u32, in_slot: bool, last_pc: u32 },
    /// At the head of unit `unit`, before its first step, entered by a region edge, a chain, a
    /// native loop or the dispatcher. `pc` is the head's PC, which memory may not hold (a region
    /// edge does not store it). `cur_pc` and `in_slot` in memory are stale and dead: the first step
    /// sets both before anything reads them, inline (in its [`Meta::Known`]) and on the helper
    /// (`Cpu::exec_one`). `last_pc` is dead for an inline first step, which sets it too; where the
    /// first step may run on the helper, whose device sync reads `last_pc` before the step, every
    /// way in leaves it in memory (see [`head_reads_last_pc`]). Nothing leaves the run from here:
    /// every exit, loop back and edge follows a step.
    Head { pc: u32, unit: usize },
}

/// The deferred run state at a point of the code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct St {
    /// Cycles not yet added to the cycle counter.
    cycles: u32,
    /// Steps not yet added to the step counter.
    steps: u32,
    meta: Meta,
}

impl St {
    /// Everything in its home: the state at a unit's head and after a helper step.
    const SETTLED: St = St { cycles: 0, steps: 0, meta: Meta::Mem };

    /// After one more step of `cycles` cycles that leaves `meta`.
    fn then(self, cycles: u32, meta: Meta) -> St {
        St { cycles: self.cycles + cycles, steps: self.steps + 1, meta }
    }

    /// The next PC when it is known at compile time.
    fn const_pc(self) -> Option<u32> {
        match self.meta {
            Meta::Known { next: Pc::Const(pc), .. } | Meta::Head { pc, .. } => Some(pc),
            _ => None,
        }
    }
}

/// The state after a step at `pc` that does not branch (or a branch that is not taken).
fn straight(pc: u32) -> Meta {
    Meta::Known { next: Pc::Const(pc.wrapping_add(2)), cur_pc: pc, in_slot: false, last_pc: pc }
}

/// Code placed after the units, out of the hot path.
enum Cold {
    /// Store `st` and leave the run.
    Exit { at: Label, st: St, spot: Option<Spot> },
    /// Store `st` (the state before the step at `pc`) and `cpu.pc = pc`, and run that step on the
    /// helper. Then chain on under `key`, or leave the run when the helper says so or there is no key.
    Helper { at: Label, st: St, pc: u32, key: Option<Key>, spot: Option<Spot> },
    /// The way out of a unit with the PC of `st`, under `key`: the region edge if there is one, then the
    /// chain.
    Way { at: Label, st: St, key: Key, edge: Option<Edge>, exit: usize, spot: Option<Spot> },
}

/// A region edge to come.
#[derive(Clone, Copy, Debug)]
struct Edge {
    /// The unit it goes to.
    to: usize,
    /// The PC it needs, when that is known at run time only.
    pc: Option<u32>,
    /// Its counter site.
    site: usize,
}

/// The state of one emission of a region.
struct Gen<'a> {
    e: HostEmitter,
    region: &'a Region,
    /// The head of each unit.
    heads: Vec<Label>,
    /// Whether each unit's first step may run on the helper from its head (see
    /// [`head_reads_last_pc`]): region edges into it store `last_pc`.
    head_reads: Vec<bool>,
    /// The first broken invariant of the run state met while generating (see [`Gen::fail`]): the
    /// region does not compile.
    err: Option<String>,
    /// Leaves the run, the guest registers in their homes.
    out: Label,
    /// Leaves the run, the guest registers all in `Cpu` (after a helper step, where they move).
    out_mem: Label,
    /// The register accesses ahead of each step of each unit (empty where registers do not move).
    looks: Vec<Vec<Look>>,
    /// The chain threshold (see `codegen::compile_region_code`).
    hot: Option<u64>,
    /// The entry margin of the timing mode; zero is block timing, which also leaves out the per-step
    /// cycle checks.
    margin: u32,
    /// Base address of the profile counters, or zero.
    counters: u64,
    /// The kind of each counter site so far: the units first, then edges and exits in emission order.
    kinds: Vec<u8>,
    cold: Vec<Cold>,
    /// The shared ends of every [`Cold::Helper`], per key it goes on under: each runs the step at `cpu.pc`
    /// on the helper.
    slow_tails: Vec<(Option<Key>, Label)>,
    /// What the code knows of the guest registers' values here, for the memory checks: constants,
    /// and validated base registers with their origin's frame slot.
    addr: AddrTrack<u8>,
    /// The shared code that looks for the block at `cpu.pc` in the link table, for each key it is needed
    /// under.
    searches: Vec<(Key, Label)>,
    /// The RAM chunks (`addr >> 24`) a constant-address check validated here.
    known_chunks: Vec<u8>,
    /// The head of each unit's native loop, entered with the state settled.
    loop_heads: Vec<Option<(Label, Option<Spot>)>>,
    /// The steady copies of the native loops: unit, the state the back edge leaves, label, and where
    /// the guest registers are at it.
    steady: Vec<(usize, Meta, Label, Option<Spot>)>,
    /// The copies to emit.
    pending: Vec<(usize, Meta, Label, Option<Spot>)>,
    /// The counter sites each unit makes from its loop head on, in order: a steady copy uses the same
    /// sites as the loop it copies.
    loop_sites: Vec<Vec<usize>>,
    /// The unit whose loop sites are being recorded, or replayed (with the next index).
    sites_of: Option<(usize, Option<usize>)>,
}

/// Generate the fragment of `region` (see the module docs). Unit 0's head is at offset 0.
///
/// `hot`, when set, makes a chain into a block that reaches that many chain attempts leave for the
/// dispatcher instead, which may then make the block a region. `profile` adds the counters, as
/// absolute addresses in the code (profile code is never saved), and counts the run's in-code
/// chains in `BlockCtx::chains`. `block_timing` selects the timing mode.
///
/// # Errors
/// Fails if the emitter cannot encode the fragment.
pub(crate) fn compile(
    region: &Region,
    hot: Option<u64>,
    profile: bool,
    block_timing: bool,
) -> Result<HandCode, String> {
    let margin = u32::try_from(entry_margin(block_timing)).map_err(|e| e.to_string())?;
    let code = generate(region, hot, margin, 0)?;
    if !profile {
        return Ok(code);
    }
    // The counters' address is compiled in: emit again with it. The array lives in the code's
    // entry, which owns it.
    let counters: Box<[Cell<u64>]> = (0..code.kinds.len()).map(|_| Cell::new(0)).collect();
    let base = counters.as_ptr().expose_provenance() as u64;
    let again = generate(region, hot, margin, base)?;
    if again.kinds != code.kinds {
        return Err("the counter sites differ between emissions".to_owned());
    }
    Ok(HandCode { counters, ..again })
}

/// One emission, with the counters at `counters` (zero: none).
fn generate(
    region: &Region,
    hot: Option<u64>,
    margin: u32,
    counters: u64,
) -> Result<HandCode, String> {
    let mut e = HostEmitter::new(region.window);
    let heads = (0..region.units.len()).map(|_| e.label()).collect();
    let (out, out_mem) = (e.label(), e.label());
    let looks = if HostEmitter::MOVES { region.units.iter().map(looks).collect() } else { Vec::new() };
    let n = region.units.len();
    let mut g = Gen {
        e,
        region,
        heads,
        head_reads: (0..n).map(|u| head_reads_last_pc(region, u)).collect(),
        err: None,
        out,
        out_mem,
        looks,
        hot,
        margin,
        counters,
        kinds: vec![SITE_UNIT; n],
        cold: Vec::new(),
        slow_tails: Vec::new(),
        addr: AddrTrack::new(),
        searches: Vec::new(),
        known_chunks: Vec::new(),
        loop_heads: vec![None; n],
        steady: Vec::new(),
        pending: Vec::new(),
        loop_sites: vec![Vec::new(); n],
        sites_of: None,
    };
    let mut offsets = Vec::with_capacity(n);
    for u in 0..n {
        offsets.push(g.e.offset());
        g.unit(u);
    }
    while let Some((u, meta, at, spot)) = g.pending.pop() {
        g.e.set_places(spot);
        g.steady_copy(u, meta, at);
    }
    for cold in std::mem::take(&mut g.cold) {
        match cold {
            Cold::Way { at, mut st, key, edge, exit, spot } => {
                g.e.bind(at);
                g.e.set_fr_bank(bank_of(key));
                g.e.set_places(spot);
                if let Some(edge) = edge {
                    let fail = g.e.label();
                    g.settle_counts(&mut st);
                    g.edge(edge, st, fail, None);
                    g.e.bind(fail);
                }
                g.leave_chain(st, key, exit);
            }
            Cold::Exit { at, mut st, spot } => {
                if matches!(st.meta, Meta::Head { .. }) {
                    g.fail("an exit from a unit head before its first step".to_owned());
                }
                g.e.bind(at);
                g.e.set_places(spot);
                g.materialize(&mut st);
                g.leave_home();
            }
            Cold::Helper { at, mut st, pc, key, spot } => {
                // The helper needs `cpu.pc` at the step; materializing stores it when it is known.
                let stored = st.const_pc() == Some(pc);
                g.e.bind(at);
                g.e.set_places(spot);
                g.materialize(&mut st);
                g.e.go_home();
                if !stored {
                    g.e.store_cpu(PC, V::Imm(pc));
                }
                let tail = match g.slow_tails.iter().find(|(k, _)| *k == key) {
                    Some(&(_, tail)) => tail,
                    None => {
                        let tail = g.e.label();
                        g.slow_tails.push((key, tail));
                        tail
                    }
                };
                g.e.jump(tail);
            }
        }
    }
    for (key, at) in std::mem::take(&mut g.slow_tails) {
        g.e.bind(at);
        g.e.call_helper_at_cpu_pc();
        if let Some(key) = key {
            g.e.alu(Alu::And, V::S(0), V::S(0), V::Imm(1));
            g.e.branch(Cond::Ne, V::S(0), V::Imm(0), g.out);
            let search = g.search_at(key);
            g.e.jump(search);
        } else {
            g.e.leave();
        }
    }
    for (key, at) in std::mem::take(&mut g.searches) {
        g.e.bind(at);
        g.search(key);
    }
    g.e.bind(g.out);
    g.e.leave();
    if HostEmitter::MOVES {
        g.e.bind(g.out_mem);
        g.e.load_homes();
        g.e.leave();
    }
    let Gen { e, kinds, err, .. } = g;
    if let Some(err) = err {
        return Err(err);
    }
    Ok(HandCode { bytes: e.finish()?, align: ALIGN, kinds, heads: offsets, counters: Box::new([]) })
}

impl Gen<'_> {
    /// Record a broken invariant of the run state: the region fails to compile (and runs on the
    /// block path), never a panic in the caller. Debug builds stop here, so tests see it.
    fn fail(&mut self, what: String) {
        debug_assert!(false, "{what}");
        self.err.get_or_insert(what);
    }

    /// A new counter site of `kind`; returns its index.
    fn site(&mut self, kind: u8) -> usize {
        match self.sites_of {
            Some((u, Some(next))) => {
                self.sites_of = Some((u, Some(next + 1)));
                let replayed = self.loop_sites[u].get(next).copied().filter(|&site| self.kinds[site] == kind);
                debug_assert!(replayed.is_some(), "the steady copy of unit {u} differs from its loop at site {next}");
                if let Some(site) = replayed {
                    return site;
                }
                // Not the original's site (never expected): a site of its own counts correctly.
                self.kinds.push(kind);
                self.kinds.len() - 1
            }
            Some((u, None)) => {
                self.kinds.push(kind);
                self.loop_sites[u].push(self.kinds.len() - 1);
                self.kinds.len() - 1
            }
            None => {
                self.kinds.push(kind);
                self.kinds.len() - 1
            }
        }
    }

    /// Forget what the memory checks know (unit and loop heads, helper steps).
    fn forget(&mut self) {
        self.addr.reset();
        self.known_chunks.clear();
    }

    /// Add one to counter `site` when profiling. Uses `S(1)` and `S(2)`.
    fn bump(&mut self, site: usize) {
        if self.counters == 0 {
            return;
        }
        self.e.mov64(V::S(2), self.counters + 8 * site as u64);
        self.e.load_mem(8, V::S(1), V::S(2), 0);
        self.e.add64(V::S(1), V64::S(1), 1);
        self.e.store_mem64(V::S(2), 0, V::S(1));
    }

    /// Add the deferred cycles and steps to the counters.
    fn settle_counts(&mut self, st: &mut St) {
        if st.cycles != 0 {
            self.e.add_cycles(st.cycles);
        }
        if st.steps != 0 {
            self.e.add_steps(st.steps);
        }
        st.cycles = 0;
        st.steps = 0;
    }

    /// Store the run state: the counters always; with known meta `last_pc` and `pc`, and with
    /// `full` also `cur_pc` and `in_slot`; at a unit head `pc` (the rest is in memory or dead, see
    /// [`Meta::Head`]: only the helper paths of the head's first step store it). The meta stays as it
    /// is, for [`Gen::store_tail_meta`].
    fn store_state(&mut self, st: &mut St, full: bool) {
        self.settle_counts(st);
        if let Meta::Head { pc, unit } = st.meta {
            if !self.head_reads[unit] {
                self.fail(format!("a helper path at the head of unit {unit}, whose edges leave `last_pc` stale"));
            }
            self.e.store_cpu(PC, V::Imm(pc));
        }
        if let Meta::Known { next, cur_pc, in_slot, last_pc } = st.meta {
            self.e.store_ctx(CTX_LAST_PC, V::Imm(last_pc));
            if let Pc::Const(pc) = next {
                self.e.store_cpu(PC, V::Imm(pc));
            }
            if full {
                self.e.store_cpu(CUR_PC, V::Imm(cur_pc));
                self.e.store_cpu8(IN_SLOT, V::Imm(u32::from(in_slot)));
            }
        }
    }

    /// Store `cur_pc` and `in_slot`, which `store_state(.., false)` left out.
    fn store_tail_meta(&mut self, st: St) {
        if let Meta::Known { cur_pc, in_slot, .. } = st.meta {
            self.e.store_cpu(CUR_PC, V::Imm(cur_pc));
            self.e.store_cpu8(IN_SLOT, V::Imm(u32::from(in_slot)));
        }
    }

    /// Store everything: the state of a merge point (a head) and of every exit.
    fn materialize(&mut self, st: &mut St) {
        self.store_state(st, true);
        st.meta = Meta::Mem;
    }

    /// A label that runs `step` under `key` on the helper from `st`, the state before it: where an
    /// inline step goes when it cannot finish inline. The run goes on after it unless the helper ends it,
    /// or the step may have changed the key.
    fn slow(&mut self, st: St, step: StepInfo, key: Key) -> Label {
        let at = self.e.label();
        let same = may_continue_after(step) && !matches!(decode(step.raw), Op::LdcSr | Op::LdsLFpscr);
        let key = (same && self.margin == 0).then_some(key);
        self.cold.push(Cold::Helper { at, st, pc: step.pc, key, spot: self.e.places() });
        at
    }

    /// The label of the shared search under `key` (see [`Gen::search`]).
    fn search_at(&mut self, key: Key) -> Label {
        if let Some(&(_, at)) = self.searches.iter().find(|(k, _)| *k == key) {
            return at;
        }
        let at = self.e.label();
        self.searches.push((key, at));
        at
    }

    /// Emit the step `step` (unit `u`'s `i`th, a plan of one instruction `op`) inline, from the state
    /// `st` before it (which a memory miss runs on the helper).
    fn inline_op(&mut self, u: usize, i: usize, st: St, step: StepInfo, op: Op) {
        let region = self.region;
        let unit = &region.units[u];
        let (raw, pc, mode) = (step.raw, step.pc, Mode::of(unit.keys[i]));
        let used = of_inline(step, unit.keys[i]);
        self.need(u, i, used);
        if let Some(v) = lower_mem::pool_value(&unit.pool, op, pc, raw) {
            self.define(u, i, used);
            self.e.mov(V::G(Gr::R(n(raw) as u8)), V::Imm(v));
            self.addr.set_const(n(raw), v);
            return;
        }
        if lower_mem::is_mem(op) {
            let miss = self.slow(st, step, unit.keys[i]);
            self.mem_check(op, raw, pc, mode, miss, &unit.steps[i..], &unit.keys[i..]);
            self.define(u, i, used);
            lower_mem::effect(&mut self.e, op, raw, mode);
        } else {
            self.define(u, i, used);
            if self.feeds_branch(unit, i) {
                self.e.t_to_flags();
            }
            lower::simple(&mut self.e, op, raw, pc, mode);
        }
        self.addr.update(op, raw, pc, mode);
    }

    /// Bring in the registers step `i` of unit `u`, which uses `fp`, reads (see [`Emit::need`]).
    fn need(&mut self, u: usize, i: usize, fp: Footprint) {
        if let Some(l) = self.looks.get(u) {
            self.e.need(fp.read, fp.write, &l[i], &l[i + 1]);
        }
    }

    /// Make room for the registers step `i` of unit `u`, which uses `fp`, writes (see
    /// [`Emit::define`]).
    fn define(&mut self, u: usize, i: usize, fp: Footprint) {
        if let Some(l) = self.looks.get(u) {
            self.e.define(fp.read, fp.write, &l[i], &l[i + 1]);
        }
    }

    /// The RAM check of the memory instruction `op` (raw `raw` at `pc`, in `mode`): the host pointer
    /// in `S(2)`, or a jump to `miss`. It resolves the access as `inline::InlineEmitter::
    /// resolve_access` does: a constant address checks its chunk unless an earlier check here did; an
    /// access off a base register whose validated range covers it takes the range's origin; one
    /// with another access off the same register ahead (`tail`, the steps from this one on under
    /// `keys`) checks the range of all of them and validates it; any other checks alone.
    #[allow(clippy::too_many_arguments, reason = "the access and its context, one value each")]
    fn mem_check(&mut self, op: Op, raw: u16, pc: u32, mode: Mode, miss: Label, tail: &[StepInfo], keys: &[Key]) {
        let Some((form, write, width)) = access_form(op, pc, raw, mode, &self.addr.const_r) else {
            unreachable!("{op:?} has no memory access");
        };
        if !hoisting() {
            return lower_mem::check(&mut self.e, op, raw, pc, mode, miss);
        }
        match form {
            AddrForm::Const(addr) if addr & (u32::from(width) - 1) != 0 => self.e.jump(miss),
            AddrForm::Const(addr) => {
                let chunk = (addr >> 24) as u8;
                let known = self.known_chunks.contains(&chunk);
                self.e.access_const(width, write, addr, known, miss);
                if !known {
                    self.known_chunks.push(chunk);
                }
            }
            AddrForm::Affine { reg, disp } => {
                if let Some((slot, off)) = self.addr.reuse(reg, disp, width, write) {
                    return self.e.slot_ptr(slot, off);
                }
                let scan = scan_base_uses(reg, disp, width, write, self.addr.const_r, tail, keys);
                if scan.count < 2 {
                    return lower_mem::check(&mut self.e, op, raw, pc, mode, miss);
                }
                let slot = self.free_slot(reg);
                let range = Range {
                    min_off: scan.min_off,
                    span: (scan.max_end - scan.min_off) as u32,
                    align: scan.max_align,
                    write: scan.has_write,
                    w_lo: scan.min_w_off,
                    w_hi: scan.max_w_end,
                    // As `inline::check_ram_range`: `w_hi` is the last byte written, on another page
                    // than the first byte's whenever the two differ.
                    two_pages: scan.has_write && scan.max_w_end > scan.min_w_off,
                };
                self.e.check_range(V::G(Gr::R(reg as u8)), range, slot, miss);
                self.addr.validate(reg, ValidatedBase::of(slot, scan));
                self.e.ptr_add(disp);
            }
            AddrForm::R0Plus(_) | AddrForm::Gbr(_) => lower_mem::check(&mut self.e, op, raw, pc, mode, miss),
        }
    }

    /// A frame slot for a new origin of `reg`: one no other register's validated range holds. The
    /// register's own may be reused, since its range is replaced.
    fn free_slot(&self, reg: usize) -> u8 {
        (0..HOIST_SLOTS)
            .find(|&s| (0..16).all(|j| j == reg || self.addr.valid_base[j].is_none_or(|vb| vb.host_origin != s)))
            .unwrap_or_else(|| unreachable!("sixteen registers hold at most fifteen other slots"))
    }

    /// A label that stores `st` and leaves the run.
    fn exit_to(&mut self, st: St) -> Label {
        if st == St::SETTLED && self.e.is_home() {
            return self.out;
        }
        let at = self.e.label();
        self.cold.push(Cold::Exit { at, st, spot: self.e.places() });
        at
    }

    /// Jump to `fail` unless `cycles + extra < cycle_limit`. Uses `S(0)` and `S(2)`.
    fn cycles_fit(&mut self, extra: u32, fail: Label) {
        self.e.branch_limit(Cond::Uge, V64::Cycles, extra, CTX_CYCLE_LIMIT, fail);
    }

    /// Emit unit `u`: its steps, then its end (a native loop, region edges, or a chain or exit).
    fn unit(&mut self, u: usize) {
        self.e.bind(self.heads[u]);
        self.e.at_homes(bank_of(self.region.units[u].key));
        self.bump(u);
        let pc = self.region.units[u].pc;
        self.body(u, 0, St { cycles: 0, steps: 0, meta: Meta::Head { pc, unit: u } }, false);
        self.sites_of = None;
    }

    /// The steady copy of unit `u`'s native loop at `at`, entered from a back edge that leaves `meta`
    /// (the counts settled): the steps from the loop head on, with the counter sites of the loop it
    /// copies.
    fn steady_copy(&mut self, u: usize, meta: Meta, at: Label) {
        let j = unit_loop_head(&self.region.units[u]).unwrap_or_else(|| unreachable!("a loop has a head"));
        self.e.bind(at);
        if j == 0 {
            self.bump(u);
        }
        self.sites_of = Some((u, Some(0)));
        self.body(u, j, St { cycles: 0, steps: 0, meta }, true);
        self.sites_of = None;
    }

    /// The label of the steady copy of unit `u`'s loop entered with `meta`, made on first use, and
    /// where the guest registers are there: where they are now, for a new one.
    fn steady_label(&mut self, u: usize, meta: Meta) -> (Label, Option<Spot>) {
        if let Some((_, _, l, spot)) = self.steady.iter().find(|(v, m, ..)| *v == u && *m == meta) {
            return (*l, spot.clone());
        }
        let l = self.e.label();
        self.e.settle_t();
        let spot = self.e.places();
        self.steady.push((u, meta, l, spot.clone()));
        self.pending.push((u, meta, l, spot.clone()));
        (l, spot)
    }

    /// Steps `from..` of unit `u` from the state `st`, then the unit's end. `copy`: a steady copy of
    /// the native loop, which starts at the loop head.
    fn body(&mut self, u: usize, from: usize, mut st: St, copy: bool) {
        let region = self.region;
        let unit = &region.units[u];
        let steps = &unit.steps;
        let len = steps.len();
        let cur = unit.end;
        let last = steps[len - 1];
        let loop_head = unit_loop_head(unit);
        // The unit whose code follows.
        let after = (!copy && u + 1 < region.units.len()).then_some(u + 1);
        self.forget();
        for (i, &step) in steps.iter().enumerate().skip(from) {
            if loop_head == Some(i) {
                self.e.settle_t();
                if !copy {
                    if i == 0 {
                        self.loop_heads[u] = Some((self.heads[u], self.e.places()));
                    } else {
                        self.materialize(&mut st);
                        let l = self.e.label();
                        self.e.bind(l);
                        self.loop_heads[u] = Some((l, self.e.places()));
                    }
                    self.sites_of = Some((u, None));
                }
                self.forget();
            }
            if i > 0 && self.margin > 0 {
                // Exact timing: the step runs only when it ends strictly before the cycle limit;
                // otherwise the run leaves here, exactly as after step `i - 1`.
                self.step_fits(st, step);
            }
            let key = unit.keys[i];
            self.e.set_fr_bank(bank_of(key));
            let op = decode(step.raw);
            if i + 1 < len && matches!(op, Op::Bt | Op::Bf) {
                self.need(u, i, inline_op(op, step.raw, key));
                self.side_branch(&mut st, step, op, key);
            } else if i + 1 == len
                && may_continue_after(step)
                && let Some(Plan::Branch { op: br @ (Op::Bt | Op::Bf | Op::BtS | Op::BfS), slot }) =
                    hand_plan(step, key)
            {
                self.conditional_end(st, u, step, key, br, slot, after);
                return;
            } else if i + 1 == len && !step.delayed && op == Op::LdcSr && Mode::of(key).md {
                self.ldc_sr_fast(&mut st, step, u, i);
            } else {
                self.step(&mut st, u, i);
            }
        }
        if !may_continue_after(last) || (decode(last.raw) == Op::LdcSr && !Mode::of(cur).md) {
            self.materialize(&mut st);
            self.leave_home();
            return;
        }
        if !last.delayed && matches!(decode(last.raw), Op::LdsFpscr | Op::LdsLFpscr) {
            // The unit continues under the key it had (as [`Key::of`] packs it from FPSCR); any other
            // value leaves the run.
            let bits = u32::from(cur.bits());
            let same = ((bits & 0b111) << 19) | if bits & 0x40 != 0 { fpscr::DN } else { 0 };
            self.e.load_cpu(V::S(0), FPSCR);
            self.e.alu(
                Alu::And,
                V::S(0),
                V::S(0),
                V::Imm((0b111 << 19) | fpscr::DN),
            );
            let changed = self.exit_to(st);
            self.e.branch(Cond::Ne, V::S(0), V::Imm(same), changed);
        }
        self.finish_unit_exit(st, u, cur, after);
    }

    /// The exact-timing check before a step after a unit's first: leave with `st` when the step's
    /// worst case would reach the cycle limit. Uses `S(0)` and `S(1)`.
    fn step_fits(&mut self, st: St, step: StepInfo) {
        let worst = st.cycles + step_cycles(step) as u32;
        self.e.add64(V::S(0), V64::Cycles, worst);
        self.e.load_ctx64(V::S(1), CTX_CYCLE_LIMIT);
        let exit = self.exit_to(st);
        self.e.branch64(Cond::Uge, V64::S(0), V64::S(1), exit);
    }

    /// Step `i` of unit `u`, which is neither a side exit nor the unit's conditional end.
    fn step(&mut self, st: &mut St, u: usize, i: usize) {
        let region = self.region;
        let unit = &region.units[u];
        let (step, key) = (unit.steps[i], unit.keys[i]);
        let mode = Mode::of(key);
        match hand_plan(step, key) {
            Some(Plan::Simple(op)) => {
                self.inline_op(u, i, *st, step, op);
                *st = st.then(1, straight(step.pc));
            }
            Some(Plan::Branch { op, slot: Some(slot) }) if !matches!(op, Op::BtS | Op::BfS) => {
                let slot_pc = step.pc.wrapping_add(2);
                let used = of_inline(step, key);
                self.need(u, i, used);
                if lower_mem::is_mem(slot) {
                    let miss = self.slow(*st, step, key);
                    self.mem_check(slot, step.slot, slot_pc, mode, miss, &[step], &[key]);
                }
                self.define(u, i, used);
                // A register target the tracking knows is a constant, as `inline.rs` takes it.
                let rn = self.addr.const_r[n(step.raw)];
                let known = match op {
                    Op::Jmp | Op::Jsr => rn,
                    Op::Braf | Op::Bsrf => rn.map(|v| step.pc.wrapping_add(4).wrapping_add(v)),
                    _ => None,
                };
                let next = match lower::delayed(&mut self.e, step, op, slot, mode, known) {
                    Target::Const(pc) => Pc::Const(pc),
                    Target::InCpu => Pc::Mem,
                };
                self.addr.update(slot, step.slot, slot_pc, mode);
                *st = st.then(2, Meta::Known { next, cur_pc: slot_pc, in_slot: true, last_pc: step.pc });
            }
            // A conditional branch reaches here only where `unit` does not split it, which it does
            // wherever one can be inline: the helper is always exact.
            _ => self.helper_step(st, step, key),
        }
    }

    /// Move the guest registers home and leave the run. When all of them are in `Cpu`, a helper step
    /// left them there and may have changed the FR bank: they come from the row in effect now.
    fn leave_home(&mut self) {
        if self.e.places().is_some_and(|(p, _)| p == Places::MEMORY) {
            self.e.jump(self.out_mem);
        } else {
            self.e.go_home();
            self.e.leave();
        }
    }

    /// Run `step` on the helper: memory exact before, the counters and the pinned registers the
    /// call may change reloaded after; the run leaves when the helper says so.
    fn helper_step(&mut self, st: &mut St, step: StepInfo, key: Key) {
        self.materialize(st);
        self.e.call_helper(step.pc, saves(step, key));
        self.e.alu(Alu::And, V::S(0), V::S(0), V::Imm(1));
        self.e.branch(Cond::Ne, V::S(0), V::Imm(0), if HostEmitter::MOVES { self.out_mem } else { self.out });
        *st = St::SETTLED;
        self.forget();
    }

    /// The label of a [`Cold::Way`] out of the unit from here, with T known to be `t` if given.
    fn way_out(&mut self, st: St, key: Key, edge: Option<Edge>, t: Option<bool>) -> Label {
        let (at, exit) = (self.e.label(), self.site(SITE_EXIT));
        let mut spot = self.e.places();
        if let (Some(t), Some((p, _))) = (t, &mut spot) {
            p.know_t(t);
        }
        self.cold.push(Cold::Way { at, st, key, edge, exit, spot });
        at
    }

    /// Whether step `i` of `unit` sets T for a conditional branch that can take it from the host's
    /// flags: nothing between them changes those, can leave the unit, or is jumped to.
    fn feeds_branch(&self, unit: &Unit, i: usize) -> bool {
        let sets = |op| {
            matches!(
                op,
                Op::Tst
                    | Op::TstI
                    | Op::CmpEq
                    | Op::CmpHs
                    | Op::CmpHi
                    | Op::CmpGe
                    | Op::CmpGt
                    | Op::CmpEqI
                    | Op::CmpPz
                    | Op::CmpPl
                    | Op::Dt
                    | Op::Shll
                    | Op::Shal
                    | Op::Shlr
                    | Op::Shar
                    | Op::FcmpGt
            )
        };
        let keeps = |op| {
            matches!(
                op,
                Op::Nop
                    | Op::MovRR
                    | Op::MovI
                    | Op::Mova
                    | Op::AddI
                    | Op::ExtsB
                    | Op::ExtsW
                    | Op::ExtuB
                    | Op::ExtuW
                    | Op::Fadd
                    | Op::Fsub
                    | Op::Fmul
                    | Op::Fdiv
                    | Op::Fmac
                    | Op::Fipr
                    | Op::Fneg
                    | Op::Fabs
                    | Op::Fldi0
                    | Op::Fldi1
                    | Op::Fmov
            )
        };
        let plain = |j: usize| match hand_plan(unit.steps[j], unit.keys[j]) {
            Some(Plan::Simple(op)) => Some(op),
            _ => None,
        };
        // Exact timing tests the cycle limit between two steps.
        if self.margin > 0 || !plain(i).is_some_and(sets) {
            return false;
        }
        let head = unit_loop_head(unit);
        for (j, &step) in unit.steps.iter().enumerate().skip(i + 1).take(4) {
            if head == Some(j) {
                return false;
            }
            match decode(step.raw) {
                Op::Bt | Op::Bf if j + 1 < unit.steps.len() => return true,
                Op::Bt | Op::Bf | Op::BtS | Op::BfS => {
                    return j + 1 == unit.steps.len()
                        && may_continue_after(step)
                        && matches!(hand_plan(step, unit.keys[j]), Some(Plan::Branch { .. }));
                }
                _ if plain(j).is_some_and(keeps) => {}
                _ => return false,
            }
        }
        false
    }

    /// A BT or BF in the middle of a unit. Taken, the state is set for the target: a region edge
    /// when the target is a unit of the region, otherwise the run chains or leaves under `key`. Not
    /// taken, the unit goes on.
    fn side_branch(&mut self, st: &mut St, step: StepInfo, op: Op, key: Key) {
        let target = branch_target(step.pc, step.raw, false);
        let taken =
            st.then(1, Meta::Known { next: Pc::Const(target), cur_pc: step.pc, in_slot: false, last_pc: step.pc });
        // Most of these branches leave a path that was seen to go on: the way out is placed with the
        // rest of the code that seldom runs.
        let edge = self.region.target(target, key).map(|to| Edge { to, pc: None, site: self.site(SITE_EDGE) });
        let on = op == Op::Bt;
        let flags = self.e.t_in_flags();
        let at = self.way_out(taken, key, edge, flags.then_some(on));
        self.e.branch_t(on, at);
        if flags {
            self.e.know_t(!on);
        }
        *st = st.then(1, straight(step.pc));
    }

    /// A conditional branch (BT, BF, BT/S, BF/S) at the end of unit `u`: both sides have a PC known
    /// at compile time, and each goes on to the loop-back, region edge and chain tests of the end.
    /// `after` is the unit placed next, if any.
    #[allow(clippy::too_many_arguments, reason = "the step and its context, one value each")]
    fn conditional_end(
        &mut self,
        st: St,
        u: usize,
        step: StepInfo,
        key: Key,
        op: Op,
        slot: Option<Op>,
        after: Option<usize>,
    ) {
        let not_taken = self.e.label();
        let i = self.region.units[u].steps.len() - 1;
        self.need(u, i, inline_op(op, step.raw, key));
        let spot = self.e.places();
        let on = matches!(op, Op::Bt | Op::BtS);
        let flags = self.e.t_in_flags();
        self.e.branch_t(!on, not_taken);
        if flags {
            self.e.know_t(on);
        }
        let target = branch_target(step.pc, step.raw, false);
        let taken = if let Some(slot) = slot {
            // The slot runs on the taken side only; a memory miss there runs the whole step on the
            // helper from the state before it.
            let slot_pc = step.pc.wrapping_add(2);
            let mode = Mode::of(key);
            let used = inline_op(slot, step.slot, key);
            self.need(u, i, used);
            if lower_mem::is_mem(slot) {
                let miss = self.slow(st, step, key);
                self.mem_check(slot, step.slot, slot_pc, mode, miss, &[step], &[key]);
                self.define(u, i, used);
                lower_mem::effect(&mut self.e, slot, step.slot, mode);
            } else {
                self.define(u, i, used);
                lower::simple(&mut self.e, slot, step.slot, slot_pc, mode);
            }
            self.addr.update(slot, step.slot, slot_pc, mode);
            st.then(2, Meta::Known { next: Pc::Const(target), cur_pc: slot_pc, in_slot: true, last_pc: step.pc })
        } else {
            st.then(1, Meta::Known { next: Pc::Const(target), cur_pc: step.pc, in_slot: false, last_pc: step.pc })
        };
        self.finish_unit_exit(taken, u, self.region.units[u].end_taken, None);
        self.e.bind(not_taken);
        self.e.set_places(spot);
        if flags {
            self.e.know_t(!on);
        }
        self.forget();
        self.finish_unit_exit(st.then(1, straight(step.pc)), u, self.region.units[u].end, after);
    }

    /// The end of a path through unit `u` under the key `cur`: the native loop back, the region edges,
    /// then the chain or the exit. Ends in a jump, or runs into the unit `after` when that is placed next.
    fn finish_unit_exit(&mut self, mut st: St, u: usize, cur: Key, after: Option<usize>) {
        let region = self.region;
        let unit = &region.units[u];
        self.e.set_fr_bank(bank_of(cur));
        let const_pc = st.const_pc();
        if let Some(j) = unit_loop_head(unit)
            && (const_pc.is_none() || const_pc == Some(unit.steps[j].pc))
        {
            if let Some(pc) = const_pc {
                // Only a used-up budget or a stop goes on.
                let edge = region.target(pc, cur).map(|to| Edge { to, pc: None, site: self.site(SITE_EDGE) });
                let no_loop = self.way_out(st, cur, edge, None);
                return self.loop_back(st, u, unit.steps[j].pc, no_loop);
            }
            let no_loop = self.e.label();
            self.loop_back(st, u, unit.steps[j].pc, no_loop);
            self.e.bind(no_loop);
        }
        if let Some(pc) = const_pc {
            if let Some(to) = region.target(pc, cur) {
                self.settle_counts(&mut st);
                let edge = Edge { to, pc: None, site: self.site(SITE_EDGE) };
                let fail = self.way_out(st, cur, None, None);
                return self.edge(edge, st, fail, after);
            }
        } else {
            for pc in region.end_candidates(u) {
                let Some(to) = region.target(pc, cur) else {
                    continue;
                };
                self.settle_counts(&mut st);
                let fail = self.e.label();
                let edge = Edge { to, pc: Some(pc), site: self.site(SITE_EDGE) };
                self.edge(edge, st, fail, None);
                self.e.bind(fail);
            }
        }
        let exit = self.site(SITE_EXIT);
        self.leave_chain(st, cur, exit);
    }

    /// The native loop test at the end of unit `u`: when the CPU's PC is `target` (the start of the
    /// loop's head step), another pass fits the budgets of the run and `target` is not
    /// a stop, add the counts and jump to the loop: its head when `st` has the fields in memory, else
    /// the steady copy that starts from them; otherwise jump to `no_loop` with `st` untouched.
    fn loop_back(&mut self, st: St, u: usize, target: u32, no_loop: Label) {
        if st.const_pc() != Some(target) {
            self.e.load_cpu(V::S(0), PC);
            self.e.branch(Cond::Ne, V::S(0), V::Imm(target), no_loop);
        }
        self.cycles_fit(st.cycles + self.margin, no_loop);
        self.stop_test(target, no_loop);
        let mut taken = st;
        self.settle_counts(&mut taken);
        let spot = self.e.places();
        let (head, to) = match taken.meta {
            Meta::Mem => self.loop_heads[u].clone().unwrap_or_else(|| unreachable!("the loop head is emitted first")),
            meta @ Meta::Known { .. } => self.steady_label(u, meta),
            Meta::Head { .. } => {
                self.fail("a loop back from a unit head before its first step".to_owned());
                return;
            }
        };
        if let Some((to, _)) = &to {
            self.e.go_to(to);
        }
        self.e.jump(head);
        self.e.set_places(spot);
    }

    /// The test of the region edge to unit `to` from `st`: when `pc` is given the
    /// CPU's PC (in memory) must be it, and the unit must fit the budgets of the run. Taken, store
    /// what the head needs of `st` (see [`Meta::Head`]: `last_pc` when the head's first step may run
    /// on the helper, nothing else) and jump to the unit's head; otherwise jump to `fail`, where
    /// `st` (its counts settled) is as it was. Region edges have no stop test. `after` is the unit placed
    /// next, which needs no jump.
    fn edge(&mut self, Edge { to, pc, site }: Edge, st: St, fail: Label, after: Option<usize>) {
        if let Some(pc) = pc {
            self.e.load_cpu(V::S(0), PC);
            self.e.branch(Cond::Ne, V::S(0), V::Imm(pc), fail);
        }
        self.cycles_fit(self.margin, fail);
        self.bump(site);
        match st.meta {
            Meta::Known { last_pc, .. } if self.head_reads[to] => self.e.store_ctx(CTX_LAST_PC, V::Imm(last_pc)),
            Meta::Head { .. } => self.fail("a region edge from a unit head before its first step".to_owned()),
            _ => {}
        }
        let spot = self.e.places();
        self.e.go_home();
        if after != Some(to) {
            self.e.jump(self.heads[to]);
        }
        self.e.set_places(spot);
    }

    /// Leave the unit for the CPU's PC under `key`: store the run state and chain to the linked block when
    /// the budgets allow, at once if the jump table has it, else through the shared search with all the
    /// state stored, which may leave the run. `site` is its counter site.
    fn leave_chain(&mut self, mut st: St, key: Key, site: usize) {
        self.store_state(&mut st, false);
        self.bump(site);
        self.e.go_home();
        let no_jump = self.e.label();
        self.chain(key, st.const_pc(), no_jump);
        self.e.bind(no_jump);
        self.store_tail_meta(st);
        let at = self.search_at(key);
        self.e.jump(at);
    }

    /// Jump to `stop` when the stop bit of `pc` is set: bit `(pc >> 1) & (STOP_BITS - 1)` of
    /// `BlockCtx::stops`. Uses `S(1)` and `S(2)`.
    fn stop_test(&mut self, pc: u32, stop: Label) {
        let bit = (pc >> 1) & (STOP_BITS as u32 - 1);
        self.e.load_ctx64(V::S(1), CTX_STOPS);
        self.e.branch_bits(V::S(1), (bit >> 3) as i32, 1 << (bit & 7), stop);
    }

    /// The chain: jump to the block at the CPU's PC under `key` if the jump table has it (see
    /// `runtime::jump_slot`) and `cycles + margin < cycle_limit`; else jump to `no_jump`. `pc` is the CPU's
    /// PC when known at compile time; otherwise it is read from `cpu.pc`, where the state is stored.
    fn chain(&mut self, key: Key, pc: Option<u32>, no_jump: Label) {
        let e = &mut self.e;
        // The entry's address goes to S(1).
        let at = if let Some(pc) = pc {
            e.load_ctx64(V::S(1), CTX_JUMPS);
            let at = 16 * jump_slot(pc) as i32;
            e.branch_word(4, V::S(1), at + offset_of!(Link, pc) as i32, pc, false, no_jump);
            at
        } else {
            const { assert!(jump_slot(0x2468_ACE2) == ((0x2468_ACE2 ^ 0x24_68AC) & (2 * DIRECT_SLOTS - 2)) / 2) };
            e.load_cpu(V::S(0), PC);
            e.alu(Alu::Shr, V::S(1), V::S(0), V::Imm(8));
            e.alu(Alu::Xor, V::S(1), V::S(1), V::S(0));
            e.alu(Alu::And, V::S(1), V::S(1), V::Imm(2 * DIRECT_SLOTS as u32 - 2));
            e.load_ctx64(V::S(2), CTX_JUMPS);
            e.add_index64(V::S(1), V64::S(2), V::S(1), 3);
            e.load_mem(4, V::S(2), V::S(1), offset_of!(Link, pc) as i32);
            e.branch(Cond::Ne, V::S(2), V::S(0), no_jump);
            0
        };
        // The key is in bits 0..8 of `key_steps`, its first byte.
        e.branch_word(1, V::S(1), at + offset_of!(Link, key_steps) as i32, u32::from(key.bits()), false, no_jump);
        self.cycles_fit(self.margin, no_jump);
        self.count_chain();
        self.e.load_mem(8, V::S(0), V::S(1), at + offset_of!(Link, func) as i32);
        self.e.jump_to(V::S(0));
    }

    /// Count a chain taken when profiling. Uses `S(0)`.
    fn count_chain(&mut self) {
        if self.counters != 0 {
            self.e.load_ctx64(V::S(0), CTX_CHAINS);
            self.e.add64(V::S(0), V64::S(0), 1);
            self.e.store_ctx64(CTX_CHAINS, V::S(0));
        }
    }

    /// The shared search for the block at the CPU's PC under `key`, all the state stored: the stop test
    /// of the PC, the slot `((pc >> 1) ^ (pc >> 13) ^ key) & (DIRECT_SLOTS - 1)`, its chain-attempt counter
    /// when `hot` is set (reaching `hot` leaves), then the link must be the block at the PC under `key`,
    /// linked, with `cycles + margin < cycle_limit`: jump to it. Anything else leaves the run.
    fn search(&mut self, key: Key) {
        let k = u32::from(key.bits());
        let no_chain = self.e.label();
        let e = &mut self.e;
        // The stop bit.
        e.load_cpu(V::S(0), PC);
        e.alu(Alu::Shr, V::S(0), V::S(0), V::Imm(1));
        e.alu(Alu::And, V::S(0), V::S(0), V::Imm(STOP_BITS as u32 - 1));
        e.alu(Alu::Shr, V::S(2), V::S(0), V::Imm(3));
        e.load_ctx64(V::S(1), CTX_STOPS);
        e.add_index64(V::S(1), V64::S(1), V::S(2), 0);
        e.load_mem(1, V::S(2), V::S(1), 0);
        e.alu(Alu::And, V::S(1), V::S(0), V::Imm(7));
        e.alu(Alu::Shr, V::S(2), V::S(2), V::S(1));
        e.alu(Alu::And, V::S(2), V::S(2), V::Imm(1));
        e.branch(Cond::Ne, V::S(2), V::Imm(0), no_chain);
        // The link's address goes to S(1).
        e.load_cpu(V::S(0), PC);
        e.alu(Alu::Shr, V::S(1), V::S(0), V::Imm(1));
        e.alu(Alu::Shr, V::S(2), V::S(0), V::Imm(13));
        e.alu(Alu::Xor, V::S(1), V::S(1), V::S(2));
        e.alu(Alu::Xor, V::S(1), V::S(1), V::Imm(k));
        e.alu(Alu::And, V::S(1), V::S(1), V::Imm(DIRECT_SLOTS as u32 - 1));
        self.cycles_fit(self.margin, no_chain);
        let e = &mut self.e;
        e.mov(V::S(3), V::S(1));
        e.load_ctx64(V::S(2), CTX_LINKS);
        e.add_index64(V::S(1), V64::S(2), V::S(1), 4);
        e.load_cpu(V::S(0), PC);
        e.load_mem(4, V::S(2), V::S(1), offset_of!(Link, pc) as i32);
        e.branch(Cond::Ne, V::S(2), V::S(0), no_chain);
        // The key is in bits 0..8 of `key_steps`, its first byte.
        e.branch_word(1, V::S(1), offset_of!(Link, key_steps) as i32, k, false, no_chain);
        if let Some(hot) = self.hot {
            self.e.load_ctx64(V::S(2), CTX_LINK_HITS);
            self.e.mov(V::S(0), V::S(3));
            self.e.add_index64(V::S(2), V64::S(2), V::S(0), 3);
            self.count_attempt(hot, no_chain);
        }
        self.count_chain();
        self.e.load_mem(8, V::S(0), V::S(1), offset_of!(Link, func) as i32);
        self.e.branch64(Cond::Eq, V64::S(0), V64::Imm(0), no_chain);
        self.e.jump_to(V::S(0));
        self.e.bind(no_chain);
        self.e.leave();
    }

    /// Add one to the chain-attempt counter at the address in `S(2)`, and jump to `no_chain` when it
    /// reaches `hot`. Uses `S(0)` and `S(2)`.
    fn count_attempt(&mut self, hot: u64, no_chain: Label) {
        let e = &mut self.e;
        e.load_mem(8, V::S(0), V::S(2), 0);
        e.add64(V::S(0), V64::S(0), 1);
        e.store_mem64(V::S(2), 0, V::S(0));
        if let Ok(h) = u32::try_from(hot) {
            e.branch64(Cond::Eq, V64::S(0), V64::Imm(h), no_chain);
        } else {
            e.mov64(V::S(2), hot);
            e.branch64(Cond::Eq, V64::S(0), V64::S(2), no_chain);
        }
    }

    /// `LDC Rm,SR` as the last, non-delayed step of a unit in privileged mode (see
    /// `inline::InlineEmitter::emit_ldc_sr_fast`): when MD, RB and FD keep their values, SR and T take
    /// the new value inline and the unit ends as usual, except that the run leaves when the new BL and
    /// IMASK let the pending interrupt in (`BlockCtx::irq`, which cannot change inside a run: the
    /// devices move only at its end or in a device access, which ends it). Any change of those bits
    /// runs the step on the helper from its start and leaves the run.
    fn ldc_sr_fast(&mut self, st: &mut St, step: StepInfo, u: usize, i: usize) {
        let rm = V::G(Gr::R(n(step.raw) as u8));
        self.need(u, i, ldc_sr_uses(step.raw));
        let slow = self.slow(*st, step, self.region.units[u].keys[i]);
        self.define(u, i, ldc_sr_uses(step.raw));
        let e = &mut self.e;
        e.alu(Alu::And, V::S(0), rm, V::Imm(sr::VALID));
        e.load_cpu(V::S(1), SR);
        e.alu(Alu::Xor, V::S(2), V::S(1), V::S(0));
        e.alu(Alu::And, V::S(2), V::S(2), V::Imm(sr::MD | sr::RB | sr::FD));
        e.branch(Cond::Ne, V::S(2), V::Imm(0), slow);
        e.store_cpu(SR, V::S(0));
        e.alu(Alu::And, V::G(Gr::T), V::S(0), V::Imm(1));
        *st = st.then(1, straight(step.pc));
        let e = &mut self.e;
        e.alu(Alu::And, V::S(0), V::S(0), V::Imm(sr::IMASK | sr::BL));
        e.load_ctx(V::S(1), CTX_IRQ);
        let unmasked = self.exit_to(*st);
        self.e.branch(Cond::Ult, V::S(0), V::S(1), unmasked);
    }
}

/// The FR bank the steps under `key` see.
fn bank_of(key: Key) -> u8 {
    key.bits() >> 2 & 1
}

/// The registers the inline `LDC Rm,SR` (raw `raw`) uses: the bank bits stay, so R0-R7 do.
fn ldc_sr_uses(raw: u16) -> Footprint {
    Footprint { read: Reg::r(n(raw)).bit(), write: Reg::T.bit() }
}

/// The register accesses ahead of each step of `unit`, and after its last one (see [`Look`]).
fn looks(unit: &Unit) -> Vec<Look> {
    let len = unit.steps.len();
    let uses = |(i, (&step, &key)): (usize, (&StepInfo, &Key))| {
        let op = decode(step.raw);
        let fp = if i + 1 == len && !step.delayed && op == Op::LdcSr && Mode::of(key).md {
            ldc_sr_uses(step.raw)
        } else if hand_plan(step, key).is_some() || (i + 1 < len && matches!(op, Op::Bt | Op::Bf)) {
            of_inline(step, key)
        } else {
            return None;
        };
        Some((fp.read, fp.write))
    };
    let steps: Vec<_> = unit.steps.iter().zip(&unit.keys).enumerate().map(uses).collect();
    Look::unit(&steps, unit_loop_head(unit), HostEmitter::homes(bank_of(unit.end)))
}

/// Whether the first step of unit `u` of `region` may run on the helper from the unit's head (a
/// memory miss, a step that is not inline, the slow path of LDC SR): the helper's device sync
/// (`runtime::Env::step`) reads `ctx.last_pc`, the previous step's PC, before the step sets it, so
/// a region edge into the unit must store it (see [`Meta::Head`]). False only where the first step
/// has no helper path: an inline step without a memory access (a literal-pool load folded to its
/// constant included), or a BT or BF that does not end the unit.
fn head_reads_last_pc(region: &Region, u: usize) -> bool {
    let unit = &region.units[u];
    let (Some(&step), Some(&key)) = (unit.steps.first(), unit.keys.first()) else { return true };
    let op = decode(step.raw);
    if unit.steps.len() > 1 && matches!(op, Op::Bt | Op::Bf) {
        return false;
    }
    match hand_plan(step, key) {
        Some(Plan::Simple(op)) if op != Op::LdcSr => {
            lower_mem::is_mem(op) && lower_mem::pool_value(&unit.pool, op, step.pc, step.raw).is_none()
        }
        _ => true,
    }
}

/// Whether the memory checks use the tracking (see the module docs); a test switch turns it off.
fn hoisting() -> bool {
    #[cfg(test)]
    let on = !super::NO_HOIST.with(Cell::get);
    #[cfg(not(test))]
    let on = true;
    on
}

/// What the helper call of `step` under `key` saves: the pinned registers its footprint
/// (`footprint.rs`) reads or writes, the FR registers in the row of the key's bank, and those again
/// from the row `cpu.fpscr` selects after a step that may change the bank (FRCHG, LDS and LDS.L to
/// FPSCR, or any step that may raise). A test switch saves everything.
fn saves(step: StepInfo, key: Key) -> Saves {
    #[cfg(test)]
    if super::NO_NARROW.with(Cell::get) {
        return Saves::ALL;
    }
    let fp = Footprint::of_step(step, key);
    let bank_op = |op: Op| matches!(op, Op::Frchg | Op::LdsFpscr | Op::LdsLFpscr);
    let bank_changes =
        fp == Footprint::FULL || bank_op(decode(step.raw)) || (step.delayed && bank_op(decode(step.slot)));
    let gr = |m: u64| (m & u64::from(ALL_GR)) as u32;
    Saves { stored: gr(fp.read | fp.write), reloaded: gr(fp.write), bank: Some(Mode::of(key).bank as u8), bank_changes }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use sh4::cpu::{fpscr, sr};

    use super::{compile, hand_plan};
    use crate::Key;
    use crate::discover::StepInfo;
    use crate::region::Region;

    /// Whether the A64 instruction word `w` is a fused multiply-add of any form: FMADD, FMSUB,
    /// FNMADD and FNMSUB (scalar, any precision), and FMLA and FMLS on single or double precision
    /// (vector, and by element, vector or scalar).
    fn is_fused(w: u32) -> bool {
        w & 0xFF00_0000 == 0x1F00_0000 || w & 0xBF20_FC00 == 0x0E20_CC00 || w & 0xAF00_B400 == 0x0F00_1000
    }

    /// The emitted code of a block holding every FPU instruction the hand backend lowers, FMAC on
    /// two register sets among them, contains no fused multiply-add, in every FPSCR mode the
    /// instructions are inline in. FMAC must round twice (f64 product, f64 sum, then f32); a fused
    /// f64 multiply-add gives the same bits as the twice-rounded sum on the runtime test's operands,
    /// so this static check is what rules it out.
    #[test]
    fn emitted_fp_code_has_no_fused_multiply_add() {
        // The scanner knows the forms: fmadd s0,s1,s2,s3; fmadd d; fmsub; fnmadd; fnmsub;
        // fmla v0.4s; fmls v0.4s; fmla v0.4s by element; fmls by element; fmla s0 by element.
        for w in [
            0x1F02_0C20,
            0x1F42_0C20,
            0x1F02_8C20,
            0x1F22_0C20,
            0x1F22_8C20,
            0x4E22_CC20,
            0x4EA2_CC20,
            0x4F82_1020,
            0x4F82_5020,
            0x5F82_1020,
        ] {
            assert!(is_fused(w), "{w:#010x}");
        }
        // ... and not the unfused ones FMAC uses: fadd s, fmul s, fmul d, fadd d, fcvt d,s, fcvt s,d.
        for w in [0x1E22_2820, 0x1E22_0820, 0x1E61_0800, 0x1E62_2800, 0x1E22_C020, 0x1E62_4000] {
            assert!(!is_fused(w), "{w:#010x}");
        }
        let raws: [u16; 26] = [
            0xF120, // fadd fr2,fr1
            0xF121, // fsub
            0xF122, // fmul
            0xF123, // fdiv
            0xF21E, // fmac fr0,fr1,fr2
            0xFEDE, // fmac fr0,fr13,fr14
            0xF124, // fcmp/eq
            0xF125, // fcmp/gt
            0xF15D, // fabs fr1
            0xF14D, // fneg fr1
            0xF12D, // float fpul,fr1
            0xF13D, // ftrc fr1,fpul
            0xF18D, // fldi0 fr1
            0xF19D, // fldi1 fr1
            0xF11D, // flds fr1,fpul
            0xF10D, // fsts fpul,fr1
            0xF12C, // fmov fr2,fr1
            0x415A, // lds r1,fpul
            0x015A, // sts fpul,r1
            0x016A, // sts fpscr,r1
            0xF148, // fmov.s @r4,fr1
            0xF14A, // fmov.s fr4,@r1
            0xFBFD, // frchg
            0xF3FD, // fschg
            0xF3FD, // fschg
            0xFBFD, // frchg
        ];
        for f in [0, fpscr::DN, fpscr::FR, fpscr::SZ, fpscr::DN | fpscr::FR | fpscr::SZ] {
            let key = Key::of(sr::MD, f);
            let mut steps: Vec<StepInfo> = raws
                .iter()
                .enumerate()
                .map(|(i, &raw)| StepInfo { pc: 0x0001_0000 + 2 * i as u32, raw, delayed: false, slot: 0 })
                .collect();
            steps.push(StepInfo { pc: 0x0001_0000 + 2 * raws.len() as u32, raw: 0xAFFE, delayed: true, slot: 0x0009 });
            let region = Region::single(0x0001_0000, key, steps.clone());
            for (step, &k) in steps.iter().zip(&region.units[0].keys) {
                assert!(hand_plan(*step, k).is_some(), "{:04x} is not inline with FPSCR {f:#x}", step.raw);
            }
            let code = compile(&region, None, false, false).expect("the block compiles");
            let words: Vec<u32> = code.bytes.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
            let fused: Vec<String> = words.iter().filter(|&&w| is_fused(w)).map(|w| format!("{w:#010x}")).collect();
            assert!(fused.is_empty(), "fused multiply-adds with FPSCR {f:#x}: {fused:?}");
            // FMAC's f64 multiply (fmul d0, d0, d1) is there: the scan saw the FP code.
            assert!(words.contains(&0x1E61_0800), "no FMAC in the code with FPSCR {f:#x}");
        }
    }
}
