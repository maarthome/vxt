//! Exact skipping of idle loops.
//!
//! A loop is idle when one iteration, from its head `H` back to `H`, leaves the machine exactly
//! as it found it and reads nothing that can change before the next device event. Then every
//! following iteration repeats the same instructions with the same results, so the machine may
//! advance over whole iterations at once: clock, step and retired counts, and the devices, move
//! by the iteration's cycles, steps and instructions times the count. Nothing else is observable,
//! so a skipped run and an executed run are indistinguishable.
//!
//! Detection has two stages.
//!
//! 1. A candidate: the CPU reaches a head with the same register state as at its previous visit
//!    (the interpreter sees every backward branch; the JIT dispatcher sees every block entry).
//!    Candidates are cheap to find, so most are not idle; a rejected head backs off exponentially,
//!    and the back-off restarts when a proof succeeds ([`Detector::accepted_at`]).
//! 2. Proof: the candidate iteration is executed once for real, through a recording bus
//!    ([`Recorder`]). It is accepted only when all of these hold ([`check`] and the machine):
//!    - (a) the architectural CPU state at the end equals the state at the start
//!      ([`sh4::Cpu::same_architectural_state`]); the retired counter is not part of it;
//!    - (b) no store reached a device or the CCN registers: every store is to RAM, and the CPU
//!      issued no P4 store at all (`Cpu::store_ops` unchanged);
//!    - (c) the net effect on RAM is nothing: every byte the iteration stored holds its value from
//!      before the iteration (an intermediate store may change a byte, as a stack slot reused at
//!      two depths does, if the final value is the same);
//!    - (d) every load is from RAM, from flash, or from a register whose value cannot change
//!      between events ([`crate::Board::read_is_stable`]; no `SoC` register is classified stable
//!      yet, so a load from one rejects the loop);
//!    - (e) no interrupt was accepted during the iteration, and none is pending and unmasked at its
//!      end (the CPU takes it before the next instruction, so the next iteration would differ;
//!      the machine checks this with `Machine::interrupt_would_be_taken`).
//!
//! The iteration is a function of the start state: registers, the RAM it reads, and the device
//! reads, which are the same at every repetition by (c) and (d). Devices change only at events
//! (timer underflow, IRL raise, DMA completion, serial injection, panel reply), which the caller's
//! event cap bounds, so the skip stops strictly before the first one. Within that window the only
//! device effect is the clock, which the machine advances as a whole (`Machine::jump`).
//!
//! DREQ-paced DMA frames are the one kind of event that may fall inside a proven loop without
//! ending the skip. A frame moves one unit per paced channel, and the unit touches no CPU-visible
//! state except memory. So a frame is *quiet* for the loop when no channel reaches TE in it, the
//! destination of its ch0 unit is neither read nor written by the iteration, and the source of its
//! ch1 unit is not written by it (see [`Footprint`] and `Board::quiet_horizon`). The skip then runs
//! through quiet frames, which the machine advances as it advances any clock span, and stops
//! before the first other one.
//!
//! Proof reuse. The same loop is proven again and again, with the same result. An accepted proof
//! is therefore kept as a [`CachedProof`] (per head): the start state, the iteration's PCs, cycle
//! ends and counts, its [`Footprint`] (every instruction fetch included, the slot of a delayed
//! branch too), and a copy of every RAM byte in the footprint. The next time the machine reaches
//! the head, the proof applies when every stored byte still equals the RAM, no interrupt would be
//! taken, and the CPU state equals the stored start state except for parts the iteration provably
//! does not depend on. From the opcodes of its steps (read from the stored bytes; see
//! [`sh4::Effects`]) the proof knows the general registers the iteration reads before writing
//! them (`live_in`), the ones it writes, and whether it touches the FPU state (`fr`, `fpul`,
//! `fpscr`), `ssr`/`spc`/`sgr`/`dbr`, or (through a CCN load) the CCN event registers. A general
//! register outside `live_in` may differ, and so may those other groups when untouched (the CCN
//! event registers only when `ssr`..`dbr` are untouched too). `sr`, the other register bank and
//! everything else are always compared. An iteration with an instruction the classification
//! does not cover (SR writes, RTE, banked registers, TRAPA, SLEEP, illegal opcodes), one that
//! raised an exception or stored into its own code, or one that started asleep, is *strict*: it
//! applies only to an equal start state.
//!
//! This is exact. An accepted iteration is a function of its live-in registers, the compared
//! fields and the bytes it reads, fetches and stores (by (c) its stores leave every byte as it
//! found them); these are equal, so it computes the same values. Fields it neither reads nor
//! writes keep their values, and fields it writes end where the proof's iteration ended them: at
//! the proof's start values. So after a reuse that skips at least one iteration the machine sets
//! every written register to its start value ([`CachedProof::restore_written`]), which is what
//! executing the iterations would have left. A proof whose footprint has any byte outside RAM
//! (flash, say) is never kept. The skip itself is unchanged: the same event cap and the same count
//! of whole iterations before it, so no event falls inside the window. A proof that does not
//! apply, or leaves no whole iteration before the next event, falls back to executing and proving
//! the iteration.

use std::collections::BTreeMap;

use sh4::{Cpu, MayDiffer};

use crate::board::{Board, Region};

/// Number of loop-head records kept; power of two so the head address indexes by mask.
const SLOTS: usize = 256;

/// Cached proofs retained per head slot (LRU, most recently matched first).
const MAX_PROOFS_PER_SLOT: usize = 8;

/// Consecutive visits at the same loop head with changing registers before the JIT suppresses its
/// automatic loop stop (active compute loop rather than an idle loop).
const SUPPRESS_AFTER_CHANGED: u8 = 8;

/// Outcome of [`Detector::candidate_or_suppress`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Candidate {
    /// Not a candidate; continue normal execution.
    No,
    /// Same register state as previous visit and not backing off: observe and try to skip.
    Yes,
    /// Active compute loop (repeatedly changing state at this PC): suppress its automatic JIT stop.
    Suppress,
}

/// Longest iteration (in steps) that is observed. Longer loops are left to execute normally.
pub const MAX_ITERATION_STEPS: u64 = 4096;

/// Candidate visits skipped after a rejection, doubling per rejection up to `2^MAX_BACKOFF`.
const MAX_BACKOFF: u32 = 12;

/// Steps between two searches for an idle loop that compiled code runs without a stop.
const SEARCH_EVERY: u64 = 1 << 23;

/// Blocks run one at a time in a search: enough to pass a loop of half as many blocks twice.
const SEARCH_BLOCKS: u32 = 64;

/// When to look for an idle loop whose head is no stop of the compiled code (its stop was suppressed
/// while the loop was active, or the loop goes on inside a region). Such a loop only shows itself when a
/// run happens to end at its head twice in a row, so now and then a few runs end after every block.
#[derive(Clone, Copy, Debug, Default)]
pub struct Search {
    /// Steps run since the last search.
    steps: u64,
    /// Blocks left in this search.
    blocks: u32,
}

impl Search {
    /// Whether the next run is to end after one block.
    #[must_use]
    pub fn active(&self) -> bool {
        self.blocks > 0
    }

    /// Count a run of `steps` steps.
    pub fn ran(&mut self, steps: u64) {
        self.blocks = self.blocks.saturating_sub(1);
        self.steps += steps;
        if self.steps >= SEARCH_EVERY {
            *self = Self { steps: 0, blocks: SEARCH_BLOCKS };
        }
    }
}

/// The CPU state that a loop iteration can read or change, apart from memory. The cheap
/// candidate test compares these; the observation compares the full architectural state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Regs {
    r: [u32; 16],
    bank: [u32; 8],
    /// SR, GBR, VBR, SSR, SPC, SGR, DBR, MACH, MACL, PR, PC, FPSCR, FPUL.
    misc: [u32; 13],
    fr: [[u32; 16]; 2],
}

impl Regs {
    fn of(c: &Cpu) -> Self {
        Self {
            r: c.r,
            bank: c.r_bank,
            misc: [
                c.sr, c.gbr, c.vbr, c.ssr, c.spc, c.sgr, c.dbr, c.mach, c.macl, c.pr, c.pc, c.fpscr, c.fpul,
            ],
            fr: c.fr,
        }
    }

    #[inline]
    fn matches(&self, c: &Cpu) -> bool {
        self.r == c.r
            && self.misc
                == [c.sr, c.gbr, c.vbr, c.ssr, c.spc, c.sgr, c.dbr, c.mach, c.macl, c.pr, c.pc, c.fpscr, c.fpul]
            && self.bank == c.r_bank
            && self.fr == c.fr
    }

    #[inline]
    fn fill_from(&mut self, c: &Cpu) {
        self.r = c.r;
        self.bank = c.r_bank;
        self.misc = [c.sr, c.gbr, c.vbr, c.ssr, c.spc, c.sgr, c.dbr, c.mach, c.macl, c.pr, c.pc, c.fpscr, c.fpul];
        self.fr = c.fr;
    }
}

/// The last visit of one loop head.
#[derive(Clone, Copy, Debug, Default)]
struct Visit {
    /// Epoch at which this slot was last filled (matches `Detector::epoch` when valid).
    epoch: u64,
    pc: u32,
    regs: Regs,
    /// Rejections so far at this head (sets the back-off).
    rejects: u32,
    /// Candidate visits still to ignore after a rejection.
    quiet: u32,
    /// Consecutive visits at `pc` whose registers differed from the previous visit.
    changed_streak: u8,
    stores: u64,
    devices: u64,
    cycles: u64,
    retired: u64,
    /// Identical pure iterations seen after this visit (profiling).
    repeats: u32,
}

/// Profile of one loop head (`--idle-profile`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoopStat {
    /// Identical iterations with no memory change and no device access.
    pub iterations: u64,
    /// Instructions executed in those iterations.
    pub instructions: u64,
    /// Instructions executed in every iteration whose register state repeated the previous visit,
    /// whatever its memory effects.
    pub repeat_instructions: u64,
    /// Repeats of the register state whose iteration changed memory (a store that changed a value).
    pub repeat_with_memory_write: u64,
    /// Repeats of the register state whose iteration accessed a device.
    pub repeat_with_device: u64,
    /// Visits whose register state changed since the previous visit.
    pub changed: u64,
    /// Address of the last backward branch that closed one of the iterations.
    pub back_edge: u32,
}

/// Counts of the skipper, for reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Candidate iterations executed for proof.
    pub observed: u64,
    /// Proofs that succeeded.
    pub accepted: u64,
    /// Proofs that failed, by reason.
    pub rejected: [u64; 5],
    /// Whole iterations skipped.
    pub skipped_iterations: u64,
    /// Skips that reused a proof instead of executing one.
    pub cached: u64,
    /// DSP frames run inside skips (quiet frames that did not end a skip).
    pub quiet_frames: u64,
}

/// Why an observed iteration was not accepted. Indexes [`Stats::rejected`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reject {
    /// The architectural state at the end differs from the start, or the iteration did not
    /// return to its head within [`MAX_ITERATION_STEPS`] steps.
    State = 0,
    /// A store reached a device, or the CPU issued a P4 store (`CCN`, store queue, `SoC`).
    Store = 1,
    /// A load reads a device register that is not stable between events.
    Load = 2,
    /// A RAM byte the iteration stored holds a different value afterwards.
    Net = 3,
    /// An interrupt was accepted during the iteration, or is pending and unmasked when it ends.
    Acknowledge = 4,
}

/// Loop-head bookkeeping. Transient: never serialised.
#[derive(Debug)]
pub struct Detector {
    slots: Vec<Visit>,
    /// Current visit epoch; incremented on [`Detector::reset`] for O(1) invalidation.
    epoch: u64,
    /// Accepted proofs per head slot (kept across [`Detector::reset`], up to `MAX_PROOFS_PER_SLOT`).
    #[allow(clippy::vec_box, reason = "CachedProof is ~650 B; boxing avoids memmove on LRU reorder")]
    cached: Vec<Vec<Box<CachedProof>>>,
    /// Per-head profile, filled only while profiling.
    pub profile: BTreeMap<u32, LoopStat>,
    /// Scratch buffers reused across `observe_and_skip` calls to avoid per-observation allocations.
    pub obs_scratch: Observation,
    /// Scratch PC trace reused across `observe_and_skip` calls.
    pub pcs_scratch: Vec<u32>,
    /// Scratch step-end cycle trace reused across `observe_and_skip` calls.
    pub ends_scratch: Vec<u64>,
    /// Skipper counts.
    pub stats: Stats,
}

impl Default for Detector {
    fn default() -> Self {
        Self {
            slots: vec![Visit::default(); SLOTS],
            epoch: 1,
            cached: vec![Vec::new(); SLOTS],
            profile: BTreeMap::new(),
            obs_scratch: Observation::default(),
            pcs_scratch: Vec::new(),
            ends_scratch: Vec::new(),
            stats: Stats::default(),
        }
    }
}

impl Detector {
    /// Forget every visit; called whenever the machine skips or an event may change the picture.
    pub fn reset(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
            for s in &mut self.slots {
                s.epoch = 0;
            }
        }
    }

    #[inline]
    fn slot(&mut self, pc: u32) -> &mut Visit {
        &mut self.slots[(pc as usize >> 1) & (SLOTS - 1)]
    }

    /// Whether any cached proof is stored for head `pc`.
    #[inline]
    #[must_use]
    pub fn has_cached(&self, pc: u32) -> bool {
        let i = (pc as usize >> 1) & (SLOTS - 1);
        self.cached[i].iter().any(|c| c.head == pc)
    }

    /// Take the first cached proof of head `pc` out of its slot, if there is one for that head.
    /// Give it back with [`Detector::keep`].
    pub fn take_cached(&mut self, pc: u32) -> Option<Box<CachedProof>> {
        let i = (pc as usize >> 1) & (SLOTS - 1);
        let pos = self.cached[i].iter().position(|c| c.head == pc)?;
        Some(self.cached[i].remove(pos))
    }

    /// Take a cached proof for `cpu.pc` that applies to `(cpu, board)` right now, if any.
    pub fn take_matching_cached(&mut self, cpu: &Cpu, board: &Board) -> Option<Box<CachedProof>> {
        let i = (cpu.pc as usize >> 1) & (SLOTS - 1);
        let pos = self.cached[i].iter().position(|c| c.applies(cpu, board))?;
        Some(self.cached[i].remove(pos))
    }

    /// If a cached proof for `head` already matches the exact execution shape (`pcs`, `ends`,
    /// `counts`, `code_gen`, no CCN reads/exceptions, and every bus access in `obs` is covered by
    /// the proof's footprint), update its `start` CPU state and `data_bytes` in place and move it
    /// to the front of the slot, returning a reference to its footprint (index 0 in the slot).
    /// Avoids `Footprint::of`, `coalesce`, `Uses::of`, and all allocations when only a volatile
    /// RAM counter changed.
    #[allow(clippy::too_many_arguments, reason = "matches CachedProof::build signature")]
    pub fn refresh_matching_cached(
        &mut self,
        head: u32,
        start: &Cpu,
        pcs: &[u32],
        ends: &[u64],
        (n, len, instructions): (u64, u64, u64),
        obs: &Observation,
        board: &Board,
        (ccn_reads, exceptions): (u64, u64),
    ) -> Option<Box<CachedProof>> {
        if ccn_reads != 0 || exceptions != 0 || start.is_sleeping() {
            return None;
        }
        let i = (head as usize >> 1) & (SLOTS - 1);
        let code_gen = board.code_gen();
        let slot = &mut self.cached[i];
        let pos = slot.iter().position(|c| {
            c.head == head
                && c.code_gen == code_gen
                && c.n == n
                && c.len == len
                && c.instructions == instructions
                && c.pcs.as_slice() == pcs
                && c.ends.as_slice() == ends
                && obs.log.iter().all(|a| {
                    let lo = crate::board::phys(a.addr);
                    c.fp.contains(lo, lo.wrapping_add(u32::from(a.size)), a.write)
                })
        })?;
        let mut proof = slot.remove(pos);
        for (lo, copy) in &mut proof.data_bytes {
            let Some(slice) = board.ram_slice(*lo, copy.len()) else {
                slot.insert(pos, proof);
                return None;
            };
            copy.copy_from_slice(slice);
        }
        proof.start.clone_from(start);
        Some(proof)
    }

    /// Store `proof` at the front of its head slot, keeping up to `MAX_PROOFS_PER_SLOT` proofs.
    pub fn keep(&mut self, proof: Box<CachedProof>) {
        let i = (proof.head as usize >> 1) & (SLOTS - 1);
        let slot = &mut self.cached[i];
        slot.insert(0, proof);
        if slot.len() > MAX_PROOFS_PER_SLOT {
            slot.pop();
        }
    }

    /// Record a visit of the head `cpu.pc` and say whether it is a candidate: the register state
    /// equals the state at the previous visit of the same head, and the head is not backing off.
    pub fn candidate(&mut self, cpu: &Cpu) -> bool {
        self.candidate_or_suppress(cpu) == Candidate::Yes
    }

    /// Like [`Detector::candidate`], but also returns [`Candidate::Suppress`] once when the same PC
    /// has been visited [`SUPPRESS_AFTER_CHANGED`] times in a row with changing registers.
    pub fn candidate_or_suppress(&mut self, cpu: &Cpu) -> Candidate {
        let pc = cpu.pc;
        let epoch = self.epoch;
        let slot = self.slot(pc);
        let same_pc = slot.epoch == epoch && slot.pc == pc;
        if same_pc && slot.regs.matches(cpu) {
            slot.changed_streak = 0;
            if slot.quiet > 0 {
                slot.quiet -= 1;
                return Candidate::No;
            }
            return Candidate::Yes;
        }
        if same_pc {
            slot.changed_streak = slot.changed_streak.saturating_add(1);
        } else {
            slot.changed_streak = 0;
        }
        slot.epoch = epoch;
        slot.pc = pc;
        slot.regs.fill_from(cpu);
        if slot.changed_streak == SUPPRESS_AFTER_CHANGED {
            Candidate::Suppress
        } else {
            Candidate::No
        }
    }

    /// The candidate at head `pc` was observed and not accepted: ignore the next few candidates
    /// of this head, more for each rejection.
    pub fn rejected_at(&mut self, pc: u32, why: Reject) {
        let _ = why;
        let slot = self.slot(pc);
        slot.rejects = (slot.rejects + 1).min(MAX_BACKOFF);
        slot.quiet = (1u32 << slot.rejects) - 1;
    }

    /// The candidate at head `pc` was proven idle: the back-off starts afresh, so that a rejection
    /// caused by an event (an interrupt in the observed iteration) does not silence the head for
    /// good.
    pub fn accepted_at(&mut self, pc: u32) {
        let slot = self.slot(pc);
        slot.rejects = 0;
        slot.quiet = 0;
    }

    /// Record a visit of loop head `cpu.pc`, reached by a backward branch from `from`, for the
    /// profile only. `stores` and `devices` count the CPU stores and the device accesses so far,
    /// `cycles` and `retired` the clock and instruction counts. With `profiling`, every identical
    /// pure iteration is counted in [`Detector::profile`].
    pub fn observe_profile(
        &mut self,
        cpu: &Cpu,
        (stores, devices): (u64, u64),
        cycles: u64,
        retired: u64,
        from: u32,
    ) {
        let pc = cpu.pc;
        let regs = Regs::of(cpu);
        let epoch = self.epoch;
        let slot = *self.slot(pc);
        let same_state = slot.epoch == epoch && slot.pc == pc && slot.regs == regs;
        if !(same_state && slot.stores == stores && slot.devices == devices) {
            let stat = self.profile.entry(pc).or_default();
            if same_state {
                stat.repeat_instructions += retired - slot.retired;
                stat.back_edge = from;
                if slot.stores == stores {
                    stat.repeat_with_device += 1;
                } else {
                    stat.repeat_with_memory_write += 1;
                }
            } else {
                stat.changed += 1;
            }
            *self.slot(pc) = Visit { epoch, pc, regs, stores, devices, cycles, retired, ..Visit::default() };
            return;
        }
        let iter_instr = retired - slot.retired;
        let target = self.slot(pc);
        target.repeats = target.repeats.saturating_add(1);
        target.cycles = cycles;
        target.retired = retired;
        let stat = self.profile.entry(pc).or_default();
        stat.iterations += 1;
        stat.instructions += iter_instr;
        stat.repeat_instructions += iter_instr;
        stat.back_edge = from;
    }
}

/// One bus access made by an interpreter step, as the recording bus saw it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Access {
    /// PC of the instruction that made the access.
    pub pc: u32,
    /// Address as the CPU passed it to the bus (physical, or P4).
    pub addr: u32,
    /// Width in bytes: 1, 2 or 4.
    pub size: u8,
    /// True for a store.
    pub write: bool,
    /// The value read or stored.
    pub value: u32,
    /// For a store into RAM: the value held there before the store. `None` otherwise.
    pub old: Option<u32>,
    /// Bus region of the address.
    pub region: Region,
}

/// What an observed iteration did, gathered by the [`Recorder`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Observation {
    /// Every bus access, in order.
    pub log: Vec<Access>,
    /// RAM bytes before each store, in write order (`(addr, before_byte)`). The first occurrence
    /// for each `addr` holds its pre-iteration value.
    pub undo: Vec<(u32, u8)>,
    /// Interrupts accepted during the iteration.
    pub acks: u32,
    /// First disqualifying condition seen during recording (enables immediate abort).
    pub failed: Option<Reject>,
}

/// A bus that forwards every access to the board and records it in an [`Observation`]. The board
/// sees exactly the accesses an unrecorded step would make.
pub struct Recorder<'a> {
    /// The board the accesses go to.
    pub board: &'a mut Board,
    /// Where the accesses are recorded.
    pub obs: &'a mut Observation,
}

impl Recorder<'_> {
    fn read(&mut self, addr: u32, size: u8, value: u32) {
        let region = self.board.region(addr);
        if self.obs.failed.is_none() && !self.board.read_is_stable(addr, size) {
            self.obs.failed = Some(Reject::Load);
        }
        self.obs.log.push(Access { pc: self.board.pc, addr, size, write: false, value, old: None, region });
    }

    fn write(&mut self, addr: u32, size: u8, value: u32) {
        let region = self.board.region(addr);
        let old = if matches!(region, Region::Sdram | Region::XtRam) {
            if let Some(slice) = self.board.ram_slice(addr, usize::from(size)) {
                for (i, &byte) in slice.iter().enumerate() {
                    self.obs.undo.push((addr + i as u32, byte));
                }
                let val = match size {
                    1 => u32::from(slice[0]),
                    2 => u32::from(u16::from_le_bytes([slice[0], slice[1]])),
                    _ => u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]),
                };
                Some(val)
            } else {
                None
            }
        } else {
            if self.obs.failed.is_none() {
                self.obs.failed = Some(Reject::Store);
            }
            None
        };
        self.obs.log.push(Access { pc: self.board.pc, addr, size, write: true, value, old, region });
    }
}

impl sh4::Bus for Recorder<'_> {
    fn read8(&mut self, addr: u32) -> u8 {
        let v = sh4::Bus::read8(self.board, addr);
        self.read(addr, 1, u32::from(v));
        v
    }
    fn read16(&mut self, addr: u32) -> u16 {
        let v = sh4::Bus::read16(self.board, addr);
        self.read(addr, 2, u32::from(v));
        v
    }
    fn read32(&mut self, addr: u32) -> u32 {
        let v = sh4::Bus::read32(self.board, addr);
        self.read(addr, 4, v);
        v
    }
    fn write8(&mut self, addr: u32, value: u8) {
        self.write(addr, 1, u32::from(value));
        sh4::Bus::write8(self.board, addr, value);
    }
    fn write16(&mut self, addr: u32, value: u16) {
        self.write(addr, 2, u32::from(value));
        sh4::Bus::write16(self.board, addr, value);
    }
    fn write32(&mut self, addr: u32, value: u32) {
        self.write(addr, 4, value);
        sh4::Bus::write32(self.board, addr, value);
    }
    fn pending_interrupt(&mut self) -> Option<(u8, u32)> {
        sh4::Bus::pending_interrupt(self.board)
    }
    fn acknowledge_interrupt(&mut self, intevt: u32) {
        self.obs.acks += 1;
        self.obs.failed = Some(Reject::Acknowledge);
        sh4::Bus::acknowledge_interrupt(self.board, intevt);
    }
}

/// The address ranges one observed iteration touched, physical and half-open, sorted and
/// coalesced. `reads` holds the loads and the instruction fetches, `writes` the stores.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Footprint {
    reads: Vec<(u32, u32)>,
    writes: Vec<(u32, u32)>,
}

impl Footprint {
    /// The footprint of an observed iteration whose steps started at `pcs`. A step that is a
    /// delayed branch (decoded from `board`'s RAM; any step whose code is not in RAM counts as one)
    /// also fetches its slot at `pc + 2`.
    #[must_use]
    pub fn of(obs: &Observation, pcs: &[u32], board: &Board) -> Self {
        let mut reads = Vec::with_capacity(obs.log.len() + pcs.len());
        let mut writes = Vec::new();
        for a in &obs.log {
            let lo = crate::board::phys(a.addr);
            let range = (lo, lo.wrapping_add(u32::from(a.size)));
            if a.write {
                writes.push(range);
            } else {
                reads.push(range);
            }
        }
        // A 16-bit instruction fetch, two for a delayed branch and its slot: a DMA write into the
        // loop's own code changes the loop.
        reads.extend(pcs.iter().map(|&pc| {
            let lo = crate::board::phys(pc);
            let delayed = board.ram_value(lo, 2).is_none_or(|raw| {
                let raw = raw as u16;
                sh4::effects(sh4::decode::decode(raw), raw).delayed
            });
            (lo, lo.wrapping_add(if delayed { 4 } else { 2 }))
        }));
        Self { reads: coalesce(reads), writes: coalesce(writes) }
    }

    /// A footprint from explicit ranges (`[lo, hi)`, any order, overlaps allowed).
    #[must_use]
    pub fn new(reads: &[(u32, u32)], writes: &[(u32, u32)]) -> Self {
        Self { reads: coalesce(reads.to_vec()), writes: coalesce(writes.to_vec()) }
    }

    /// Every range the iteration touched (loads, fetches and stores), sorted and coalesced.
    #[must_use]
    pub fn ranges(&self) -> Vec<(u32, u32)> {
        coalesce(self.reads.iter().chain(&self.writes).copied().collect())
    }

    /// Whether `[lo, hi)` overlaps a load, an instruction fetch or a store of the iteration.
    #[must_use]
    pub fn touches(&self, lo: u32, hi: u32) -> bool {
        overlaps(&self.reads, lo, hi) || overlaps(&self.writes, lo, hi)
    }

    /// Whether `[lo, hi)` overlaps a store of the iteration.
    #[must_use]
    pub fn stores_into(&self, lo: u32, hi: u32) -> bool {
        overlaps(&self.writes, lo, hi)
    }

    /// Whether `[lo, hi)` is entirely contained inside one coalesced range of `writes` (when
    /// `write` is true) or `reads` (when false).
    #[must_use]
    pub fn contains(&self, lo: u32, hi: u32, write: bool) -> bool {
        let ranges = if write { &self.writes } else { &self.reads };
        let i = ranges.partition_point(|&(_, end)| end <= lo);
        ranges.get(i).is_some_and(|&(a, b)| lo >= a && hi <= b)
    }

    /// Smallest address in `[lo, hi)` that overlaps a footprint range (reads or writes when
    /// `include_reads` is true, else writes only), or `None` if `[lo, hi)` is disjoint.
    #[must_use]
    pub fn first_overlap(&self, lo: u32, hi: u32, include_reads: bool) -> Option<u32> {
        let find = |ranges: &[(u32, u32)]| -> Option<u32> {
            let i = ranges.partition_point(|&(_, end)| end <= lo);
            let &(r_lo, _) = ranges.get(i)?;
            (r_lo < hi).then_some(r_lo.max(lo))
        };
        let w = find(&self.writes);
        if include_reads {
            match (find(&self.reads), w) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            }
        } else {
            w
        }
    }
}

/// Most RAM bytes a [`CachedProof`] keeps; a larger footprint is not cached.
const MAX_CACHED_BYTES: u32 = 4096;

/// An accepted proof, kept to skip the same loop again without executing it (see the module docs).
#[derive(Clone, Debug)]
pub struct CachedProof {
    head: u32,
    start: Cpu,
    /// General registers the iteration reads before it writes them (bit `i` for `Ri`).
    pub live_in: u16,
    /// General registers the iteration writes.
    pub written: u16,
    /// The parts of the CPU state that may differ from `start` for the proof to apply.
    pub may: MayDiffer,
    /// PC of each step of the iteration.
    pub pcs: Vec<u32>,
    /// Cycle at the end of each step, from the start of the iteration.
    pub ends: Vec<u64>,
    /// Steps per iteration.
    pub n: u64,
    /// Cycles per iteration.
    pub len: u64,
    /// Instructions retired per iteration.
    pub instructions: u64,
    /// What the iteration touched.
    pub fp: Footprint,
    /// RAM bytes of the footprint on non-marked (data) pages, checked on every reuse.
    data_bytes: Vec<(u32, Vec<u8>)>,
    /// RAM bytes of the footprint on marked code pages, skipped while `board.code_gen() == code_gen`.
    code_bytes: Vec<(u32, Vec<u8>)>,
    /// `Board::code_gen()` when this proof was built.
    code_gen: u64,
}

impl CachedProof {
    /// Keep the proof of an iteration that ran from `start` (its head is `start.pc`) and is
    /// accepted, with the RAM as it is now (the same as at the start of the iteration, by (c)).
    /// `ccn_reads` and `exceptions` are the CPU's counts of CCN register loads and exceptions
    /// during the iteration. `None` when a byte of the footprint is not RAM, or the footprint is
    /// too large.
    #[must_use]
    pub fn build(
        start: Cpu,
        pcs: Vec<u32>,
        ends: Vec<u64>,
        (n, len, instructions): (u64, u64, u64),
        fp: Footprint,
        board: &Board,
        (ccn_reads, exceptions): (u64, u64),
    ) -> Option<Self> {
        let mut total = 0u32;
        let mut bytes = Vec::new();
        for (lo, hi) in fp.ranges() {
            if hi <= lo {
                return None;
            }
            total += hi - lo;
            if total > MAX_CACHED_BYTES {
                return None;
            }
            let copy = board.ram_slice(lo, (hi - lo) as usize)?.to_vec();
            bytes.push((lo, copy));
        }
        let uses = Uses::of(&pcs, &fp, &bytes);
        let code_gen = board.code_gen();
        let mut data_bytes = Vec::new();
        let mut code_bytes = Vec::new();
        for (lo, copy) in bytes {
            let p0 = lo & !0xFFF;
            let p1 = (lo + copy.len() as u32 - 1) & !0xFFF;
            let mut all_code = true;
            let mut p = p0;
            while p <= p1 {
                if !board.is_code_page_marked(p) {
                    all_code = false;
                    break;
                }
                p = p.wrapping_add(0x1000);
                if p == 0 {
                    break;
                }
            }
            if all_code {
                code_bytes.push((lo, copy));
            } else {
                data_bytes.push((lo, copy));
            }
        }
        // An exception writes SSR, SPC, SGR and the CCN event registers whatever the instruction,
        // and a sleeping CPU executes nothing at its PC: both need the full comparison.
        let strict = uses.strict || exceptions > 0 || start.is_sleeping();
        let may = if strict {
            MayDiffer::NOTHING
        } else {
            MayDiffer {
                r: !uses.live_in,
                fpu: !uses.fpu,
                exc: !uses.exc,
                events: !uses.exc && ccn_reads == 0,
                bank: true,
                mac: !uses.mac,
                sq: !uses.pref,
            }
        };
        Some(Self {
            head: start.pc,
            start,
            live_in: uses.live_in,
            written: if strict { 0 } else { uses.written },
            may,
            pcs,
            ends,
            n,
            len,
            instructions,
            fp,
            data_bytes,
            code_bytes,
            code_gen,
        })
    }

    /// Whether the iteration would repeat from the machine now: the CPU state equals the start
    /// state except for the parts the iteration neither reads before writing nor touches (see
    /// [`CachedProof::may`] and the module docs), and every kept byte equals the RAM. (The
    /// interrupt check is the machine's.)
    #[must_use]
    pub fn applies(&self, cpu: &Cpu, board: &Board) -> bool {
        cpu.pc == self.head
            && cpu.same_state_except(&self.start, self.may)
            && self.data_bytes.iter().all(|(lo, copy)| board.ram_slice(*lo, copy.len()) == Some(copy.as_slice()))
            && (board.code_gen() == self.code_gen
                || self.code_bytes.iter().all(|(lo, copy)| board.ram_slice(*lo, copy.len()) == Some(copy.as_slice())))
    }

    /// After a reuse that skipped at least one whole iteration: set the registers the iteration
    /// writes to their values at the start of the proof, which is where executing the skipped
    /// iterations leaves them (see the module docs).
    pub fn restore_written(&self, cpu: &mut Cpu) {
        for i in 0..16 {
            if self.written & (1 << i) != 0 {
                cpu.r[i] = self.start.r[i];
            }
        }
    }
}

/// What the instructions of one iteration use, from their opcodes (see [`sh4::Effects`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools, reason = "independent state groups read or written by the loop")]
struct Uses {
    live_in: u16,
    written: u16,
    fpu: bool,
    exc: bool,
    mac: bool,
    pref: bool,
    strict: bool,
}

impl Uses {
    /// Walk the steps `pcs` of an iteration in order. The opcodes are read from `bytes` (the kept
    /// footprint bytes, which the reuse compares), so a step or slot whose code is not kept, or
    /// that the iteration itself stores into, makes the iteration strict. A delayed-branch step
    /// reads the registers of the branch and its slot before it writes those of either.
    fn of(pcs: &[u32], fp: &Footprint, bytes: &[(u32, Vec<u8>)]) -> Self {
        let code = |pc: u32| -> Option<sh4::Effects> {
            let lo = crate::board::phys(pc);
            if fp.stores_into(lo, lo.wrapping_add(2)) {
                return None;
            }
            let byte = |a: u32| {
                bytes.iter().find_map(|(start, copy)| copy.get(a.checked_sub(*start)? as usize).copied())
            };
            let raw = u16::from_le_bytes([byte(lo)?, byte(lo.wrapping_add(1))?]);
            Some(sh4::effects(sh4::decode::decode(raw), raw))
        };
        let mut u = Self::default();
        for &pc in pcs {
            let Some(mut e) = code(pc) else {
                u.strict = true;
                return u;
            };
            if e.delayed {
                let Some(slot) = code(pc.wrapping_add(2)) else {
                    u.strict = true;
                    return u;
                };
                e.reads |= slot.reads;
                e.writes |= slot.writes;
                e.fpu |= slot.fpu;
                e.exc |= slot.exc;
                e.mac |= slot.mac;
                e.pref |= slot.pref;
                e.strict |= slot.strict;
            }
            u.live_in |= e.reads & !u.written;
            u.written |= e.writes;
            u.fpu |= e.fpu;
            u.exc |= e.exc;
            u.mac |= e.mac;
            u.pref |= e.pref;
            u.strict |= e.strict;
        }
        u
    }
}

/// Sort and merge overlapping or adjacent `[lo, hi)` ranges.
fn coalesce(mut ranges: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    ranges.sort_unstable();
    let mut out: Vec<(u32, u32)> = Vec::with_capacity(ranges.len());
    for (lo, hi) in ranges {
        match out.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => out.push((lo, hi)),
        }
    }
    out
}

/// Whether `[lo, hi)` overlaps one of the sorted, coalesced `ranges`.
fn overlaps(ranges: &[(u32, u32)], lo: u32, hi: u32) -> bool {
    ranges.iter().any(|&(a, b)| lo < b && a < hi)
}

/// Check conditions (b) to (e) on one observed iteration. The architectural state (a) and the P4
/// store count are checked by the machine, which holds the CPU.
///
/// # Errors
/// The first condition that fails.
pub fn check(obs: &Observation, board: &Board) -> Result<(), Reject> {
    if obs.acks > 0 {
        return Err(Reject::Acknowledge);
    }
    if let Some(why) = obs.failed {
        return Err(why);
    }
    for a in &obs.log {
        if a.write {
            if !matches!(a.region, Region::Sdram | Region::XtRam) {
                return Err(Reject::Store);
            }
        } else if !board.read_is_stable(a.addr, a.size) {
            return Err(Reject::Load);
        }
    }
    if !obs.undo.is_empty() {
        // Stable sort by address preserves the earliest write for each byte as the first entry.
        let mut sorted = obs.undo.clone();
        sorted.sort_by_key(|&(addr, _)| addr);
        let mut prev_addr = u32::MAX;
        for (addr, before) in sorted {
            if addr == prev_addr {
                continue;
            }
            prev_addr = addr;
            if board.ram_value(addr, 1) != Some(u32::from(before)) {
                return Err(Reject::Net);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn access(write: bool, region: Region, addr: u32) -> Access {
        Access { pc: 0, addr, size: 4, write, value: 0, old: None, region }
    }

    #[test]
    fn stable_ram_loads_pass_and_no_op_stores_pass() {
        let board = Board::new(vec![0; 0x20000], crate::Model::VSynthXt, None);
        let obs = Observation {
            log: vec![access(false, Region::Sdram, 0x0C00_0000), access(true, Region::Sdram, 0x0C00_0010)],
            ..Observation::default()
        };
        assert_eq!(check(&obs, &board), Ok(()));
    }

    #[test]
    fn store_to_device_is_rejected() {
        let board = Board::new(vec![0; 0x20000], crate::Model::VSynthXt, None);
        let obs = Observation { log: vec![access(true, Region::Soc, 0xFFD8_0004)], ..Observation::default() };
        assert_eq!(check(&obs, &board), Err(Reject::Store));
    }

    #[test]
    fn unstable_device_load_is_rejected() {
        let board = Board::new(vec![0; 0x20000], crate::Model::VSynthXt, None);
        // TMU TCNT0 changes with time: never stable.
        let obs = Observation { log: vec![access(false, Region::Soc, 0xFFD8_000C)], ..Observation::default() };
        assert_eq!(check(&obs, &board), Err(Reject::Load));
    }

    #[test]
    fn interrupt_acknowledge_is_rejected() {
        let board = Board::new(vec![0; 0x20000], crate::Model::VSynthXt, None);
        let obs = Observation { acks: 1, ..Observation::default() };
        assert_eq!(check(&obs, &board), Err(Reject::Acknowledge));
    }

    #[test]
    fn changed_ram_byte_is_rejected() {
        let board = Board::new(vec![0; 0x20000], crate::Model::VSynthXt, None);
        // The iteration stored into 0x0C000000, whose value was 0 before and is 0 now; claim the
        // undo value was 1 to see the net check fail.
        let obs = Observation {
            log: vec![access(true, Region::Sdram, 0x0C00_0000)],
            undo: vec![(0x0C00_0000, 1u8)],
            ..Observation::default()
        };
        assert_eq!(check(&obs, &board), Err(Reject::Net));
    }

    #[test]
    fn footprint_coalesces_and_answers_overlaps() {
        let fp = Footprint::new(&[(0x100, 0x104), (0x104, 0x108), (0x200, 0x204)], &[(0x300, 0x310)]);
        assert_eq!(fp.reads, vec![(0x100, 0x108), (0x200, 0x204)]);
        assert!(fp.touches(0x107, 0x108), "the end of a read range");
        assert!(!fp.touches(0x108, 0x200), "between the read ranges");
        assert!(fp.touches(0x30F, 0x320), "a store overlaps");
        assert!(!fp.stores_into(0x100, 0x108), "a read is not a store");
        assert!(!fp.touches(0x310, 0x320), "half-open: the byte after the store");
    }

    #[test]
    fn footprint_of_an_iteration_counts_fetches_as_reads() {
        let obs = Observation {
            log: vec![access(false, Region::Sdram, 0x0C00_2000), access(true, Region::Sdram, 0x0C00_2010)],
            ..Observation::default()
        };
        let board = Board::new(vec![0; 0x20000], crate::Model::VSynthXt, None);
        let fp = Footprint::of(&obs, &[0x0C00_1000, 0x0C00_1002], &board);
        assert!(fp.touches(0x0C00_1003, 0x0C00_1004), "the instructions are read");
        assert!(fp.stores_into(0x0C00_2010, 0x0C00_2011));
        assert!(!fp.stores_into(0x0C00_2000, 0x0C00_2004), "a load is not a store");
        // Ranges are physical: the P1 alias of the load was normalised when the footprint was taken.
        let aliased = Observation {
            log: vec![access(false, Region::Sdram, 0x8C00_2000)],
            ..Observation::default()
        };
        assert!(Footprint::of(&aliased, &[], &board).touches(0x0C00_2000, 0x0C00_2001));
    }

    #[test]
    fn candidate_needs_equal_state_and_backs_off_after_rejection() {
        let mut det = Detector::default();
        let mut cpu = Cpu::new();
        cpu.pc = 0x0C00_1000;
        assert!(!det.candidate(&cpu), "first visit is never a candidate");
        assert!(det.candidate(&cpu), "same state again is a candidate");
        det.rejected_at(cpu.pc, Reject::Net);
        assert!(!det.candidate(&cpu), "one quiet visit after a rejection");
        assert!(det.candidate(&cpu));
        cpu.r[1] = 7;
        assert!(!det.candidate(&cpu), "a changed register is not a candidate");
    }

    #[test]
    fn proven_idle_head_restarts_the_backoff() {
        let mut det = Detector::default();
        let mut cpu = Cpu::new();
        cpu.pc = 0x0C00_1000;
        assert!(!det.candidate(&cpu));
        assert!(det.candidate(&cpu));
        det.rejected_at(cpu.pc, Reject::State);
        det.rejected_at(cpu.pc, Reject::State);
        assert!(!det.candidate(&cpu), "backing off after two rejections");
        det.accepted_at(cpu.pc);
        assert!(det.candidate(&cpu), "a proof restarts the back-off at once");
    }

    fn proof_fixture() -> (Board, Cpu, CachedProof) {
        let mut board = Board::new(vec![0; 0x20000], crate::Model::VSynthXt, None);
        // `add r3,r0; nop`: the proof depends on r3, so a different r3 must reject it.
        sh4::Bus::write16(&mut board, 0x0C00_1000, 0x303C);
        sh4::Bus::write16(&mut board, 0x0C00_1002, 0x0009);
        sh4::Bus::write32(&mut board, 0x0C00_2000, 0x1122_3344);
        let mut cpu = Cpu::new();
        cpu.pc = 0x0C00_1000;
        let obs = Observation { log: vec![access(false, Region::Sdram, 0x0C00_2000)], ..Observation::default() };
        let fp = Footprint::of(&obs, &[0x0C00_1000, 0x0C00_1002], &board);
        let proof =
            CachedProof::build(cpu.clone(), vec![0x0C00_1000, 0x0C00_1002], vec![1, 2], (2, 2, 2), fp, &board, (0, 0))
                .expect("all bytes are RAM");
        (board, cpu, proof)
    }

    const HEAD: u32 = 0x0C00_1000;
    /// `bra HEAD` at `HEAD + 2 * i`.
    fn bra_back(i: u32) -> u16 {
        0xA000 | ((((-(2 * i as i32) - 4) / 2) as u16) & 0x0FFF)
    }

    /// The proof of one iteration of `code` (at `HEAD`, ending with `bra HEAD; nop`) from `cpu`,
    /// with `r4` pointing at a RAM word it may load. `internal` are the CCN loads and exceptions
    /// seen during the iteration.
    fn loop_proof(code: &[u16], internal: (u64, u64)) -> (Board, Cpu, CachedProof) {
        let mut board = Board::new(vec![0; 0x20000], crate::Model::VSynthXt, None);
        for (i, &op) in code.iter().enumerate() {
            sh4::Bus::write16(&mut board, HEAD + 2 * i as u32, op);
        }
        sh4::Bus::write32(&mut board, 0x0C00_2000, 0x1122_3344);
        let mut cpu = Cpu::new();
        cpu.pc = HEAD;
        cpu.r[4] = 0x0C00_2000;
        let pcs: Vec<u32> = (0..code.len() as u32 - 1).map(|i| HEAD + 2 * i).collect();
        let obs = Observation { log: vec![access(false, Region::Sdram, 0x0C00_2000)], ..Observation::default() };
        let fp = Footprint::of(&obs, &pcs, &board);
        let n = pcs.len() as u64;
        let ends = (1..=n).collect();
        let proof = CachedProof::build(cpu.clone(), pcs, ends, (n, n + 1, n + 1), fp, &board, internal).expect("RAM");
        (board, cpu, proof)
    }

    /// The firmware's wait loop in miniature: `mov.l @r4,r0; mov r0,r6; cmp/eq r6,r5; bra; nop`.
    fn wait_loop() -> Vec<u16> {
        vec![0x6042, 0x6603, 0x3560, bra_back(3), 0x0009]
    }

    #[test]
    fn a_delayed_branch_slot_is_in_the_footprint() {
        let (_, _, proof) = loop_proof(&wait_loop(), (0, 0));
        let slot = HEAD + 8;
        assert!(proof.fp.touches(slot, slot + 2), "the slot of `bra` is fetched");
        assert!(!proof.fp.touches(slot + 2, slot + 4), "nothing after the slot");
        let (mut board, cpu, proof) = loop_proof(&wait_loop(), (0, 0));
        sh4::Bus::write16(&mut board, slot, 0x0018); // sett in the slot
        assert!(!proof.applies(&cpu, &board), "a changed slot instruction must be seen");
    }

    #[test]
    fn registers_the_iteration_overwrites_may_differ() {
        let (board, cpu, proof) = loop_proof(&wait_loop(), (0, 0));
        assert_eq!(proof.live_in, (1 << 4) | (1 << 5), "r4 and r5 are read before any write");
        assert_eq!(proof.written, (1 << 0) | (1 << 6));
        let mut other = cpu.clone();
        (other.r[0], other.r[6], other.r[7]) = (1, 2, 3);
        assert!(proof.applies(&other, &board), "r0 and r6 are overwritten, r7 is not used");
        for live in [4, 5] {
            let mut other = cpu.clone();
            other.r[live] ^= 4;
            assert!(!proof.applies(&other, &board), "r{live} is read by the iteration");
        }
        let mut other = cpu.clone();
        (other.r[0], other.r[6]) = (1, 2);
        proof.restore_written(&mut other);
        assert!(other.same_architectural_state(&cpu), "the written registers get their start values");
    }

    #[test]
    fn fpu_and_exception_registers_may_differ_only_when_unused() {
        let (board, cpu, proof) = loop_proof(&wait_loop(), (0, 0));
        let mut other = cpu.clone();
        other.fpul = 7;
        other.fr[1][2] = 9;
        other.fpscr ^= 1;
        other.spc = 0x0C00_3000;
        other.ssr = 1;
        other.sgr = 2;
        other.ccn.intevt = 0x400;
        assert!(proof.applies(&other, &board), "no FPU, SPC, SSR, SGR or CCN access in the loop");
        let mut banked = cpu.clone();
        banked.r_bank[0] = 1;
        banked.macl = 1;
        assert!(proof.applies(&banked, &board), "non-strict loop without MAC never reads r_bank or MAC");
        let mut pr = cpu.clone();
        pr.pr ^= 4;
        assert!(!proof.applies(&pr, &board), "PR is always compared");
        let mut sr = cpu.clone();
        sr.sr ^= sh4::cpu::sr::S;
        assert!(!proof.applies(&sr, &board), "SR is always compared");

        // lds r1,fpul in the loop: the FPU state is compared.
        let (board, cpu, proof) = loop_proof(&[0x415A, 0x6042, bra_back(2), 0x0009], (0, 0));
        let mut other = cpu.clone();
        other.fpul = 7;
        assert!(!proof.applies(&other, &board), "an iteration with an FPU instruction");
        // stc spc,r1 in the loop: SPC and the others are compared.
        let (board, cpu, proof) = loop_proof(&[0x0142, 0x6042, bra_back(2), 0x0009], (0, 0));
        let mut other = cpu.clone();
        other.spc = 0x0C00_3000;
        assert!(!proof.applies(&other, &board), "an iteration that reads SPC");
        let mut other = cpu.clone();
        other.ccn.intevt = 0x400;
        assert!(!proof.applies(&other, &board), "the CCN event registers too");
        // A CCN load during the iteration: INTEVT and the others are compared.
        let (board, cpu, proof) = loop_proof(&wait_loop(), (1, 0));
        let mut other = cpu.clone();
        other.ccn.intevt = 0x400;
        assert!(!proof.applies(&other, &board), "an iteration that loads a CCN register");
        let mut other = cpu.clone();
        other.fpul = 7;
        assert!(proof.applies(&other, &board), "the FPU state is still free");
    }

    #[test]
    fn strict_iterations_need_the_full_comparison() {
        // ldc r1,sr in the loop.
        let (board, cpu, proof) = loop_proof(&[0x410E, 0x6042, bra_back(2), 0x0009], (0, 0));
        assert!(proof.applies(&cpu, &board));
        for change in [|c: &mut Cpu| c.r[7] = 3, |c: &mut Cpu| c.r[0] = 3, |c: &mut Cpu| c.fpul = 3] {
            let mut other = cpu.clone();
            change(&mut other);
            assert!(!proof.applies(&other, &board), "a strict iteration");
        }
        assert_eq!(proof.written, 0, "nothing is restored after a strict reuse");
        // An exception during the iteration.
        let (board, cpu, proof) = loop_proof(&wait_loop(), (0, 1));
        assert!(proof.applies(&cpu, &board));
        let mut other = cpu.clone();
        other.r[7] = 3;
        assert!(!proof.applies(&other, &board), "an iteration that raised an exception");
        // A store into the loop's own code.
        let mut board2 = Board::new(vec![0; 0x20000], crate::Model::VSynthXt, None);
        for (i, &op) in wait_loop().iter().enumerate() {
            sh4::Bus::write16(&mut board2, HEAD + 2 * i as u32, op);
        }
        let pcs = vec![HEAD, HEAD + 2, HEAD + 4, HEAD + 6];
        let obs = Observation { log: vec![access(true, Region::Sdram, HEAD)], ..Observation::default() };
        let fp = Footprint::of(&obs, &pcs, &board2);
        let proof = CachedProof::build(cpu.clone(), pcs, vec![1, 2, 3, 5], (4, 5, 5), fp, &board2, (0, 0)).expect("RAM");
        assert!(!proof.applies(&other, &board2), "an iteration that stores into its code");
    }

    #[test]
    fn cached_proof_applies_to_equal_state_and_bytes() {
        let (board, cpu, proof) = proof_fixture();
        assert!(proof.applies(&cpu, &board));
    }

    #[test]
    fn cached_proof_is_rejected_when_a_byte_differs() {
        let (mut board, cpu, proof) = proof_fixture();
        sh4::Bus::write8(&mut board, 0x0C00_2003, 0x45);
        assert!(!proof.applies(&cpu, &board), "a loaded byte changed");
        let (mut board, cpu, proof) = proof_fixture();
        sh4::Bus::write8(&mut board, 0x0C00_1001, 0x45);
        assert!(!proof.applies(&cpu, &board), "a fetched byte changed");
    }

    #[test]
    fn cached_proof_is_rejected_when_the_cpu_state_differs() {
        let (board, mut cpu, proof) = proof_fixture();
        cpu.r[3] = 1;
        assert!(!proof.applies(&cpu, &board));
    }

    #[test]
    fn footprint_outside_ram_is_not_cached() {
        let board = Board::new(vec![0; 0x20000], crate::Model::VSynthXt, None);
        let mut cpu = Cpu::new();
        cpu.pc = 0x0C00_1000;
        let flash = Footprint::new(&[(0x1000, 0x1004)], &[]);
        assert!(CachedProof::build(cpu, vec![], vec![], (1, 1, 1), flash, &board, (0, 0)).is_none());
    }

    #[test]
    fn detector_keeps_a_proof_across_reset_and_checks_the_head() {
        let (_, _, proof) = proof_fixture();
        let mut det = Detector::default();
        det.keep(Box::new(proof));
        det.reset();
        assert!(det.take_cached(0x0C00_1002).is_none(), "another head");
        let got = det.take_cached(0x0C00_1000).expect("kept");
        assert!(det.take_cached(0x0C00_1000).is_none(), "taken out");
        det.keep(got);
        assert!(det.take_cached(0x0C00_1000).is_some());
    }
}
