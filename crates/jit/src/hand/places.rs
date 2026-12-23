//! Which host register holds which guest register, as the x86-64 emitter generates code.
//!
//! x86-64 has too few registers for the guest's (19 integer registers and two banks of 16 FR
//! registers), so the emitter keeps the busy ones in host registers and leaves the others in `Cpu`.
//! At every unit head, chain and exit the registers are in the fixed homes of `regmap`
//! ([`Places::pinned`]); in between, a step first asks for the registers it uses ([`Places::need`],
//! [`Places::define`]), and [`Places::shuffle`] gives the moves between two states. Everything here
//! happens at compile time: the functions change the state and return the [`Act`]s that make it true.
//!
//! A guest register is an index of `regcache::Reg`: R0-R15, T, PR, FPUL, then both FR banks. A
//! register in a host register may differ from its word in `Cpu` only while its `dirty` bit is set.
//!
//! What to keep is decided from [`Look`], the accesses ahead in the unit (around the loop when the
//! unit is one): a register gets a host register when that saves more memory accesses than it costs,
//! and the one given up is the one whose next access is farthest away.

use crate::regcache::NREG;

/// Index of T.
pub(crate) const T: usize = 16;
/// Index of FR0 of bank 0; bank 1 follows bank 0.
pub(crate) const FR0: usize = 19;
/// No host register.
const NONE: u8 = 0xFF;
/// The distance of a register with no access ahead.
const FAR: u8 = 0xFF;

/// Whether guest register `g` is an FR register (it goes in a vector register).
pub(crate) const fn is_fr(g: usize) -> bool {
    g >= FR0
}

/// The accesses ahead of a point in a unit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Look {
    /// Steps until each register's next access ([`FAR`]: none before a helper step or the end).
    dist: [u8; NREG],
    /// Memory accesses that keeping each register in a host register avoids: one for a read, one for
    /// a write.
    gain: [u8; NREG],
    /// The registers whose next access reads them.
    read: u64,
}

impl Look {
    const NOTHING: Look = Look { dist: [FAR; NREG], gain: [0; NREG], read: 0 };

    /// The point one step before `self`, whose step reads `reads` and writes `writes`.
    fn before(&self, reads: u64, writes: u64) -> Look {
        let mut l = *self;
        for g in 0..NREG {
            let bit = 1 << g;
            l.dist[g] = l.dist[g].saturating_add(1);
            if (reads | writes) & bit != 0 {
                l.dist[g] = 0;
                l.gain[g] = l.gain[g].saturating_add(u8::from(reads & bit != 0) + u8::from(writes & bit != 0));
                l.read = if reads & bit != 0 { l.read | bit } else { l.read & !bit };
            }
        }
        l
    }

    /// The points before each step of a unit and after its last one. `steps` gives the registers each
    /// step reads and writes, `None` for a helper step (which leaves everything in memory);
    /// `loop_head` is the step a native loop goes back to, and `pinned` the registers a unit without
    /// one ends with in host registers.
    pub(crate) fn unit(steps: &[Option<(u64, u64)>], loop_head: Option<usize>, pinned: u64) -> Vec<Look> {
        let mut end = Look::NOTHING;
        if loop_head.is_none() {
            for g in (0..NREG).filter(|g| pinned >> g & 1 != 0) {
                end.dist[g] = 0;
            }
            end.read = pinned;
        }
        let mut out = vec![end; steps.len() + 1];
        for pass in 0..if loop_head.is_some() { 2 } else { 1 } {
            if pass == 1 && let Some(j) = loop_head {
                out[steps.len()] = out[j];
            }
            for (i, step) in steps.iter().enumerate().rev() {
                out[i] = step.map_or(Look::NOTHING, |(r, w)| out[i + 1].before(r, w));
            }
        }
        out
    }
}

/// A move the emitter makes. `r`, `from` and `to` are host registers: xmm for an FR register
/// (`fp`), general otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Act {
    /// `Cpu`'s word of `g` = `r`.
    Store { g: usize, r: u8 },
    /// `r` = `Cpu`'s word of `g`.
    Load { g: usize, r: u8 },
    /// `to` = `from`.
    Move { fp: bool, from: u8, to: u8 },
    /// `r` = T, which is known to be `t`.
    SetT { r: u8, t: bool },
    /// `Cpu`'s T = `t`.
    StoreT { t: bool },
}

/// The host registers guest registers can live in, and the fixed home of each guest register.
#[derive(Debug)]
pub(crate) struct Pool {
    pub(crate) gpr: &'static [u8],
    pub(crate) xmm: &'static [u8],
    /// Scratch registers that break a cycle of moves.
    pub(crate) scratch: (u8, u8),
    /// The home of R0-R15, T, PR and FPUL (or none).
    pub(crate) home: fn(usize) -> Option<u8>,
}

/// Where every guest register is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Places {
    at: [u8; NREG],
    dirty: u64,
    /// T's value, when a branch just showed it: its host register, which it keeps, does not hold it yet.
    t: Option<bool>,
    /// T is in the host's flags for a moment: it keeps its host register.
    t_held: bool,
}

impl Places {
    /// Everything in `Cpu`.
    pub(crate) const MEMORY: Places = Places { at: [NONE; NREG], dirty: 0, t: None, t_held: false };

    /// The fixed homes, with FR bank `bank` visible.
    pub(crate) fn pinned(pool: &Pool, bank: u8) -> Places {
        let mut p = Places::MEMORY;
        for g in 0..NREG {
            let visible = !is_fr(g) || (g - FR0) / 16 == usize::from(bank & 1);
            if visible && let Some(r) = (pool.home)(g) {
                p.at[g] = r;
                p.dirty |= 1 << g;
            }
        }
        p
    }

    /// The host register that holds `g`.
    pub(crate) fn host(&self, g: usize) -> Option<u8> {
        (self.at[g] != NONE).then_some(self.at[g])
    }

    /// The registers held in host registers.
    pub(crate) fn held(&self) -> u64 {
        (0..NREG).filter(|&g| self.at[g] != NONE).fold(0, |m, g| m | 1 << g)
    }

    fn owner(&self, fp: bool, r: u8) -> Option<usize> {
        let range = if fp { FR0..NREG } else { 0..FR0 };
        range.into_iter().find(|&g| self.at[g] == r)
    }

    /// Give `g` a host register if that pays: `must` gives it one anyway. `keep` are the registers
    /// the step uses, which stay. `load`: the step reads the old value. `now` and `after` are the
    /// points before and after the step.
    #[allow(clippy::too_many_arguments, reason = "the step's context, one value each")]
    fn admit(
        &mut self,
        pool: &Pool,
        g: usize,
        keep: u64,
        (load, write, must): (bool, bool, bool),
        now: &Look,
        after: &Look,
        acts: &mut Vec<Act>,
    ) {
        let fp = is_fr(g);
        let gain = i32::from(now.gain[g]) - i32::from(load) - i32::from(write);
        if gain < 1 && !must {
            return;
        }
        let regs = if fp { pool.xmm } else { pool.gpr };
        // A free register: the home of `g`, else the one whose own guest register is needed last.
        let home = (pool.home)(g);
        let far = |r: u8| {
            let range = if fp { FR0..NREG } else { 0..FR0 };
            range.filter(|&p| (pool.home)(p) == Some(r)).map(|p| after.dist[p]).min().unwrap_or(FAR)
        };
        let free = regs.iter().copied().filter(|&r| self.owner(fp, r).is_none());
        let r = if let Some(r) = free.max_by_key(|&r| (home == Some(r), far(r))) {
            r
        } else {
            let victim = regs
                .iter()
                .filter_map(|&r| self.owner(fp, r))
                .filter(|&v| keep >> v & 1 == 0 && !(v == T && self.t_held))
                .max_by_key(|&v| (after.dist[v], self.dirty >> v & 1 == 0));
            let Some(v) = victim else { return };
            let store = if self.dirty >> v & 1 == 0 { 0 } else if v == T { 4 } else { 1 };
            let reload = i32::from(after.dist[v] != FAR && after.read >> v & 1 != 0);
            if !must && (after.dist[v] <= after.dist[g] || gain <= store + reload) {
                return;
            }
            let r = self.at[v];
            if store != 0 {
                acts.push(self.store(v));
            }
            self.at[v] = NONE;
            self.dirty &= !(1 << v);
            r
        };
        self.at[g] = r;
        if load {
            acts.push(Act::Load { g, r });
        }
    }

    /// The store of `g`, whose host register differs from `Cpu`.
    fn store(&mut self, g: usize) -> Act {
        match self.t {
            Some(t) if g == T => {
                self.t = None;
                Act::StoreT { t }
            }
            _ => Act::Store { g, r: self.at[g] },
        }
    }

    /// T's value is `t` from here on, with nothing in its host register. T must have one.
    pub(crate) fn know_t(&mut self, t: bool) {
        debug_assert!(self.at[T] != NONE && self.dirty >> T & 1 != 0, "T has no host register");
        self.t = Some(t);
        self.t_held = false;
    }

    /// Keep T's host register (`held`) while the host's flags hold T.
    pub(crate) fn hold_t(&mut self, held: bool) {
        self.t_held = held;
    }

    /// Put a known T into its host register.
    pub(crate) fn settle_t(&mut self) -> Vec<Act> {
        self.t.take().map(|t| Act::SetT { r: self.at[T], t }).into_iter().collect()
    }

    /// Before a step that reads `reads` and writes `writes`: the registers it reads that are worth it
    /// go to host registers.
    pub(crate) fn need(&mut self, pool: &Pool, reads: u64, writes: u64, now: &Look, after: &Look) -> Vec<Act> {
        let mut acts = if reads >> T & 1 != 0 { self.settle_t() } else { Vec::new() };
        for g in (0..NREG).filter(|g| reads >> g & 1 != 0) {
            if self.at[g] == NONE {
                let how = (true, writes >> g & 1 != 0, g == T);
                self.admit(pool, g, reads | writes, how, now, after, &mut acts);
            }
        }
        acts
    }

    /// Before the effect of a step that writes `writes`, once nothing can leave the step any more: the
    /// registers it writes that are worth it get host registers (with no value yet), and every one
    /// in a host register becomes dirty.
    pub(crate) fn define(&mut self, pool: &Pool, reads: u64, writes: u64, now: &Look, after: &Look) -> Vec<Act> {
        let mut acts = Vec::new();
        for g in (0..NREG).filter(|g| writes >> g & 1 != 0) {
            // One it also reads was considered by `need`.
            if self.at[g] == NONE && reads >> g & 1 == 0 {
                self.admit(pool, g, reads | writes, (false, true, g == T), now, after, &mut acts);
            }
            if self.at[g] != NONE {
                self.dirty |= 1 << g;
            }
            if g == T {
                self.t = None;
            }
        }
        acts
    }

    /// Store the registers of `mask` that differ from `Cpu` and take them out of their host registers.
    pub(crate) fn flush(&mut self, mask: u64) -> Vec<Act> {
        let mut acts = Vec::new();
        for g in (0..NREG).filter(|g| mask >> g & 1 != 0) {
            if self.dirty >> g & 1 != 0 {
                acts.push(self.store(g));
            }
            self.at[g] = NONE;
        }
        self.dirty &= !mask;
        acts
    }

    /// Take over `from`'s registers of `mask`, whose values the emitter has just put there.
    pub(crate) fn adopt(&mut self, from: &Places, mask: u64) {
        for g in (0..NREG).filter(|g| mask >> g & 1 != 0) {
            self.at[g] = from.at[g];
        }
        self.dirty = self.dirty & !mask | from.dirty & mask;
    }

    /// Go to the state `to`: stores first, then the moves between host registers, then the loads.
    pub(crate) fn shuffle(&mut self, pool: &Pool, to: &Places) -> Vec<Act> {
        debug_assert!(to.t.is_none(), "no path leads to a point with T known");
        let mut acts = Vec::new();
        for g in 0..NREG {
            if self.dirty >> g & 1 != 0 && to.dirty >> g & 1 == 0 {
                acts.push(self.store(g));
            }
        }
        let t = self.t.take();
        for fp in [false, true] {
            let range = if fp { FR0..NREG } else { 0..FR0 };
            let mut moves: Vec<(u8, u8)> = range
                .filter(|&g| self.at[g] != NONE && to.at[g] != NONE && self.at[g] != to.at[g])
                .filter(|&g| g != T || t.is_none())
                .map(|g| (self.at[g], to.at[g]))
                .collect();
            while !moves.is_empty() {
                // A move whose destination no other move still reads.
                if let Some(i) = moves.iter().position(|&(_, d)| moves.iter().all(|&(s, _)| s != d)) {
                    let (from, to) = moves.swap_remove(i);
                    acts.push(Act::Move { fp, from, to });
                } else {
                    // Only cycles are left: one value waits in the scratch register.
                    let scratch = if fp { pool.scratch.1 } else { pool.scratch.0 };
                    acts.push(Act::Move { fp, from: moves[0].0, to: scratch });
                    moves[0].0 = scratch;
                }
            }
        }
        for g in 0..NREG {
            if self.at[g] == NONE && to.at[g] != NONE {
                acts.push(Act::Load { g, r: to.at[g] });
            }
        }
        if let Some(t) = t {
            acts.push(Act::SetT { r: to.at[T], t });
        }
        self.clone_from(to);
        acts
    }
}

#[cfg(test)]
mod tests {
    use super::{Act, FR0, Look, NONE, Places, Pool, T, is_fr};
    use crate::regcache::NREG;

    fn home(g: usize) -> Option<u8> {
        match g {
            0 => Some(6),
            4 => Some(7),
            5 => Some(8),
            T => Some(11),
            _ if is_fr(g) && (g - FR0) % 16 < 3 => Some(4 + ((g - FR0) % 16) as u8),
            _ => None,
        }
    }
    const POOL: Pool = Pool { gpr: &[6, 7, 8, 11], xmm: &[4, 5, 6], scratch: (0, 0), home };

    /// The machine the acts run on: every host register and memory word holds a value.
    struct Sim {
        gpr: [u32; 16],
        xmm: [u32; 16],
        mem: [u32; NREG],
    }

    impl Sim {
        fn run(&mut self, acts: &[Act]) {
            for &a in acts {
                match a {
                    Act::Store { g, r } => self.mem[g] = if is_fr(g) { self.xmm } else { self.gpr }[usize::from(r)],
                    Act::Load { g, r } => {
                        (if is_fr(g) { &mut self.xmm } else { &mut self.gpr })[usize::from(r)] = self.mem[g];
                    }
                    Act::Move { fp, from, to } => {
                        let f = if fp { &mut self.xmm } else { &mut self.gpr };
                        f[usize::from(to)] = f[usize::from(from)];
                    }
                    Act::SetT { r, t } => self.gpr[usize::from(r)] = u32::from(t),
                    Act::StoreT { t } => self.mem[T] = u32::from(t),
                }
            }
        }
        fn value(&self, p: &Places, g: usize) -> u32 {
            match p.host(g) {
                Some(_) if g == T && p.t.is_some() => p.t.map_or(0, u32::from),
                Some(r) if is_fr(g) => self.xmm[usize::from(r)],
                Some(r) => self.gpr[usize::from(r)],
                None => self.mem[g],
            }
        }
        fn set(&mut self, p: &Places, g: usize, v: u32) {
            match p.host(g) {
                Some(r) if is_fr(g) => self.xmm[usize::from(r)] = v,
                Some(r) => self.gpr[usize::from(r)] = v,
                None => self.mem[g] = v,
            }
        }
    }

    /// Random units of steps, helper steps and state changes keep every guest value, no two registers
    /// share a host register, and a clean register equals its word in memory.
    #[test]
    fn every_value_survives_random_units() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut rng = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        for _ in 0..3000 {
            let len = 1 + rng(20) as usize;
            let steps: Vec<Option<(u64, u64)>> = (0..len)
                .map(|_| {
                    let mut m = |n: u64| (0..rng(n)).fold(0, |m, _| m | 1u64 << [0, 1, 4, 5, 7, T as u64, 19, 20, 21, 22, 35, 36, 37][rng(13) as usize]);
                    let (r, w) = (m(3), m(3));
                    (rng(12) != 0).then_some((r, w))
                })
                .collect();
            let head = (rng(2) == 0).then(|| rng(len as u64) as usize);
            let bank = rng(2) as u8;
            let mut p = Places::pinned(&POOL, bank);
            let looks = Look::unit(&steps, head, p.held());
            let mut s = Sim { gpr: [1; 16], xmm: [2; 16], mem: [3; NREG] };
            let mut want = [0u32; NREG];
            for g in 0..NREG {
                want[g] = g as u32 + 100;
                s.set(&p, g, want[g]);
            }
            let mut next = 1000;
            for (i, step) in steps.iter().enumerate() {
                if let &Some((r, w)) = step {
                    s.run(&p.need(&POOL, r, w, &looks[i], &looks[i + 1]));
                    s.run(&p.define(&POOL, r, w, &looks[i], &looks[i + 1]));
                    assert!((r | w) >> T & 1 == 0 || p.host(T).is_some(), "T must be in a host register");
                    for g in (0..NREG).filter(|g| w >> g & 1 != 0) {
                        next += 1;
                        want[g] = next;
                        s.set(&p, g, next);
                    }
                } else {
                    s.run(&p.flush(u64::MAX >> (64 - NREG)));
                    assert_eq!(p, Places::MEMORY);
                }
                // A branch shows T, whose host register then holds nothing.
                if rng(4) == 0
                    && let Some(r) = p.host(T)
                    && p.dirty >> T & 1 != 0
                {
                    let t = rng(2) == 0;
                    p.know_t(t);
                    s.gpr[usize::from(r)] = 0xDEAD;
                    want[T] = u32::from(t);
                }
                if rng(6) == 0 {
                    let to = if rng(2) == 0 { Places::pinned(&POOL, bank) } else { Places::MEMORY };
                    s.run(&p.shuffle(&POOL, &to));
                    assert_eq!(p, to);
                }
                for g in 0..NREG {
                    assert_eq!(s.value(&p, g), want[g], "register {g} after step {i}");
                    if p.dirty >> g & 1 == 0 {
                        assert_eq!(s.mem[g], want[g], "clean register {g} after step {i}");
                    }
                    let twin = (0..NREG).any(|h| h != g && is_fr(h) == is_fr(g) && p.at[h] == p.at[g] && p.at[g] != NONE);
                    assert!(!twin, "register {g} shares its host register");
                }
            }
        }
    }

    /// Moves that form cycles go through the scratch register.
    #[test]
    fn a_shuffle_of_cycles_keeps_the_values() {
        let mut p = Places::MEMORY;
        let mut to = Places::MEMORY;
        for (g, a, b) in [(0, 6, 7), (4, 7, 8), (5, 8, 6), (FR0, 4, 5), (FR0 + 1, 5, 4), (FR0 + 2, 6, 6)] {
            (p.at[g], to.at[g]) = (a, b);
            p.dirty |= 1 << g;
            to.dirty |= 1 << g;
        }
        let mut s = Sim { gpr: [0; 16], xmm: [0; 16], mem: [0; NREG] };
        for g in 0..NREG {
            s.set(&p, g, g as u32 + 7);
        }
        s.run(&p.shuffle(&POOL, &to));
        for g in 0..NREG {
            assert_eq!(s.value(&to, g), g as u32 + 7);
        }
    }
}
