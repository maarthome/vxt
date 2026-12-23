//! Block execution: the per-step thunk, the wrapping bus that applies the exit rule, the chain
//! trampoline, and the context record that compiled blocks read and write.
//!
//! A run enters one compiled block and keeps following links to compiled successors for as long
//! as the cycle and step budget allows (see [`Chain`]; how the cycle budget applies depends on the
//! timing mode the code was generated for, see `Jit::set_block_timing`). Each block returns the entry of the next
//! block to run, or zero when the run is over; the trampoline in [`execute`] calls it.
//!
//! The compiled code calls [`jit_step`] for each step it does not inline. That function calls a
//! monomorphic thunk (chosen by the dispatcher's host type) that runs [`sh4::Cpu::step_at`]
//! through a [`Wrap`] bus. The wrap bus does two things the interpreter never has to: before any
//! access that is not plain memory it brings devices up to the cycle of the current step, and it
//! notes writes to code pages. Either one makes the step the last one of the run.

use std::ffi::c_void;

use sh4::{Bus, Cpu, RamRegion};

use crate::inline::HW_DN_FLUSH;
use crate::{DIRECT_SLOTS, JitHost, Key, RunOutcome, Start};

/// Enable hardware flush-to-zero for subnormals (`FPCR.FZ` on aarch64, `MXCSR.FTZ|DAZ` on `x86_64`)
/// while running `FPSCR.DN = 1` blocks. Returns the previous control register value to restore.
#[cfg(target_arch = "aarch64")]
#[inline]
fn enter_hw_dn() -> u64 {
    const FZ: u64 = 1 << 24;
    let prev: u64;
    // SAFETY: reading and setting FPCR.FZ only affects floating-point subnormal flushing on this
    // thread; `leave_hw_dn` restores `prev` before returning to host Rust code.
    unsafe {
        std::arch::asm!("mrs {}, fpcr", out(reg) prev, options(nomem, nostack, preserves_flags));
        if prev & FZ == 0 {
            std::arch::asm!("msr fpcr, {}", in(reg) (prev | FZ), options(nomem, nostack, preserves_flags));
        }
    }
    prev
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn leave_hw_dn(prev: u64) {
    const FZ: u64 = 1 << 24;
    if prev & FZ == 0 {
        // SAFETY: restores the FPCR saved by `enter_hw_dn` on this thread.
        unsafe {
            std::arch::asm!("msr fpcr, {}", in(reg) prev, options(nomem, nostack, preserves_flags));
        }
    }
}

/// MXCSR, read with `STMXCSR` (the `_mm_getcsr` intrinsic is deprecated in favour of inline
/// assembly).
#[cfg(target_arch = "x86_64")]
#[inline]
fn read_mxcsr() -> u32 {
    let mut value: u32 = 0;
    // SAFETY: STMXCSR stores the 32-bit MXCSR into `value`, a live local.
    unsafe {
        std::arch::asm!("stmxcsr dword ptr [{}]", in(reg) &raw mut value, options(nostack, preserves_flags));
    }
    value
}

/// Load MXCSR with `LDMXCSR` (the `_mm_setcsr` intrinsic is deprecated in favour of inline
/// assembly). Callers pass a value read from MXCSR with only FTZ and DAZ changed.
#[cfg(target_arch = "x86_64")]
#[inline]
fn write_mxcsr(value: u32) {
    // SAFETY: LDMXCSR reads the 32-bit `value`; it holds no reserved bits (it comes from MXCSR).
    unsafe {
        std::arch::asm!("ldmxcsr dword ptr [{}]", in(reg) &raw const value, options(nostack, preserves_flags, readonly));
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn enter_hw_dn() -> u64 {
    const MASK: u32 = 0x8040; // FTZ | DAZ
    // MXCSR.FTZ|DAZ affects only this thread's subnormal handling; `leave_hw_dn` restores it.
    let prev = read_mxcsr();
    if prev & MASK != MASK {
        write_mxcsr(prev | MASK);
    }
    u64::from(prev)
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn leave_hw_dn(prev: u64) {
    const MASK: u32 = 0x8040;
    let prev = prev as u32;
    if prev & MASK != MASK {
        // Restores the MXCSR saved by `enter_hw_dn` on this thread.
        write_mxcsr(prev);
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline]
fn enter_hw_dn() -> u64 {
    0
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline]
fn leave_hw_dn(_prev: u64) {}

/// Restores the host FP control register on scope exit (including unwinds).
pub struct HwDnGuard {
    active: bool,
    saved: u64,
}

impl HwDnGuard {
    /// Enable hardware subnormal flushing (`FPCR.FZ` on aarch64, `MXCSR.FTZ|DAZ` on `x86_64`) when
    /// `dn` is true, restoring the previous control register on drop.
    #[must_use]
    #[inline]
    pub fn enter(dn: bool) -> Self {
        if HW_DN_FLUSH && dn {
            Self { active: true, saved: enter_hw_dn() }
        } else {
            Self { active: false, saved: 0 }
        }
    }

    /// Whether hardware subnormal flushing is active in this guard.
    #[must_use]
    #[inline]
    pub const fn is_active(&self) -> bool {
        self.active
    }
}

/// Temporarily disable hardware subnormal flushing while a `DN = 0` block or interpreter step
/// runs inside an active `DN = 1` scope, re-enabling it on drop.
pub struct HwDnPause {
    paused: bool,
    saved: u64,
}

impl HwDnPause {
    /// Pause hardware subnormal flushing if `active_scope` is true and `dn` is false.
    #[must_use]
    #[inline]
    pub fn pause(active_scope: bool, dn: bool) -> Self {
        if HW_DN_FLUSH && active_scope && !dn {
            let saved = clear_hw_dn();
            Self { paused: true, saved }
        } else {
            Self { paused: false, saved: 0 }
        }
    }
}

impl Drop for HwDnPause {
    #[inline]
    fn drop(&mut self) {
        if self.paused {
            restore_hw_dn_raw(self.saved);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn clear_hw_dn() -> u64 {
    const FZ: u64 = 1 << 24;
    let prev: u64;
    // SAFETY: clears FPCR.FZ for the duration of a DN=0 block; restored by `HwDnPause::drop`.
    unsafe {
        std::arch::asm!("mrs {}, fpcr", out(reg) prev, options(nomem, nostack, preserves_flags));
        if prev & FZ != 0 {
            std::arch::asm!("msr fpcr, {}", in(reg) (prev & !FZ), options(nomem, nostack, preserves_flags));
        }
    }
    prev
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn restore_hw_dn_raw(prev: u64) {
    const FZ: u64 = 1 << 24;
    if prev & FZ != 0 {
        // SAFETY: restores the FPCR saved by `clear_hw_dn`.
        unsafe {
            std::arch::asm!("msr fpcr, {}", in(reg) prev, options(nomem, nostack, preserves_flags));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn clear_hw_dn() -> u64 {
    const MASK: u32 = 0x8040;
    // Clears MXCSR.FTZ|DAZ for a DN=0 block; `HwDnPause::drop` restores it.
    let prev = read_mxcsr();
    if prev & MASK != 0 {
        write_mxcsr(prev & !MASK);
    }
    u64::from(prev)
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn restore_hw_dn_raw(prev: u64) {
    const MASK: u32 = 0x8040;
    let prev = prev as u32;
    if prev & MASK != 0 {
        // Restores the MXCSR saved by `clear_hw_dn`.
        write_mxcsr(prev);
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline]
fn clear_hw_dn() -> u64 {
    0
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline]
fn restore_hw_dn_raw(_prev: u64) {}

impl Drop for HwDnGuard {
    #[inline]
    fn drop(&mut self) {
        if self.active {
            leave_hw_dn(self.saved);
        }
    }
}


/// Exit reason bit: a non-plain access synced the devices.
pub const EXIT_MMIO: u8 = 1;
/// Exit reason bit: a store hit a page holding compiled code.
pub const EXIT_CODE: u8 = 2;
/// Exit reason bit: the step raised an exception.
pub const EXIT_EXC: u8 = 4;

/// A direct-linked successor: the compiled block at `pc` under `key`. Packed into 16 bytes
/// (power-of-two stride `<< 4`, four entries per 64-byte cache line): `key_steps` holds `key` in
/// bits 0..8 and `steps` in bits 8..32.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Link {
    /// Start PC of the block.
    pub pc: u32,
    /// Low 8 bits: [`crate::Key`] bits; upper 24 bits: step count of the block.
    pub key_steps: u32,
    /// Entry of the block, or zero for an empty slot.
    pub func: usize,
}

impl Link {
    /// Pack `(key, steps)` into [`Link::key_steps`].
    #[must_use]
    pub const fn pack(key: u8, steps: u32) -> u32 {
        (key as u32) | (steps << 8)
    }

    /// Unpack the key bits from [`Link::key_steps`].
    #[must_use]
    pub const fn key_bits(self) -> u8 {
        self.key_steps as u8
    }
}

/// An empty slot of the jump table: no key has these bits.
pub const NO_JUMP: Link = Link { pc: 0, key_steps: 0xFF, func: 0 };

/// The slot of `pc` in the jump table, which holds the links a chain may take without a further test:
/// the target is live, its PC's stop bit is clear, and its chain attempts are no longer counted. The
/// slot depends only on the bits of the PC that select its stop bit, so setting that bit can clear it.
#[must_use]
pub const fn jump_slot(pc: u32) -> usize {
    ((pc ^ (pc >> 8)) >> 1) as usize & (DIRECT_SLOTS - 1)
}

/// The state shared between a run's compiled blocks and the host. Field offsets are used by the
/// code generator; keep this `repr(C)`.
#[repr(C)]
pub struct BlockCtx {
    /// Opaque pointer to the [`Env`] of the running block.
    pub env: *mut c_void,
    /// Monomorphic step function for the host type of `env`.
    pub thunk: StepFn,
    /// The CPU the steps run on.
    pub cpu: *mut Cpu,
    /// The direct-mapped link table (`crate::DIRECT_SLOTS` entries, 16 bytes each).
    pub links: *mut Link,
    /// Parallel chain-attempt counters (`crate::DIRECT_SLOTS` entries), touched only when hot
    /// region promotion is enabled.
    pub link_hits: *mut u64,
    /// The jump table (`crate::DIRECT_SLOTS` entries, see [`jump_slot`]), which the hand-written
    /// backend's chains look in first.
    pub jumps: *const Link,
    /// Cycles of the completed steps of this run.
    pub cycles: u64,
    /// Completed steps of this run.
    pub steps: u64,
    /// In exact timing a block may be chained into only while its first step fits, `cycles +
    /// crate::MAX_STEP_CYCLES < cycle_limit`, and a step runs only while `cycles + its cycles <
    /// cycle_limit` (it ends strictly before the limit). In block timing a block may be chained
    /// into while `cycles < cycle_limit`, and its steps do not check the limit (see
    /// `Jit::set_block_timing`).
    pub cycle_limit: u64,
    /// A block may be chained into only while `steps + its steps <= step_limit`. The run keeps
    /// `cycle_limit` low enough for that (see [`steps_as_cycles`]).
    pub step_limit: u64,
    /// PC of the last completed step.
    pub last_pc: u32,
    /// The interrupt pending during the run as `level << 4`, zero for none: it is acceptable when
    /// `SR & (BL | IMASK)` is below it (BL is above every level).
    pub irq: u32,
    /// The delta RAM map of the run (see [`ram_map`]), owned by the cache and valid for the whole
    /// run: for each 16 MiB chunk covered by a RAM bank, `host_chunk_addr - (chunk << 24)` (bit
    /// 63 clear, 8-byte aligned), or [`RAM_MAP_INVALID`] (bit 63 set) elsewhere. Adding
    /// `u64::from(guest_addr)` directly yields the host pointer with bit 63 set iff non-RAM.
    pub ram_map: *const [u64; RAM_MAP_LEN],
    /// 1 MiB delta write map (see [`write_map`]): like `ram_map` at 1 MiB granularity, with
    /// [`RAM_MAP_CODE`] (bit 62) set on chunks that contain at least one compiled code page.
    /// Stores to clean data chunks skip the 4 KiB `code_bits` bitmap check completely.
    pub write_map: *const [u64; WRITE_MAP_LEN],
    /// The code-page bitmap (see `Bus::code_page_bits`), for inline stores into code-bearing chunks.
    pub code_bits: *const u64,
    /// The loop-stop bitmap (`STOP_BYTES` bytes): bit `(pc >> 1) & (STOP_BITS - 1)` set means the
    /// PC is a loop head the dispatcher must see, so chains and native loops into it leave the run.
    /// Hashed: a shared bit only costs an extra return to the dispatcher.
    pub stops: *const u8,
    /// The first fragment of the run for the hand-written backend (the entry stub calls it), or
    /// zero for Cranelift blocks.
    pub entry: usize,
    /// The address of [`jit_step`], which the hand-written backend's code calls through this field
    /// so that it holds no absolute addresses.
    pub helper: usize,
    /// Chains the hand-written backend's code took inside this run, counted only by code compiled
    /// with profile counters (see [`RunOutcome::entries`](crate::RunOutcome::entries)).
    pub chains: u64,
    /// The window (see [`Window`]) of the run's RAM.
    pub window: WindowMap,
    /// 1.0, which FLDI1 loads.
    pub one: f32,
    /// The bits FNEG flips, for compiled code to load.
    pub sign: u32,
    /// The bits FABS keeps, for compiled code to load.
    pub no_sign: u32,
}

/// The part of the guest's address space that compiled code checks first: one RAM bank, or its first
/// 64 MiB, at the addresses the guest reads it at (P1, the cached and untranslated segment). Nearly
/// every access of the V-Synth's code falls in it, and there one test of the address decides that; all
/// others go through the maps. The code holds the window as constants, so it is part of what a region
/// is compiled for ([`crate::Region::window`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    /// The guest address of the first byte, a multiple of `len`.
    pub base: u32,
    /// The length in bytes: a power of two, at least 16 MiB and at most `WINDOW_CHUNKS` MiB.
    pub len: u32,
}

/// The most 1 MiB chunks a [`Window`] has.
pub const WINDOW_CHUNKS: usize = 64;

/// What a run knows of the [`Window`]'s memory.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WindowMap {
    /// The host address of its first byte (null without a window).
    pub host: *const u8,
    /// Per 1 MiB chunk: not zero when it or the first 4 KiB after it hold compiled code, so one test of
    /// the lowest address covers a range of up to 4 KiB.
    pub code: [u8; WINDOW_CHUNKS],
}

/// The bank a [`Window`] covers: the last one that can hold it. On the V-Synth XT that is the RAM the
/// expansion added, where its OS and data live.
fn window_bank(ram: &[RamRegion; 2]) -> Option<(&RamRegion, u32)> {
    ram.iter().rev().filter(|r| r.len >= 1 << 24 && r.ptr as usize & 7 == 0).find_map(|r| {
        let len = (1 << r.len.ilog2()).min((WINDOW_CHUNKS as u32) << 20);
        (r.phys_base & (len - 1) == 0).then_some((r, len))
    })
}

impl Window {
    /// The window of the RAM banks `ram`.
    #[must_use]
    pub fn of(ram: &[RamRegion; 2]) -> Option<Window> {
        // The tests of this crate run in P0.
        let segment = if cfg!(test) { 0 } else { 0x8000_0000 };
        window_bank(ram).map(|(r, len)| Window { base: segment | r.phys_base, len })
    }
}

impl WindowMap {
    /// The window's memory in the RAM banks `ram`, with the code pages of `code_bits`.
    #[must_use]
    pub fn of(ram: &[RamRegion; 2], code_bits: &[u64]) -> WindowMap {
        let mut map = WindowMap { host: std::ptr::null(), code: [0; WINDOW_CHUNKS] };
        if let Some((r, len)) = window_bank(ram) {
            map.host = r.ptr;
            for (i, code) in map.code.iter_mut().enumerate().take((len >> 20) as usize) {
                let word = ((r.phys_base >> 20) as usize + i) * 4;
                let bits = |w: usize| code_bits.get(w).copied().unwrap_or(0);
                *code = u8::from((word..word + 4).any(|w| bits(w) != 0) || bits(word + 4) & 1 != 0);
            }
        }
        map
    }

    /// Mark the chunk of the 4 KiB physical page `page`, which holds compiled code now.
    pub fn mark_code_page(&mut self, ram: &[RamRegion; 2], page: u32) {
        if let Some((r, len)) = window_bank(ram)
            && let Some(off) = (page << 12).checked_sub(r.phys_base)
            && off < len
        {
            self.code[(off >> 20) as usize] = 1;
            // The last addresses of a range that starts in the chunk before.
            self.code[(off.saturating_sub(1 << 12) >> 20) as usize] = 1;
        }
    }
}

/// Entries of [`BlockCtx::ram_map`]: one per 16 MiB of the 32-bit address space (`addr >> 24`).
pub const RAM_MAP_LEN: usize = 256;

/// Entries of [`BlockCtx::write_map`]: one per 1 MiB of the 32-bit address space (`addr >> 20`).
pub const WRITE_MAP_LEN: usize = 4096;

/// Sentinel entry in [`BlockCtx::ram_map`] / [`BlockCtx::write_map`] for chunks that are not whole
/// RAM (bit 63 set).
pub const RAM_MAP_INVALID: u64 = 1u64 << 63;

/// Flag bit in [`BlockCtx::write_map`] (bit 62) marking a 1 MiB RAM chunk that holds at least one
/// compiled code page; stores into such chunks run the cold 4 KiB `code_bits` check.
pub const RAM_MAP_CODE: u64 = 1u64 << 62;

/// Bits of the loop-stop bitmap (see [`BlockCtx::stops`]); a power of two.
pub const STOP_BITS: usize = 1 << 20;

/// Bytes of the loop-stop bitmap.
pub const STOP_BYTES: usize = STOP_BITS / 8;

/// The delta RAM map of the RAM banks: for every 16 MiB chunk `t` of the 32-bit space (`t < 0xE0`)
/// whose P0–P3 physical address (`(t & 0x1F) << 24`) is covered entirely by a RAM bank, stores
/// `host_chunk_addr - (t << 24)` so that `map[addr >> 24] + u64::from(addr)` is the exact host
/// pointer with bit 63 clear and low 3 bits equal to `addr & 7`. P4 (`0xE0..0xFF`), non-RAM
/// chunks, or any chunk whose host address would underflow or is unaligned get [`RAM_MAP_INVALID`]
/// (bit 63 set), sending accesses safely to the helper.
#[must_use]
pub fn ram_map(ram: &[RamRegion; 2]) -> [u64; RAM_MAP_LEN] {
    const CHUNK: u64 = 1 << 24;
    const P4: usize = 0xE0;
    let mut map = [RAM_MAP_INVALID; RAM_MAP_LEN];
    for region in ram.iter().filter(|r| r.len != 0) {
        let base = u64::from(region.phys_base);
        let end = base + u64::from(region.len);
        // The physical space of P0–P3 is 29 bits: 32 chunks.
        for chunk in 0..32u64 {
            let start = chunk * CHUNK;
            if start < base || start + CHUNK > end {
                continue;
            }
            let host = region.ptr.wrapping_add((start - base) as usize) as usize as u64;
            if host & 7 != 0 {
                continue;
            }
            for t in (chunk as usize..P4).step_by(32) {
                let vbase = (t as u64) << 24;
                if let Some(delta) = host.checked_sub(vbase)
                    && delta < (1u64 << 62)
                {
                    map[t] = delta;
                }
            }
        }
    }
    map
}

/// The 1 MiB delta write map: like [`ram_map`] at 1 MiB granularity (`addr >> 20`), with
/// [`RAM_MAP_CODE`] (bit 62) set on every 1 MiB chunk whose 4 KiB `code_bits` slice is non-zero.
#[must_use]
pub fn write_map(ram: &[RamRegion; 2], code_bits: &[u64]) -> Box<[u64; WRITE_MAP_LEN]> {
    const CHUNK: u64 = 1 << 20;
    const P4: usize = 0xE00;
    let mut map: Box<[u64; WRITE_MAP_LEN]> = vec![RAM_MAP_INVALID; WRITE_MAP_LEN]
        .into_boxed_slice()
        .try_into()
        .expect("WRITE_MAP_LEN matches");
    for region in ram.iter().filter(|r| r.len != 0) {
        let base = u64::from(region.phys_base);
        let end = base + u64::from(region.len);
        // The physical space of P0–P3 is 29 bits: 512 chunks of 1 MiB.
        for chunk in 0..512u64 {
            let start = chunk * CHUNK;
            if start < base || start + CHUNK > end {
                continue;
            }
            let host = region.ptr.wrapping_add((start - base) as usize) as usize as u64;
            if host & 7 != 0 {
                continue;
            }
            let w0 = (chunk as usize) * 4;
            let has_code = (0..4).any(|i| code_bits.get(w0 + i).copied().unwrap_or(0) != 0);
            let flag = if has_code { RAM_MAP_CODE } else { 0 };
            for t in (chunk as usize..P4).step_by(512) {
                let vbase = (t as u64) << 20;
                if let Some(delta) = host.checked_sub(vbase)
                    && delta < (1u64 << 62)
                {
                    map[t] = delta | flag;
                }
            }
        }
    }
    map
}

/// Mark the 1 MiB chunk containing 4 KiB physical page `phys_page` (`phys >> 12`) as code-bearing
/// across all P0–P3 virtual aliases in `map`.
pub fn mark_write_map_code_page(map: &mut [u64; WRITE_MAP_LEN], phys_page: u32) {
    const P4: usize = 0xE00;
    let chunk = ((phys_page >> 8) & 0x1FF) as usize;
    for t in (chunk..P4).step_by(512) {
        if map[t] != RAM_MAP_INVALID {
            map[t] |= RAM_MAP_CODE;
        }
    }
}

/// Signature of a compiled block: one pointer to its [`BlockCtx`]. Returns the entry of the next
/// block to run in this run, or zero. Compiled blocks use System V on Windows x86_64 (see
/// `codegen::jit_call_conv`) and the C convention elsewhere.
#[cfg(all(windows, target_arch = "x86_64"))]
pub type BlockFn = unsafe extern "sysv64" fn(*mut BlockCtx) -> usize;
/// See the System V variant above.
#[cfg(not(all(windows, target_arch = "x86_64")))]
pub type BlockFn = unsafe extern "C" fn(*mut BlockCtx) -> usize;

/// Step function: runs one step at `pc` and returns `(cycles << 1) | exit`.
pub type StepFn = unsafe extern "C" fn(*mut c_void, u32) -> u32;

/// Budgets of one run, relative to the run's start.
#[derive(Clone, Copy, Debug)]
pub struct Chain {
    /// Relative cycle limit (see [`BlockCtx::cycle_limit`]).
    pub cycle_limit: u64,
    /// Relative step limit (see [`BlockCtx::step_limit`]).
    pub step_limit: u64,
}

/// Accounting for the run being executed.
#[derive(Clone, Copy, Debug)]
pub struct Clock {
    /// Absolute cycle count at run entry.
    start_cycles: u64,
    /// Machine step count at run entry.
    start_steps: u64,
    /// Absolute cycle up to which the devices have been advanced.
    pub synced: u64,
    /// PC of the step in progress.
    cur_pc: u32,
    /// Devices were brought up to date for the step in progress.
    step_synced: bool,
    /// The step in progress must end the run.
    exit: bool,
    /// Why the run left early (`EXIT_*` bits), as far as it is known.
    pub kind: u8,
    /// The host's [`JitHost::event_state`] the run's cycle limit and interrupt were read in.
    events: Option<u64>,
    /// The next device event as the run knows it, in cycles from the run's entry.
    event_limit: u64,
}

/// Everything a step needs, reached through the thunk. Lives on [`execute`]'s stack. The CPU and
/// host are raw pointers so that the environment has no lifetime: `execute` derives them from its
/// `&mut` arguments and does not touch those references until the run returns.
pub struct Env<H: JitHost> {
    cpu: *mut Cpu,
    host: *mut H,
    ctx: *mut BlockCtx,
    clk: Clock,
}

/// The bus a block's steps run on: plain accesses go straight to the host bus, the others sync
/// devices first and end the run after the current step.
struct Wrap<'a, H: JitHost> {
    host: &'a mut H,
    clk: &'a mut Clock,
    ctx: &'a BlockCtx,
}

impl<H: JitHost> Wrap<'_, H> {
    /// Bring devices up to the start of the current step, once per step. Devices are advanced
    /// with the board position of the previous step, as the interpreter has it at that point,
    /// and the board position is then set to the current step for the access itself. In block
    /// timing the step may start past the run's cycle limit (the next device event): the events
    /// in between are then handled here, before the access, later than the interpreter would.
    #[inline(never)]
    fn sync(&mut self) {
        let clk = &mut *self.clk;
        clk.step_synced = true;
        clk.exit = true;
        clk.kind |= EXIT_MMIO;
        let at = clk.start_cycles + self.ctx.cycles;
        if at > clk.synced {
            if self.ctx.steps > 0 {
                self.host.set_position(self.ctx.last_pc, clk.start_steps + self.ctx.steps - 1);
            }
            self.host.advance(clk.synced, at);
            clk.synced = at;
        }
        self.host.set_position(clk.cur_pc, clk.start_steps + self.ctx.steps);
    }

    #[inline]
    fn touch(&mut self, phys: u32, write: bool) {
        if !self.clk.step_synced && !self.host.bus().is_plain_memory(phys, write) {
            self.sync();
        }
    }

    #[inline]
    fn after_write(&mut self) {
        if self.host.bus().code_pages_dirty() {
            self.clk.exit = true;
            self.clk.kind |= EXIT_CODE;
        }
    }
}

impl<H: JitHost> Bus for Wrap<'_, H> {
    #[inline]
    fn read8(&mut self, addr: u32) -> u8 {
        self.touch(addr, false);
        self.host.bus().read8(addr)
    }
    #[inline]
    fn read16(&mut self, addr: u32) -> u16 {
        self.touch(addr, false);
        self.host.bus().read16(addr)
    }
    #[inline]
    fn read32(&mut self, addr: u32) -> u32 {
        self.touch(addr, false);
        self.host.bus().read32(addr)
    }
    #[inline]
    fn write8(&mut self, addr: u32, value: u8) {
        self.touch(addr, true);
        self.host.bus().write8(addr, value);
        self.after_write();
    }
    #[inline]
    fn write16(&mut self, addr: u32, value: u16) {
        self.touch(addr, true);
        self.host.bus().write16(addr, value);
        self.after_write();
    }
    #[inline]
    fn write32(&mut self, addr: u32, value: u32) {
        self.touch(addr, true);
        self.host.bus().write32(addr, value);
        self.after_write();
    }
    fn pending_interrupt(&mut self) -> Option<(u8, u32)> {
        self.host.bus().pending_interrupt()
    }
    fn acknowledge_interrupt(&mut self, intevt: u32) {
        self.host.bus().acknowledge_interrupt(intevt);
    }
}

impl<H: JitHost> Env<H> {
    /// Run one step at `pc` and return the packed `(cycles << 1) | exit` result.
    fn step(&mut self, pc: u32) -> u32 {
        // SAFETY: `cpu`, `host` and `ctx` come from the pointers `execute` made from its live
        // arguments; `execute` is still running and does not touch them during the block calls.
        let (cpu, host, ctx) = unsafe { (&mut *self.cpu, &mut *self.host, &mut *self.ctx) };
        let clk = &mut self.clk;
        clk.cur_pc = pc;
        clk.step_synced = false;
        clk.exit = false;
        let result = {
            let mut wrap = Wrap { host, clk, ctx };
            cpu.step_at(&mut wrap, pc)
        };
        // `execute` adds `ctx.cycles` to `cpu.retired` when the run ends, which matches every
        // inline step (where `retired == cycles`). Subtract `result.cycles` here so helper steps
        // keep only the instructions `Cpu::step_at` actually retired (0 on exception or sleep).
        cpu.retired = cpu.retired.wrapping_sub(u64::from(result.cycles));
        ctx.cycles += u64::from(result.cycles);
        ctx.steps += 1;
        ctx.last_pc = pc;
        if result.ended_block {
            clk.kind |= EXIT_EXC;
        }
        if clk.kind == EXIT_MMIO && !result.ended_block && clk.events.is_some() && host.event_state() == clk.events {
            // The access changed nothing the run was started with: go on, with the budget `resume` gives.
            clk.kind = 0;
            clk.exit = false;
            ctx.cycle_limit = cycle_limit(ctx, clk.event_limit);
        }
        let exit = clk.exit || result.ended_block;
        (result.cycles << 1) | u32::from(exit)
    }
}

/// Monomorphic step function for host type `H`; the pointer it receives is an `Env<H>`.
unsafe extern "C" fn step_thunk<H: JitHost>(env: *mut c_void, pc: u32) -> u32 {
    // SAFETY: `env` is the pointer `execute` made from its live `Env<H>`; the block call is the
    // only user of that environment while it runs.
    let env = unsafe { &mut *env.cast::<Env<H>>() };
    env.step(pc)
}

/// The body of [`jit_step`]: runs the step through the context's thunk.
///
/// # Safety
/// `ctx` must point at the [`BlockCtx`] that [`execute`] passed to a running block, and the
/// block must be running inside that `execute` call.
#[inline]
unsafe fn step_from(ctx: *mut BlockCtx, pc: u32) -> u32 {
    // SAFETY: per the contract above, `ctx` is valid and not otherwise borrowed during the call.
    let (thunk, env) = unsafe { ((*ctx).thunk, (*ctx).env) };
    // SAFETY: `thunk` and `env` were set together by `execute` for the same host type, and the
    // environment is live for the whole run.
    unsafe { thunk(env, pc) }
}

/// Called by compiled code for each step it does not inline: `ctx` is the run's context, `pc`
/// the step's PC. System V on Windows x86_64, to match the compiled code's convention.
///
/// # Safety
/// `ctx` must point at the [`BlockCtx`] that [`execute`] passed to a running block, and the
/// block must be running inside that `execute` call.
#[cfg(all(windows, target_arch = "x86_64"))]
pub unsafe extern "sysv64" fn jit_step(ctx: *mut BlockCtx, pc: u32) -> u32 {
    // SAFETY: the contract is the caller's, passed on unchanged.
    unsafe { step_from(ctx, pc) }
}

/// Called by compiled code for each step it does not inline: `ctx` is the run's context, `pc`
/// the step's PC.
///
/// # Safety
/// `ctx` must point at the [`BlockCtx`] that [`execute`] passed to a running block, and the
/// block must be running inside that `execute` call.
#[cfg(not(all(windows, target_arch = "x86_64")))]
pub unsafe extern "C" fn jit_step(ctx: *mut BlockCtx, pc: u32) -> u32 {
    // SAFETY: the contract is the caller's, passed on unchanged.
    unsafe { step_from(ctx, pc) }
}

/// A cycle limit that keeps a run within `step_limit`: every step takes at least one cycle, so while
/// the cycles are below it, no block started brings the steps past the limit. The hand-written
/// backend's code tests the cycles alone. A run may end up to a block's length before the step limit.
fn steps_as_cycles(step_limit: u64) -> u64 {
    step_limit.saturating_sub(crate::discover::MAX_BLOCK_STEPS as u64)
}

/// The cycle limit of a run that goes on from here with the next event at `event_limit`. The steps left are
/// counted from here: a step may take more than one cycle, so the run may have met the old limit with
/// most of its steps still to go.
fn cycle_limit(ctx: &BlockCtx, event_limit: u64) -> u64 {
    event_limit.min(ctx.cycles.saturating_add(steps_as_cycles(ctx.step_limit.saturating_sub(ctx.steps))))
}

/// The hand-written backend's code left the run. Set it up to go on at the CPU's PC, as the
/// dispatcher would start the next run: true when it does, with the block to enter in `ctx.entry`.
/// After a device access or at the cycle limit the devices are brought up to date first; a step that
/// ran on the helper without one (an access to a register of the CPU itself) left for no other
/// reason. Anything the dispatcher has to see (an interrupt, a stop, a block that is not linked or that
/// became hot) ends the run.
fn resume<H: JitHost>(ctx: &mut BlockCtx, clk: &mut Clock, cpu: &Cpu, host: &mut H, dn: bool, hot: u64) -> bool {
    if clk.kind & !EXIT_MMIO != 0 || cpu.is_sleeping() {
        return false;
    }
    if clk.kind != 0 || ctx.cycles >= ctx.cycle_limit {
        let now = clk.start_cycles + ctx.cycles;
        host.set_position(ctx.last_pc, clk.start_steps + ctx.steps - 1);
        host.advance(clk.synced, now);
        clk.synced = now;
        let Some(budget) = host.resume(cpu, now) else {
            return false;
        };
        clk.event_limit = budget.limit - clk.start_cycles;
        ctx.cycle_limit = cycle_limit(ctx, clk.event_limit);
        if ctx.cycles >= ctx.cycle_limit {
            return false;
        }
        ctx.irq = budget.irq;
        clk.events = host.event_state();
    } else if cpu.sr & (sh4::cpu::sr::BL | sh4::cpu::sr::IMASK) < ctx.irq || host.bus().code_pages_dirty() {
        return false;
    }
    let (pc, key) = (cpu.pc, Key::of_cpu(cpu));
    if (cpu.fpscr & sh4::cpu::fpscr::DN != 0) != dn {
        return false;
    }
    let bit = (pc >> 1) as usize & (STOP_BITS - 1);
    let slot = ((pc >> 1) ^ (pc >> 13) ^ u32::from(key.bits())) as usize & (DIRECT_SLOTS - 1);
    // SAFETY: `stops` has `STOP_BYTES` bytes and `links` and `link_hits` have `DIRECT_SLOTS` entries for the
    // whole run (see `BlockCtx`), and the masks keep the indices inside. The compiled code is not
    // running.
    let (stop, link, hits) = unsafe {
        (*ctx.stops.add(bit >> 3) >> (bit & 7) & 1 != 0, *ctx.links.add(slot), &mut *ctx.link_hits.add(slot))
    };
    let steps = u64::from(link.key_steps >> 8);
    if stop || link.pc != pc || link.key_bits() != key.bits() || link.func == 0 || ctx.steps + steps > ctx.step_limit {
        return false;
    }
    if hot > 0 {
        // Compiled code that counted up to `hot` left for the dispatcher to see it.
        let reached = *hits == hot;
        *hits += 1;
        if reached || *hits == hot {
            return false;
        }
    }
    clk.kind = 0;
    ctx.entry = link.func;
    true
}

/// Run compiled block `func` against `cpu` and `host`, starting at `start`, and chain into the
/// compiled blocks reachable through `links` while `chain` allows.
///
/// `ram_map` is the RAM map of the bus `host` runs on (see [`ram_map`]); the caller keeps it valid
/// for the call. `entry` is the first fragment when `func` is the hand-written backend's entry stub,
/// zero otherwise.
#[allow(clippy::too_many_arguments, reason = "the run's function, state, host, budgets and the tables it reads")]
pub fn execute<H: JitHost>(
    func: BlockFn,
    cpu: &mut Cpu,
    host: &mut H,
    start: Start,
    chain: Chain,
    links: &mut [Link],
    link_hits: &mut [u64],
    jumps: &[Link],
    ram_map: *const [u64; RAM_MAP_LEN],
    write_map: *const [u64; WRITE_MAP_LEN],
    window: &WindowMap,
    stops: *const u8,
    hw_dn_scoped: bool,
    entry: usize,
    hot: u64,
) -> RunOutcome {
    let cpu_ptr = std::ptr::from_mut(cpu);
    let code_bits = host.bus().code_page_bits().as_ptr();
    let mut ctx = BlockCtx {
        env: std::ptr::null_mut(),
        thunk: step_thunk::<H>,
        cpu: cpu_ptr,
        links: links.as_mut_ptr(),
        link_hits: link_hits.as_mut_ptr(),
        jumps: jumps.as_ptr(),
        cycles: 0,
        steps: 0,
        cycle_limit: chain.cycle_limit.min(steps_as_cycles(chain.step_limit)),
        step_limit: chain.step_limit,
        last_pc: 0,
        irq: host.bus().pending_interrupt().map_or(0, |(level, _)| u32::from(level) << 4),
        ram_map,
        write_map,
        code_bits,
        stops,
        entry,
        helper: jit_step as *const () as usize,
        chains: 0,
        window: *window,
        one: 1.0,
        sign: 0x8000_0000,
        no_sign: 0x7FFF_FFFF,
    };
    let dn = cpu.fpscr & sh4::cpu::fpscr::DN != 0;
    let _dn_guard = if hw_dn_scoped { None } else { Some(HwDnGuard::enter(dn)) };
    let _dn_pause = HwDnPause::pause(hw_dn_scoped, dn);
    let events = host.event_state();
    let mut env = Env {
        cpu: cpu_ptr,
        host: std::ptr::from_mut(host),
        ctx: &raw mut ctx,
        clk: Clock {
            start_cycles: start.cycles,
            start_steps: start.steps,
            synced: start.cycles,
            cur_pc: 0,
            step_synced: false,
            exit: false,
            kind: 0,
            events,
            event_limit: chain.cycle_limit,
        },
    };
    ctx.env = (&raw mut env).cast::<c_void>();
    let mut f = func;
    let mut entries = 0u64;
    let host_resumes = host.resumes();
    loop {
        entries += 1;
        // SAFETY: `f` is the entry of a block compiled for this process by `codegen` with the
        // signature `BlockFn`, or a non-zero return of such a block, which the code generator only
        // makes for blocks that are live in the link table; or it is the hand-written backend's
        // entry stub, which has the `BlockFn` signature and calls `ctx.entry`, which the caller
        // guarantees is a live fragment of that backend (fragments chain only to live fragments).
        // `ctx` and the environment it points at outlive the call, and the compiled code only
        // calls `jit_step` (directly or through `ctx.helper`) with this context.
        let next = unsafe { f(&raw mut ctx) };
        if next == 0 {
            if entry == 0 || !host_resumes {
                break;
            }
            // SAFETY: the pointers `env` holds for the steps; no compiled code is running.
            let (cpu, host) = unsafe { (&*env.cpu, &mut *env.host) };
            if resume(&mut ctx, &mut env.clk, cpu, host, dn, hot) {
                continue;
            }
            break;
        }
        // SAFETY: a non-zero return is the entry of a live compiled block (see above).
        f = unsafe { std::mem::transmute::<usize, BlockFn>(next) };
    }
    cpu.retired = cpu.retired.wrapping_add(ctx.cycles);
    RunOutcome {
        steps: ctx.steps,
        cycles: ctx.cycles,
        synced: env.clk.synced,
        last_pc: ctx.last_pc,
        exit: env.clk.kind,
        entries: entries + ctx.chains,
    }
}
