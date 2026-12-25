//! CPU state, memory access, step loop, delay slots, exceptions and interrupts.
//!
//! Executor modules (`exec_int.rs`, `exec_ctrl.rs`, `exec_fpu.rs`) add `impl Cpu` blocks with
//! one `exec_*` function each. They read/write memory ONLY through [`Cpu::read8`] … [`Cpu::write32`]
//! (which do alignment checks, address translation and on-chip register interception) and report
//! control flow through [`Flow`] and faults through [`Exception`].

use serde::{Deserialize, Serialize};

use crate::Bus;
use crate::decode::{Group, decode};

/// SR bit masks.
/// Byte offsets of the CPU fields that JIT-compiled code reads and writes directly. They are
/// `offset_of!` values of this crate's layout, so they stay correct for any build.
pub mod jit_layout {
    use super::Cpu;
    use std::mem::offset_of;

    /// Offset of `Cpu::r` (the visible R0–R15).
    pub const R: usize = offset_of!(Cpu, r);
    /// Offset of `Cpu::sr`.
    pub const SR: usize = offset_of!(Cpu, sr);
    /// Offset of `Cpu::pr`.
    pub const PR: usize = offset_of!(Cpu, pr);
    /// Offset of `Cpu::pc`.
    pub const PC: usize = offset_of!(Cpu, pc);
    /// Offset of `Cpu::cur_pc`.
    pub const CUR_PC: usize = offset_of!(Cpu, cur_pc);
    /// Offset of `Cpu::in_slot` (one byte).
    pub const IN_SLOT: usize = offset_of!(Cpu, in_slot);
    /// Offset of `Cpu::retired`.
    pub const RETIRED: usize = offset_of!(Cpu, retired);
}

pub mod sr {
    /// T flag.
    pub const T: u32 = 1 << 0;
    /// S flag (MAC saturation).
    pub const S: u32 = 1 << 1;
    /// Interrupt mask, bits 7..4.
    pub const IMASK: u32 = 0xF << 4;
    /// Q flag (division).
    pub const Q: u32 = 1 << 8;
    /// M flag (division).
    pub const M: u32 = 1 << 9;
    /// FPU disable.
    pub const FD: u32 = 1 << 15;
    /// Exception/interrupt block.
    pub const BL: u32 = 1 << 28;
    /// Register bank select (effective only when MD = 1).
    pub const RB: u32 = 1 << 29;
    /// Privileged mode.
    pub const MD: u32 = 1 << 30;
    /// Bits that exist in SR; all others read as 0.
    pub const VALID: u32 = T | S | IMASK | Q | M | FD | BL | RB | MD;
}

/// FPSCR bit masks.
pub mod fpscr {
    /// Rounding mode, bits 1..0 (0 = nearest, 1 = zero).
    pub const RM: u32 = 0b11;
    /// Flag bits 6..2 (V, Z, O, U, I).
    pub const FLAG: u32 = 0x1F << 2;
    /// Enable bits 11..7.
    pub const ENABLE: u32 = 0x1F << 7;
    /// Cause bits 17..12 (E, V, Z, O, U, I).
    pub const CAUSE: u32 = 0x3F << 12;
    /// Denormals are zero.
    pub const DN: u32 = 1 << 18;
    /// Precision: 0 = single, 1 = double.
    pub const PR: u32 = 1 << 19;
    /// Transfer size: 0 = 32-bit FMOV, 1 = 64-bit pair FMOV.
    pub const SZ: u32 = 1 << 20;
    /// FR bank select: which physical bank is visible as FR0–FR15.
    pub const FR: u32 = 1 << 21;
    /// Bits that exist in FPSCR.
    pub const VALID: u32 = 0x003F_FFFF;
}

/// A CPU exception raised by an executor or by a memory access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exception {
    /// `trapa #imm`.
    Trap(u8),
    /// General illegal instruction.
    Illegal,
    /// Illegal instruction in a delay slot (incl. a branch in a slot).
    SlotIllegal,
    /// FPU instruction while SR.FD = 1.
    FpuDisabled,
    /// FPU instruction in a delay slot while SR.FD = 1.
    SlotFpuDisabled,
    /// Misaligned (or otherwise invalid) data read / instruction fetch at the given address.
    ReadAddressError(u32),
    /// Misaligned data write at the given address.
    WriteAddressError(u32),
}

impl Exception {
    /// EXPEVT code for this exception.
    #[must_use]
    pub const fn expevt(self) -> u32 {
        match self {
            Self::ReadAddressError(_) => 0x0E0,
            Self::WriteAddressError(_) => 0x100,
            Self::Trap(_) => 0x160,
            Self::Illegal => 0x180,
            Self::SlotIllegal => 0x1A0,
            Self::FpuDisabled => 0x800,
            Self::SlotFpuDisabled => 0x820,
        }
    }
}

/// What the instruction did to the program counter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    /// Fall through to the next instruction (PC + 2).
    Next,
    /// Non-delayed branch (BT/BF taken): continue at the target.
    Jump(u32),
    /// Delayed branch: execute the slot at PC + 2, then continue at the target.
    Delayed(u32),
}

/// P4 address of PTEA, the CCN register whose writes also reach the bus (see [`crate::Bus`]).
pub const PTEA: u32 = 0xFF00_0034;

/// Result type for executors and memory helpers.
pub type ExResult<T> = Result<T, Exception>;

/// Cache-controller (CCN) registers, held inside the CPU.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[allow(missing_docs)]
pub struct Ccn {
    pub pteh: u32,
    pub ptel: u32,
    pub ttb: u32,
    pub tea: u32,
    pub mmucr: u32,
    pub basra: u32,
    pub basrb: u32,
    pub ccr: u32,
    pub tra: u32,
    pub expevt: u32,
    pub intevt: u32,
    pub ptea: u32,
    pub qacr0: u32,
    pub qacr1: u32,
}

/// SH-4 CPU state. Registers are public for debugging and tracing.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Cpu {
    /// Visible general registers R0–R15 (R0–R7 belong to the bank selected by SR.MD & SR.RB).
    pub r: [u32; 16],
    /// The non-selected bank of R0–R7.
    pub r_bank: [u32; 8],
    /// Status register. Write it via [`Cpu::set_sr`] so register banks swap correctly.
    pub sr: u32,
    /// Global base register.
    pub gbr: u32,
    /// Vector base register.
    pub vbr: u32,
    /// Saved status register.
    pub ssr: u32,
    /// Saved program counter.
    pub spc: u32,
    /// Saved R15.
    pub sgr: u32,
    /// Debug base register.
    pub dbr: u32,
    /// Multiply-accumulate high.
    pub mach: u32,
    /// Multiply-accumulate low.
    pub macl: u32,
    /// Procedure register (return address).
    pub pr: u32,
    /// Address of the next instruction to execute.
    pub pc: u32,
    /// FPU status/control. Plain field: bank selection is dynamic (see [`Cpu::fbank`]).
    pub fpscr: u32,
    /// FPU communication register.
    pub fpul: u32,
    /// Floating-point registers as raw bits, indexed `[physical bank][reg]`.
    /// The visible FR bank is `fr[self.fbank()]`, the XF bank is `fr[self.fbank() ^ 1]`.
    pub fr: [[u32; 16]; 2],
    /// On-chip cache-controller registers.
    pub ccn: Ccn,
    /// Address of the instruction currently executing (valid inside executors).
    pub(crate) cur_pc: u32,
    /// True while the current instruction executes in a delay slot.
    pub(crate) in_slot: bool,
    sleeping: bool,
    pub(crate) sq: [[u32; 8]; 2],
    mmu_warned: bool,
    /// Instructions retired since reset (a delay slot counts separately).
    pub retired: u64,
    /// Stores issued through [`Cpu::write8`], [`Cpu::write16`], [`Cpu::write32`] and PREF
    /// flushes since reset. Transient: used to recognise store-free loops, not part of the state.
    #[serde(skip)]
    store_ops: Transient,
    /// Loads of the CCN registers (P4 `0xFF00_0000..0xFF00_0040`) through [`Cpu::read8`],
    /// [`Cpu::read16`] and [`Cpu::read32`] since reset. Transient, like `store_ops`.
    #[serde(skip)]
    ccn_reads: Transient,
    /// General exceptions raised (TRAPA, illegal instructions, address errors, FPU disabled)
    /// since reset; accepted interrupts are not counted. Transient, like `store_ops`.
    #[serde(skip)]
    exceptions: Transient,
}

/// A transient counter. Left out of `Debug` so that a restored CPU prints the same
/// architectural state as the one it was saved from.
#[derive(Clone, Copy, Default)]
pub struct Transient(u64);

impl std::fmt::Debug for Transient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Transient")
    }
}

/// Parts of the CPU state that [`Cpu::same_state_except`] lets differ. Every other field of
/// [`Cpu::same_architectural_state`] is compared.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools, reason = "independent state groups that may differ")]
pub struct MayDiffer {
    /// General registers of the visible bank, bit `i` for `Ri`.
    pub r: u16,
    /// `fr`, `fpul` and `fpscr`.
    pub fpu: bool,
    /// `ssr`, `spc`, `sgr` and `dbr`.
    pub exc: bool,
    /// The CCN event registers: `intevt`, `expevt`, `tra` and `tea`.
    pub events: bool,
    /// The other general-register bank (`r_bank`).
    pub bank: bool,
    /// `mach` and `macl`.
    pub mac: bool,
    /// The 64-byte store queues (`sq`).
    pub sq: bool,
}

impl MayDiffer {
    /// Nothing may differ: the comparison is [`Cpu::same_architectural_state`].
    pub const NOTHING: Self =
        Self { r: 0, fpu: false, exc: false, events: false, bank: false, mac: false, sq: false };
}

/// Outcome of [`Cpu::step_at`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepResult {
    /// Cycles the step took: 2 for a delayed branch with its slot, 1 otherwise.
    pub cycles: u32,
    /// True when the step raised an exception (the PC now points at the handler).
    pub ended_block: bool,
}

impl Default for Cpu {
    fn default() -> Self {
        Self::new()
    }
}

impl Cpu {
    /// A CPU in the power-on reset state.
    #[must_use]
    pub fn new() -> Self {
        let mut cpu = Self {
            r: [0; 16],
            r_bank: [0; 8],
            sr: 0,
            gbr: 0,
            vbr: 0,
            ssr: 0,
            spc: 0,
            sgr: 0,
            dbr: 0,
            mach: 0,
            macl: 0,
            pr: 0,
            pc: 0,
            fpscr: 0,
            fpul: 0,
            fr: [[0; 16]; 2],
            ccn: Ccn::default(),
            cur_pc: 0,
            in_slot: false,
            sleeping: false,
            sq: [[0; 8]; 2],
            mmu_warned: false,
            retired: 0,
            store_ops: Transient::default(),
            ccn_reads: Transient::default(),
            exceptions: Transient::default(),
        };
        cpu.reset();
        cpu
    }

    /// Power-on reset: PC = 0xA000_0000, SR = MD|RB|BL|IMASK=15, VBR = 0, FPSCR = 0x0004_0001.
    pub fn reset(&mut self) {
        self.sr = sr::MD | sr::RB | sr::BL | sr::IMASK;
        self.pc = 0xA000_0000;
        self.vbr = 0;
        self.fpscr = 0x0004_0001;
        self.ccn = Ccn::default();
        self.sleeping = false;
        self.in_slot = false;
    }

    /// True after SLEEP until an interrupt is accepted.
    #[must_use]
    pub fn is_sleeping(&self) -> bool {
        self.sleeping
    }

    /// Whether two CPUs hold the same architectural state: every register, control register,
    /// the CCN and store-queue state, the delay-slot and sleep flags. The retired-instruction
    /// counter and the transient counters are not part of it.
    #[must_use]
    pub fn same_architectural_state(&self, other: &Cpu) -> bool {
        self.same_state_except(other, MayDiffer::NOTHING)
    }

    /// [`Cpu::same_architectural_state`], except that the fields in `may` are not compared.
    #[must_use]
    pub fn same_state_except(&self, other: &Cpu, may: MayDiffer) -> bool {
        let gprs = (0..16).all(|i| may.r & (1 << i) != 0 || self.r[i] == other.r[i]);
        let fpu = may.fpu || (self.fpscr == other.fpscr && self.fpul == other.fpul && self.fr == other.fr);
        let exc = may.exc
            || (self.ssr == other.ssr && self.spc == other.spc && self.sgr == other.sgr && self.dbr == other.dbr);
        let (a, b) = (&self.ccn, &other.ccn);
        let events =
            may.events || (a.tra == b.tra && a.expevt == b.expevt && a.intevt == b.intevt && a.tea == b.tea);
        let bank = may.bank || self.r_bank == other.r_bank;
        let mac = may.mac || (self.mach == other.mach && self.macl == other.macl);
        let sq = may.sq || self.sq == other.sq;
        gprs && fpu && exc && events && bank && mac && sq
            && self.sr == other.sr
            && self.gbr == other.gbr
            && self.vbr == other.vbr
            && self.pr == other.pr
            && self.pc == other.pc
            && a.pteh == b.pteh
            && a.ptel == b.ptel
            && a.ttb == b.ttb
            && a.mmucr == b.mmucr
            && a.basra == b.basra
            && a.basrb == b.basrb
            && a.ccr == b.ccr
            && a.ptea == b.ptea
            && a.qacr0 == b.qacr0
            && a.qacr1 == b.qacr1
            && self.in_slot == other.in_slot
            && self.sleeping == other.sleeping
            && self.mmu_warned == other.mmu_warned
    }

    /// Set while executing SLEEP (used by `exec_ctrl`).
    pub(crate) fn enter_sleep(&mut self) {
        self.sleeping = true;
    }

    // ---------------- registers ----------------

    /// T flag.
    #[must_use]
    #[inline]
    pub fn t(&self) -> bool {
        self.sr & sr::T != 0
    }

    /// Set or clear the T flag.
    #[inline]
    pub fn set_t(&mut self, t: bool) {
        self.sr = (self.sr & !sr::T) | u32::from(t);
    }

    /// True when the privileged register bank 1 is selected.
    const fn bank1(sr: u32) -> bool {
        sr & sr::MD != 0 && sr & sr::RB != 0
    }

    /// Write SR, swapping R0–R7 with the other bank when the selected bank changes.
    pub fn set_sr(&mut self, value: u32) {
        let value = value & sr::VALID;
        if Self::bank1(self.sr) != Self::bank1(value) {
            for i in 0..8 {
                std::mem::swap(&mut self.r[i], &mut self.r_bank[i]);
            }
        }
        self.sr = value;
    }

    /// Index of the physical FPU bank currently visible as FR0–FR15.
    #[must_use]
    #[inline]
    pub fn fbank(&self) -> usize {
        ((self.fpscr >> 21) & 1) as usize
    }

    // ---------------- memory ----------------

    /// Classify a virtual address: `Some(p4_address)` for on-chip space (P4 or its area-7
    /// mirror), otherwise `None` and the physical address is `va & 0x1FFF_FFFF`.
    #[inline]
    fn p4(va: u32) -> Option<u32> {
        if va >= 0xE000_0000 {
            Some(va)
        } else if va & 0x1FFF_FFFF >= 0x1F00_0000 {
            Some(va | 0xE000_0000)
        } else {
            None
        }
    }

    /// After an on-chip write to the word at `p4_word`: a PTEA write is also passed to the bus as
    /// a 32-bit write of the register's new value at [`PTEA`] (see [`crate::Bus`]). PTEA.SA selects
    /// the PCMCIA space of area 5, which the board decodes; nothing else on chip goes out.
    #[inline]
    fn after_internal_write<B: Bus>(&self, bus: &mut B, p4_word: u32) {
        if p4_word == PTEA {
            bus.write32(PTEA, self.ccn.ptea);
        }
    }

    fn ccn_index(p4: u32) -> Option<usize> {
        (0xFF00_0000..0xFF00_0040)
            .contains(&p4)
            .then_some(((p4 & 0x3F) >> 2) as usize)
    }

    fn ccn_read(&self, idx: usize) -> u32 {
        let c = &self.ccn;
        match idx {
            0 => c.pteh,
            1 => c.ptel,
            2 => c.ttb,
            3 => c.tea,
            4 => c.mmucr,
            5 => c.basra,
            6 => c.basrb,
            7 => c.ccr,
            8 => c.tra,
            9 => c.expevt,
            10 => c.intevt,
            13 => c.ptea,
            14 => c.qacr0,
            15 => c.qacr1,
            _ => 0,
        }
    }

    fn ccn_write(&mut self, idx: usize, v: u32) {
        let c = &mut self.ccn;
        match idx {
            0 => c.pteh = v,
            1 => c.ptel = v,
            2 => c.ttb = v,
            3 => c.tea = v,
            4 => {
                if v & 1 != 0 && !self.mmu_warned {
                    #[cfg(any(debug_assertions, feature = "profiling"))]
                    eprintln!("sh4: MMUCR.AT set ({v:#010x}); MMU not emulated, identity mapping kept");
                    self.mmu_warned = true;
                }
                c.mmucr = v & !(1 << 2); // TI self-clears
            }
            5 => c.basra = v,
            6 => c.basrb = v,
            7 => c.ccr = v & !((1 << 11) | (1 << 3)), // ICI / OCI self-clear
            8 => c.tra = v,
            9 => c.expevt = v,
            10 => c.intevt = v,
            13 => c.ptea = v,
            14 => c.qacr0 = v,
            15 => c.qacr1 = v,
            _ => {}
        }
    }

    /// Internal on-chip read for a load, counted in `ccn_reads` when it reads a CCN register.
    #[inline]
    fn internal_load(&mut self, p4: u32) -> Option<u32> {
        if Self::ccn_index(p4).is_some() {
            self.ccn_reads.0 += 1;
        }
        self.internal_read(p4)
    }

    /// Internal on-chip read; `None` means "pass to the bus".
    fn internal_read(&self, p4: u32) -> Option<u32> {
        if let Some(i) = Self::ccn_index(p4) {
            Some(self.ccn_read(i))
        } else if (0xE000_0000..0xE400_0000).contains(&p4) {
            Some(self.sq[((p4 >> 5) & 1) as usize][((p4 >> 2) & 7) as usize])
        } else if (0xF000_0000..0xF800_0000).contains(&p4) {
            Some(0) // cache / TLB address and data arrays
        } else {
            None
        }
    }

    /// Internal on-chip write; returns `true` if handled.
    fn internal_write(&mut self, p4: u32, v: u32) -> bool {
        if let Some(i) = Self::ccn_index(p4) {
            self.ccn_write(i, v);
            true
        } else if (0xE000_0000..0xE400_0000).contains(&p4) {
            self.sq[((p4 >> 5) & 1) as usize][((p4 >> 2) & 7) as usize] = v;
            true
        } else {
            (0xF000_0000..0xF800_0000).contains(&p4)
        }
    }

    /// Read a byte (sign/zero extension is the caller's job).
    ///
    /// # Errors
    /// Never fails today; returns `ExResult` for uniformity with the wider accesses.
    #[inline]
    pub fn read8<B: Bus>(&mut self, bus: &mut B, va: u32) -> ExResult<u8> {
        Ok(match Self::p4(va) {
            None => bus.read8(va & 0x1FFF_FFFF),
            Some(p4) => match self.internal_load(p4 & !3) {
                Some(w) => (w >> ((p4 & 3) * 8)) as u8,
                None => bus.read8(p4),
            },
        })
    }

    /// Read a 16-bit word.
    ///
    /// # Errors
    /// [`Exception::ReadAddressError`] if `va` is not 2-byte aligned.
    #[inline]
    pub fn read16<B: Bus>(&mut self, bus: &mut B, va: u32) -> ExResult<u16> {
        if va & 1 != 0 {
            return Err(Exception::ReadAddressError(va));
        }
        Ok(match Self::p4(va) {
            None => bus.read16(va & 0x1FFF_FFFF),
            Some(p4) => match self.internal_load(p4 & !3) {
                Some(w) => (w >> ((p4 & 2) * 8)) as u16,
                None => bus.read16(p4),
            },
        })
    }

    /// Read a 32-bit longword.
    ///
    /// # Errors
    /// [`Exception::ReadAddressError`] if `va` is not 4-byte aligned.
    #[inline]
    pub fn read32<B: Bus>(&mut self, bus: &mut B, va: u32) -> ExResult<u32> {
        if va & 3 != 0 {
            return Err(Exception::ReadAddressError(va));
        }
        Ok(match Self::p4(va) {
            None => bus.read32(va & 0x1FFF_FFFF),
            Some(p4) => self.internal_load(p4).unwrap_or_else(|| bus.read32(p4)),
        })
    }

    /// Number of stores issued since reset (see the `store_ops` field).
    #[must_use]
    #[inline]
    pub const fn store_ops(&self) -> u64 {
        self.store_ops.0
    }

    /// Number of CCN register loads since reset (see the `ccn_reads` field).
    #[must_use]
    #[inline]
    pub const fn ccn_reads(&self) -> u64 {
        self.ccn_reads.0
    }

    /// Number of general exceptions raised since reset (see the `exceptions` field).
    #[must_use]
    #[inline]
    pub const fn exceptions(&self) -> u64 {
        self.exceptions.0
    }

    /// Write a byte.
    ///
    /// # Errors
    /// Never fails today.
    #[inline]
    pub fn write8<B: Bus>(&mut self, bus: &mut B, va: u32, v: u8) -> ExResult<()> {
        match Self::p4(va) {
            None => bus.write8(va & 0x1FFF_FFFF, v),
            Some(p4) => {
                self.store_ops.0 += 1;
                if let Some(old) = self.internal_read(p4 & !3) {
                    let sh = (p4 & 3) * 8;
                    let merged = (old & !(0xFF << sh)) | (u32::from(v) << sh);
                    self.internal_write(p4 & !3, merged);
                    self.after_internal_write(bus, p4 & !3);
                } else {
                    bus.write8(p4, v);
                }
            }
        }
        Ok(())
    }

    /// Write a 16-bit word.
    ///
    /// # Errors
    /// [`Exception::WriteAddressError`] if `va` is not 2-byte aligned.
    #[inline]
    pub fn write16<B: Bus>(&mut self, bus: &mut B, va: u32, v: u16) -> ExResult<()> {
        if va & 1 != 0 {
            return Err(Exception::WriteAddressError(va));
        }
        match Self::p4(va) {
            None => bus.write16(va & 0x1FFF_FFFF, v),
            Some(p4) => {
                self.store_ops.0 += 1;
                if let Some(old) = self.internal_read(p4 & !3) {
                    let sh = (p4 & 2) * 8;
                    let merged = (old & !(0xFFFF << sh)) | (u32::from(v) << sh);
                    self.internal_write(p4 & !3, merged);
                    self.after_internal_write(bus, p4 & !3);
                } else {
                    bus.write16(p4, v);
                }
            }
        }
        Ok(())
    }

    /// Write a 32-bit longword.
    ///
    /// # Errors
    /// [`Exception::WriteAddressError`] if `va` is not 4-byte aligned.
    #[inline]
    pub fn write32<B: Bus>(&mut self, bus: &mut B, va: u32, v: u32) -> ExResult<()> {
        if va & 3 != 0 {
            return Err(Exception::WriteAddressError(va));
        }
        match Self::p4(va) {
            None => bus.write32(va & 0x1FFF_FFFF, v),
            Some(p4) => {
                self.store_ops.0 += 1;
                if self.internal_write(p4, v) {
                    self.after_internal_write(bus, p4);
                } else {
                    bus.write32(p4, v);
                }
            }
        }
        Ok(())
    }

    /// PREF @addr: if `addr` is in the store-queue area, burst the selected 32-byte queue to
    /// `(QACRn[4:2] << 26) | (addr & 0x03FF_FFE0)`. Otherwise a no-op.
    pub fn store_queue_flush<B: Bus>(&mut self, bus: &mut B, addr: u32) {
        if !(0xE000_0000..0xE400_0000).contains(&addr) {
            return;
        }
        let q = ((addr >> 5) & 1) as usize;
        let qacr = if q == 0 { self.ccn.qacr0 } else { self.ccn.qacr1 };
        let base = (((qacr >> 2) & 7) << 26) | (addr & 0x03FF_FFE0);
        self.store_ops.0 += 1;
        for (i, &word) in self.sq[q].iter().enumerate() {
            bus.write32(base + 4 * i as u32, word);
        }
    }

    fn fetch<B: Bus>(&mut self, bus: &mut B, pc: u32) -> ExResult<u16> {
        if pc & 1 != 0 {
            return Err(Exception::ReadAddressError(pc));
        }
        Ok(bus.read16(pc & 0x1FFF_FFFF))
    }

    // ---------------- execution ----------------

    fn exec_one<B: Bus>(&mut self, bus: &mut B, pc: u32, in_slot: bool) -> ExResult<Flow> {
        let raw = self.fetch(bus, pc)?;
        let op = decode(raw);
        if in_slot && op.is_branch() {
            return Err(Exception::SlotIllegal);
        }
        self.cur_pc = pc;
        self.in_slot = in_slot;
        self.retired += 1;
        match op.group() {
            Group::Int => self.exec_int(bus, op, raw),
            Group::Ctrl => self.exec_ctrl(bus, op, raw),
            Group::Fpu if self.sr & sr::FD != 0 => Err(if in_slot {
                Exception::SlotFpuDisabled
            } else {
                Exception::FpuDisabled
            }),
            Group::Fpu => self.exec_fpu(bus, op, raw),
            Group::Illegal => Err(if in_slot {
                Exception::SlotIllegal
            } else {
                Exception::Illegal
            }),
        }
    }

    /// Enter a general exception. `pc` is the faulting instruction, `branch_pc` the branch
    /// owning the delay slot when the fault happened in a slot.
    fn raise(&mut self, e: Exception, pc: u32, branch_pc: Option<u32>) {
        self.exceptions.0 += 1;
        let spc = match e {
            Exception::Trap(_) => pc.wrapping_add(2),
            _ => branch_pc.unwrap_or(pc),
        };
        match e {
            Exception::Trap(imm) => self.ccn.tra = u32::from(imm) << 2,
            Exception::ReadAddressError(a) | Exception::WriteAddressError(a) => self.ccn.tea = a,
            _ => {}
        }
        self.ccn.expevt = e.expevt();
        self.ssr = self.sr;
        self.spc = spc;
        self.sgr = self.r[15];
        self.set_sr(self.sr | sr::MD | sr::RB | sr::BL);
        self.pc = self.vbr.wrapping_add(0x100);
    }

    fn take_interrupt<B: Bus>(&mut self, bus: &mut B, intevt: u32) {
        self.ccn.intevt = intevt;
        self.ssr = self.sr;
        self.spc = self.pc;
        self.sgr = self.r[15];
        self.set_sr(self.sr | sr::MD | sr::RB | sr::BL);
        self.pc = self.vbr.wrapping_add(0x600);
        self.sleeping = false;
        bus.acknowledge_interrupt(intevt);
    }

    /// Execute one instruction (a taken delayed branch executes together with its slot).
    /// Pending interrupts are accepted before the instruction. Returns approximate cycles.
    pub fn step<B: Bus>(&mut self, bus: &mut B) -> u32 {
        if self.sr & sr::BL == 0
            && let Some((level, intevt)) = bus.pending_interrupt()
            && u32::from(level) > (self.sr & sr::IMASK) >> 4
        {
            self.take_interrupt(bus, intevt);
            return 1;
        }
        if self.sleeping {
            return 1;
        }
        let pc = self.pc;
        self.exec_step(bus, pc).0
    }

    /// Execute one step at `pc` (which must be the current PC) without the interrupt and sleep
    /// checks of [`Cpu::step`]. This is the unit the JIT runs for each step of a compiled block:
    /// the caller has already decided that no interrupt is acceptable and the CPU is awake.
    ///
    /// `ended_block` is true when the step raised an exception, so the PC no longer follows the
    /// block; a branch reports `ended_block = false` and leaves the next PC in [`Cpu::pc`].
    pub fn step_at<B: Bus>(&mut self, bus: &mut B, pc: u32) -> StepResult {
        debug_assert_eq!(pc, self.pc, "step_at must run at the current PC");
        let (cycles, raised) = self.exec_step(bus, pc);
        StepResult { cycles, ended_block: raised }
    }

    /// One step (one instruction, or a delayed branch with its slot) at `pc`: returns its cycles
    /// and whether an exception was raised. Shared by [`Cpu::step`] and [`Cpu::step_at`].
    fn exec_step<B: Bus>(&mut self, bus: &mut B, pc: u32) -> (u32, bool) {
        match self.exec_one(bus, pc, false) {
            Ok(Flow::Next) => {
                self.pc = pc.wrapping_add(2);
                (1, false)
            }
            Ok(Flow::Jump(target)) => {
                self.pc = target;
                (1, false)
            }
            Ok(Flow::Delayed(target)) => {
                let slot = pc.wrapping_add(2);
                match self.exec_one(bus, slot, true) {
                    Ok(_) => {
                        self.pc = target;
                        (2, false)
                    }
                    Err(e) => {
                        self.raise(e, slot, Some(pc));
                        (2, true)
                    }
                }
            }
            Err(e) => {
                self.raise(e, pc, None);
                (1, true)
            }
        }
    }

    /// Run up to `max_steps` steps; returns the number executed.
    pub fn run<B: Bus>(&mut self, bus: &mut B, max_steps: u64) -> u64 {
        for _ in 0..max_steps {
            self.step(bus);
        }
        max_steps
    }
}

#[cfg(test)]
mod tests {
    use super::{Cpu, PTEA};
    use crate::testutil::TestBus;

    #[test]
    fn ptea_writes_reach_the_bus_with_the_whole_register() {
        let mut cpu = Cpu::new();
        let mut bus = TestBus::new();
        cpu.write32(&mut bus, PTEA, 0x0000_0003).unwrap();
        assert_eq!(cpu.ccn.ptea, 3);
        // A byte write merges into the register; the bus sees the merged value at PTEA.
        cpu.write8(&mut bus, PTEA + 1, 0x12).unwrap();
        assert_eq!(cpu.ccn.ptea, 0x1203);
        // A word write through the area-7 mirror of P4.
        cpu.write16(&mut bus, 0x1F00_0034, 0x0007).unwrap();
        assert_eq!(cpu.ccn.ptea, 0x0007);
        assert_eq!(bus.writes32, vec![(PTEA, 3), (PTEA, 0x1203), (PTEA, 7)]);
        // Other CCN registers stay inside the CPU.
        cpu.write32(&mut bus, 0xFF00_0038, 0x55).unwrap();
        assert_eq!(cpu.ccn.qacr0, 0x55);
        assert_eq!(bus.writes32.len(), 3);
        // Reads come from the CPU's copy, not the bus.
        assert_eq!(cpu.read32(&mut bus, PTEA).unwrap(), 7);
    }
}
