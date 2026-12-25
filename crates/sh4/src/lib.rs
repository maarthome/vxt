//! SH-4 (SH7750, little-endian) CPU interpreter.
//!
//! The CPU talks to the outside world through [`Bus`]. Address translation is done by the CPU:
//! P0–P3 addresses reach the bus as physical (`va & 0x1FFF_FFFF`, MMU assumed off); P4 addresses
//! (on-chip peripherals) reach it unchanged, except the CCN registers, store queues and cache
//! arrays, which the CPU models itself. One CCN register is also the bus's business: a write to
//! PTEA (any width) updates the CPU's copy and then reaches the bus as a 32-bit write of the
//! register's whole new value at [`cpu::PTEA`], because PTEA.SA selects which PCMCIA space an
//! area-5 access goes to. It is an ordinary bus write, so every [`Bus`] wrapper passes it on.

pub mod cpu;
pub mod decode;
mod disasm;
pub mod effects;
mod exec_ctrl;
mod exec_fpu;
mod exec_int;
#[cfg(test)]
pub(crate) mod testutil;

pub use cpu::{Cpu, Exception, Flow, MayDiffer, StepResult};
pub use disasm::disassemble;
pub use effects::{Effects, effects};

/// The system bus as seen by the CPU.
pub trait Bus {
    /// Read a byte from a physical (or P4) address.
    fn read8(&mut self, addr: u32) -> u8;
    /// Read a 16-bit word (address 2-aligned).
    fn read16(&mut self, addr: u32) -> u16;
    /// Read a 32-bit longword (address 4-aligned).
    fn read32(&mut self, addr: u32) -> u32;
    /// Write a byte.
    fn write8(&mut self, addr: u32, value: u8);
    /// Write a 16-bit word.
    fn write16(&mut self, addr: u32, value: u16);
    /// Write a 32-bit longword.
    fn write32(&mut self, addr: u32, value: u32);
    /// Highest-priority pending interrupt as `(level 1..=15, INTEVT code)`.
    fn pending_interrupt(&mut self) -> Option<(u8, u32)>;
    /// Called when the CPU accepts the interrupt returned by [`Bus::pending_interrupt`].
    fn acknowledge_interrupt(&mut self, intevt: u32) {
        let _ = intevt;
    }

    // ---- JIT support: all defaults are "nothing special", which the interpreter ignores. ----

    /// Whether an access to physical address `phys` is plain memory: RAM, or flash for reads.
    /// Such an access has no effect beyond its data, so the JIT may run it without first
    /// bringing devices up to date.
    fn is_plain_memory(&self, phys: u32, write: bool) -> bool {
        let _ = (phys, write);
        false
    }

    /// Record that compiled code was taken from the RAM page containing physical address `phys`.
    /// Later writes to that page are reported by [`Bus::take_dirty_code_pages`].
    fn mark_code_page(&mut self, phys: u32) {
        let _ = phys;
    }

    /// Whether a write has hit a marked code page since the last [`Bus::take_dirty_code_pages`].
    fn code_pages_dirty(&self) -> bool {
        false
    }

    /// Physical base addresses of the code pages written since the last call, each page once.
    /// Clears the list and the marks of those pages.
    fn take_dirty_code_pages(&mut self) -> Vec<u32> {
        Vec::new()
    }

    /// Whether flash contents changed since the last call; clears the flag.
    fn take_flash_written(&mut self) -> bool {
        false
    }

    /// The RAM banks as physical ranges with host pointers, for inline memory access in
    /// JIT-compiled code. Unused entries have `len == 0`. The banks never change size, so the
    /// pointers are valid while the bus lives and is not moved by a snapshot restore.
    fn ram_regions(&mut self) -> [RamRegion; 2] {
        [RamRegion::EMPTY; 2]
    }

    /// Bitmap of code pages, as the bits [`Bus::mark_code_page`] sets: bit `page & 63` of word
    /// `page >> 6`, page = physical address >> 12. Empty when the bus keeps no code pages.
    fn code_page_bits(&mut self) -> &[u64] {
        &[]
    }
}

/// A RAM bank as seen by compiled code: physical base, length in bytes, and the host memory that
/// backs it (little-endian bytes, the same layout the bus reads and writes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RamRegion {
    /// Physical address of the first byte.
    pub phys_base: u32,
    /// Length in bytes (0 when the bank is absent).
    pub len: u32,
    /// Host pointer to the first byte. Null when `len` is 0.
    pub ptr: *mut u8,
}

impl RamRegion {
    /// An absent bank.
    pub const EMPTY: Self = Self { phys_base: 0, len: 0, ptr: std::ptr::null_mut() };
}
