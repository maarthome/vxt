//! Test harness shared by all executor test modules.
//!
//! Memory: 16 MiB flat RAM at physical 0x0000_0000 (addresses are masked with 0x00FF_FFFF),
//! so P1/P2 addresses 0x8000_0000.. / 0xA000_0000.. alias it. Programs load at physical 0,
//! which is where the reset PC (0xA000_0000) points. P4 writes are recorded in `p4_writes`.

use crate::{Bus, Cpu};

pub struct TestBus {
    pub mem: Vec<u8>,
    /// Pending interrupt returned by `pending_interrupt` until acknowledged.
    pub irq: Option<(u8, u32)>,
    pub acked: Vec<u32>,
    /// `(address, value)` of every 32-bit write that reached the bus at P4 or via store-queue flush.
    pub writes32: Vec<(u32, u32)>,
}

impl TestBus {
    pub fn new() -> Self {
        Self { mem: vec![0; 16 << 20], irq: None, acked: Vec::new(), writes32: Vec::new() }
    }

    fn idx(addr: u32) -> usize {
        (addr & 0x00FF_FFFF) as usize
    }

    /// Load 16-bit opcodes at a physical address.
    pub fn load_code(&mut self, phys: u32, code: &[u16]) {
        for (i, op) in code.iter().enumerate() {
            let a = Self::idx(phys) + 2 * i;
            self.mem[a..a + 2].copy_from_slice(&op.to_le_bytes());
        }
    }

    pub fn poke32(&mut self, phys: u32, v: u32) {
        let a = Self::idx(phys);
        self.mem[a..a + 4].copy_from_slice(&v.to_le_bytes());
    }

    pub fn peek32(&self, phys: u32) -> u32 {
        let a = Self::idx(phys);
        u32::from_le_bytes(self.mem[a..a + 4].try_into().unwrap())
    }
}

impl Bus for TestBus {
    fn read8(&mut self, addr: u32) -> u8 {
        self.mem[Self::idx(addr)]
    }
    fn read16(&mut self, addr: u32) -> u16 {
        let a = Self::idx(addr);
        u16::from_le_bytes([self.mem[a], self.mem[a + 1]])
    }
    fn read32(&mut self, addr: u32) -> u32 {
        self.peek32(addr)
    }
    fn write8(&mut self, addr: u32, v: u8) {
        self.mem[Self::idx(addr)] = v;
    }
    fn write16(&mut self, addr: u32, v: u16) {
        let a = Self::idx(addr);
        self.mem[a..a + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn write32(&mut self, addr: u32, v: u32) {
        self.writes32.push((addr, v));
        self.poke32(addr, v);
    }
    fn pending_interrupt(&mut self) -> Option<(u8, u32)> {
        self.irq
    }
    fn acknowledge_interrupt(&mut self, intevt: u32) {
        self.acked.push(intevt);
        self.irq = None;
    }
}

/// CPU after reset with `code` loaded at physical 0 (PC = 0xA000_0000), R15 = 0x8000_F000.
pub fn setup(code: &[u16]) -> (Cpu, TestBus) {
    let mut bus = TestBus::new();
    bus.load_code(0, code);
    let mut cpu = Cpu::new();
    cpu.r[15] = 0x8000_F000;
    (cpu, bus)
}
