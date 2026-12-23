//! Where each guest register lives for a whole run of the hand-written backend.
//!
//! The entry stub loads every guest register with a host home from `Cpu`, the generated code works
//! on the host registers, and the stub stores them back when the run ends. A guest register whose
//! home is `Home::Cpu` stays in memory and is used there. On x86-64 this holds at unit heads, chains and
//! exits only: inside a unit the emitter moves registers (see `places`).
//!
//! The assignment is part of the code-cache key through [`REGMAP_VERSION`] (see
//! `code_cache::code_key`): change the version with the tables.
//!
//! T lives in a host register as 0 or 1: generated code must keep it so. Storing it into `sr`
//! copies bit 0 only, on both architectures. Inside a unit x86-64 may have it in the flags, or know it, and
//! not write it (see `Emit::settle_t`).
//!
//! **arm64**
//! - infrastructure: x19 ctx, x20 cpu, x21 `ram_map`, x22 cycles, x23 steps (callee-saved)
//! - callee-saved guest homes x24–x28: R15, R14, R0, R4, T
//! - caller-saved guest homes x4–x17: R1, R2, R3, R5–R13, PR, FPUL
//! - scratch x0–x3 (`S(0..=3)`); x18 is never touched; x29 holds the frame
//! - x30 is the emitter's own temporary inside fragments: the entry stub keeps the return point of
//!   its call in a frame slot, and a fragment leaves with `ldr x30, [sp, #slot]; ret`
//! - FR0–FR15 of the visible bank in v16–v31; FP scratch v0–v7
//!
//! **x86-64** (System V on every OS)
//! - infrastructure: rbx cpu, rbp ctx, r12 the RAM window, r13 cycles, r14 steps (callee-saved)
//! - guest homes: r15 R15, rsi R0, rdi R4, r8 R5, r9 R6, r10 R14, r11 T; the other guest registers
//!   live in `Cpu`
//! - scratch rax, rcx, rdx (`S(0..=2)`); `S(3)` is a slot in the entry stub's frame
//! - FR0–FR11 of the visible bank in xmm4–xmm15, FR12–FR15 in `Cpu`; FP scratch xmm0–xmm3

use std::mem::offset_of;

use sh4::cpu::jit_layout as cpu_off;

/// Version of the register assignment below and of the fragments' calling convention; part of the
/// code-cache key. 2: arm64 fragments return through the entry stub's return slot, not x30. 3: the
/// x86-64 `Cpu` pointer is biased (`x64::CPU_BIAS`).
pub(crate) const REGMAP_VERSION: u32 = 12;

/// A guest integer register: R0–R15 of the visible bank, the T bit (always 0 or 1 in its home), PR or
/// FPUL.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Gr {
    R(u8),
    T,
    Pr,
    Fpul,
}

impl Gr {
    /// Every guest integer register.
    pub(crate) const ALL: [Gr; 19] = [
        Gr::R(0),
        Gr::R(1),
        Gr::R(2),
        Gr::R(3),
        Gr::R(4),
        Gr::R(5),
        Gr::R(6),
        Gr::R(7),
        Gr::R(8),
        Gr::R(9),
        Gr::R(10),
        Gr::R(11),
        Gr::R(12),
        Gr::R(13),
        Gr::R(14),
        Gr::R(15),
        Gr::T,
        Gr::Pr,
        Gr::Fpul,
    ];

    /// Offset of the register's word in `Cpu`. T is bit 0 of `sr`; its home is always a host
    /// register, and the entry stub, the exit and helper calls merge it into `sr`.
    pub(crate) fn cpu_off(self) -> i32 {
        (match self {
            Gr::R(n) => cpu_off::R + 4 * usize::from(n),
            Gr::T => cpu_off::SR,
            Gr::Pr => cpu_off::PR,
            Gr::Fpul => offset_of!(sh4::Cpu, fpul),
        }) as i32
    }
}

/// Where a register lives: a host register number (general or vector register, by context), or a
/// byte offset from the `cpu` base.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Home {
    Host(u8),
    #[cfg_attr(target_arch = "aarch64", allow(dead_code, reason = "every arm64 home is a host register"))]
    Cpu(i32),
}

/// Offset of `Cpu::sr`.
pub(crate) const SR: i32 = cpu_off::SR as i32;
/// Offset of `Cpu::fpscr`.
pub(crate) const FPSCR: i32 = offset_of!(sh4::Cpu, fpscr) as i32;
/// Offset of `Cpu::fr` (two rows of 16 words; the row `FPSCR.FR` selects is visible).
pub(crate) const FR: i32 = offset_of!(sh4::Cpu, fr) as i32;
/// Bit of `FPSCR.FR`.
pub(crate) const FPSCR_FR_SHIFT: u32 = sh4::cpu::fpscr::FR.trailing_zeros();

/// Host register of the `BlockCtx` pointer.
#[cfg(target_arch = "aarch64")]
pub(crate) const CTX: u8 = 19;
/// Host register of the `Cpu` pointer.
#[cfg(target_arch = "aarch64")]
pub(crate) const CPU: u8 = 20;
/// Host register of the run's RAM map base.
#[cfg(target_arch = "aarch64")]
pub(crate) const RAM_MAP: u8 = 21;
/// Host register of the run's cycle counter.
#[cfg(target_arch = "aarch64")]
pub(crate) const CYCLES: u8 = 22;
/// Host register of the run's step counter.
#[cfg(target_arch = "aarch64")]
pub(crate) const STEPS: u8 = 23;
/// Host registers of `S(0..=3)`. `S(0)` is also the helper's result.
#[cfg(target_arch = "aarch64")]
pub(crate) const SCRATCH: [u8; 4] = [0, 1, 2, 3];
/// FP scratch vector registers.
#[cfg(target_arch = "aarch64")]
#[cfg_attr(not(test), allow(dead_code, reason = "the register map test checks it"))]
pub(crate) const FP_SCRATCH: [u8; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

#[cfg(target_arch = "aarch64")]
const R_HOME: [u8; 16] = [26, 4, 5, 6, 27, 7, 8, 9, 10, 11, 12, 13, 14, 15, 25, 24];

/// Home of a guest integer register.
#[cfg(target_arch = "aarch64")]
pub(crate) fn home(g: Gr) -> Home {
    Home::Host(match g {
        Gr::R(n) => R_HOME[usize::from(n & 15)],
        Gr::T => 28,
        Gr::Pr => 16,
        Gr::Fpul => 17,
    })
}

/// Home of `FRn` of the visible bank: a vector register, or (`Home::Cpu`) the offset inside the
/// visible row of `Cpu::fr`.
#[cfg(target_arch = "aarch64")]
pub(crate) fn fr_home(n: u8) -> Home {
    Home::Host(16 + (n & 15))
}

/// Host register of the `BlockCtx` pointer (rbp).
#[cfg(target_arch = "x86_64")]
pub(crate) const CTX: u8 = 5;
/// Host register of the `Cpu` pointer (rbx).
#[cfg(target_arch = "x86_64")]
pub(crate) const CPU: u8 = 3;
/// Host register of the RAM window's host address (r12).
#[cfg(target_arch = "x86_64")]
pub(crate) const RAM_MAP: u8 = 12;
/// Host register of the run's cycle counter (r13).
#[cfg(target_arch = "x86_64")]
pub(crate) const CYCLES: u8 = 13;
/// Host register of the run's step counter (r14).
#[cfg(target_arch = "x86_64")]
pub(crate) const STEPS: u8 = 14;
/// Host registers of `S(0..=2)` (rax, rcx, rdx). `S(0)` is also the helper's result; `S(3)` is a
/// frame slot (see `x64::S3_SLOT`).
#[cfg(target_arch = "x86_64")]
pub(crate) const SCRATCH: [u8; 3] = [0, 1, 2];
/// FP scratch xmm registers.
#[cfg(target_arch = "x86_64")]
#[cfg_attr(not(test), allow(dead_code, reason = "the register map test checks it"))]
pub(crate) const FP_SCRATCH: [u8; 4] = [0, 1, 2, 3];

/// Home of a guest integer register.
#[cfg(target_arch = "x86_64")]
pub(crate) fn home(g: Gr) -> Home {
    match g {
        Gr::R(0) => Home::Host(6),
        Gr::R(4) => Home::Host(7),
        Gr::R(5) => Home::Host(8),
        Gr::R(6) => Home::Host(9),
        Gr::R(14) => Home::Host(10),
        Gr::R(15) => Home::Host(15),
        Gr::T => Home::Host(11),
        _ => Home::Cpu(g.cpu_off()),
    }
}

/// Home of `FRn` of the visible bank: an xmm register, or (`Home::Cpu`) the offset inside the
/// visible row of `Cpu::fr`.
#[cfg(target_arch = "x86_64")]
pub(crate) fn fr_home(n: u8) -> Home {
    if n < 12 { Home::Host(4 + n) } else { Home::Cpu(4 * i32::from(n & 15)) }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::{CPU, CTX, CYCLES, FP_SCRATCH, Gr, Home, RAM_MAP, SCRATCH, STEPS, fr_home, home};

    #[test]
    fn homes_are_distinct_and_avoid_the_reserved_registers() {
        let mut used: HashSet<u8> = [CTX, CPU, RAM_MAP, CYCLES, STEPS].into_iter().collect();
        used.extend(SCRATCH);
        assert_eq!(used.len(), 5 + SCRATCH.len());
        for g in Gr::ALL {
            if let Home::Host(r) = home(g) {
                assert!(used.insert(r), "{g:?} shares host register {r}");
                // x18 (arm64 platform register), x29 (frame), x30 (the emitter's temporary), rsp:
                // never homes.
                #[cfg(target_arch = "aarch64")]
                assert!(r < 29 && r != 18, "{g:?} in x{r}");
                #[cfg(target_arch = "x86_64")]
                assert!(r != 4, "{g:?} in rsp");
            }
        }
        assert!(matches!(home(Gr::T), Home::Host(_)), "T must live in a host register");
        let mut fp: HashSet<u8> = FP_SCRATCH.into_iter().collect();
        for n in 0..16 {
            match fr_home(n) {
                Home::Host(v) => assert!(fp.insert(v), "FR{n} shares v{v}"),
                Home::Cpu(off) => assert_eq!(off, 4 * i32::from(n)),
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn every_guest_register_is_pinned_on_arm64() {
        for g in Gr::ALL {
            assert!(matches!(home(g), Home::Host(_)), "{g:?}");
        }
        for n in 0..16 {
            assert!(matches!(fr_home(n), Home::Host(_)), "FR{n}");
        }
    }
}
