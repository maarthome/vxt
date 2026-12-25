//! The x86-64 emitter of the hand-written backend, and its entry stub. SSE2 only; System V on every
//! OS (the `BlockFn` and `jit_step` convention).
//!
//! The guest registers the code ahead uses most are in host registers (see `places`), the others are used
//! as memory operands in `Cpu`. Where an
//! instruction cannot take its operands as they are (two memory operands, a shift count that is not
//! in `cl`), the emitter pushes rax (and rcx), works in them and pops them, so no value the caller
//! holds is lost. Inside a fragment rsp is 16-byte aligned (the entry stub arranges it), so helper
//! calls need no adjustment; `S(3)` is the frame slot at `[rsp + S3_SLOT]`.

// dynasm! expands each dynamic operand into `let _dyn_reg: u8 = expr.into();` and similar
// statements carrying our spans, which these lints flag; register code uses one-letter operand names.
#![allow(
    clippy::used_underscore_binding,
    clippy::useless_conversion,
    clippy::unnecessary_semicolon,
    clippy::many_single_char_names,
    reason = "dynasm! expansions and register-level operand names"
)]

use dynasmrt::x64::X64Relocation;
use dynasmrt::{DynasmApi, DynasmLabelApi, VecAssembler, dynasm};
use sh4::cpu::jit_layout as cpu_off;

use super::emit::{
    Alu, CTX_CODE_BITS, CTX_CPU, CTX_CYCLES, CTX_ENTRY, CTX_HELPER, CTX_NO_SIGN, CTX_ONE, CTX_RAM_MAP, CTX_SIGN, CTX_STEPS, CTX_WINDOW, CTX_WINDOW_CODE, CTX_WRITE_MAP, Cond, Emit,
    FBin, HOIST_SLOTS, Label, Range, Saves, Spot, T_BIT, Un, V, V64, set_test_generic,
};
use super::regmap::{CPU, CTX, CYCLES, FPSCR, FPSCR_FR_SHIFT, FR, Gr, Home, RAM_MAP, SCRATCH, SR, STEPS, fr_home, home};
use super::places::{self, Act, Look, Places, Pool};
use crate::regcache::NREG;
use crate::runtime::Window;
use crate::runtime::{RAM_MAP_CODE, RAM_MAP_INVALID};

macro_rules! x64 {
    ($ops:expr ; $($t:tt)*) => {
        dynasm!($ops ; .arch x64 ; $($t)*)
    };
}

/// `$mn xmm(d), f` for an FR operand in an xmm register or in `Cpu`.
macro_rules! op_xf {
    ($ops:expr, $mn:ident, $d:expr, $s:expr) => {
        match $s {
            FLoc::X(x) => x64!($ops ; $mn Rx($d), Rx(x)),
            FLoc::M(o) => x64!($ops ; $mn Rx($d), DWORD [Rq(CPU) + o]),
        }
    };
}

/// Emit a conditional instruction for each [`Cond`]: `$mac` gets the mnemonic suffix.
macro_rules! by_cond {
    ($c:expr, $mac:ident) => {
        match $c {
            Cond::Eq => $mac!(e),
            Cond::Ne => $mac!(ne),
            Cond::Ult => $mac!(b),
            Cond::Ule => $mac!(be),
            Cond::Ugt => $mac!(a),
            Cond::Uge => $mac!(ae),
            Cond::Slt => $mac!(l),
            Cond::Sle => $mac!(le),
            Cond::Sgt => $mac!(g),
            Cond::Sge => $mac!(ge),
        }
    };
}

const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RSP: u8 = 4;

/// Offset of the `S(3)` slot from rsp inside a fragment: the entry stub's frame, above the return
/// address the stub's call pushed.
pub(crate) const S3_SLOT: i32 = 8;
/// Offset of the slot that keeps T across a helper call that does not merge it into `sr`.
const T_SLOT: i32 = 16;
/// Offset of the first origin slot of [`Emit::check_range`].
const SLOTS: i32 = 24;
/// Bytes the entry stub reserves below its saved registers (the `S(3)` slot, the T slot and the
/// origin slots). With the six pushes and the call's return address it leaves rsp 16-byte aligned
/// inside fragments.
const FRAME: i32 = 16 + 8 * HOIST_SLOTS as i32;
const _: () = assert!(FRAME % 16 == 0);

/// Whether the host's ADDSS and MULSS give the interpreter's `first_nan` by themselves: an x86 CPU
/// returns the first NaN operand, quieted. Rosetta runs this code on arm64, which prefers a
/// signalling NaN whichever operand holds it, so macOS keeps the explicit fix-up.
const HOST_FIRST_NAN: bool = !cfg!(target_os = "macos");

/// The register holding the `Cpu` pointer points this many bytes into it, so that an 8-bit
/// displacement reaches the FR banks and R0-R15.
const CPU_BIAS: i32 = 128;

/// The host registers guest registers move between inside a unit, and their homes.
const POOL: Pool = Pool {
    gpr: &[6, 7, 8, 9, 10, 11, 15],
    xmm: &[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    scratch: (RAX, 0),
    home: pool_home,
};

/// The home of the guest register with index `g` (of `regcache::Reg`), an FR register's in the
/// visible bank.
fn pool_home(g: usize) -> Option<u8> {
    let h = if places::is_fr(g) { fr_home(((g - places::FR0) % 16) as u8) } else { home(Gr::ALL[g]) };
    match h {
        Home::Host(r) => Some(r),
        Home::Cpu(_) => None,
    }
}

/// The index (of `regcache::Reg`) of an integer register: its position in `Gr::ALL`.
fn index(g: Gr) -> usize {
    match g {
        Gr::R(n) => usize::from(n & 15),
        Gr::T => places::T,
        Gr::Pr => 17,
        Gr::Fpul => 18,
    }
}

/// The FR registers of both banks, as a mask.
const FR_MASK: u64 = ((1 << NREG) - 1) & !((1 << places::FR0) - 1);

/// The `/n` of the two-operand integer instructions: `n * 8` is their opcode block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Arith {
    Add = 0,
    Or = 1,
    And = 4,
    Sub = 5,
    Xor = 6,
    Cmp = 7,
}

/// A resolved operand: a host register, a memory word `[base + disp]`, or a constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Loc {
    R(u8),
    M(u8, i32),
    /// `[base + index + disp]`.
    X(u8, u8, i32),
    I(u32),
}

impl Loc {
    /// The operand after `pushed` bytes were pushed: rsp-relative slots move up.
    fn shifted(self, pushed: i32) -> Loc {
        match self {
            Loc::M(RSP, d) => Loc::M(RSP, d + pushed),
            l => l,
        }
    }
}

/// Where an FR register of the visible bank is: an xmm register, or a word at `[cpu + offset]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FLoc {
    X(u8),
    M(i32),
}

/// An out-of-line FP fix-up, placed after the fragment: entered at `at` when an FP result is a
/// NaN, it puts the interpreter's NaN in place of the host's and returns to `back`.
enum FpFix {
    /// FADD or FMUL: the result in xmm0 becomes the first NaN of `a` (`FRn`) and `b` (`FRm`),
    /// quieted, when either is one.
    FirstNan { at: Label, back: Label, a: FLoc, b: FLoc },
}

/// The out-of-line part of a store's RAM check (see [`Emit::access`]), placed after the fragment:
/// entered at `at` when the write map's test fails (the address in ecx, the pointer in rdx), it
/// jumps to `miss` unless only the chunk's code flag was set and the address's own page holds no
/// compiled code, in which case it clears the flag in the pointer and returns to `back`.
struct CodeCheck {
    at: Label,
    back: Label,
    miss: Label,
    width: u8,
}

/// The out-of-line part of a range check that writes (see [`Emit::check_range`]), placed after the
/// fragment: entered at `at` when the write map's test fails (the pointer in rdx), it jumps to
/// `miss` unless only the chunk's code flag was set and the written pages hold no compiled code,
/// in which case it clears the flag in the pointer, puts the range's lowest address back in ecx
/// and returns to `back`.
struct RangeCheck {
    at: Label,
    back: Label,
    miss: Label,
    /// The range's base register.
    base: Loc,
    range: Range,
}

/// The out-of-line part of a check in the window (see [`X64::in_window`]), placed after the fragment:
/// entered at `at` with the address's offset from the window's base in edx when it is not plain RAM in
/// the window. It looks the address up in the maps: `miss` when they do not allow the access either;
/// otherwise `back`, with the offset of its host address from the window's in rdx.
struct WindowMiss {
    at: Label,
    back: Label,
    miss: Label,
    width: u8,
    write: bool,
}

/// The register that holds the window's host address (the x86-64 use of `regmap::RAM_MAP`'s).
const WINDOW: u8 = RAM_MAP;

/// The x86-64 fragment emitter.
pub(crate) struct X64 {
    ops: VecAssembler<X64Relocation>,
    fr_bank: u8,
    /// The part of the guest's RAM checked first, at the host address in [`WINDOW`].
    window: Option<Window>,
    /// The memory the last RAM check or [`Emit::slot_ptr`] resolved (the pointer the interface calls
    /// `S(2)`): in terms of rdx, and of [`WINDOW`] for an access in the window.
    ptr: Loc,
    window_misses: Vec<WindowMiss>,
    range_misses: Vec<RangeCheck>,
    /// Where the guest registers are inside a region's unit; `None` for the fixed homes.
    places: Option<Places>,
    /// The next T goes to the flags alone (see [`Emit::t_to_flags`]).
    want_flags: bool,
    /// The condition that is T now, while T is in the flags alone.
    flags: Option<Cond>,
    err: Option<String>,
    code_checks: Vec<CodeCheck>,
    range_checks: Vec<RangeCheck>,
    fp_fixes: Vec<FpFix>,
}

impl X64 {
    pub(crate) fn new(window: Option<Window>) -> Self {
        Self {
            ops: VecAssembler::new(0),
            fr_bank: 0,
            window,
            ptr: Loc::M(RDX, 0),
            window_misses: Vec::new(),
            range_misses: Vec::new(),
            places: None,
            want_flags: false,
            flags: None,
            err: None,
            code_checks: Vec::new(),
            range_checks: Vec::new(),
            fp_fixes: Vec::new(),
        }
    }

    /// Where `FRn` of the visible bank is (the bank of [`Emit::set_fr_bank`]).
    fn floc(&self, n: u8) -> FLoc {
        self.floc_of(self.fr_bank, n)
    }

    /// Where word `n` of FR bank `bank` is.
    fn floc_of(&self, bank: u8, n: u8) -> FLoc {
        let host = match &self.places {
            Some(p) => p.host(places::FR0 + 16 * usize::from(bank) + usize::from(n & 15)),
            None if bank == self.fr_bank => pool_home(places::FR0 + usize::from(n & 15)),
            None => None,
        };
        host.map_or(FLoc::M(FR + 64 * i32::from(bank) + 4 * i32::from(n & 15) - CPU_BIAS), FLoc::X)
    }

    /// Where the integer register `g` is.
    fn gloc(&self, g: Gr) -> Loc {
        let i = index(g);
        let host = match &self.places {
            Some(p) => p.host(i),
            None => pool_home(i),
        };
        host.map_or(Loc::M(CPU, g.cpu_off() - CPU_BIAS), Loc::R)
    }

    /// Emit the moves of `acts`.
    fn acts(&mut self, acts: &[Act]) {
        for &a in acts {
            match a {
                Act::Store { g: places::T, r } => {
                    // Bit 0 of the register goes into `sr`.
                    self.ld(RAX, Loc::R(r));
                    self.arith_imm(false, Arith::And, Loc::R(RAX), 1);
                    self.arith_imm(false, Arith::And, Loc::M(CPU, SR - CPU_BIAS), -2);
                    self.arith_mem(Arith::Or, CPU, SR - CPU_BIAS, Loc::R(RAX));
                }
                Act::Load { g: places::T, r } => {
                    self.ld(r, Loc::M(CPU, SR - CPU_BIAS));
                    self.arith_imm(false, Arith::And, Loc::R(r), 1);
                }
                Act::Store { g, r } => {
                    let m = Self::word(g);
                    if places::is_fr(g) {
                        self.enc(Some(0xF3), false, false, false, &[0x0F, 0x11], r, m);
                    } else {
                        self.st(m, r);
                    }
                }
                Act::Load { g, r } => {
                    let m = Self::word(g);
                    if places::is_fr(g) {
                        self.enc(Some(0xF3), false, false, false, &[0x0F, 0x10], r, m);
                    } else {
                        self.ld(r, m);
                    }
                }
                Act::Move { fp: true, from, to } => x64!(self.ops ; movaps Rx(to), Rx(from)),
                Act::Move { fp: false, from, to } => self.ld(to, Loc::R(from)),
                Act::SetT { r, t } => self.ld(r, Loc::I(u32::from(t))),
                Act::StoreT { t } => {
                    let (op, k) = if t { (Arith::Or, 1) } else { (Arith::And, -2) };
                    self.arith_imm(false, op, Loc::M(CPU, SR - CPU_BIAS), k);
                }
            }
        }
    }

    /// The word in `Cpu` of the guest register with index `g`.
    fn word(g: usize) -> Loc {
        let off = if places::is_fr(g) { FR + 4 * (g - places::FR0) as i32 } else { Gr::ALL[g].cpu_off() };
        Loc::M(CPU, off - CPU_BIAS)
    }

    /// Change the places with `f` and emit the moves it gives.
    fn place(&mut self, f: impl FnOnce(&mut Places) -> Vec<Act>) {
        if let Some(p) = &mut self.places {
            let acts = f(p);
            self.acts(&acts);
        }
    }

    /// `xmm(x) = f` (the low lane; a copy, no FP operation).
    fn fld(&mut self, x: u8, f: FLoc) {
        match f {
            FLoc::X(y) if y == x => {}
            FLoc::X(y) => x64!(self.ops ; movaps Rx(x), Rx(y)),
            FLoc::M(o) => x64!(self.ops ; movss Rx(x), DWORD [Rq(CPU) + o]),
        }
    }

    /// `f = xmm(x)` (the low lane; a copy, no FP operation).
    fn fst(&mut self, f: FLoc, x: u8) {
        match f {
            FLoc::X(y) if y == x => {}
            FLoc::X(y) => x64!(self.ops ; movaps Rx(y), Rx(x)),
            FLoc::M(o) => x64!(self.ops ; movss DWORD [Rq(CPU) + o], Rx(x)),
        }
    }

    /// `xmm(x) = f` widened to f64. The packed conversion writes the whole register, where CVTSS2SD
    /// keeps the upper half and so waits for whatever wrote `xmm(x)` last, which would chain every
    /// FMAC to the one before it. The second lane is zero: every write of a pinned FR register
    /// (a load, a MOVD, a result computed from one) leaves the lanes above the first zero.
    fn fwiden(&mut self, x: u8, f: FLoc) {
        let y = if let FLoc::X(y) = f {
            y
        } else {
            self.fld(x, f);
            x
        };
        x64!(self.ops ; cvtps2pd Rx(x), Rx(y));
    }

    /// `r = bits of f` (32-bit).
    fn fbits(&mut self, r: u8, f: FLoc) {
        match f {
            FLoc::X(x) => x64!(self.ops ; movd Rd(r), Rx(x)),
            FLoc::M(o) => x64!(self.ops ; mov Rd(r), DWORD [Rq(CPU) + o]),
        }
    }

    /// The base register and offset of a row of `Cpu::fr`: `bank`'s, or (`None`) the row
    /// `cpu.fpscr` selects, through `t`.
    fn fr_base(&mut self, bank: Option<u8>, t: u8) -> (u8, i32) {
        if let Some(bank) = bank {
            (CPU, FR + 64 * i32::from(bank & 1) - CPU_BIAS)
        } else {
            self.fr_row(t);
            (t, 0)
        }
    }

    /// Store the pinned FR registers to the row of `bank` (`None`: the row `cpu.fpscr` selects).
    /// Uses `t` as a temporary.
    fn store_fr(&mut self, bank: Option<u8>, t: u8) {
        let (base, off) = self.fr_base(bank, t);
        for n in 0..16u8 {
            if let Home::Host(x) = fr_home(n) {
                x64!(self.ops ; movss DWORD [Rq(base) + off + 4 * i32::from(n)], Rx(x));
            }
        }
    }

    /// Load the pinned FR registers from the row of `bank` (`None`: the row `cpu.fpscr` selects).
    /// Uses `t` as a temporary.
    fn load_fr(&mut self, bank: Option<u8>, t: u8) {
        let (base, off) = self.fr_base(bank, t);
        for n in 0..16u8 {
            if let Home::Host(x) = fr_home(n) {
                x64!(self.ops ; movss Rx(x), DWORD [Rq(base) + off + 4 * i32::from(n)]);
            }
        }
    }

    /// `eax = bits of f`, then jump to `nan` when they are a NaN. Uses ecx.
    fn jump_if_nan(&mut self, f: FLoc, nan: Label) {
        self.fbits(RAX, f);
        x64!(self.ops
            ; mov ecx, eax
            ; and ecx, 0x7FFF_FFFF
            ; cmp ecx, 0x7F80_0000
            ; ja =>nan
        );
    }

    /// The out-of-line part of an FP result fix-up (see [`FpFix`]).
    fn fp_fix(&mut self, f: &FpFix) {
        match *f {
            FpFix::FirstNan { at, back, a, b } => {
                let quiet = self.label();
                self.bind(at);
                self.jump_if_nan(a, quiet);
                self.jump_if_nan(b, quiet);
                x64!(self.ops
                    ; jmp =>back
                    ; =>quiet
                    ; or eax, 0x0040_0000
                    ; movd xmm0, eax
                    ; jmp =>back
                );
            }
        }
    }

    fn fail(&mut self, what: String) {
        self.err.get_or_insert(what);
    }

    fn loc(&mut self, v: V) -> Loc {
        match v {
            V::G(g) => {
                let l = self.gloc(g);
                if g == Gr::T && matches!(l, Loc::M(..)) {
                    self.fail("T is not in a host register".to_owned());
                    return Loc::R(RAX);
                }
                l
            }
            V::S(3) => Loc::M(RSP, S3_SLOT),
            V::S(n) => {
                if let Some(&r) = SCRATCH.get(usize::from(n)) {
                    Loc::R(r)
                } else {
                    self.fail(format!("no scratch register S({n})"));
                    Loc::R(RAX)
                }
            }
            V::Imm(x) => Loc::I(x),
        }
    }

    /// A destination operand (not a constant).
    fn dst(&mut self, v: V) -> Option<Loc> {
        let l = self.loc(v);
        if let Loc::I(_) = l {
            self.fail(format!("constant destination {v:?}"));
            return None;
        }
        Some(l)
    }

    /// A 64-bit scratch operand.
    fn scratch64(&mut self, v: V) -> Option<Loc> {
        if let V::S(_) = v {
            self.dst(v)
        } else {
            self.fail(format!("64-bit operand {v:?} is not a scratch register"));
            None
        }
    }

    /// A scratch register that holds a 64-bit value (`S(0..=2)`, not the `S(3)` slot).
    fn reg64(&mut self, v: V) -> Option<u8> {
        match self.scratch64(v)? {
            Loc::R(r) => Some(r),
            l => {
                self.fail(format!("{v:?} ({l:?}) cannot hold a pointer"));
                None
            }
        }
    }

    /// One instruction with a `ModRM` operand `rm` (a register or a memory word) and `reg` (a register
    /// or an opcode extension), in its shortest form: a REX prefix, a SIB byte and a displacement
    /// only where they are needed (dynasm gives an operand chosen at run time all three at full
    /// size, and smaller code keeps more of a hot region in the instruction cache). `wide`: 64-bit.
    /// `low8`: `reg`, `rm8`: a register `rm`, is a byte register (REX selects sil and dil, not dh
    /// and bh).
    #[allow(clippy::fn_params_excessive_bools, clippy::too_many_arguments, reason = "the parts of an encoding")]
    fn enc(&mut self, prefix: Option<u8>, wide: bool, low8: bool, rm8: bool, op: &[u8], reg: u8, rm: Loc) {
        if let Loc::X(b, x, o) = rm {
            return self.enc_index(prefix, wide, low8, op, reg, (b, x, o));
        }
        let (base, off) = match rm {
            Loc::R(b) => (b, None),
            Loc::M(b, o) => (b, Some(o)),
            Loc::X(..) | Loc::I(_) => return self.fail("constant ModRM operand".to_owned()),
        };
        self.ops.extend(prefix);
        let rex = 0x40 | u8::from(wide) << 3 | (reg >> 3 & 1) << 2 | (base >> 3 & 1);
        let byte_reg = |r: u8| (4..8).contains(&r);
        if rex != 0x40 || (low8 && byte_reg(reg)) || (rm8 && off.is_none() && byte_reg(base)) {
            self.ops.push(rex);
        }
        self.ops.extend(op.iter().copied());
        let modrm = |m: u8| m << 6 | (reg & 7) << 3 | (base & 7);
        let Some(off) = off else { return self.ops.push(modrm(3)) };
        let short = i8::try_from(off);
        self.ops.push(modrm(match short {
            // rbp and r13 have no form without a displacement.
            Ok(0) if base & 7 != 5 => 0,
            Ok(_) => 1,
            Err(_) => 2,
        }));
        if base & 7 == 4 {
            // rsp and r12 as a base take a SIB byte.
            self.ops.push(0x24);
        }
        match short {
            Ok(0) if base & 7 != 5 => {}
            Ok(o) => self.ops.push_i8(o),
            Err(_) => self.ops.push_i32(off),
        }
    }

    /// [`X64::enc`] with the memory operand `[b + x + o]`.
    #[allow(clippy::too_many_arguments, reason = "the parts of an encoding")]
    fn enc_index(&mut self, prefix: Option<u8>, wide: bool, low8: bool, op: &[u8], reg: u8, (b, x, o): (u8, u8, i32)) {
        self.ops.extend(prefix);
        let rex = 0x40 | u8::from(wide) << 3 | (reg >> 3 & 1) << 2 | (x >> 3 & 1) << 1 | (b >> 3 & 1);
        if rex != 0x40 || (low8 && (4..8).contains(&reg)) {
            self.ops.push(rex);
        }
        self.ops.extend(op.iter().copied());
        let short = i8::try_from(o);
        let form = match short {
            Ok(0) if b & 7 != 5 => 0,
            Ok(_) => 1,
            Err(_) => 2,
        };
        self.ops.push(form << 6 | (reg & 7) << 3 | 4);
        self.ops.push((x & 7) << 3 | (b & 7));
        match (form, short) {
            (0, _) => {}
            (_, Ok(o)) => self.ops.push_i8(o),
            (_, Err(_)) => self.ops.push_i32(o),
        }
    }

    /// The operand [`X64::ptr`] moved by `off` bytes.
    fn ptr_at(&self, off: i32) -> Loc {
        match self.ptr {
            Loc::M(b, o) => Loc::M(b, o + off),
            Loc::X(b, x, o) => Loc::X(b, x, o + off),
            l => l,
        }
    }

    /// The check of an access of `width` bytes at the offset edx from the window's base (see
    /// [`Emit::access`]): inline for an aligned address in the window.
    fn window_access(&mut self, w: Window, width: u8, write: bool, miss: Label) {
        let (at, back) = (self.label(), self.label());
        let outside = !(w.len - 1) | u32::from(width - 1);
        x64!(self.ops
            ; test edx, outside as i32
            ; jnz =>at
        );
        if write {
            self.window_code_test(at);
        }
        self.bind(back);
        self.window_misses.push(WindowMiss { at, back, miss, width, write });
        self.ptr = Loc::X(WINDOW, RDX, 0);
    }

    /// Jump to `at` when the 1 MiB chunk of the window at offset edx holds compiled code.
    fn window_code_test(&mut self, at: Label) {
        x64!(self.ops
            ; mov eax, edx
            ; shr eax, 20
            ; cmp BYTE [Rq(CTX) + rax + CTX_WINDOW_CODE], 0
            ; jne =>at
        );
    }

    /// The lookup of the address in ecx in the maps (see [`Emit::access`]): its host address in rdx,
    /// or a jump to `miss`. Uses rax.
    fn map_check(&mut self, width: u8, write: bool, miss: Label) {
        if write {
            self.ld64(RDX, Loc::M(CTX, CTX_WRITE_MAP));
            x64!(self.ops
                ; mov eax, ecx
                ; shr eax, 20
                ; mov rdx, QWORD [rdx + rax * 8]
            );
        } else {
            self.ld64(RDX, Loc::M(CTX, CTX_RAM_MAP));
            x64!(self.ops
                ; mov eax, ecx
                ; shr eax, 24
                ; mov rdx, QWORD [rdx + rax * 8]
            );
        }
        let code = if write { RAM_MAP_CODE } else { 0 };
        let mask = RAM_MAP_INVALID | code | u64::from(width - 1);
        x64!(self.ops
            ; add rdx, rcx
            ; mov rax, QWORD mask as i64
            ; test rdx, rax
        );
        if write {
            let (at, back) = (self.label(), self.label());
            x64!(self.ops ; jnz =>at);
            self.bind(back);
            self.code_checks.push(CodeCheck { at, back, miss, width });
        } else {
            x64!(self.ops ; jnz =>miss);
        }
    }

    /// The out-of-line part of a check in the window (see [`WindowMiss`]).
    fn window_miss(&mut self, m: &WindowMiss) {
        self.bind(m.at);
        let base = self.window.map_or(0, |w| w.base);
        x64!(self.ops ; lea ecx, [rdx + base as i32]);
        self.map_check(m.width, m.write, m.miss);
        x64!(self.ops
            ; sub rdx, Rq(WINDOW)
            ; jmp =>m.back
        );
    }

    /// `rm = rm op imm` (or `cmp rm, imm`), 32-bit or `wide` (the constant sign-extended).
    fn arith_imm(&mut self, wide: bool, op: Arith, rm: Loc, imm: i32) {
        if let Ok(v) = i8::try_from(imm) {
            self.enc(None, wide, false, false, &[0x83], op as u8, rm);
            self.ops.push_i8(v);
        } else {
            self.enc(None, wide, false, false, &[0x81], op as u8, rm);
            self.ops.push_i32(imm);
        }
    }

    /// `r = r op s` (or `cmp r, s`), 32-bit.
    fn arith(&mut self, op: Arith, r: u8, s: Loc) {
        match s {
            Loc::I(v) => self.arith_imm(false, op, Loc::R(r), v as i32),
            s => self.enc(None, false, false, false, &[(op as u8) << 3 | 3], r, s),
        }
    }

    /// `[b + o] = [b + o] op s` (or `cmp [b + o], s`), 32-bit; `s` is a register or a constant.
    fn arith_mem(&mut self, op: Arith, b: u8, o: i32, s: Loc) {
        match s {
            Loc::R(x) => self.enc(None, false, false, false, &[(op as u8) << 3 | 1], x, Loc::M(b, o)),
            Loc::X(..) => self.fail("indexed source of a memory destination".to_owned()),
            Loc::I(v) => self.arith_imm(false, op, Loc::M(b, o), v as i32),
            Loc::M(..) => self.fail("memory source of a memory destination".to_owned()),
        }
    }

    fn push(&mut self, r: u8) {
        x64!(self.ops ; push Rq(r));
    }

    fn pop(&mut self, r: u8) {
        x64!(self.ops ; pop Rq(r));
    }

    /// `r = s` (32-bit).
    fn ld(&mut self, r: u8, s: Loc) {
        match s {
            Loc::R(x) if x == r => {}
            Loc::I(v) => {
                if r >= 8 {
                    self.ops.push(0x41);
                }
                self.ops.push(0xB8 | (r & 7));
                self.ops.push_i32(v as i32);
            }
            s => self.enc(None, false, false, false, &[0x8B], r, s),
        }
    }

    /// `d = r` (32-bit).
    fn st(&mut self, d: Loc, r: u8) {
        if d != Loc::R(r) {
            self.enc(None, false, false, false, &[0x89], r, d);
        }
    }

    /// `d = s` (32-bit), any operands.
    fn mov_loc(&mut self, d: Loc, s: Loc) {
        match (d, s) {
            (Loc::I(_), _) => self.fail("constant destination".to_owned()),
            (Loc::R(r), s) => self.ld(r, s),
            (d, Loc::R(r)) => self.st(d, r),
            (d, Loc::I(v)) => {
                self.enc(None, false, false, false, &[0xC7], 0, d);
                self.ops.push_i32(v as i32);
            }
            (d, s) if d == s => {}
            (d, s) => {
                self.push(RAX);
                self.ld(RAX, s.shifted(8));
                self.st(d.shifted(8), RAX);
                self.pop(RAX);
            }
        }
    }

    /// `r = s` (64-bit; a constant is zero-extended).
    fn ld64(&mut self, r: u8, s: Loc) {
        match s {
            Loc::R(x) if x == r => {}
            Loc::I(_) => self.ld(r, s),
            s => self.enc(None, true, false, false, &[0x8B], r, s),
        }
    }

    /// `d = s` (64-bit), any operands.
    fn mov_loc64(&mut self, d: Loc, s: Loc) {
        match (d, s) {
            (Loc::I(_), _) => self.fail("constant destination".to_owned()),
            (Loc::R(r), s) => self.ld64(r, s),
            (d, Loc::R(r)) => self.enc(None, true, false, false, &[0x89], r, d),
            (Loc::M(b, o), Loc::I(v)) if i32::try_from(v).is_ok() => x64!(self.ops ; mov QWORD [Rq(b) + o], v as i32),
            (d, s) if d == s => {}
            (d, s) => {
                self.push(RAX);
                self.ld64(RAX, s.shifted(8));
                self.mov_loc64(d.shifted(8), Loc::R(RAX));
                self.pop(RAX);
            }
        }
    }

    /// `r = r op s` for the non-shift operations.
    fn op_reg(&mut self, op: Alu, r: u8, s: Loc) {
        match op {
            Alu::Add => self.arith(Arith::Add, r, s),
            Alu::Sub => self.arith(Arith::Sub, r, s),
            Alu::And => self.arith(Arith::And, r, s),
            Alu::Or => self.arith(Arith::Or, r, s),
            Alu::Xor => self.arith(Arith::Xor, r, s),
            Alu::Mul => match s {
                Loc::R(x) => x64!(self.ops ; imul Rd(r), Rd(x)),
                Loc::M(b, o) => x64!(self.ops ; imul Rd(r), DWORD [Rq(b) + o]),
                Loc::I(v) => x64!(self.ops ; imul Rd(r), Rd(r), v as i32),
                Loc::X(..) => self.fail("indexed factor".to_owned()),
            },
            Alu::Shl | Alu::Shr | Alu::Sar | Alu::Ror => self.fail("shift through op_reg".to_owned()),
        }
    }

    /// `[b + o] = [b + o] op s` for the operations with a memory destination form; `s` is a
    /// register or a constant.
    fn op_mem(&mut self, op: Alu, b: u8, o: i32, s: Loc) {
        match op {
            Alu::Add => self.arith_mem(Arith::Add, b, o, s),
            Alu::Sub => self.arith_mem(Arith::Sub, b, o, s),
            Alu::And => self.arith_mem(Arith::And, b, o, s),
            Alu::Or => self.arith_mem(Arith::Or, b, o, s),
            Alu::Xor => self.arith_mem(Arith::Xor, b, o, s),
            Alu::Shl | Alu::Shr | Alu::Sar | Alu::Ror | Alu::Mul => self.fail(format!("{op:?} through op_mem")),
        }
    }

    /// `d = d shift n` with a constant count `1..=31`; `d` is a register or a memory word.
    fn shift_imm(&mut self, op: Alu, d: Loc, n: i8) {
        let digit = match op {
            Alu::Shl => 4,
            Alu::Shr => 5,
            Alu::Sar => 7,
            Alu::Ror => 1,
            _ => return self.fail(format!("shift_imm {op:?} {d:?}")),
        };
        self.enc(None, false, false, false, &[0xC1], digit, d);
        self.ops.push_i8(n);
    }

    /// `r = r shift cl`.
    fn shift_cl(&mut self, op: Alu, r: u8) {
        match op {
            Alu::Shl => x64!(self.ops ; shl Rd(r), cl),
            Alu::Shr => x64!(self.ops ; shr Rd(r), cl),
            Alu::Sar => x64!(self.ops ; sar Rd(r), cl),
            Alu::Ror => x64!(self.ops ; ror Rd(r), cl),
            _ => self.op_reg(op, r, Loc::R(RCX)),
        }
    }

    /// `[b + o] = [b + o] shift cl`.
    fn shift_cl_mem(&mut self, op: Alu, b: u8, o: i32) {
        match op {
            Alu::Shl => x64!(self.ops ; shl DWORD [Rq(b) + o], cl),
            Alu::Shr => x64!(self.ops ; shr DWORD [Rq(b) + o], cl),
            Alu::Sar => x64!(self.ops ; sar DWORD [Rq(b) + o], cl),
            Alu::Ror => x64!(self.ops ; ror DWORD [Rq(b) + o], cl),
            _ => self.fail(format!("{op:?} through shift_cl_mem")),
        }
    }

    /// `r = ext(s)` for the extensions of [`Un`]; `s` is a register or a memory word.
    fn ext(&mut self, op: Un, r: u8, s: Loc) {
        let code = match op {
            Un::ExtsB => 0xBE,
            Un::ExtsW => 0xBF,
            Un::ExtuB => 0xB6,
            Un::ExtuW => 0xB7,
            _ => return self.fail(format!("ext {op:?} of {s:?}")),
        };
        self.enc(None, false, false, matches!(op, Un::ExtsB | Un::ExtuB), &[0x0F, code], r, s);
    }

    /// `d = a op b` for any operands: in eax/ecx, with both saved around it.
    fn alu_generic(&mut self, op: Alu, d: Loc, a: Loc, b: Loc) {
        self.push(RAX);
        self.push(RCX);
        let (d, a, b) = (d.shifted(16), a.shifted(16), b.shifted(16));
        // rax and rcx still hold their values; read `b` first, then `a` (from the saved rcx if
        // `a` is rcx).
        self.ld(RCX, b);
        match a {
            Loc::R(RCX) => x64!(self.ops ; mov eax, DWORD [rsp]),
            a => self.ld(RAX, a),
        }
        self.shift_cl(op, RAX);
        // Write the result where the saved register will be popped from, if `d` is one of them.
        match d {
            Loc::R(RAX) => x64!(self.ops ; mov QWORD [rsp + 8], rax),
            Loc::R(RCX) => x64!(self.ops ; mov QWORD [rsp], rax),
            d => self.st(d, RAX),
        }
        self.pop(RCX);
        self.pop(RAX);
    }

    fn shift(&mut self, op: Alu, d: Loc, a: Loc, b: Loc) {
        match (d, b) {
            (_, Loc::I(y)) if y.trailing_zeros() >= 5 => self.mov_loc(d, a),
            (Loc::R(r), Loc::I(y)) => {
                self.ld(r, a);
                self.shift_imm(op, d, (y & 31) as i8);
            }
            (Loc::M(..), Loc::I(y)) if a == d => self.shift_imm(op, d, (y & 31) as i8),
            (Loc::M(..), Loc::I(y)) => {
                self.push(RAX);
                self.ld(RAX, a.shifted(8));
                self.shift_imm(op, Loc::R(RAX), (y & 31) as i8);
                self.st(d.shifted(8), RAX);
                self.pop(RAX);
            }
            (Loc::R(r), Loc::R(RCX)) if r != RCX => {
                self.ld(r, a);
                self.shift_cl(op, r);
            }
            (Loc::M(mb, mo), Loc::R(RCX)) if a == d => self.shift_cl_mem(op, mb, mo),
            _ => self.alu_generic(op, d, a, b),
        }
    }

    /// Set the flags for `a ? b` (32-bit). Returns the condition to test, or the answer when both
    /// operands are constants.
    fn cmp(&mut self, c: Cond, a: V, b: V) -> Result<Cond, bool> {
        let (a, b) = (self.loc(a), self.loc(b));
        let (c, a, b) = match (a, b) {
            (Loc::I(x), Loc::I(y)) => return Err(c.eval(x, y)),
            (Loc::I(_), _) => (c.swap(), b, a),
            _ => (c, a, b),
        };
        match (a, b) {
            (Loc::R(r), s) => self.arith(Arith::Cmp, r, s),
            (Loc::M(mb, mo), s @ (Loc::R(_) | Loc::I(_))) => self.arith_mem(Arith::Cmp, mb, mo, s),
            (a, b) => {
                self.push(RAX);
                self.ld(RAX, a.shifted(8));
                self.arith(Arith::Cmp, RAX, b.shifted(8));
                self.pop(RAX);
            }
        }
        Ok(c)
    }

    fn loc64(&mut self, v: V64) -> Loc {
        match v {
            V64::Cycles => Loc::R(CYCLES),
            V64::Steps => Loc::R(STEPS),
            V64::S(n) => self.scratch64(V::S(n)).unwrap_or(Loc::R(RAX)),
            V64::Imm(x) => Loc::I(x),
        }
    }

    /// `cmp a, b` (64-bit) for the forms that encode directly; false otherwise.
    fn cmpq(&mut self, a: Loc, b: Loc) -> bool {
        match (a, b) {
            (Loc::R(r), Loc::R(_) | Loc::M(..)) => self.enc(None, true, false, false, &[0x3B], r, b),
            (Loc::M(..), Loc::R(x)) => self.enc(None, true, false, false, &[0x39], x, a),
            (Loc::R(_) | Loc::M(..), Loc::I(v)) => match i32::try_from(v) {
                Ok(v) => self.arith_imm(true, Arith::Cmp, a, v),
                Err(_) => return false,
            },
            _ => return false,
        }
        true
    }

    /// Set the flags for `a ? b` (64-bit), as [`X64::cmp`].
    fn cmp64(&mut self, c: Cond, a: V64, b: V64) -> Result<Cond, bool> {
        let (a, b) = (self.loc64(a), self.loc64(b));
        let (c, a, b) = match (a, b) {
            (Loc::I(x), Loc::I(y)) => {
                return Err(c.eval64(u64::from(x), u64::from(y), i64::from(x), i64::from(y)));
            }
            (Loc::I(_), _) => (c.swap(), b, a),
            _ => (c, a, b),
        };
        if !self.cmpq(a, b) {
            // A constant above i32::MAX (sign-extended by cmp) or two memory operands.
            let t = if a == Loc::R(RAX) { RCX } else { RAX };
            self.push(t);
            let (a, b) = (a.shifted(8), b.shifted(8));
            if let Loc::I(v) = b {
                x64!(self.ops ; mov Rd(t), v as i32);
                self.cmpq(a, Loc::R(t));
            } else {
                self.ld64(t, a);
                self.cmpq(Loc::R(t), b);
            }
            self.pop(t);
        }
        Ok(c)
    }

    fn branch_on(&mut self, c: Result<Cond, bool>, l: Label) {
        match c {
            Err(true) => self.jump(l),
            Err(false) => {}
            Ok(c) => {
                macro_rules! j {
                    (e) => { x64!(self.ops ; je =>l) };
                    (ne) => { x64!(self.ops ; jne =>l) };
                    (b) => { x64!(self.ops ; jb =>l) };
                    (be) => { x64!(self.ops ; jbe =>l) };
                    (a) => { x64!(self.ops ; ja =>l) };
                    (ae) => { x64!(self.ops ; jae =>l) };
                    (l) => { x64!(self.ops ; jl =>l) };
                    (le) => { x64!(self.ops ; jle =>l) };
                    (g) => { x64!(self.ops ; jg =>l) };
                    (ge) => { x64!(self.ops ; jge =>l) };
                }
                by_cond!(c, j);
            }
        }
    }

    /// `setcc r8` for condition `c`.
    fn setcc(&mut self, c: Cond, r: u8) {
        let cc = match c {
            Cond::Eq => 4,
            Cond::Ne => 5,
            Cond::Ult => 2,
            Cond::Uge => 3,
            Cond::Ule => 6,
            Cond::Ugt => 7,
            Cond::Slt => 0xC,
            Cond::Sge => 0xD,
            Cond::Sle => 0xE,
            Cond::Sgt => 0xF,
        };
        self.enc(None, false, false, true, &[0x0F, 0x90 | cc], 0, Loc::R(r));
    }

    /// T (`dst`) is `c` of the flags now: it stays there when asked for, else goes to its home.
    fn set_flags(&mut self, c: Cond, dst: V) {
        if std::mem::take(&mut self.want_flags)
            && let Some(p) = &mut self.places
        {
            p.hold_t(true);
            self.flags = Some(c);
            return;
        }
        let Some(d) = self.dst(dst) else { return };
        if let Loc::R(r) = d {
            self.setcc(c, r);
            x64!(self.ops ; movzx Rd(r), Rb(r));
        } else {
            self.push(RAX);
            self.setcc(c, RAX);
            x64!(self.ops ; movzx eax, al);
            self.st(d.shifted(8), RAX);
            self.pop(RAX);
        }
    }

    /// Before an instruction that changes the flags: a T they hold goes to its home.
    fn save_flags(&mut self) {
        if let Some(c) = self.flags.take() {
            if let Some(p) = &mut self.places {
                p.hold_t(false);
            }
            self.set_flags(c, V::G(Gr::T));
        }
    }

    /// Point `t` at the visible row of `Cpu::fr` (`cpu.fpscr` selects it now).
    fn fr_row(&mut self, t: u8) {
        x64!(self.ops
            ; mov Rd(t), DWORD [Rq(CPU) + FPSCR - CPU_BIAS]
            ; shr Rd(t), FPSCR_FR_SHIFT as i8
            ; and Rd(t), 1
            ; shl Rd(t), 6
            ; lea Rq(t), [Rq(CPU) + Rq(t) + FR - CPU_BIAS]
        );
    }

    /// The pinned guest registers whose host registers a call may clobber (rsi, rdi, r8–r11).
    fn caller_saved() -> u32 {
        let mut m = 0;
        for (i, g) in Gr::ALL.into_iter().enumerate() {
            if matches!(home(g), Home::Host(r) if matches!(r, 0..=2 | 6..=11)) {
                m |= 1 << i;
            }
        }
        m
    }

    /// Store (`store`) or load the pinned guest registers of mask `m` (bit `i` is `Gr::ALL[i]`),
    /// T aside, at their homes in `Cpu`.
    fn move_guest(&mut self, m: u32, store: bool) {
        for (i, g) in Gr::ALL.into_iter().enumerate() {
            if m >> i & 1 == 0 || g == Gr::T {
                continue;
            }
            if let Home::Host(r) = home(g) {
                if store {
                    self.st(Loc::M(CPU, g.cpu_off() - CPU_BIAS), r);
                } else {
                    self.ld(r, Loc::M(CPU, g.cpu_off() - CPU_BIAS));
                }
            }
        }
    }

    /// The host register of T.
    fn t_reg(&mut self) -> u8 {
        if let Home::Host(r) = home(Gr::T) {
            r
        } else {
            self.fail("T has a memory home".to_owned());
            RAX
        }
    }

    /// Merge T into bit 0 of `cpu.sr`. Uses `t` as a temporary.
    fn store_t(&mut self, t: u8) {
        let r = self.t_reg();
        // Only bit 0 of T goes into `sr`, as arm64's `bfi` does.
        x64!(self.ops
            ; mov Rd(t), Rd(r)
            ; and Rd(t), 1
            ; and DWORD [Rq(CPU) + SR - CPU_BIAS], -2
            ; or DWORD [Rq(CPU) + SR - CPU_BIAS], Rd(t)
        );
    }

    /// Load T from bit 0 of `cpu.sr`.
    fn load_t(&mut self) {
        let r = self.t_reg();
        x64!(self.ops
            ; mov Rd(r), DWORD [Rq(CPU) + SR - CPU_BIAS]
            ; and Rd(r), 1
        );
    }

    /// Store every pinned guest register to `Cpu` (T into `sr`, FR into the row `cpu.fpscr` selects).
    /// Uses `t` as a temporary.
    fn store_guest(&mut self, t: u8) {
        self.move_guest(u32::MAX, true);
        self.store_t(t);
        self.store_fr(None, t);
    }

    /// Load every pinned guest register from `Cpu` (T from `sr`, FR from the row `cpu.fpscr`
    /// selects). Uses `t` as a temporary.
    fn load_guest(&mut self, t: u8) {
        self.move_guest(u32::MAX, false);
        self.load_t();
        self.load_fr(None, t);
    }

    fn store_counters(&mut self) {
        x64!(self.ops
            ; mov QWORD [Rq(CTX) + CTX_CYCLES], Rq(CYCLES)
            ; mov QWORD [Rq(CTX) + CTX_STEPS], Rq(STEPS)
        );
    }

    fn load_counters(&mut self) {
        x64!(self.ops
            ; mov Rq(CYCLES), QWORD [Rq(CTX) + CTX_CYCLES]
            ; mov Rq(STEPS), QWORD [Rq(CTX) + CTX_STEPS]
        );
    }

    fn add_counter(&mut self, r: u8, n: u32) {
        if let Ok(n) = i32::try_from(n) {
            self.arith_imm(true, Arith::Add, Loc::R(r), n);
        } else {
            self.push(RAX);
            x64!(self.ops ; mov eax, n as i32 ; add Rq(r), rax);
            self.pop(RAX);
        }
    }

    /// The helper call of [`Emit::call_helper`]: the step's PC is `pc`, or the one in `cpu.pc`.
    ///
    /// With [`Emit::places`], every guest register goes to `Cpu` first and stays there after the call.
    fn helper(&mut self, pc: Option<u32>, saves: Saves) {
        if self.places.is_some() && pc.is_some() {
            self.place(|p| p.flush(u64::MAX >> (64 - NREG)));
            self.store_counters();
            self.call_step(pc);
            return self.load_counters();
        }
        let keep = Self::caller_saved();
        // T comes back from `sr` when it went there, else (a caller-saved home) from its slot.
        let t_in_sr = (saves.stored | saves.reloaded) & T_BIT != 0;
        self.move_guest(saves.stored | keep, true);
        if saves.stored & T_BIT != 0 {
            self.store_t(RAX);
        } else if keep & T_BIT != 0 {
            let r = self.t_reg();
            x64!(self.ops ; mov DWORD [rsp + T_SLOT], Rd(r));
        }
        self.store_fr(saves.bank, RAX);
        self.store_counters();
        self.call_step(pc);
        self.load_counters();
        self.move_guest(saves.reloaded | keep, false);
        if t_in_sr && (saves.reloaded | keep) & T_BIT != 0 {
            self.load_t();
        } else if keep & T_BIT != 0 {
            let r = self.t_reg();
            x64!(self.ops ; mov Rd(r), DWORD [rsp + T_SLOT]);
        }
        self.load_fr(if saves.bank_changes { None } else { saves.bank }, RCX);
    }

    /// Call `ctx.helper(ctx, pc)`; no `pc` is the one in `cpu.pc`.
    fn call_step(&mut self, pc: Option<u32>) {
        x64!(self.ops ; mov rdi, Rq(CTX));
        if let Some(pc) = pc {
            x64!(self.ops ; mov esi, pc as i32);
        } else {
            x64!(self.ops ; mov esi, DWORD [Rq(CPU) + cpu_off::PC as i32 - CPU_BIAS]);
        }
        x64!(self.ops ; call QWORD [Rq(CTX) + CTX_HELPER]);
    }

    /// The check of `range` off the register at `b` in the maps (see [`Emit::check_range`]): the host
    /// address of the register's value in rdx, or a jump to `miss`.
    fn range_map_check(&mut self, b: Loc, range: Range, miss: Label) {
        // The lowest address of the range in ecx (zero-extended), the map entry's index in rax,
        // the pointer in rdx.
        self.ld(RCX, b);
        if range.min_off != 0 {
            self.arith_imm(false, Arith::Add, Loc::R(RCX), range.min_off);
        }
        let chunk_mask: i32 = if range.write {
            self.ld64(RDX, Loc::M(CTX, CTX_WRITE_MAP));
            x64!(self.ops
                ; mov eax, ecx
                ; shr eax, 20
                ; mov rdx, QWORD [rdx + rax * 8]
            );
            0x000F_FFFF
        } else {
            self.ld64(RDX, Loc::M(CTX, CTX_RAM_MAP));
            x64!(self.ops
                ; mov eax, ecx
                ; shr eax, 24
                ; mov rdx, QWORD [rdx + rax * 8]
            );
            0x00FF_FFFF
        };
        let code = if range.write { RAM_MAP_CODE } else { 0 };
        let mask = RAM_MAP_INVALID | code | u64::from(range.align - 1);
        x64!(self.ops
            ; add rdx, rcx
            ; mov rax, QWORD mask as i64
            ; test rdx, rax
        );
        if range.write {
            let (at, back) = (self.label(), self.label());
            x64!(self.ops ; jnz =>at);
            self.bind(back);
            self.range_checks.push(RangeCheck { at, back, miss, base: b, range });
        } else {
            x64!(self.ops ; jnz =>miss);
        }
        if range.span > 0 {
            // The range ends in the chunk it starts in.
            x64!(self.ops
                ; and ecx, chunk_mask
                ; cmp ecx, chunk_mask - range.span as i32
                ; ja =>miss
            );
        }
        if range.min_off != 0 {
            self.arith_imm(true, Arith::Sub, Loc::R(RDX), range.min_off);
        }
    }

    /// The out-of-line part of a range check that writes (see [`RangeCheck`]): the pages of `base +
    /// w_lo` and `base + w_hi` in `code_bits`, as [`X64::code_check`] reads them.
    fn range_check(&mut self, c: &RangeCheck) {
        let (miss, back, r) = (c.miss, c.back, c.range);
        self.bind(c.at);
        x64!(self.ops
            ; test rdx, rdx
            ; js =>miss
        );
        if r.align > 1 {
            x64!(self.ops
                ; test dl, (r.align - 1) as i8
                ; jnz =>miss
            );
        }
        let pages = if r.two_pages { vec![r.w_lo, r.w_hi] } else { vec![r.w_lo] };
        for off in pages {
            self.ld(RAX, c.base);
            x64!(self.ops
                ; add eax, off
                ; and eax, 0x1FFF_FFFF
                ; shr eax, 12
                ; mov ecx, eax
                ; shr eax, 3
                ; add rax, QWORD [Rq(CTX) + CTX_CODE_BITS]
                ; movzx eax, BYTE [rax]
                ; and ecx, 7
                ; shr eax, cl
                ; test al, 1
                ; jnz =>miss
            );
        }
        self.ld(RCX, c.base);
        x64!(self.ops
            ; add ecx, r.min_off
            // Bits 62 (the code flag) and 63 (clear, tested above) of the pointer.
            ; shl rdx, 2
            ; shr rdx, 2
            ; jmp =>back
        );
    }

    /// The out-of-line part of a store check (see [`CodeCheck`]). The physical page
    /// `(addr & 0x1FFF_FFFF) >> 12` is bit `page & 7` of byte `page >> 3` of the little-endian
    /// `code_bits` words.
    fn code_check(&mut self, c: &CodeCheck) {
        let (miss, back) = (c.miss, c.back);
        self.bind(c.at);
        x64!(self.ops
            ; test rdx, rdx
            ; js =>miss
        );
        if c.width > 1 {
            x64!(self.ops
                ; test dl, (c.width - 1) as i8
                ; jnz =>miss
            );
        }
        x64!(self.ops
            ; and ecx, 0x1FFF_FFFF
            ; shr ecx, 12
            ; mov eax, ecx
            ; shr eax, 3
            ; add rax, QWORD [Rq(CTX) + CTX_CODE_BITS]
            ; movzx eax, BYTE [rax]
            ; and ecx, 7
            ; shr eax, cl
            ; test al, 1
            ; jnz =>miss
            // Bits 62 (the code flag) and 63 (clear, tested above) of the pointer.
            ; shl rdx, 2
            ; shr rdx, 2
            ; jmp =>back
        );
    }

    /// The entry stub (see `stubs`): a `BlockFn` that saves the callee-saved registers, loads the
    /// pinned state, calls `ctx.entry`, stores the pinned state back and returns 0.
    pub(crate) fn entry_stub() -> Result<Vec<u8>, String> {
        let mut e = Self::new(None);
        x64!(e.ops
            ; push rbx
            ; push rbp
            ; push r12
            ; push r13
            ; push r14
            ; push r15
            ; sub rsp, FRAME
            ; mov Rq(CTX), rdi
            ; mov Rq(CPU), QWORD [Rq(CTX) + CTX_CPU]
            ; add Rq(CPU), CPU_BIAS
            ; mov Rq(WINDOW), QWORD [Rq(CTX) + CTX_WINDOW]
        );
        e.load_counters();
        e.load_guest(RAX);
        x64!(e.ops ; call QWORD [Rq(CTX) + CTX_ENTRY]);
        e.store_guest(RAX);
        e.store_counters();
        x64!(e.ops
            ; add rsp, FRAME
            ; pop r15
            ; pop r14
            ; pop r13
            ; pop r12
            ; pop rbp
            ; pop rbx
            ; xor eax, eax
            ; ret
        );
        e.finish()
    }
}

impl Emit for X64 {
    const MOVES: bool = true;

    fn label(&mut self) -> Label {
        self.ops.new_dynamic_label()
    }

    fn bind(&mut self, l: Label) {
        x64!(self.ops ; =>l);
    }

    fn jump(&mut self, l: Label) {
        x64!(self.ops ; jmp =>l);
    }

    fn branch(&mut self, c: Cond, a: V, b: V, l: Label) {
        let c = self.cmp(c, a, b);
        self.branch_on(c, l);
    }

    fn branch64(&mut self, c: Cond, a: V64, b: V64, l: Label) {
        let c = self.cmp64(c, a, b);
        self.branch_on(c, l);
    }

    /// The limit is a memory operand of the compare, the sum a `lea`.
    fn branch_limit(&mut self, c: Cond, a: V64, extra: u32, off: i32, l: Label) {
        let (Loc::R(r), Ok(k)) = (self.loc64(a), i32::try_from(extra)) else {
            return self.fail(format!("limit test of {a:?} + {extra}"));
        };
        let r = if k == 0 {
            r
        } else {
            self.enc(None, true, false, false, &[0x8D], RAX, Loc::M(r, k));
            RAX
        };
        self.cmpq(Loc::R(r), Loc::M(CTX, off));
        self.branch_on(Ok(c), l);
    }

    fn branch_bits(&mut self, base: V, off: i32, bits: u8, l: Label) {
        if let Some(b) = self.reg64(base) {
            self.enc(None, false, false, false, &[0xF6], 0, Loc::M(b, off));
            self.ops.push(bits);
            self.branch_on(Ok(Cond::Ne), l);
        }
    }

    fn branch_word(&mut self, width: u8, base: V, off: i32, k: u32, equal: bool, l: Label) {
        let Some(b) = self.reg64(base) else { return };
        let m = Loc::M(b, off);
        match (width, i32::try_from(k)) {
            (1, Ok(k)) => {
                self.enc(None, false, false, false, &[0x80], Arith::Cmp as u8, m);
                self.ops.push(k as u8);
            }
            (4, _) => self.arith_imm(false, Arith::Cmp, m, k as i32),
            (8, Ok(k)) => self.arith_imm(true, Arith::Cmp, m, k),
            _ => return self.fail(format!("compare of {width} bytes with {k:#x}")),
        }
        self.branch_on(Ok(if equal { Cond::Eq } else { Cond::Ne }), l);
    }

    fn mov(&mut self, dst: V, src: V) {
        if let Some(d) = self.dst(dst) {
            let s = self.loc(src);
            self.mov_loc(d, s);
        }
    }

    fn alu(&mut self, op: Alu, dst: V, a: V, b: V) {
        let Some(d) = self.dst(dst) else { return };
        let (a, b) = (self.loc(a), self.loc(b));
        if let (Loc::I(x), Loc::I(y)) = (a, b) {
            return self.mov_loc(d, Loc::I(op.eval(x, y)));
        }
        if self.flags.is_some() {
            if let (Alu::Add, Loc::R(r), Loc::R(x), Loc::I(k)) = (op, d, a, b) {
                return self.enc(None, false, false, false, &[0x8D], r, Loc::M(x, k as i32));
            }
            self.save_flags();
        }
        if op.shifts() {
            return self.shift(op, d, a, b);
        }
        let is_mem = |l: Loc| matches!(l, Loc::M(..));
        // imul has no memory destination form.
        let mem_dst = op != Alu::Mul;
        match d {
            Loc::R(r) if a == d => self.op_reg(op, r, b),
            Loc::R(r) if b != d => {
                self.ld(r, a);
                self.op_reg(op, r, b);
            }
            Loc::R(r) if op.commutes() => self.op_reg(op, r, a),
            Loc::M(mb, mo) if mem_dst && a == d && !is_mem(b) => self.op_mem(op, mb, mo, b),
            Loc::M(mb, mo) if mem_dst && b == d && op.commutes() && !is_mem(a) => self.op_mem(op, mb, mo, a),
            _ => self.alu_generic(op, d, a, b),
        }
    }

    fn un(&mut self, op: Un, dst: V, src: V) {
        let Some(d) = self.dst(dst) else { return };
        let s = self.loc(src);
        if let Loc::I(x) = s {
            return self.mov_loc(d, Loc::I(op.eval(x)));
        }
        match (op, d) {
            (Un::Not | Un::Neg | Un::SwapB, _) => {
                self.mov_loc(d, s);
                match (op, d) {
                    (Un::Not, Loc::R(r)) => x64!(self.ops ; not Rd(r)),
                    (Un::Not, Loc::M(b, o)) => x64!(self.ops ; not DWORD [Rq(b) + o]),
                    (Un::Neg, Loc::R(r)) => x64!(self.ops ; neg Rd(r)),
                    (Un::Neg, Loc::M(b, o)) => x64!(self.ops ; neg DWORD [Rq(b) + o]),
                    // Rotating the low halfword by 8 exchanges its bytes and keeps the high one.
                    (Un::SwapB, Loc::R(r)) => x64!(self.ops ; rol Rw(r), 8),
                    (Un::SwapB, Loc::M(b, o)) => x64!(self.ops ; rol WORD [Rq(b) + o], 8),
                    _ => self.fail(format!("{op:?} into {d:?}")),
                }
            }
            (_, Loc::R(r)) => self.ext(op, r, s),
            (_, d) => {
                self.push(RAX);
                self.ext(op, RAX, s.shifted(8));
                self.st(d.shifted(8), RAX);
                self.pop(RAX);
            }
        }
    }

    fn mul_wide(&mut self, signed: bool, a: V, b: V) {
        if matches!(a, V::S(_)) || matches!(b, V::S(_)) {
            self.fail(format!("mul_wide of scratch operands {a:?} {b:?}"));
            return;
        }
        let (a, b) = (self.loc(a), self.loc(b));
        self.ld(RAX, a);
        let b = if let Loc::I(y) = b {
            x64!(self.ops ; mov ecx, y as i32);
            Loc::R(RCX)
        } else {
            b
        };
        // edx:eax = eax * b.
        match (signed, b) {
            (true, Loc::R(x)) => x64!(self.ops ; imul Rd(x)),
            (true, Loc::M(mb, mo)) => x64!(self.ops ; imul DWORD [Rq(mb) + mo]),
            (false, Loc::R(x)) => x64!(self.ops ; mul Rd(x)),
            (false, Loc::M(mb, mo)) => x64!(self.ops ; mul DWORD [Rq(mb) + mo]),
            (_, Loc::I(_) | Loc::X(..)) => unreachable!("a constant is in ecx, and guest state is not indexed"),
        }
        x64!(self.ops ; mov ecx, edx);
    }

    fn in_memory(&self, v: V) -> bool {
        match v {
            V::G(g) => matches!(self.gloc(g), Loc::M(..)),
            V::S(n) => n == 3,
            V::Imm(_) => false,
        }
    }

    fn set_test(&mut self, dst: V, a: V, b: V) {
        let (la, lb) = (self.loc(a), self.loc(b));
        self.save_flags();
        let d = match self.dst(dst) {
            Some(Loc::R(d)) if la != Loc::R(d) && lb != Loc::R(d) => d,
            _ => return set_test_generic(self, dst, a, b),
        };
        let (x, y) = match (la, lb) {
            (Loc::I(x), Loc::I(y)) => {
                self.want_flags = false;
                return self.ld(d, Loc::I(u32::from(x & y == 0)));
            }
            (Loc::M(..), Loc::M(..)) => return set_test_generic(self, dst, a, b),
            (Loc::I(_), y) => (y, la),
            (x, y) => (x, y),
        };
        // `xor` first: it changes the flags.
        if !self.want_flags {
            x64!(self.ops ; xor Rd(d), Rd(d));
        }
        match (x, y) {
            (Loc::R(r), m) | (m, Loc::R(r)) if !matches!(m, Loc::I(_)) => {
                self.enc(None, false, false, false, &[0x85], r, m);
            }
            // The low byte decides ZF, the only flag used, when the constant has no other bits.
            (m, Loc::I(v)) if v <= 0xFF => {
                self.enc(None, false, false, true, &[0xF6], 0, m);
                self.ops.push(v as u8);
            }
            (m, Loc::I(v)) => {
                self.enc(None, false, false, false, &[0xF7], 0, m);
                self.ops.push_i32(v as i32);
            }
            _ => self.fail(format!("test of {x:?} and {y:?}")),
        }
        if self.want_flags {
            return self.set_flags(Cond::Eq, dst);
        }
        x64!(self.ops ; sete Rb(d));
    }

    fn set_cond(&mut self, c: Cond, dst: V, a: V, b: V) {
        let Some(d) = self.dst(dst) else { return };
        self.save_flags();
        match self.cmp(c, a, b) {
            Err(hit) => {
                self.want_flags = false;
                self.mov_loc(d, Loc::I(u32::from(hit)));
            }
            Ok(c) => self.set_flags(c, dst),
        }
    }

    fn t_to_flags(&mut self) {
        self.want_flags = self.places.is_some();
    }

    fn t_in_flags(&self) -> bool {
        self.flags.is_some()
    }

    fn branch_t(&mut self, set: bool, l: Label) {
        if let Some(c) = self.flags.take() {
            return self.branch_on(Ok(if set { c } else { c.invert() }), l);
        }
        self.branch(if set { Cond::Ne } else { Cond::Eq }, V::G(Gr::T), V::Imm(0), l);
    }

    fn know_t(&mut self, t: bool) {
        if let Some(p) = &mut self.places {
            p.know_t(t);
        }
    }

    fn settle_t(&mut self) {
        self.place(Places::settle_t);
    }

    fn shift_out(&mut self, left: bool, arith: bool, n: V, t: V) {
        self.save_flags();
        let Some(d) = self.dst(n) else { return };
        // The carry is the bit shifted out.
        self.enc(None, false, false, false, &[0xD1], if left { 4 } else if arith { 7 } else { 5 }, d);
        self.set_flags(Cond::Ult, t);
    }

    fn count_down(&mut self, n: V, t: V) {
        self.save_flags();
        let Some(d) = self.dst(n) else { return };
        self.arith_imm(false, Arith::Sub, d, 1);
        self.set_flags(Cond::Eq, t);
    }

    fn fr_sign(&mut self, n: u8, clear: bool) {
        match self.floc(n) {
            FLoc::X(x) => {
                let at = if clear { CTX_NO_SIGN } else { CTX_SIGN };
                self.enc(Some(0xF3), false, false, false, &[0x0F, 0x10], 0, Loc::M(CTX, at));
                if clear {
                    x64!(self.ops ; andps Rx(x), xmm0);
                } else {
                    x64!(self.ops ; xorps Rx(x), xmm0);
                }
            }
            FLoc::M(o) => {
                self.save_flags();
                let (op, k) = if clear { (Arith::And, i32::MAX) } else { (Arith::Xor, i32::MIN) };
                self.arith_imm(false, op, Loc::M(CPU, o), k);
            }
        }
    }

    fn load_ctx(&mut self, dst: V, off: i32) {
        if let Some(d) = self.dst(dst) {
            self.mov_loc(d, Loc::M(CTX, off));
        }
    }

    fn store_ctx(&mut self, off: i32, src: V) {
        let s = self.loc(src);
        self.mov_loc(Loc::M(CTX, off), s);
    }

    fn load_ctx64(&mut self, dst: V, off: i32) {
        if let Some(d) = self.scratch64(dst) {
            self.mov_loc64(d, Loc::M(CTX, off));
        }
    }

    fn store_ctx64(&mut self, off: i32, src: V) {
        let s = match src {
            V::Imm(x) => Some(Loc::I(x)),
            _ => self.scratch64(src),
        };
        if let Some(s) = s {
            self.mov_loc64(Loc::M(CTX, off), s);
        }
    }

    fn load_cpu(&mut self, dst: V, off: i32) {
        if let Some(d) = self.dst(dst) {
            self.mov_loc(d, Loc::M(CPU, off - CPU_BIAS));
        }
    }

    fn store_cpu(&mut self, off: i32, src: V) {
        let s = self.loc(src);
        self.mov_loc(Loc::M(CPU, off - CPU_BIAS), s);
    }

    fn store_cpu8(&mut self, off: i32, src: V) {
        match self.loc(src) {
            Loc::R(r) => x64!(self.ops ; mov BYTE [Rq(CPU) + off - CPU_BIAS], Rb(r)),
            Loc::I(v) => x64!(self.ops ; mov BYTE [Rq(CPU) + off - CPU_BIAS], v as i8),
            s @ (Loc::M(..) | Loc::X(..)) => {
                self.push(RAX);
                self.ld(RAX, s.shifted(8));
                x64!(self.ops ; mov BYTE [Rq(CPU) + off - CPU_BIAS], al);
                self.pop(RAX);
            }
        }
    }

    fn set_fr_bank(&mut self, bank: u8) {
        self.fr_bank = bank & 1;
    }

    fn fr_bits(&mut self, dst: V, n: u8) {
        let Some(d) = self.dst(dst) else { return };
        match (self.floc(n), d) {
            (FLoc::X(x), Loc::R(r)) => x64!(self.ops ; movd Rd(r), Rx(x)),
            (FLoc::X(x), Loc::M(b, o)) => x64!(self.ops ; movd DWORD [Rq(b) + o], Rx(x)),
            (FLoc::M(o), d) => self.mov_loc(d, Loc::M(CPU, o)),
            (FLoc::X(_), Loc::I(_) | Loc::X(..)) => {}
        }
    }

    fn set_fr_bits(&mut self, n: u8, src: V) {
        let s = self.loc(src);
        match (self.floc(n), s) {
            (FLoc::X(x), Loc::R(r)) => x64!(self.ops ; movd Rx(x), Rd(r)),
            (FLoc::X(x), Loc::M(b, o)) => x64!(self.ops ; movd Rx(x), DWORD [Rq(b) + o]),
            (FLoc::X(x), Loc::I(0)) => x64!(self.ops ; xorps Rx(x), Rx(x)),
            (FLoc::X(x), Loc::I(v)) if v == 1.0f32.to_bits() => {
                self.enc(Some(0xF3), false, false, false, &[0x0F, 0x10], x, Loc::M(CTX, CTX_ONE));
            }
            (FLoc::X(x), Loc::I(v)) => {
                self.push(RAX);
                x64!(self.ops ; mov eax, v as i32 ; movd Rx(x), eax);
                self.pop(RAX);
            }
            (FLoc::X(_), Loc::X(..)) => self.fail("indexed source of FRn".to_owned()),
            (FLoc::M(o), s) => self.mov_loc(Loc::M(CPU, o), s),
        }
    }

    /// `movss xmm, m32` for a pinned `FRn` (a move: MXCSR does not apply), two `mov`s through eax
    /// for one in `Cpu`.
    fn fr_load_ptr(&mut self, n: u8, off: i32) {
        self.fr_word_load(usize::from(self.fr_bank), n, off);
    }

    fn fr_word_load(&mut self, bank: usize, n: u8, off: i32) {
        match self.floc_of(bank as u8, n) {
            FLoc::X(x) => self.enc(Some(0xF3), false, false, false, &[0x0F, 0x10], x, self.ptr_at(off)),
            FLoc::M(o) => {
                self.ld(RAX, self.ptr_at(off));
                self.st(Loc::M(CPU, o), RAX);
            }
        }
    }

    /// `movss m32, xmm` for a pinned `FRn`, two `mov`s through eax for one in `Cpu`.
    fn fr_store_ptr(&mut self, n: u8, off: i32) {
        self.fr_word_store(usize::from(self.fr_bank), n, off);
    }

    fn fr_word_store(&mut self, bank: usize, n: u8, off: i32) {
        match self.floc_of(bank as u8, n) {
            FLoc::X(x) => self.enc(Some(0xF3), false, false, false, &[0x0F, 0x11], x, self.ptr_at(off)),
            FLoc::M(o) => {
                self.ld(RAX, Loc::M(CPU, o));
                self.st(self.ptr_at(off), RAX);
            }
        }
    }

    /// `movaps` or `movss` (moves), or two `mov`s through eax between two homes in `Cpu`.
    fn fr_copy(&mut self, d: u8, s: u8) {
        let b = usize::from(self.fr_bank);
        self.fr_word_copy((b, d), (b, s));
    }

    fn fr_word_copy(&mut self, d: (usize, u8), s: (usize, u8)) {
        match (self.floc_of(d.0 as u8, d.1), self.floc_of(s.0 as u8, s.1)) {
            (FLoc::X(x), f) => self.fld(x, f),
            (f, FLoc::X(x)) => self.fst(f, x),
            (FLoc::M(a), FLoc::M(b)) => {
                if a != b {
                    x64!(self.ops
                        ; mov eax, DWORD [Rq(CPU) + b]
                        ; mov DWORD [Rq(CPU) + a], eax
                    );
                }
            }
        }
    }

    fn fbin(&mut self, op: FBin, n: u8, m: u8) {
        let (a, b) = (self.floc(n), self.floc(m));
        let fix = !HOST_FIRST_NAN && matches!(op, FBin::Add | FBin::Mul);
        // In place where nothing needs FRn's old value after the operation.
        let x = match a {
            FLoc::X(x) if !fix => x,
            _ => 0,
        };
        self.fld(x, a);
        match op {
            FBin::Add => op_xf!(self.ops, addss, x, b),
            FBin::Sub => op_xf!(self.ops, subss, x, b),
            FBin::Mul => op_xf!(self.ops, mulss, x, b),
            FBin::Div => op_xf!(self.ops, divss, x, b),
        }
        if fix {
            // The NaN test changes the flags, which may hold T for a branch.
            self.save_flags();
            let (at, back) = (self.label(), self.label());
            x64!(self.ops
                ; ucomiss xmm0, xmm0
                ; jp =>at
            );
            self.bind(back);
            self.fp_fixes.push(FpFix::FirstNan { at, back, a, b });
        }
        self.fst(a, x);
    }

    fn fmac(&mut self, n: u8, m: u8) {
        let (fr0, b, c) = (self.floc(0), self.floc(m), self.floc(n));
        self.fwiden(0, fr0);
        self.fwiden(1, b);
        x64!(self.ops ; mulsd xmm0, xmm1);
        self.fwiden(2, c);
        // A NaN result is the first operand's NaN of each operation, the interpreter's choice too.
        x64!(self.ops ; addsd xmm0, xmm2);
        // Packed, as in `fwiden`: the lanes above the result become zero.
        let x = if let FLoc::X(x) = c { x } else { 0 };
        x64!(self.ops ; cvtpd2ps Rx(x), xmm0);
        self.fst(c, x);
    }

    fn fipr(&mut self, n: u8, m: u8) {
        // The first operand of each operation is the interpreter's first choice of NaN (see `fmac`).
        x64!(self.ops ; xorps xmm0, xmm0);
        for i in 0..4 {
            let (a, b) = (self.floc(m + i), self.floc(n + i));
            self.fwiden(1, a);
            self.fwiden(2, b);
            x64!(self.ops ; mulsd xmm1, xmm2 ; addsd xmm0, xmm1);
        }
        let d = self.floc(n + 3);
        let x = if let FLoc::X(x) = d { x } else { 0 };
        x64!(self.ops ; cvtpd2ps Rx(x), xmm0);
        self.fst(d, x);
    }

    fn fcmp(&mut self, gt: bool, n: u8, m: u8) {
        let (a, b) = (self.floc(n), self.floc(m));
        let x = if let FLoc::X(x) = a {
            x
        } else {
            self.fld(0, a);
            0
        };
        self.save_flags();
        op_xf!(self.ops, ucomiss, x, b);
        // Unordered sets ZF, PF and CF: EQ needs ZF without PF, GT neither ZF nor CF.
        if gt {
            return self.set_flags(Cond::Ugt, V::G(Gr::T));
        }
        x64!(self.ops
            ; sete al
            ; setnp cl
            ; and al, cl
            ; movzx eax, al
        );
        if let Some(t) = self.dst(V::G(Gr::T)) {
            self.st(t, RAX);
        }
    }

    fn float(&mut self, n: u8) {
        let f = self.floc(n);
        x64!(self.ops ; xorps xmm0, xmm0);
        match self.loc(V::G(Gr::Fpul)) {
            Loc::R(r) => x64!(self.ops ; cvtsi2ss xmm0, Rd(r)),
            Loc::M(b, o) => x64!(self.ops ; cvtsi2ss xmm0, DWORD [Rq(b) + o]),
            Loc::I(_) | Loc::X(..) => self.fail("FPUL is in a register or `Cpu`".to_owned()),
        }
        self.fst(f, 0);
    }

    fn ftrc(&mut self, n: u8) {
        let f = self.floc(n);
        let done = self.label();
        // cvttss2si gives 0x8000_0000 for a NaN and for any value out of range: a positive one
        // that is not a NaN saturates to 0x7FFF_FFFF instead.
        match f {
            FLoc::X(x) => x64!(self.ops ; cvttss2si eax, Rx(x)),
            FLoc::M(o) => x64!(self.ops ; cvttss2si eax, DWORD [Rq(CPU) + o]),
        }
        x64!(self.ops
            ; cmp eax, i32::MIN
            ; jne =>done
        );
        self.fbits(RCX, f);
        x64!(self.ops
            ; test ecx, ecx
            ; js =>done
            ; cmp ecx, 0x7F80_0000
            ; ja =>done
            ; mov eax, 0x7FFF_FFFF
            ; =>done
        );
        if let Some(d) = self.dst(V::G(Gr::Fpul)) {
            self.st(d, RAX);
        }
    }

    fn spill_fr(&mut self) {
        if self.places.is_some() {
            return self.place(|p| p.flush(FR_MASK));
        }
        self.store_fr(Some(self.fr_bank), RCX);
    }

    fn reload_fr(&mut self) {
        self.load_fr(None, RCX);
        // The homes hold the bank `cpu.fpscr` selects. The unit goes on only when that is the key's
        // (see `region`); any other way out needs the registers just where they are.
        if let Some(p) = &mut self.places {
            p.adopt(&Places::pinned(&POOL, self.fr_bank), FR_MASK);
        }
    }

    fn places(&self) -> Option<Spot> {
        self.places.clone().map(|p| (p, self.fr_bank))
    }

    fn set_places(&mut self, spot: Option<Spot>) {
        if let Some((places, bank)) = spot {
            self.places = Some(places);
            self.fr_bank = bank;
        }
    }

    fn homes(bank: u8) -> u64 {
        Places::pinned(&POOL, bank).held()
    }

    fn load_homes(&mut self) {
        self.load_guest(RAX);
    }

    fn at_homes(&mut self, bank: u8) {
        self.fr_bank = bank & 1;
        self.places = Some(Places::pinned(&POOL, bank));
    }

    fn is_home(&self) -> bool {
        self.places.as_ref().is_none_or(|p| *p == Places::pinned(&POOL, self.fr_bank))
    }

    fn go_home(&mut self) {
        let to = Places::pinned(&POOL, self.fr_bank);
        self.place(|p| p.shuffle(&POOL, &to));
    }

    fn go_to(&mut self, to: &Places) {
        self.place(|p| p.shuffle(&POOL, to));
    }

    fn need(&mut self, reads: u64, writes: u64, now: &Look, after: &Look) {
        self.place(|p| p.need(&POOL, reads, writes, now, after));
    }

    fn define(&mut self, reads: u64, writes: u64, now: &Look, after: &Look) {
        self.place(|p| p.define(&POOL, reads, writes, now, after));
    }

    /// With [`Emit::places`] the registers stay where they are: each belongs to its bank.
    fn frchg(&mut self, bank: u8) {
        if self.places.is_some() {
            self.arith_imm(false, Arith::Xor, Loc::M(CPU, FPSCR - CPU_BIAS), sh4::cpu::fpscr::FR as i32);
            self.fr_bank = bank ^ 1;
            return;
        }
        self.load_cpu(V::S(0), FPSCR);
        self.alu(Alu::Xor, V::S(0), V::S(0), V::Imm(sh4::cpu::fpscr::FR));
        self.spill_fr();
        self.store_cpu(FPSCR, V::S(0));
        self.reload_fr_bank(bank ^ 1);
    }

    fn reload_fr_bank(&mut self, bank: u8) {
        self.load_fr(Some(bank), RCX);
    }

    fn add64(&mut self, dst: V, a: V64, k: u32) {
        let Some(d) = self.scratch64(dst) else { return };
        let a = self.loc64(a);
        // Work in the destination register, or in rax for the S(3) frame slot.
        let (w, pushed) = if let Loc::R(r) = d {
            (r, 0)
        } else {
            self.push(RAX);
            (RAX, 8)
        };
        self.ld64(w, a.shifted(pushed));
        if let Ok(k) = i32::try_from(k) {
            self.arith_imm(true, Arith::Add, Loc::R(w), k);
        } else {
            let t = if w == RAX { RCX } else { RAX };
            self.push(t);
            x64!(self.ops ; mov Rd(t), k as i32 ; add Rq(w), Rq(t));
            self.pop(t);
        }
        if pushed > 0 {
            self.mov_loc64(d.shifted(pushed), Loc::R(RAX));
            self.pop(RAX);
        }
    }

    fn add_index64(&mut self, dst: V, base: V64, idx: V, shift: u8) {
        let Some(d) = self.reg64(dst) else { return };
        let b = match self.loc64(base) {
            Loc::R(b) => b,
            l => {
                self.fail(format!("base {l:?} is not a register"));
                return;
            }
        };
        if shift > 4 {
            self.fail(format!("index shift {shift}"));
            return;
        }
        let i = self.loc(idx);
        // A register holds a 32-bit value zero-extended, as every 32-bit operation leaves it.
        if let Loc::R(x) = i
            && shift < 4
        {
            match shift {
                0 => x64!(self.ops ; lea Rq(d), [Rq(b) + Rq(x)]),
                1 => x64!(self.ops ; lea Rq(d), [Rq(b) + Rq(x) * 2]),
                2 => x64!(self.ops ; lea Rq(d), [Rq(b) + Rq(x) * 4]),
                _ => x64!(self.ops ; lea Rq(d), [Rq(b) + Rq(x) * 8]),
            }
            return;
        }
        // The zero-extended index in `t`: `d` itself unless `d` is the base.
        let t = if d == b { [RAX, RCX, RDX].into_iter().find(|&r| r != d && Loc::R(r) != i).unwrap_or(RAX) } else { d };
        if t != d {
            self.push(t);
        }
        match i {
            Loc::R(x) => x64!(self.ops ; mov Rd(t), Rd(x)),
            l => self.ld(t, l.shifted(if t == d { 0 } else { 8 })),
        }
        let t_pushed = t != d;
        match shift {
            0 => x64!(self.ops ; lea Rq(d), [Rq(b) + Rq(t)]),
            1 => x64!(self.ops ; lea Rq(d), [Rq(b) + Rq(t) * 2]),
            2 => x64!(self.ops ; lea Rq(d), [Rq(b) + Rq(t) * 4]),
            3 => x64!(self.ops ; lea Rq(d), [Rq(b) + Rq(t) * 8]),
            _ => x64!(self.ops ; shl Rq(t), 4 ; lea Rq(d), [Rq(b) + Rq(t)]),
        }
        if t_pushed {
            self.pop(t);
        }
    }

    fn mov64(&mut self, dst: V, k: u64) {
        if let Some(d) = self.reg64(dst) {
            x64!(self.ops ; mov Rq(d), QWORD k as i64);
        }
    }

    fn load_mem(&mut self, width: u8, dst: V, base: V, off: i32) {
        let (Some(d), Some(b)) = (self.reg64(dst), self.reg64(base)) else {
            return;
        };
        match width {
            1 => self.ext(Un::ExtuB, d, Loc::M(b, off)),
            4 => self.ld(d, Loc::M(b, off)),
            8 => self.ld64(d, Loc::M(b, off)),
            _ => self.fail(format!("load of {width} bytes")),
        }
    }

    fn store_mem64(&mut self, base: V, off: i32, src: V) {
        if let (Some(b), Some(s)) = (self.reg64(base), self.reg64(src)) {
            self.mov_loc64(Loc::M(b, off), Loc::R(s));
        }
    }

    fn add_cycles(&mut self, n: u32) {
        self.add_counter(CYCLES, n);
    }

    fn add_steps(&mut self, n: u32) {
        self.add_counter(STEPS, n);
    }

    fn call_helper(&mut self, pc: u32, saves: Saves) {
        self.helper(Some(pc), saves);
    }

    fn call_helper_at_cpu_pc(&mut self) {
        self.helper(None, Saves::ALL);
    }

    fn access(&mut self, width: u8, write: bool, addr: V, miss: Label) {
        if !matches!(width, 1 | 2 | 4 | 8) {
            self.fail(format!("access of {width} bytes"));
            return;
        }
        let a = self.loc(addr);
        if let Some(w) = self.window {
            match a {
                Loc::R(r) => self.enc(None, false, false, false, &[0x8D], RDX, Loc::M(r, w.base.wrapping_neg() as i32)),
                a => {
                    self.ld(RDX, a);
                    self.arith_imm(false, Arith::Sub, Loc::R(RDX), w.base as i32);
                }
            }
            return self.window_access(w, width, write, miss);
        }
        // The zero-extended address in rcx (a 32-bit move extends it, and one already in `S(1)` is
        // zero-extended by the method's contract; the out-of-line page check uses it too).
        self.ld(RCX, a);
        self.map_check(width, write, miss);
        self.ptr = Loc::M(RDX, 0);
    }

    fn access_sum(&mut self, width: u8, write: bool, a: V, b: V, miss: Label) {
        let Some(w) = self.window.filter(|_| matches!(width, 1 | 2 | 4 | 8)) else {
            self.alu(Alu::Add, V::S(1), a, b);
            return self.access(width, write, V::S(1), miss);
        };
        // The sum and the window's offset in one LEA where a register allows it.
        let (la, lb) = match (self.loc(a), self.loc(b)) {
            (la @ (Loc::M(..) | Loc::I(_)), lb) => (lb, la),
            both => both,
        };
        let less = w.base.wrapping_neg();
        match (la, lb) {
            (Loc::R(x), Loc::R(y)) => self.enc(None, false, false, false, &[0x8D], RDX, Loc::X(x, y, less as i32)),
            (Loc::R(x), Loc::I(k)) => {
                self.enc(None, false, false, false, &[0x8D], RDX, Loc::M(x, less.wrapping_add(k) as i32));
            }
            (Loc::R(x), m) => {
                self.ld(RDX, m);
                self.enc(None, false, false, false, &[0x8D], RDX, Loc::X(x, RDX, less as i32));
            }
            (m, Loc::I(k)) | (Loc::I(k), m) => {
                self.ld(RDX, m);
                self.arith_imm(false, Arith::Add, Loc::R(RDX), less.wrapping_add(k) as i32);
            }
            (x, y) => {
                self.ld(RDX, x);
                self.arith(Arith::Add, RDX, y);
                self.arith_imm(false, Arith::Add, Loc::R(RDX), less as i32);
            }
        }
        self.window_access(w, width, write, miss);
    }

    fn access_const(&mut self, width: u8, write: bool, addr: u32, known: bool, miss: Label) {
        if addr & (u32::from(width) - 1) != 0 {
            self.fail(format!("constant access of {width} bytes at {addr:#x} is misaligned"));
            return;
        }
        if let Some(off) = self.window.and_then(|w| addr.checked_sub(w.base).filter(|&off| off < w.len)) {
            if write {
                let page = (addr & 0x1FFF_FFFF) >> 12;
                x64!(self.ops
                    ; mov rax, QWORD [Rq(CTX) + CTX_CODE_BITS]
                    ; test BYTE [rax + (page >> 3) as i32], (1u8 << (page & 7)) as i8
                    ; jnz =>miss
                );
            }
            self.ptr = Loc::M(WINDOW, off as i32);
            return;
        }
        self.ptr = Loc::M(RDX, 0);
        self.ld64(RDX, Loc::M(CTX, CTX_RAM_MAP));
        x64!(self.ops ; mov rdx, QWORD [rdx + (addr >> 24) as i32 * 8]);
        if !known {
            x64!(self.ops
                ; test rdx, rdx
                ; js =>miss
            );
        }
        if write {
            let phys = addr & 0x1FFF_FFFF;
            x64!(self.ops
                ; mov rax, QWORD [Rq(CTX) + CTX_CODE_BITS]
                ; mov rax, QWORD [rax + ((phys >> 18) * 8) as i32]
                ; bt rax, ((phys >> 12) & 63) as i8
                ; jc =>miss
            );
        }
        if i32::try_from(addr).is_ok() {
            x64!(self.ops ; add rdx, addr as i32);
        } else {
            x64!(self.ops ; mov ecx, addr as i32 ; add rdx, rcx);
        }
    }

    fn check_range(&mut self, base: V, range: Range, slot: u8, miss: Label) {
        if !matches!(range.align, 1 | 2 | 4 | 8) || slot >= HOIST_SLOTS {
            self.fail(format!("range check {range:?} in slot {slot}"));
            return;
        }
        let b = self.loc(base);
        if !matches!(b, Loc::R(_) | Loc::M(CPU, _)) {
            self.fail(format!("range base {base:?}"));
            return;
        }
        self.ptr = Loc::M(RDX, 0);
        let origin = Loc::M(RSP, SLOTS + 8 * i32::from(slot));
        if let Some(w) = self.window {
            // The offset of the lowest address in edx; the range ends in the window too.
            let (at, back) = (self.label(), self.label());
            self.ld(RDX, b);
            self.arith_imm(false, Arith::Add, Loc::R(RDX), range.min_off.wrapping_sub(w.base as i32));
            x64!(self.ops
                ; cmp edx, (w.len - 1 - range.span) as i32
                ; ja =>at
            );
            if range.align > 1 {
                x64!(self.ops
                    ; test dl, (range.align - 1) as i8
                    ; jnz =>miss
                );
            }
            if range.write {
                // The flag of the lowest address's chunk also covers the 4 KiB after the chunk.
                debug_assert!(range.span < 1 << 12);
                self.window_code_test(at);
            }
            self.enc(None, true, false, false, &[0x8D], RDX, Loc::X(WINDOW, RDX, -range.min_off));
            self.bind(back);
            self.mov_loc64(origin, Loc::R(RDX));
            self.range_misses.push(RangeCheck { at, back, miss, base: b, range });
            return;
        }
        self.range_map_check(b, range, miss);
        self.mov_loc64(origin, Loc::R(RDX));
    }

    fn slot_ptr(&mut self, slot: u8, off: i32) {
        self.ld64(RDX, Loc::M(RSP, SLOTS + 8 * i32::from(slot)));
        self.ptr = Loc::M(RDX, off);
    }

    fn ptr_add(&mut self, off: i32) {
        self.ptr = self.ptr_at(off);
    }

    fn load_ptr(&mut self, width: u8, signed: bool, dst: V) {
        let Some(d) = self.dst(dst) else { return };
        if d == Loc::R(RDX) {
            self.fail(format!("load into the pointer register {dst:?}"));
            return;
        }
        let r = if let Loc::R(r) = d { r } else { RAX };
        match (width, signed) {
            (1, true) => self.ext(Un::ExtsB, r, self.ptr),
            (1, false) => self.ext(Un::ExtuB, r, self.ptr),
            (2, true) => self.ext(Un::ExtsW, r, self.ptr),
            (2, false) => self.ext(Un::ExtuW, r, self.ptr),
            (4, _) => self.ld(r, self.ptr),
            _ => self.fail(format!("load of {width} bytes")),
        }
        if d != Loc::R(r) {
            self.st(d, r);
        }
    }

    fn store_ptr(&mut self, width: u8, val: V) {
        let s = match self.loc(val) {
            Loc::R(RDX) => {
                self.fail(format!("store of the pointer register {val:?}"));
                return;
            }
            m @ Loc::M(..) => {
                self.ld(RAX, m);
                Loc::R(RAX)
            }
            s => s,
        };
        let p = self.ptr;
        match (width, s) {
            (1, Loc::R(r)) => self.enc(None, false, true, false, &[0x88], r, p),
            (2, Loc::R(r)) => self.enc(Some(0x66), false, false, false, &[0x89], r, p),
            (4, Loc::R(r)) => self.st(p, r),
            (1, Loc::I(v)) => {
                self.enc(None, false, false, false, &[0xC6], 0, p);
                self.ops.push(v as u8);
            }
            (2, Loc::I(v)) => {
                self.enc(Some(0x66), false, false, false, &[0xC7], 0, p);
                self.ops.extend((v as u16).to_le_bytes());
            }
            (4, Loc::I(v)) => {
                self.enc(None, false, false, false, &[0xC7], 0, p);
                self.ops.push_i32(v as i32);
            }
            _ => self.fail(format!("store of {width} bytes from {s:?}")),
        }
    }

    fn leave(&mut self) {
        x64!(self.ops ; ret);
    }

    fn jump_to(&mut self, target: V) {
        match self.scratch64(target) {
            Some(Loc::R(r)) => x64!(self.ops ; jmp Rq(r)),
            Some(Loc::M(b, o)) => x64!(self.ops ; jmp QWORD [Rq(b) + o]),
            _ => {}
        }
    }

    fn offset(&self) -> usize {
        self.ops.offset().0
    }

    fn finish(mut self) -> Result<Vec<u8>, String> {
        for m in std::mem::take(&mut self.window_misses) {
            self.window_miss(&m);
        }
        for m in std::mem::take(&mut self.range_misses) {
            self.bind(m.at);
            self.range_map_check(m.base, m.range, m.miss);
            self.jump(m.back);
        }
        for c in std::mem::take(&mut self.code_checks) {
            self.code_check(&c);
        }
        for c in std::mem::take(&mut self.range_checks) {
            self.range_check(&c);
        }
        for f in std::mem::take(&mut self.fp_fixes) {
            self.fp_fix(&f);
        }
        if let Some(err) = self.err {
            return Err(err);
        }
        self.ops.finalize().map_err(|e| format!("x86-64 assembly failed: {e}"))
    }
}
