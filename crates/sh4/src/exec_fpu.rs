//! FPU executor: single/double-precision arithmetic, FPU register moves, FP loads and stores,
//! FIPR/FTRV, precision conversions, and LDS/STS of FPUL and FPSCR.
//!
//! Register model: `Cpu::fr[bank][i]` holds raw bits. `Cpu::fbank()` is the bank visible as
//! FR0–FR15 and `fbank() ^ 1` holds XF0–XF15. A double `DRn` (n even) is `FR[n]` (high word)
//! followed by `FR[n+1]` (low word).

use crate::Bus;
use crate::cpu::{Cpu, ExResult, Flow, fpscr};
use crate::decode::{Op, m, n};

/// IEEE sign bit of a 32-bit word.
const SIGN: u32 = 0x8000_0000;

impl Cpu {
    #[allow(clippy::too_many_lines, reason = "one arm per opcode; a flat dispatch reads best")]
    pub(crate) fn exec_fpu<B: Bus>(&mut self, bus: &mut B, op: Op, raw: u16) -> ExResult<Flow> {
        let rn = n(raw);
        let rm = m(raw);
        match op {
            Op::Fadd => self.binary(rn, rm, |a, b| first_nan(a + b, a, b), |a, b| first_nan_d(a + b, a, b)),
            Op::Fsub => self.binary(rn, rm, |a, b| a - b, |a, b| a - b),
            Op::Fmul => self.binary(rn, rm, |a, b| first_nan(a * b, a, b), |a, b| first_nan_d(a * b, a, b)),
            Op::Fdiv => self.binary(rn, rm, |a, b| a / b, |a, b| a / b),
            Op::Fsqrt => {
                if self.pr() {
                    let r = self.d_in(rn).sqrt();
                    self.d_out(rn, r);
                } else {
                    let r = self.s_in(rn).sqrt();
                    self.s_out(rn, r);
                }
            }
            Op::Fabs => {
                let (i, b) = (self.sign_index(rn), self.fbank());
                self.fr[b][i] &= !SIGN;
            }
            Op::Fneg => {
                let (i, b) = (self.sign_index(rn), self.fbank());
                self.fr[b][i] ^= SIGN;
            }
            Op::FcmpEq => self.fcmp(rn, rm, false),
            Op::FcmpGt => self.fcmp(rn, rm, true),
            Op::Fmac => self.fmac(rn, rm),
            Op::Fldi0 => self.set_fr_bits(rn, 0),
            Op::Fldi1 => self.set_fr_bits(rn, 1.0f32.to_bits()),
            Op::Flds => self.fpul = self.fr_bits(rn),
            Op::Fsts => self.set_fr_bits(rn, self.fpul),
            Op::Float => {
                let v = f64::from(self.fpul as i32);
                if self.pr() {
                    self.d_out(rn, v);
                } else {
                    self.s_out(rn, v as f32);
                }
            }
            Op::Ftrc => {
                let x = if self.pr() {
                    self.d_in(rn)
                } else {
                    f64::from(self.s_in(rn))
                };
                // Rust `as i32` saturates and maps NaN to 0; the SH-4 maps NaN to 0x8000_0000.
                self.fpul = if x.is_nan() { SIGN } else { (x as i32) as u32 };
            }
            Op::Fcnvsd => {
                let v = f64::from(self.flush32(f32::from_bits(self.fpul)));
                self.d_out(rn, v);
            }
            Op::Fcnvds => {
                let v = self.d_in(rn) as f32;
                self.fpul = self.flush32(v).to_bits();
            }
            Op::Fipr => self.fipr(raw),
            Op::Ftrv => self.ftrv(raw),
            Op::Frchg => self.fpscr ^= fpscr::FR,
            Op::Fschg => self.fpscr ^= fpscr::SZ,
            Op::Fmov => {
                if self.sz() {
                    let v = self.reg_pair(rm);
                    self.set_reg_pair(rn, v);
                } else {
                    let v = self.fr_bits(rm);
                    self.set_fr_bits(rn, v);
                }
            }
            Op::FmovLoad => {
                let (dbl, _) = self.fp_access();
                let addr = self.r[rm];
                self.load_fp(bus, addr, rn, dbl)?;
            }
            Op::FmovStore => {
                let (dbl, _) = self.fp_access();
                let addr = self.r[rn];
                self.store_fp(bus, addr, rm, dbl)?;
            }
            Op::FmovPop => {
                let (dbl, size) = self.fp_access();
                let addr = self.r[rm];
                self.load_fp(bus, addr, rn, dbl)?;
                self.r[rm] = addr.wrapping_add(size);
            }
            Op::FmovPush => {
                let (dbl, size) = self.fp_access();
                let addr = self.r[rn].wrapping_sub(size);
                self.store_fp(bus, addr, rm, dbl)?;
                self.r[rn] = addr;
            }
            Op::FmovLoadR0 => {
                let (dbl, _) = self.fp_access();
                let addr = self.r[0].wrapping_add(self.r[rm]);
                self.load_fp(bus, addr, rn, dbl)?;
            }
            Op::FmovStoreR0 => {
                let (dbl, _) = self.fp_access();
                let addr = self.r[0].wrapping_add(self.r[rn]);
                self.store_fp(bus, addr, rm, dbl)?;
            }
            Op::LdsFpul => self.fpul = self.r[rn],
            Op::LdsFpscr => self.fpscr = self.r[rn] & fpscr::VALID,
            Op::LdsLFpul => {
                let addr = self.r[rn];
                self.fpul = self.read32(bus, addr)?;
                self.r[rn] = addr.wrapping_add(4);
            }
            Op::LdsLFpscr => {
                let addr = self.r[rn];
                self.fpscr = self.read32(bus, addr)? & fpscr::VALID;
                self.r[rn] = addr.wrapping_add(4);
            }
            Op::StsFpul => self.r[rn] = self.fpul,
            Op::StsFpscr => self.r[rn] = self.fpscr,
            Op::StsLFpul => {
                let addr = self.r[rn].wrapping_sub(4);
                let v = self.fpul;
                self.write32(bus, addr, v)?;
                self.r[rn] = addr;
            }
            Op::StsLFpscr => {
                let addr = self.r[rn].wrapping_sub(4);
                let v = self.fpscr;
                self.write32(bus, addr, v)?;
                self.r[rn] = addr;
            }
            _ => unreachable!("not an Fpu op: {op:?}"),
        }
        Ok(Flow::Next)
    }

    // ---------------- precision and denormal handling ----------------

    /// FPSCR.PR: double precision.
    fn pr(&self) -> bool {
        self.fpscr & fpscr::PR != 0
    }

    /// FPSCR.SZ: 64-bit transfers.
    fn sz(&self) -> bool {
        self.fpscr & fpscr::SZ != 0
    }

    /// `(is_double, size_in_bytes)` for FMOV-family memory transfers.
    fn fp_access(&self) -> (bool, u32) {
        let dbl = self.sz();
        (dbl, if dbl { 8 } else { 4 })
    }

    /// With FPSCR.DN set, a denormal reads as (and a denormal result becomes) a zero of the same sign.
    // TODO(rm): FPSCR.RM is ignored; every operation rounds to nearest.
    fn flush32(&self, x: f32) -> f32 {
        if self.fpscr & fpscr::DN != 0 && x.is_subnormal() {
            0.0f32.copysign(x)
        } else {
            x
        }
    }

    fn flush64(&self, x: f64) -> f64 {
        if self.fpscr & fpscr::DN != 0 && x.is_subnormal() {
            0.0f64.copysign(x)
        } else {
            x
        }
    }

    /// Single operand `FRi` with DN applied.
    fn s_in(&self, i: usize) -> f32 {
        self.flush32(self.fr32(i))
    }

    /// Double operand `DRi` with DN applied.
    fn d_in(&self, i: usize) -> f64 {
        self.flush64(self.dr(i))
    }

    /// Store a single result to `FRi` with DN applied.
    fn s_out(&mut self, i: usize, x: f32) {
        let x = self.flush32(x);
        self.set_fr32(i, x);
    }

    /// Store a double result to `DRi` with DN applied.
    fn d_out(&mut self, i: usize, x: f64) {
        let x = self.flush64(x);
        self.set_dr(i, x);
    }

    /// Index of the word holding the sign bit for FABS/FNEG (high word of `DRn` in double mode).
    fn sign_index(&self, rn: usize) -> usize {
        if self.pr() { rn & !1 } else { rn }
    }

    // ---------------- register access ----------------

    /// Raw bits of `FRi` in the visible bank.
    fn fr_bits(&self, i: usize) -> u32 {
        self.fr[self.fbank()][i]
    }

    fn set_fr_bits(&mut self, i: usize, v: u32) {
        let b = self.fbank();
        self.fr[b][i] = v;
    }

    /// `FRi` (visible bank) as f32.
    fn fr32(&self, i: usize) -> f32 {
        f32::from_bits(self.fr_bits(i))
    }

    fn set_fr32(&mut self, i: usize, v: f32) {
        self.set_fr_bits(i, v.to_bits());
    }

    /// Raw 64-bit pair at even index `i` of `bank`: FR[i] is the high word.
    fn pair(&self, bank: usize, i: usize) -> u64 {
        let i = i & !1;
        (u64::from(self.fr[bank][i]) << 32) | u64::from(self.fr[bank][i + 1])
    }

    fn set_pair(&mut self, bank: usize, i: usize, v: u64) {
        let i = i & !1;
        self.fr[bank][i] = (v >> 32) as u32;
        self.fr[bank][i + 1] = v as u32;
    }

    /// `DRi` (visible bank; the low index bit is ignored).
    fn dr(&self, i: usize) -> f64 {
        f64::from_bits(self.pair(self.fbank(), i))
    }

    fn set_dr(&mut self, i: usize, v: f64) {
        let b = self.fbank();
        self.set_pair(b, i, v.to_bits());
    }

    /// `XDi` (the other bank, `fbank() ^ 1`).
    fn xd(&self, i: usize) -> f64 {
        f64::from_bits(self.pair(self.fbank() ^ 1, i))
    }

    fn set_xd(&mut self, i: usize, v: f64) {
        let b = self.fbank() ^ 1;
        self.set_pair(b, i, v.to_bits());
    }

    /// 64-bit transfer register: even `i` is `DRi` (visible bank), odd `i` is `XD(i & 0xE)`.
    fn reg_pair(&self, i: usize) -> u64 {
        if i & 1 == 0 {
            self.dr(i).to_bits()
        } else {
            self.xd(i).to_bits()
        }
    }

    fn set_reg_pair(&mut self, i: usize, v: u64) {
        if i & 1 == 0 {
            self.set_dr(i, f64::from_bits(v));
        } else {
            self.set_xd(i, f64::from_bits(v));
        }
    }

    /// XF element at index `i` (the XMTRX storage in the non-visible bank).
    fn xf_in(&self, i: usize) -> f32 {
        self.flush32(f32::from_bits(self.fr[self.fbank() ^ 1][i]))
    }

    // ---------------- arithmetic ----------------

    /// `FRn op= FRm` (single) or `DRn op= DRm` (double, register numbers masked to even).
    fn binary(&mut self, rn: usize, rm: usize, single: fn(f32, f32) -> f32, double: fn(f64, f64) -> f64) {
        if self.pr() {
            let r = double(self.d_in(rn), self.d_in(rm));
            self.d_out(rn, r);
        } else {
            let r = single(self.s_in(rn), self.s_in(rm));
            self.s_out(rn, r);
        }
    }

    /// FCMP/EQ (`gt == false`) or FCMP/GT: sets T. NaN compares false.
    #[allow(clippy::float_cmp, reason = "IEEE equality and ordering are the intended semantics")]
    fn fcmp(&mut self, rn: usize, rm: usize, gt: bool) {
        let t = if self.pr() {
            let (a, b) = (self.d_in(rn), self.d_in(rm));
            if gt { a > b } else { a == b }
        } else {
            let (a, b) = (self.s_in(rn), self.s_in(rm));
            if gt { a > b } else { a == b }
        };
        self.set_t(t);
    }

    /// `FMAC FR0, FRm, FRn`: `FRn = FR0 * FRm + FRn` (single precision only).
    ///
    /// A NaN result is the first NaN of FR0, FRm, the product and FRn (quieted by the widening): what an
    /// x86 host gives for a multiply and an add in that operand order. It is picked here because the order
    /// the compiler emits differs between compilers. The JIT computes the same (see `sh4_jit::inline`).
    fn fmac(&mut self, rn: usize, rm: usize) {
        let a = f64::from(self.s_in(0));
        let b = f64::from(self.s_in(rm));
        let c = f64::from(self.s_in(rn));
        let p = a * b;
        let r = p + c;
        let r = if !r.is_nan() {
            r
        } else if a.is_nan() {
            a
        } else if b.is_nan() {
            b
        } else if p.is_nan() {
            p
        } else if c.is_nan() {
            c
        } else {
            r
        };
        self.s_out(rn, r as f32);
    }

    /// `FIPR FVm, FVn`: `FR[4*vn+3]` = dot product of `FV[m]` and `FV[n]`, accumulated in f64
    /// from +0. A NaN result is the first NaN met: of the operands of a product (`FVm`'s first), then the
    /// product, then the sum, element by element, as an x86 host gives for that order (see `fmac`).
    fn fipr(&mut self, raw: u16) {
        let vn = usize::from((raw >> 10) & 3) * 4;
        let vm = usize::from((raw >> 8) & 3) * 4;
        let mut acc = 0.0f64;
        for i in 0..4 {
            let a = f64::from(self.s_in(vm + i));
            let b = f64::from(self.s_in(vn + i));
            let sum = acc + a * b;
            acc = if !sum.is_nan() {
                sum
            } else if acc.is_nan() {
                acc
            } else if a.is_nan() {
                a
            } else if b.is_nan() {
                b
            } else {
                sum
            };
        }
        self.s_out(vn + 3, acc as f32);
    }

    /// `FTRV XMTRX, FVn`: `FV[n] = XMTRX * FV[n]`, where XMTRX element (row i, column j) is `XF[i + 4*j]`.
    fn ftrv(&mut self, raw: u16) {
        let base = usize::from((raw >> 10) & 3) * 4;
        let v: [f32; 4] = std::array::from_fn(|j| self.s_in(base + j));
        let mut out = [0f32; 4];
        for (i, o) in out.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for (j, &x) in v.iter().enumerate() {
                acc += f64::from(self.xf_in(i + 4 * j)) * f64::from(x);
            }
            *o = acc as f32;
        }
        for (j, o) in out.into_iter().enumerate() {
            self.s_out(base + j, o);
        }
    }

    // ---------------- memory transfers ----------------

    /// FMOV-family load into `FRn` (single) or `DRn`/`XDn` (double) from `addr`.
    fn load_fp<B: Bus>(&mut self, bus: &mut B, addr: u32, i: usize, dbl: bool) -> ExResult<()> {
        if dbl {
            let hi = self.read32(bus, addr)?;
            let lo = self.read32(bus, addr.wrapping_add(4))?;
            self.set_reg_pair(i, (u64::from(hi) << 32) | u64::from(lo));
        } else {
            let v = self.read32(bus, addr)?;
            self.set_fr_bits(i, v);
        }
        Ok(())
    }

    /// FMOV-family store of `FRm` (single) or `DRm`/`XDm` (double) to `addr`.
    fn store_fp<B: Bus>(&mut self, bus: &mut B, addr: u32, i: usize, dbl: bool) -> ExResult<()> {
        if dbl {
            let v = self.reg_pair(i);
            self.write32(bus, addr, (v >> 32) as u32)?;
            self.write32(bus, addr.wrapping_add(4), v as u32)?;
        } else {
            let v = self.fr_bits(i);
            self.write32(bus, addr, v)?;
        }
        Ok(())
    }
}

/// FADD's and FMUL's result `r` of `FRn op FRm`: when it is a NaN, the first NaN of FRn and FRm,
/// quieted. Which input NaN the host returns depends on the operand order the compiler emits, and
/// compilers swap an addition or a multiplication (Cranelift's x86 backend does, to fold a load;
/// the JIT computes the same, see `sh4_jit::inline`). FSUB and FDIV are never swapped.
fn first_nan(r: f32, a: f32, b: f32) -> f32 {
    const QUIET: u32 = 0x0040_0000;
    if !r.is_nan() {
        r
    } else if a.is_nan() {
        f32::from_bits(a.to_bits() | QUIET)
    } else if b.is_nan() {
        f32::from_bits(b.to_bits() | QUIET)
    } else {
        r
    }
}

/// [`first_nan`] in double precision.
fn first_nan_d(r: f64, a: f64, b: f64) -> f64 {
    const QUIET: u64 = 0x0008_0000_0000_0000;
    if !r.is_nan() {
        r
    } else if a.is_nan() {
        f64::from_bits(a.to_bits() | QUIET)
    } else if b.is_nan() {
        f64::from_bits(b.to_bits() | QUIET)
    } else {
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{TestBus, setup};

    const PR: u32 = fpscr::PR;
    const SZ: u32 = fpscr::SZ;
    const DN: u32 = fpscr::DN;

    const FADD: u16 = 0xF000;
    const FSUB: u16 = 0xF001;
    const FMUL: u16 = 0xF002;
    const FDIV: u16 = 0xF003;
    const FCMP_EQ: u16 = 0xF004;
    const FCMP_GT: u16 = 0xF005;
    const FMOV_R0_LOAD: u16 = 0xF006;
    const FMOV_R0_STORE: u16 = 0xF007;
    const FMOV_LOAD: u16 = 0xF008;
    const FMOV_POP: u16 = 0xF009;
    const FMOV_STORE: u16 = 0xF00A;
    const FMOV_PUSH: u16 = 0xF00B;
    const FMOV: u16 = 0xF00C;
    const FMAC: u16 = 0xF00E;
    const FSTS: u16 = 0xF00D;
    const FLDS: u16 = 0xF01D;
    const FLOAT: u16 = 0xF02D;
    const FTRC: u16 = 0xF03D;
    const FNEG: u16 = 0xF04D;
    const FABS: u16 = 0xF05D;
    const FSQRT: u16 = 0xF06D;
    const FLDI0: u16 = 0xF08D;
    const FLDI1: u16 = 0xF09D;
    const FCNVSD: u16 = 0xF0AD;
    const FCNVDS: u16 = 0xF0BD;
    const FIPR: u16 = 0xF0ED;
    const FTRV: u16 = 0xF1FD;
    const FSCHG: u16 = 0xF3FD;
    const FRCHG: u16 = 0xFBFD;
    const LDS_FPUL: u16 = 0x405A;
    const LDS_FPSCR: u16 = 0x406A;
    const LDS_L_FPUL: u16 = 0x4056;
    const LDS_L_FPSCR: u16 = 0x4066;
    const STS_FPUL: u16 = 0x005A;
    const STS_FPSCR: u16 = 0x006A;
    const STS_L_FPUL: u16 = 0x4052;
    const STS_L_FPSCR: u16 = 0x4062;

    /// Opcode with register fields n (bits 11..8) and m (bits 7..4).
    const fn nm(base: u16, n: u16, m: u16) -> u16 {
        base | (n << 8) | (m << 4)
    }

    /// Opcode with one register field n (bits 11..8).
    const fn n1(base: u16, n: u16) -> u16 {
        base | (n << 8)
    }

    fn hi_lo(v: f64) -> (u32, u32) {
        let b = v.to_bits();
        ((b >> 32) as u32, b as u32)
    }

    /// CPU with `code` at physical 0, the given FPSCR, T set (so compares must clear it),
    /// and raw FR-bank-0 words from `init`.
    fn fpu(code: &[u16], fpscr_val: u32, init: &[(usize, u32)]) -> (Cpu, TestBus) {
        let (mut cpu, bus) = setup(code);
        cpu.fpscr = fpscr_val;
        cpu.set_t(true);
        for &(i, v) in init {
            cpu.fr[0][i] = v;
        }
        (cpu, bus)
    }

    fn go(cpu: &mut Cpu, bus: &mut TestBus, steps: usize) {
        for _ in 0..steps {
            cpu.step(bus);
        }
    }

    /// Run every instruction of `code` once and return the CPU.
    fn exec(code: &[u16], fpscr_val: u32, init: &[(usize, u32)]) -> Cpu {
        let (mut cpu, mut bus) = fpu(code, fpscr_val, init);
        go(&mut cpu, &mut bus, code.len());
        cpu
    }

    #[test]
    fn single_arithmetic_sqrt_and_sign() {
        let cases = [
            (FADD, 1.5f32, 2.25f32, 3.75f32),
            (FSUB, 1.5, 2.25, -0.75),
            (FMUL, 1.5, 2.25, 3.375),
            (FDIV, 3.0, 1.5, 2.0),
        ];
        for (op, a, b, want) in cases {
            let cpu = exec(&[nm(op, 1, 2)], 0, &[(1, a.to_bits()), (2, b.to_bits())]);
            assert_eq!(cpu.fr[0][1], want.to_bits(), "op {op:#06x}");
        }
        let cpu = exec(&[n1(FSQRT, 3)], 0, &[(3, 16.0f32.to_bits())]);
        assert_eq!(cpu.fr[0][3], 4.0f32.to_bits());
        let cpu = exec(&[n1(FNEG, 1)], 0, &[(1, 1.0f32.to_bits())]);
        assert_eq!(cpu.fr[0][1], (-1.0f32).to_bits());
        let cpu = exec(&[n1(FABS, 1)], 0, &[(1, (-2.0f32).to_bits())]);
        assert_eq!(cpu.fr[0][1], 2.0f32.to_bits());
    }

    #[test]
    fn double_precision_pairs_use_high_word_first() {
        let (h0, l0) = hi_lo(1.5);
        let (h2, l2) = hi_lo(2.25);
        let init = [(0, h0), (1, l0), (2, h2), (3, l2)];
        // DR0 = DR0 + DR2. Register fields are masked to even, so FADD FR1,FR3 hits the same pairs.
        let cpu = exec(&[nm(FADD, 0, 2)], PR, &init);
        assert_eq!((cpu.fr[0][0], cpu.fr[0][1]), hi_lo(3.75));
        let cpu = exec(&[nm(FADD, 1, 3)], PR, &init);
        assert_eq!((cpu.fr[0][0], cpu.fr[0][1]), hi_lo(3.75));
        let cpu = exec(&[nm(FMUL, 1, 3)], PR, &init);
        assert_eq!((cpu.fr[0][0], cpu.fr[0][1]), hi_lo(3.375));
        // DR2 = DR2 / DR0 = 1.5
        let cpu = exec(&[nm(FDIV, 2, 0)], PR, &init);
        assert_eq!((cpu.fr[0][2], cpu.fr[0][3]), hi_lo(1.5));
        let (h4, l4) = hi_lo(9.0);
        let cpu = exec(&[n1(FSQRT, 4)], PR, &[(4, h4), (5, l4)]);
        assert_eq!((cpu.fr[0][4], cpu.fr[0][5]), hi_lo(3.0));
        // FNEG / FABS flip or clear bit 31 of the high word only.
        let cpu = exec(&[n1(FNEG, 2)], PR, &init);
        assert_eq!((cpu.fr[0][2], cpu.fr[0][3]), hi_lo(-2.25));
        let (hn, ln) = hi_lo(-2.25);
        let cpu = exec(&[n1(FABS, 2)], PR, &[(2, hn), (3, ln)]);
        assert_eq!((cpu.fr[0][2], cpu.fr[0][3]), hi_lo(2.25));
    }

    #[test]
    fn fcmp_single_and_double_including_nan() {
        let eq = |a: f32, b: f32| exec(&[nm(FCMP_EQ, 1, 2)], 0, &[(1, a.to_bits()), (2, b.to_bits())]).t();
        let gt = |a: f32, b: f32| exec(&[nm(FCMP_GT, 1, 2)], 0, &[(1, a.to_bits()), (2, b.to_bits())]).t();
        assert!(eq(1.0, 1.0));
        assert!(!eq(1.0, 2.0));
        assert!(!eq(f32::NAN, f32::NAN));
        assert!(gt(2.0, 1.0));
        assert!(!gt(1.0, 1.0), "T must be cleared, not left set");
        assert!(!gt(f32::NAN, 1.0));
        assert!(!gt(1.0, f32::NAN));

        let (h0, l0) = hi_lo(-1.0);
        let (h2, l2) = hi_lo(-0.5);
        let init = [(0, h0), (1, l0), (2, h2), (3, l2)];
        assert!(!exec(&[nm(FCMP_GT, 0, 2)], PR, &init).t()); // -1 > -0.5 is false
        assert!(exec(&[nm(FCMP_GT, 2, 0)], PR, &init).t()); // -0.5 > -1 is true
        assert!(exec(&[nm(FCMP_EQ, 0, 0)], PR, &init).t());
        let (hn, ln) = hi_lo(f64::NAN);
        assert!(!exec(&[nm(FCMP_EQ, 0, 0)], PR, &[(0, hn), (1, ln)]).t());
    }

    #[test]
    fn fmac_uses_fr0_single_only() {
        let cpu = exec(
            &[nm(FMAC, 2, 1)],
            0,
            &[(0, 2.0f32.to_bits()), (1, 3.0f32.to_bits()), (2, 1.0f32.to_bits())],
        );
        assert_eq!(cpu.fr[0][2], 7.0f32.to_bits());
    }

    #[test]
    fn float_and_ftrc_conversions_and_saturation() {
        // FLOAT: FPUL (-7) -> FR5.
        let (mut cpu, mut bus) = fpu(&[n1(LDS_FPUL, 1), n1(FLOAT, 5)], 0, &[]);
        cpu.r[1] = (-7i32) as u32;
        go(&mut cpu, &mut bus, 2);
        assert_eq!(cpu.fr[0][5], (-7.0f32).to_bits());

        // FLOAT with PR=1: FPUL (42) -> DR4.
        let (mut cpu, mut bus) = fpu(&[n1(LDS_FPUL, 1), n1(FLOAT, 4)], PR, &[]);
        cpu.r[1] = 42;
        go(&mut cpu, &mut bus, 2);
        assert_eq!((cpu.fr[0][4], cpu.fr[0][5]), hi_lo(42.0));

        // FTRC (single) -> FPUL -> R2.
        let ftrc = |v: f32| exec(&[n1(FTRC, 5), n1(STS_FPUL, 2)], 0, &[(5, v.to_bits())]).r[2];
        assert_eq!(ftrc(1e10), 0x7FFF_FFFF);
        assert_eq!(ftrc(-1e10), 0x8000_0000);
        assert_eq!(ftrc(f32::NAN), 0x8000_0000);
        assert_eq!(ftrc(-3.9), (-3i32) as u32);
        assert_eq!(ftrc(3.9), 3);

        // FTRC (double) from DR4.
        let (h, l) = hi_lo(1e10);
        let cpu = exec(&[n1(FTRC, 4), n1(STS_FPUL, 2)], PR, &[(4, h), (5, l)]);
        assert_eq!(cpu.r[2], 0x7FFF_FFFF);
        let (h, l) = hi_lo(f64::NAN);
        let cpu = exec(&[n1(FTRC, 4), n1(STS_FPUL, 2)], PR, &[(4, h), (5, l)]);
        assert_eq!(cpu.r[2], 0x8000_0000);
    }

    #[test]
    fn fcnvsd_and_fcnvds() {
        // FPUL (1.25f) -> DR6.
        let (mut cpu, mut bus) = fpu(&[n1(LDS_FPUL, 1), n1(FCNVSD, 6)], PR, &[]);
        cpu.r[1] = 1.25f32.to_bits();
        go(&mut cpu, &mut bus, 2);
        assert_eq!((cpu.fr[0][6], cpu.fr[0][7]), hi_lo(1.25));

        // DR6 (2.5) -> FPUL.
        let (mut cpu, mut bus) = fpu(&[n1(FCNVDS, 6)], PR, &[]);
        cpu.set_dr(6, 2.5);
        go(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.fpul, 2.5f32.to_bits());
    }

    #[test]
    fn fipr_dot_product_into_last_element() {
        let vals = [1.0f32, 2.0, 3.0, 4.0, 1.0, 1.0, 1.0, 1.0];
        let init: Vec<(usize, u32)> = vals.iter().enumerate().map(|(i, v)| (i, v.to_bits())).collect();
        // FIPR FV0, FV4 (vn = 1, vm = 0): FR7 = (1+2+3+4) * 1.
        let cpu = exec(&[FIPR | (1 << 10)], 0, &init);
        assert_eq!(cpu.fr[0][7], 10.0f32.to_bits());
        assert_eq!(cpu.fr[0][3], 4.0f32.to_bits(), "FV0 itself is untouched");
    }

    #[test]
    fn ftrv_identity_scale_and_element_order() {
        let vec = [1.0f32, 2.0, 3.0, 4.0];
        let v_init: Vec<(usize, u32)> = vec.iter().enumerate().map(|(i, x)| (4 + i, x.to_bits())).collect();

        // Identity XMTRX in XF (bank 1): FV4 unchanged.
        let (mut cpu, mut bus) = fpu(&[FTRV | (1 << 10)], 0, &v_init);
        for i in 0..4 {
            cpu.fr[1][5 * i] = 1.0f32.to_bits();
        }
        go(&mut cpu, &mut bus, 1);
        for (i, x) in vec.iter().enumerate() {
            assert_eq!(cpu.fr[0][4 + i], x.to_bits());
        }

        // Scale by 2.
        let (mut cpu, mut bus) = fpu(&[FTRV | (1 << 10)], 0, &v_init);
        for i in 0..4 {
            cpu.fr[1][5 * i] = 2.0f32.to_bits();
        }
        go(&mut cpu, &mut bus, 1);
        for (i, x) in vec.iter().enumerate() {
            assert_eq!(cpu.fr[0][4 + i], (2.0 * x).to_bits());
        }

        // Element (row 0, column 1) is XF[4]: result[0] = XF[4] * FV[1] = 5 * 1.
        let (mut cpu, mut bus) = fpu(&[FTRV | (1 << 10)], 0, &[(5, 1.0f32.to_bits())]);
        cpu.fr[1][4] = 5.0f32.to_bits();
        go(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.fr[0][4], 5.0f32.to_bits());
        assert_eq!(cpu.fr[0][5], 0);
        assert_eq!(cpu.fr[0][6], 0);
        assert_eq!(cpu.fr[0][7], 0);
    }

    #[test]
    fn frchg_swaps_the_visible_bank() {
        let (mut cpu, mut bus) = fpu(&[FRCHG, FRCHG], 0, &[(0, 1.0f32.to_bits())]);
        cpu.fr[1][0] = 2.0f32.to_bits();
        go(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.fbank(), 1);
        assert_eq!(cpu.fr[1][0], 2.0f32.to_bits());
        assert_eq!(cpu.fr[1][0], 2.0f32.to_bits());
        go(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.fbank(), 0);
        assert_eq!(cpu.fr[0][0], 1.0f32.to_bits());
    }

    #[test]
    fn fschg_then_fmov_pair_pop_and_store() {
        let code = [FSCHG, nm(FMOV_POP, 2, 1), nm(FMOV_STORE, 3, 2), nm(FMOV_PUSH, 4, 2)];
        let (mut cpu, mut bus) = fpu(&code, 0, &[]);
        bus.poke32(0x1000, 0x4000_0000);
        bus.poke32(0x1004, 0x3F80_0000);
        cpu.r[1] = 0x8000_1000;
        cpu.r[3] = 0x8000_2000;
        cpu.r[4] = 0x8000_3008;

        go(&mut cpu, &mut bus, 1);
        assert_ne!(cpu.fpscr & SZ, 0);
        go(&mut cpu, &mut bus, 1); // FMOV @R1+,DR2
        assert_eq!((cpu.fr[0][2], cpu.fr[0][3]), (0x4000_0000, 0x3F80_0000));
        assert_eq!(cpu.r[1], 0x8000_1008);
        go(&mut cpu, &mut bus, 1); // FMOV DR2,@R3
        assert_eq!((bus.peek32(0x2000), bus.peek32(0x2004)), (0x4000_0000, 0x3F80_0000));
        go(&mut cpu, &mut bus, 1); // FMOV DR2,@-R4
        assert_eq!((bus.peek32(0x3000), bus.peek32(0x3004)), (0x4000_0000, 0x3F80_0000));
        assert_eq!(cpu.r[4], 0x8000_3000);
    }

    #[test]
    fn xd_registers_selected_by_odd_numbers() {
        let code = [nm(FMOV_LOAD, 3, 1), nm(FMOV, 2, 3), nm(FMOV, 5, 2)];
        let (mut cpu, mut bus) = fpu(&code, SZ, &[]);
        bus.poke32(0x1000, 0xAAAA_0001);
        bus.poke32(0x1004, 0xBBBB_0002);
        cpu.r[1] = 0x8000_1000;
        go(&mut cpu, &mut bus, 3);
        // FMOV @R1,XD2 loads the non-visible bank (XF2/XF3).
        assert_eq!((cpu.fr[1][2], cpu.fr[1][3]), (0xAAAA_0001, 0xBBBB_0002));
        // FMOV XD2,DR2 copies it into the visible bank.
        assert_eq!((cpu.fr[0][2], cpu.fr[0][3]), (0xAAAA_0001, 0xBBBB_0002));
        // FMOV DR2,XD4 copies the visible pair into XF4/XF5.
        assert_eq!((cpu.fr[1][4], cpu.fr[1][5]), (0xAAAA_0001, 0xBBBB_0002));
    }

    #[test]
    fn fmov_indexed_r0_forms() {
        let (mut cpu, mut bus) = fpu(&[nm(FMOV_R0_LOAD, 1, 2), nm(FMOV_R0_STORE, 2, 1)], 0, &[]);
        bus.poke32(0x1010, 3.25f32.to_bits());
        cpu.r[0] = 0x8000_1000;
        cpu.r[2] = 0x10;
        go(&mut cpu, &mut bus, 1); // FMOV.S @(R0,R2),FR1
        assert_eq!(cpu.fr[0][1], 3.25f32.to_bits());
        cpu.r[2] = 0x20;
        go(&mut cpu, &mut bus, 1); // FMOV.S FR1,@(R0,R2)
        assert_eq!(bus.peek32(0x1020), 3.25f32.to_bits());
    }

    #[test]
    fn lds_sts_fpul_fpscr_and_long_forms() {
        let code = [
            n1(LDS_FPUL, 1),
            n1(STS_FPUL, 2),
            n1(LDS_FPSCR, 3),
            n1(STS_FPSCR, 4),
            n1(LDS_L_FPUL, 5),
            n1(STS_L_FPUL, 6),
            n1(LDS_L_FPSCR, 7),
            n1(STS_L_FPSCR, 8),
        ];
        let (mut cpu, mut bus) = fpu(&code, 0, &[]);
        bus.poke32(0x1000, 0xABCD);
        bus.poke32(0x1100, 0xFFFF_FFFF);
        cpu.r[1] = 0x1234;
        cpu.r[3] = 0xFFFF_FFFF;
        cpu.r[5] = 0x8000_1000;
        cpu.r[6] = 0x8000_2004;
        cpu.r[7] = 0x8000_1100;
        cpu.r[8] = 0x8000_2100;
        go(&mut cpu, &mut bus, 8);
        assert_eq!(cpu.r[2], 0x1234);
        assert_eq!(cpu.r[4], fpscr::VALID, "FPSCR keeps only the valid bits");
        assert_eq!(cpu.r[5], 0x8000_1004);
        assert_eq!(cpu.r[6], 0x8000_2000);
        assert_eq!(bus.peek32(0x2000), 0xABCD);
        assert_eq!(cpu.r[7], 0x8000_1104);
        assert_eq!(cpu.fpscr, fpscr::VALID);
        assert_eq!(cpu.r[8], 0x8000_20FC);
        assert_eq!(bus.peek32(0x20FC), fpscr::VALID);
    }

    #[test]
    fn dn_flushes_denormals_to_signed_zero() {
        // DN=0: a denormal sum is kept.
        let cpu = exec(&[nm(FADD, 1, 2)], 0, &[(1, 1), (2, 0)]);
        assert_eq!(cpu.fr[0][1], 1);
        // DN=1: a denormal input reads as -0 and the sum keeps the sign.
        let cpu = exec(&[nm(FADD, 1, 2)], DN, &[(1, 0x8000_0001), (2, 0x8000_0000)]);
        assert_eq!(cpu.fr[0][1], 0x8000_0000);
        // DN=1: a denormal result (2^-127) is flushed; DN=0 keeps it.
        let half = 0.5f32.to_bits();
        let cpu = exec(&[nm(FMUL, 1, 2)], 0, &[(1, 0x0080_0000), (2, half)]);
        assert_eq!(cpu.fr[0][1], 0x0040_0000);
        let cpu = exec(&[nm(FMUL, 1, 2)], DN, &[(1, 0x0080_0000), (2, half)]);
        assert_eq!(cpu.fr[0][1], 0);
        let cpu = exec(&[nm(FMUL, 1, 2)], DN, &[(1, 0x8080_0000), (2, half)]);
        assert_eq!(cpu.fr[0][1], SIGN);
    }

    #[test]
    fn fldi_flds_fsts() {
        let code = [n1(FLDI0, 3), n1(FLDI1, 4), n1(FLDS, 4), n1(FSTS, 6)];
        let cpu = exec(&code, 0, &[(3, 0xFFFF_FFFF)]);
        assert_eq!(cpu.fr[0][3], 0);
        assert_eq!(cpu.fr[0][4], 1.0f32.to_bits());
        assert_eq!(cpu.fpul, 1.0f32.to_bits());
        assert_eq!(cpu.fr[0][6], 1.0f32.to_bits());
    }
}
