//! Integer executor: data transfer, arithmetic, logic and shift instructions (`Group::Int`).
//!
//! Memory is touched only through `Cpu::read*` / `Cpu::write*`, so alignment checks, P4
//! interception and address translation apply. All arithmetic wraps. Flags live in `self.sr`.

use crate::Bus;
use crate::cpu::{Cpu, ExResult, Flow, sr};
use crate::decode::{self, Op};

/// Lower bound of the 48-bit MAC range used when SR.S = 1.
const MAC48_MIN: i64 = -(1 << 47);
/// Upper bound of the 48-bit MAC range used when SR.S = 1.
const MAC48_MAX: i64 = (1 << 47) - 1;

/// Sign-extend a byte to 32 bits.
const fn sext8(v: u8) -> u32 {
    v as i8 as i32 as u32
}

/// Sign-extend a 16-bit word to 32 bits.
const fn sext16(v: u16) -> u32 {
    v as i16 as i32 as u32
}

/// SHAD: arithmetic shift of `v` by `s` (positive = left, negative = right, -32 = sign fill).
const fn shad(v: u32, s: i32) -> u32 {
    let k = s & 31;
    if s >= 0 {
        v << k as u32
    } else if k == 0 {
        ((v as i32) >> 31) as u32
    } else {
        ((v as i32) >> (32 - k) as u32) as u32
    }
}

/// SHLD: logical shift of `v` by `s` (positive = left, negative = right, -32 = zero).
const fn shld(v: u32, s: i32) -> u32 {
    let k = s & 31;
    if s >= 0 {
        v << k as u32
    } else if k == 0 {
        0
    } else {
        v >> (32 - k) as u32
    }
}

impl Cpu {
    /// Execute one `Group::Int` instruction. Always `Flow::Next` unless a memory access fails.
    #[allow(clippy::too_many_lines)] // flat opcode dispatch; the arms are the table
    pub(crate) fn exec_int<B: Bus>(&mut self, bus: &mut B, op: Op, raw: u16) -> ExResult<Flow> {
        match op {
            Op::MovRR
            | Op::MovI
            | Op::Mova
            | Op::MovWPc
            | Op::MovLPc
            | Op::MovBStore
            | Op::MovWStore
            | Op::MovLStore
            | Op::MovBLoad
            | Op::MovWLoad
            | Op::MovLLoad
            | Op::MovBPush
            | Op::MovWPush
            | Op::MovLPush
            | Op::MovBPop
            | Op::MovWPop
            | Op::MovLPop
            | Op::MovBStoreDisp
            | Op::MovWStoreDisp
            | Op::MovLStoreDisp
            | Op::MovBLoadDisp
            | Op::MovWLoadDisp
            | Op::MovLLoadDisp
            | Op::MovBStoreR0
            | Op::MovWStoreR0
            | Op::MovLStoreR0
            | Op::MovBLoadR0
            | Op::MovWLoadR0
            | Op::MovLLoadR0
            | Op::MovBStoreGbr
            | Op::MovWStoreGbr
            | Op::MovLStoreGbr
            | Op::MovBLoadGbr
            | Op::MovWLoadGbr
            | Op::MovLLoadGbr
            | Op::Movt
            | Op::SwapB
            | Op::SwapW
            | Op::Xtrct
            | Op::Movca => self.int_transfer(bus, op, raw)?,
            Op::Add
            | Op::AddI
            | Op::Addc
            | Op::Addv
            | Op::Sub
            | Op::Subc
            | Op::Subv
            | Op::Neg
            | Op::Negc
            | Op::CmpEqI
            | Op::CmpEq
            | Op::CmpHs
            | Op::CmpGe
            | Op::CmpHi
            | Op::CmpGt
            | Op::CmpPz
            | Op::CmpPl
            | Op::CmpStr
            | Op::Div1
            | Op::Div0s
            | Op::Div0u
            | Op::Dmuls
            | Op::Dmulu
            | Op::Dt
            | Op::ExtsB
            | Op::ExtsW
            | Op::ExtuB
            | Op::ExtuW
            | Op::MacL
            | Op::MacW
            | Op::MulL
            | Op::MulsW
            | Op::MuluW => self.int_arith(bus, op, raw)?,
            Op::And
            | Op::AndI
            | Op::AndB
            | Op::Not
            | Op::Or
            | Op::OrI
            | Op::OrB
            | Op::Tas
            | Op::Tst
            | Op::TstI
            | Op::TstB
            | Op::Xor
            | Op::XorI
            | Op::XorB => self.int_logic(bus, op, raw)?,
            Op::Rotl
            | Op::Rotr
            | Op::Rotcl
            | Op::Rotcr
            | Op::Shad
            | Op::Shal
            | Op::Shar
            | Op::Shld
            | Op::Shll
            | Op::Shll2
            | Op::Shll8
            | Op::Shll16
            | Op::Shlr
            | Op::Shlr2
            | Op::Shlr8
            | Op::Shlr16 => self.int_shift(op, raw),
            _ => unreachable!("not an Int op: {op:?}"),
        }
        Ok(Flow::Next)
    }

    /// Data transfer: moves, push/pop, displacement / indexed / GBR forms, swap, extract.
    #[allow(clippy::too_many_lines)] // flat opcode dispatch; the arms are the table
    fn int_transfer<B: Bus>(&mut self, bus: &mut B, op: Op, raw: u16) -> ExResult<()> {
        let n = decode::n(raw);
        let m = decode::m(raw);
        let imm = decode::u8imm(raw);
        match op {
            Op::MovRR => self.r[n] = self.r[m],
            Op::MovI => self.r[n] = decode::s8imm(raw),
            Op::Mova => self.r[0] = self.pc_rel_long(imm),
            Op::MovWPc => {
                let addr = self.cur_pc.wrapping_add(4 + imm * 2);
                let v = self.read16(bus, addr)?;
                self.r[n] = sext16(v);
            }
            Op::MovLPc => {
                let v = self.read32(bus, self.pc_rel_long(imm))?;
                self.r[n] = v;
            }
            Op::MovBStore => self.write8(bus, self.r[n], self.r[m] as u8)?,
            Op::MovWStore => self.write16(bus, self.r[n], self.r[m] as u16)?,
            Op::MovLStore => self.write32(bus, self.r[n], self.r[m])?,
            Op::MovBLoad => {
                let v = self.read8(bus, self.r[m])?;
                self.r[n] = sext8(v);
            }
            Op::MovWLoad => {
                let v = self.read16(bus, self.r[m])?;
                self.r[n] = sext16(v);
            }
            Op::MovLLoad => {
                let v = self.read32(bus, self.r[m])?;
                self.r[n] = v;
            }
            Op::MovBPush => {
                let value = self.r[m] as u8;
                let addr = self.r[n].wrapping_sub(1);
                self.write8(bus, addr, value)?;
                self.r[n] = addr;
            }
            Op::MovWPush => {
                let value = self.r[m] as u16;
                let addr = self.r[n].wrapping_sub(2);
                self.write16(bus, addr, value)?;
                self.r[n] = addr;
            }
            Op::MovLPush => {
                let value = self.r[m];
                let addr = self.r[n].wrapping_sub(4);
                self.write32(bus, addr, value)?;
                self.r[n] = addr;
            }
            Op::MovBPop => {
                let v = sext8(self.read8(bus, self.r[m])?);
                self.post_inc(n, m, 1);
                self.r[n] = v;
            }
            Op::MovWPop => {
                let v = sext16(self.read16(bus, self.r[m])?);
                self.post_inc(n, m, 2);
                self.r[n] = v;
            }
            Op::MovLPop => {
                let v = self.read32(bus, self.r[m])?;
                self.post_inc(n, m, 4);
                self.r[n] = v;
            }
            Op::MovBStoreDisp => {
                let addr = self.r[m].wrapping_add(decode::d4(raw));
                self.write8(bus, addr, self.r[0] as u8)?;
            }
            Op::MovWStoreDisp => {
                let addr = self.r[m].wrapping_add(decode::d4(raw) * 2);
                self.write16(bus, addr, self.r[0] as u16)?;
            }
            Op::MovLStoreDisp => {
                let addr = self.r[n].wrapping_add(decode::d4(raw) * 4);
                self.write32(bus, addr, self.r[m])?;
            }
            Op::MovBLoadDisp => {
                let v = self.read8(bus, self.r[m].wrapping_add(decode::d4(raw)))?;
                self.r[0] = sext8(v);
            }
            Op::MovWLoadDisp => {
                let v = self.read16(bus, self.r[m].wrapping_add(decode::d4(raw) * 2))?;
                self.r[0] = sext16(v);
            }
            Op::MovLLoadDisp => {
                let v = self.read32(bus, self.r[m].wrapping_add(decode::d4(raw) * 4))?;
                self.r[n] = v;
            }
            Op::MovBStoreR0 => {
                let addr = self.r[0].wrapping_add(self.r[n]);
                self.write8(bus, addr, self.r[m] as u8)?;
            }
            Op::MovWStoreR0 => {
                let addr = self.r[0].wrapping_add(self.r[n]);
                self.write16(bus, addr, self.r[m] as u16)?;
            }
            Op::MovLStoreR0 => {
                let addr = self.r[0].wrapping_add(self.r[n]);
                self.write32(bus, addr, self.r[m])?;
            }
            Op::MovBLoadR0 => {
                let v = self.read8(bus, self.r[0].wrapping_add(self.r[m]))?;
                self.r[n] = sext8(v);
            }
            Op::MovWLoadR0 => {
                let v = self.read16(bus, self.r[0].wrapping_add(self.r[m]))?;
                self.r[n] = sext16(v);
            }
            Op::MovLLoadR0 => {
                let v = self.read32(bus, self.r[0].wrapping_add(self.r[m]))?;
                self.r[n] = v;
            }
            Op::MovBStoreGbr => self.write8(bus, self.gbr.wrapping_add(imm), self.r[0] as u8)?,
            Op::MovWStoreGbr => {
                self.write16(bus, self.gbr.wrapping_add(imm * 2), self.r[0] as u16)?;
            }
            Op::MovLStoreGbr => self.write32(bus, self.gbr.wrapping_add(imm * 4), self.r[0])?,
            Op::MovBLoadGbr => {
                let v = self.read8(bus, self.gbr.wrapping_add(imm))?;
                self.r[0] = sext8(v);
            }
            Op::MovWLoadGbr => {
                let v = self.read16(bus, self.gbr.wrapping_add(imm * 2))?;
                self.r[0] = sext16(v);
            }
            Op::MovLLoadGbr => {
                let v = self.read32(bus, self.gbr.wrapping_add(imm * 4))?;
                self.r[0] = v;
            }
            Op::Movt => self.r[n] = u32::from(self.t()),
            Op::SwapB => {
                let v = self.r[m];
                self.r[n] = (v & 0xFFFF_0000) | ((v & 0xFF) << 8) | ((v >> 8) & 0xFF);
            }
            Op::SwapW => self.r[n] = self.r[m].rotate_left(16),
            Op::Xtrct => self.r[n] = (self.r[m] << 16) | (self.r[n] >> 16),
            Op::Movca => self.write32(bus, self.r[n], self.r[0])?,
            _ => unreachable!("not a transfer op: {op:?}"),
        }
        Ok(())
    }

    /// Arithmetic, comparisons, division steps, multiplies and MAC.
    fn int_arith<B: Bus>(&mut self, bus: &mut B, op: Op, raw: u16) -> ExResult<()> {
        let n = decode::n(raw);
        let m = decode::m(raw);
        match op {
            Op::Add => self.r[n] = self.r[n].wrapping_add(self.r[m]),
            Op::AddI => self.r[n] = self.r[n].wrapping_add(decode::s8imm(raw)),
            Op::Addc => {
                let sum = self.r[n].wrapping_add(self.r[m]);
                let old = self.r[n];
                self.r[n] = sum.wrapping_add(u32::from(self.t()));
                self.set_t(old > sum || sum > self.r[n]);
            }
            Op::Addv => {
                let (res, ov) = (self.r[n] as i32).overflowing_add(self.r[m] as i32);
                self.r[n] = res as u32;
                self.set_t(ov);
            }
            Op::Sub => self.r[n] = self.r[n].wrapping_sub(self.r[m]),
            Op::Subc => {
                let diff = self.r[n].wrapping_sub(self.r[m]);
                let old = self.r[n];
                self.r[n] = diff.wrapping_sub(u32::from(self.t()));
                self.set_t(old < diff || diff < self.r[n]);
            }
            Op::Subv => {
                let (res, ov) = (self.r[n] as i32).overflowing_sub(self.r[m] as i32);
                self.r[n] = res as u32;
                self.set_t(ov);
            }
            Op::Neg => self.r[n] = 0u32.wrapping_sub(self.r[m]),
            Op::Negc => {
                let tmp = 0u32.wrapping_sub(self.r[m]);
                self.r[n] = tmp.wrapping_sub(u32::from(self.t()));
                self.set_t(tmp != 0 || tmp < self.r[n]);
            }
            Op::CmpEqI => self.set_t(self.r[0] == decode::s8imm(raw)),
            Op::CmpEq => self.set_t(self.r[n] == self.r[m]),
            Op::CmpHs => self.set_t(self.r[n] >= self.r[m]),
            Op::CmpGe => self.set_t(self.r[n] as i32 >= self.r[m] as i32),
            Op::CmpHi => self.set_t(self.r[n] > self.r[m]),
            Op::CmpGt => self.set_t(self.r[n] as i32 > self.r[m] as i32),
            Op::CmpPz => self.set_t(self.r[n] as i32 >= 0),
            Op::CmpPl => self.set_t(self.r[n] as i32 > 0),
            Op::CmpStr => {
                let x = self.r[n] ^ self.r[m];
                self.set_t(x.to_le_bytes().contains(&0));
            }
            Op::Div1 => self.div1(n, m),
            Op::Div0u => self.sr &= !(sr::M | sr::Q | sr::T),
            Op::Div0s => {
                let q = self.r[n] & 0x8000_0000 != 0;
                let mm = self.r[m] & 0x8000_0000 != 0;
                self.set_flag(sr::Q, q);
                self.set_flag(sr::M, mm);
                self.set_t(q != mm);
            }
            Op::Dmuls => {
                let p = i64::from(self.r[n] as i32) * i64::from(self.r[m] as i32);
                self.set_mac64(p);
            }
            Op::Dmulu => {
                let p = u64::from(self.r[n]) * u64::from(self.r[m]);
                self.set_mac64(p as i64);
            }
            Op::Dt => {
                self.r[n] = self.r[n].wrapping_sub(1);
                self.set_t(self.r[n] == 0);
            }
            Op::ExtsB => self.r[n] = sext8(self.r[m] as u8),
            Op::ExtsW => self.r[n] = sext16(self.r[m] as u16),
            Op::ExtuB => self.r[n] = u32::from(self.r[m] as u8),
            Op::ExtuW => self.r[n] = u32::from(self.r[m] as u16),
            Op::MacL => self.mac_l(bus, n, m)?,
            Op::MacW => self.mac_w(bus, n, m)?,
            Op::MulL => self.macl = self.r[n].wrapping_mul(self.r[m]),
            Op::MulsW => {
                self.macl = (i32::from(self.r[n] as i16) * i32::from(self.r[m] as i16)) as u32;
            }
            Op::MuluW => {
                self.macl = u32::from(self.r[n] as u16) * u32::from(self.r[m] as u16);
            }
            _ => unreachable!("not an arithmetic op: {op:?}"),
        }
        Ok(())
    }

    /// Logic operations, TAS, and the byte read-modify-write forms addressed by `@(R0,GBR)`.
    fn int_logic<B: Bus>(&mut self, bus: &mut B, op: Op, raw: u16) -> ExResult<()> {
        let n = decode::n(raw);
        let m = decode::m(raw);
        let imm = decode::u8imm(raw);
        match op {
            Op::And => self.r[n] &= self.r[m],
            Op::Or => self.r[n] |= self.r[m],
            Op::Xor => self.r[n] ^= self.r[m],
            Op::Not => self.r[n] = !self.r[m],
            Op::AndI => self.r[0] &= imm,
            Op::OrI => self.r[0] |= imm,
            Op::XorI => self.r[0] ^= imm,
            Op::Tst => self.set_t(self.r[n] & self.r[m] == 0),
            Op::TstI => self.set_t(self.r[0] & imm == 0),
            Op::AndB | Op::OrB | Op::XorB | Op::TstB => {
                let addr = self.gbr.wrapping_add(self.r[0]);
                let v = self.read8(bus, addr)?;
                let imm8 = imm as u8;
                match op {
                    Op::AndB => self.write8(bus, addr, v & imm8)?,
                    Op::OrB => self.write8(bus, addr, v | imm8)?,
                    Op::XorB => self.write8(bus, addr, v ^ imm8)?,
                    _ => self.set_t(v & imm8 == 0),
                }
            }
            Op::Tas => {
                let addr = self.r[n];
                let v = self.read8(bus, addr)?;
                self.set_t(v == 0);
                self.write8(bus, addr, v | 0x80)?;
            }
            _ => unreachable!("not a logic op: {op:?}"),
        }
        Ok(())
    }

    /// Shifts and rotates.
    fn int_shift(&mut self, op: Op, raw: u16) {
        let n = decode::n(raw);
        let m = decode::m(raw);
        let v = self.r[n];
        match op {
            Op::Shll | Op::Shal => {
                self.set_t(v & 0x8000_0000 != 0);
                self.r[n] = v << 1;
            }
            Op::Shlr => {
                self.set_t(v & 1 != 0);
                self.r[n] = v >> 1;
            }
            Op::Shar => {
                self.set_t(v & 1 != 0);
                self.r[n] = ((v as i32) >> 1) as u32;
            }
            Op::Shll2 => self.r[n] = v << 2,
            Op::Shll8 => self.r[n] = v << 8,
            Op::Shll16 => self.r[n] = v << 16,
            Op::Shlr2 => self.r[n] = v >> 2,
            Op::Shlr8 => self.r[n] = v >> 8,
            Op::Shlr16 => self.r[n] = v >> 16,
            Op::Rotl => {
                self.set_t(v & 0x8000_0000 != 0);
                self.r[n] = v.rotate_left(1);
            }
            Op::Rotr => {
                self.set_t(v & 1 != 0);
                self.r[n] = v.rotate_right(1);
            }
            Op::Rotcl => {
                let t = self.t();
                self.set_t(v & 0x8000_0000 != 0);
                self.r[n] = (v << 1) | u32::from(t);
            }
            Op::Rotcr => {
                let t = self.t();
                self.set_t(v & 1 != 0);
                self.r[n] = (v >> 1) | (u32::from(t) << 31);
            }
            Op::Shad => self.r[n] = shad(v, self.r[m] as i32),
            Op::Shld => self.r[n] = shld(v, self.r[m] as i32),
            _ => unreachable!("not a shift op: {op:?}"),
        }
    }

    /// Register-indirect base for a longword PC-relative access: `(PC & !3) + 4 + imm * 4`.
    fn pc_rel_long(&self, imm: u32) -> u32 {
        (self.cur_pc & !3).wrapping_add(4 + imm * 4)
    }

    /// Post-increment Rm after a load of `@Rm+`. Skipped when Rn == Rm so the loaded value wins.
    fn post_inc(&mut self, n: usize, m: usize, size: u32) {
        if n != m {
            self.r[m] = self.r[m].wrapping_add(size);
        }
    }

    /// Set or clear the given SR flag bit.
    fn set_flag(&mut self, mask: u32, on: bool) {
        if on {
            self.sr |= mask;
        } else {
            self.sr &= !mask;
        }
    }

    /// The 64-bit MAC accumulator, MACH in the high half.
    fn mac64(&self) -> i64 {
        ((u64::from(self.mach) << 32) | u64::from(self.macl)) as i64
    }

    /// Store a 64-bit value into MACH:MACL.
    fn set_mac64(&mut self, v: i64) {
        let u = v as u64;
        self.mach = (u >> 32) as u32;
        self.macl = u as u32;
    }

    /// MAC.L @Rm+,@Rn+: 64-bit multiply-accumulate, saturated to 48 bits when SR.S = 1.
    /// `dst` is Rn (first operand), `src` is Rm (second operand).
    fn mac_l<B: Bus>(&mut self, bus: &mut B, dst: usize, src: usize) -> ExResult<()> {
        let addr_a = self.r[dst];
        let lhs = i64::from(self.read32(bus, addr_a)? as i32);
        let addr_b = if dst == src { addr_a.wrapping_add(4) } else { self.r[src] };
        let rhs = i64::from(self.read32(bus, addr_b)? as i32);
        self.r[dst] = addr_a.wrapping_add(4);
        self.r[src] = addr_b.wrapping_add(4);
        let mut mac = self.mac64().wrapping_add(lhs * rhs);
        if self.sr & sr::S != 0 {
            mac = mac.clamp(MAC48_MIN, MAC48_MAX);
        }
        self.set_mac64(mac);
        Ok(())
    }

    /// MAC.W @Rm+,@Rn+: 16-bit product. With SR.S = 1 the 32-bit MACL saturates instead.
    /// `dst` is Rn (first operand), `src` is Rm (second operand).
    fn mac_w<B: Bus>(&mut self, bus: &mut B, dst: usize, src: usize) -> ExResult<()> {
        let addr_a = self.r[dst];
        let lhs = i64::from(self.read16(bus, addr_a)? as i16);
        let addr_b = if dst == src { addr_a.wrapping_add(2) } else { self.r[src] };
        let rhs = i64::from(self.read16(bus, addr_b)? as i16);
        self.r[dst] = addr_a.wrapping_add(2);
        self.r[src] = addr_b.wrapping_add(2);
        let product = lhs * rhs;
        if self.sr & sr::S == 0 {
            let mac = self.mac64().wrapping_add(product);
            self.set_mac64(mac);
        } else {
            let sum = i64::from(self.macl as i32) + product;
            if sum > i64::from(i32::MAX) {
                self.macl = 0x7FFF_FFFF;
                self.mach |= 1;
            } else if sum < i64::from(i32::MIN) {
                self.macl = 0x8000_0000;
                self.mach |= 1;
            } else {
                self.macl = sum as u32;
            }
        }
        Ok(())
    }

    /// DIV1 Rm,Rn: one non-restoring division step. Q, M and T are SR bits.
    fn div1(&mut self, n: usize, m: usize) {
        let old_q = self.sr & sr::Q != 0;
        let m_flag = self.sr & sr::M != 0;
        let tmp2 = self.r[m];
        let mut q = self.r[n] & 0x8000_0000 != 0;
        let tmp0 = (self.r[n] << 1) | u32::from(self.t());
        // (old Q, M) == (0,0) or (1,1) subtracts, otherwise adds.
        let sub = old_q == m_flag;
        let rn = if sub {
            tmp0.wrapping_sub(tmp2)
        } else {
            tmp0.wrapping_add(tmp2)
        };
        let tmp1 = if sub { rn > tmp0 } else { rn < tmp0 };
        q = tmp1 ^ q ^ m_flag;
        self.r[n] = rn;
        self.set_flag(sr::Q, q);
        self.set_t(q == m_flag);
    }
}

#[cfg(test)]
mod tests {
    use crate::Bus;
    use crate::cpu::{Cpu, sr};
    use crate::testutil::{TestBus, setup};

    /// Opcode layout `base | n << 8 | m << 4`; the caller ORs in the low nibble.
    const fn nm(base: u16, n: u16, m: u16) -> u16 {
        base | (n << 8) | (m << 4)
    }

    /// Step `count` instructions.
    fn run(cpu: &mut Cpu, bus: &mut TestBus, count: usize) {
        for _ in 0..count {
            cpu.step(bus);
        }
    }

    /// Execute one instruction with R1 = `a`, R2 = `b`, T = `t`; returns (R1, T).
    fn exec_ab(op: u16, a: u32, b: u32, t: bool) -> (u32, bool) {
        let (mut cpu, mut bus) = setup(&[op]);
        cpu.r[1] = a;
        cpu.r[2] = b;
        cpu.set_t(t);
        cpu.step(&mut bus);
        (cpu.r[1], cpu.t())
    }

    /// xorshift64 generator so the random-input tests are deterministic.
    struct Rng(u64);

    impl Rng {
        fn next_u32(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 16) as u32
        }
    }

    /// Unsigned 32/32 division with DIV0U and 32 DIV1 steps. Returns (quotient, remainder).
    /// The partial remainder is non-restoring: if the final Q is set it is negative and the
    /// divisor is added back.
    fn divide_u32(dividend: u32, divisor: u32) -> (u32, u32) {
        let mut code = vec![0x0019]; // div0u
        for _ in 0..32 {
            code.push(0x4124); // rotcl R1
            code.push(0x3024); // div1 R2,R0
        }
        code.push(0x4124); // rotcl R1
        let (mut cpu, mut bus) = setup(&code);
        cpu.r[0] = 0;
        cpu.r[1] = dividend;
        cpu.r[2] = divisor;
        run(&mut cpu, &mut bus, code.len());
        let rem = if cpu.sr & sr::Q != 0 {
            cpu.r[0].wrapping_add(divisor)
        } else {
            cpu.r[0]
        };
        (cpu.r[1], rem)
    }

    /// MAC.W @R2+,@R1+ with memory operands `lhs` at 0x2000 and `rhs` at 0x2100.
    /// Returns (MACH, MACL) after the step.
    fn mac_w(lhs: u16, rhs: u16, hi: u32, lo: u32, s: bool) -> (u32, u32) {
        let (mut cpu, mut bus) = setup(&[nm(0x4000, 1, 2) | 0xF]);
        bus.write16(0x2000, lhs);
        bus.write16(0x2100, rhs);
        cpu.r[1] = 0x8000_2000;
        cpu.r[2] = 0x8000_2100;
        cpu.mach = hi;
        cpu.macl = lo;
        if s {
            cpu.sr |= sr::S;
        }
        cpu.step(&mut bus);
        (cpu.mach, cpu.macl)
    }

    #[test]
    fn zero_halfword_is_a_nop_that_advances_pc_by_two() {
        // The OS runs 0x0000 as code; trapping on it would halt the machine in its fatal loop.
        let (mut cpu, mut bus) = setup(&[0x0000]);
        let mut expected = cpu.clone();
        run(&mut cpu, &mut bus, 1);
        // Only PC and the step bookkeeping move; every architectural register is untouched.
        expected.pc += 2;
        expected.cur_pc = cpu.cur_pc;
        expected.retired = cpu.retired;
        assert_eq!(format!("{cpu:?}"), format!("{expected:?}"));
    }

    #[test]
    fn mov_immediate_register_and_movt() {
        let (mut cpu, mut bus) = setup(&[0xE3FE, nm(0x6000, 4, 3) | 3, 0x0529]);
        cpu.set_t(true);
        run(&mut cpu, &mut bus, 3);
        assert_eq!(cpu.r[3], 0xFFFF_FFFE); // mov #-2,R3
        assert_eq!(cpu.r[4], 0xFFFF_FFFE); // mov R3,R4
        assert_eq!(cpu.r[5], 1); // movt R5
    }

    #[test]
    fn pc_relative_loads_and_mova() {
        // mov.w @(2,PC),R1 at PC=0xA000_0000: address PC+4+2 = 0xA000_0006 (word index 3).
        let (mut cpu, mut bus) = setup(&[0x9101, 0x0000, 0x0000, 0x8001]);
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[1], 0xFFFF_8001);

        // mov.l @(2*4,PC),R2 at PC=0xA000_0002: (PC & !3)+4+8 = 0xA000_000C.
        let (mut cpu, mut bus) = setup(&[0x0000, 0xD202]);
        bus.poke32(0x0C, 0xDEAD_BEEF);
        cpu.pc = 0xA000_0002;
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[2], 0xDEAD_BEEF);

        // mova @(3*4,PC),R0 at PC=0xA000_0000: 0 + 4 + 12 = 0xA000_0010.
        let (mut cpu, mut bus) = setup(&[0xC703]);
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[0], 0xA000_0010);

        // mova at PC=0xA000_0002 aligns the base down: (0xA000_0000)+4+0.
        let (mut cpu, mut bus) = setup(&[0x0000, 0xC700]);
        cpu.pc = 0xA000_0002;
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[0], 0xA000_0004);
    }

    #[test]
    fn push_pop_longword_and_same_register() {
        // mov.l R1,@-R15 ; mov.l @R15+,R2 ; mov.l R3,@-R3 ; mov.l @R3+,R3
        let code = [
            nm(0x2000, 15, 1) | 6,
            nm(0x6000, 2, 15) | 6,
            nm(0x2000, 3, 3) | 6,
            nm(0x6000, 3, 3) | 6,
        ];
        let (mut cpu, mut bus) = setup(&code);
        cpu.r[1] = 0x1122_3344;
        cpu.r[3] = 0x8000_2000;

        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[15], 0x8000_EFFC);
        assert_eq!(bus.peek32(0x0000_EFFC), 0x1122_3344);

        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[2], 0x1122_3344);
        assert_eq!(cpu.r[15], 0x8000_F000);

        // Pre-decrement with n == m stores the old value of Rm.
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[3], 0x8000_1FFC);
        assert_eq!(bus.peek32(0x1FFC), 0x8000_2000);

        // Post-increment with n == m: the loaded value wins, no increment.
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[3], 0x8000_2000);
    }

    #[test]
    fn push_pop_byte_and_word_sign_extend() {
        // mov.b R1,@-R15 ; mov.b @R15+,R2
        let (mut cpu, mut bus) = setup(&[nm(0x2000, 15, 1) | 4, nm(0x6000, 2, 15) | 4]);
        cpu.r[1] = 0x0000_0080;
        run(&mut cpu, &mut bus, 2);
        assert_eq!(cpu.r[2], 0xFFFF_FF80);
        assert_eq!(cpu.r[15], 0x8000_F000);

        // mov.w R1,@-R15 ; mov.w @R15+,R3
        let (mut cpu, mut bus) = setup(&[nm(0x2000, 15, 1) | 5, nm(0x6000, 3, 15) | 5]);
        cpu.r[1] = 0x0000_8001;
        run(&mut cpu, &mut bus, 2);
        assert_eq!(cpu.r[3], 0xFFFF_8001);
        assert_eq!(cpu.r[15], 0x8000_F000);
    }

    #[test]
    fn displacement_and_indexed_forms() {
        let code = [
            0x1452, // mov.l R5,@(2*4,R4)
            0x5762, // mov.l @(2*4,R6),R7
            0x8043, // mov.b R0,@(3,R4)
            0x8142, // mov.w R0,@(2*2,R4)
            0x8443, // mov.b @(3,R4),R0
            0x8543, // mov.w @(3*2,R4),R0
        ];
        let (mut cpu, mut bus) = setup(&code);
        bus.write16(0x1006, 0x8001);
        cpu.r[4] = 0x8000_1000;
        cpu.r[5] = 0xCAFE_BABE;
        cpu.r[6] = 0x8000_1000;
        cpu.r[0] = 0x0000_0080;
        run(&mut cpu, &mut bus, 1);
        assert_eq!(bus.peek32(0x1008), 0xCAFE_BABE);
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[7], 0xCAFE_BABE);
        run(&mut cpu, &mut bus, 1);
        assert_eq!(bus.mem[0x1003], 0x80);
        run(&mut cpu, &mut bus, 1);
        assert_eq!(bus.mem[0x1004], 0x80);
        assert_eq!(bus.mem[0x1005], 0x00);
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[0], 0xFFFF_FF80);
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[0], 0xFFFF_8001);

        // mov.l R1,@(R0,R2) then mov.l @(R0,R1),R3 with the base in R1.
        let (mut cpu, mut bus) = setup(&[0x0216]);
        cpu.r[0] = 0x10;
        cpu.r[1] = 0x1234_5678;
        cpu.r[2] = 0x8000_2000;
        run(&mut cpu, &mut bus, 1);
        assert_eq!(bus.peek32(0x2010), 0x1234_5678);

        let (mut cpu, mut bus) = setup(&[0x031E]);
        bus.poke32(0x2010, 0x1234_5678);
        cpu.r[0] = 0x10;
        cpu.r[1] = 0x8000_2000;
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[3], 0x1234_5678);
    }

    #[test]
    fn gbr_forms() {
        let code = [
            0xC005, // mov.b R0,@(5,GBR)
            0xC101, // mov.w R0,@(1*2,GBR)
            0xC202, // mov.l R0,@(2*4,GBR)
            0xC405, // mov.b @(5,GBR),R0   (sign-extends 0xAB)
            0xC501, // mov.w @(1*2,GBR),R0
            0xC602, // mov.l @(2*4,GBR),R0
        ];
        let (mut cpu, mut bus) = setup(&code);
        cpu.gbr = 0x8000_3000;
        cpu.r[0] = 0xAB;
        run(&mut cpu, &mut bus, 1);
        assert_eq!(bus.mem[0x3005], 0xAB);
        run(&mut cpu, &mut bus, 1);
        assert_eq!(bus.mem[0x3002], 0xAB);
        run(&mut cpu, &mut bus, 1);
        assert_eq!(bus.peek32(0x3008), 0xAB);
        cpu.r[0] = 0;
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[0], 0xFFFF_FFAB);
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[0], 0x0000_00AB);
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[0], 0x0000_00AB);
    }

    #[test]
    fn swap_and_xtrct() {
        let (mut cpu, mut bus) = setup(&[0x6218, 0x6219, 0x221D]);
        cpu.r[1] = 0x1122_3344;
        cpu.r[2] = 0xAABB_CCDD;
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[2], 0x1122_4433); // swap.b
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[2], 0x3344_1122); // swap.w
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[2], 0x3344_3344); // xtrct: (R1 << 16) | (R2 >> 16)
    }

    #[test]
    fn addc_carry_cases() {
        let addc = nm(0x3000, 1, 2) | 0xE;
        assert_eq!(exec_ab(addc, 0xFFFF_FFFF, 0, false), (0xFFFF_FFFF, false));
        assert_eq!(exec_ab(addc, 0xFFFF_FFFF, 1, false), (0, true));
        assert_eq!(exec_ab(addc, 0xFFFF_FFFF, 0, true), (0, true));
        assert_eq!(exec_ab(addc, 1, 1, true), (3, false));
        assert_eq!(exec_ab(addc, 0x7FFF_FFFF, 0, true), (0x8000_0000, false));
        assert_eq!(exec_ab(addc, 0xFFFF_FFFE, 1, true), (0, true));
    }

    #[test]
    fn subc_borrow_cases() {
        let subc = nm(0x3000, 1, 2) | 0xA;
        assert_eq!(exec_ab(subc, 0, 0, true), (0xFFFF_FFFF, true));
        assert_eq!(exec_ab(subc, 5, 3, false), (2, false));
        assert_eq!(exec_ab(subc, 5, 5, true), (0xFFFF_FFFF, true));
        assert_eq!(exec_ab(subc, 0, 0xFFFF_FFFF, false), (1, true));
        assert_eq!(exec_ab(subc, 0x8000_0000, 1, false), (0x7FFF_FFFF, false));
    }

    #[test]
    fn addv_subv_overflow_cases() {
        let addv = nm(0x3000, 1, 2) | 0xF;
        let subv = nm(0x3000, 1, 2) | 0xB;
        assert_eq!(exec_ab(addv, 0x7FFF_FFFF, 1, false), (0x8000_0000, true));
        assert_eq!(exec_ab(addv, 0x8000_0000, 0xFFFF_FFFF, false), (0x7FFF_FFFF, true));
        assert_eq!(exec_ab(addv, 1, 1, false), (2, false));
        assert_eq!(exec_ab(addv, 0x7FFF_FFFF, 0xFFFF_FFFF, false), (0x7FFF_FFFE, false));
        assert_eq!(exec_ab(subv, 0x8000_0000, 1, false), (0x7FFF_FFFF, true));
        assert_eq!(exec_ab(subv, 0, 0x8000_0000, false), (0x8000_0000, true));
        assert_eq!(exec_ab(subv, 5, 3, false), (2, false));
    }

    #[test]
    fn negc_and_neg() {
        let negc = nm(0x6000, 1, 2) | 0xA;
        let neg = nm(0x6000, 1, 2) | 0xB;
        assert_eq!(exec_ab(negc, 0, 0, false), (0, false));
        assert_eq!(exec_ab(negc, 0, 0, true), (0xFFFF_FFFF, true));
        assert_eq!(exec_ab(negc, 0, 1, false), (0xFFFF_FFFF, true));
        assert_eq!(exec_ab(negc, 0, 1, true), (0xFFFF_FFFE, true));
        assert_eq!(exec_ab(negc, 0, 0x8000_0000, false), (0x8000_0000, true));
        assert_eq!(exec_ab(neg, 0, 1, false), (0xFFFF_FFFF, false));
    }

    #[test]
    fn carry_ops_match_wide_arithmetic() {
        let addc = nm(0x3000, 1, 2) | 0xE;
        let subc = nm(0x3000, 1, 2) | 0xA;
        let negc = nm(0x6000, 1, 2) | 0xA;
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for _ in 0..2000 {
            let (a, b) = (rng.next_u32(), rng.next_u32());
            let t = rng.next_u32() & 1 == 1;
            let sum = u64::from(a) + u64::from(b) + u64::from(t);
            assert_eq!(exec_ab(addc, a, b, t), (sum as u32, sum > u64::from(u32::MAX)));
            let diff = i64::from(a) - i64::from(b) - i64::from(t);
            assert_eq!(exec_ab(subc, a, b, t), (diff as u32, diff < 0));
            let neg = -i64::from(b) - i64::from(t);
            assert_eq!(exec_ab(negc, a, b, t), (neg as u32, neg < 0));
        }
    }

    #[test]
    fn div1_matches_native_division() {
        assert_eq!(
            divide_u32(0x1234_5678, 0x1234),
            (0x1234_5678 / 0x1234, 0x1234_5678 % 0x1234)
        );
        let mut rng = Rng(0x0123_4567_89AB_CDEF);
        for _ in 0..1000 {
            let a = rng.next_u32();
            let shift = rng.next_u32() % 32;
            let b = (rng.next_u32() >> shift).max(1);
            assert_eq!(divide_u32(a, b), (a / b, a % b), "a={a:#x} b={b:#x}");
        }
    }

    #[test]
    fn div0_flags() {
        // div0s R2,R1 with R1 negative and R2 positive: Q=1, M=0, T=1.
        let (mut cpu, mut bus) = setup(&[nm(0x2000, 1, 2) | 7]);
        cpu.r[1] = 0x8000_0000;
        cpu.r[2] = 1;
        cpu.step(&mut bus);
        assert!(cpu.sr & sr::Q != 0);
        assert_eq!(cpu.sr & sr::M, 0);
        assert!(cpu.t());
        // div0u clears M, Q and T.
        let (mut cpu, mut bus) = setup(&[0x0019]);
        cpu.sr |= sr::M | sr::Q | sr::T;
        cpu.step(&mut bus);
        assert_eq!(cpu.sr & (sr::M | sr::Q | sr::T), 0);
    }

    #[test]
    fn mac_l_accumulates_and_saturates_with_s() {
        let mac_l = nm(0x0000, 1, 2) | 0xF; // mac.l @R2+,@R1+ (a at R1, b at R2)
        let setup_mac = |a: u32, b: u32, s: bool, mach: u32, macl: u32| {
            let (mut cpu, mut bus) = setup(&[mac_l]);
            bus.poke32(0x2000, a);
            bus.poke32(0x2100, b);
            cpu.r[1] = 0x8000_2000;
            cpu.r[2] = 0x8000_2100;
            cpu.mach = mach;
            cpu.macl = macl;
            if s {
                cpu.sr |= sr::S;
            }
            cpu.step(&mut bus);
            cpu
        };

        // 100000 * -3 + 5 without saturation.
        let cpu = setup_mac(100_000, (-3i32) as u32, false, 0, 5);
        let expect = 5i64 - 300_000;
        assert_eq!(cpu.mach, ((expect as u64) >> 32) as u32);
        assert_eq!(cpu.macl, expect as u32);
        assert_eq!((cpu.r[1], cpu.r[2]), (0x8000_2004, 0x8000_2104));

        // Without S, the 64-bit product is kept: 0x7FFF_FFFF^2 = 0x3FFF_FFFF_0000_0001.
        let cpu = setup_mac(0x7FFF_FFFF, 0x7FFF_FFFF, false, 0, 0);
        assert_eq!((cpu.mach, cpu.macl), (0x3FFF_FFFF, 1));

        // With S, a positive result clamps to 2^47 - 1.
        let cpu = setup_mac(0x7FFF_FFFF, 0x7FFF_FFFF, true, 0, 0);
        assert_eq!((cpu.mach, cpu.macl), (0x7FFF, 0xFFFF_FFFF));

        // With S, a negative result clamps to -2^47.
        let cpu = setup_mac(0x8000_0000, 0x7FFF_FFFF, true, 0, 0);
        assert_eq!((cpu.mach, cpu.macl), (0xFFFF_8000, 0));
    }

    #[test]
    fn mac_w_saturation_and_64bit_accumulate() {
        // S=1: MACL + product saturates to i32 and sets MACH bit 0.
        assert_eq!(mac_w(0x7FFF, 0x7FFF, 0, 0x7FFF_0000, true), (1, 0x7FFF_FFFF));
        assert_eq!(mac_w(0x8000, 0x7FFF, 0, 0x8000_0000, true), (1, 0x8000_0000));
        // S=1 without overflow: MACL = product, MACH unchanged.
        assert_eq!(mac_w(0x7FFF, 0x7FFF, 0, 0, true), (0, 0x3FFF_0001));
        // S=0: 64-bit accumulate.
        assert_eq!(mac_w(0x7FFF, 0x7FFF, 0, 0x7FFF_0000, false), (0, 0xBFFE_0001));
        assert_eq!(mac_w(0x8000, 0x7FFF, 0, 0, false), (0xFFFF_FFFF, 0xC000_8000));
    }

    #[test]
    fn shad_shld_both_directions() {
        let arithmetic = nm(0x4000, 1, 2) | 0xC; // shad
        let logical = nm(0x4000, 1, 2) | 0xD; // shld
        let cases: &[(u16, u32, u32, u32)] = &[
            (arithmetic, 0x0000_0001, 4, 0x10),
            (arithmetic, 0x8000_0000, (-4i32) as u32, 0xF800_0000),
            (arithmetic, 0x8000_0000, (-32i32) as u32, 0xFFFF_FFFF),
            (arithmetic, 0x7FFF_FFFF, (-32i32) as u32, 0),
            (arithmetic, 0x0000_0003, (-1i32) as u32, 1),
            (logical, 0x8000_0000, (-4i32) as u32, 0x0800_0000),
            (logical, 0x8000_0000, (-32i32) as u32, 0),
            (logical, 0x0000_0001, 4, 0x10),
            (logical, 0xFFFF_FFFF, (-1i32) as u32, 0x7FFF_FFFF),
        ];
        for &(op, v, s, want) in cases {
            let (mut cpu, mut bus) = setup(&[op]);
            cpu.r[1] = v;
            cpu.r[2] = s;
            cpu.step(&mut bus);
            assert_eq!(cpu.r[1], want, "op {op:#06x} value {v:#010x} shift {s:#010x}");
        }
    }

    #[test]
    fn rotate_and_shift_through_t() {
        // rotcl R1 twice on 0x8000_0001 with T=0.
        let (mut cpu, mut bus) = setup(&[0x4124, 0x4124]);
        cpu.r[1] = 0x8000_0001;
        cpu.step(&mut bus);
        assert_eq!((cpu.r[1], cpu.t()), (0x0000_0002, true));
        cpu.step(&mut bus);
        assert_eq!((cpu.r[1], cpu.t()), (0x0000_0005, false));

        // rotcr R1 twice on 1 with T=0.
        let (mut cpu, mut bus) = setup(&[0x4125, 0x4125]);
        cpu.r[1] = 1;
        cpu.step(&mut bus);
        assert_eq!((cpu.r[1], cpu.t()), (0, true));
        cpu.step(&mut bus);
        assert_eq!((cpu.r[1], cpu.t()), (0x8000_0000, false));

        // rotl / rotr set T from the bit they move.
        assert_eq!(exec_ab(0x4104, 0x8000_0001, 0, false), (0x0000_0003, true));
        assert_eq!(exec_ab(0x4105, 0x0000_0001, 0, false), (0x8000_0000, true));

        // shar, shlr, shll on known values.
        let (mut cpu, mut bus) = setup(&[0x4121, 0x4101, 0x4100]);
        cpu.r[1] = 0x8000_0001;
        cpu.step(&mut bus);
        assert_eq!((cpu.r[1], cpu.t()), (0xC000_0000, true));
        cpu.step(&mut bus);
        assert_eq!((cpu.r[1], cpu.t()), (0x6000_0000, false));
        cpu.step(&mut bus);
        assert_eq!((cpu.r[1], cpu.t()), (0xC000_0000, false));
    }

    #[test]
    fn compares_set_t() {
        let cmp = |low: u16, a: u32, b: u32| exec_ab(nm(0x3000, 1, 2) | low, a, b, false).1;
        assert!(cmp(0x0, 5, 5));
        assert!(!cmp(0x0, 5, 6));
        // cmp/hs: unsigned >=
        assert!(cmp(0x2, 0xFFFF_FFFF, 1));
        assert!(!cmp(0x2, 1, 0xFFFF_FFFF));
        // cmp/ge: signed >=
        assert!(!cmp(0x3, 0xFFFF_FFFF, 1));
        assert!(cmp(0x3, 1, 0xFFFF_FFFF));
        // cmp/hi: unsigned >
        assert!(cmp(0x6, 0xFFFF_FFFF, 1));
        assert!(!cmp(0x6, 1, 0xFFFF_FFFF));
        // cmp/gt: signed >
        assert!(cmp(0x7, 1, 0xFFFF_FFFF));
        assert!(!cmp(0x7, 0xFFFF_FFFF, 1));

        // cmp/pz and cmp/pl on Rn (Rn in R1).
        assert!(exec_ab(0x4111, 0, 0, false).1);
        assert!(!exec_ab(0x4111, 0x8000_0000, 0, false).1);
        assert!(!exec_ab(0x4115, 0, 0, false).1);
        assert!(exec_ab(0x4115, 1, 0, false).1);

        // cmp/eq #imm,R0 with imm = -1 sign-extended.
        let (mut cpu, mut bus) = setup(&[0x88FF]);
        cpu.r[0] = 0xFFFF_FFFF;
        cpu.step(&mut bus);
        assert!(cpu.t());

        // cmp/str: any equal byte in (Rn ^ Rm).
        assert!(exec_ab(nm(0x2000, 1, 2) | 0xC, 0x1234_5678, 0x1234_5600, false).1);
        assert!(!exec_ab(nm(0x2000, 1, 2) | 0xC, 0x1111_1111, 0x2222_2222, false).1);
    }

    #[test]
    fn tas_sets_bit7_and_t_from_old_value() {
        let (mut cpu, mut bus) = setup(&[0x411B, 0x411B]);
        cpu.r[1] = 0x8000_2000;
        bus.mem[0x2000] = 0;
        cpu.step(&mut bus);
        assert!(cpu.t());
        assert_eq!(bus.mem[0x2000], 0x80);
        bus.mem[0x2000] = 0x05;
        cpu.step(&mut bus);
        assert!(!cpu.t());
        assert_eq!(bus.mem[0x2000], 0x85);
    }

    #[test]
    fn gbr_byte_read_modify_write() {
        // and.b, or.b, xor.b on @(R0,GBR) then tst.b, all at GBR+R0 = 0x8000_200F.
        let (mut cpu, mut bus) = setup(&[0xCD3C, 0xCF01, 0xCEFF, 0xCC30]);
        cpu.gbr = 0x8000_2000;
        cpu.r[0] = 0x0F;
        bus.mem[0x200F] = 0xF0;
        run(&mut cpu, &mut bus, 1);
        assert_eq!(bus.mem[0x200F], 0x30);
        run(&mut cpu, &mut bus, 1);
        assert_eq!(bus.mem[0x200F], 0x31);
        run(&mut cpu, &mut bus, 1);
        assert_eq!(bus.mem[0x200F], 0xCE);
        run(&mut cpu, &mut bus, 1);
        assert!(cpu.t());
        assert_eq!(bus.mem[0x200F], 0xCE);
    }

    #[test]
    fn logic_extend_negate_and_arith() {
        assert_eq!(exec_ab(nm(0x2000, 1, 2) | 9, 0xF0F0, 0xFF00, false).0, 0xF000);
        assert_eq!(exec_ab(nm(0x2000, 1, 2) | 0xB, 0xF0F0, 0xFF00, false).0, 0xFFF0);
        assert_eq!(exec_ab(nm(0x2000, 1, 2) | 0xA, 0xF0F0, 0xFF00, false).0, 0x0FF0);
        assert_eq!(exec_ab(nm(0x6000, 1, 2) | 7, 0, 0xFF, false).0, 0xFFFF_FF00); // not
        assert_eq!(exec_ab(nm(0x6000, 1, 2) | 0xE, 0, 0x80, false).0, 0xFFFF_FF80); // exts.b
        assert_eq!(exec_ab(nm(0x6000, 1, 2) | 0xC, 0, 0xFFFF_FF80, false).0, 0x80); // extu.b
        assert_eq!(exec_ab(nm(0x6000, 1, 2) | 0xF, 0, 0x8000, false).0, 0xFFFF_8000); // exts.w
        assert_eq!(exec_ab(nm(0x6000, 1, 2) | 0xD, 0, 0xFFFF_8000, false).0, 0x8000); // extu.w
        assert_eq!(exec_ab(nm(0x3000, 1, 2) | 0xC, 1, 2, false).0, 3); // add
        assert_eq!(exec_ab(nm(0x3000, 1, 2) | 8, 5, 3, false).0, 2); // sub
        // tst R2,R1: T = (R1 & R2) == 0
        assert!(exec_ab(nm(0x2000, 1, 2) | 8, 0xF0, 0x0F, false).1);
        assert!(!exec_ab(nm(0x2000, 1, 2) | 8, 0xF0, 0x10, false).1);
    }

    #[test]
    fn immediate_logic_on_r0() {
        let (mut cpu, mut bus) = setup(&[0xC9F0, 0xCBAA, 0xCA0F, 0x71FF]);
        cpu.r[0] = 0xFFFF_FFFF;
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[0], 0xF0); // and #0xF0 zero-extended
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[0], 0xFA); // or #0xAA
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.r[0], 0xF5); // xor #0x0F
        cpu.r[1] = 5;
        run(&mut cpu, &mut bus, 1); // add #-1,R1
        assert_eq!(cpu.r[1], 4);
    }

    #[test]
    fn multiplies_into_macl_and_full_products() {
        let (mut cpu, mut bus) = setup(&[
            nm(0x0000, 1, 2) | 7, // mul.l R2,R1
            nm(0x2000, 1, 2) | 0xF, // muls.w R2,R1
            nm(0x2000, 1, 2) | 0xE, // mulu.w R2,R1
        ]);
        cpu.r[1] = 0x0001_0000;
        cpu.r[2] = 0x0001_0000;
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.macl, 0);
        cpu.r[1] = 0xFFFF;
        cpu.r[2] = 2;
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.macl, 0xFFFF_FFFE); // -1 * 2 as signed 16-bit
        run(&mut cpu, &mut bus, 1);
        assert_eq!(cpu.macl, 0x1_FFFE); // 0xFFFF * 2 unsigned

        // dmuls.l R2,R1 : (-1) * 0x7FFF_FFFF = -(2^31 - 1)
        let (mut cpu, mut bus) = setup(&[nm(0x3000, 1, 2) | 0xD]);
        cpu.r[1] = 0xFFFF_FFFF;
        cpu.r[2] = 0x7FFF_FFFF;
        cpu.step(&mut bus);
        assert_eq!((cpu.mach, cpu.macl), (0xFFFF_FFFF, 0x8000_0001));

        // dmulu.l R2,R1 : 0xFFFF_FFFF * 2 = 0x1_FFFF_FFFE
        let (mut cpu, mut bus) = setup(&[nm(0x3000, 1, 2) | 5]);
        cpu.r[1] = 0xFFFF_FFFF;
        cpu.r[2] = 2;
        cpu.step(&mut bus);
        assert_eq!((cpu.mach, cpu.macl), (1, 0xFFFF_FFFE));
    }

    #[test]
    fn dt_sets_t_on_zero() {
        assert_eq!(exec_ab(0x4110, 1, 0, false), (0, true));
        assert_eq!(exec_ab(0x4110, 2, 0, false), (1, false));
    }

    #[test]
    fn misaligned_mov_l_raises_read_address_error() {
        let (mut cpu, mut bus) = setup(&[0x6212]); // mov.l @R1,R2
        cpu.r[1] = 0x8000_0001;
        cpu.step(&mut bus);
        assert_eq!(cpu.ccn.expevt, 0x0E0);
        assert_eq!(cpu.ccn.tea, 0x8000_0001);
        assert_eq!(cpu.pc, cpu.vbr.wrapping_add(0x100));
        assert_eq!(cpu.r[2], 0);
    }
}
