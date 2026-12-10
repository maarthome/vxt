//! SH-4 disassembler used for execution traces.
//!
//! Output is GNU-as style and lowercase, with operands in source,destination order.
//! Immediates and displacements are hexadecimal (signed immediates keep a leading `-`),
//! displacements are already scaled to bytes, branch targets are absolute addresses, and
//! PC-relative loads append their effective address after a semicolon. FPU instructions
//! are always printed in their single-precision form, since no FPSCR state is available.

use crate::decode::{Op, bank, d4, decode, m, n, s8imm, s12, u8imm};

/// Signed hexadecimal immediate: `0x4`, `-0x1`.
fn sx(v: u32) -> String {
    let v = v as i32;
    if v < 0 {
        format!("-{:#x}", v.unsigned_abs())
    } else {
        format!("{v:#x}")
    }
}

/// Unsigned hexadecimal value: `0x4`.
fn ux(v: u32) -> String {
    format!("{v:#x}")
}

/// Two-operand form `mnemonic src,dst` with general registers.
fn rr(mnemonic: &str, src: usize, dst: usize) -> String {
    format!("{mnemonic} r{src},r{dst}")
}

/// Two-operand form `mnemonic src,dst` with FP registers.
fn ff(mnemonic: &str, src: usize, dst: usize) -> String {
    format!("{mnemonic} fr{src},fr{dst}")
}

/// Disassemble one opcode located at `pc`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn disassemble(opcode: u16, pc: u32) -> String {
    let rn = n(opcode);
    let rm = m(opcode);
    let disp4 = d4(opcode);
    let imm8 = u8imm(opcode);
    let simm8 = s8imm(opcode);
    let bk = bank(opcode);
    let next = pc.wrapping_add(4);
    match decode(opcode) {
        // ---------------- data transfer ----------------
        Op::MovRR => rr("mov", rm, rn),
        Op::MovI => format!("mov #{},r{rn}", sx(simm8)),
        Op::Mova => {
            let disp = imm8 * 4;
            let ea = (pc & !3).wrapping_add(4).wrapping_add(disp);
            format!("mova @({},pc),r0 ; {}", ux(disp), ux(ea))
        }
        Op::MovWPc => {
            let disp = imm8 * 2;
            let ea = next.wrapping_add(disp);
            format!("mov.w @({},pc),r{rn} ; {}", ux(disp), ux(ea))
        }
        Op::MovLPc => {
            let disp = imm8 * 4;
            let ea = (pc & !3).wrapping_add(4).wrapping_add(disp);
            format!("mov.l @({},pc),r{rn} ; {}", ux(disp), ux(ea))
        }
        Op::MovBStore => format!("mov.b r{rm},@r{rn}"),
        Op::MovWStore => format!("mov.w r{rm},@r{rn}"),
        Op::MovLStore => format!("mov.l r{rm},@r{rn}"),
        Op::MovBLoad => format!("mov.b @r{rm},r{rn}"),
        Op::MovWLoad => format!("mov.w @r{rm},r{rn}"),
        Op::MovLLoad => format!("mov.l @r{rm},r{rn}"),
        Op::MovBPush => format!("mov.b r{rm},@-r{rn}"),
        Op::MovWPush => format!("mov.w r{rm},@-r{rn}"),
        Op::MovLPush => format!("mov.l r{rm},@-r{rn}"),
        Op::MovBPop => format!("mov.b @r{rm}+,r{rn}"),
        Op::MovWPop => format!("mov.w @r{rm}+,r{rn}"),
        Op::MovLPop => format!("mov.l @r{rm}+,r{rn}"),
        Op::MovBStoreDisp => format!("mov.b r0,@({},r{rm})", ux(disp4)),
        Op::MovWStoreDisp => format!("mov.w r0,@({},r{rm})", ux(disp4 * 2)),
        Op::MovLStoreDisp => format!("mov.l r{rm},@({},r{rn})", ux(disp4 * 4)),
        Op::MovBLoadDisp => format!("mov.b @({},r{rm}),r0", ux(disp4)),
        Op::MovWLoadDisp => format!("mov.w @({},r{rm}),r0", ux(disp4 * 2)),
        Op::MovLLoadDisp => format!("mov.l @({},r{rm}),r{rn}", ux(disp4 * 4)),
        Op::MovBStoreR0 => format!("mov.b r{rm},@(r0,r{rn})"),
        Op::MovWStoreR0 => format!("mov.w r{rm},@(r0,r{rn})"),
        Op::MovLStoreR0 => format!("mov.l r{rm},@(r0,r{rn})"),
        Op::MovBLoadR0 => format!("mov.b @(r0,r{rm}),r{rn}"),
        Op::MovWLoadR0 => format!("mov.w @(r0,r{rm}),r{rn}"),
        Op::MovLLoadR0 => format!("mov.l @(r0,r{rm}),r{rn}"),
        Op::MovBStoreGbr => format!("mov.b r0,@({},gbr)", ux(imm8)),
        Op::MovWStoreGbr => format!("mov.w r0,@({},gbr)", ux(imm8 * 2)),
        Op::MovLStoreGbr => format!("mov.l r0,@({},gbr)", ux(imm8 * 4)),
        Op::MovBLoadGbr => format!("mov.b @({},gbr),r0", ux(imm8)),
        Op::MovWLoadGbr => format!("mov.w @({},gbr),r0", ux(imm8 * 2)),
        Op::MovLLoadGbr => format!("mov.l @({},gbr),r0", ux(imm8 * 4)),
        Op::Movt => format!("movt r{rn}"),
        Op::SwapB => rr("swap.b", rm, rn),
        Op::SwapW => rr("swap.w", rm, rn),
        Op::Xtrct => rr("xtrct", rm, rn),
        Op::Movca => format!("movca.l r0,@r{rn}"),

        // ---------------- arithmetic ----------------
        Op::Add => rr("add", rm, rn),
        Op::AddI => format!("add #{},r{rn}", sx(simm8)),
        Op::Addc => rr("addc", rm, rn),
        Op::Addv => rr("addv", rm, rn),
        Op::CmpEqI => format!("cmp/eq #{},r0", sx(simm8)),
        Op::CmpEq => rr("cmp/eq", rm, rn),
        Op::CmpHs => rr("cmp/hs", rm, rn),
        Op::CmpGe => rr("cmp/ge", rm, rn),
        Op::CmpHi => rr("cmp/hi", rm, rn),
        Op::CmpGt => rr("cmp/gt", rm, rn),
        Op::CmpPz => format!("cmp/pz r{rn}"),
        Op::CmpPl => format!("cmp/pl r{rn}"),
        Op::CmpStr => rr("cmp/str", rm, rn),
        Op::Div1 => rr("div1", rm, rn),
        Op::Div0s => rr("div0s", rm, rn),
        Op::Div0u => "div0u".to_owned(),
        Op::Dmuls => rr("dmuls.l", rm, rn),
        Op::Dmulu => rr("dmulu.l", rm, rn),
        Op::Dt => format!("dt r{rn}"),
        Op::ExtsB => rr("exts.b", rm, rn),
        Op::ExtsW => rr("exts.w", rm, rn),
        Op::ExtuB => rr("extu.b", rm, rn),
        Op::ExtuW => rr("extu.w", rm, rn),
        Op::MacL => format!("mac.l @r{rm}+,@r{rn}+"),
        Op::MacW => format!("mac.w @r{rm}+,@r{rn}+"),
        Op::MulL => rr("mul.l", rm, rn),
        Op::MulsW => rr("muls.w", rm, rn),
        Op::MuluW => rr("mulu.w", rm, rn),
        Op::Neg => rr("neg", rm, rn),
        Op::Negc => rr("negc", rm, rn),
        Op::Sub => rr("sub", rm, rn),
        Op::Subc => rr("subc", rm, rn),
        Op::Subv => rr("subv", rm, rn),

        // ---------------- logic ----------------
        Op::And => rr("and", rm, rn),
        Op::AndI => format!("and #{},r0", ux(imm8)),
        Op::AndB => format!("and.b #{},@(r0,gbr)", ux(imm8)),
        Op::Not => rr("not", rm, rn),
        Op::Or => rr("or", rm, rn),
        Op::OrI => format!("or #{},r0", ux(imm8)),
        Op::OrB => format!("or.b #{},@(r0,gbr)", ux(imm8)),
        Op::Tas => format!("tas.b @r{rn}"),
        Op::Tst => rr("tst", rm, rn),
        Op::TstI => format!("tst #{},r0", ux(imm8)),
        Op::TstB => format!("tst.b #{},@(r0,gbr)", ux(imm8)),
        Op::Xor => rr("xor", rm, rn),
        Op::XorI => format!("xor #{},r0", ux(imm8)),
        Op::XorB => format!("xor.b #{},@(r0,gbr)", ux(imm8)),

        // ---------------- shifts ----------------
        Op::Rotl => format!("rotl r{rn}"),
        Op::Rotr => format!("rotr r{rn}"),
        Op::Rotcl => format!("rotcl r{rn}"),
        Op::Rotcr => format!("rotcr r{rn}"),
        Op::Shad => rr("shad", rm, rn),
        Op::Shal => format!("shal r{rn}"),
        Op::Shar => format!("shar r{rn}"),
        Op::Shld => rr("shld", rm, rn),
        Op::Shll => format!("shll r{rn}"),
        Op::Shll2 => format!("shll2 r{rn}"),
        Op::Shll8 => format!("shll8 r{rn}"),
        Op::Shll16 => format!("shll16 r{rn}"),
        Op::Shlr => format!("shlr r{rn}"),
        Op::Shlr2 => format!("shlr2 r{rn}"),
        Op::Shlr8 => format!("shlr8 r{rn}"),
        Op::Shlr16 => format!("shlr16 r{rn}"),

        // ---------------- branches ----------------
        Op::Bf => format!("bf {}", ux(next.wrapping_add(simm8.wrapping_mul(2)))),
        Op::BfS => format!("bf/s {}", ux(next.wrapping_add(simm8.wrapping_mul(2)))),
        Op::Bt => format!("bt {}", ux(next.wrapping_add(simm8.wrapping_mul(2)))),
        Op::BtS => format!("bt/s {}", ux(next.wrapping_add(simm8.wrapping_mul(2)))),
        Op::Bra => format!("bra {}", ux(next.wrapping_add(s12(opcode).wrapping_mul(2)))),
        Op::Braf => format!("braf r{rn}"),
        Op::Bsr => format!("bsr {}", ux(next.wrapping_add(s12(opcode).wrapping_mul(2)))),
        Op::Bsrf => format!("bsrf r{rn}"),
        Op::Jmp => format!("jmp @r{rn}"),
        Op::Jsr => format!("jsr @r{rn}"),
        Op::Rts => "rts".to_owned(),
        Op::Rte => "rte".to_owned(),

        // ---------------- system control ----------------
        Op::Clrmac => "clrmac".to_owned(),
        Op::Clrs => "clrs".to_owned(),
        Op::Clrt => "clrt".to_owned(),
        Op::Sets => "sets".to_owned(),
        Op::Sett => "sett".to_owned(),
        Op::Nop => "nop".to_owned(),
        Op::Sleep => "sleep".to_owned(),
        Op::Trapa => format!("trapa #{}", ux(imm8)),
        Op::Ldtlb => "ldtlb".to_owned(),
        Op::Ocbi => format!("ocbi @r{rn}"),
        Op::Ocbp => format!("ocbp @r{rn}"),
        Op::Ocbwb => format!("ocbwb @r{rn}"),
        Op::Pref => format!("pref @r{rn}"),
        Op::LdcSr => format!("ldc r{rn},sr"),
        Op::LdcGbr => format!("ldc r{rn},gbr"),
        Op::LdcVbr => format!("ldc r{rn},vbr"),
        Op::LdcSsr => format!("ldc r{rn},ssr"),
        Op::LdcSpc => format!("ldc r{rn},spc"),
        Op::LdcDbr => format!("ldc r{rn},dbr"),
        Op::LdcBank => format!("ldc r{rn},r{bk}_bank"),
        Op::LdcLSr => format!("ldc.l @r{rn}+,sr"),
        Op::LdcLGbr => format!("ldc.l @r{rn}+,gbr"),
        Op::LdcLVbr => format!("ldc.l @r{rn}+,vbr"),
        Op::LdcLSsr => format!("ldc.l @r{rn}+,ssr"),
        Op::LdcLSpc => format!("ldc.l @r{rn}+,spc"),
        Op::LdcLDbr => format!("ldc.l @r{rn}+,dbr"),
        Op::LdcLBank => format!("ldc.l @r{rn}+,r{bk}_bank"),
        Op::LdsMach => format!("lds r{rn},mach"),
        Op::LdsMacl => format!("lds r{rn},macl"),
        Op::LdsPr => format!("lds r{rn},pr"),
        Op::LdsLMach => format!("lds.l @r{rn}+,mach"),
        Op::LdsLMacl => format!("lds.l @r{rn}+,macl"),
        Op::LdsLPr => format!("lds.l @r{rn}+,pr"),
        Op::StcSr => format!("stc sr,r{rn}"),
        Op::StcGbr => format!("stc gbr,r{rn}"),
        Op::StcVbr => format!("stc vbr,r{rn}"),
        Op::StcSsr => format!("stc ssr,r{rn}"),
        Op::StcSpc => format!("stc spc,r{rn}"),
        Op::StcSgr => format!("stc sgr,r{rn}"),
        Op::StcDbr => format!("stc dbr,r{rn}"),
        Op::StcBank => format!("stc r{bk}_bank,r{rn}"),
        Op::StcLSr => format!("stc.l sr,@-r{rn}"),
        Op::StcLGbr => format!("stc.l gbr,@-r{rn}"),
        Op::StcLVbr => format!("stc.l vbr,@-r{rn}"),
        Op::StcLSsr => format!("stc.l ssr,@-r{rn}"),
        Op::StcLSpc => format!("stc.l spc,@-r{rn}"),
        Op::StcLSgr => format!("stc.l sgr,@-r{rn}"),
        Op::StcLDbr => format!("stc.l dbr,@-r{rn}"),
        Op::StcLBank => format!("stc.l r{bk}_bank,@-r{rn}"),
        Op::StsMach => format!("sts mach,r{rn}"),
        Op::StsMacl => format!("sts macl,r{rn}"),
        Op::StsPr => format!("sts pr,r{rn}"),
        Op::StsLMach => format!("sts.l mach,@-r{rn}"),
        Op::StsLMacl => format!("sts.l macl,@-r{rn}"),
        Op::StsLPr => format!("sts.l pr,@-r{rn}"),

        // ---------------- FPU system ----------------
        Op::LdsFpul => format!("lds r{rn},fpul"),
        Op::LdsFpscr => format!("lds r{rn},fpscr"),
        Op::LdsLFpul => format!("lds.l @r{rn}+,fpul"),
        Op::LdsLFpscr => format!("lds.l @r{rn}+,fpscr"),
        Op::StsFpul => format!("sts fpul,r{rn}"),
        Op::StsFpscr => format!("sts fpscr,r{rn}"),
        Op::StsLFpul => format!("sts.l fpul,@-r{rn}"),
        Op::StsLFpscr => format!("sts.l fpscr,@-r{rn}"),

        // ---------------- FPU data ----------------
        Op::Fmov => ff("fmov", rm, rn),
        Op::FmovLoad => format!("fmov.s @r{rm},fr{rn}"),
        Op::FmovStore => format!("fmov.s fr{rm},@r{rn}"),
        Op::FmovPop => format!("fmov.s @r{rm}+,fr{rn}"),
        Op::FmovPush => format!("fmov.s fr{rm},@-r{rn}"),
        Op::FmovLoadR0 => format!("fmov.s @(r0,r{rm}),fr{rn}"),
        Op::FmovStoreR0 => format!("fmov.s fr{rm},@(r0,r{rn})"),
        Op::Fldi0 => format!("fldi0 fr{rn}"),
        Op::Fldi1 => format!("fldi1 fr{rn}"),
        Op::Flds => format!("flds fr{rn},fpul"),
        Op::Fsts => format!("fsts fpul,fr{rn}"),
        Op::Fabs => format!("fabs fr{rn}"),
        Op::Fadd => ff("fadd", rm, rn),
        Op::FcmpEq => ff("fcmp/eq", rm, rn),
        Op::FcmpGt => ff("fcmp/gt", rm, rn),
        Op::Fdiv => ff("fdiv", rm, rn),
        Op::Float => format!("float fpul,fr{rn}"),
        Op::Fmac => format!("fmac fr0,fr{rm},fr{rn}"),
        Op::Fmul => ff("fmul", rm, rn),
        Op::Fneg => format!("fneg fr{rn}"),
        Op::Fsqrt => format!("fsqrt fr{rn}"),
        Op::Fsub => ff("fsub", rm, rn),
        Op::Ftrc => format!("ftrc fr{rn},fpul"),
        Op::Fcnvds => format!("fcnvds dr{rn},fpul"),
        Op::Fcnvsd => format!("fcnvsd fpul,dr{rn}"),
        Op::Fipr => {
            let fvm = ((opcode >> 8) & 3) * 4;
            let fvn = ((opcode >> 10) & 3) * 4;
            format!("fipr fv{fvm},fv{fvn}")
        }
        Op::Ftrv => format!("ftrv xmtrx,fv{}", ((opcode >> 10) & 3) * 4),
        Op::Frchg => "frchg".to_owned(),
        Op::Fschg => "fschg".to_owned(),

        Op::Illegal => format!(".word 0x{opcode:04x}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PC: u32 = 0x8c00_0000;

    #[test]
    fn data_transfer() {
        assert_eq!(disassemble(0x0009, 0), "nop");
        assert_eq!(disassemble(0x6123, 0), "mov r2,r1");
        assert_eq!(disassemble(0x6013, 0), "mov r1,r0");
        assert_eq!(disassemble(0xE1FF, 0), "mov #-0x1,r1");
        assert_eq!(disassemble(0x7104, 0), "add #0x4,r1");
        assert_eq!(disassemble(0x2122, 0), "mov.l r2,@r1");
        assert_eq!(disassemble(0x6126, 0), "mov.l @r2+,r1");
        assert_eq!(disassemble(0x2126, 0), "mov.l r2,@-r1");
        assert_eq!(disassemble(0x5418, 0), "mov.l @(0x20,r1),r4");
        assert_eq!(disassemble(0x1123, 0), "mov.l r2,@(0xc,r1)");
        assert_eq!(disassemble(0xD103, 0x8c00_0002), "mov.l @(0xc,pc),r1 ; 0x8c000010");
        assert_eq!(disassemble(0x9102, PC), "mov.w @(0x4,pc),r1 ; 0x8c000008");
        assert_eq!(disassemble(0xC7FF, 0x8c00_0002), "mova @(0x3fc,pc),r0 ; 0x8c000400");
        assert_eq!(disassemble(0x8012, 0), "mov.b r0,@(0x2,r1)");
        assert_eq!(disassemble(0x8512, 0), "mov.w @(0x4,r1),r0");
        assert_eq!(disassemble(0x2120, 0), "mov.b r2,@r1");
        assert_eq!(disassemble(0x0124, 0), "mov.b r2,@(r0,r1)");
        assert_eq!(disassemble(0xC402, 0), "mov.b @(0x2,gbr),r0");
        assert_eq!(disassemble(0xC101, 0), "mov.w r0,@(0x2,gbr)");
        assert_eq!(disassemble(0x0029, 0), "movt r0");
        assert_eq!(disassemble(0x0F27, 0), "mul.l r2,r15");
        assert_eq!(disassemble(0x0F2F, 0), "mac.l @r2+,@r15+");
    }

    #[test]
    fn control_flow() {
        assert_eq!(disassemble(0xA001, PC), "bra 0x8c000006");
        assert_eq!(disassemble(0x8BFE, 0x8c00_0010), "bf 0x8c000010");
        assert_eq!(disassemble(0x000B, 0), "rts");
        assert_eq!(disassemble(0x002B, 0), "rte");
        assert_eq!(disassemble(0x412B, 0), "jmp @r1");
        assert_eq!(disassemble(0x410B, 0), "jsr @r1");
        assert_eq!(disassemble(0x0123, 0), "braf r1");
        assert_eq!(disassemble(0xC320, 0), "trapa #0x20");
    }

    #[test]
    fn system_and_arithmetic() {
        assert_eq!(disassemble(0x430E, 0), "ldc r3,sr");
        assert_eq!(disassemble(0x4F22, 0), "sts.l pr,@-r15");
        assert_eq!(disassemble(0x4F26, 0), "lds.l @r15+,pr");
        assert_eq!(disassemble(0x01C2, 0), "stc r4_bank,r1");
        assert_eq!(disassemble(0x41B3, 0), "stc.l r3_bank,@-r1");
        assert_eq!(disassemble(0x4111, 0), "cmp/pz r1");
        assert_eq!(disassemble(0x4115, 0), "cmp/pl r1");
        assert_eq!(disassemble(0x3122, 0), "cmp/hs r2,r1");
        assert_eq!(disassemble(0x3123, 0), "cmp/ge r2,r1");
        assert_eq!(disassemble(0x4A5A, 0), "lds r10,fpul");
        assert_eq!(disassemble(0x4A6A, 0), "lds r10,fpscr");
        assert_eq!(disassemble(0x4003, 0), "stc.l sr,@-r0");
        assert_eq!(disassemble(0x4104, 0), "rotl r1");
        assert_eq!(disassemble(0xC9FF, 0), "and #0xff,r0");
        assert_eq!(disassemble(0xCC0F, 0), "tst.b #0xf,@(r0,gbr)");
    }

    #[test]
    fn fpu() {
        assert_eq!(disassemble(0xF3FD, 0), "fschg");
        assert_eq!(disassemble(0xFBFD, 0), "frchg");
        assert_eq!(disassemble(0xF0ED, 0), "fipr fv0,fv0");
        assert_eq!(disassemble(0xF9ED, 0), "fipr fv4,fv8");
        assert_eq!(disassemble(0xF9FD, 0), "ftrv xmtrx,fv8");
        assert_eq!(disassemble(0xF211, 0), "fsub fr1,fr2");
        assert_eq!(disassemble(0xF123, 0), "fdiv fr2,fr1");
        assert_eq!(disassemble(0xF05D, 0), "fabs fr0");
        assert_eq!(disassemble(0xF19D, 0), "fldi1 fr1");
        assert_eq!(disassemble(0xF2BD, 0), "fcnvds dr2,fpul");
        assert_eq!(disassemble(0xF2AD, 0), "fcnvsd fpul,dr2");
        assert_eq!(disassemble(0xF31D, 0), "flds fr3,fpul");
        assert_eq!(disassemble(0xF30D, 0), "fsts fpul,fr3");
        assert_eq!(disassemble(0xF32D, 0), "float fpul,fr3");
        assert_eq!(disassemble(0xF23D, 0), "ftrc fr2,fpul");
        assert_eq!(disassemble(0xF1EE, 0), "fmac fr0,fr14,fr1");
    }

    #[test]
    fn illegal_opcodes() {
        assert_eq!(disassemble(0xFFFF, 0), ".word 0xffff");
        assert_eq!(disassemble(0xF17D, 0), ".word 0xf17d");
        assert_eq!(disassemble(0x0001, 0), ".word 0x0001");
        assert_eq!(disassemble(0x0000, 0), "nop");
    }

    #[test]
    fn all_opcodes_total_and_only_illegal_yields_word() {
        for raw in 0..=u16::MAX {
            for pc in [0, 0x8c00_0002, u32::MAX] {
                let text = disassemble(raw, pc);
                assert!(!text.is_empty(), "empty text for {raw:#06x}");
                let is_word = text.starts_with(".word ");
                assert_eq!(
                    is_word,
                    decode(raw) == Op::Illegal,
                    "opcode {raw:#06x} -> {text}"
                );
            }
        }
    }
}
