//! SH-4 opcode decoding.
//!
//! [`decode`] maps a raw 16-bit opcode to an [`Op`] tag. Operands are extracted from the
//! raw opcode with the helpers at the bottom of this module (`n`, `m`, `u8imm`, ...), so the
//! executors receive `(op, raw)` and pull exactly the fields their instruction defines.

/// Which executor module handles an [`Op`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    /// Data transfer, arithmetic, logic, shifts, MAC/DIV — `exec_int.rs`.
    Int,
    /// Branches, system control, CR/SR moves, traps, sleep, cache ops — `exec_ctrl.rs`.
    Ctrl,
    /// Floating point, incl. LDS/STS of FPUL/FPSCR (subject to SR.FD) — `exec_fpu.rs`.
    Fpu,
    /// Undefined opcode (general illegal instruction exception).
    Illegal,
}

/// One SH-4 instruction. Operand field conventions (see helpers below):
/// `n` = bits 11..8, `m` = bits 7..4, imm8 = bits 7..0, `d4/d8/d12` = displacements.
/// Comments give the assembler form and the opcode pattern.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Op {
    // ---------------- Group::Int: data transfer ----------------
    /// `mov Rm,Rn` (6nm3)
    MovRR,
    /// `mov #imm,Rn` (Enii) — imm sign-extended
    MovI,
    /// `mova @(d8*4,PC),R0` (C7dd) — R0 = (PC & !3) + 4 + d8*4
    Mova,
    /// `mov.w @(d8*2,PC),Rn` (9ndd) — address PC + 4 + d8*2, sign-extended
    MovWPc,
    /// `mov.l @(d8*4,PC),Rn` (Dndd) — address (PC & !3) + 4 + d8*4
    MovLPc,
    /// `mov.b Rm,@Rn` (2nm0)
    MovBStore,
    /// `mov.w Rm,@Rn` (2nm1)
    MovWStore,
    /// `mov.l Rm,@Rn` (2nm2)
    MovLStore,
    /// `mov.b @Rm,Rn` (6nm0) — sign-extended
    MovBLoad,
    /// `mov.w @Rm,Rn` (6nm1) — sign-extended
    MovWLoad,
    /// `mov.l @Rm,Rn` (6nm2)
    MovLLoad,
    /// `mov.b Rm,@-Rn` (2nm4)
    MovBPush,
    /// `mov.w Rm,@-Rn` (2nm5)
    MovWPush,
    /// `mov.l Rm,@-Rn` (2nm6)
    MovLPush,
    /// `mov.b @Rm+,Rn` (6nm4) — sign-extended; if n == m the loaded value wins (no increment)
    MovBPop,
    /// `mov.w @Rm+,Rn` (6nm5)
    MovWPop,
    /// `mov.l @Rm+,Rn` (6nm6)
    MovLPop,
    /// `mov.b R0,@(d4,Rn)` (80nd) — NOTE: Rn is bits 7..4 here
    MovBStoreDisp,
    /// `mov.w R0,@(d4*2,Rn)` (81nd) — Rn is bits 7..4
    MovWStoreDisp,
    /// `mov.l Rm,@(d4*4,Rn)` (1nmd)
    MovLStoreDisp,
    /// `mov.b @(d4,Rm),R0` (84md) — Rm is bits 7..4, sign-extended
    MovBLoadDisp,
    /// `mov.w @(d4*2,Rm),R0` (85md) — Rm is bits 7..4, sign-extended
    MovWLoadDisp,
    /// `mov.l @(d4*4,Rm),Rn` (5nmd)
    MovLLoadDisp,
    /// `mov.b Rm,@(R0,Rn)` (0nm4)
    MovBStoreR0,
    /// `mov.w Rm,@(R0,Rn)` (0nm5)
    MovWStoreR0,
    /// `mov.l Rm,@(R0,Rn)` (0nm6)
    MovLStoreR0,
    /// `mov.b @(R0,Rm),Rn` (0nmC) — sign-extended
    MovBLoadR0,
    /// `mov.w @(R0,Rm),Rn` (0nmD) — sign-extended
    MovWLoadR0,
    /// `mov.l @(R0,Rm),Rn` (0nmE)
    MovLLoadR0,
    /// `mov.b R0,@(d8,GBR)` (C0dd)
    MovBStoreGbr,
    /// `mov.w R0,@(d8*2,GBR)` (C1dd)
    MovWStoreGbr,
    /// `mov.l R0,@(d8*4,GBR)` (C2dd)
    MovLStoreGbr,
    /// `mov.b @(d8,GBR),R0` (C4dd) — sign-extended
    MovBLoadGbr,
    /// `mov.w @(d8*2,GBR),R0` (C5dd) — sign-extended
    MovWLoadGbr,
    /// `mov.l @(d8*4,GBR),R0` (C6dd)
    MovLLoadGbr,
    /// `movt Rn` (0n29)
    Movt,
    /// `swap.b Rm,Rn` (6nm8)
    SwapB,
    /// `swap.w Rm,Rn` (6nm9)
    SwapW,
    /// `xtrct Rm,Rn` (2nmD)
    Xtrct,
    /// `movca.l R0,@Rn` (0nC3) — plain 32-bit store of R0
    Movca,

    // ---------------- Group::Int: arithmetic ----------------
    /// `add Rm,Rn` (3nmC)
    Add,
    /// `add #imm,Rn` (7nii) — imm sign-extended
    AddI,
    /// `addc Rm,Rn` (3nmE)
    Addc,
    /// `addv Rm,Rn` (3nmF)
    Addv,
    /// `cmp/eq #imm,R0` (88ii) — imm sign-extended
    CmpEqI,
    /// `cmp/eq Rm,Rn` (3nm0)
    CmpEq,
    /// `cmp/hs Rm,Rn` (3nm2)
    CmpHs,
    /// `cmp/ge Rm,Rn` (3nm3)
    CmpGe,
    /// `cmp/hi Rm,Rn` (3nm6)
    CmpHi,
    /// `cmp/gt Rm,Rn` (3nm7)
    CmpGt,
    /// `cmp/pz Rn` (4n11)
    CmpPz,
    /// `cmp/pl Rn` (4n15)
    CmpPl,
    /// `cmp/str Rm,Rn` (2nmC)
    CmpStr,
    /// `div1 Rm,Rn` (3nm4)
    Div1,
    /// `div0s Rm,Rn` (2nm7)
    Div0s,
    /// `div0u` (0019)
    Div0u,
    /// `dmuls.l Rm,Rn` (3nmD)
    Dmuls,
    /// `dmulu.l Rm,Rn` (3nm5)
    Dmulu,
    /// `dt Rn` (4n10)
    Dt,
    /// `exts.b Rm,Rn` (6nmE)
    ExtsB,
    /// `exts.w Rm,Rn` (6nmF)
    ExtsW,
    /// `extu.b Rm,Rn` (6nmC)
    ExtuB,
    /// `extu.w Rm,Rn` (6nmD)
    ExtuW,
    /// `mac.l @Rm+,@Rn+` (0nmF)
    MacL,
    /// `mac.w @Rm+,@Rn+` (4nmF)
    MacW,
    /// `mul.l Rm,Rn` (0nm7)
    MulL,
    /// `muls.w Rm,Rn` (2nmF)
    MulsW,
    /// `mulu.w Rm,Rn` (2nmE)
    MuluW,
    /// `neg Rm,Rn` (6nmB)
    Neg,
    /// `negc Rm,Rn` (6nmA)
    Negc,
    /// `sub Rm,Rn` (3nm8)
    Sub,
    /// `subc Rm,Rn` (3nmA)
    Subc,
    /// `subv Rm,Rn` (3nmB)
    Subv,

    // ---------------- Group::Int: logic ----------------
    /// `and Rm,Rn` (2nm9)
    And,
    /// `and #imm,R0` (C9ii) — imm zero-extended
    AndI,
    /// `and.b #imm,@(R0,GBR)` (CDii)
    AndB,
    /// `not Rm,Rn` (6nm7)
    Not,
    /// `or Rm,Rn` (2nmB)
    Or,
    /// `or #imm,R0` (CBii)
    OrI,
    /// `or.b #imm,@(R0,GBR)` (CFii)
    OrB,
    /// `tas.b @Rn` (4n1B)
    Tas,
    /// `tst Rm,Rn` (2nm8)
    Tst,
    /// `tst #imm,R0` (C8ii)
    TstI,
    /// `tst.b #imm,@(R0,GBR)` (CCii)
    TstB,
    /// `xor Rm,Rn` (2nmA)
    Xor,
    /// `xor #imm,R0` (CAii)
    XorI,
    /// `xor.b #imm,@(R0,GBR)` (CEii)
    XorB,

    // ---------------- Group::Int: shifts ----------------
    /// `rotl Rn` (4n04)
    Rotl,
    /// `rotr Rn` (4n05)
    Rotr,
    /// `rotcl Rn` (4n24)
    Rotcl,
    /// `rotcr Rn` (4n25)
    Rotcr,
    /// `shad Rm,Rn` (4nmC)
    Shad,
    /// `shal Rn` (4n20)
    Shal,
    /// `shar Rn` (4n21)
    Shar,
    /// `shld Rm,Rn` (4nmD)
    Shld,
    /// `shll Rn` (4n00)
    Shll,
    /// `shll2 Rn` (4n08)
    Shll2,
    /// `shll8 Rn` (4n18)
    Shll8,
    /// `shll16 Rn` (4n28)
    Shll16,
    /// `shlr Rn` (4n01)
    Shlr,
    /// `shlr2 Rn` (4n09)
    Shlr2,
    /// `shlr8 Rn` (4n19)
    Shlr8,
    /// `shlr16 Rn` (4n29)
    Shlr16,

    // ---------------- Group::Ctrl: branches ----------------
    /// `bf label` (8Bdd) — not delayed; target = PC + 4 + sext(d8)*2
    Bf,
    /// `bf/s label` (8Fdd) — delayed when taken
    BfS,
    /// `bt label` (89dd)
    Bt,
    /// `bt/s label` (8Ddd) — delayed when taken
    BtS,
    /// `bra label` (Addd) — delayed; target = PC + 4 + sext(d12)*2
    Bra,
    /// `braf Rn` (0n23) — delayed; target = PC + 4 + Rn
    Braf,
    /// `bsr label` (Bddd) — delayed; PR = PC + 4
    Bsr,
    /// `bsrf Rn` (0n03) — delayed; PR = PC + 4, target = PC + 4 + Rn
    Bsrf,
    /// `jmp @Rn` (4n2B) — delayed
    Jmp,
    /// `jsr @Rn` (4n0B) — delayed; PR = PC + 4
    Jsr,
    /// `rts` (000B) — delayed; target = PR
    Rts,
    /// `rte` (002B) — delayed; SR = SSR (immediately), target = SPC (privileged)
    Rte,

    // ---------------- Group::Ctrl: system ----------------
    /// `clrmac` (0028)
    Clrmac,
    /// `clrs` (0048)
    Clrs,
    /// `clrt` (0008)
    Clrt,
    /// `sets` (0058)
    Sets,
    /// `sett` (0018)
    Sett,
    /// `nop` (0009)
    Nop,
    /// `sleep` (001B)
    Sleep,
    /// `trapa #imm` (C3ii)
    Trapa,
    /// `ldtlb` (0038) — no-op (MMU unused)
    Ldtlb,
    /// `ocbi @Rn` (0n93) — no-op
    Ocbi,
    /// `ocbp @Rn` (0nA3) — no-op
    Ocbp,
    /// `ocbwb @Rn` (0nB3) — no-op
    Ocbwb,
    /// `pref @Rn` (0n83) — store-queue flush when Rn in 0xE000_0000..0xE400_0000
    Pref,
    /// `ldc Rm,SR` (4m0E) — source register in bits 11..8
    LdcSr,
    /// `ldc Rm,GBR` (4m1E)
    LdcGbr,
    /// `ldc Rm,VBR` (4m2E)
    LdcVbr,
    /// `ldc Rm,SSR` (4m3E)
    LdcSsr,
    /// `ldc Rm,SPC` (4m4E)
    LdcSpc,
    /// `ldc Rm,DBR` (4mFA)
    LdcDbr,
    /// `ldc Rm,Rn_BANK` (0100mmmm1nnn1110) — bank register index = bits 6..4
    LdcBank,
    /// `ldc.l @Rm+,SR` (4m07)
    LdcLSr,
    /// `ldc.l @Rm+,GBR` (4m17)
    LdcLGbr,
    /// `ldc.l @Rm+,VBR` (4m27)
    LdcLVbr,
    /// `ldc.l @Rm+,SSR` (4m37)
    LdcLSsr,
    /// `ldc.l @Rm+,SPC` (4m47)
    LdcLSpc,
    /// `ldc.l @Rm+,DBR` (4mF6)
    LdcLDbr,
    /// `ldc.l @Rm+,Rn_BANK` (0100mmmm1nnn0111)
    LdcLBank,
    /// `lds Rm,MACH` (4m0A)
    LdsMach,
    /// `lds Rm,MACL` (4m1A)
    LdsMacl,
    /// `lds Rm,PR` (4m2A)
    LdsPr,
    /// `lds.l @Rm+,MACH` (4m06)
    LdsLMach,
    /// `lds.l @Rm+,MACL` (4m16)
    LdsLMacl,
    /// `lds.l @Rm+,PR` (4m26)
    LdsLPr,
    /// `stc SR,Rn` (0n02)
    StcSr,
    /// `stc GBR,Rn` (0n12)
    StcGbr,
    /// `stc VBR,Rn` (0n22)
    StcVbr,
    /// `stc SSR,Rn` (0n32)
    StcSsr,
    /// `stc SPC,Rn` (0n42)
    StcSpc,
    /// `stc SGR,Rn` (0n3A)
    StcSgr,
    /// `stc DBR,Rn` (0nFA)
    StcDbr,
    /// `stc Rm_BANK,Rn` (0000nnnn1mmm0010) — bank register index = bits 6..4
    StcBank,
    /// `stc.l SR,@-Rn` (4n03)
    StcLSr,
    /// `stc.l GBR,@-Rn` (4n13)
    StcLGbr,
    /// `stc.l VBR,@-Rn` (4n23)
    StcLVbr,
    /// `stc.l SSR,@-Rn` (4n33)
    StcLSsr,
    /// `stc.l SPC,@-Rn` (4n43)
    StcLSpc,
    /// `stc.l SGR,@-Rn` (4n32)
    StcLSgr,
    /// `stc.l DBR,@-Rn` (4nF2)
    StcLDbr,
    /// `stc.l Rm_BANK,@-Rn` (0100nnnn1mmm0011)
    StcLBank,
    /// `sts MACH,Rn` (0n0A)
    StsMach,
    /// `sts MACL,Rn` (0n1A)
    StsMacl,
    /// `sts PR,Rn` (0n2A)
    StsPr,
    /// `sts.l MACH,@-Rn` (4n02)
    StsLMach,
    /// `sts.l MACL,@-Rn` (4n12)
    StsLMacl,
    /// `sts.l PR,@-Rn` (4n22)
    StsLPr,

    // ---------------- Group::Fpu ----------------
    /// `lds Rm,FPUL` (4m5A)
    LdsFpul,
    /// `lds Rm,FPSCR` (4m6A)
    LdsFpscr,
    /// `lds.l @Rm+,FPUL` (4m56)
    LdsLFpul,
    /// `lds.l @Rm+,FPSCR` (4m66)
    LdsLFpscr,
    /// `sts FPUL,Rn` (0n5A)
    StsFpul,
    /// `sts FPSCR,Rn` (0n6A)
    StsFpscr,
    /// `sts.l FPUL,@-Rn` (4n52)
    StsLFpul,
    /// `sts.l FPSCR,@-Rn` (4n62)
    StsLFpscr,
    /// `fmov FRm,FRn` / SZ=1: `fmov DRm/XDm,DRn/XDn` (FnmC)
    Fmov,
    /// `fmov.s @Rm,FRn` / SZ=1: `fmov @Rm,DRn/XDn` (Fnm8)
    FmovLoad,
    /// `fmov.s FRm,@Rn` (FnmA)
    FmovStore,
    /// `fmov.s @Rm+,FRn` (Fnm9)
    FmovPop,
    /// `fmov.s FRm,@-Rn` (FnmB)
    FmovPush,
    /// `fmov.s @(R0,Rm),FRn` (Fnm6)
    FmovLoadR0,
    /// `fmov.s FRm,@(R0,Rn)` (Fnm7)
    FmovStoreR0,
    /// `fldi0 FRn` (Fn8D)
    Fldi0,
    /// `fldi1 FRn` (Fn9D)
    Fldi1,
    /// `flds FRm,FPUL` (Fm1D)
    Flds,
    /// `fsts FPUL,FRn` (Fn0D)
    Fsts,
    /// `fabs FRn/DRn` (Fn5D)
    Fabs,
    /// `fadd FRm,FRn` / `fadd DRm,DRn` (Fnm0)
    Fadd,
    /// `fcmp/eq` (Fnm4)
    FcmpEq,
    /// `fcmp/gt` (Fnm5)
    FcmpGt,
    /// `fdiv` (Fnm3)
    Fdiv,
    /// `float FPUL,FRn/DRn` (Fn2D)
    Float,
    /// `fmac FR0,FRm,FRn` (FnmE)
    Fmac,
    /// `fmul` (Fnm2)
    Fmul,
    /// `fneg FRn/DRn` (Fn4D)
    Fneg,
    /// `fsqrt FRn/DRn` (Fn6D)
    Fsqrt,
    /// `fsub` (Fnm1)
    Fsub,
    /// `ftrc FRm/DRm,FPUL` (Fm3D)
    Ftrc,
    /// `fcnvds DRm,FPUL` (FmBD)
    Fcnvds,
    /// `fcnvsd FPUL,DRn` (FnAD)
    Fcnvsd,
    /// `fipr FVm,FVn` (1111nnmm11101101)
    Fipr,
    /// `ftrv XMTRX,FVn` (1111nn0111111101)
    Ftrv,
    /// `frchg` (FBFD)
    Frchg,
    /// `fschg` (F3FD)
    Fschg,

    /// Undefined opcode.
    Illegal,
}

impl Op {
    /// The executor group responsible for this op.
    #[must_use]
    pub const fn group(self) -> Group {
        use Op::{
            Bf, BfS, Bra, Braf, Bsr, Bsrf, Bt, BtS, Clrmac, Clrs, Clrt, Fabs, Fadd, FcmpEq,
            FcmpGt, Fcnvds, Fcnvsd, Fdiv, Fipr, Fldi0, Fldi1, Flds, Float, Fmac, Fmov, FmovLoad,
            FmovLoadR0, FmovPop, FmovPush, FmovStore, FmovStoreR0, Fmul, Fneg, Frchg, Fschg,
            Fsqrt, Fsts, Fsub, Ftrc, Ftrv, Illegal, Jmp, Jsr, LdcBank, LdcDbr, LdcGbr, LdcLBank,
            LdcLDbr, LdcLGbr, LdcLSpc, LdcLSr, LdcLSsr, LdcLVbr, LdcSpc, LdcSr, LdcSsr, LdcVbr,
            Ldtlb, LdsFpscr, LdsFpul, LdsLFpscr, LdsLFpul, LdsLMach, LdsLMacl, LdsLPr, LdsMach,
            LdsMacl, LdsPr, Nop, Ocbi, Ocbp, Ocbwb, Pref, Rte, Rts, Sets, Sett, Sleep, StcBank,
            StcDbr, StcGbr, StcLBank, StcLDbr, StcLGbr, StcLSgr, StcLSpc, StcLSr, StcLSsr,
            StcLVbr, StcSgr, StcSpc, StcSr, StcSsr, StcVbr, StsFpscr, StsFpul, StsLFpscr,
            StsLFpul, StsLMach, StsLMacl, StsLPr, StsMach, StsMacl, StsPr, Trapa,
        };
        match self {
            Bf | BfS | Bt | BtS | Bra | Braf | Bsr | Bsrf | Jmp | Jsr | Rts | Rte | Clrmac | Clrs
            | Clrt | Sets | Sett | Nop | Sleep | Trapa | Ldtlb | Ocbi | Ocbp | Ocbwb | Pref
            | LdcSr | LdcGbr | LdcVbr | LdcSsr | LdcSpc | LdcDbr | LdcBank | LdcLSr | LdcLGbr
            | LdcLVbr | LdcLSsr | LdcLSpc | LdcLDbr | LdcLBank | LdsMach | LdsMacl | LdsPr
            | LdsLMach | LdsLMacl | LdsLPr | StcSr | StcGbr | StcVbr | StcSsr | StcSpc | StcSgr
            | StcDbr | StcBank | StcLSr | StcLGbr | StcLVbr | StcLSsr | StcLSpc | StcLSgr
            | StcLDbr | StcLBank | StsMach | StsMacl | StsPr | StsLMach | StsLMacl | StsLPr => {
                Group::Ctrl
            }
            LdsFpul | LdsFpscr | LdsLFpul | LdsLFpscr | StsFpul | StsFpscr | StsLFpul
            | StsLFpscr | Fmov | FmovLoad | FmovStore | FmovPop | FmovPush | FmovLoadR0
            | FmovStoreR0 | Fldi0 | Fldi1 | Flds | Fsts | Fabs | Fadd | FcmpEq | FcmpGt | Fdiv
            | Float | Fmac | Fmul | Fneg | Fsqrt | Fsub | Ftrc | Fcnvds | Fcnvsd | Fipr | Ftrv
            | Frchg | Fschg => Group::Fpu,
            Illegal => Group::Illegal,
            _ => Group::Int,
        }
    }

    /// True for instructions that may not sit in a delay slot (slot illegal exception):
    /// every branch, plus RTE and TRAPA.
    #[must_use]
    pub const fn is_branch(self) -> bool {
        matches!(
            self,
            Op::Bf
                | Op::BfS
                | Op::Bt
                | Op::BtS
                | Op::Bra
                | Op::Braf
                | Op::Bsr
                | Op::Bsrf
                | Op::Jmp
                | Op::Jsr
                | Op::Rts
                | Op::Rte
                | Op::Trapa
        )
    }
}

/// Decode one opcode (table lookup; the table is built on first use).
#[must_use]
#[inline]
pub fn decode(raw: u16) -> Op {
    TABLE[raw as usize]
}

/// Every opcode decoded at compile time: a plain array, so [`decode`] is one indexed load.
static TABLE: [Op; 1 << 16] = build_table();

// The 64 KiB array is built during const evaluation, never on the runtime stack.
#[allow(clippy::large_stack_arrays)]
const fn build_table() -> [Op; 1 << 16] {
    let mut table = [Op::Illegal; 1 << 16];
    let mut raw = 0;
    while raw < table.len() {
        table[raw] = decode_slow(raw as u16);
        raw += 1;
    }
    table
}

#[allow(clippy::too_many_lines, clippy::enum_glob_use)]
const fn decode_slow(raw: u16) -> Op {
    use Op::*;
    let lo4 = raw & 0xF;
    let lo8 = raw & 0xFF;
    match raw >> 12 {
        0x0 => match lo4 {
            // The V-Synth XT OS executes this halfword as ordinary code and carries on; the real
            // chip does not raise an illegal-instruction exception for it, so run it as a no-op.
            0x0 if raw == 0 => Nop,
            0x2 => match (raw >> 4) & 0xF {
                0x0 => StcSr,
                0x1 => StcGbr,
                0x2 => StcVbr,
                0x3 => StcSsr,
                0x4 => StcSpc,
                0x8..=0xF => StcBank,
                _ => Illegal,
            },
            0x3 => match (raw >> 4) & 0xF {
                0x0 => Bsrf,
                0x2 => Braf,
                0x8 => Pref,
                0x9 => Ocbi,
                0xA => Ocbp,
                0xB => Ocbwb,
                0xC => Movca,
                _ => Illegal,
            },
            0x4 => MovBStoreR0,
            0x5 => MovWStoreR0,
            0x6 => MovLStoreR0,
            0x7 => MulL,
            0x8 if raw & 0x0F00 == 0 => match lo8 {
                0x08 => Clrt,
                0x18 => Sett,
                0x28 => Clrmac,
                0x38 => Ldtlb,
                0x48 => Clrs,
                0x58 => Sets,
                _ => Illegal,
            },
            0x9 => match lo8 {
                0x09 if raw & 0x0F00 == 0 => Nop,
                0x19 if raw & 0x0F00 == 0 => Div0u,
                0x29 => Movt,
                _ => Illegal,
            },
            0xA => match lo8 {
                0x0A => StsMach,
                0x1A => StsMacl,
                0x2A => StsPr,
                0x3A => StcSgr,
                0x5A => StsFpul,
                0x6A => StsFpscr,
                0xFA => StcDbr,
                _ => Illegal,
            },
            0xB if raw & 0x0F00 == 0 => match lo8 {
                0x0B => Rts,
                0x1B => Sleep,
                0x2B => Rte,
                _ => Illegal,
            },
            0xC => MovBLoadR0,
            0xD => MovWLoadR0,
            0xE => MovLLoadR0,
            0xF => MacL,
            _ => Illegal,
        },
        0x1 => MovLStoreDisp,
        0x2 => match lo4 {
            0x0 => MovBStore,
            0x1 => MovWStore,
            0x2 => MovLStore,
            0x4 => MovBPush,
            0x5 => MovWPush,
            0x6 => MovLPush,
            0x7 => Div0s,
            0x8 => Tst,
            0x9 => And,
            0xA => Xor,
            0xB => Or,
            0xC => CmpStr,
            0xD => Xtrct,
            0xE => MuluW,
            0xF => MulsW,
            _ => Illegal,
        },
        0x3 => match lo4 {
            0x0 => CmpEq,
            0x2 => CmpHs,
            0x3 => CmpGe,
            0x4 => Div1,
            0x5 => Dmulu,
            0x6 => CmpHi,
            0x7 => CmpGt,
            0x8 => Sub,
            0xA => Subc,
            0xB => Subv,
            0xC => Add,
            0xD => Dmuls,
            0xE => Addc,
            0xF => Addv,
            _ => Illegal,
        },
        0x4 => match lo4 {
            0xC => Shad,
            0xD => Shld,
            0xF => MacW,
            _ if lo8 & 0x8F == 0x83 => StcLBank,
            _ if lo8 & 0x8F == 0x87 => LdcLBank,
            _ if lo8 & 0x8F == 0x8E => LdcBank,
            _ => match lo8 {
                0x00 => Shll,
                0x01 => Shlr,
                0x02 => StsLMach,
                0x03 => StcLSr,
                0x04 => Rotl,
                0x05 => Rotr,
                0x06 => LdsLMach,
                0x07 => LdcLSr,
                0x08 => Shll2,
                0x09 => Shlr2,
                0x0A => LdsMach,
                0x0B => Jsr,
                0x0E => LdcSr,
                0x10 => Dt,
                0x11 => CmpPz,
                0x12 => StsLMacl,
                0x13 => StcLGbr,
                0x15 => CmpPl,
                0x16 => LdsLMacl,
                0x17 => LdcLGbr,
                0x18 => Shll8,
                0x19 => Shlr8,
                0x1A => LdsMacl,
                0x1B => Tas,
                0x1E => LdcGbr,
                0x20 => Shal,
                0x21 => Shar,
                0x22 => StsLPr,
                0x23 => StcLVbr,
                0x24 => Rotcl,
                0x25 => Rotcr,
                0x26 => LdsLPr,
                0x27 => LdcLVbr,
                0x28 => Shll16,
                0x29 => Shlr16,
                0x2A => LdsPr,
                0x2B => Jmp,
                0x2E => LdcVbr,
                0x32 => StcLSgr,
                0x33 => StcLSsr,
                0x37 => LdcLSsr,
                0x3E => LdcSsr,
                0x43 => StcLSpc,
                0x47 => LdcLSpc,
                0x4E => LdcSpc,
                0x52 => StsLFpul,
                0x56 => LdsLFpul,
                0x5A => LdsFpul,
                0x62 => StsLFpscr,
                0x66 => LdsLFpscr,
                0x6A => LdsFpscr,
                0xF2 => StcLDbr,
                0xF6 => LdcLDbr,
                0xFA => LdcDbr,
                _ => Illegal,
            },
        },
        0x5 => MovLLoadDisp,
        0x6 => match lo4 {
            0x0 => MovBLoad,
            0x1 => MovWLoad,
            0x2 => MovLLoad,
            0x3 => MovRR,
            0x4 => MovBPop,
            0x5 => MovWPop,
            0x6 => MovLPop,
            0x7 => Not,
            0x8 => SwapB,
            0x9 => SwapW,
            0xA => Negc,
            0xB => Neg,
            0xC => ExtuB,
            0xD => ExtuW,
            0xE => ExtsB,
            _ => ExtsW,
        },
        0x7 => AddI,
        0x8 => match (raw >> 8) & 0xF {
            0x0 => MovBStoreDisp,
            0x1 => MovWStoreDisp,
            0x4 => MovBLoadDisp,
            0x5 => MovWLoadDisp,
            0x8 => CmpEqI,
            0x9 => Bt,
            0xB => Bf,
            0xD => BtS,
            0xF => BfS,
            _ => Illegal,
        },
        0x9 => MovWPc,
        0xA => Bra,
        0xB => Bsr,
        0xC => match (raw >> 8) & 0xF {
            0x0 => MovBStoreGbr,
            0x1 => MovWStoreGbr,
            0x2 => MovLStoreGbr,
            0x3 => Trapa,
            0x4 => MovBLoadGbr,
            0x5 => MovWLoadGbr,
            0x6 => MovLLoadGbr,
            0x7 => Mova,
            0x8 => TstI,
            0x9 => AndI,
            0xA => XorI,
            0xB => OrI,
            0xC => TstB,
            0xD => AndB,
            0xE => XorB,
            _ => OrB,
        },
        0xD => MovLPc,
        0xE => MovI,
        _ => match lo4 {
            0x0 => Fadd,
            0x1 => Fsub,
            0x2 => Fmul,
            0x3 => Fdiv,
            0x4 => FcmpEq,
            0x5 => FcmpGt,
            0x6 => FmovLoadR0,
            0x7 => FmovStoreR0,
            0x8 => FmovLoad,
            0x9 => FmovPop,
            0xA => FmovStore,
            0xB => FmovPush,
            0xC => Fmov,
            0xE => Fmac,
            0xD => match (raw >> 4) & 0xF {
                0x0 => Fsts,
                0x1 => Flds,
                0x2 => Float,
                0x3 => Ftrc,
                0x4 => Fneg,
                0x5 => Fabs,
                0x6 => Fsqrt,
                0x8 => Fldi0,
                0x9 => Fldi1,
                0xA => Fcnvsd,
                0xB => Fcnvds,
                0xE => Fipr,
                0xF => match raw {
                    0xF3FD => Fschg,
                    0xFBFD => Frchg,
                    _ if raw & 0x0300 == 0x0100 => Ftrv,
                    _ => Illegal,
                },
                _ => Illegal,
            },
            _ => Illegal,
        },
    }
}

// ---------------- operand field helpers ----------------

/// Bits 11..8 (usually Rn).
#[must_use]
#[inline]
pub const fn n(raw: u16) -> usize {
    ((raw >> 8) & 0xF) as usize
}

/// Bits 7..4 (usually Rm).
#[must_use]
#[inline]
pub const fn m(raw: u16) -> usize {
    ((raw >> 4) & 0xF) as usize
}

/// Bits 3..0 (4-bit displacement), zero-extended.
#[must_use]
#[inline]
pub const fn d4(raw: u16) -> u32 {
    (raw & 0xF) as u32
}

/// Bits 7..0, zero-extended (displacement or logical immediate).
#[must_use]
#[inline]
pub const fn u8imm(raw: u16) -> u32 {
    (raw & 0xFF) as u32
}

/// Bits 7..0, sign-extended (MOV/ADD/CMP immediate, BT/BF displacement).
#[must_use]
#[inline]
pub const fn s8imm(raw: u16) -> u32 {
    (raw as u8 as i8) as i32 as u32
}

/// Bits 11..0, sign-extended (BRA/BSR displacement).
#[must_use]
#[inline]
pub const fn s12(raw: u16) -> u32 {
    (((raw & 0xFFF) << 4) as i16 >> 4) as i32 as u32
}

/// Bank register index for LDC/STC `Rn_BANK` forms (bits 6..4).
#[must_use]
#[inline]
pub const fn bank(raw: u16) -> usize {
    ((raw >> 4) & 0x7) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spot_checks() {
        assert_eq!(decode(0x0009), Op::Nop);
        assert_eq!(decode(0x0000), Op::Nop);
        assert_eq!(decode(0x0010), Op::Illegal);
        assert_eq!(decode(0x000B), Op::Rts);
        assert_eq!(decode(0x002B), Op::Rte);
        assert_eq!(decode(0x6123), Op::MovRR);
        assert_eq!(decode(0xD10F), Op::MovLPc);
        assert_eq!(decode(0x412B), Op::Jmp);
        assert_eq!(decode(0x410B), Op::Jsr);
        assert_eq!(decode(0x430E), Op::LdcSr);
        assert_eq!(decode(0x41B3), Op::StcLBank); // stc.l R3_BANK,@-R1
        assert_eq!(decode(0x4F22), Op::StsLPr);
        assert_eq!(decode(0x4F26), Op::LdsLPr);
        assert_eq!(decode(0x01C2), Op::StcBank); // stc R4_BANK,R1
        assert_eq!(decode(0xF3FD), Op::Fschg);
        assert_eq!(decode(0xFBFD), Op::Frchg);
        assert_eq!(decode(0xF5FD), Op::Ftrv); // ftrv XMTRX,FV4
        assert_eq!(decode(0xF0ED), Op::Fipr);
        assert_eq!(decode(0xF17D), Op::Illegal); // FSRRA is SH-4A only
        assert_eq!(decode(0xFFFF), Op::Illegal);
        assert_eq!(s12(0x0FFF), 0xFFFF_FFFF);
        assert_eq!(s8imm(0x0080), 0xFFFF_FF80);
    }
}
