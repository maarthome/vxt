//! The hand-written SH-4 JIT backend (dynasm): a run is one native call through the entry stub, and
//! guest registers stay in fixed host registers for the whole run. Code generation exists for arm64
//! and x86-64 only.

#[cfg(target_arch = "aarch64")]
pub(crate) mod a64;
pub(crate) mod arena;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) mod emit;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) mod lower;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) mod lower_fp;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) mod lower_mem;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod region;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) mod regmap;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[cfg_attr(target_arch = "aarch64", allow(dead_code, reason = "every arm64 home is a host register"))]
pub(crate) mod places;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) mod stubs;
#[cfg(target_arch = "x86_64")]
pub(crate) mod x64;

use std::cell::Cell;

use arena::Arena;
use sh4::decode::Op;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) use stubs::Stubs;

use crate::inline::Mode;

/// Whether the backend can run on this host: code generation exists for arm64 and x86-64, and the
/// arena maps executable memory on macOS, Linux and Windows.
pub(crate) const SUPPORTED: bool = cfg!(all(
    any(target_arch = "aarch64", target_arch = "x86_64"),
    any(target_os = "macos", target_os = "linux", target_os = "android", windows)
));

#[cfg(test)]
thread_local! {
    /// Test switch: compile without the RAM-check tracking (every access checks its address alone).
    pub(crate) static NO_HOIST: Cell<bool> = const { Cell::new(false) };
    /// Test switch: helper calls save and reload every pinned register, whatever the footprint.
    pub(crate) static NO_NARROW: Cell<bool> = const { Cell::new(false) };
    /// Test switch: setting up the backend fails, as it does when the host gives no executable
    /// memory.
    pub(crate) static SETUP_FAILS: Cell<bool> = const { Cell::new(false) };
}

/// Whether the hand-written backend emits `op` inline in `mode`: the branches (BT, BF, BT/S, BF/S,
/// BRA, BSR, BRAF, BSRF, JMP, JSR, RTS), the integer instructions without a memory access that
/// `inline::plan` runs inline (STC SR only in privileged mode, where it does not raise), its
/// integer loads and stores (the SSR, SPC, VBR, DBR and SGR moves only in privileged mode), and its
/// FPU instructions: the single-precision arithmetic, conversions, FR moves, LDS/STS FPUL and the
/// FMOV family with the FPU enabled and FPSCR.PR clear; LDS/STS FPSCR, LDS.L/STS.L FPSCR and FPUL,
/// FRCHG and FSCHG with the FPU enabled, whatever PR is. This is the set `inline::plan` runs
/// inline (`inline::supported`'s, plus FRCHG and FSCHG, which `plan` admits itself). A step whose
/// plan holds any other instruction runs on the helper.
/// `lower::simple` (and `lower_fp::simple` through it) has an arm for every instruction here that
/// is neither a branch nor a memory instruction, and `lower_mem` (and `lower_fp`) for every memory
/// instruction.
#[allow(clippy::too_many_lines, reason = "flat opcode list; the arms are the table")]
pub(crate) fn lowered(op: Op, mode: Mode) -> bool {
    match op {
        Op::Bt
        | Op::Bf
        | Op::BtS
        | Op::BfS
        | Op::Bra
        | Op::Bsr
        | Op::Braf
        | Op::Bsrf
        | Op::Jmp
        | Op::Jsr
        | Op::Rts
        | Op::Nop
        | Op::MovRR
        | Op::MovI
        | Op::Mova
        | Op::AddI
        | Op::Add
        | Op::Sub
        | Op::And
        | Op::Or
        | Op::Xor
        | Op::AndI
        | Op::OrI
        | Op::XorI
        | Op::Neg
        | Op::Not
        | Op::ExtsB
        | Op::ExtsW
        | Op::ExtuB
        | Op::ExtuW
        | Op::SwapB
        | Op::SwapW
        | Op::Xtrct
        | Op::Movt
        | Op::Dt
        | Op::Tst
        | Op::TstI
        | Op::CmpEq
        | Op::CmpEqI
        | Op::CmpHs
        | Op::CmpHi
        | Op::CmpGe
        | Op::CmpGt
        | Op::CmpPz
        | Op::CmpPl
        | Op::Shll
        | Op::Shal
        | Op::Shlr
        | Op::Shar
        | Op::Rotl
        | Op::Rotr
        | Op::Rotcl
        | Op::Rotcr
        | Op::Shll2
        | Op::Shll8
        | Op::Shll16
        | Op::Shlr2
        | Op::Shlr8
        | Op::Shlr16
        | Op::Shad
        | Op::Shld
        | Op::MulL
        | Op::MulsW
        | Op::MuluW
        | Op::Dmuls
        | Op::Dmulu
        | Op::Div0u
        | Op::Div0s
        | Op::Div1
        | Op::LdsMach
        | Op::LdsMacl
        | Op::LdsPr
        | Op::StsMach
        | Op::StsMacl
        | Op::StsPr
        | Op::MovLPc
        | Op::MovWPc
        | Op::MovBLoad
        | Op::MovWLoad
        | Op::MovLLoad
        | Op::MovBLoadDisp
        | Op::MovWLoadDisp
        | Op::MovLLoadDisp
        | Op::MovBLoadR0
        | Op::MovWLoadR0
        | Op::MovLLoadR0
        | Op::MovBLoadGbr
        | Op::MovWLoadGbr
        | Op::MovLLoadGbr
        | Op::MovBStore
        | Op::MovWStore
        | Op::MovLStore
        | Op::MovBStoreDisp
        | Op::MovWStoreDisp
        | Op::MovLStoreDisp
        | Op::MovBStoreR0
        | Op::MovWStoreR0
        | Op::MovLStoreR0
        | Op::MovBStoreGbr
        | Op::MovWStoreGbr
        | Op::MovLStoreGbr
        | Op::MovBPush
        | Op::MovWPush
        | Op::MovLPush
        | Op::MovBPop
        | Op::MovWPop
        | Op::MovLPop
        | Op::LdsLPr
        | Op::StsLPr
        | Op::LdsLMach
        | Op::LdsLMacl
        | Op::StsLMach
        | Op::StsLMacl
        | Op::LdcLGbr
        | Op::StcLGbr => true,
        Op::Fadd
        | Op::Fsub
        | Op::Fmul
        | Op::Fdiv
        | Op::Fmac
        | Op::FcmpEq
        | Op::FcmpGt
        | Op::Fabs
        | Op::Fneg
        | Op::Fldi0
        | Op::Fldi1
        | Op::Flds
        | Op::Fsts
        | Op::Float
        | Op::Ftrc
        | Op::LdsFpul
        | Op::StsFpul
        | Op::Fmov
        | Op::FmovLoad
        | Op::FmovStore
        | Op::FmovPop
        | Op::FmovPush
        | Op::FmovLoadR0
        | Op::FmovStoreR0 => mode.fpu,
        // Only the x86-64 emitter has it.
        Op::Fipr => mode.fpu && cfg!(target_arch = "x86_64"),
        // FRCHG and FSCHG: `inline::plan` runs them inline outside of `supported`.
        Op::LdsFpscr
        | Op::StsFpscr
        | Op::LdsLFpscr
        | Op::StsLFpscr
        | Op::LdsLFpul
        | Op::StsLFpul
        | Op::Frchg
        | Op::Fschg => !mode.fd,
        Op::StcSr
        | Op::LdcLSsr
        | Op::LdcLSpc
        | Op::LdcLVbr
        | Op::LdcLDbr
        | Op::StcLSsr
        | Op::StcLSpc
        | Op::StcLVbr
        | Op::StcLDbr
        | Op::StcLSgr => mode.md,
        _ => false,
    }
}

/// A region's fragment, generated but not published.
pub(crate) struct HandCode {
    /// The machine code (position-independent, no relocations, unless compiled with profile
    /// counters, whose address it holds).
    pub bytes: Vec<u8>,
    /// The alignment the code needs in the arena.
    pub align: usize,
    /// The kind of each profile counter site (`codegen::SITE_*`), counted with or without counters.
    pub kinds: Vec<u8>,
    /// The offset of each unit's head in `bytes`; unit 0's is 0.
    pub heads: Vec<usize>,
    /// The profile counters the code increments (empty without them). The code holds their address:
    /// they must live as long as it.
    pub counters: Box<[Cell<u64>]>,
}

/// The `Jit`'s state for the hand-written backend: the entry stub and where the synchronous path
/// publishes its fragments.
pub(crate) struct HandState {
    /// The published stubs (in `stub_arena`).
    pub stubs: Stubs,
    /// Holds the stubs, in one page (see `Arena::for_stubs`). Never flushed: the stubs live as long
    /// as the `Jit`.
    #[allow(dead_code, reason = "never read: it keeps the stubs' memory mapped")]
    pub stub_arena: Arena,
    /// Fragments compiled on the emulation thread. Replaced on flush, after every entry that points
    /// into it is gone.
    pub arena: Arena,
}

impl HandState {
    /// The stubs in a new arena, and an empty arena for fragments.
    pub(crate) fn new() -> Result<HandState, String> {
        #[cfg(test)]
        if SETUP_FAILS.get() {
            return Err("the hand-written backend's setup failed (test switch)".to_owned());
        }
        let mut stub_arena = Arena::for_stubs()?;
        let stubs = Stubs::new(&mut stub_arena)?;
        Ok(HandState { stubs, stub_arena, arena: Arena::new()? })
    }
}

/// Generate the fragment of `region` (see `region::compile`).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) fn compile_region(
    region: &crate::Region,
    hot: Option<u64>,
    profile: bool,
    block_timing: bool,
) -> Result<HandCode, String> {
    region::compile(region, hot, profile, block_timing)
}

/// No code generation on this architecture.
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) fn compile_region(
    _region: &crate::Region,
    _hot: Option<u64>,
    _profile: bool,
    _block_timing: bool,
) -> Result<HandCode, String> {
    Err("the hand-written backend does not support this architecture".to_owned())
}

/// The stubs, on an architecture without code generation: they cannot be made.
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) struct Stubs {
    /// The entry stub: a `BlockFn`.
    pub entry: usize,
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
impl Stubs {
    pub(crate) fn new(_arena: &mut Arena) -> Result<Stubs, String> {
        Err("the hand-written backend does not support this architecture".to_owned())
    }
}
