//! Block discovery: which steps a block at a given PC contains.
//!
//! A block is straight-line code from one PC. It ends after a step whose instruction branches,
//! writes SR or FPSCR, sleeps, traps, is illegal, or (when FPU is disabled in the key) touches the
//! FPU; it also ends after [`MAX_BLOCK_STEPS`] steps and before any step whose delay slot would
//! fall into the next 4 KiB page. A block therefore lies in one page, and a write to that page is
//! the only thing that can change its code.

use sh4::decode::{Group, Op, decode};

use crate::Key;
use crate::inline::branch_target;

/// Most steps in one block.
pub const MAX_BLOCK_STEPS: usize = 128;

/// One step of a block: an instruction, or a delayed branch together with its slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StepInfo {
    /// PC of the step (of the branch, for a delayed branch).
    pub pc: u32,
    /// The raw opcode at `pc`.
    pub raw: u16,
    /// True for a delayed branch (its slot is part of the step, and costs two cycles).
    pub delayed: bool,
    /// The raw opcode of the delay slot of a delayed branch (0 otherwise).
    pub slot: u16,
}

/// Steps of the block starting at `pc` under `key`, read through `bus`. Empty when `pc` is odd,
/// is not plain memory, or the first step cannot be included.
pub fn discover<B: sh4::Bus>(bus: &mut B, pc: u32, key: Key) -> Vec<StepInfo> {
    discover_with_stops(bus, pc, key, &[])
}

/// Like [`discover`], but stops block discovery before any non-entry PC in `stop_pcs` so the host
/// dispatcher always observes entry to those PCs.
pub fn discover_with_stops<B: sh4::Bus>(bus: &mut B, pc: u32, key: Key, stop_pcs: &[u32]) -> Vec<StepInfo> {
    let mut steps = Vec::new();
    if pc & 1 != 0 {
        return steps;
    }
    let page = pc & !0xFFF;
    let fpu_disabled = key.fpu_disabled();
    let mut at = pc;
    while steps.len() < MAX_BLOCK_STEPS && at.wrapping_sub(page) < 0x1000 {
        if !steps.is_empty() && stop_pcs.contains(&at) {
            break;
        }
        let phys = at & 0x1FFF_FFFF;
        if !bus.is_plain_memory(phys, false) {
            break;
        }
        let raw = bus.read16(phys);
        let op = decode(raw);
        let delayed = is_delayed_branch(op);
        if delayed && at.wrapping_add(2).wrapping_sub(page) >= 0x1000 {
            break;
        }
        let slot = if delayed { bus.read16((at.wrapping_add(2)) & 0x1FFF_FFFF) } else { 0 };
        steps.push(StepInfo { pc: at, raw, delayed, slot });
        if let Some(next) = continuation(op, at, raw, slot, page, fpu_disabled, &steps) {
            if stop_pcs.contains(&next) {
                break;
            }
            at = next;
            continue;
        }
        if ends_block(op, fpu_disabled) {
            break;
        }
        at = at.wrapping_add(2);
    }
    steps
}

/// Branches whose target is taken after the delay slot.
const fn is_delayed_branch(op: Op) -> bool {
    matches!(op, Op::Bra | Op::Bsr | Op::Braf | Op::Bsrf | Op::Jmp | Op::Jsr | Op::Rts | Op::Rte | Op::BtS | Op::BfS)
}

/// Where the block continues after a step that would otherwise end it, when that is known at
/// compile time: the fall-through of BT and BF (their taken side is a side exit), and the static
/// target of BRA and BSR, when it is on the same page and not already in the block (a loop back to
/// the block is left to the native-loop rule, which needs the branch as the last step). The delay
/// slot of BRA or BSR must not end the block (it may change SR or FPSCR, or raise) or change the
/// key (FRCHG and FSCHG). `None` when the block ends after the step.
fn continuation(op: Op, at: u32, raw: u16, slot: u16, page: u32, fpu_disabled: bool, steps: &[StepInfo]) -> Option<u32> {
    match op {
        Op::Bt | Op::Bf => Some(at.wrapping_add(2)),
        Op::Bra | Op::Bsr => {
            let slot_op = decode(slot);
            let continues = !ends_block(slot_op, fpu_disabled) && !matches!(slot_op, Op::Frchg | Op::Fschg);
            let target = branch_target(at, raw, true);
            let same_page = target & !0xFFF == page;
            (continues && same_page && !steps.iter().any(|s| s.pc == target)).then_some(target)
        }
        _ => None,
    }
}

/// Instructions after which a block must end (the step itself is still included).
const fn ends_block(op: Op, fpu_disabled: bool) -> bool {
    op.is_branch()
        || matches!(
            op,
            Op::LdcSr | Op::LdcLSr | Op::LdsFpscr | Op::LdsLFpscr | Op::Sleep | Op::Illegal
        )
        || (fpu_disabled && matches!(op.group(), Group::Fpu))
}
