//! Saved block code: the machine code of a compiled region with its relocations, in a form that can
//! be defined again in a later module without running Cranelift's backend.
//!
//! Only code whose every relocation is a call to the step helper can be saved. Its relocations are
//! all absolute 8-byte addresses, so the saved form records only the offset, the kind and the
//! addend, and the helper's address is filled in when the code is defined again.

use cranelift_codegen::binemit::Reloc;
use cranelift_module::{FuncId, Linkage, Module, ModuleReloc, ModuleRelocTarget};

use crate::codegen::{self, BlockCode};

/// The relocation kinds saved code may hold: exactly the kinds a call to the step helper produces
/// on the host (absolute 8-byte addresses for the non-colocated call on 64-bit hosts).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelocKind {
    /// Absolute 8-byte address.
    Abs8 = 1,
}

impl RelocKind {
    /// The number of bytes of the field the relocation writes.
    #[must_use]
    pub fn width(self) -> u64 {
        match self {
            Self::Abs8 => 8,
        }
    }

    /// The kind of a Cranelift relocation, when saved code may hold it.
    #[must_use]
    pub fn from_cranelift(r: Reloc) -> Option<Self> {
        match r {
            Reloc::Abs8 => Some(Self::Abs8),
            _ => None,
        }
    }

    /// The Cranelift relocation of this kind.
    #[must_use]
    pub fn to_cranelift(self) -> Reloc {
        match self {
            Self::Abs8 => Reloc::Abs8,
        }
    }

    /// The kind with the byte `b`, as the saved form stores it.
    #[must_use]
    pub fn from_u8(b: u8) -> Option<Self> {
        match b {
            1 => Some(Self::Abs8),
            _ => None,
        }
    }
}

/// A relocation of saved code: a call to the step helper at `offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedReloc {
    /// Offset of the relocated field in the code.
    pub offset: u32,
    /// The kind of the relocation.
    pub kind: RelocKind,
    /// The addend of the relocation.
    pub addend: i64,
}

/// A compiled region's code and its relocations, as [`to_saved`] takes them out of a module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedCode {
    /// The alignment the code was generated with (see [`BlockCode::alignment`]).
    pub alignment: u64,
    /// The machine code.
    pub bytes: Vec<u8>,
    /// The relocations, all calls to the step helper.
    pub relocs: Vec<SavedReloc>,
}

/// The saved form of `code`, whose relocations must all target `helper` and be of a kind
/// [`RelocKind`] holds. `None` otherwise.
#[must_use]
pub fn to_saved(code: &BlockCode, helper: FuncId) -> Option<SavedCode> {
    let relocs = code
        .relocs
        .iter()
        .map(|r| {
            let ModuleRelocTarget::User { namespace: 0, index } = r.name else { return None };
            if index != helper.as_u32() {
                return None;
            }
            Some(SavedReloc { offset: r.offset, kind: RelocKind::from_cranelift(r.kind)?, addend: r.addend })
        })
        .collect::<Option<Vec<_>>>()?;
    Some(SavedCode { alignment: code.alignment, bytes: code.bytes.clone(), relocs })
}

/// Define the saved code as the function `name` in `module`, with its helper calls bound to
/// `helper` of this module. Defined, not finalized.
///
/// # Errors
/// Fails if the name cannot be declared or the module rejects the definition.
pub(crate) fn define_saved(
    module: &mut cranelift_jit::JITModule,
    helper: FuncId,
    name: &str,
    code: &SavedCode,
) -> Result<FuncId, String> {
    let sig = codegen::block_signature(module);
    let func = module.declare_function(name, Linkage::Local, &sig).map_err(|e| e.to_string())?;
    let target = ModuleRelocTarget::user(0, helper.as_u32());
    let relocs: Vec<ModuleReloc> = code
        .relocs
        .iter()
        .map(|r| ModuleReloc { offset: r.offset, kind: r.kind.to_cranelift(), name: target.clone(), addend: r.addend })
        .collect();
    module.define_function_bytes(func, code.alignment, &code.bytes, &relocs).map_err(|e| e.to_string())?;
    Ok(func)
}

#[cfg(test)]
mod tests {
    use cranelift_codegen::ir::LibCall;
    use cranelift_jit::JITModule;
    use cranelift_module::Module;

    use super::*;
    use crate::Key;
    use crate::codegen::{compile_region, compile_region_code, helper_signature, new_module};
    use crate::discover::discover;
    use crate::region::Region;
    use crate::tests::{TestBus, alu_loop_program, delayed_branch_program, start_state};

    /// The one-unit region of `program` at its entry, under the start state's key.
    fn block(program: &[(u32, Vec<u16>)]) -> Region {
        let (cpu, mut bus) = start_state(program, &|_, _: &mut TestBus| {});
        let key = Key::of_cpu(&cpu);
        Region::single(cpu.pc, key, discover(&mut bus, cpu.pc, key))
    }

    /// A program with a step the inline code does not handle (SLEEP), so its code calls the helper.
    fn helper_program() -> Vec<u16> {
        vec![
            0xE001, // mov #1,r0
            0x001B, // sleep (a helper step)
            0x7001, // add #1,r0
            0xAFFC, // bra self
            0x0009, // nop
        ]
    }

    fn programs() -> Vec<Region> {
        vec![
            block(&[(0x1_0000, alu_loop_program())]),
            block(&[(0x1_0000, delayed_branch_program())]),
            block(&[(0x1_0000, helper_program())]),
        ]
    }

    fn relocs_as_tuples(code: &BlockCode) -> Vec<(u32, Reloc, i64)> {
        code.relocs.iter().map(|r| (r.offset, r.kind, r.addend)).collect()
    }

    /// The `len` bytes at the finalized function `func` of `module`.
    fn finalized_bytes(module: &mut JITModule, func: FuncId, len: usize) -> Vec<u8> {
        module.finalize_definitions().expect("finalize");
        let ptr = module.get_finalized_function(func);
        // SAFETY: `ptr` is the entry of a finalized function of `module`, which stays mapped while the
        // module lives, and `len` is that function's code length, so the `len` bytes are readable.
        unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec()
    }

    #[test]
    fn compiling_twice_gives_the_same_code() {
        for region in programs() {
            let (mut a, ha) = new_module().expect("module");
            let (mut b, hb) = new_module().expect("module");
            let ca = compile_region_code(&mut a, ha, "f", &region, None, false, true).expect("compile");
            let cb = compile_region_code(&mut b, hb, "f", &region, None, false, true).expect("compile");
            assert_eq!(ca.bytes, cb.bytes);
            assert_eq!(ca.alignment, cb.alignment);
            assert_eq!(relocs_as_tuples(&ca), relocs_as_tuples(&cb));
        }
    }

    #[test]
    fn saved_relocations_all_target_the_helper() {
        let region = block(&[(0x1_0000, helper_program())]);
        let (mut module, helper) = new_module().expect("module");
        let code = compile_region_code(&mut module, helper, "f", &region, None, false, true).expect("compile");
        let saved = to_saved(&code, helper).expect("every relocation is a helper call");
        assert_eq!(saved.relocs.len(), code.relocs.len());
        assert!(!saved.relocs.is_empty());
        assert_eq!(saved.bytes, code.bytes);
    }

    #[test]
    fn relocations_to_other_targets_are_not_saved() {
        let region = block(&[(0x1_0000, helper_program())]);
        let (mut module, helper) = new_module().expect("module");
        let mut code = compile_region_code(&mut module, helper, "f", &region, None, false, true).expect("compile");
        let sig = helper_signature(&module);
        let other = module.declare_function("other", Linkage::Import, &sig).expect("declare");
        assert_ne!(other, helper);
        code.relocs[0].name = ModuleRelocTarget::user(0, other.as_u32());
        assert!(to_saved(&code, helper).is_none());
    }

    #[test]
    fn relocations_of_other_kinds_or_targets_are_not_saved() {
        let region = block(&[(0x1_0000, helper_program())]);
        let fresh = || {
            let (mut module, helper) = new_module().expect("module");
            let code = compile_region_code(&mut module, helper, "f", &region, None, false, true).expect("compile");
            (code, helper)
        };
        let (mut lib, helper) = fresh();
        lib.relocs[0].name = ModuleRelocTarget::LibCall(LibCall::Probestack);
        assert!(to_saved(&lib, helper).is_none());
        let (mut kind, helper) = fresh();
        kind.relocs[0].kind = Reloc::Abs4;
        assert!(to_saved(&kind, helper).is_none());
    }

    #[test]
    fn defined_saved_code_equals_the_compiled_function() {
        for region in programs() {
            // Module A: the compiled function, defined by `compile_region`.
            let (mut ma, ha) = new_module().expect("module");
            let fa = compile_region(&mut ma, ha, "f", &region, None, false, true).expect("compile");
            // Module C: the code generated and saved; module B, fresh, defines it.
            let (mut mc, hc) = new_module().expect("module");
            let code = compile_region_code(&mut mc, hc, "f", &region, None, false, true).expect("compile");
            let len = code.bytes.len();
            let saved = to_saved(&code, hc).expect("saved");
            let (mut mb, hb) = new_module().expect("module");
            let fb = define_saved(&mut mb, hb, "f", &saved).expect("define");
            assert_eq!(finalized_bytes(&mut ma, fa.func, len), finalized_bytes(&mut mb, fb, len));
        }
    }

    #[test]
    fn relocation_kinds_round_trip() {
        assert_eq!(RelocKind::from_u8(RelocKind::Abs8 as u8), Some(RelocKind::Abs8));
        assert_eq!(RelocKind::from_cranelift(RelocKind::Abs8.to_cranelift()), Some(RelocKind::Abs8));
        assert_eq!(RelocKind::from_u8(0), None);
    }
}
