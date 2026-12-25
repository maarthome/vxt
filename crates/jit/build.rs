//! Hashes the sources of this crate and of the `sh4` core, and the version of the compiler, into
//! `SH4_JIT_SOURCE_HASH`, which the code cache key includes: a change to code generation or to the
//! steps it compiles changes the hash, and so does a compiler upgrade, which may move the fields of
//! `repr(Rust)` structs that compiled code addresses by offset.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

fn main() {
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set"));
    let crates = manifest.parent().expect("the crate lives in the crates directory").to_path_buf();
    let dirs = [manifest.join("src"), crates.join("sh4").join("src")];
    let mut files = Vec::new();
    for dir in &dirs {
        collect(dir, &crates, &mut files);
    }
    files.sort();
    let mut hash = FNV_OFFSET;
    hash = update(hash, &rustc_version());
    for (rel, path) in &files {
        hash = update(hash, rel.as_bytes());
        hash = update(hash, &fs::read(path).expect("source file is readable"));
    }
    println!("cargo:rustc-env=SH4_JIT_SOURCE_HASH={hash:016x}");
    for dir in &dirs {
        println!("cargo:rerun-if-changed={}", dir.display());
    }
}

/// The output of `$RUSTC -vV` (the compiler the build uses, `rustc` when unset). A marker when the
/// command fails: the build goes on, and the hash then differs from a build that knows the version.
fn rustc_version() -> Vec<u8> {
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    match Command::new(rustc).arg("-vV").output() {
        Ok(out) if out.status.success() => out.stdout,
        _ => b"rustc -vV unavailable".to_vec(),
    }
}

/// The `.rs` files under `dir`, with their paths relative to `base` (with `/` separators).
fn collect(dir: &Path, base: &Path, out: &mut Vec<(String, PathBuf)>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect(&path, base, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            let rel = path.strip_prefix(base).unwrap_or(&path).to_string_lossy().replace('\\', "/");
            out.push((rel, path));
        }
    }
}

fn update(hash: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(hash, |h, &b| (h ^ u64::from(b)).wrapping_mul(FNV_PRIME))
}
