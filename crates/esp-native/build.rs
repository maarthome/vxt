// SPDX-License-Identifier: GPL-3.0-only
//! Builds gearmulator's ESP sources (vendored under `upstream/`), asmjit (vendored under
//! `upstream/asmjit`) and the C ABI shim (`shim/`) into one static library.

use std::fs;
use std::path::{Path, PathBuf};

fn collect_cpp(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_cpp(&path, out);
        } else if path.extension().is_some_and(|e| e == "cpp") {
            out.push(path);
        }
    }
}

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let upstream = root.join("upstream");
    let asmjit_src = upstream.join("asmjit").join("src");

    let mut sources = vec![upstream.join("esp").join("esp.cpp"), root.join("shim").join("esp_native.cpp")];
    collect_cpp(&asmjit_src.join("asmjit"), &mut sources);
    sources.sort();

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .include(&upstream)
        .include(&asmjit_src)
        .include(root.join("shim"))
        .define("ASMJIT_STATIC", None)
        .warnings(false);
    // `cc` never defines NDEBUG, and without it asmjit checks its whole register assignment at every
    // step of an allocation: a sixth of the emulator's time while patches change.
    if std::env::var_os("CARGO_CFG_DEBUG_ASSERTIONS").is_none() {
        build.define("NDEBUG", None);
        // Leaves out the listings (`ESP_JIT_DUMP`), for which asmjit formats a name for every register.
        build.define("ASMJIT_NO_LOGGING", None);
    }
    for file in &sources {
        build.file(file);
    }
    build.compile("esp_native");

    println!("cargo:rerun-if-changed=shim");
    println!("cargo:rerun-if-changed=upstream");
    println!("cargo:rerun-if-changed=build.rs");
}
