// SPDX-License-Identifier: GPL-3.0-only
//! Second-tier kernels (`upstream/esp/esp_specialize.h`) against the Rust interpreter: random programs
//! of the shape firmware uses (delay memory in 12-bit halves, few words the host rewrites while they
//! run) must leave the same state image, through every way in and out of the tier: a changed
//! coefficient, words that keep changing, inputs that start to move, state written by the host and a
//! restored image.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use esp_dsp::Esp19;
use esp_native::{Compile, Engine, FRAME_CLOCKS, NativeEsp};

const FRAMES: u32 = 5200;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }

    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }

    fn chance(&mut self, percent: u32) -> bool {
        self.below(100) < percent
    }
}

fn word(op: u32, mem: u32, low: u32) -> u32 {
    ((op & 0x7c) << 16) | ((mem & 0xff) << 10) | (low & 0x3ff)
}

/// Coefficient and shift: a third zero, a third powers of two, as in the firmware's programs.
fn factor(r: &mut Rng) -> u32 {
    let shift = r.below(4) << 8;
    let coef = match r.below(3) {
        0 => 0,
        1 => {
            let p = 1u32 << r.below(8);
            if r.chance(30) {
                p.wrapping_neg() & 0xff
            } else {
                p
            }
        }
        _ => r.below(256),
    };
    shift | coef
}

/// One instruction for `core` at `pc`. The cores share nothing within a frame: separate GRAM slots,
/// coefficient registers and clocks for GRAM access.
fn instruction(r: &mut Rng, core: u32, pc: u32) -> u32 {
    let low = factor(r);
    let mem = r.below(256);
    let gram = 16 + core * 100 + r.below(100);
    let register = core * 3 + r.below(3);
    let register = [register + 3, register - core.min(1) * 3][core as usize];
    let gram_ok = pc % 2 == core;
    match r.below(100) {
        0..=7 => 0,
        8..=39 => word([0x00, 0x04, 0x10, 0x14][r.below(4) as usize], mem, low),
        40..=57 => word(
            [0x08, 0x0c, 0x18, 0x1c, 0x58, 0x5c][r.below(6) as usize],
            mem,
            low,
        ),
        58..=63 if gram_ok => word([0x20, 0x24][r.below(2) as usize], gram, low),
        64..=69 if gram_ok => word([0x28, 0x2c, 0x38, 0x3c][r.below(4) as usize], gram, low),
        70..=73 => word(0x30, mem, (register << 5) | r.below(32)),
        74..=81 => word(0x34, 0xc6 | (r.below(4) << 4), low),
        82..=84 => word(0x34, 0xa0 | (register << 1) | r.below(2), low),
        85..=87 => word([0x40, 0x44, 0x48, 0x4c][r.below(4) as usize], mem, low),
        88..=89 => word(0x50, mem, low),
        90..=94 => word(
            [0x54, 0x60, 0x64, 0x68, 0x6c, 0x78, 0x7c][r.below(7) as usize],
            mem,
            low,
        ),
        95 => word(0x34, 0xc4 | r.below(2) | (r.below(4) << 4), low),
        96 if core == 1 => word(0x34, 0xc7 | (r.below(4) << 4), low),
        97..=98 if core == 1 => word(0x34, 0xcb | (r.below(4) << 4), low),
        99 if core == 1 => word(0x34, 0xcc | (r.below(4) << 4), low),
        96 => word(0x34, 0xca | (r.below(4) << 4), low),
        _ => word(0x00, mem, low),
    }
}

fn program(r: &mut Rng) -> Vec<u32> {
    let mut p = vec![0u32; 2048];
    let idle = r.below(60);
    for core in 0..2u32 {
        for pc in 0..768u32 {
            if !r.chance(idle) {
                p[(core * 1024 + pc) as usize] = instruction(r, core, pc);
            }
            // The coefficient a DMAC takes after a MUL30 is one of its own core's registers.
            let at = (core * 1024 + pc) as usize;
            if pc > 0 && (p[at] >> 10) & 0x1fcf == 0x0dc6 {
                let register = if core == 1 {
                    r.below(3)
                } else {
                    3 + r.below(3)
                };
                if (p[at - 1] >> 16) & 0x7c == 0x30 {
                    p[at] = (p[at] & !0xe0) | (register << 5);
                }
            }
        }
    }
    // The MUL30s of core 1 may take the variable delay offset as well.
    let mut pc = r.below(8);
    let dense = r.chance(50);
    while pc < 768 {
        let mode = [1u32, 2, 2, 3][r.below(4) as usize] << 3;
        for k in 0..5 {
            if pc + k < 768 {
                let field = if k == 0 {
                    mode | r.below(8)
                } else {
                    r.below(32)
                };
                p[(1024 + pc + k) as usize] |= field << 23;
            }
        }
        pc += if dense {
            5 + r.below(3)
        } else {
            5 + r.below(60)
        };
    }
    p
}

struct Pair {
    rust: Esp19,
    native: NativeEsp,
}

impl Pair {
    fn poke(&mut self, index: u16, value: u32) {
        self.rust.write_pmem32(index, value);
        self.native.write_pmem32(index, value);
    }
}

fn run(n: u32) -> (u64, u64, Option<u32>) {
    let mut r = Rng(0x9e37_79b9_7f4a_7c15 ^ u64::from(n).wrapping_mul(0x2545_f491_4f6c_dd1d));
    let p = program(&mut r);
    let mut c = Pair {
        rust: Esp19::new(),
        native: NativeEsp::new(19, Engine::Native, Compile::Synchronous).expect("chip"),
    };
    c.rust.set_external_clock(true);
    c.native.set_external_clock(true);
    c.rust.host_write(0x2003, 0x30);
    c.native.host_write(0x2003, 0x30);
    for (i, &w) in p.iter().enumerate() {
        c.poke(i as u16, w);
    }
    let quiet_input = r.chance(50);
    let steady: Vec<u16> = (0..3)
        .map(|_| (r.below(2) * 1024 + r.below(750)) as u16)
        .collect();
    let once = (r.below(2) * 1024 + r.below(750)) as u16;
    let mut mismatch = None;
    for frame in 0..FRAMES {
        match frame {
            // A few words change regularly from here on: first they invalidate, then they are live.
            2400..=3600 if frame % 60 == 0 => {
                for &i in &steady {
                    let w = p[usize::from(i)];
                    if (w >> 16) & 0x7c < 0x20 && w != 0 {
                        c.poke(i, (w & !0x3ff) | factor(&mut r));
                    }
                }
            }
            1900 if n % 3 == 0 => {
                let w = p[usize::from(once)];
                if (w >> 16) & 0x7c < 0x20 && w != 0 {
                    c.poke(once, (w & !0x3ff) | factor(&mut r));
                }
            }
            1500 => {
                let v = (r.next() & 0xff_ffff) as i32 - 0x80_0000;
                c.rust.write_iram((n % 2) as usize, v, 77);
                c.native.write_iram(n % 2, v, 77);
            }
            1700 if n % 4 == 1 => {
                let image = c.native.export_image();
                c.native.import_image(&image).expect("image");
            }
            _ => {}
        }
        c.rust.run_program(FRAME_CLOCKS);
        c.native.run_program(FRAME_CLOCKS);
        for k in 0..4u8 {
            let v = if quiet_input && frame < 1600 {
                0
            } else {
                (r.next() & 0xff_ffff) as i32 - 0x80_0000
            };
            c.rust.write_gram(v, 0x20 + 2 * k);
            c.native.write_gram(v, 0x20 + 2 * k);
        }
        c.rust.sync();
        c.native.sync();
        drop(c.rust.drain_dint_edges());
        c.native.drain_dint_edges();
        if (frame % 256 == 255 || frame == 1100 || frame == 1501 || (frame > 1085 && frame < 1100))
            && c.rust.export_image() != c.native.export_image()
        {
            mismatch = Some(frame);
            if std::env::var_os("ESP_SECOND_TIER_DIFF").is_some() {
                let (a, b) = (c.rust.export_image(), c.native.export_image());
                let at: Vec<_> = (0..a.len()).filter(|&i| a[i] != b[i]).take(24).collect();
                eprintln!("program {n} frame {frame} of {} bytes: {at:?}", a.len());
                eprintln!("{:?}", at.iter().map(|&i| (a[i], b[i])).collect::<Vec<_>>());
            }
            break;
        }
    }
    let s = c.native.statistics();
    (s.specialized, s.specialized_compiles, mismatch)
}

#[test]
fn second_tier_matches_the_interpreter() {
    let count: u32 = std::env::var("ESP_SECOND_TIER_PROGRAMS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(100);
    let (next, programs, frames, compiles) = (
        AtomicU32::new(0),
        AtomicU32::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    );
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get().div_ceil(2));
    let diverged = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let n = next.fetch_add(1, Ordering::Relaxed);
                    if n >= count {
                        return;
                    }
                    let (specialized, compiled, mismatch) = run(n);
                    programs.fetch_add(u32::from(specialized > 0), Ordering::Relaxed);
                    frames.fetch_add(specialized, Ordering::Relaxed);
                    compiles.fetch_add(compiled, Ordering::Relaxed);
                    if let Some(frame) = mismatch {
                        diverged.lock().expect("lock").push((n, frame));
                    }
                }
            });
        }
    });
    let (programs, frames, compiles) = (
        programs.into_inner(),
        frames.into_inner(),
        compiles.into_inner(),
    );
    let diverged = diverged.into_inner().expect("lock");
    eprintln!(
        "second tier: {count} programs, {programs} specialised, {frames} frames, {compiles} compiles"
    );
    assert!(
        diverged.is_empty(),
        "programs diverge from the interpreter (program, frame): {diverged:?}"
    );
    // Only x86-64 has the second tier: elsewhere the programs above ran on the first one.
    assert!(
        cfg!(not(target_arch = "x86_64")) || programs > count / 2,
        "only {programs} of {count} programs ran on the second tier"
    );
}
