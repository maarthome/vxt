//! Time the emulator running flat out on factory patches under a heavy load of held notes.
//!
//! ```text
//! cargo run --release -p vxt-engine --example load_bench -- <package.zip> <cache-dir> <patches> <notes> [--passes=N] [--secs=N] [--dsp-time] [--no-skip] [--hot] [--dis=HEX:COUNT]
//! ```
//!
//! `patches` is a comma-separated list of factory patches (1..=384) or `first-last/step`. The whole
//! list is played once to compile the code and then `--passes` times (default once), of which each patch's best is reported. On each patch the
//! notes are held for four emulated seconds, one second after the change; the last three seconds
//! (`--secs`) are timed. Prints host milliseconds per emulated second and the skipped share for each patch, and the
//! SHA-256 of all audio, which depends only on the emulation (compiles run on this thread).
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "bench arithmetic"
)]

use std::path::Path;
use std::time::Instant;

use machine::Machine;
use machine::dsp::{CPU_HZ, DspEngine};
use sha2::{Digest, Sha256};

const NOTES: [u8; 24] = [
    36, 48, 55, 60, 64, 67, 71, 74, 76, 79, 83, 86, 88, 91, 95, 96, 43, 52, 57, 62, 69, 72, 81, 84,
];

fn patches(spec: &str) -> Vec<usize> {
    if let Some((range, step)) = spec.split_once('/') {
        let (a, b) = range.split_once('-').expect("first-last/step");
        return (a.parse().expect("first")..=b.parse().expect("last"))
            .step_by(step.parse().expect("step"))
            .collect();
    }
    spec.split(',')
        .map(|p| p.parse().expect("patch number"))
        .collect()
}

fn run(m: &mut Machine, secs: f64, out: &mut Vec<u8>) {
    let end = m.cycles + (secs * CPU_HZ as f64) as u64;
    while m.cycles < end {
        m.run_cycles((m.cycles + CPU_HZ / 200).min(end));
        for [l, r] in m.board.dsp.take_capture() {
            out.extend(l.to_le_bytes());
            out.extend(r.to_le_bytes());
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 4 {
        eprintln!(
            "usage: load_bench <package.zip> <cache-dir> <patches> <notes> [--passes=N] [--secs=N] [--dsp-time] [--no-skip] [--hot] [--dis=HEX:COUNT]"
        );
        std::process::exit(2);
    }
    let flag = |name: &str| args.iter().any(|a| a == name);
    let list = patches(&args[2]);
    let count: usize = args[3].parse().expect("notes");

    let secs: f64 = args
        .iter()
        .find_map(|a| a.strip_prefix("--secs="))
        .map_or(3.0, |s| s.parse().expect("seconds"));

    let passes: usize = args
        .iter()
        .find_map(|a| a.strip_prefix("--passes="))
        .map_or(1, |s| s.parse().expect("passes"));
    let mut best = vec![(f64::INFINITY, String::new()); list.len()];

    let hash = vxt_engine::cache::hash_file(Path::new(&args[0])).expect("hash package");
    let snap = vxt_engine::cache::snapshot_path(Path::new(&args[1]), &hash);
    let mut m = vxt_engine::cache::load_snapshot(&snap, &hash)
        .unwrap_or_else(|e| panic!("no boot snapshot at {}: {e}", snap.display()));
    m.idle_profile = false;
    m.idle_skip = !flag("--no-skip");
    m.set_block_timing(true);
    m.enable_jit().expect("JIT");
    m.set_jit_async(false).expect("JIT on this thread");
    m.board.dsp_enabled = true;
    m.board.dsp.set_engine(DspEngine::Native);
    m.board.dsp.time_program = flag("--dsp-time");
    m.board.irl_sources.clear();
    vxt_engine::setup::enable_audio(&mut m, vxt_engine::setup::AUDIO_PERIOD_CYCLES);

    let mut sha = Sha256::new();
    let mut out = Vec::new();
    for pass in 0..=passes {
        println!("pass {}", pass + 1);
        if pass == 1 && flag("--hot") {
            m.hot = Some(std::collections::HashMap::new());
        }
        for (i, &n) in list.iter().enumerate() {
            let (bank, program) = (((n - 1) / 128) as u8, ((n - 1) % 128) as u8);
            m.board
                .soc
                .serial_rx_push(1, &[0xb0, 0, 87, 0x20, bank, 0xc0, program]);
            run(&mut m, 1.0, &mut out);
            for &note in &NOTES[..count] {
                m.board.soc.serial_rx_push(1, &[0x90, note, 100]);
            }
            run(&mut m, 1.0, &mut out);
            let (skipped, cycles, jit) = (
                m.skipped_cycles,
                m.cycles,
                m.jit_stats().unwrap_or_default(),
            );
            let dsp = m.board.dsp.cost().run_time;
            if pass == passes {
                println!("timing {n}");
            }
            #[cfg(feature = "profiling")]
            let before = (m.dispatch, m.jit_stats().unwrap_or_default(), m.idle.stats);
            let t = Instant::now();
            run(&mut m, secs, &mut out);
            let ms = t.elapsed().as_secs_f64() * 1e3 / secs;
            // Outside the timed part.
            sha.update(&out);
            out.clear();
            for &note in &NOTES[..count] {
                m.board.soc.serial_rx_push(1, &[0x80, note, 0]);
            }
            #[cfg(feature = "profiling")]
            if pass == 1 {
                println!(
                    "before {before:#?}\nafter {:#?}",
                    (m.dispatch, m.jit_stats().unwrap_or_default(), m.idle.stats)
                );
            }
            if pass > 0 {
                let skip = (m.skipped_cycles - skipped) as f64 * 100.0 / (m.cycles - cycles) as f64;
                let dsp = (m.board.dsp.cost().run_time - dsp).as_secs_f64() * 1e3 / secs;
                let now = m.jit_stats().unwrap_or_default();
                if ms < best[i].0 {
                    let runs = (now.runs - jit.runs) as f64 / secs / 1e3;
                    let steps = (now.block_steps - jit.block_steps) as f64 / secs / 1e6;
                    let text = format!(
                        "effects chip {dsp:5.1}  skip {skip:5.1} %  runs {runs:5.0} k/s  steps {steps:5.1} M/s  compiled +{}",
                        now.compiled - jit.compiled
                    );
                    best[i] = (ms, text);
                }
            }
        }
    }
    for (n, (ms, text)) in list.iter().zip(&best) {
        println!("patch {n:3}: {ms:6.1} ms/s  {text}");
    }
    for spec in args.iter().filter_map(|a| a.strip_prefix("--dis=")) {
        let (pc, n) = spec.split_once(':').expect("--dis=HEX:COUNT");
        let pc = u32::from_str_radix(pc, 16).expect("hex address");
        for i in 0..n.parse::<u32>().expect("count") {
            let at = pc + 2 * i;
            let op = sh4::Bus::read16(&mut m.board, at & 0x1FFF_FFFF);
            println!("{at:08x}: {op:04x}  {}", sh4::disassemble(op, at));
        }
        println!();
    }
    if let Some(hot) = m.hot.take() {
        // Guest PCs sampled every `HOT_PERIOD` executed steps, in 64-byte groups.
        let all: u64 = hot.values().sum();
        let mut groups = std::collections::HashMap::<u32, u64>::new();
        for (pc, n) in hot {
            *groups.entry(pc & !63).or_default() += n;
        }
        let mut ranked: Vec<_> = groups.into_iter().collect();
        ranked.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        for (pc, n) in ranked.iter().take(40) {
            println!("  pc {pc:08x}  {:5.2} %", *n as f64 * 100.0 / all as f64);
        }
    }
    if flag("--hot") {
        println!("idle {:?}\njit {:?}", m.idle.stats, m.jit_stats());
    }
    let hex: String = sha
        .finalize()
        .iter()
        .take(12)
        .map(|b| format!("{b:02x}"))
        .collect();
    let worst = best.iter().map(|b| b.0).fold(0.0, f64::max);
    let mean = best.iter().map(|b| b.0).sum::<f64>() / list.len() as f64;
    println!("mean {mean:.1} ms/s, worst {worst:.1} ms/s, audio {hex}");
}
