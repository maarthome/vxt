//! Arpeggio `DT1` `SysEx` edits land in the emulated V-Synth XT's RAM exactly where
//! `SynthState::read_from_machine` reads them back.
//!
//! Needs the user's own firmware snapshot, which is not in the repository, so the test reads its
//! path from `VXT_ARP_SNAP` (a sealed `*-v7-sealed.snap` cache file of the V-Synth XT OS 2.02 boot)
//! and prints a note and passes when the variable is unset or the build is a debug build.
//!
//! Run with `VXT_ARP_SNAP=/path/to/xxxx-v7-sealed.snap cargo test --release -p vxt-engine --test arp -- --nocapture`.

use std::path::{Path, PathBuf};

use machine::Machine;
use vxt_engine::cache;
use vxt_engine::setup;
use vxt_engine::synth_state::{
    ArpState, SynthState, addr_arp_common, addr_arp_line, addr_arp_step, dt1_biased, dt1_nib2,
    dt1_u7, sysex_dt1,
};

const CPU_HZ: u64 = machine::dsp::CPU_HZ;
/// Emulated time per run chunk: 20 ms.
const CHUNK_CYCLES: u64 = CPU_HZ / 50;

fn boot_machine(snap: &Path) -> Machine {
    let hash = snap
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.split('-').next())
        .expect("snapshot file name starts with its hash");
    let mut m = cache::load_snapshot(snap, hash).expect("snapshot loads");
    m.idle_skip = true;
    m.idle_profile = false;
    m.enable_jit().expect("JIT");
    m.set_jit_async(false).expect("JIT sync");
    m.board.dsp_enabled = true;
    m.board.dsp.set_engine(machine::dsp::DspEngine::Native);
    m.board.irl_sources.clear();
    setup::enable_audio(&mut m, setup::AUDIO_PERIOD_CYCLES);
    m
}

fn run_ms(m: &mut Machine, ms: u64) {
    let end = m.cycles + ms * CPU_HZ / 1000;
    while m.cycles < end {
        m.run_cycles((m.cycles + CHUNK_CYCLES).min(end));
        let _ = m.board.dsp.take_capture();
    }
}

fn send(m: &mut Machine, msg: &[u8]) {
    m.board.soc.serial_rx_push(1, msg);
    run_ms(m, 100);
}

fn read(m: &Machine) -> ArpState {
    SynthState::read_from_machine(m)
        .expect("V-Synth XT OS 2.02 is active")
        .arp
}

#[test]
fn arp_edits_land_in_ram() {
    let Some(snap) = std::env::var_os("VXT_ARP_SNAP").map(PathBuf::from) else {
        println!("arp_edits_land_in_ram: skipped, VXT_ARP_SNAP is not set");
        return;
    };
    if cfg!(debug_assertions) {
        println!(
            "arp_edits_land_in_ram: skipped in debug builds (the emulator runs too slowly); use --release"
        );
        return;
    }

    let mut m = boot_machine(&snap);
    run_ms(&mut m, 40);

    send(&mut m, &dt1_nib2(addr_arp_step(0, 0), 64));
    send(&mut m, &dt1_nib2(addr_arp_step(0, 1), 1));
    send(&mut m, &dt1_u7(addr_arp_line(1, 0), 1));
    send(&mut m, &dt1_nib2(addr_arp_step(1, 2), 1));
    send(&mut m, &dt1_u7(addr_arp_line(1, 1), 74));
    send(&mut m, &dt1_u7(addr_arp_common(5), 2));
    send(&mut m, &dt1_u7(addr_arp_common(0x06), 80));
    send(&mut m, &dt1_u7(addr_arp_common(0x07), 60));
    send(&mut m, &dt1_u7(addr_arp_common(0x08), 1));
    send(&mut m, &dt1_u7(addr_arp_common(0x09), 100));
    send(&mut m, &dt1_biased(addr_arp_common(0x0A), -2, 64));
    send(&mut m, &dt1_u7(addr_arp_common(0x0B), 5));
    send(&mut m, &dt1_u7(addr_arp_common(0x0C), 15));

    let arp = read(&m);
    assert_eq!(arp.lines[0].steps[0], 64, "line 0 step 0");
    assert_eq!(arp.lines[0].steps[1], 1, "line 0 step 1 (tie)");
    assert!(arp.lines[1].ctrl, "line 1 is a control-change line");
    assert_eq!(arp.lines[1].steps[2], 1, "line 1 step 2 (CC 0)");
    assert_eq!(arp.lines[1].number, 74, "line 1 controller number");
    assert_eq!(arp.motif, 2, "motif");
    assert_eq!(arp.duration, 80, "duration");
    assert_eq!(arp.shuffle_rate, 60, "shuffle rate");
    assert_eq!(arp.shuffle_res, 1, "shuffle resolution");
    assert_eq!(arp.kbd_velo, 100, "keyboard velocity");
    assert_eq!(arp.octave_range, -2, "octave range");
    assert_eq!(arp.grid, 5, "grid");
    assert_eq!(arp.end_point, 15, "end point");

    // One 64-nibble message clears all 32 steps of line 0.
    send(&mut m, &sysex_dt1(addr_arp_line(0, 0x02), &[0; 64]));
    let arp = read(&m);
    assert!(
        arp.lines[0].steps.iter().all(|&s| s == 0),
        "line 0 after clear: {:?}",
        arp.lines[0].steps
    );
}
