//! The PC card on a machine: guest code reaching it through PTEA and area 5 under the interpreter
//! and the JIT, the slot latch and card detect, and the card staying out of the machine state.

use crate::{Machine, Model, SNAPSHOT_VERSION};
use sh4::Bus as _;

/// Where the guest program runs (SDRAM, P0) and where it copies the sector it reads.
const HEAD: u32 = 0x0C00_1000;
const BUF: u32 = 0x0C00_2000;
/// PDTRA and its card-detect bit.
const PDTRA: u32 = 0xFF80_0030;
const CARD_DETECT: u32 = 1 << 9;

/// Guest code: power the slot (latch 0x88), select attribute memory (PTEA = 7) and read the first
/// CIS byte into r8, select 16-bit I/O (PTEA = 3), READ SECTORS one sector at LBA 1, copy its 256
/// data words to `BUF`, read the status into r0, then spin.
const PROGRAM: [u16; 40] = [
    0xD10F, // mov.l @(L0,pc),r1   latch
    0xD210, // mov.l @(L1,pc),r2   PTEA
    0xD310, // mov.l @(L2,pc),r3   area 5 (P2)
    0xD411, // mov.l @(L3,pc),r4   buffer
    0xE588, // mov #0x88,r5
    0x2150, // mov.b r5,@r1        supply on, reset released
    0xE507, // mov #7,r5
    0x2252, // mov.l r5,@r2        PTEA.SA = 7: attribute memory
    0x6830, // mov.b @r3,r8        first CIS byte
    0xE503, // mov #3,r5
    0x2252, // mov.l r5,@r2        PTEA.SA = 3: 16-bit I/O
    0xE001, // mov #1,r0
    0x8032, // mov.b r0,@(2,r3)    sector count 1
    0x8033, // mov.b r0,@(3,r3)    LBA 7..0 = 1
    0xE000, // mov #0,r0
    0x8034, // mov.b r0,@(4,r3)
    0x8035, // mov.b r0,@(5,r3)
    0xE0E0, // mov #0xE0,r0
    0x8036, // mov.b r0,@(6,r3)    LBA mode
    0xE020, // mov #0x20,r0
    0x8037, // mov.b r0,@(7,r3)    READ SECTORS
    0xE640, // mov #64,r6
    0x4608, // shll2 r6            256 words
    0x6531, // loop: mov.w @r3,r5
    0x2451, // mov.w r5,@r4
    0x7402, // add #2,r4
    0x4610, // dt r6
    0x8BFA, // bf loop
    0x8437, // mov.b @(7,r3),r0    status
    0xAFFE, // spin: bra spin
    0x0009, // nop
    0x0009, // (pad)
    0x0000, 0xB380, // L0: 0xB380_0000
    0x0034, 0xFF00, // L1: 0xFF00_0034
    0x0000, 0xB400, // L2: 0xB400_0000
    0x2000, 0x0C00, // L3: 0x0C00_2000
];

/// Cycles the program needs to reach its spin loop, with margin.
const DONE: u64 = 20_000;

/// A machine at `HEAD` with the program loaded.
fn machine() -> Machine {
    let mut m = Machine::new(vec![0; 0x20000], Model::VSynthXt, None);
    m.board.log_new_io = false;
    for (i, &op) in PROGRAM.iter().enumerate() {
        m.board.write16(HEAD + 2 * i as u32, op);
    }
    m.cpu.pc = HEAD;
    m
}

/// A card image whose byte `i` is `i * 3` (mod 256), 64 sectors.
fn image() -> Vec<u8> {
    (0..64 * 512).map(|i| (i * 3) as u8).collect()
}

fn buffer(m: &mut Machine) -> Vec<u8> {
    (0..512).map(|i| m.board.read8(BUF + i)).collect()
}

fn card_detect(m: &mut Machine) -> u32 {
    m.board.soc.read(PDTRA, 2) & CARD_DETECT
}

#[test]
fn guest_reads_the_card_the_same_under_the_interpreter_and_the_jit() {
    let mut interp = machine();
    interp.insert_card(image()).unwrap();
    let mut jit = machine();
    jit.insert_card(image()).unwrap();
    jit.enable_jit().expect("JIT");
    interp.run_cycles(DONE);
    jit.run_cycles(DONE);
    assert!(jit.jit_stats().is_some_and(|s| s.block_steps > 0), "no compiled steps");
    assert_eq!(interp.cpu.r[8], 0x01, "first CIS tuple code");
    assert_eq!(interp.cpu.r[0], 0x50, "status after the transfer: ready, no DRQ");
    assert_eq!(buffer(&mut interp), image()[512..1024]);
    assert_eq!(interp.cpu.ccn.ptea, 3);
    assert_eq!(interp.state_bytes(), jit.state_bytes(), "the JIT changed the result");
    assert_eq!(interp.cpu.r, jit.cpu.r);
    assert_eq!(interp.card().unwrap().commands, jit.card().unwrap().commands);
}

#[test]
fn an_unpowered_slot_and_an_empty_slot_read_as_floating() {
    // Without the latch write the card stays off: the CIS read gives all ones.
    let mut m = machine();
    m.board.write16(HEAD + 2 * 5, 0x0009); // no latch write
    m.insert_card(image()).unwrap();
    m.run_cycles(DONE);
    assert_eq!(m.cpu.r[8], 0xFFFF_FFFF);
    // With no card, area 5 is unmodelled I/O as before.
    let mut m = machine();
    m.run_cycles(DONE);
    assert_eq!(m.cpu.r[8], 0);
    assert!(m.board.io_log.contains_key(&0x1400_0000));
}

#[test]
fn card_detect_follows_insert_and_eject() {
    let mut m = machine();
    // Never a card in this machine's life: the level every build before the slot had (low), so a
    // boot without a card is the same as theirs.
    assert_eq!(card_detect(&mut m), 0, "no card yet: the old level");
    m.insert_card(image()).unwrap();
    assert_eq!(card_detect(&mut m), 0);
    assert_eq!(m.insert_card(image()), Err(crate::pccard::CardError::SlotOccupied));
    m.run_cycles(DONE);
    let out = m.eject_card().unwrap();
    assert_eq!(out, image(), "the program only read");
    assert_eq!(card_detect(&mut m), CARD_DETECT, "a card was taken out: empty slot reads high");
    assert!(m.eject_card().is_none());
    assert_eq!(card_detect(&mut m), CARD_DETECT);
    assert!(m.take_card_writes().is_empty());
}

#[test]
fn guest_writes_come_back_as_changed_sectors() {
    let mut m = machine();
    // Turn the program's READ SECTORS into WRITE SECTORS of the (zero) buffer.
    m.board.write16(HEAD + 2 * 19, 0xE030); // mov #0x30,r0
    m.board.write16(HEAD + 2 * 23, 0x6541); // mov.w @r4,r5
    m.board.write16(HEAD + 2 * 24, 0x2351); // mov.w r5,@r3
    m.insert_card(image()).unwrap();
    m.run_cycles(DONE);
    let writes = m.take_card_writes();
    assert_eq!(writes.len(), 1);
    assert_eq!((writes[0].offset, writes[0].data.as_slice()), (512, &[0u8; 512][..]));
    assert!(m.take_card_writes().is_empty());
    let out = m.eject_card().unwrap();
    assert_eq!(&out[512..1024], &[0u8; 512][..]);
    assert_eq!(out[..512], image()[..512]);
}

#[test]
fn the_card_is_not_part_of_the_machine_state() {
    let dir = std::env::temp_dir().join(format!("vxt-pccard-state-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.snap");
    assert_eq!(SNAPSHOT_VERSION, 7, "the card must not change the snapshot format");

    // Inserting a card leaves the state as it was.
    let mut m = machine();
    let before = m.state_bytes();
    m.insert_card(image()).unwrap();
    assert_eq!(m.state_bytes(), before);

    // Stop part-way through the sector's data phase: the card is busy.
    let mut probe = machine();
    probe.insert_card(image()).unwrap();
    let mut stop = 0;
    while !probe.card_busy() {
        stop += 1;
        probe.run_cycles(stop);
    }
    m.run_cycles(stop + 200);
    assert!(m.card_busy(), "mid-transfer");

    // A snapshot taken now restores without the card and with the slot empty.
    m.save_state(&path).unwrap();
    let mut restored = Machine::load_state(&path).unwrap();
    assert_eq!(restored.state_bytes(), m.state_bytes());
    assert!(restored.card().is_none() && !restored.card_busy());
    assert_eq!(card_detect(&mut restored), 0, "a restored machine has had no card yet: the old level");
    // A fork keeps the card, its transfer and the slot.
    let mut fork = m.fork().unwrap();
    assert!(fork.card_busy());
    assert_eq!(card_detect(&mut fork), 0);

    // Inserting the image again: the slot latch (in the state) powers it at once, the space comes
    // from the CPU's PTEA, and the card starts idle; the interrupted transfer is gone.
    restored.insert_card(image()).unwrap();
    assert!(restored.card().unwrap().active());
    assert_eq!(restored.board.read8(0x1400_0007), 0x50);
    restored.run_cycles(DONE);
    fork.run_cycles(DONE);
    m.run_cycles(DONE);
    assert_eq!(fork.state_bytes(), m.state_bytes());
    assert_eq!(buffer(&mut m), image()[512..1024]);
    assert_ne!(buffer(&mut restored), image()[512..1024], "the rest of the sector reads as all ones");
    std::fs::remove_dir_all(&dir).ok();
}
