//! The card slot's file side on a blank machine: create, insert, write back, save, eject, and the
//! failures that must leave the slot and the file as they were.

use std::sync::atomic::{AtomicU32, Ordering};

use super::*;

const MIB: u64 = 1 << 20;

fn machine() -> Machine {
    let mut m = Machine::new(vec![0; 0x20000], machine::Model::VSynthXt, None);
    m.board.log_new_io = false;
    m
}

/// A fresh folder for one test's files.
fn dir() -> PathBuf {
    static N: AtomicU32 = AtomicU32::new(0);
    let d = std::env::temp_dir().join(format!("vxt-card-test-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Poll `slot` until it has a result (10 s at most) and return it.
fn result(slot: &mut CardSlot, m: &mut Machine) -> CardFileResult {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        slot.poll(m);
        if !slot.done.is_empty() {
            return slot.done.remove(0);
        }
        assert!(Instant::now() < deadline, "no card result");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn run(slot: &mut CardSlot, m: &mut Machine, command: CardCommand) -> CardFileResult {
    slot.submit(command);
    result(slot, m)
}

#[test]
fn a_created_card_is_formatted_inserted_and_written_back() {
    let d = dir();
    let path = d.join("card.img");
    let mut m = machine();
    let mut slot = CardSlot::new(None);
    let created = run(&mut slot, &mut m, CardCommand::Create { path: path.clone(), size_bytes: 16 * MIB });
    assert_eq!(created, Ok(CardFileReply::Created { path: path.clone(), size_bytes: 16 * MIB }));
    assert_eq!(std::fs::metadata(&path).unwrap().len(), 16 * MIB);
    assert_eq!(slot.status.path.as_deref(), Some(path.as_path()));
    let free = slot.status.free_bytes.unwrap();
    assert!(free > 15 * MIB, "{free}");
    assert!(m.card().is_some());

    // The OS writes two sectors: they reach the file within the write-back period.
    assert!(m.write_card(64 * 512, &[0x5A; 1024]));
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        slot.poll(&mut m);
        let file = std::fs::read(&path).unwrap();
        if file[64 * 512..66 * 512].iter().all(|&b| b == 0x5A) {
            break;
        }
        assert!(Instant::now() < deadline, "the write never reached the file");
        std::thread::sleep(Duration::from_millis(20));
    }

    // Before a save every change is flushed at once.
    assert!(m.write_card(0x10000, &[0xC3; 512]));
    let flushed = slot.settle_for_save(&mut m).expect("a card is inserted");
    assert_eq!(flushed.recv_timeout(Duration::from_secs(5)), Ok(Ok(())));
    assert!(std::fs::read(&path).unwrap()[0x10000..0x10200].iter().all(|&b| b == 0xC3));

    // Eject: the image in the machine and the file agree, and the file is released.
    let image = m.card().unwrap().image().to_vec();
    assert!(m.write_card(0x20000, &[0x77; 512]));
    assert_eq!(run(&mut slot, &mut m, CardCommand::Eject), Ok(CardFileReply::Ejected { path: path.clone() }));
    assert!(m.card().is_none());
    let file = std::fs::read(&path).unwrap();
    assert_eq!(file[..0x20000], image[..0x20000]);
    assert!(file[0x20000..0x20200].iter().all(|&b| b == 0x77));
    assert_eq!(slot.status.path, None);
    // Released: a second slot can take it now.
    let mut m2 = machine();
    let mut other = CardSlot::new(None);
    assert!(matches!(run(&mut other, &mut m2, CardCommand::Insert(path.clone())), Ok(CardFileReply::Inserted { .. })));
    other.shutdown(Some(&mut m2));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_card_in_use_by_another_slot_is_refused() {
    let d = dir();
    let path = d.join("shared.img");
    let (mut m1, mut m2) = (machine(), machine());
    let mut first = CardSlot::new(None);
    assert!(run(&mut first, &mut m1, CardCommand::Create { path: path.clone(), size_bytes: 8 * MIB }).is_ok());
    let mut second = CardSlot::new(None);
    let refused = run(&mut second, &mut m2, CardCommand::Insert(path.clone()));
    assert_eq!(refused, Err(CardFileError::InUse(path.clone())));
    assert!(refused.unwrap_err().to_string().contains("in use by another instance"));
    assert!(m2.card().is_none());
    assert!(second.status.last_error.as_deref().is_some_and(|e| e.contains("in use")));
    // Once the first lets go (an engine stopping), a slot started with the path waits for it.
    let mut third = CardSlot::new(Some(path.clone()));
    std::thread::sleep(Duration::from_millis(200));
    first.shutdown(Some(&mut m1));
    let mut m3 = machine();
    assert!(matches!(result(&mut third, &mut m3), Ok(CardFileReply::Inserted { .. })));
    third.shutdown(Some(&mut m3));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn bad_files_and_sizes_leave_the_slot_and_the_disk_alone() {
    let d = dir();
    let mut m = machine();
    let mut slot = CardSlot::new(None);
    let missing = d.join("missing.img");
    let e = run(&mut slot, &mut m, CardCommand::Insert(missing.clone())).unwrap_err();
    assert_eq!(e, CardFileError::NotFound(missing.clone()));
    assert!(e.to_string().starts_with("card file not found"));

    let odd = d.join("odd.img");
    std::fs::write(&odd, vec![0u8; 1000]).unwrap();
    assert!(matches!(run(&mut slot, &mut m, CardCommand::Insert(odd.clone())), Err(CardFileError::NotWholeSectors { bytes: 1000, .. })));

    let blank = d.join("blank.img");
    std::fs::write(&blank, vec![0u8; 1 << 20]).unwrap();
    assert!(matches!(run(&mut slot, &mut m, CardCommand::Insert(blank.clone())), Err(CardFileError::NotFat16 { .. })));
    assert_eq!(std::fs::read(&blank).unwrap(), vec![0u8; 1 << 20]);

    let small = d.join("small.img");
    assert_eq!(run(&mut slot, &mut m, CardCommand::Create { path: small.clone(), size_bytes: MIB }), Err(CardFileError::BadSize(MIB)));
    assert!(!small.exists());

    // Never over an existing file.
    assert_eq!(run(&mut slot, &mut m, CardCommand::Create { path: odd.clone(), size_bytes: 8 * MIB }), Err(CardFileError::Exists(odd.clone())));
    assert_eq!(std::fs::read(&odd).unwrap().len(), 1000);

    assert_eq!(run(&mut slot, &mut m, CardCommand::Eject), Err(CardFileError::NoCard));
    assert!(m.card().is_none());

    // A second card while one is in: refused, the first stays.
    let good = d.join("good.img");
    assert!(run(&mut slot, &mut m, CardCommand::Create { path: good.clone(), size_bytes: 8 * MIB }).is_ok());
    let other = d.join("other.img");
    assert_eq!(run(&mut slot, &mut m, CardCommand::Create { path: other.clone(), size_bytes: 8 * MIB }), Err(CardFileError::SlotOccupied));
    assert!(!other.exists());
    assert_eq!(slot.status.path.as_deref(), Some(good.as_path()));
    slot.shutdown(Some(&mut m));
    let _ = std::fs::remove_dir_all(&d);
}
