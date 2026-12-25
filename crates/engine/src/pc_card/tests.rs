//! The card slot's file side on a blank machine: create, insert, write back, save, eject, and the
//! failures that must leave the slot and the file as they were.

use std::sync::atomic::AtomicU32;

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

/// Whether a test can read a card file while a slot holds it. Windows locks are mandatory, so
/// there a second handle cannot, and the test checks the file after the eject instead.
const READS_LOCKED_FILES: bool = !cfg!(windows);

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
    while READS_LOCKED_FILES {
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
    assert!(!READS_LOCKED_FILES || std::fs::read(&path).unwrap()[0x10000..0x10200].iter().all(|&b| b == 0xC3));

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

/// A card file whose writes fail while `fail` is set (a full disk, a drive briefly gone).
struct Flaky {
    file: File,
    fail: Arc<AtomicBool>,
}

impl CardFile for Flaky {
    fn write_at(&mut self, offset: u64, data: &[u8]) -> io::Result<()> {
        if self.fail.load(Ordering::SeqCst) {
            return Err(io::Error::other("the disk is full"));
        }
        self.file.write_at(offset, data)
    }

    fn sync_data(&mut self) -> io::Result<()> {
        CardFile::sync_data(&mut self.file)
    }

    fn sync_all(&mut self) -> io::Result<()> {
        CardFile::sync_all(&mut self.file)
    }

    fn unlock(&mut self) {
        CardFile::unlock(&mut self.file);
    }
}

/// Poll `slot` until `done` (5 s at most).
fn poll_until(slot: &mut CardSlot, m: &mut Machine, what: &str, mut done: impl FnMut(&CardSlot, &Machine) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !done(slot, m) {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        slot.poll(m);
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn a_write_back_error_stays_until_the_sectors_are_written_and_eject_keeps_the_card() {
    let d = dir();
    let path = d.join("flaky.img");
    let image = fat16::format(8 * MIB, CARD_LABEL).unwrap();
    std::fs::write(&path, &image).unwrap();
    let fail = Arc::new(AtomicBool::new(false));
    let file = OpenOptions::new().read(true).write(true).open(&path).unwrap();
    let mut m = machine();
    m.insert_card(image.clone()).unwrap();
    let mut slot = CardSlot::new(None);
    let writer = Writer::start(Flaky { file, fail: Arc::clone(&fail) }, &path).unwrap();
    slot.slot = Slot::Inserted { path: path.clone(), size: image.len() as u64, writer };
    slot.status.path = Some(path.clone());
    let has_error = |slot: &CardSlot| slot.status.last_error.as_deref().is_some_and(|e| e.contains("the disk is full"));

    // The disk fills: two sectors cannot be written. The error is reported.
    fail.store(true, Ordering::SeqCst);
    assert!(m.write_card(64 * 512, &[0x5A; 1024]));
    poll_until(&mut slot, &mut m, "the write-back error", |s, _| has_error(s));

    // Flushes (state saves) fail as long as the sectors are not in the file, not only the first.
    for _ in 0..2 {
        let flushed = slot.settle_for_save(&mut m).unwrap();
        assert_eq!(flushed.recv_timeout(Duration::from_secs(5)), Ok(Err("the disk is full".to_owned())));
        slot.poll(&mut m);
        assert!(has_error(&slot), "{:?}", slot.status.last_error);
    }

    // An eject keeps the card in: its image is the only whole copy.
    assert!(matches!(run(&mut slot, &mut m, CardCommand::Eject), Err(CardFileError::WriteBack { .. })));
    assert!(m.card().is_some(), "the card was taken out while the file lacks sectors");
    assert_eq!(slot.status.path.as_deref(), Some(path.as_path()));
    assert!(has_error(&slot));
    assert_eq!(std::fs::read(&path).unwrap()[64 * 512..66 * 512], image[64 * 512..66 * 512], "not written yet");

    // Room again: the next flush writes the kept sectors, and the error goes.
    fail.store(false, Ordering::SeqCst);
    let flushed = slot.settle_for_save(&mut m).unwrap();
    assert_eq!(flushed.recv_timeout(Duration::from_secs(5)), Ok(Ok(())));
    poll_until(&mut slot, &mut m, "the error to clear", |s, _| s.status.last_error.is_none());
    assert!(std::fs::read(&path).unwrap()[64 * 512..66 * 512].iter().all(|&b| b == 0x5A));

    // A write that fails right before an eject: the close fails, the card goes back in with the
    // write, and a later eject writes it.
    fail.store(true, Ordering::SeqCst);
    assert!(m.write_card(80 * 512, &[0x33; 512]));
    assert!(matches!(run(&mut slot, &mut m, CardCommand::Eject), Err(CardFileError::WriteBack { .. })));
    assert!(m.card().is_some_and(|c| c.image()[80 * 512..81 * 512].iter().all(|&b| b == 0x33)));
    assert!(has_error(&slot));
    fail.store(false, Ordering::SeqCst);
    assert_eq!(run(&mut slot, &mut m, CardCommand::Eject), Ok(CardFileReply::Ejected { path: path.clone() }));
    assert!(m.card().is_none());
    assert_eq!(slot.status.last_error, None);
    let file = std::fs::read(&path).unwrap();
    assert!(file[64 * 512..66 * 512].iter().all(|&b| b == 0x5A) && file[80 * 512..81 * 512].iter().all(|&b| b == 0x33));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_retry_never_puts_older_contents_over_newer() {
    let d = dir();
    let path = d.join("order.img");
    std::fs::write(&path, vec![0u8; 8 * 512]).unwrap();
    let fail = Arc::new(AtomicBool::new(true));
    let file = OpenOptions::new().read(true).write(true).open(&path).unwrap();
    let writer = Writer::start(Flaky { file, fail: Arc::clone(&fail) }, &path).unwrap();
    // Sectors 1..3 fail with old contents; then sector 2 is written with new contents.
    writer.write(vec![CardWrite { offset: 512, data: vec![1; 3 * 512] }]);
    assert_eq!(writer.flush().recv_timeout(Duration::from_secs(5)), Ok(Err("the disk is full".to_owned())));
    assert_eq!(writer.events.recv_timeout(Duration::from_secs(5)), Ok(WriteEvent::Failed("the disk is full".into())));
    fail.store(false, Ordering::SeqCst);
    writer.write(vec![CardWrite { offset: 1024, data: vec![2; 512] }]);
    assert_eq!(writer.flush().recv_timeout(Duration::from_secs(5)), Ok(Ok(())));
    assert_eq!(writer.events.recv_timeout(Duration::from_secs(5)), Ok(WriteEvent::Synced));
    let file = std::fs::read(&path).unwrap();
    assert!(file[512..1024].iter().all(|&b| b == 1));
    assert!(file[1024..1536].iter().all(|&b| b == 2), "the retry put the old sector over the new one");
    assert!(file[1536..2048].iter().all(|&b| b == 1));
    drop(writer);
    let _ = std::fs::remove_dir_all(&d);
}
