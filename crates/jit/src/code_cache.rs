//! The JIT code cache file: compiled block code kept on disk, so a later run can define it without
//! compiling it again.
//!
//! The file is append-only and memory-mapped for reading. One process writes it at a time: the
//! writer takes an exclusive lock on `<path>.lock` and keeps it for the cache's life. Any other open
//! reads the file and writes nothing. Failures never reach the caller: a file that cannot be read,
//! locked or written gives an empty or read-only cache.
//!
//! Layout, little-endian. A header of [`HEADER_LEN`] bytes: `b"VXTJITC1"`, [`CODE_FORMAT`] as `u32`,
//! a zero `u32`, the [`CodeKey`] as `u64`, a zero `u64`. Then entries, each a `len: u32` (the bytes
//! after this field) and a body: `pc: u32`, `key: u8`, a zero `u8`, `n_steps: u16`, the steps (`pc:
//! u32`, `raw: u16`, `slot: u16`, `delayed: u8` each), `alignment: u32`, `code_len: u32`, the code,
//! `n_relocs: u32`, the relocations (`offset: u32`, `kind: u8`, `addend: i64` each), and last a
//! `mac: u64`, the first 8 bytes of HMAC-SHA256 over the body with the cache's MAC key. The MAC key is
//! bound to the computer and the firmware (made by the engine), so entries copied from another computer
//! fail their check and are dropped.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use cranelift_module::Module;
use hmac::{Hmac, Mac};
use memmap2::Mmap;
use sha2::Sha256;

use crate::{Backend, Key};
use crate::codegen;
use crate::discover::StepInfo;
use crate::saved::{RelocKind, SavedCode, SavedReloc};
use crate::worker::background_qos;

/// Version of the entry layout. A file of another version is replaced.
pub const CODE_FORMAT: u32 = 2;
/// The largest size the writer lets the file reach.
pub const MAX_FILE_BYTES: u64 = 256 << 20;
/// How close to the cap a file counts as full for [`CodeCache::needs_compaction`]: a saved block is a few
/// KiB, so the writer has room for many more records after this margin is passed.
const CAP_MARGIN: u64 = 1 << 20;
/// The Cranelift version the saved code was generated with.
pub const CRANELIFT_VERSION: &str = "0.138.0";
/// The version of `dynasm` and `dynasmrt`, the hand-written backend's assembler, that the saved code
/// was generated with.
pub const DYNASM_VERSION: &str = "5.1.0";

const MAGIC: &[u8; 8] = b"VXTJITC1";
const HEADER_LEN: usize = 32;
/// Bytes of records (see [`backlog_bytes`]) sent to the writer and not yet written. A compile worker
/// never waits for the writer: a record that would take the backlog past this is dropped (see
/// [`Sink::save`]). With the hand-written backend a cold start's warm-up sends about 19 100 records,
/// 23 MB of them on arm64 and 35 MB on x86-64 (Rosetta), faster than the writer appends them (the
/// backlog peaked at 5 MB and 17 MB). The cap holds a whole warm-up even if the writer wrote
/// nothing meanwhile, and bounds the memory a stalled writer can hold.
const QUEUE_BYTES: usize = 64 << 20;
/// Records the writer encodes into one `write_all`.
const BATCH: usize = 256;
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

/// The key a cache file is valid under: a hash of everything that decides the saved code's bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CodeKey(pub u64);

/// The key that signs each entry of a cache file. The engine makes it from this computer and the firmware.
#[derive(Clone, Copy)]
pub struct MacKey(pub [u8; 32]);

impl fmt::Debug for MacKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("MacKey(..)")
    }
}

/// The [`CodeKey`] of this build on this host for the code of `backend`, with block timing on or
/// off. The code generator's part is Cranelift's version, target and ISA flags for Cranelift, and
/// for the hand-written backend its name, the assembler's version ([`DYNASM_VERSION`]), the register
/// map's version (`REGMAP_VERSION`), the target architecture and, on x86-64, the instruction set it
/// emits (SSE2).
///
/// # Errors
/// Fails if the host's code generator cannot be set up.
pub fn code_key(backend: Backend, block_timing: bool) -> Result<CodeKey, String> {
    let mut isa_bytes = Vec::new();
    match backend {
        Backend::Cranelift => {
            let (module, _) = codegen::new_module()?;
            let isa = module.isa();
            isa_bytes.extend_from_slice(CRANELIFT_VERSION.as_bytes());
            isa_bytes.extend_from_slice(isa.triple().to_string().as_bytes());
            for flag in isa.isa_flags() {
                isa_bytes.extend_from_slice(format!("{}={flag}", flag.name).as_bytes());
            }
            isa_bytes.extend_from_slice(b"opt_level=speed");
        }
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        Backend::Hand => isa_bytes.extend_from_slice(&hand_isa(crate::hand::regmap::REGMAP_VERSION)),
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        Backend::Hand => return Err("the hand-written backend does not support this architecture".to_owned()),
    }
    Ok(key_from_parts(&isa_bytes, &layout_fingerprint(), block_timing))
}

/// The code generator's part of the hand-written backend's key (see [`code_key`]) with register map
/// version `regmap_version`.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
fn hand_isa(regmap_version: u32) -> Vec<u8> {
    let mut isa = b"hand".to_vec();
    isa.extend_from_slice(DYNASM_VERSION.as_bytes());
    isa.extend_from_slice(&regmap_version.to_le_bytes());
    isa.extend_from_slice(std::env::consts::ARCH.as_bytes());
    if cfg!(target_arch = "x86_64") {
        isa.extend_from_slice(b"sse2");
    }
    isa
}

/// The hand-written backend's [`code_key`] as a build with register map version `regmap_version`
/// makes it.
#[cfg(all(test, any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) fn hand_code_key(regmap_version: u32, block_timing: bool) -> CodeKey {
    key_from_parts(&hand_isa(regmap_version), &layout_fingerprint(), block_timing)
}

/// The key from the code generator's description `isa`, the layout fingerprint `layout` (see
/// [`layout_fingerprint`]) and the timing mode. Each part is length-prefixed, so no two splits hash alike.
fn key_from_parts(isa: &[u8], layout: &[u8], block_timing: bool) -> CodeKey {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&CODE_FORMAT.to_le_bytes());
    bytes.extend_from_slice(env!("SH4_JIT_SOURCE_HASH").as_bytes());
    bytes.extend_from_slice(&(isa.len() as u64).to_le_bytes());
    bytes.extend_from_slice(isa);
    bytes.extend_from_slice(&(layout.len() as u64).to_le_bytes());
    bytes.extend_from_slice(layout);
    bytes.push(u8::from(block_timing));
    CodeKey(fnv(&bytes))
}

impl CodeKey {
    /// Binds the key to the machine and the firmware, so a copied cache file has a different key and is
    /// never loaded. Each part is length-prefixed, so no two splits of the parts hash alike.
    #[must_use]
    pub fn bound_to(self, parts: &[&[u8]]) -> CodeKey {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&self.0.to_le_bytes());
        for part in parts {
            bytes.extend_from_slice(&(part.len() as u64).to_le_bytes());
            bytes.extend_from_slice(part);
        }
        CodeKey(fnv(&bytes))
    }
}

/// The layout of the structs compiled code addresses by offset: the size and alignment of `sh4::Cpu`,
/// and each offset in [`layout_offsets`], as bytes. It is part of the key, so a compiler that moves a
/// field (`Cpu` is `repr(Rust)`) gives a new key and no stale code.
#[must_use]
pub fn layout_fingerprint() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(std::mem::size_of::<sh4::Cpu>() as u64).to_le_bytes());
    out.extend_from_slice(&(std::mem::align_of::<sh4::Cpu>() as u64).to_le_bytes());
    for (name, offset) in layout_offsets() {
        out.extend_from_slice(name.as_bytes());
        out.push(b'=');
        out.extend_from_slice(&(offset as u64).to_le_bytes());
    }
    out
}

/// Every offset the code generator reads or writes directly, by name: `Cpu.*` for `sh4::Cpu` fields,
/// `jit_layout::*` for the constants of `sh4::cpu::jit_layout`, and `BlockCtx.*` and `Link.*` for the
/// runtime's structs. Codegen (`codegen.rs`, `inline.rs`, `regcache.rs` and the `hand/` sources) takes
/// its offsets from these same `offset_of!` expressions. A new offset there must be added here: the test
/// `layout_offsets_cover_codegen` fails until it is.
fn layout_offsets() -> Vec<(&'static str, usize)> {
    use std::mem::offset_of;

    use sh4::cpu::jit_layout as cpu_off;

    use crate::runtime::{BlockCtx, Link};
    vec![
        ("Cpu.fpul", offset_of!(sh4::Cpu, fpul)),
        ("Cpu.fpscr", offset_of!(sh4::Cpu, fpscr)),
        ("Cpu.fr", offset_of!(sh4::Cpu, fr)),
        ("Cpu.gbr", offset_of!(sh4::Cpu, gbr)),
        ("Cpu.vbr", offset_of!(sh4::Cpu, vbr)),
        ("Cpu.ssr", offset_of!(sh4::Cpu, ssr)),
        ("Cpu.spc", offset_of!(sh4::Cpu, spc)),
        ("Cpu.dbr", offset_of!(sh4::Cpu, dbr)),
        ("Cpu.sgr", offset_of!(sh4::Cpu, sgr)),
        ("Cpu.mach", offset_of!(sh4::Cpu, mach)),
        ("Cpu.macl", offset_of!(sh4::Cpu, macl)),
        ("Cpu.pc", offset_of!(sh4::Cpu, pc)),
        ("jit_layout::R", cpu_off::R),
        ("jit_layout::SR", cpu_off::SR),
        ("jit_layout::PR", cpu_off::PR),
        ("jit_layout::PC", cpu_off::PC),
        ("jit_layout::CUR_PC", cpu_off::CUR_PC),
        ("jit_layout::IN_SLOT", cpu_off::IN_SLOT),
        ("jit_layout::RETIRED", cpu_off::RETIRED),
        ("BlockCtx.cpu", offset_of!(BlockCtx, cpu)),
        ("BlockCtx.ram_map", offset_of!(BlockCtx, ram_map)),
        ("BlockCtx.write_map", offset_of!(BlockCtx, write_map)),
        ("BlockCtx.window", offset_of!(BlockCtx, window)),
        ("BlockCtx.one", offset_of!(BlockCtx, one)),
        ("BlockCtx.sign", offset_of!(BlockCtx, sign)),
        ("BlockCtx.no_sign", offset_of!(BlockCtx, no_sign)),
        ("BlockCtx.code_bits", offset_of!(BlockCtx, code_bits)),
        ("BlockCtx.cycle_limit", offset_of!(BlockCtx, cycle_limit)),
        ("BlockCtx.step_limit", offset_of!(BlockCtx, step_limit)),
        ("BlockCtx.cycles", offset_of!(BlockCtx, cycles)),
        ("BlockCtx.steps", offset_of!(BlockCtx, steps)),
        ("BlockCtx.last_pc", offset_of!(BlockCtx, last_pc)),
        ("BlockCtx.irq", offset_of!(BlockCtx, irq)),
        ("BlockCtx.stops", offset_of!(BlockCtx, stops)),
        ("BlockCtx.links", offset_of!(BlockCtx, links)),
        ("BlockCtx.link_hits", offset_of!(BlockCtx, link_hits)),
        ("BlockCtx.jumps", offset_of!(BlockCtx, jumps)),
        ("BlockCtx.entry", offset_of!(BlockCtx, entry)),
        ("BlockCtx.helper", offset_of!(BlockCtx, helper)),
        ("BlockCtx.chains", offset_of!(BlockCtx, chains)),
        ("Link.pc", offset_of!(Link, pc)),
        ("Link.key_steps", offset_of!(Link, key_steps)),
        ("Link.func", offset_of!(Link, func)),
    ]
}

/// One compiled block to save: its start, its key, its steps and its code.
pub struct Record {
    /// PC of the block's first step.
    pub pc: u32,
    /// The key the block was compiled under.
    pub key: Key,
    /// The block's steps.
    pub steps: Vec<StepInfo>,
    /// The block's code and relocations.
    pub code: SavedCode,
}

/// Why [`Sink::save`] did not hand a record to the writer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SaveError {
    /// The writer's backlog has no room for the record: it is dropped.
    Full,
    /// The writer has stopped.
    Closed,
}

/// The writer's backlog, shared by the writer thread and every [`Sink`].
#[derive(Default)]
struct Backlog {
    /// Bytes of the records sent and not yet written ([`backlog_bytes`]); the writer subtracts them.
    bytes: AtomicUsize,
    /// Set when the writer thread stops (a failed write, or every sink gone): later saves are
    /// refused as [`SaveError::Closed`] without counting their bytes.
    gone: AtomicBool,
}

impl Backlog {
    /// Called by the writer thread as it stops: mark it gone and give back the bytes of the records
    /// still queued, which it will never write. A save that checked `gone` just before it was set
    /// may still queue a record after the drain, leaving its bytes counted, but every save after
    /// that is refused as `Closed` without looking at the count, so no save is ever refused for
    /// want of room the dead writer holds.
    fn close(&self, rx: &Receiver<WriterMsg>) {
        self.gone.store(true, Ordering::Release);
        while let Ok(msg) = rx.try_recv() {
            if let WriterMsg::Record(rec) = msg {
                self.bytes.fetch_sub(backlog_bytes(&rec), Ordering::AcqRel);
            }
        }
    }
}

/// Where compiled blocks are sent to be saved: a handle on the writer thread's queue and on its
/// backlog. Clones share both.
#[derive(Clone)]
pub(crate) struct Sink {
    tx: Sender<WriterMsg>,
    backlog: Arc<Backlog>,
}

impl Sink {
    /// Hand `rec` to the writer without waiting: when it would take the writer's backlog past
    /// [`QUEUE_BYTES`], the record is dropped ([`SaveError::Full`]); when the writer has stopped, it
    /// is refused ([`SaveError::Closed`]).
    pub(crate) fn save(&self, rec: Record) -> Result<(), SaveError> {
        if self.backlog.gone.load(Ordering::Acquire) {
            return Err(SaveError::Closed);
        }
        let bytes = backlog_bytes(&rec);
        let room = self.backlog.bytes.try_update(Ordering::AcqRel, Ordering::Acquire, |held| {
            held.checked_add(bytes).filter(|&total| total <= QUEUE_BYTES)
        });
        if room.is_err() {
            return Err(SaveError::Full);
        }
        self.tx.send(WriterMsg::Record(rec)).map_err(|_| {
            self.backlog.bytes.fetch_sub(bytes, Ordering::AcqRel);
            SaveError::Closed
        })
    }

    /// Bytes in the writer's backlog (tests only).
    #[cfg(test)]
    fn backlog(&self) -> usize {
        self.backlog.bytes.load(Ordering::Acquire)
    }

    /// Whether the writer thread has stopped (tests only).
    #[cfg(test)]
    fn writer_gone(&self) -> bool {
        self.backlog.gone.load(Ordering::Acquire)
    }

    /// Wait until the writer's backlog has room for `rec`, or the writer has stopped (tests only).
    /// Fails the test after 10 s, or at once for a record larger than the cap.
    #[cfg(test)]
    fn wait_for_room(&self, rec: &Record) {
        assert!(backlog_bytes(rec) <= QUEUE_BYTES, "a record larger than the cap never fits");
        let started = std::time::Instant::now();
        while !self.writer_gone() && self.backlog() + backlog_bytes(rec) > QUEUE_BYTES {
            assert!(started.elapsed() < Duration::from_secs(10), "the writer's backlog never drained");
            thread::sleep(Duration::from_millis(1));
        }
    }
}

/// The bytes a record holds while it waits for the writer: its code, steps and relocations, and the
/// record itself.
fn backlog_bytes(rec: &Record) -> usize {
    size_of::<Record>()
        + rec.code.bytes.len()
        + rec.steps.len() * size_of::<StepInfo>()
        + rec.code.relocs.len() * size_of::<SavedReloc>()
}

/// What the writer thread is sent: a record to append, or a request to compact the file, with the
/// `(pc, key)` pairs whose entries the compacted file should hold first, and a test gate (see `CopyGate`).
pub(crate) enum WriterMsg {
    Record(Record),
    Compact(HashSet<(u32, Key)>, Option<Arc<CopyGate>>),
    /// Test hook: the writer stops as it does after a failed write.
    #[cfg(test)]
    Stop,
}

/// Test hook: a compacted copy waits at its start, once its temporary file exists, until `open` is set or
/// the cache's stop flag is set. `entered` is set when the writer reaches the wait.
#[derive(Default)]
pub(crate) struct CopyGate {
    entered: AtomicBool,
    open: AtomicBool,
}

/// Entry offsets for one `(pc, key)`, the later entries first, with the steps each one was saved with.
type Index = HashMap<(u32, Key), Vec<(usize, Box<[StepInfo]>)>>;

/// A saved block found in a cache, defined by its code on demand.
#[derive(Clone)]
pub struct SavedEntry {
    map: Arc<Mmap>,
    offset: usize,
}

impl SavedEntry {
    /// The entry's code and relocations, or `None` if the entry is malformed.
    #[must_use]
    pub fn code(&self) -> Option<SavedCode> {
        let (body, _, _) = frame(&self.map, self.offset)?;
        let mut r = Reader::new(body);
        read_head(&mut r)?;
        let alignment = u64::from(r.u32()?);
        let code_len = r.u32()? as usize;
        let bytes = r.take(code_len)?.to_vec();
        let n_relocs = r.u32()?;
        let mut relocs = Vec::new();
        for _ in 0..n_relocs {
            let offset = r.u32()?;
            let kind = RelocKind::from_u8(r.u8()?)?;
            let addend = r.i64()?;
            if u64::from(offset) + kind.width() > bytes.len() as u64 {
                return None;
            }
            relocs.push(SavedReloc { offset, kind, addend });
        }
        r.finished().then_some(SavedCode { alignment, bytes, relocs })
    }
}

/// The saved code of one cache file, read at open. Records appended later are written to the file
/// but are not indexed until the next open.
pub struct CodeCache {
    backend: Backend,
    block_timing: bool,
    map: Option<Arc<Mmap>>,
    index: Index,
    count: usize,
    distinct: usize,
    size: u64,
    /// The size the writer lets the file reach.
    cap: u64,
    /// Set by the writer when it drops a record because the file has no room for it.
    at_cap: Arc<AtomicBool>,
    /// Set by `Drop`: a compaction in progress stops, and a queued one is skipped.
    stop_compaction: Arc<AtomicBool>,
    writer: Option<Writer>,
}

/// The writer thread and what keeps the file to itself.
struct Writer {
    tx: Option<Sink>,
    handle: Option<JoinHandle<()>>,
    _lock: Option<File>,
}

impl CodeCache {
    /// Open the cache at `path` for code of `backend` under `key` (see [`code_key`]). Never fails: a
    /// file that cannot be read gives an empty cache, and one that cannot be locked gives a
    /// read-only one. A file with another key or format is replaced when this cache writes. Entries
    /// whose MAC does not hold under `mac` are not read. A `Jit` uses the cache only if it runs the
    /// same backend and block timing.
    #[must_use]
    pub fn open(path: &Path, key: CodeKey, backend: Backend, block_timing: bool, mac: MacKey) -> Self {
        open_with(path, key, backend, block_timing, MAX_FILE_BYTES, mac)
    }

    /// Like [`CodeCache::open`], with the file capped at `cap` bytes.
    #[cfg(test)]
    fn open_with_cap(path: &Path, key: CodeKey, backend: Backend, block_timing: bool, cap: u64, mac: MacKey) -> Self {
        open_with(path, key, backend, block_timing, cap, mac)
    }

    /// The backend whose code the cache was opened for.
    #[must_use]
    pub fn backend(&self) -> Backend {
        self.backend
    }

    /// Whether the cache was opened with block timing.
    #[must_use]
    pub fn block_timing(&self) -> bool {
        self.block_timing
    }

    /// The number of entries read at open.
    #[must_use]
    pub fn len(&self) -> usize {
        self.count
    }

    /// Whether no entries were read at open.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Whether this cache accepts records.
    #[must_use]
    pub fn is_writable(&self) -> bool {
        self.writer.is_some()
    }

    /// Whether an entry for `pc` under `key` exists, whatever its steps.
    #[must_use]
    pub fn contains(&self, pc: u32, key: Key) -> bool {
        self.index.contains_key(&(pc, key))
    }

    /// The entry for `pc` under `key` whose steps are `steps`, the latest one if there are several.
    #[must_use]
    pub fn find(&self, pc: u32, key: Key, steps: &[StepInfo]) -> Option<SavedEntry> {
        let map = self.map.as_ref()?;
        self.index
            .get(&(pc, key))?
            .iter()
            .find(|(_, saved)| saved.as_ref() == steps)
            .map(|(offset, _)| SavedEntry { map: Arc::clone(map), offset: *offset })
    }

    /// Whether the file is worth compacting: this cache is writable, and either it is full (the writer
    /// has dropped a record for want of room, or the file is within [`CAP_MARGIN`] of its cap), or it
    /// holds more than 1.5 times as many entries as distinct `(pc, key, steps)`.
    #[must_use]
    pub fn needs_compaction(&self) -> bool {
        let full = self.at_cap.load(Ordering::Relaxed) || self.size.saturating_add(CAP_MARGIN) >= self.cap;
        self.is_writable() && (full || self.count * 2 > self.distinct * 3)
    }

    /// Ask the writer to compact the file in the background. It writes `<path>.new` with one copy of each
    /// distinct `(pc, key, steps)` (the latest), the entries of `keep_first` first, and stops before
    /// [`MAX_FILE_BYTES`]. This session keeps its file and map; the next writable open swaps the new file
    /// in. Never blocks: the request waits in the writer's queue behind the records sent before it.
    /// Does nothing on a read-only cache.
    pub fn compact_in_background(&self, keep_first: HashSet<(u32, Key)>) {
        let Some(tx) = self.writer.as_ref().and_then(|writer| writer.tx.as_ref()) else { return };
        let _ = tx.tx.send(WriterMsg::Compact(keep_first, None));
    }

    /// Like [`CodeCache::compact_in_background`], with the copy held at `gate` (tests only).
    #[cfg(test)]
    fn compact_gated(&self, keep_first: HashSet<(u32, Key)>, gate: Arc<CopyGate>) {
        let Some(tx) = self.writer.as_ref().and_then(|writer| writer.tx.as_ref()) else { return };
        let _ = tx.tx.send(WriterMsg::Compact(keep_first, Some(gate)));
    }

    /// The sink records are sent through, or `None` when the cache is read-only. Drop every clone
    /// before the cache: dropping the cache waits for the writer, which waits for the clones.
    pub(crate) fn sink(&self) -> Option<Sink> {
        self.writer.as_ref()?.tx.clone()
    }
}

impl CodeCache {
    /// Close the channel and wait for the writer to handle its queue. A compaction still queued, or in
    /// progress, runs to its end.
    fn join_writer(&mut self) {
        let Some(writer) = self.writer.as_mut() else { return };
        writer.tx = None;
        if let Some(handle) = writer.handle.take() {
            let _ = handle.join();
        }
    }

    /// Like dropping the cache, but a queued compaction runs to its end first (tests only: drop aborts it).
    #[cfg(test)]
    fn close_after_queue(mut self) {
        self.join_writer();
    }
}

impl Drop for CodeCache {
    fn drop(&mut self) {
        self.stop_compaction.store(true, Ordering::Relaxed);
        self.join_writer();
    }
}

fn open_with(path: &Path, key: CodeKey, backend: Backend, block_timing: bool, cap: u64, mac: MacKey) -> CodeCache {
    let stop_compaction = Arc::new(AtomicBool::new(false));
    let mut cache = CodeCache {
        backend,
        block_timing,
        map: None,
        index: Index::new(),
        count: 0,
        distinct: 0,
        size: 0,
        cap,
        at_cap: Arc::new(AtomicBool::new(false)),
        stop_compaction: Arc::clone(&stop_compaction),
        writer: None,
    };
    let lock = take_lock(path);
    if lock.is_some() {
        adopt_compacted(path, key);
    }
    let rw = lock
        .as_ref()
        .and_then(|_| OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path).ok());
    let mut writable = rw.is_some();
    let Some(mut file) = rw.or_else(|| File::open(path).ok()) else { return cache };
    let Some(mut scan) = Scan::read(&mut file, key, &mac) else { return cache };
    if scan.io_error {
        writable = false;
    } else if writable && (!scan.header_ok || scan.good_end < scan.file_len) {
        // Drop the map before the file changes under it.
        let good_end = scan.header_ok.then_some(scan.good_end);
        drop(scan);
        writable = repair(&mut file, key, good_end).is_ok();
        let Some(rescanned) = Scan::read(&mut file, key, &mac) else { return cache };
        scan = rescanned;
    }
    let size = scan.good_end;
    cache.map = scan.map;
    cache.index = scan.index;
    cache.count = scan.count;
    cache.distinct = scan.distinct;
    cache.size = size;
    cache.cap = cap;
    if !writable || file.seek(SeekFrom::Start(size)).is_err() {
        return cache;
    }
    let (tx, rx) = channel::<WriterMsg>();
    let backlog = Arc::new(Backlog::default());
    let held = Arc::clone(&backlog);
    let new_path = with_suffix(path, ".new");
    let tmp_path = with_suffix(path, ".new.tmp");
    let at_cap = Arc::clone(&cache.at_cap);
    let spawned = thread::Builder::new().name("sh4-jit-cache-writer".to_owned()).spawn(move || {
        let mut file = file;
        background_qos();
        let target = Compaction { new_path: &new_path, tmp_path: &tmp_path, key, mac, stop: &stop_compaction };
        write_loop(&mut file, &rx, &held.bytes, size, cap, &at_cap, &target);
        held.close(&rx);
    });
    if let Ok(handle) = spawned {
        cache.writer = Some(Writer { tx: Some(Sink { tx, backlog }), handle: Some(handle), _lock: lock });
    }
    cache
}

/// Take the exclusive lock on `<path>.lock`, which the returned file keeps while it lives.
fn take_lock(path: &Path) -> Option<File> {
    let lock = OpenOptions::new().create(true).write(true).truncate(false).open(with_suffix(path, ".lock")).ok()?;
    lock.try_lock().ok()?;
    Some(lock)
}

/// `path` with `suffix` added to its name.
fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

/// Replace `path` with `<path>.new`, the compacted copy an earlier session wrote, when that copy has the
/// header of `key`. A copy with another header is removed. A failed rename (on Windows, while another
/// process maps the file) leaves both files, to be tried at the next writable open.
fn adopt_compacted(path: &Path, key: CodeKey) {
    // A temporary copy is never complete: the writer renames it to `.new` only after its last entry.
    let _ = fs::remove_file(with_suffix(path, ".new.tmp"));
    let new_path = with_suffix(path, ".new");
    let Ok(mut new) = File::open(&new_path) else { return };
    let mut head = [0u8; HEADER_LEN];
    let valid = new.read_exact(&mut head).is_ok() && head == header(key);
    drop(new);
    if !valid {
        let _ = fs::remove_file(&new_path);
        return;
    }
    let _ = fs::rename(&new_path, path);
}

/// Make the file end at `good_end`, or, when there is no good header, empty it and write one.
fn repair(file: &mut File, key: CodeKey, good_end: Option<u64>) -> io::Result<()> {
    if let Some(end) = good_end {
        return file.set_len(end);
    }
    file.set_len(0)?;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(&header(key))
}

/// What a read of the file found: the map of its good part, the index, and where the good part ends.
struct Scan {
    map: Option<Arc<Mmap>>,
    index: Index,
    count: usize,
    distinct: usize,
    good_end: u64,
    file_len: u64,
    header_ok: bool,
    /// A read failed (not the end of the file). The good part is still valid, but the rest of the file
    /// is unknown, so it must not be cut back.
    io_error: bool,
}

impl Scan {
    /// Read the file under `key`: the header and each entry through ordinary reads, then the map of
    /// the file. `None` if the file cannot be read or mapped, or the map is shorter than the good part.
    fn read(file: &mut File, key: CodeKey, mac: &MacKey) -> Option<Self> {
        let file_len = file.metadata().map_or(0, |m| m.len());
        let mut scan = Self {
            map: None,
            index: Index::new(),
            count: 0,
            distinct: 0,
            good_end: 0,
            file_len,
            header_ok: false,
            io_error: false,
        };
        if file_len < HEADER_LEN as u64 {
            return Some(scan);
        }
        file.seek(SeekFrom::Start(0)).ok()?;
        let mut head = Vec::with_capacity(HEADER_LEN);
        Read::by_ref(file).take(HEADER_LEN as u64).read_to_end(&mut head).ok()?;
        if head[..] != header(key)[..] {
            return Some(scan);
        }
        let mut pos = HEADER_LEN;
        let mut framed = Vec::new();
        let mut len_bytes = [0u8; 4];
        loop {
            match file.read_exact(&mut len_bytes) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(_) => {
                    scan.io_error = true;
                    break;
                }
            }
            let len = u32::from_le_bytes(len_bytes) as usize;
            if len < 8 {
                break;
            }
            framed.clear();
            match Read::by_ref(file).take(len as u64).read_to_end(&mut framed) {
                Ok(n) if n == len => {}
                Ok(_) => break,
                Err(_) => {
                    scan.io_error = true;
                    break;
                }
            }
            let Some(body) = checked_body(&framed, mac) else { break };
            let Some((pc, k, steps)) = read_head(&mut Reader::new(body)) else { break };
            let entries = scan.index.entry((pc, k)).or_default();
            if entries.iter().all(|(_, saved)| saved.as_ref() != steps.as_ref()) {
                scan.distinct += 1;
            }
            entries.insert(0, (pos, steps));
            scan.count += 1;
            pos += 4 + len;
        }
        scan.good_end = pos as u64;
        scan.header_ok = true;
        // SAFETY: the map is read only below `good_end`, and every entry below it was read and checked by
        // the scan above. Another process's writer only appends past the entries, or cuts the file back to
        // its own good end. That end is found by the same scan, which stops at the same first bad entry, so
        // it is never below `good_end`. A map shorter than `good_end` means the file was cut after the scan,
        // and is refused.
        let map = unsafe { Mmap::map(&*file) }.ok()?;
        if (map.len() as u64) < scan.good_end {
            return None;
        }
        scan.map = Some(Arc::new(map));
        Some(scan)
    }
}

/// Where and how the writer compacts: the path of the finished copy, the path of the copy while it is
/// written (renamed to the finished one only when complete), the key its header is written under, and the
/// flag that `Drop` sets to make a compaction stop.
struct Compaction<'a> {
    new_path: &'a Path,
    tmp_path: &'a Path,
    key: CodeKey,
    mac: MacKey,
    stop: &'a AtomicBool,
}

/// The writer thread: appends the records it is sent, in batches of one `write_all` each, and compacts
/// the file when it is sent a compaction request, until a write fails. A record that would take the file
/// past `cap` is dropped and `at_cap` is set; the thread goes on handling messages, so a compaction still
/// runs and the queue still drains. Messages are handled in the order sent. The bytes of each batch's
/// records come off `backlog` once the batch is written (or dropped at the cap).
fn write_loop(
    file: &mut File,
    rx: &Receiver<WriterMsg>,
    backlog: &AtomicUsize,
    mut size: u64,
    cap: u64,
    at_cap: &AtomicBool,
    target: &Compaction,
) {
    let mut batch = Vec::new();
    let mut pending = None;
    loop {
        let msg = match pending.take() {
            Some(msg) => msg,
            None => match rx.recv() {
                Ok(msg) => msg,
                Err(_) => return,
            },
        };
        match msg {
            WriterMsg::Compact(keep_first, gate) => {
                if !target.stop.load(Ordering::Relaxed) {
                    compact(file, target, size, cap, &keep_first, gate.as_deref());
                }
                if file.seek(SeekFrom::Start(size)).is_err() {
                    return;
                }
            }
            #[cfg(test)]
            WriterMsg::Stop => return,
            WriterMsg::Record(first) => {
                batch.clear();
                let mut next = Some(first);
                let mut taken = 0;
                let mut held = 0;
                while let Some(rec) = next.take() {
                    held += backlog_bytes(&rec);
                    if let Some(entry) = encode(&rec, &target.mac) {
                        let total = size + entry.len() as u64;
                        if total > cap {
                            at_cap.store(true, Ordering::Relaxed);
                        } else {
                            size = total;
                            batch.extend_from_slice(&entry);
                        }
                    }
                    taken += 1;
                    if taken == BATCH {
                        break;
                    }
                    match rx.try_recv() {
                        Ok(WriterMsg::Record(rec)) => next = Some(rec),
                        Ok(other) => {
                            pending = Some(other);
                            break;
                        }
                        Err(_) => break,
                    }
                }
                let written = file.write_all(&batch);
                backlog.fetch_sub(held, Ordering::AcqRel);
                if written.is_err() {
                    return;
                }
            }
        }
    }
}

/// Write `new_path` as a compacted copy of the first `size` bytes of `file`: the header under `key`, then
/// one copy of each distinct `(pc, key, steps)`, the latest, with the `keep_first` entries first. Entries
/// are copied byte for byte and the copy stops before `cap`. A failure or an abort removes the temporary
/// copy and leaves the file as it was.
fn compact(
    file: &mut File,
    target: &Compaction,
    size: u64,
    cap: u64,
    keep_first: &HashSet<(u32, Key)>,
    gate: Option<&CopyGate>,
) {
    let written = latest_entries(file, size, target.stop, keep_first, &target.mac)
        .and_then(|entries| write_compacted(file, target, &entries, cap, gate));
    if written.is_none() {
        let _ = fs::remove_file(target.tmp_path);
    }
}

/// A distinct block: its PC, key and steps.
type Block = (u32, Key, Box<[StepInfo]>);

/// The offset and total length (length field included) of the last copy of each distinct `(pc, key,
/// steps)` in the first `size` bytes of `file`, in the order to write them: the entries of `keep_first`
/// first, each group in file order. The entries are read one at a time; only the table of offsets is kept.
fn latest_entries(
    file: &mut File,
    size: u64,
    stop: &AtomicBool,
    keep_first: &HashSet<(u32, Key)>,
    mac: &MacKey,
) -> Option<Vec<(u64, u64)>> {
    file.seek(SeekFrom::Start(HEADER_LEN as u64)).ok()?;
    let mut latest: HashMap<Block, (u64, u64)> = HashMap::new();
    let mut reader = BufReader::new(&mut *file);
    let mut pos = HEADER_LEN as u64;
    let mut framed = Vec::new();
    while pos < size {
        if stop.load(Ordering::Relaxed) {
            return None;
        }
        let mut len_bytes = [0u8; 4];
        reader.read_exact(&mut len_bytes).ok()?;
        let len = u32::from_le_bytes(len_bytes);
        let total = 4 + u64::from(len);
        if len < 8 || pos + total > size {
            break;
        }
        framed.resize(len as usize, 0);
        reader.read_exact(&mut framed).ok()?;
        let Some(body) = checked_body(&framed, mac) else { break };
        let Some((pc, key, steps)) = read_head(&mut Reader::new(body)) else { break };
        latest.insert((pc, key, steps), (pos, total));
        pos += total;
    }
    let mut kept = Vec::new();
    let mut others = Vec::new();
    for ((pc, key, _), at) in latest {
        if keep_first.contains(&(pc, key)) {
            kept.push(at);
        } else {
            others.push(at);
        }
    }
    kept.sort_unstable();
    others.sort_unstable();
    kept.extend(others);
    Some(kept)
}

/// Write the header under `key` and then the entries at `entries` (offset and total length in `file`) to
/// `tmp_path` through a buffered writer, stopping before the copy would pass `cap`. Only a complete copy is
/// flushed, synced and renamed to `new_path`.
fn write_compacted(
    file: &mut File,
    target: &Compaction,
    entries: &[(u64, u64)],
    cap: u64,
    gate: Option<&CopyGate>,
) -> Option<()> {
    let mut out = BufWriter::new(File::create(target.tmp_path).ok()?);
    out.write_all(&header(target.key)).ok()?;
    if let Some(gate) = gate {
        gate.entered.store(true, Ordering::Release);
        while !gate.open.load(Ordering::Acquire) && !target.stop.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(1));
        }
    }
    let mut total = HEADER_LEN as u64;
    let mut buf = Vec::new();
    for &(at, len) in entries {
        if target.stop.load(Ordering::Relaxed) {
            return None;
        }
        if total + len > cap {
            break;
        }
        buf.resize(usize::try_from(len).ok()?, 0);
        file.seek(SeekFrom::Start(at)).ok()?;
        file.read_exact(&mut buf).ok()?;
        out.write_all(&buf).ok()?;
        total += len;
    }
    if target.stop.load(Ordering::Relaxed) {
        return None;
    }
    let copy = out.into_inner().ok()?;
    copy.sync_data().ok()?;
    drop(copy);
    fs::rename(target.tmp_path, target.new_path).ok()
}

/// The bytes of one entry: its length, its body and its MAC.
fn encode(rec: &Record, mac: &MacKey) -> Option<Vec<u8>> {
    let mut body = Vec::new();
    body.extend_from_slice(&rec.pc.to_le_bytes());
    body.push(rec.key.bits());
    body.push(0);
    body.extend_from_slice(&u16::try_from(rec.steps.len()).ok()?.to_le_bytes());
    for s in &rec.steps {
        body.extend_from_slice(&s.pc.to_le_bytes());
        body.extend_from_slice(&s.raw.to_le_bytes());
        body.extend_from_slice(&s.slot.to_le_bytes());
        body.push(u8::from(s.delayed));
    }
    body.extend_from_slice(&u32::try_from(rec.code.alignment).ok()?.to_le_bytes());
    body.extend_from_slice(&u32::try_from(rec.code.bytes.len()).ok()?.to_le_bytes());
    body.extend_from_slice(&rec.code.bytes);
    body.extend_from_slice(&u32::try_from(rec.code.relocs.len()).ok()?.to_le_bytes());
    for reloc in &rec.code.relocs {
        body.extend_from_slice(&reloc.offset.to_le_bytes());
        body.push(reloc.kind as u8);
        body.extend_from_slice(&reloc.addend.to_le_bytes());
    }
    let len = u32::try_from(body.len() + 8).ok()?;
    let mut out = Vec::with_capacity(4 + body.len() + 8);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&body);
    out.extend_from_slice(&entry_mac(mac, &body).to_le_bytes());
    Some(out)
}

fn header(key: CodeKey) -> [u8; HEADER_LEN] {
    let mut h = [0; HEADER_LEN];
    h[..8].copy_from_slice(MAGIC);
    h[8..12].copy_from_slice(&CODE_FORMAT.to_le_bytes());
    h[16..24].copy_from_slice(&key.0.to_le_bytes());
    h
}

/// The body of the entry at `pos` of `bytes`, its stored checksum, and the offset after it. `None` when
/// the entry is short or runs past the end.
fn frame(bytes: &[u8], pos: usize) -> Option<(&[u8], u64, usize)> {
    let len_bytes: [u8; 4] = bytes.get(pos..pos.checked_add(4)?)?.try_into().ok()?;
    let len = u32::from_le_bytes(len_bytes) as usize;
    let next = pos.checked_add(4)?.checked_add(len)?;
    if len < 8 {
        return None;
    }
    let framed = bytes.get(pos + 4..next)?;
    let n = len - 8;
    let sum = u64::from_le_bytes(framed.get(n..)?.try_into().ok()?);
    Some((framed.get(..n)?, sum, next))
}

/// The body of an entry given as its bytes after the length field (body and MAC), if the MAC holds.
fn checked_body<'a>(framed: &'a [u8], mac: &MacKey) -> Option<&'a [u8]> {
    let n = framed.len().checked_sub(8)?;
    let body = framed.get(..n)?;
    let stored = u64::from_le_bytes(framed.get(n..)?.try_into().ok()?);
    (entry_mac(mac, body) == stored).then_some(body)
}

/// The MAC of an entry body: the first 8 bytes of HMAC-SHA256 over it with `mac`, as a little-endian `u64`.
fn entry_mac(mac: &MacKey, body: &[u8]) -> u64 {
    let mut hmac = Hmac::<Sha256>::new_from_slice(&mac.0).expect("HMAC takes a key of any length");
    hmac.update(body);
    let tag = hmac.finalize().into_bytes();
    u64::from_le_bytes(tag[..8].try_into().expect("a SHA-256 tag is 32 bytes"))
}

/// The PC, key and steps at the start of an entry body.
fn read_head(r: &mut Reader) -> Option<(u32, Key, Box<[StepInfo]>)> {
    let pc = r.u32()?;
    let key = Key::from_bits(r.u8()?);
    if r.u8()? != 0 {
        return None;
    }
    let n = r.u16()?;
    let mut steps = Vec::with_capacity(usize::from(n));
    for _ in 0..n {
        let step_pc = r.u32()?;
        let raw = r.u16()?;
        let slot = r.u16()?;
        let delayed = match r.u8()? {
            0 => false,
            1 => true,
            _ => return None,
        };
        steps.push(StepInfo { pc: step_pc, raw, delayed, slot });
    }
    Some((pc, key, steps.into_boxed_slice()))
}

/// A cursor over entry bytes that reads little-endian values and fails rather than panics.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(n)?;
        let out = self.bytes.get(self.at..end)?;
        self.at = end;
        Some(out)
    }

    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.take(N)?.try_into().ok()
    }

    fn u8(&mut self) -> Option<u8> {
        Some(self.array::<1>()?[0])
    }

    fn u16(&mut self) -> Option<u16> {
        self.array::<2>().map(u16::from_le_bytes)
    }

    fn u32(&mut self) -> Option<u32> {
        self.array::<4>().map(u32::from_le_bytes)
    }

    fn i64(&mut self) -> Option<i64> {
        self.array::<8>().map(i64::from_le_bytes)
    }

    fn finished(&self) -> bool {
        self.at == self.bytes.len()
    }
}

/// FNV-1a 64 of `bytes`, for the code key and its binding (entries are checked by [`entry_mac`]).
fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(FNV_OFFSET, |h, &b| (h ^ u64::from(b)).wrapping_mul(FNV_PRIME))
}

#[cfg(test)]
mod tests {
    use std::env;
    use std::fs::{self, OpenOptions};
    use std::path::PathBuf;
    use std::process;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    use super::*;

    /// The MAC key the tests open their files under.
    const TEST_MAC: MacKey = MacKey([7; 32]);

    /// A fresh directory under the system temp directory, removed when dropped.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = env::temp_dir().join(format!("sh4-jit-cache-test-{}-{name}-{n}", process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("temp dir");
            Self(dir)
        }

        fn file(&self) -> PathBuf {
            self.0.join("code.bin")
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// A synthetic record, distinct for each `i`.
    fn record(i: u32) -> Record {
        let steps = (0..=i % 3)
            .map(|k| StepInfo {
                pc: 0x1_0000 + 4 * i + 2 * k,
                raw: 0x6000 | k as u16,
                delayed: k == 1,
                slot: if k == 1 { 9 } else { 0 },
            })
            .collect();
        let code = SavedCode {
            alignment: 1 << (i % 4),
            bytes: (0..16 + i).map(|b| (b * 7 + i) as u8).collect(),
            relocs: vec![SavedReloc { offset: 4 + i, kind: RelocKind::Abs8, addend: -i64::from(i) }],
        };
        Record { pc: 0x1_0000 + 4 * i, key: Key::from_bits(i as u8 & 0x0F), steps, code }
    }

    /// Writes `records` to a fresh cache at `path` under `key`.
    fn write(path: &Path, key: CodeKey, records: impl IntoIterator<Item = Record>) {
        let cache = CodeCache::open(path, key, Backend::Cranelift, true, TEST_MAC);
        let tx = cache.sink().expect("writable");
        for rec in records {
            tx.wait_for_room(&rec);
            tx.save(rec).expect("writer alive");
        }
        drop(tx);
    }

    /// The stored length of the entry for record `i`, as it sits on disk.
    fn entry_len(i: u32) -> usize {
        encode(&record(i), &TEST_MAC).expect("encodes").len()
    }

    #[test]
    fn records_round_trip() {
        let dir = TempDir::new("round");
        let key = CodeKey(7);
        write(&dir.file(), key, (0..3).map(record));
        let cache = CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC);
        assert_eq!(cache.len(), 3);
        for i in 0..3 {
            let rec = record(i);
            let entry = cache.find(rec.pc, rec.key, &rec.steps).expect("saved");
            assert_eq!(entry.code(), Some(rec.code));
        }
    }

    #[test]
    fn steps_differing_by_one_halfword_do_not_match() {
        let dir = TempDir::new("steps");
        let key = CodeKey(7);
        write(&dir.file(), key, [record(1)]);
        let cache = CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC);
        let rec = record(1);
        assert!(cache.contains(rec.pc, rec.key));
        let mut changed = rec.steps.clone();
        changed[0].raw ^= 1;
        assert!(cache.find(rec.pc, rec.key, &changed).is_none());
        assert!(cache.find(rec.pc, rec.key, &rec.steps).is_some());
    }

    #[test]
    fn scanning_stops_at_a_corrupt_entry() {
        let dir = TempDir::new("corrupt");
        let key = CodeKey(7);
        write(&dir.file(), key, (0..3).map(record));
        // A byte in the middle of entry 2 (of 3): inside its body, so its checksum fails.
        let start = HEADER_LEN + entry_len(0);
        let at = start + entry_len(1) / 2;
        let mut bytes = fs::read(dir.file()).expect("read");
        bytes[at] ^= 0x55;
        fs::write(dir.file(), bytes).expect("write");
        assert_eq!(CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC).len(), 1);
    }

    #[test]
    fn a_torn_tail_is_cut_before_appending() {
        let dir = TempDir::new("torn");
        let key = CodeKey(7);
        write(&dir.file(), key, (0..3).map(record));
        // Cut the file half way through entry 3.
        let cut = HEADER_LEN + entry_len(0) + entry_len(1) + entry_len(2) / 2;
        OpenOptions::new().write(true).open(dir.file()).expect("open").set_len(cut as u64).expect("cut");
        let cache = CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC);
        assert_eq!(cache.len(), 2);
        assert!(cache.is_writable());
        let tx = cache.sink().expect("writable");
        tx.save(record(3)).expect("writer alive");
        drop(tx);
        drop(cache);
        let cache = CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC);
        assert_eq!(cache.len(), 3);
        let rec = record(3);
        assert!(cache.find(rec.pc, rec.key, &rec.steps).is_some());
    }

    #[test]
    fn a_different_code_key_ignores_the_file() {
        let dir = TempDir::new("key");
        write(&dir.file(), CodeKey(7), (0..3).map(record));
        assert_eq!(CodeCache::open(&dir.file(), CodeKey(8), Backend::Cranelift, true, TEST_MAC).len(), 0);
    }

    #[test]
    fn a_different_mac_key_drops_the_entries() {
        let dir = TempDir::new("mac-other");
        let key = CodeKey(7);
        write(&dir.file(), key, (0..3).map(record));
        let cache = CodeCache::open(&dir.file(), key, Backend::Cranelift, true, MacKey([8; 32]));
        assert_eq!(cache.len(), 0);
        assert!(cache.is_writable());
        drop(cache);
        // The entries that failed their check were cut from the file, so none are left under either key.
        assert_eq!(CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC).len(), 0);
    }

    #[test]
    fn the_same_mac_key_keeps_the_entries() {
        let dir = TempDir::new("mac-same");
        let key = CodeKey(7);
        write(&dir.file(), key, (0..3).map(record));
        let cache = CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC);
        assert_eq!(cache.len(), 3);
        for i in 0..3 {
            let rec = record(i);
            assert!(cache.find(rec.pc, rec.key, &rec.steps).is_some(), "record {i}");
        }
    }

    #[test]
    fn a_second_open_is_read_only() {
        let dir = TempDir::new("second");
        let key = CodeKey(7);
        write(&dir.file(), key, (0..2).map(record));
        let first = CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC);
        let second = CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC);
        assert!(first.is_writable());
        assert!(!second.is_writable());
        assert_eq!(first.len(), 2);
        assert_eq!(second.len(), first.len());
    }

    #[test]
    fn appends_stop_at_the_cap() {
        let dir = TempDir::new("cap");
        let key = CodeKey(7);
        // Five records of one size; the cap holds exactly two of them.
        let one = entry_len(0) as u64;
        let cap = HEADER_LEN as u64 + 2 * one;
        let cache = CodeCache::open_with_cap(&dir.file(), key, Backend::Cranelift, true, cap, TEST_MAC);
        let tx = cache.sink().expect("writable");
        for _ in 0..5 {
            // The writer may already have stopped at the cap, so a send can fail.
            let _ = tx.save(record(0));
        }
        drop(tx);
        drop(cache);
        assert_eq!(CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC).len(), 2);
    }

    #[test]
    fn a_full_file_compacts_and_takes_appends_again() {
        let dir = TempDir::new("full-compacts");
        let key = CodeKey(7);
        // Room for four copies of record 0. Records past the cap are dropped, and the writer goes on.
        let one = entry_len(0) as u64;
        let cap = HEADER_LEN as u64 + 4 * one;
        let cache = CodeCache::open_with_cap(&dir.file(), key, Backend::Cranelift, true, cap, TEST_MAC);
        let tx = cache.sink().expect("writable");
        for _ in 0..10 {
            tx.save(record(0)).expect("writer alive");
        }
        drop(tx);
        let started = Instant::now();
        while !cache.at_cap.load(Ordering::Relaxed) {
            assert!(started.elapsed() < Duration::from_secs(10), "the writer never reported the cap");
            thread::sleep(Duration::from_millis(1));
        }
        assert!(cache.needs_compaction());
        cache.compact_in_background(HashSet::new());
        cache.close_after_queue();
        let cache = CodeCache::open_with_cap(&dir.file(), key, Backend::Cranelift, true, cap, TEST_MAC);
        assert_eq!(cache.len(), 1, "the compacted copy holds one copy of record 0");
        assert!(!with_suffix(&dir.file(), ".new").exists(), "the copy was adopted");
        let tx = cache.sink().expect("writable");
        tx.save(record(1)).expect("writer alive");
        drop(tx);
        drop(cache);
        let cache = CodeCache::open_with_cap(&dir.file(), key, Backend::Cranelift, true, cap, TEST_MAC);
        assert_eq!(cache.len(), 2);
        let rec = record(1);
        assert!(cache.find(rec.pc, rec.key, &rec.steps).is_some(), "the append after compaction is read back");
    }

    #[test]
    fn a_relocation_past_the_code_is_rejected() {
        let dir = TempDir::new("reloc-range");
        let key = CodeKey(7);
        // Record 0 has 16 bytes of code. An 8-byte field at offset 9 would end one byte past them.
        let mut bad = record(0);
        bad.code.relocs[0].offset = 9;
        write(&dir.file(), key, [bad]);
        let cache = CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC);
        let rec = record(0);
        let entry = cache.find(rec.pc, rec.key, &rec.steps).expect("saved");
        assert_eq!(entry.code(), None);
        // At offset 8 the field ends with the code, and is accepted.
        let dir = TempDir::new("reloc-edge");
        let mut edge = record(0);
        edge.code.relocs[0].offset = 8;
        write(&dir.file(), key, [edge]);
        let cache = CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC);
        let entry = cache.find(rec.pc, rec.key, &rec.steps).expect("saved");
        assert!(entry.code().is_some());
    }

    #[test]
    fn an_unwritable_folder_gives_a_read_only_cache() {
        let folder = env::temp_dir().join(format!("sh4-jit-cache-missing-{}", process::id()));
        let _ = fs::remove_dir_all(&folder);
        let cache = CodeCache::open(&folder.join("code.bin"), CodeKey(7), Backend::Cranelift, true, TEST_MAC);
        assert!(!cache.is_writable());
        assert!(cache.sink().is_none());
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
    }

    /// The compile workers never wait for the writer, so its backlog is bounded by bytes: a warm-up
    /// burst of many small records is kept whole while the writer is busy, and only a record that
    /// would take the backlog past [`QUEUE_BYTES`] is dropped.
    #[test]
    fn the_writer_backlog_is_bounded_by_bytes_not_records() {
        let dir = TempDir::new("backlog");
        let key = CodeKey(7);
        let cache = CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC);
        // Hold the writer inside a compaction, so nothing drains while the records are sent.
        let gate = Arc::new(CopyGate::default());
        cache.compact_gated(HashSet::new(), Arc::clone(&gate));
        let started = Instant::now();
        while !gate.entered.load(Ordering::Acquire) {
            assert!(started.elapsed() < Duration::from_secs(10), "the writer never started the copy");
            thread::sleep(Duration::from_millis(1));
        }
        let sink = cache.sink().expect("writable");
        // Far more records than a burst of compiles used to fit, in far fewer bytes than the cap.
        let n = 3000;
        for i in 0..n {
            assert_eq!(sink.save(record(i)), Ok(()), "record {i} was dropped");
        }
        // A record with more code than the backlog has room for is dropped.
        let mut big = record(n);
        big.code.bytes = vec![0; QUEUE_BYTES];
        assert_eq!(sink.save(big), Err(SaveError::Full));
        gate.open.store(true, Ordering::Release);
        // Once the writer has drained, every byte it held is given back.
        let started = Instant::now();
        while sink.backlog() > 0 {
            assert!(started.elapsed() < Duration::from_secs(10), "the backlog never drained: {}", sink.backlog());
            thread::sleep(Duration::from_millis(1));
        }
        drop(sink);
        cache.close_after_queue();
        let written: u64 = (0..n).map(|i| entry_len(i) as u64).sum();
        let len = fs::metadata(dir.file()).expect("file").len();
        assert_eq!(len, HEADER_LEN as u64 + written, "every record under the cap is written");
    }

    /// When the writer stops (as after a failed write), it gives back the bytes of the records still
    /// queued behind it, and every later save is refused as `Closed`, never as `Full`.
    #[test]
    fn a_stopped_writer_gives_back_its_backlog() {
        let dir = TempDir::new("stopped");
        let cache = CodeCache::open(&dir.file(), CodeKey(7), Backend::Cranelift, true, TEST_MAC);
        let gate = Arc::new(CopyGate::default());
        cache.compact_gated(HashSet::new(), Arc::clone(&gate));
        let started = Instant::now();
        while !gate.entered.load(Ordering::Acquire) {
            assert!(started.elapsed() < Duration::from_secs(10), "the writer never started the copy");
            thread::sleep(Duration::from_millis(1));
        }
        let sink = cache.sink().expect("writable");
        sink.tx.send(WriterMsg::Stop).expect("writer alive");
        for i in 0..5 {
            assert_eq!(sink.save(record(i)), Ok(()), "record {i}");
        }
        assert!(sink.backlog() > 0);
        gate.open.store(true, Ordering::Release);
        let started = Instant::now();
        while !sink.writer_gone() {
            assert!(started.elapsed() < Duration::from_secs(10), "the writer never stopped");
            thread::sleep(Duration::from_millis(1));
        }
        // The records queued behind the stop are never written: their bytes come back.
        let started = Instant::now();
        while sink.backlog() > 0 {
            assert!(started.elapsed() < Duration::from_secs(10), "the stopped writer kept {} bytes", sink.backlog());
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(sink.save(record(5)), Err(SaveError::Closed));
        assert_eq!(sink.backlog(), 0, "a refused save counts nothing");
        drop(sink);
        drop(cache);
    }

    #[test]
    fn dropping_finishes_queued_appends() {
        let dir = TempDir::new("queued");
        let key = CodeKey(7);
        let cache = CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC);
        let tx = cache.sink().expect("writable");
        for i in 0..200 {
            tx.save(record(i)).expect("queued");
        }
        drop(tx);
        drop(cache);
        assert_eq!(CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC).len(), 200);
    }

    #[test]
    fn a_file_shorter_than_the_header_is_empty() {
        let dir = TempDir::new("short");
        let key = CodeKey(7);
        for n in [0usize, 1, 31] {
            fs::write(dir.file(), vec![0xAB; n]).expect("write");
            assert_eq!(CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC).len(), 0);
            // A writable open recreates the file, and the append after it is read back.
            write(&dir.file(), key, [record(0)]);
            assert_eq!(CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC).len(), 1);
        }
    }

    #[test]
    fn appends_cross_batch_boundaries() {
        let dir = TempDir::new("batches");
        let key = CodeKey(7);
        write(&dir.file(), key, (0..600).map(record));
        assert_eq!(CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC).len(), 600);
    }

    #[test]
    fn compaction_keeps_one_copy_of_each_block() {
        let dir = TempDir::new("compact-one");
        let key = CodeKey(7);
        write(&dir.file(), key, [record(0), record(1), record(0), record(0)]);
        let cache = CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC);
        assert_eq!(cache.len(), 4);
        cache.compact_in_background(HashSet::new());
        cache.close_after_queue();
        for _ in 0..2 {
            let cache = CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC);
            assert_eq!(cache.len(), 2);
            for i in 0..2 {
                let rec = record(i);
                let entry = cache.find(rec.pc, rec.key, &rec.steps).expect("saved");
                assert_eq!(entry.code(), Some(rec.code));
            }
        }
    }

    #[test]
    fn compaction_keeps_warm_entries_first_at_the_cap() {
        let dir = TempDir::new("compact-cap");
        let key = CodeKey(7);
        write(&dir.file(), key, (0..4).map(record));
        // Room for records #3 and #4 only, which are the warm entries.
        let cap = (HEADER_LEN + entry_len(2) + entry_len(3)) as u64;
        let warm: HashSet<(u32, Key)> = [2u32, 3].into_iter().map(|i| (record(i).pc, record(i).key)).collect();
        let cache = CodeCache::open_with_cap(&dir.file(), key, Backend::Cranelift, true, cap, TEST_MAC);
        cache.compact_in_background(warm);
        cache.close_after_queue();
        let cache = CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC);
        assert_eq!(cache.len(), 2);
        for i in [2u32, 3] {
            let rec = record(i);
            assert!(cache.find(rec.pc, rec.key, &rec.steps).is_some(), "record {i}");
        }
    }

    #[test]
    fn the_compacted_file_replaces_the_old_one_at_next_open() {
        let dir = TempDir::new("compact-swap");
        let key = CodeKey(7);
        write(&dir.file(), key, [record(0), record(0), record(1)]);
        let cache = CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC);
        cache.compact_in_background(HashSet::new());
        cache.close_after_queue();
        let new_file = with_suffix(&dir.file(), ".new");
        assert!(new_file.exists());
        let cache = CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC);
        assert!(!new_file.exists());
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn dropping_during_compaction_returns_promptly() {
        let dir = TempDir::new("compact-drop");
        let key = CodeKey(7);
        // A full compaction of this many takes about half a second in debug.
        write(&dir.file(), key, (0..20_000).map(record));
        let cache = CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC);
        let gate = Arc::new(CopyGate::default());
        cache.compact_gated(HashSet::new(), Arc::clone(&gate));
        // The writer waits inside the copy, so the drop below always lands mid-copy.
        let started = Instant::now();
        while !gate.entered.load(Ordering::Acquire) {
            assert!(started.elapsed() < Duration::from_secs(10), "the writer never started the copy");
            thread::sleep(Duration::from_millis(1));
        }
        let at = Instant::now();
        drop(cache);
        let took = at.elapsed();
        assert!(!with_suffix(&dir.file(), ".new").exists(), "an aborted compaction leaves no copy");
        assert!(!with_suffix(&dir.file(), ".new.tmp").exists(), "an aborted compaction leaves no temporary copy");
        // Without the abort the drop would wait for the gated copy; the bound leaves room for busy CI runners.
        assert!(took < Duration::from_secs(2), "drop took {took:?}");
    }

    #[test]
    fn a_leftover_tmp_file_is_never_adopted() {
        let dir = TempDir::new("leftover-tmp");
        let key = CodeKey(7);
        write(&dir.file(), key, (0..3).map(record));
        // A header-valid copy cut short: what a crash in the middle of a copy leaves behind.
        let tmp = with_suffix(&dir.file(), ".new.tmp");
        let mut partial = header(key).to_vec();
        partial.extend_from_slice(&[0xAB; 7]);
        fs::write(&tmp, partial).expect("write");
        let cache = CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC);
        assert_eq!(cache.len(), 3);
        for i in 0..3 {
            let rec = record(i);
            assert!(cache.find(rec.pc, rec.key, &rec.steps).is_some(), "record {i}");
        }
        drop(cache);
        assert!(!tmp.exists());
        assert_eq!(CodeCache::open(&dir.file(), key, Backend::Cranelift, true, TEST_MAC).len(), 3);
    }

    #[test]
    fn a_bound_key_is_deterministic() {
        let key = CodeKey(0x1234);
        let parts = [b"firmware".as_slice(), b"machine".as_slice()];
        assert_eq!(key.bound_to(&parts), key.bound_to(&parts));
    }

    #[test]
    fn a_bound_key_changes_when_any_part_changes() {
        let key = CodeKey(0x1234);
        let base = key.bound_to(&[b"firmware".as_slice(), b"machine".as_slice()]);
        assert_ne!(base, key.bound_to(&[b"other".as_slice(), b"machine".as_slice()]));
        assert_ne!(base, key.bound_to(&[b"firmware".as_slice(), b"other".as_slice()]));
        assert_ne!(base, key.bound_to(&[b"firmware".as_slice()]));
    }

    #[test]
    fn a_bound_key_keeps_part_boundaries() {
        let key = CodeKey(0x1234);
        assert_ne!(
            key.bound_to(&[b"ab".as_slice(), b"c".as_slice()]),
            key.bound_to(&[b"a".as_slice(), b"bc".as_slice()])
        );
    }

    #[test]
    fn a_bound_key_differs_from_the_unbound_key() {
        let key = CodeKey(0x1234);
        assert_ne!(key, key.bound_to(&[]));
        assert_ne!(key, key.bound_to(&[b"firmware".as_slice()]));
    }

    #[test]
    fn the_code_key_changes_with_block_timing() {
        for backend in [Backend::Cranelift, Backend::Hand] {
            let exact = code_key(backend, false).expect("key");
            let block = code_key(backend, true).expect("key");
            assert_ne!(exact, block);
        }
    }

    #[test]
    fn the_code_key_changes_with_the_layout() {
        let isa = b"isa";
        let layout = layout_fingerprint();
        assert_eq!(key_from_parts(isa, &layout, false), key_from_parts(isa, &layout.clone(), false));
        // A changed size of `Cpu`, the first bytes of the fingerprint.
        let mut resized = layout.clone();
        resized[0] ^= 1;
        assert_ne!(key_from_parts(isa, &layout, false), key_from_parts(isa, &resized, false));
        // A moved field: the last offset of the list changes, the rest does not.
        let mut moved = layout.clone();
        let last = moved.len() - 1;
        moved[last] ^= 1;
        assert_ne!(key_from_parts(isa, &layout, false), key_from_parts(isa, &moved, false));
    }

    #[test]
    fn layout_offsets_cover_codegen() {
        let sources = [
            include_str!("codegen.rs"),
            include_str!("inline.rs"),
            include_str!("regcache.rs"),
            include_str!("hand/mod.rs"),
            include_str!("hand/arena.rs"),
            include_str!("hand/regmap.rs"),
            include_str!("hand/emit.rs"),
            include_str!("hand/a64.rs"),
            include_str!("hand/x64.rs"),
            include_str!("hand/stubs.rs"),
            include_str!("hand/region.rs"),
            include_str!("hand/lower.rs"),
            include_str!("hand/lower_mem.rs"),
        ];
        let listed: HashSet<&str> = layout_offsets().iter().map(|(name, _)| *name).collect();
        let markers = [
            ("offset_of!(sh4::Cpu, ", "Cpu."),
            ("offset_of!(BlockCtx, ", "BlockCtx."),
            ("offset_of!(Link, ", "Link."),
            ("cpu_off::", "jit_layout::"),
        ];
        for src in sources {
            for (marker, prefix) in markers {
                for (at, _) in src.match_indices(marker) {
                    let field: String = src[at + marker.len()..]
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    let name = format!("{prefix}{field}");
                    assert!(listed.contains(name.as_str()), "{name} is used by codegen but not in layout_offsets");
                }
            }
        }
    }

    /// The version Cargo.lock gives package `name`.
    fn locked_version(name: &str) -> Option<String> {
        // A Windows checkout may turn the lock file's line endings into CRLF.
        let lock = fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.lock"))
            .expect("Cargo.lock")
            .replace("\r\n", "\n");
        let after = lock.split(&format!("name = \"{name}\"\n")).nth(1)?;
        let version = after.lines().next()?.strip_prefix("version = \"")?.split('"').next()?;
        Some(version.to_owned())
    }

    #[test]
    fn cranelift_version_matches_the_lock_file() {
        assert_eq!(locked_version("cranelift-codegen").as_deref(), Some(CRANELIFT_VERSION));
    }

    #[test]
    fn dynasm_version_matches_the_lock_file() {
        assert_eq!(locked_version("dynasm").as_deref(), Some(DYNASM_VERSION));
        assert_eq!(locked_version("dynasmrt").as_deref(), Some(DYNASM_VERSION));
    }
}
