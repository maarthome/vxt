//! Executable-memory arena for the hand-written backend.
//!
//! Write protection differs per OS. arm64 macOS uses one `MAP_JIT` mapping whose write access is
//! toggled per thread (write xor execute, per thread). `x86_64` macOS uses a plain RWX `MAP_JIT`
//! mapping; under Rosetta it keeps the chunks of dropped arenas mapped for reuse (see `os::Pool`).
//! Linux and Windows map the same pages twice, a writable view and an executable view. In every case
//! publishing a block never changes the protection of memory other threads are running. One
//! thread owns the arena at a time; every thread can run what it published. On any other OS
//! nothing can be mapped: [`Arena::publish`] fails, so the backend cannot be set up there.

/// Size of a normal chunk. A block larger than this gets its own chunk.
pub(crate) const CHUNK: usize = 4 << 20;

/// One mapped region: `rw` is where bytes are written, `rx` is where they run (the same address on
/// macOS, where the thread-local `MAP_JIT` write window is used instead of a second view).
struct Chunk {
    rw: *mut u8,
    rx: *mut u8,
    len: usize,
}

pub(crate) struct Arena {
    chunks: Vec<Chunk>,
    /// Index into `chunks` of the chunk blocks are bump-allocated from, if any.
    current: Option<usize>,
    /// Bytes already used in the current chunk.
    used: usize,
    page: usize,
    /// Size of the chunks blocks are bump-allocated from: [`CHUNK`], or one page for the stubs.
    chunk: usize,
}

// SAFETY: the raw pointers refer to mappings owned by this value; moving it to another thread moves
// that ownership. It is not `Sync` (raw pointers), so only one thread publishes at a time.
unsafe impl Send for Arena {}

impl Arena {
    #[allow(clippy::unnecessary_wraps)] // chunks are mapped lazily; kept fallible for the callers' sake
    pub(crate) fn new() -> Result<Arena, String> {
        Ok(Arena::with_chunk(CHUNK))
    }

    /// An arena for the entry stub, which is a few hundred bytes: its chunk is one page, so the
    /// stub does not take a whole [`CHUNK`] (on Windows a section is charged to the commit limit at
    /// its full size). On `x86_64` macOS the chunk stays a [`CHUNK`], so that under Rosetta it goes
    /// to the pool when the `Jit` is dropped (see `os::Pool`); there the memory is committed only
    /// as it is written.
    #[allow(clippy::unnecessary_wraps)] // as `new`
    pub(crate) fn for_stubs() -> Result<Arena, String> {
        let chunk = if cfg!(all(target_os = "macos", target_arch = "x86_64")) { CHUNK } else { os::page_size() };
        Ok(Arena::with_chunk(chunk))
    }

    fn with_chunk(chunk: usize) -> Arena {
        Arena { chunks: Vec::new(), current: None, used: 0, page: os::page_size(), chunk }
    }

    /// Copy `bytes` into executable memory aligned to `align` (a power of two, at most the page
    /// size) and return its executable address. On return the bytes are visible to the
    /// instruction fetch of every thread, provided the caller hands the returned address to the
    /// executing thread with Release/Acquire ordering (a channel or a lock does that).
    pub(crate) fn publish(&mut self, bytes: &[u8], align: usize) -> Result<usize, String> {
        if !align.is_power_of_two() || align > self.page {
            return Err(format!("bad block alignment {align}"));
        }
        let len = bytes.len().max(1);
        if len > self.chunk - align {
            // Its own chunk; the shared chunk keeps serving small blocks.
            let size = (len + self.page - 1) & !(self.page - 1);
            let chunk = os::map(size)?;
            let at = self.chunks.len();
            self.chunks.push(chunk);
            return Ok(self.write(at, 0, bytes));
        }
        let fit = self.current.and_then(|c| {
            let off = (self.used + align - 1) & !(align - 1);
            (off + len <= self.chunks[c].len).then_some((c, off))
        });
        let (c, off) = if let Some(f) = fit {
            f
        } else {
            let chunk = os::map(self.chunk)?;
            self.chunks.push(chunk);
            self.current = Some(self.chunks.len() - 1);
            (self.chunks.len() - 1, 0)
        };
        self.used = off + len;
        Ok(self.write(c, off, bytes))
    }

    fn write(&self, chunk: usize, off: usize, bytes: &[u8]) -> usize {
        let c = &self.chunks[chunk];
        debug_assert!(off + bytes.len() <= c.len);
        // SAFETY: `off + bytes.len() <= c.len` (checked by the callers), so both ranges lie inside
        // the chunk's writable mapping, which this arena owns and no other code writes to.
        unsafe { os::write(c.rw.add(off), c.rx.add(off), bytes) };
        c.rx as usize + off
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        for c in self.chunks.drain(..) {
            // SAFETY: each chunk was produced by `os::map` and is unmapped exactly once; the arena
            // owner promises nothing still runs code from it.
            unsafe { os::unmap(&c) };
        }
    }
}

#[cfg(target_os = "macos")]
mod os {
    use super::Chunk;
    #[cfg(target_arch = "aarch64")]
    use std::ffi::c_void;

    #[cfg(target_arch = "aarch64")]
    unsafe extern "C" {
        fn pthread_jit_write_protect_np(enabled: libc::c_int);
        fn sys_icache_invalidate(start: *mut c_void, len: usize);
    }

    pub(super) fn page_size() -> usize {
        // SAFETY: sysconf has no preconditions.
        unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
    }

    /// Whether this process runs under Rosetta (`sysctl.proc_translated` is 1), read once. A
    /// failed read counts as native.
    #[cfg(target_arch = "x86_64")]
    pub(super) fn translated() -> bool {
        static TRANSLATED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *TRANSLATED.get_or_init(|| {
            let mut value: libc::c_int = 0;
            let mut len = std::mem::size_of::<libc::c_int>();
            // SAFETY: a NUL-terminated name, an output buffer of `len` bytes that lives for the
            // call, and no new value.
            let r = unsafe {
                libc::sysctlbyname(
                    c"sysctl.proc_translated".as_ptr(),
                    (&raw mut value).cast(),
                    &raw mut len,
                    std::ptr::null_mut(),
                    0,
                )
            };
            r == 0 && value == 1
        })
    }

    /// Under Rosetta only: the addresses of [`CHUNK`](super::CHUNK)-sized chunks that arenas gave
    /// back, kept mapped and handed out again instead of being unmapped. Under Rosetta, new code
    /// mapped at an address whose old mapping was unmapped can keep running the old code's
    /// translation (seen as a fragment running another fragment's steps after a flush); writing new
    /// code over a mapping that stays mapped is a change Rosetta detects. Native Intel Macs keep
    /// unmapping. The pool never shrinks: it holds at most as many 4 MiB chunks as were alive at
    /// once. Chunks of any other length (one large block each) are unmapped as usual.
    #[cfg(target_arch = "x86_64")]
    pub(super) struct Pool(std::sync::Mutex<Vec<usize>>);

    #[cfg(target_arch = "x86_64")]
    impl Pool {
        pub(super) const fn new() -> Pool {
            Pool(std::sync::Mutex::new(Vec::new()))
        }

        pub(super) fn lock(&self) -> std::sync::MutexGuard<'_, Vec<usize>> {
            self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
        }
    }

    #[cfg(target_arch = "x86_64")]
    static POOL: Pool = Pool::new();

    pub(super) fn map(len: usize) -> Result<Chunk, String> {
        #[cfg(target_arch = "x86_64")]
        return map_in(&POOL, len);
        #[cfg(not(target_arch = "x86_64"))]
        mmap(len)
    }

    /// [`map`] taking pooled chunks from `pool` (see [`Pool`]).
    #[cfg(target_arch = "x86_64")]
    pub(super) fn map_in(pool: &Pool, len: usize) -> Result<Chunk, String> {
        if len == super::CHUNK
            && translated()
            && let Some(p) = pool.lock().pop()
        {
            return Ok(Chunk { rw: p as *mut u8, rx: p as *mut u8, len });
        }
        mmap(len)
    }

    fn mmap(len: usize) -> Result<Chunk, String> {
        // SAFETY: an anonymous private mapping with a null hint; the result is checked.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(format!("mmap(MAP_JIT, {len}) failed: {}", std::io::Error::last_os_error()));
        }
        Ok(Chunk { rw: p.cast(), rx: p.cast(), len })
    }

    pub(super) unsafe fn unmap(c: &Chunk) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the caller's contract, passed on.
        unsafe {
            unmap_into(&POOL, c);
        }
        #[cfg(not(target_arch = "x86_64"))]
        // SAFETY: the caller guarantees `c` is a live mapping from `map`.
        unsafe {
            libc::munmap(c.rx.cast(), c.len);
        }
    }

    /// [`unmap`] giving pooled chunks to `pool` (see [`Pool`]).
    ///
    /// # Safety
    /// `c` is a live mapping from [`map_in`] that no thread runs code from any more.
    #[cfg(target_arch = "x86_64")]
    pub(super) unsafe fn unmap_into(pool: &Pool, c: &Chunk) {
        if c.len == super::CHUNK && translated() {
            pool.lock().push(c.rx as usize);
            return;
        }
        // SAFETY: the caller guarantees `c` is a live mapping from `map_in`.
        unsafe { libc::munmap(c.rx.cast(), c.len) };
    }

    pub(super) unsafe fn write(rw: *mut u8, rx: *mut u8, bytes: &[u8]) {
        // SAFETY: the caller guarantees the destination range is inside a live chunk. The write
        // window is per-thread, so threads running code from the chunk are unaffected.
        unsafe {
            #[cfg(target_arch = "aarch64")]
            pthread_jit_write_protect_np(0); // not nesting-safe: never call `publish` inside another JIT write window on this thread
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), rw, bytes.len());
            #[cfg(target_arch = "aarch64")]
            {
                pthread_jit_write_protect_np(1);
                sys_icache_invalidate(rx.cast(), bytes.len());
            }
        }
        let _ = rx;
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod os {
    use super::Chunk;

    #[cfg(target_arch = "aarch64")]
    unsafe extern "C" {
        fn __clear_cache(start: *mut libc::c_void, end: *mut libc::c_void);
    }

    pub(super) fn page_size() -> usize {
        // SAFETY: sysconf has no preconditions.
        unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
    }

    pub(super) fn map(len: usize) -> Result<Chunk, String> {
        // MFD_EXEC: under vm.memfd_noexec=1 a memfd made without it is sealed noexec, so the RX
        // view would fail. Kernels before 6.3 reject the flag with EINVAL, so retry without it.
        const MFD_EXEC: libc::c_uint = 0x0010;
        // SAFETY: memfd_create is given a NUL-terminated name; the result is checked.
        let mut fd = unsafe {
            libc::memfd_create(c"vxt-jit".as_ptr(), libc::MFD_CLOEXEC | MFD_EXEC)
        };
        if fd < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINVAL) {
            // SAFETY: as above.
            fd = unsafe { libc::memfd_create(c"vxt-jit".as_ptr(), libc::MFD_CLOEXEC) };
        }
        if fd < 0 {
            return Err(format!("memfd_create failed: {}", std::io::Error::last_os_error()));
        }
        let view = |prot: libc::c_int| {
            // SAFETY: maps `len` bytes of the memfd that `ftruncate` below sized; result checked.
            let p = unsafe {
                libc::mmap(std::ptr::null_mut(), len, prot, libc::MAP_SHARED, fd, 0)
            };
            (p != libc::MAP_FAILED).then_some(p.cast::<u8>())
        };
        // SAFETY: fd is a valid memfd.
        let sized = unsafe { libc::ftruncate(fd, len as libc::off_t) } == 0;
        let rw = if sized { view(libc::PROT_READ | libc::PROT_WRITE) } else { None };
        let rx = if rw.is_some() { view(libc::PROT_READ | libc::PROT_EXEC) } else { None };
        let err = std::io::Error::last_os_error();
        // SAFETY: fd is valid and no longer needed; the mappings keep the memory alive.
        unsafe { libc::close(fd) };
        match (rw, rx) {
            (Some(rw), Some(rx)) => Ok(Chunk { rw, rx, len }),
            (Some(rw), None) => {
                // SAFETY: `rw` is the live mapping created above.
                unsafe { libc::munmap(rw.cast(), len) };
                Err(format!("mapping the executable view ({len} bytes) failed: {err}"))
            }
            _ => Err(format!("creating the code memfd ({len} bytes) failed: {err}")),
        }
    }

    pub(super) unsafe fn unmap(c: &Chunk) {
        // SAFETY: the caller guarantees both views are live mappings from `map`.
        unsafe {
            libc::munmap(c.rw.cast(), c.len);
            libc::munmap(c.rx.cast(), c.len);
        }
    }

    pub(super) unsafe fn write(rw: *mut u8, rx: *mut u8, bytes: &[u8]) {
        // SAFETY: the caller guarantees the destination range is inside a live chunk.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), rw, bytes.len());
            #[cfg(target_arch = "aarch64")]
            __clear_cache(rx.cast(), rx.add(bytes.len()).cast());
        }
        let _ = rx;
    }
}

#[cfg(windows)]
mod os {
    use super::Chunk;
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_EXECUTE, FILE_MAP_READ, FILE_MAP_WRITE, MapViewOfFile,
        PAGE_EXECUTE_READWRITE, UnmapViewOfFile,
    };
    use windows_sys::Win32::System::SystemInformation::GetSystemInfo;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    pub(super) fn page_size() -> usize {
        // SAFETY: GetSystemInfo fills the zeroed out-struct it is given.
        let info = unsafe {
            let mut info = std::mem::zeroed();
            GetSystemInfo(std::ptr::from_mut(&mut info));
            info
        };
        info.dwPageSize as usize
    }

    pub(super) fn map(len: usize) -> Result<Chunk, String> {
        // SAFETY: an unnamed pagefile-backed section of `len` bytes; the handle is checked.
        let h = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_EXECUTE_READWRITE,
                ((len as u64) >> 32) as u32,
                len as u32,
                std::ptr::null(),
            )
        };
        if h.is_null() {
            return Err(format!("CreateFileMappingW({len}) failed: {}", std::io::Error::last_os_error()));
        }
        // SAFETY: `h` is a valid section handle of `len` bytes.
        let rw = unsafe { MapViewOfFile(h, FILE_MAP_WRITE, 0, 0, len) };
        // SAFETY: as above.
        let rx = unsafe { MapViewOfFile(h, FILE_MAP_READ | FILE_MAP_EXECUTE, 0, 0, len) };
        let err = std::io::Error::last_os_error();
        // SAFETY: `h` is valid and no longer needed; the views keep the section alive.
        unsafe { CloseHandle(h) };
        if !rw.Value.is_null() && !rx.Value.is_null() {
            return Ok(Chunk { rw: rw.Value.cast(), rx: rx.Value.cast(), len });
        }
        // SAFETY: each non-null view is a live mapping created above.
        unsafe {
            if !rw.Value.is_null() {
                UnmapViewOfFile(rw);
            }
            if !rx.Value.is_null() {
                UnmapViewOfFile(rx);
            }
        }
        Err(format!("MapViewOfFile({len}) failed: {err}"))
    }

    pub(super) unsafe fn unmap(c: &Chunk) {
        use windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS;
        // SAFETY: the caller guarantees both views are live mappings from `map`.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: c.rw.cast() });
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: c.rx.cast() });
        }
    }

    pub(super) unsafe fn write(rw: *mut u8, rx: *mut u8, bytes: &[u8]) {
        // SAFETY: the caller guarantees the destination range is inside a live chunk.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), rw, bytes.len());
            FlushInstructionCache(GetCurrentProcess(), rx.cast(), bytes.len());
        }
    }
}

/// Any other OS: no executable memory, so publishing fails and the backend cannot be set up (the
/// JIT runs on Cranelift there, see `Backend::DEFAULT`).
#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "android", windows)))]
mod os {
    use super::Chunk;

    pub(super) fn page_size() -> usize {
        4096
    }

    pub(super) fn map(_len: usize) -> Result<Chunk, String> {
        Err("the hand-written backend does not support this OS".to_owned())
    }

    /// Never called: [`map`] makes no chunk.
    pub(super) unsafe fn unmap(_c: &Chunk) {}

    /// Never called: [`map`] makes no chunk.
    pub(super) unsafe fn write(_rw: *mut u8, _rx: *mut u8, _bytes: &[u8]) {}
}

#[cfg(all(test, any(target_os = "macos", target_os = "linux", target_os = "android", windows)))]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[cfg(target_arch = "aarch64")]
    fn ret_imm(imm: u16) -> Vec<u8> {
        let mut v = (0x5280_0000u32 | (u32::from(imm) << 5)).to_le_bytes().to_vec();
        v.extend_from_slice(&0xd65f_03c0u32.to_le_bytes());
        v
    }
    #[cfg(target_arch = "x86_64")]
    fn ret_imm(imm: u16) -> Vec<u8> {
        let mut v = vec![0xb8];
        v.extend_from_slice(&u32::from(imm).to_le_bytes());
        v.push(0xc3);
        v
    }
    #[cfg(target_arch = "aarch64")]
    const NOP: [u8; 4] = 0xd503_201fu32.to_le_bytes();
    #[cfg(target_arch = "x86_64")]
    const NOP: [u8; 1] = [0x90];

    type F = unsafe extern "C" fn() -> u32;

    fn call(p: usize) -> u32 {
        // SAFETY: `p` was returned by `publish` for a block of `ret_imm` code with the C ABI.
        unsafe { std::mem::transmute::<usize, F>(p)() }
    }

    #[test]
    fn arena_runs_published_code() {
        let mut a = Arena::new().unwrap();
        let p = a.publish(&ret_imm(42), 16).unwrap();
        assert_eq!(p % 16, 0);
        assert_eq!(call(p), 42);
    }

    #[test]
    fn arena_packs_blocks_and_grows() {
        let mut a = Arena::new().unwrap();
        let ps: Vec<usize> = (0..100_000u32)
            .map(|i| a.publish(&ret_imm((i % 60_000) as u16), 16).unwrap())
            .collect();
        assert!(ps.iter().all(|p| p % 16 == 0));
        assert_eq!(ps.iter().collect::<std::collections::HashSet<_>>().len(), ps.len());
        for &i in &[0usize, 1, 65_535, 99_999] {
            assert_eq!(call(ps[i]), (i as u32) % 60_000);
        }
        assert!(ps[0].abs_diff(ps[1]) < 4096, "blocks are packed, not one per page");
    }

    #[test]
    fn arena_moves_to_a_new_chunk_when_full() {
        let mut a = Arena::new().unwrap();
        let big = ret_imm(9);
        let mut padded = NOP.repeat((CHUNK / 2) / NOP.len());
        padded.extend_from_slice(&big);
        let ps: Vec<usize> = (0..5).map(|_| a.publish(&padded, 16).unwrap()).collect();
        assert!(a.chunks.len() >= 3, "5 half-chunk blocks need at least 3 chunks");
        for p in ps {
            assert_eq!(call(p), 9);
        }
    }

    #[test]
    fn arena_publishes_while_another_thread_runs() {
        // The worker thread owns the arena; this thread only receives addresses and runs them.
        const N: u32 = 20_000;
        let (tx, rx) = mpsc::channel::<(u32, usize)>();
        let worker = std::thread::spawn(move || {
            let mut a = Arena::new().unwrap();
            for i in 0..N {
                let p = a.publish(&ret_imm(i as u16), 16).unwrap();
                tx.send((i, p)).unwrap();
            }
            a // keep the mappings alive until the runner is done
        });
        let mut first = None;
        let mut last = 0;
        for (i, p) in rx {
            let f = *first.get_or_insert(p);
            assert_eq!(call(p), i % 65_536);
            // Re-run the oldest block while the worker keeps writing next to it.
            assert_eq!(call(f), 0);
            last = i;
        }
        assert_eq!(last, N - 1);
        drop(worker.join().unwrap());
    }

    /// Arenas made and dropped one after the other on a worker thread, as flushes do (on x86-64
    /// macOS the chunks come back from the pool at the same addresses): each round's code runs as
    /// published on this thread, never as an earlier round's code at the same address.
    #[test]
    fn a_new_arena_runs_its_own_code_where_a_dropped_one_was() {
        const ROUNDS: u16 = 300;
        let (tx, rx) = mpsc::channel::<(u16, Vec<usize>)>();
        let (ack_tx, ack_rx) = mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            for r in 0..ROUNDS {
                let mut a = Arena::new().unwrap();
                let ps = (0..8).map(|i| a.publish(&ret_imm(r * 8 + i), 16).unwrap()).collect();
                tx.send((r, ps)).unwrap();
                // Drop the arena only after the runner is done with its code.
                ack_rx.recv().unwrap();
            }
        });
        for (r, ps) in rx {
            for (i, &p) in ps.iter().enumerate() {
                // Many times: hot code is where a stale translation would be kept.
                for _ in 0..100 {
                    assert_eq!(call(p), u32::from(r * 8) + i as u32, "round {r} block {i}");
                }
            }
            ack_tx.send(()).unwrap();
        }
        worker.join().unwrap();
    }

    /// The Rosetta workaround is on when the process is translated: a chunk given back is the next
    /// chunk handed out, at the same address, while a chunk of another length is unmapped. This
    /// goes through `os::map_in`/`os::unmap_into`, the path `Arena::publish` and `Arena`'s drop
    /// take, with a pool of its own: the process-wide pool is shared with tests running in
    /// parallel, which could take the chunk in between.
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    #[test]
    fn under_rosetta_a_dropped_chunk_is_the_next_one_handed_out() {
        if !os::translated() {
            // Native Intel Mac: chunks are unmapped as usual, nothing to check.
            return;
        }
        let pool = os::Pool::new();
        let first = os::map_in(&pool, CHUNK).unwrap();
        // SAFETY: the code is written inside the live chunk just mapped.
        unsafe { os::write(first.rw, first.rx, &ret_imm(1)) };
        assert_eq!(call(first.rx as usize), 1);
        let at = first.rx as usize;
        // SAFETY: `first` is live and nothing runs its code any more.
        unsafe { os::unmap_into(&pool, &first) };
        // Kept mapped in the pool, not unmapped (mmap could hand back the same address anyway).
        assert_eq!(pool.lock().as_slice(), &[at], "the dropped chunk is pooled");
        let second = os::map_in(&pool, CHUNK).unwrap();
        assert_eq!(second.rx as usize, at, "the dropped chunk is reused");
        // SAFETY: as above.
        unsafe { os::write(second.rw, second.rx, &ret_imm(2)) };
        assert_eq!(call(second.rx as usize), 2);
        let big = os::map_in(&pool, 2 * CHUNK).unwrap();
        // SAFETY: both are live and run nothing.
        unsafe {
            os::unmap_into(&pool, &big);
            os::unmap_into(&pool, &second);
        }
        assert_eq!(pool.lock().as_slice(), &[at], "only chunks of CHUNK bytes are pooled");
        // Leave nothing mapped behind: the test's pool is dropped here.
        // SAFETY: the pooled chunk is live and runs nothing.
        unsafe { libc::munmap(at as *mut libc::c_void, CHUNK) };
    }

    /// The stub arena maps one page (a whole chunk on `x86_64` macOS, for the Rosetta pool), and a
    /// block larger than that still gets a chunk of its own.
    #[test]
    fn the_stub_arena_maps_one_page() {
        let page = os::page_size();
        let expected = if cfg!(all(target_os = "macos", target_arch = "x86_64")) { CHUNK } else { page };
        let mut a = Arena::for_stubs().unwrap();
        let p = a.publish(&ret_imm(5), 16).unwrap();
        assert_eq!(call(p), 5);
        assert_eq!(a.chunks.iter().map(|c| c.len).collect::<Vec<_>>(), [expected]);
        let tail = ret_imm(6);
        let mut block = NOP.repeat((expected + 64) / NOP.len());
        block.extend_from_slice(&tail);
        let q = a.publish(&block, 16).unwrap();
        assert_eq!(call(q), 6);
        assert_eq!(a.chunks.len(), 2);
        assert!(a.chunks[1].len >= block.len() && a.chunks[1].len % page == 0);
    }

    #[test]
    fn arena_takes_a_block_larger_than_a_chunk() {
        let mut a = Arena::new().unwrap();
        let tail = ret_imm(7);
        let mut block = NOP.repeat((5 << 20) / NOP.len() - tail.len().div_ceil(NOP.len()));
        block.extend_from_slice(&tail);
        assert!(block.len() > CHUNK);
        let small = a.publish(&ret_imm(1), 16).unwrap();
        let p = a.publish(&block, 16).unwrap();
        assert_eq!(call(p), 7);
        // The shared chunk still serves small blocks afterwards.
        let after = a.publish(&ret_imm(2), 16).unwrap();
        assert!(after.abs_diff(small) < 4096);
        assert_eq!(call(after), 2);
    }
}
