//! The compile worker: threads that each own a code generator (a Cranelift module, or an arena for
//! the hand-written backend) and turn regions into finished code, so that the emulation thread
//! never generates code (see `docs/jit.md`, *Asynchronous compilation*).
//!
//! A job carries a [`Region`] (plain data: the steps and keys read from guest memory on the
//! emulation thread) and gets back the code's address, its profile counters and the region itself.
//! The generator lives on its worker thread only. Code is never called from the worker. The
//! emulation thread installs a result after checking that the guest bytes it was compiled from are
//! still there (see `Jit::accept`); the channel that carries the address gives the Release/Acquire
//! ordering the arena's `publish` requires.

use std::cell::Cell;
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Module};

use crate::Backend;
use crate::code_cache::{Record, SaveError, SavedEntry, Sink};
use crate::codegen;
use crate::hand::{self, arena::Arena};
use crate::region::Region;
use crate::saved::{self, SavedCode};

/// Where code is generated and published: a Cranelift module and its helper, or an arena of the
/// hand-written backend.
pub(crate) enum Target<'a> {
    Cranelift(&'a mut JITModule, FuncId),
    Hand(&'a mut Arena),
}

/// A compile thread's own code generator, for one backend.
pub(crate) enum Gen {
    Cranelift(Box<JITModule>, FuncId),
    Hand(Arena),
}

impl Gen {
    /// A new generator for `backend`.
    pub(crate) fn new(backend: Backend) -> Result<Gen, String> {
        Ok(match backend {
            Backend::Cranelift => {
                let (module, helper) = codegen::new_module()?;
                Gen::Cranelift(Box::new(module), helper)
            }
            Backend::Hand => Gen::Hand(Arena::new()?),
        })
    }

    fn target(&mut self) -> Target<'_> {
        match self {
            Gen::Cranelift(module, helper) => Target::Cranelift(module, *helper),
            Gen::Hand(arena) => Target::Hand(arena),
        }
    }
}

/// Finished code, as the worker hands it back.
pub(crate) struct Built {
    /// Address of the code: a `runtime::BlockFn` (Cranelift), or the fragment's first unit head
    /// (hand-written). Valid while the module or arena that holds it lives.
    pub func: usize,
    /// The address of each unit's head (hand-written backend; empty for Cranelift, whose function
    /// finds the unit from the CPU's PC).
    pub heads: Vec<usize>,
    /// Profile counters (empty unless profiling).
    pub counters: Box<[Cell<u64>]>,
    /// Kind of each counter.
    pub kinds: Vec<u8>,
    /// Nanoseconds spent generating and finalizing the code.
    pub nanos: u64,
}

/// Generate and publish the code of one region in `target` (for Cranelift: define and finalize the
/// function). The synchronous path and the worker both compile through this, so their code is the
/// same. `block_timing` is the cache's timing mode (see `Jit::set_block_timing`). With `keep`, the
/// code is also returned as saved code (see [`saved::to_saved`]); `None` when it has a relocation
/// the saved form cannot hold. Hand-written code has none.
#[allow(
    clippy::too_many_arguments,
    reason = "the region, the chain threshold, the timing, the counters and the keep flag"
)]
pub(crate) fn build(
    target: Target<'_>,
    name: &str,
    region: &Region,
    hot: Option<u64>,
    profile: bool,
    block_timing: bool,
    keep: bool,
) -> Result<(Built, Option<SavedCode>), String> {
    let started = Instant::now();
    let nanos = || u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    match target {
        Target::Cranelift(module, helper) => {
            let code = codegen::compile_region_code(module, helper, name, region, hot, profile, block_timing)?;
            let saved = if keep { saved::to_saved(&code, helper) } else { None };
            module
                .define_function_bytes(code.func, code.alignment, &code.bytes, &code.relocs)
                .map_err(|e| e.to_string())?;
            module.finalize_definitions().map_err(|e| e.to_string())?;
            let func = module.get_finalized_function(code.func) as usize;
            let built = Built { func, heads: Vec::new(), counters: code.counters, kinds: code.kinds, nanos: nanos() };
            Ok((built, saved))
        }
        Target::Hand(arena) => {
            let code = hand::compile_region(region, hot, profile, block_timing)?;
            // Profile code holds the counters' address: it is never saved.
            let saved = (keep && !profile).then(|| SavedCode {
                alignment: code.align as u64,
                bytes: code.bytes.clone(),
                relocs: Vec::new(),
            });
            let func = arena.publish(&code.bytes, code.align)?;
            let heads = code.heads.iter().map(|h| func + h).collect();
            Ok((Built { func, heads, counters: code.counters, kinds: code.kinds, nanos: nanos() }, saved))
        }
    }
}

/// A request for the worker.
pub(crate) struct Job {
    /// Request id, unique over the life of the cache (see `Jit::pending`).
    pub id: u64,
    /// The block to compile (one unit).
    pub region: Region,
    /// Where the code comes from.
    pub source: Source,
}

/// Where a job's code comes from.
pub(crate) enum Source {
    /// Compile the region. With `save`, the code is also sent to the code cache's writer.
    Compile {
        /// Chain-attempt threshold before hot blocks leave for region promotion (`None` disables).
        hot: Option<u64>,
        /// Whether to add profile counters.
        profile: bool,
        /// The timing mode to generate code for (see `Jit::set_block_timing`).
        block_timing: bool,
        /// The code cache's sink, when the compiled code is to be saved.
        save: Option<Sink>,
    },
    /// Define the code saved in the cache, without compiling it.
    Saved(SavedEntry),
}

/// A finished request: the region comes back with the result.
pub(crate) struct Done {
    /// The request id.
    pub id: u64,
    /// The region that was compiled.
    pub region: Region,
    /// The code, or why it could not be made.
    pub result: Result<Built, String>,
    /// The code came from the code cache.
    pub from_cache: bool,
    /// The compiled code was handed to the cache's writer.
    pub saved: bool,
    /// The compiled code could not be handed to the writer: its queue was full.
    pub dropped: bool,
}

enum Msg {
    Job(Job),
    /// The cache was flushed: start a new generator (dropping the old code).
    Reset,
}

/// Handle to the compile threads. Each thread owns its own generator; jobs are dealt to them in turn.
/// Dropping the handle stops the threads after the jobs in progress.
pub(crate) struct Worker {
    jobs: Vec<Sender<Msg>>,
    rx: Receiver<Done>,
    cancel: Arc<AtomicBool>,
    handles: Vec<JoinHandle<()>>,
    next: usize,
    /// How many of the threads take new requests (the first `active`).
    active: usize,
}

impl Worker {
    /// Start `threads` compile threads, each with its own generator for `backend`. Fails if the
    /// backend cannot target this host.
    pub(crate) fn spawn(threads: usize, backend: Backend) -> Result<Self, String> {
        // Check on this thread that a generator can be made, so the error reaches the caller.
        let probe = Gen::new(backend)?;
        drop(probe);
        let (done_tx, rx) = channel::<Done>();
        let cancel = Arc::new(AtomicBool::new(false));
        // Built up in place, so a thread that cannot be started drops the handle, and the threads
        // already started are stopped and joined rather than left running.
        let mut worker = Self { jobs: Vec::new(), rx, cancel, handles: Vec::new(), next: 0, active: 1 };
        for i in 0..threads.max(1) {
            let (tx, job_rx) = channel::<Msg>();
            let done = done_tx.clone();
            let stop = Arc::clone(&worker.cancel);
            let handle = std::thread::Builder::new()
                .name(format!("sh4-jit-compile-{i}"))
                .spawn(move || {
                    background_qos();
                    serve(&job_rx, &done, &stop, backend);
                })
                .map_err(|e| e.to_string())?;
            worker.jobs.push(tx);
            worker.handles.push(handle);
        }
        worker.active = worker.jobs.len();
        Ok(worker)
    }

    /// Deal new requests to the first `n` threads (at least one, at most all). The others keep
    /// running and keep the code they compiled: their generators own it, so they are not dropped.
    pub(crate) fn set_active(&mut self, n: usize) {
        if self.jobs.is_empty() {
            return;
        }
        self.active = n.clamp(1, self.jobs.len());
    }

    /// Queue a request on the next active thread.
    pub(crate) fn submit(&mut self, job: Job) {
        if self.jobs.is_empty() {
            return;
        }
        let i = self.next % self.active;
        self.next = self.next.wrapping_add(1);
        let _ = self.jobs[i].send(Msg::Job(job));
    }

    /// Start a new generator on every thread (after a flush), including the idle ones. The caller
    /// has already removed every entry whose code the old generators hold.
    pub(crate) fn reset(&self) {
        for tx in &self.jobs {
            let _ = tx.send(Msg::Reset);
        }
    }

    /// The next finished request, if one is ready. Never blocks.
    pub(crate) fn try_recv(&self) -> Option<Done> {
        self.rx.try_recv().ok()
    }

    /// Block until the next finished request arrives.
    pub(crate) fn recv_blocking(&self) -> Option<Done> {
        self.rx.recv().ok()
    }

    /// Wait up to `d` for the next finished request.
    pub(crate) fn recv_timeout(&self, d: Duration) -> Option<Done> {
        self.rx.recv_timeout(d).ok()
    }
}

impl Drop for Worker {
    /// Stops the threads: jobs still queued are dropped, the ones in progress finish, then the
    /// threads join.
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        self.jobs.clear();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

/// A thread's body: serve jobs until the handle is dropped.
///
/// Ready messages are drained into three local priority lanes so cache installs (`Saved`) and
/// single-block compiles (currently running interpreted on the emulation thread) always run ahead
/// of speculative multi-block region promotions. `Msg::Reset` replaces the generator immediately;
/// pre-reset jobs still return `Done` so `Jit::in_flight` stays exact and `Jit::accept` discards
/// their stale request ids.
fn serve(jobs: &Receiver<Msg>, done: &Sender<Done>, stop: &AtomicBool, backend: Backend) {
    let mut gen_ = Gen::new(backend).ok();
    let mut seq = 0u64;
    let mut saved_q: VecDeque<Job> = VecDeque::new();
    let mut block_q: VecDeque<Job> = VecDeque::new();
    let mut region_q: VecDeque<Job> = VecDeque::new();
    let mut disconnected = false;
    let push_msg = |msg: Msg,
                    gen_: &mut Option<Gen>,
                    saved_q: &mut VecDeque<Job>,
                    block_q: &mut VecDeque<Job>,
                    region_q: &mut VecDeque<Job>| {
        match msg {
            Msg::Reset => {
                // Drop the old generator (and its code) before making the new one.
                *gen_ = None;
                *gen_ = Gen::new(backend).ok();
            }
            Msg::Job(job) => {
                if matches!(job.source, Source::Saved(_)) {
                    saved_q.push_back(job);
                } else if job.region.units.len() > 1 {
                    region_q.push_back(job);
                } else {
                    block_q.push_back(job);
                }
            }
        }
    };
    loop {
        if stop.load(Ordering::Acquire) {
            break;
        }
        if saved_q.is_empty() && block_q.is_empty() && region_q.is_empty() {
            if disconnected {
                break;
            }
            match jobs.recv() {
                Ok(msg) => push_msg(msg, &mut gen_, &mut saved_q, &mut block_q, &mut region_q),
                Err(_) => break,
            }
        }
        loop {
            match jobs.try_recv() {
                Ok(msg) => push_msg(msg, &mut gen_, &mut saved_q, &mut block_q, &mut region_q),
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        if stop.load(Ordering::Acquire) {
            break;
        }
        let Some(job) = saved_q.pop_front().or_else(|| block_q.pop_front()).or_else(|| region_q.pop_front()) else {
            continue;
        };
        let Job { id, region, source } = job;
        let from_cache = matches!(source, Source::Saved(_));
        let (result, saved, dropped) = match gen_.as_mut() {
            Some(g) => {
                seq += 1;
                let name = format!("sh4_async_{seq}");
                // A panic in code generation must not take the thread down: the request
                // fails and its block stays interpreted.
                match catch_unwind(AssertUnwindSafe(|| make(g.target(), &name, &region, source))) {
                    Ok(made) => made,
                    Err(_) => (Err("code generation panicked".to_string()), false, false),
                }
            }
            None => (Err("no code generator on the compile thread".to_string()), false, false),
        };
        if done.send(Done { id, region, result, from_cache, saved, dropped }).is_err() {
            break;
        }
    }
}

/// Make the code of one job in `t`: defined from the cache's saved code, or compiled from the
/// region (and handed to the cache's writer when it is to be saved). Returns the result, whether the
/// code was saved, and whether it was dropped because the writer's backlog had no room for it.
fn make(t: Target<'_>, name: &str, region: &Region, source: Source) -> (Result<Built, String>, bool, bool) {
    match source {
        Source::Saved(entry) => (define_saved_entry(t, name, &entry), false, false),
        Source::Compile { hot, profile, block_timing, save: None } => {
            (build(t, name, region, hot, profile, block_timing, false).map(|(built, _)| built), false, false)
        }
        Source::Compile { hot, profile, block_timing, save: Some(tx) } => {
            match build(t, name, region, hot, profile, block_timing, true) {
                Ok((built, Some(code))) => {
                    let unit = &region.units[0];
                    let rec = Record { pc: unit.pc, key: unit.key, steps: unit.steps.clone(), code };
                    match tx.save(rec) {
                        Ok(()) => (Ok(built), true, false),
                        Err(SaveError::Full) => (Ok(built), false, true),
                        Err(SaveError::Closed) => (Ok(built), false, false),
                    }
                }
                Ok((built, None)) => (Ok(built), false, false),
                Err(e) => (Err(e), false, false),
            }
        }
    }
}

/// Define the saved code of `entry` as `name` in `t` (Cranelift: define and finalize it; hand-written:
/// publish its bytes). A malformed entry is an error, and so is hand-written code with relocations,
/// which that backend never makes.
fn define_saved_entry(t: Target<'_>, name: &str, entry: &SavedEntry) -> Result<Built, String> {
    let started = Instant::now();
    let code = entry.code().ok_or_else(|| "malformed code cache entry".to_string())?;
    let (func, heads) = match t {
        Target::Cranelift(m, helper) => {
            let func = saved::define_saved(m, helper, name, &code)?;
            m.finalize_definitions().map_err(|e| e.to_string())?;
            (m.get_finalized_function(func) as usize, Vec::new())
        }
        Target::Hand(arena) => {
            if !code.relocs.is_empty() {
                return Err("saved hand-written code has relocations".to_string());
            }
            let align = usize::try_from(code.alignment).map_err(|e| e.to_string())?;
            let func = arena.publish(&code.bytes, align)?;
            (func, vec![func])
        }
    };
    let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    Ok(Built { func, heads, counters: Box::new([]), kinds: Vec::new(), nanos })
}

/// Put the calling compile thread in the `QOS_CLASS_UTILITY` scheduling class on macOS, so compiling
/// never competes with the host's audio threads or the emulation thread. A pending block simply runs
/// in the interpreter a little longer. No effect elsewhere: on Windows a below-normal thread gets no
/// time while normal-priority threads keep every core busy, as a loaded DAW does, and a start with
/// no compiled code then never finished booting.
#[cfg(target_os = "macos")]
pub(crate) fn background_qos() {
    /// `QOS_CLASS_UTILITY` from `<sys/qos.h>`.
    const UTILITY: u32 = 0x11;
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    }
    // SAFETY: takes a QoS class constant and a priority offset; it only changes the calling
    // thread's scheduling class and reads no memory of ours.
    let _ = unsafe { pthread_set_qos_class_self_np(UTILITY, 0) };
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn background_qos() {}

#[cfg(test)]
mod tests {
    use super::Worker;

    #[test]
    fn set_active_clamps_to_the_thread_count() {
        let mut worker = Worker::spawn(3, crate::Backend::from_env()).expect("a compile thread");
        worker.set_active(0);
        assert_eq!(worker.active, 1);
        worker.set_active(9);
        assert_eq!(worker.active, 3);
        worker.set_active(2);
        assert_eq!(worker.active, 2);
    }
}
