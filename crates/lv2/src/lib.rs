//! VXT as an LV2 instrument: the V-Synth XT emulator behind a hand-written LV2 C ABI, with no
//! bindings crate, so it builds on a Raspberry Pi with nothing but the engine's own dependencies.
//!
//! Upstream ships VST3, CLAP and (on macOS) an Audio Unit through nih-plug, which has no LV2
//! target. This crate wraps `vxt-engine` directly instead: the engine already runs the emulated
//! board on its own worker thread and streams 44.1 kHz stereo through a wait-free port, so the
//! audio thread here only moves frames, stamps MIDI and reads meters.
//!
//! What the host sees: MIDI in, stereo in (the V-Synth's `ExtIn` and the VC-2 vocoder use it),
//! stereo out, input and output levels, the five performance controllers the XT rack lacks, and
//! five output meters — latency, status, boot progress, speed and dropouts. The speed meter is
//! the emulator's throughput against the real hardware's 240 MHz: at or below 1.0 the machine
//! cannot out-run the synth it is emulating, which is the number to watch on a Pi.
//!
//! The Roland OS package is never bundled. It is found at run time (see [`paths`]), and a host
//! that saves plugin state remembers the path it was given.

mod lv2_sys;
#[cfg(feature = "ui")]
mod lv2ui_sys;
mod paths;
#[cfg(feature = "ui")]
mod ui;

use std::ffi::{CStr, c_char, c_void};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use lv2_sys::{
	AtomEvent, AtomSequence, AtomSequenceBody, Descriptor, Feature, LV2Handle, STATE_ERR_NO_PROPERTY, STATE_POD_PORTABLE,
	STATE_SUCCESS, StateHandle, StateInterface, StateRetrieveFunction, StateStoreFunction, Urid, UridMap, pad_size,
};
use vxt_engine::controllers::{CHANNEL, Controller, cc};
use vxt_engine::{AudioPort, CardMode, Config, ENGINE_RATE, Engine, EngineHandle, HostResampler, InputResampler, Options, Status};

/// The plugin's URI. The TTL in `lv2/` must name the same one.
const PLUGIN_URI: &CStr = c"https://github.com/maarthome/vxt#lv2";
/// State property holding the package path.
const PACKAGE_URI: &CStr = c"https://github.com/maarthome/vxt#package";

const URID_MAP_URI: &CStr = c"http://lv2plug.in/ns/ext/urid#map";
const MIDI_EVENT_URI: &CStr = c"http://lv2plug.in/ns/ext/midi#MidiEvent";
const ATOM_STRING_URI: &CStr = c"http://lv2plug.in/ns/ext/atom#String";
const STATE_INTERFACE_URI: &CStr = c"http://lv2plug.in/ns/ext/state#interface";

/// The emulated SH-4 runs at 240 MHz; the speed meter is measured against it.
const SH4_HZ: f64 = 240_000_000.0;
/// Largest block rendered in one go. A bigger host block is rendered in several.
const MAX_BLOCK: usize = 8192;
/// The buffer sizes the adaptive fill walks between: 93, 46, 23 and 12 ms at 44.1 kHz. The
/// engine's own default is the top one, which is safe and slow; the bottom one is as tight as
/// this is worth pushing, since a JIT miss on a code path the synth has not run before costs
/// far more than any of them.
const FILL_STEPS: [usize; 4] = [512, 1024, 2048, 4096];
/// Dropout-free seconds before the fill tries one step lower.
const FILL_SETTLE_SECS: f64 = 8.0;
/// Seconds of a ready engine before the fill is touched at all. The first minute is the worst
/// one: every patch and every code path is still being compiled, so a buffer chosen there would
/// be chosen against the emulator at its slowest.
const FILL_WARMUP_SECS: f64 = 45.0;
/// Throughput the emulator must have spare before the fill is allowed down a step.
const FILL_SPEED_MARGIN: f32 = 1.25;

/// How often the meters are recomputed.
const METER_PERIOD_SECS: f64 = 0.5;

// Port indices, in the order the TTL declares them.
pub(crate) const PORT_MIDI_IN: u32 = 0;
pub(crate) const PORT_IN_L: u32 = 1;
pub(crate) const PORT_IN_R: u32 = 2;
pub(crate) const PORT_OUT_L: u32 = 3;
pub(crate) const PORT_OUT_R: u32 = 4;
pub(crate) const PORT_INPUT_LEVEL: u32 = 5;
pub(crate) const PORT_OUTPUT_LEVEL: u32 = 6;
pub(crate) const PORT_C1: u32 = 7;
pub(crate) const PORT_C2: u32 = 8;
pub(crate) const PORT_PAD_X: u32 = 9;
pub(crate) const PORT_PAD_Y: u32 = 10;
pub(crate) const PORT_BEAM: u32 = 11;
pub(crate) const PORT_LATENCY: u32 = 12;
pub(crate) const PORT_STATUS: u32 = 13;
pub(crate) const PORT_BOOT: u32 = 14;
pub(crate) const PORT_SPEED: u32 = 15;
pub(crate) const PORT_DROPOUTS: u32 = 16;

/// Status values written to the status port.
pub(crate) const STATUS_STARTING: f32 = 0.0;
pub(crate) const STATUS_BOOTING: f32 = 1.0;
pub(crate) const STATUS_LOADING: f32 = 2.0;
pub(crate) const STATUS_READY: f32 = 3.0;
pub(crate) const STATUS_FAILED: f32 = 4.0;
/// Appended instead of placed in lifecycle order, so 0 to 4 keep the meaning a host,
/// its automation and the MOD GUI's scale points already have for them.
pub(crate) const STATUS_COMPILING: f32 = 5.0;

/// Where the host's buffers are. Null until `connect_port` names them.
struct Ports {
	midi_in: *const AtomSequence,
	in_l: *const f32,
	in_r: *const f32,
	out_l: *mut f32,
	out_r: *mut f32,
	input_level: *const f32,
	output_level: *const f32,
	controllers: [*const f32; 5],
	latency: *mut f32,
	status: *mut f32,
	boot: *mut f32,
	speed: *mut f32,
	dropouts: *mut f32,
}

impl Default for Ports {
	fn default() -> Self {
		Self {
			midi_in: std::ptr::null(),
			in_l: std::ptr::null(),
			in_r: std::ptr::null(),
			out_l: std::ptr::null_mut(),
			out_r: std::ptr::null_mut(),
			input_level: std::ptr::null(),
			output_level: std::ptr::null(),
			controllers: [std::ptr::null(); 5],
			latency: std::ptr::null_mut(),
			status: std::ptr::null_mut(),
			boot: std::ptr::null_mut(),
			speed: std::ptr::null_mut(),
			dropouts: std::ptr::null_mut(),
		}
	}
}

/// The meters, written by the meter thread and read by the audio thread. Floats are kept as
/// their bit patterns so `run` only ever does relaxed atomic loads: no lock, no clock read.
pub(crate) struct Meters {
	speed: AtomicU32,
	dropouts: AtomicU32,
	status: AtomicU32,
	boot: AtomicU32,
	stop: AtomicBool,
	/// MIDI messages handed to the engine since the last log line.
	midi_seen: AtomicU32,
	/// Loudest output sample since the last log line, as f32 bits. Non-negative floats order
	/// the same as their bit patterns, so `fetch_max` on the bits is a peak.
	out_peak: AtomicU32,
}

impl Default for Meters {
	fn default() -> Self {
		Self {
			speed: AtomicU32::new(0.0f32.to_bits()),
			dropouts: AtomicU32::new(0.0f32.to_bits()),
			status: AtomicU32::new(STATUS_STARTING.to_bits()),
			boot: AtomicU32::new(0.0f32.to_bits()),
			stop: AtomicBool::new(false),
			midi_seen: AtomicU32::new(0),
			out_peak: AtomicU32::new(0),
		}
	}
}

impl Meters {
	pub(crate) fn get(value: &AtomicU32) -> f32 {
		f32::from_bits(value.load(Ordering::Relaxed))
	}

	fn set(value: &AtomicU32, new: f32) {
		value.store(new.to_bits(), Ordering::Relaxed);
	}
}

/// Poll the engine off the audio thread: update the meters, and write a line to stderr every
/// `log_secs` seconds. On a device with no GUI that log is the only readout there is, so it is
/// on by default; `VXT_LOG=0` turns it off. The Zynthian shows it in `journalctl -fu zynthian`,
/// the pi-Stomp in `journalctl -fu mod-ui`.
fn spawn_meter_thread(slot: &Arc<EngineSlot>, meters: &Arc<Meters>, log_secs: f64) -> JoinHandle<()> {
	let engine = Arc::clone(slot);
	let meters = Arc::clone(meters);
	// Zynthian runs its engines where neither a terminal nor the journal catches their stderr,
	// so the only way to see what the plugin is doing inside a chain is a file it writes itself.
	let mut log_file = std::env::var("VXT_LOG_FILE")
		.ok()
		.and_then(|path| std::fs::OpenOptions::new().create(true).append(true).open(path).ok());
	std::thread::spawn(move || {
		let mut taken: Option<(Instant, u64, u64)> = None;
		let mut logged = Instant::now();
		let mut seen_underruns = 0u64;
		let mut settled = Instant::now();
		let mut ready_since: Option<Instant> = None;
		let mut base_underruns: Option<u64> = None;
		while !meters.stop.load(Ordering::Acquire) {
			std::thread::sleep(Duration::from_millis(250));
			let Some((counters, state)) = engine.engine.lock().ok().and_then(|slot| slot.as_ref().map(|e| (e.stats(), e.status()))) else {
				continue;
			};

			Meters::set(&meters.dropouts, counters.underrun_calls as f32);
			let (code, boot) = match state {
				Status::Starting => (STATUS_STARTING, 0.0),
				Status::Booting { percent } => (STATUS_BOOTING, percent),
				Status::LoadingSnapshot => (STATUS_LOADING, 0.0),
				// The boot port carries the compile progress too: the status port says which
				// of the two a reading belongs to, so a host still shows a moving bar.
				Status::Compiling { percent } => (STATUS_COMPILING, percent),
				Status::Ready { .. } => (STATUS_READY, 100.0),
				Status::Failed(_) => (STATUS_FAILED, 0.0),
			};
			Meters::set(&meters.status, code);
			Meters::set(&meters.boot, boot);

			let now = Instant::now();
			if let Some((at, cycles, busy)) = taken {
				let busy_secs = counters.worker_busy_nanos.saturating_sub(busy) as f64 / 1e9;
				let run_cycles = counters.cycles.saturating_sub(cycles) as f64;
				if now.duration_since(at).as_secs_f64() >= METER_PERIOD_SECS && busy_secs > 0.0 && run_cycles > 0.0 {
					Meters::set(&meters.speed, (run_cycles / busy_secs / SH4_HZ) as f32);
					taken = Some((now, counters.cycles, counters.worker_busy_nanos));
				}
			} else {
				taken = Some((now, counters.cycles, counters.worker_busy_nanos));
			}

			// The buffer is the plugin's latency, so hold it no higher than the audio needs:
			// step up the moment the host hears a gap, and creep back down while it does not.
			// Only ever here, off the audio thread; `run` applies it with one lock-free call.
			if matches!(state, Status::Ready { .. }) {
				if ready_since.is_none() {
					ready_since = Some(now);
				}
				let warm = ready_since.is_some_and(|t| now.duration_since(t).as_secs_f64() >= FILL_WARMUP_SECS);
				if warm && base_underruns.is_none() {
					base_underruns = Some(counters.underrun_calls);
				}
				if !warm {
					// Starting up drops audio: the snapshot loads, the JIT compiles, the first
					// patch arrives. None of that says anything about what buffer this machine
					// can hold, so it is not counted against any size.
					seen_underruns = counters.underrun_calls;
					settled = now;
				} else if engine.auto_fill() {
					let fill = engine.current_fill();
					let step = FILL_STEPS.iter().position(|f| *f >= fill).unwrap_or(FILL_STEPS.len() - 1);
					if counters.underrun_calls > seen_underruns {
						// This size ran dry with the engine warm. Mark it and everything under
						// it as out of bounds, and go back up a step.
						engine.blocked_fill.store(fill.max(engine.blocked_fill()), Ordering::Relaxed);
						if step + 1 < FILL_STEPS.len() {
							engine.request_fill(FILL_STEPS[step + 1]);
						}
						settled = now;
					} else if step > 0
						&& FILL_STEPS[step - 1] > engine.blocked_fill()
						&& Meters::get(&meters.speed) > FILL_SPEED_MARGIN
						&& now.duration_since(settled).as_secs_f64() >= FILL_SETTLE_SECS
					{
						engine.request_fill(FILL_STEPS[step - 1]);
						settled = now;
					}
					seen_underruns = counters.underrun_calls;
				}
			} else {
				ready_since = None;
				base_underruns = None;
			}

			if log_secs > 0.0 && now.duration_since(logged).as_secs_f64() >= log_secs {
				logged = now;
				let name = match code {
					STATUS_BOOTING => "booting",
					STATUS_LOADING => "loading",
					STATUS_COMPILING => "compiling",
					STATUS_READY => "ready",
					STATUS_FAILED => "failed",
					_ => "starting",
				};
				// Dropouts since the engine warmed up are the ones worth reading: the startup
				// ones are unavoidable and say nothing about the buffer.
				let since_warm = base_underruns.map_or_else(
					|| "warming up".to_owned(),
					|base| format!("{} since warm-up", counters.underrun_calls.saturating_sub(base)),
				);
				let line = format!(
					"VXT LV2: {name} {boot:.0}% speed {:.2}x dropouts {:.0} ({since_warm}) buffer {} frames ({:.0} ms){}",
					Meters::get(&meters.speed),
					Meters::get(&meters.dropouts),
					engine.current_fill(),
					engine.current_fill() as f64 * 1000.0 / vxt_engine::ENGINE_RATE,
					if engine.auto_fill() { " auto" } else { "" }
				);
				let midi = meters.midi_seen.swap(0, Ordering::Relaxed);
				let peak = f32::from_bits(meters.out_peak.swap(0, Ordering::Relaxed));
				let level = if peak > 0.0 { format!("{:.0} dB", 20.0 * peak.log10()) } else { "silent".to_owned() };
				let line = format!("{line} midi {midi} out {level}");
				eprintln!("{line}");
				if let Some(file) = log_file.as_mut() {
					writeln!(file, "{line}").ok();
					file.flush().ok();
				}
			}
		}
	})
}

/// The engine, and what it takes to start another one: shared by the audio thread, the meter
/// thread and the editor, so any of them can restart it without reaching into the plugin.
pub(crate) struct EngineSlot {
	engine: Mutex<Option<EngineHandle>>,
	/// A port handed to the audio thread at the next block.
	pending: Mutex<Option<AudioPort>>,
	package: Mutex<Option<PathBuf>>,
	/// The V-Card the next start uses: 0 the V-Synth's own OS, 1 VC-1, 2 VC-2.
	card: AtomicU8,
	/// A fill the audio thread should ask the worker for; 0 when there is nothing new.
	fill_request: AtomicUsize,
	/// The fill in force, so the meter thread knows what it is stepping from.
	current_fill: AtomicUsize,
	/// Whether the meter thread may lower the fill by itself.
	auto_fill: AtomicBool,
	/// The smallest fill that has run dry, or 0. Nothing at or below it is tried again: a size
	/// that broke once will break again, and hearing it twice is worse than 23 ms of latency.
	blocked_fill: AtomicUsize,
}

/// A fill named outright in `VXT_FILL`, in frames. `VXT_FILL=auto` is not one.
fn fixed_fill() -> Option<usize> {
	std::env::var("VXT_FILL").ok().and_then(|v| v.parse::<usize>().ok()).filter(|f| *f > 0)
}

/// What the engine starts on. Starting at the engine's own default and letting the adaptive
/// buffer walk down is the safe order: a cold JIT is slowest in the first seconds.
fn starting_fill() -> usize {
	fixed_fill().unwrap_or_else(|| Options::default().target_fill_frames)
}

impl EngineSlot {
	fn new() -> Self {
		let card = match std::env::var("VXT_CARD").unwrap_or_default().to_ascii_lowercase().as_str() {
			"vc1" | "d50" => 1,
			"vc2" | "vocoder" => 2,
			_ => 0,
		};
		Self {
			engine: Mutex::new(None),
			pending: Mutex::new(None),
			package: Mutex::new(None),
			card: AtomicU8::new(card),
			fill_request: AtomicUsize::new(0),
			current_fill: AtomicUsize::new(starting_fill()),
			blocked_fill: AtomicUsize::new(0),
			// A fixed VXT_FILL means the user has chosen; otherwise the buffer tunes itself.
			auto_fill: AtomicBool::new(fixed_fill().is_none()),
		}
	}

	pub(crate) fn current_fill(&self) -> usize {
		self.current_fill.load(Ordering::Relaxed)
	}

	pub(crate) fn auto_fill(&self) -> bool {
		self.auto_fill.load(Ordering::Relaxed)
	}

	/// Hand the buffer back to the meter thread, which walks it down while the audio is clean.
	/// Turning it on again forgets what broke before, so a quieter patch can try lower.
	pub(crate) fn set_auto_fill(&self, on: bool) {
		if on {
			self.blocked_fill.store(0, Ordering::Relaxed);
		}
		self.auto_fill.store(on, Ordering::Relaxed);
	}

	pub(crate) fn blocked_fill(&self) -> usize {
		self.blocked_fill.load(Ordering::Relaxed)
	}

	pub(crate) fn card(&self) -> CardMode {
		match self.card.load(Ordering::Relaxed) {
			1 => CardMode::Vc1,
			2 => CardMode::Vc2,
			_ => CardMode::VSynth,
		}
	}

	pub(crate) fn package(&self) -> Option<PathBuf> {
		self.package.lock().ok().and_then(|p| p.clone())
	}

	/// What the host's status asks for next block. The audio thread clears it.
	pub(crate) fn request_fill(&self, frames: usize) {
		self.fill_request.store(frames, Ordering::Relaxed);
	}

	fn take_fill_request(&self) -> Option<usize> {
		match self.fill_request.swap(0, Ordering::Relaxed) {
			0 => None,
			frames => Some(frames),
		}
	}

	/// Start an engine on `package`. Never called from the audio thread: `Engine::start`
	/// allocates and spawns the worker.
	pub(crate) fn start(&self, package: PathBuf, card: CardMode) {
		self.card.store(
			match card {
				CardMode::Vc1 => 1,
				CardMode::Vc2 => 2,
				CardMode::VSynth => 0,
			},
			Ordering::Relaxed,
		);
		let fill = starting_fill();
		self.current_fill.store(fill, Ordering::Relaxed);
		let env_off = |name: &str| std::env::var(name).is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false"));
		let options = Options {
			target_fill_frames: fill,
			// Per-block JIT timing is instrumentation the engine does not need to make sound.
			jit_block_timing: !env_off("VXT_JIT_TIMING"),
			// Cycles per worker iteration: smaller interleaves more finely at a little more
			// overhead, which can steady a queue that keeps running dry.
			chunk_cycles: std::env::var("VXT_CHUNK")
				.ok()
				.and_then(|v| v.parse::<u64>().ok())
				.filter(|c| *c > 0)
				.unwrap_or(Options::default().chunk_cycles),
			..Options::default()
		};
		let config = Config { card, options, ..Config::new(&package, paths::cache_dir()) };
		match Engine::start(config) {
			Ok(mut handle) => {
				let port = handle.take_audio();
				if let Ok(mut slot) = self.pending.lock() {
					*slot = port;
				}
				if let Ok(mut slot) = self.engine.lock() {
					*slot = Some(handle);
				}
				if let Ok(mut slot) = self.package.lock() {
					*slot = Some(package);
				}
			}
			Err(e) => eprintln!("VXT LV2: could not start the engine: {e}"),
		}
	}

	/// Start again on the package already in use, with `card`. Returns false with no package.
	pub(crate) fn restart(&self, card: CardMode) -> bool {
		let Some(package) = self.package() else { return false };
		self.start(package, card);
		true
	}
}

struct Plugin {
	host_rate: f64,
	midi_event: Urid,
	package_urid: Urid,
	atom_string: Urid,

	/// The engine. Its locks are only ever taken with `try_lock` from `run`, so the audio
	/// thread never waits for a restart.
	slot: Arc<EngineSlot>,
	bundle: Option<PathBuf>,

	// Audio-thread state.
	audio: Option<AudioPort>,
	resampler: Option<HostResampler>,
	in_resampler: Option<InputResampler>,
	scratch: Vec<[f32; 2]>,
	in_scratch: Vec<[f32; 2]>,
	last_at: u64,
	last_controllers: [Option<u8>; 5],
	/// `VXT_NO_INPUT=1`: do not resample and push the host's input at all. The V-Synth only
	/// reads it for ExtIn and the VC-2 vocoder, and the work is not free.
	skip_input: bool,
	meters: Arc<Meters>,
	meter_thread: Option<JoinHandle<()>>,
	ports: Ports,
}

impl Plugin {
	/// The engine and the meters, for the editor in `ui`. It reads the engine directly through
	/// the instance-access feature rather than through ports, and can restart it.
	#[cfg(feature = "ui")]
	pub(crate) fn ui_links(&self) -> (Arc<EngineSlot>, Arc<Meters>) {
		(Arc::clone(&self.slot), Arc::clone(&self.meters))
	}

	/// Take a port handed over by a (re)start. Returns true when one arrived.
	fn exchange_audio(&mut self) -> bool {
		let Ok(mut slot) = self.slot.pending.try_lock() else { return false };
		match slot.take() {
			Some(port) => {
				self.audio = Some(port);
				true
			}
			None => false,
		}
	}

	/// Queue this block's MIDI. `now` is the frame the host's "now" meets in the engine.
	fn send_events(&mut self, n_samples: u32, now: u64) {
		let seq = self.ports.midi_in;
		if seq.is_null() {
			return;
		}
		let to_engine = ENGINE_RATE / self.host_rate;
		// SAFETY: the host owns this buffer for the length of `run`, and the sizes in the atom
		// header bound every read below.
		let (body_size, base) = unsafe { ((*seq).atom.size as usize, std::ptr::addr_of!((*seq).body).cast::<u8>()) };
		let mut offset = size_of::<AtomSequenceBody>();
		while offset + size_of::<AtomEvent>() <= body_size {
			// SAFETY: `offset` stays inside the sequence body, checked by the loop condition.
			// Read unaligned: the spec aligns atoms to eight bytes, but a reference to a
			// misaligned address would be undefined behaviour if a host ever got that wrong.
			let event = unsafe { base.add(offset).cast::<AtomEvent>().read_unaligned() };
			let size = event.body.size as usize;
			if offset + size_of::<AtomEvent>() + size > body_size {
				break;
			}
			if event.body.atom_type == self.midi_event && (1..=3).contains(&size) {
				// SAFETY: the body follows its header, and `size` bytes of it are in the buffer.
				let bytes = unsafe { std::slice::from_raw_parts(base.add(offset + size_of::<AtomEvent>()), size) };
				let frames = event.time_frames.max(0).min(i64::from(n_samples)) as f64;
				#[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation, reason = "a non-negative offset of a few thousand frames")]
				let at = (now + (frames * to_engine) as u64).max(self.last_at);
				if let Some(port) = self.audio.as_mut()
					&& port.send_midi(at, bytes)
				{
					self.last_at = at;
					self.meters.midi_seen.fetch_add(1, Ordering::Relaxed);
				}
			}
			offset += size_of::<AtomEvent>() + pad_size(size);
		}
	}

	/// The five controller CCs, sent once each and again whenever a value changes. The engine
	/// assigns their CC numbers in the synth itself after every boot, so nothing is sent until
	/// it reports the assignments are in place, and all five are resent when they come back.
	fn send_controllers(&mut self, now: u64) {
		let assigned = self.audio.as_ref().is_some_and(AudioPort::controllers_assigned);
		if !assigned {
			self.last_controllers = [None; 5];
			return;
		}
		for (index, controller) in Controller::ALL.into_iter().enumerate() {
			let raw = read_control(self.ports.controllers[index], 0.0);
			#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "clamped to 0..=127 first")]
			let value = raw.clamp(0.0, 127.0).round() as u8;
			if self.last_controllers[index] == Some(value) {
				continue;
			}
			let message = [0xB0 | CHANNEL, cc(controller), value];
			let at = now.max(self.last_at);
			if let Some(port) = self.audio.as_mut()
				&& port.send_midi(at, &message)
			{
				self.last_at = at;
				self.last_controllers[index] = Some(value);
			}
		}
	}

	fn write_meters(&self) {
		let latency = self.audio.as_ref().map_or(0, AudioPort::target_fill) + self.resampler.as_ref().map_or(0, HostResampler::delay_frames);
		#[allow(clippy::cast_precision_loss, reason = "a few thousand frames")]
		write_control(self.ports.latency, latency as f32);
		write_control(self.ports.status, Meters::get(&self.meters.status));
		write_control(self.ports.boot, Meters::get(&self.meters.boot));
		write_control(self.ports.speed, Meters::get(&self.meters.speed));
		write_control(self.ports.dropouts, Meters::get(&self.meters.dropouts));
	}
}

/// A control input's value, or `fallback` when the host connected nothing.
fn read_control(ptr: *const f32, fallback: f32) -> f32 {
	if ptr.is_null() {
		return fallback;
	}
	// SAFETY: a connected control port points at one float the host owns for this run.
	unsafe { *ptr }
}

fn write_control(ptr: *mut f32, value: f32) {
	if !ptr.is_null() {
		// SAFETY: a connected control output port points at one float the host owns.
		unsafe { *ptr = value };
	}
}

/// Decibels to a linear gain, as the nih-plug build's level knobs use.
fn to_gain(db: f32) -> f32 {
	if db.abs() < f32::EPSILON { 1.0 } else { 10f32.powf(db / 20.0) }
}

unsafe extern "C" fn instantiate(
	_descriptor: *const Descriptor,
	sample_rate: f64,
	bundle_path: *const c_char,
	features: *const *const Feature,
) -> LV2Handle {
	// The URID map is required: without it MIDI events cannot be recognised.
	let mut map: Option<&UridMap> = None;
	if !features.is_null() {
		let mut i = 0;
		loop {
			// SAFETY: the host's feature array is NULL-terminated.
			let feature = unsafe { *features.add(i) };
			if feature.is_null() {
				break;
			}
			// SAFETY: a non-null entry points at a feature the host owns for this call.
			let feature = unsafe { &*feature };
			// SAFETY: a feature's URI is a NUL-terminated string.
			if !feature.uri.is_null() && unsafe { CStr::from_ptr(feature.uri) } == URID_MAP_URI && !feature.data.is_null() {
				// SAFETY: the urid:map feature's data is an LV2_URID_Map.
				map = Some(unsafe { &*feature.data.cast::<UridMap>() });
			}
			i += 1;
		}
	}
	let Some(map) = map else {
		eprintln!("VXT LV2: the host did not offer urid:map, which this plugin requires");
		return std::ptr::null_mut();
	};
	let Some(map_fn) = map.map else {
		eprintln!("VXT LV2: the host's urid:map has no map function");
		return std::ptr::null_mut();
	};
	// SAFETY: calling the host's mapper with NUL-terminated URIs, as the extension specifies.
	let (midi_event, package_urid, atom_string) = unsafe {
		(
			map_fn(map.handle, MIDI_EVENT_URI.as_ptr()),
			map_fn(map.handle, PACKAGE_URI.as_ptr()),
			map_fn(map.handle, ATOM_STRING_URI.as_ptr()),
		)
	};

	let bundle = (!bundle_path.is_null())
		// SAFETY: the host passes a NUL-terminated path.
		.then(|| unsafe { CStr::from_ptr(bundle_path) })
		.and_then(|p| p.to_str().ok())
		.map(PathBuf::from);

	let resampler = if (sample_rate - ENGINE_RATE).abs() < 0.5 {
		None
	} else {
		match HostResampler::new(sample_rate, MAX_BLOCK) {
			Ok(r) => Some(r),
			Err(e) => {
				eprintln!("VXT LV2: cannot build the sample-rate converter: {e}");
				return std::ptr::null_mut();
			}
		}
	};
	let in_resampler = if (sample_rate - ENGINE_RATE).abs() < 0.5 {
		None
	} else {
		match InputResampler::new(sample_rate, MAX_BLOCK) {
			Ok(r) => Some(r),
			Err(e) => {
				eprintln!("VXT LV2: cannot build the input sample-rate converter: {e}");
				return std::ptr::null_mut();
			}
		}
	};

	let mut plugin = Box::new(Plugin {
		host_rate: sample_rate,
		midi_event,
		package_urid,
		atom_string,
		slot: Arc::new(EngineSlot::new()),
		bundle,
		audio: None,
		resampler,
		in_resampler,
		scratch: vec![[0.0; 2]; MAX_BLOCK],
		in_scratch: vec![[0.0; 2]; MAX_BLOCK],
		last_at: 0,
		last_controllers: [None; 5],
		skip_input: std::env::var("VXT_NO_INPUT").is_ok_and(|v| v != "0" && !v.eq_ignore_ascii_case("false")),
		meters: Arc::new(Meters::default()),
		meter_thread: None,
		ports: Ports::default(),
	});

	// A host that restores state gives the package path before the first run; without one, the
	// engine starts now on whatever the machine offers.
	match paths::resolve_package(None, plugin.bundle.as_deref()) {
		Some(package) => {
			eprintln!("VXT LV2: package {}", package.display());
			plugin.slot.start(package, plugin.slot.card());
		}
		None => eprintln!(
			"VXT LV2: no V-Synth XT OS package found. Set VXT_PACKAGE, or put the zip in ~/.local/share/VXT Emulator/, or name it in that folder's config.txt"
		),
	}

	// With no GUI yet, the log is the only place the speed can be read on a device.
	let log_secs = match std::env::var("VXT_LOG").as_deref() {
		Ok("0" | "off" | "false") => 0.0,
		Ok(v) => v.parse::<f64>().unwrap_or(5.0),
		Err(_) => 5.0,
	};
	plugin.meter_thread = Some(spawn_meter_thread(&plugin.slot, &plugin.meters, log_secs));

	Box::into_raw(plugin).cast()
}

unsafe extern "C" fn connect_port(instance: LV2Handle, port: u32, data: *mut c_void) {
	if instance.is_null() {
		return;
	}
	// SAFETY: the host passes back the handle `instantiate` returned, and calls this from a
	// thread that is not running `run`.
	let plugin = unsafe { &mut *instance.cast::<Plugin>() };
	match port {
		PORT_MIDI_IN => plugin.ports.midi_in = data.cast(),
		PORT_IN_L => plugin.ports.in_l = data.cast(),
		PORT_IN_R => plugin.ports.in_r = data.cast(),
		PORT_OUT_L => plugin.ports.out_l = data.cast(),
		PORT_OUT_R => plugin.ports.out_r = data.cast(),
		PORT_INPUT_LEVEL => plugin.ports.input_level = data.cast(),
		PORT_OUTPUT_LEVEL => plugin.ports.output_level = data.cast(),
		PORT_C1 => plugin.ports.controllers[0] = data.cast(),
		PORT_C2 => plugin.ports.controllers[1] = data.cast(),
		PORT_PAD_X => plugin.ports.controllers[2] = data.cast(),
		PORT_PAD_Y => plugin.ports.controllers[3] = data.cast(),
		PORT_BEAM => plugin.ports.controllers[4] = data.cast(),
		PORT_LATENCY => plugin.ports.latency = data.cast(),
		PORT_STATUS => plugin.ports.status = data.cast(),
		PORT_BOOT => plugin.ports.boot = data.cast(),
		PORT_SPEED => plugin.ports.speed = data.cast(),
		PORT_DROPOUTS => plugin.ports.dropouts = data.cast(),
		_ => {}
	}
}

unsafe extern "C" fn activate(_instance: LV2Handle) {}

unsafe extern "C" fn run(instance: LV2Handle, n_samples: u32) {
	if instance.is_null() {
		return;
	}
	// SAFETY: the handle `instantiate` returned, used by one thread at a time.
	let plugin = unsafe { &mut *instance.cast::<Plugin>() };
	let frames = n_samples as usize;

	// A fill the editor asked for. Lock-free, so it is safe here.
	if let Some(frames) = plugin.slot.take_fill_request()
		&& let Some(port) = plugin.audio.as_ref()
	{
		port.set_target_fill(frames);
		plugin.slot.current_fill.store(frames, Ordering::Relaxed);
	}

	// A restarted engine hands over a new port between blocks.
	if plugin.exchange_audio() {
		plugin.last_at = 0;
		plugin.last_controllers = [None; 5];
		if let Some(r) = plugin.resampler.as_mut() {
			r.new_port();
		}
	}

	// MIDI is stamped one fill past the playback position, so a message meets the audio it
	// belongs to whatever its offset in the block.
	let now = match plugin.audio.as_mut() {
		Some(port) => {
			let consumed = port.consumed();
			let lead = plugin.resampler.as_mut().map_or(0, |r| r.stamp_lead(consumed));
			consumed + port.target_fill() as u64 + lead
		}
		None => 0,
	};
	plugin.send_events(n_samples, now);
	plugin.send_controllers(now);

	let ready = plugin.audio.as_ref().is_some_and(AudioPort::is_ready);
	let input_gain = to_gain(read_control(plugin.ports.input_level, 0.0));
	let output_gain = to_gain(read_control(plugin.ports.output_level, 0.0));

	let mut done = 0;
	while done < frames {
		let n = (frames - done).min(MAX_BLOCK);

		// Stereo in first: the V-Synth's ExtIn and the VC-2 vocoder read it.
		if ready
			&& !plugin.skip_input
			&& !plugin.ports.in_l.is_null()
			&& !plugin.ports.in_r.is_null()
			&& let Some(port) = plugin.audio.as_mut()
		{
			// SAFETY: the host owns `n_samples` floats on each connected audio port.
			let (left, right) = unsafe {
				(
					std::slice::from_raw_parts(plugin.ports.in_l.add(done), n),
					std::slice::from_raw_parts(plugin.ports.in_r.add(done), n),
				)
			};
			for i in 0..n {
				plugin.in_scratch[i] = [left[i] * input_gain, right[i] * input_gain];
			}
			match plugin.in_resampler.as_mut() {
				Some(r) => r.push(port, &plugin.in_scratch[..n]),
				None => {
					port.push_input_frames(&plugin.in_scratch[..n]);
				}
			}
		}

		// Out: silence until the engine has queued its first second.
		match (ready, plugin.audio.as_mut()) {
			(true, Some(port)) => {
				let out = &mut plugin.scratch[..n];
				match plugin.resampler.as_mut() {
					Some(r) => r.render(port, out),
					None => {
						port.pop_frames(out);
					}
				}
			}
			_ => plugin.scratch[..n].fill([0.0; 2]),
		}

		if !plugin.ports.out_l.is_null() && !plugin.ports.out_r.is_null() {
			// SAFETY: the host owns `n_samples` floats on each connected audio port.
			let (left, right) = unsafe {
				(
					std::slice::from_raw_parts_mut(plugin.ports.out_l.add(done), n),
					std::slice::from_raw_parts_mut(plugin.ports.out_r.add(done), n),
				)
			};
			let mut peak = 0.0f32;
			for (i, frame) in plugin.scratch[..n].iter().enumerate() {
				left[i] = frame[0] * output_gain;
				right[i] = frame[1] * output_gain;
				peak = peak.max(left[i].abs()).max(right[i].abs());
			}
			plugin.meters.out_peak.fetch_max(peak.to_bits(), Ordering::Relaxed);
		}
		done += n;
	}

	plugin.write_meters();
}

unsafe extern "C" fn deactivate(_instance: LV2Handle) {}

unsafe extern "C" fn cleanup(instance: LV2Handle) {
	if instance.is_null() {
		return;
	}
	// SAFETY: the handle `instantiate` returned, given back exactly once. Dropping the engine
	// handle stops its worker thread.
	let mut plugin = unsafe { Box::from_raw(instance.cast::<Plugin>()) };
	plugin.meters.stop.store(true, Ordering::Release);
	if let Some(thread) = plugin.meter_thread.take() {
		thread.join().ok();
	}
	drop(plugin);
}

unsafe extern "C" fn save(
	instance: LV2Handle,
	store: StateStoreFunction,
	handle: StateHandle,
	_flags: u32,
	_features: *const *const Feature,
) -> u32 {
	if instance.is_null() {
		return STATE_ERR_NO_PROPERTY;
	}
	// SAFETY: the handle `instantiate` returned.
	let plugin = unsafe { &*instance.cast::<Plugin>() };
	let Some(store) = store else { return STATE_ERR_NO_PROPERTY };
	let Ok(slot) = plugin.slot.package.lock() else { return STATE_ERR_NO_PROPERTY };
	let Some(path) = slot.as_ref().and_then(|p| p.to_str()) else { return STATE_SUCCESS };
	let mut bytes = path.as_bytes().to_vec();
	bytes.push(0);
	// SAFETY: the host's store function, called with a POD string it copies before returning.
	unsafe {
		store(
			handle,
			plugin.package_urid,
			bytes.as_ptr().cast::<c_void>(),
			bytes.len(),
			plugin.atom_string,
			STATE_POD_PORTABLE,
		)
	}
}

unsafe extern "C" fn restore(
	instance: LV2Handle,
	retrieve: StateRetrieveFunction,
	handle: StateHandle,
	_flags: u32,
	_features: *const *const Feature,
) -> u32 {
	if instance.is_null() {
		return STATE_ERR_NO_PROPERTY;
	}
	// SAFETY: the handle `instantiate` returned. The host calls this off the audio thread.
	let plugin = unsafe { &*instance.cast::<Plugin>() };
	let Some(retrieve) = retrieve else { return STATE_ERR_NO_PROPERTY };
	let mut size = 0usize;
	let mut value_type = 0u32;
	let mut flags = 0u32;
	// SAFETY: the host's retrieve function, which fills the three out-parameters.
	let value = unsafe { retrieve(handle, plugin.package_urid, &raw mut size, &raw mut value_type, &raw mut flags) };
	if value.is_null() || size == 0 {
		return STATE_ERR_NO_PROPERTY;
	}
	// SAFETY: the host owns `size` bytes at `value` until this call returns.
	let bytes = unsafe { std::slice::from_raw_parts(value.cast::<u8>(), size) };
	let text = match std::str::from_utf8(bytes.split(|b| *b == 0).next().unwrap_or_default()) {
		Ok(t) if !t.is_empty() => t,
		_ => return STATE_ERR_NO_PROPERTY,
	};
	let saved = PathBuf::from(text);
	let current = plugin.slot.package();
	if current.as_deref() == Some(saved.as_path()) {
		return STATE_SUCCESS;
	}
	if let Some(package) = paths::resolve_package(Some(&saved), plugin.bundle.as_deref()) {
		eprintln!("VXT LV2: restoring with package {}", package.display());
		plugin.slot.start(package, plugin.slot.card());
		STATE_SUCCESS
	} else {
		eprintln!("VXT LV2: the saved package {} is gone", saved.display());
		STATE_ERR_NO_PROPERTY
	}
}

static STATE_INTERFACE: StateInterface = StateInterface { save: Some(save), restore: Some(restore) };

unsafe extern "C" fn extension_data(uri: *const c_char) -> *const c_void {
	if uri.is_null() {
		return std::ptr::null();
	}
	// SAFETY: the host passes a NUL-terminated URI.
	if unsafe { CStr::from_ptr(uri) } == STATE_INTERFACE_URI {
		return std::ptr::from_ref(&STATE_INTERFACE).cast();
	}
	std::ptr::null()
}

/// The descriptor is read-only and its pointer is to a string constant, so sharing it is sound.
struct SyncDescriptor(Descriptor);
// SAFETY: every field is either a plain function pointer or a pointer to a `'static` C string.
unsafe impl Sync for SyncDescriptor {}

static DESCRIPTOR: SyncDescriptor = SyncDescriptor(Descriptor {
	uri: PLUGIN_URI.as_ptr(),
	instantiate: Some(instantiate),
	connect_port: Some(connect_port),
	activate: Some(activate),
	run: Some(run),
	deactivate: Some(deactivate),
	cleanup: Some(cleanup),
	extension_data: Some(extension_data),
});

/// The LV2 entry point.
#[unsafe(no_mangle)]
pub extern "C" fn lv2_descriptor(index: u32) -> *const Descriptor {
	if index == 0 { std::ptr::from_ref(&DESCRIPTOR.0) } else { std::ptr::null() }
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::lv2_sys::Atom;

	#[test]
	fn only_one_descriptor_is_offered() {
		assert!(!lv2_descriptor(0).is_null());
		assert!(lv2_descriptor(1).is_null());
	}

	#[test]
	fn the_descriptor_carries_the_plugin_uri() {
		// SAFETY: the descriptor's URI is a 'static C string.
		let uri = unsafe { CStr::from_ptr((*lv2_descriptor(0)).uri) };
		assert_eq!(uri, PLUGIN_URI);
	}

	#[test]
	fn gain_is_unity_at_zero_decibels() {
		assert!((to_gain(0.0) - 1.0).abs() < 1e-6);
		assert!(to_gain(-12.0) < 1.0);
		assert!(to_gain(12.0) > 1.0);
	}

	#[test]
	fn atom_bodies_are_padded_to_eight() {
		assert_eq!(pad_size(1), 8);
		assert_eq!(pad_size(3), 8);
		assert_eq!(pad_size(8), 8);
		assert_eq!(pad_size(9), 16);
	}

	#[test]
	fn the_abi_structs_have_the_layout_the_headers_specify() {
		assert_eq!(size_of::<Atom>(), 8);
		assert_eq!(size_of::<AtomEvent>(), 16);
		assert_eq!(size_of::<AtomSequenceBody>(), 8);
		assert_eq!(size_of::<AtomSequence>(), 16);
	}
}
