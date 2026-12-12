//! VXT Emulator: an instrument that runs the user's own V-Synth XT OS package in the emulator
//! engine (`vxt-engine`) and plays its sound through the host.
//!
//! No Roland firmware, data or artwork is part of this crate. The package is read from a path the
//! user supplies (see [`config`]), and boot snapshots are cached only in the user's application
//! support folder. The one network request is the daily check for a newer release (see [`update`]).
//!
//! The audio callback never blocks or allocates: it queues MIDI for the engine, pulls frames from
//! the engine's ring and converts them to the host rate. Boot, snapshot load and resampler
//! construction happen in `initialize` or on the editor's thread.

mod buffer;
mod cancel_tcp;
mod clock;
mod config;
pub mod editor;
mod controller;
mod gain;
mod helpers;
mod hub;
mod midi;
mod mute;
pub mod panels;
pub mod native_ui;
mod perf;
mod settings;
mod skin;
mod state;
/// CPU use of the process and its threads. Public only for the `cpu_soak` example, which needs the
/// `profiling` feature.
#[cfg(feature = "profiling")]
pub mod threads;
#[cfg(not(feature = "profiling"))]
mod threads;
mod update;
mod work_copy;
pub mod window_scale;

use std::num::NonZeroU32;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use nih_plug::prelude::*;
use nih_plug_egui::{create_egui_editor, EguiState};
use vxt_engine::controllers::Controller;
use vxt_engine::{AudioPort, CardMode, HostResampler, InputResampler, ENGINE_RATE};

use crate::hub::Hub;
use crate::mute::OutputMute;
use crate::skin::layout::SkinMode;

/// The HD skin's design size in logical points: the screen, which is the whole window, at 100 %
/// (a 320 x 240 LCD at 2x). The window is a multiple of it chosen with the resize grip, and opens
/// at [`window_scale::default_scale`] (see [`default_editor_size`]).
pub const EDITOR_SIZE: (u32, u32) = (640, 480);

/// The editor window in logical points for `skin`: [`EDITOR_SIZE`] for HD, the hardware-copy panel
/// for LCD.
#[must_use]
pub const fn editor_size(skin: SkinMode) -> (u32, u32) {
    match skin {
        SkinMode::Hd => EDITOR_SIZE,
        SkinMode::Lcd => panels::xt::XT_SIZE,
    }
}

/// The window size `skin` opens at before the grip has chosen one: its design size at the skin's
/// default scale.
#[must_use]
pub fn default_editor_size(skin: SkinMode) -> (u32, u32) {
    window_scale::scaled_size(editor_size(skin), window_scale::default_scale(skin))
}

/// The skin saved in the plugin state, `Hd` when it is missing or unknown.
#[must_use]
pub fn persisted_skin(params: &VxtParams) -> SkinMode {
    params
        .skin
        .lock()
        .ok()
        .and_then(|name| SkinMode::from_name(&name))
        .unwrap_or_default()
}

/// Keep the editor's saved size when it is the persisted skin's panel at a scale in range, and
/// set it to the skin's panel at `fallback_scale` otherwise: a size of another shape (another
/// skin's, or an older build's) must not reach the host or the window. Never blocks, and runs off
/// the audio thread.
pub fn pin_editor_size(state: &Arc<EguiState>, skin: SkinMode, fallback_scale: f32) {
    let design = editor_size(skin);
    let scale = window_scale::scale_of(state.size(), design).unwrap_or(fallback_scale);
    let (width, height) = window_scale::scaled_size(design, scale);
    if state.size() == (width, height) {
        return;
    }
    if let Some(fixed) = Arc::into_inner(EguiState::from_size(width, height)) {
        <Arc<EguiState> as nih_plug::params::persist::PersistentField<'_, EguiState>>::set(state, fixed);
    }
}

/// [`pin_editor_size`] for `params`' persisted skin, with the global scale this instance started
/// from for that skin (see `settings`) when the saved size is not the skin's.
pub fn pin_persisted_editor_size(params: &VxtParams) {
    let skin = persisted_skin(params);
    pin_editor_size(&params.editor_state, skin, params.settings.start().scale(skin));
}

/// Whether clock ticks keep going at the host tempo while the transport is stopped. With the XT on
/// MIDI clock its arpeggio does not run without ticks (measured on the firmware), so a player using
/// it live with the transport stopped needs them; they also keep tempo-synced effects on the host
/// tempo.
const FREE_RUN_CLOCK: bool = true;

/// The plugin. The engine runs in a [`Hub`] shared with the editor; it is started in `initialize`
/// and stopped when the plugin is dropped.
pub struct VxtEmulator {
    params: Arc<VxtParams>,
    hub: Arc<Hub>,
    /// The live engine port. Owned by the audio thread; replaced through the hub's handoff.
    audio: Option<AudioPort>,
    /// Carries the host's MIDI to `audio` in order, without losing any of it.
    relay: midi::Relay,
    /// The last controller values sent to the engine, so each is sent only when it changes.
    controller_sender: controller::Sender,
    /// MIDI clock from the host transport, while DAW SYNC is on.
    clock: clock::ClockGen,
    clock_block: clock::Block,
    /// Whether DAW SYNC is on, as of the last block that could read the setting.
    daw_sync: bool,
    resampler: Option<HostResampler>,
    in_resampler: Option<InputResampler>,
    scratch: Vec<[f32; 2]>,
    in_scratch: Vec<[f32; 2]>,
    /// The engine output's running DC level, for the refresher's sound check (see `state`).
    output_level: state::OutputLevel,
    sample_rate: f64,
    /// The fill (engine frames) last reported to the host as latency.
    reported_fill: usize,
    /// The largest block the host has sent to this instance (clamped to the current maximum block);
    /// the BUFFER floor follows it. Kept across `initialize` (see `start_floor`).
    largest_block: usize,
    /// The largest block the host said at `initialize` it may send.
    max_block: usize,
    /// A block has come since `initialize` (see `host_pull`).
    block_since_init: bool,
    /// Mutes the output with click-free ramps while the editor writes a random patch or anything
    /// loads (see `mute` and `Hub::mute_wanted`).
    mute: OutputMute,
    /// Audio-callback timing, logged to `perf.log` (see `perf`).
    perf: Arc<perf::Perf>,
}


/// Persisted state: the package path (set from the editor or a state file) and the editor size.
/// The package is looked up in this order: the persisted path, the `VXT_PACKAGE` variable, then
/// the config file.
#[derive(Params)]
pub struct VxtParams {
    /// The level before the engine's input (EXT IN, the VC-2's vocoder input).
    #[id = "input"]
    pub input_gain: FloatParam,
    /// The level of the plugin's output.
    #[id = "output"]
    pub output_gain: FloatParam,
    /// The C1 and C2 performance knobs, sent to the engine as CCs (see `controller`).
    #[id = "c1"]
    pub c1: IntParam,
    #[id = "c2"]
    pub c2: IntParam,
    /// The Time Trip pad's X and Y, and the D Beam controller.
    #[id = "pad_x"]
    pub pad_x: IntParam,
    #[id = "pad_y"]
    pub pad_y: IntParam,
    #[id = "beam"]
    pub beam: IntParam,
    #[persist = "package-path"]
    pub package_path: Mutex<String>,
    /// The backlight colour of the panel's keys and readouts: `red` (default), `amber` or `green`.
    #[persist = "backlight"]
    pub backlight: Mutex<String>,
    /// Visual skin: `hd` (default: the graphite face with the native editor) or `lcd` (the hardware-copy panel around the original 320×240 LCD).
    #[persist = "skin"]
    pub skin: Mutex<String>,
    /// The SETUP page's selected tab: `general` (default, also when empty), `sounds`, `display` or `engine`.
    #[persist = "setup-tab"]
    pub setup_tab: Mutex<String>,
    /// Latency: `normal` (default), `low` or `lowest`. See `buffer`.
    #[persist = "buffer"]
    pub buffer: buffer::BufferField,
    /// Follow the host's tempo and transport with MIDI clock: `on` (default, also when empty) or `off`.
    #[persist = "daw-sync"]
    pub daw_sync: Mutex<String>,
    /// Active V-Card OS: `vsynth` (default, V-Synth 2.0), `vc1` (D-50), or `vc2` (Vocal Designer).
    #[persist = "card"]
    pub card: state::CardField,
    /// The PC card image file in the card slot (empty for none). See [`state::PcCardField`].
    #[persist = "card-file"]
    pub pc_card: state::PcCardField,
    /// The editor's size. Saved under a new key: the old `editor-state` key holds sizes from earlier
    /// builds (760 x 700, 760 x 600) and is no longer read. The size is pinned to the persisted
    /// skin's size whatever is loaded (see [`pin_editor_size`] and [`editor_size`]).
    #[persist = "editor-state-v2"]
    pub editor_state: Arc<EguiState>,
    /// The emulator's state as a delta against the cached boot snapshot (base64). See `state`.
    #[persist = "machine-state"]
    pub machine_state: state::MachineState,
    /// The user's patches and imported sample files, independent of the emulator version (base64;
    /// empty for none). See `work_copy`.
    #[persist = "work-copy"]
    pub work_copy: work_copy::WorkCopyField,
    /// The global settings this instance started from, and where the user's changes to them go.
    /// Not part of the plugin state.
    pub settings: settings::Global,
}

/// Cap logging at warnings for the whole process. The JIT's code generator (Cranelift) logs
/// every compiled function at info level, millions of lines per minute, which a host captures
/// and which stalls the engine thread.
fn quiet_logging() {
    if std::env::var_os("VXT_LOG_INFO").is_none() {
        log::set_max_level(log::LevelFilter::Warn);
    }
}

/// A new instance starts from the global settings (see `settings`); a project the host restores
/// then overrides them with its own.
impl Default for VxtEmulator {
    fn default() -> Self {
        Self::with_settings(settings::Global::load(settings::global_dir()))
    }
}

impl VxtEmulator {
    /// A new instance whose persisted settings start from `global`'s.
    #[allow(clippy::cast_possible_truncation, reason = "the engine rate, 44.1 kHz, is exact in f32")]
    fn with_settings(global: settings::Global) -> Self {
        quiet_logging();
        let start = *global.start();
        INSTANCES.fetch_add(1, Ordering::AcqRel);
        let hub = Arc::new(Hub::new());
        Self {
            params: Arc::new(VxtParams {
                input_gain: gain::input_param(),
                output_gain: gain::output_param(),
                c1: controller::int_param(Controller::C1),
                c2: controller::int_param(Controller::C2),
                pad_x: controller::int_param(Controller::PadX),
                pad_y: controller::int_param(Controller::PadY),
                beam: controller::int_param(Controller::Beam),
                package_path: Mutex::new(String::new()),
                backlight: Mutex::new(start.backlight.name().to_owned()),
                skin: Mutex::new(start.skin.name().to_owned()),
                setup_tab: Mutex::new(String::new()),
                buffer: {
                    let field = buffer::BufferField::new(Arc::clone(&hub));
                    field.choose(start.buffer);
                    field
                },
                daw_sync: Mutex::new((if start.daw_sync { "on" } else { "off" }).to_owned()),
                card: state::CardField::new(Arc::clone(&hub)),
                pc_card: state::PcCardField::new(Arc::clone(&hub)),
                editor_state: {
                    let (width, height) = window_scale::scaled_size(editor_size(start.skin), start.scale(start.skin));
                    EguiState::from_size(width, height)
                },
                machine_state: state::MachineState::new(Arc::clone(&hub)),
                work_copy: work_copy::WorkCopyField::new(Arc::clone(&hub)),
                settings: global,
            }),
            hub,
            audio: None,
            relay: midi::Relay::new(),
            controller_sender: controller::Sender::default(),
            clock: clock::ClockGen::new(FREE_RUN_CLOCK),
            clock_block: clock::Block::default(),
            daw_sync: start.daw_sync,
            perf: Arc::new(perf::Perf::default()),
            resampler: None,
            in_resampler: None,
            scratch: Vec::new(),
            in_scratch: Vec::new(),
            // At the host's rate from `initialize` on.
            output_level: state::OutputLevel::new(48_000.0),
            sample_rate: ENGINE_RATE,
            reported_fill: 0,
            largest_block: 0,
            max_block: 0,
            block_since_init: false,
            mute: OutputMute::new(ENGINE_RATE as f32),
        }
    }

    /// A new engine port is switched in here, between blocks. This never waits: if the hub is
    /// busy the old port stays, and the MIDI after it still reaches it. A new port releases the
    /// notes that were held on the old one (see `Relay::new_port`), and the new engine holds none.
    fn take_new_port(&mut self) {
        if self.hub.exchange_audio(&mut self.audio) {
            self.relay.new_port();
            self.hub.saved.note_stopped();
            if let Some(r) = self.resampler.as_mut() {
                r.new_port();
            }
        }
    }

    /// Work out this block's clock bytes from the host transport, and tell the engine whether the
    /// XT should take its tempo from them. With DAW SYNC off, or a host that reports no tempo, the
    /// XT keeps its own clock and a running receiver is stopped. Also tells the refresher that a
    /// block of `samples` came at `at` (the processed audio its playing windows count) and whether
    /// the host plays: no state is captured while it does.
    #[allow(clippy::cast_possible_truncation, reason = "a block is far below 2^32 frames")]
    fn prepare_clock(&mut self, transport: &Transport, samples: usize, at: std::time::Instant) {
        self.hub.saved.note_block(transport.playing, samples, self.sample_rate, at);
        if let Ok(setting) = self.params.daw_sync.try_lock() {
            self.daw_sync = setting.as_str() != "off";
        }
        let tempo = if self.daw_sync { transport.tempo } else { None };
        let transport = clock::Transport { tempo, playing: transport.playing, pos_beats: transport.pos_beats() };
        self.clock_block.clear();
        self.clock.block(transport, samples as u32, self.sample_rate, &mut self.clock_block);
        if let Some(a) = self.audio.as_ref() {
            a.set_external_clock(tempo.is_some());
        }
    }

    /// Queue the clock messages from index `from` on that are due at or before block frame `until`.
    /// Returns the index of the first one left.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "offsets are non-negative frames")]
    fn relay_clock(&mut self, from: usize, until: u32, to_engine: f64) -> usize {
        let due = self.clock_block.as_slice();
        let mut i = from;
        while let Some(m) = due.get(i).filter(|m| m.offset <= until) {
            self.relay.push((f64::from(m.offset) * to_engine) as u64, m.bytes, usize::from(m.len));
            i += 1;
        }
        i
    }

    /// The package path from the persisted state, or the environment or config file.
    fn start_engine(&self) {
        let skin = persisted_skin(&self.params);
        self.hub.set_hd_wanted(skin == SkinMode::Hd);
        let card = self
            .params
            .card
            .lock()
            .ok()
            .and_then(|name| CardMode::from_name(&name))
            .unwrap_or_default();
        let persisted = self.params.package_path.lock().map(|p| p.clone()).unwrap_or_default();
        match config::resolve_package(&persisted) {
            Some(package) => self.hub.ensure_package_and_card(&package, card),
            None => nih_log!("VXT Emulator: no package configured (set {} or config.txt)", config::PACKAGE_ENV),
        }
    }
}

/// Live plugin instances in this process. When the last one is dropped the process-wide threads
/// (the update check) are stopped too, since the host may unload the library right after.
static INSTANCES: AtomicUsize = AtomicUsize::new(0);

/// Joins every thread the instance started (see `helpers` and `Hub::stop`) before it returns, and
/// the process-wide ones with the last instance: the host may unload the library right after, and a
/// thread left running would then crash it.
impl Drop for VxtEmulator {
    fn drop(&mut self) {
        self.hub.stop();
        if INSTANCES.fetch_sub(1, Ordering::AcqRel) == 1 {
            update::shutdown();
        }
    }
}

impl Plugin for VxtEmulator {
    const NAME: &'static str = "VXT Emulator";
    const VENDOR: &'static str = "VXT Emulator contributors";
    const URL: &'static str = "";
    const EMAIL: &'static str = "";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(2),
            main_output_channels: NonZeroU32::new(2),
            ..AudioIOLayout::const_default()
        },
        AudioIOLayout {
            main_input_channels: None,
            main_output_channels: NonZeroU32::new(2),
            ..AudioIOLayout::const_default()
        },
    ];

    const MIDI_INPUT: MidiConfig = MidiConfig::MidiCCs;

    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn editor(&mut self, _async_executor: AsyncExecutor<Self>) -> Option<Box<dyn Editor>> {
        pin_persisted_editor_size(&self.params);
        let state = editor::State::new(Arc::clone(&self.hub), Arc::clone(&self.params));
        let inner = create_egui_editor(
            Arc::clone(&self.params.editor_state),
            state,
            editor::build,
            editor::update,
        )?;
        Some(Box::new(editor::Monitor::new(inner, Arc::clone(&self.hub), Arc::clone(&self.params))))
    }

    /// The host moved the transport without playing it (or restarted processing): the next playing
    /// block starts the clock afresh instead of reading its position as a jump.
    fn reset(&mut self) {
        self.clock.reset();
        self.hub.saved.note_stopped();
    }

    /// The host has stopped processing: take the state now, off the audio thread, so the save that
    /// follows finds the newest one. The engine is kept only for the grace period (see `Hub::park`).
    fn deactivate(&mut self) {
        // Parked first: a parked plugin plays nothing, so the capture may run whatever the last
        // block played (see `Hub::save_soon`).
        self.hub.saved.note_stopped();
        self.hub.park();
        self.hub.save_soon();
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "frame counts and latencies are a few thousand frames"
    )]
    fn initialize(
        &mut self,
        _audio_io_layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        context: &mut impl InitContext<Self>,
    ) -> bool {
        self.sample_rate = f64::from(buffer_config.sample_rate);
        self.mute.set_sample_rate(buffer_config.sample_rate);
        let max_block = buffer_config.max_buffer_size as usize;
        self.scratch = vec![[0.0; 2]; max_block];
        self.in_scratch = vec![[0.0; 2]; max_block];
        self.output_level = state::OutputLevel::new(buffer_config.sample_rate);
        self.resampler = if (self.sample_rate - ENGINE_RATE).abs() < 0.5 {
            None
        } else {
            match HostResampler::new(self.sample_rate, max_block) {
                Ok(r) => Some(r),
                Err(e) => {
                    nih_error!("VXT Emulator: cannot build the sample-rate converter: {e}");
                    return false;
                }
            }
        };
        self.in_resampler = if (self.sample_rate - ENGINE_RATE).abs() < 0.5 {
            None
        } else {
            match InputResampler::new(self.sample_rate, max_block) {
                Ok(r) => Some(r),
                Err(e) => {
                    nih_error!("VXT Emulator: cannot build the input sample-rate converter: {e}");
                    return false;
                }
            }
        };
        self.start_floor(max_block);
        // The pull until the first block (see `host_pull`), for engines started from now on; a
        // running engine keeps the one it has (see `buffer::pull_at_initialize`).
        let pull = self.host_pull();
        self.hub.set_host_pull(pull);
        if let Some(port) = self.audio.as_ref()
            && let Some(pull) = buffer::pull_at_initialize(port.host_pull(), pull)
        {
            port.set_host_pull(pull);
        }
        self.start_engine();
        self.hub.start_refresher();
        self.perf.start_logger(&self.hub.helpers);
        // Latency: the frames the engine keeps queued ahead of the audio side, plus the converter.
        self.report_latency(self.hub.fill_frames(), |samples| context.set_latency_samples(samples));
        true
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a host event time is a non-negative sample offset"
    )]
    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let t0 = std::time::Instant::now();
        self.take_new_port();

        self.apply_buffer(buffer.samples(), context);
        let t_exchange = t0.elapsed();
        // PANIC from the editor releases every note before this block's events are queued.
        if self.hub.take_all_notes_off() {
            self.relay.all_notes_off();
            self.hub.saved.clear_held();
        }

        // MIDI: every event is queued in order, stamped with its offset in engine frames from the
        // start of this block. Nothing is dropped here: the relay keeps what the engine refuses.
        let to_engine = ENGINE_RATE / self.sample_rate;
        self.prepare_clock(context.transport(), buffer.samples(), t0);
        let mut clock_sent = 0;
        let mut events = 0u64;
        while let Some(event) = context.next_event() {
            events += 1;
            // Clock bytes due at or before this event go first, so the two stay in time order. They
            // are not state changes: nothing is logged for them.
            clock_sent = self.relay_clock(clock_sent, event.timing(), to_engine);
            if let Some((bytes, len)) = midi::encode(&event) {
                let offset = (f64::from(event.timing()) * to_engine) as u64;
                self.relay.push(offset, bytes, len);
                // A program change, a bank select, a controller or `SysEx` is logged as a change to
                // capture; notes only say the synth plays. Atomics only; captures run elsewhere.
                self.hub.saved.note_midi(&bytes[..len]);
            } else if let Some((channel, note)) = midi::choke(&event) {
                // A choke ends the note as a note-off does, for the held-note count.
                self.hub.saved.note_choke(channel, note);
            }
        }
        self.relay_clock(clock_sent, u32::MAX, to_engine);
        // The controller values follow the host's automation, as CCs after this block's MIDI. Only the
        // V-Synth OS has them assigned (`controllers_assigned`), so a card OS gets none, and a V-Synth OS
        // that starts again gets all five values once its assignments are back.
        let assigned = self.audio.as_ref().is_some_and(AudioPort::controllers_assigned);
        let values = Controller::ALL.map(|c| u8::try_from(controller::param(&self.params, c).value()).unwrap_or(0));
        for bytes in self.controller_sender.follow(assigned, values) {
            self.relay.push(0, bytes, 3);
        }
        if let Some(a) = self.audio.as_mut() {
            // Taken before the flush and the render of this block; it advances the resampler's
            // stamp state, so it runs once per block.
            let lead = self.resampler.as_mut().map_or(0, |r| r.stamp_lead(a.consumed()));
            self.relay.flush(a, lead);
        }

        let t_midi = t0.elapsed();
        // External stereo audio input: capture host input BEFORE overwriting `buffer` with output,
        // so V-Synth `ExtIn` and `VC-2 Vocal Designer` receive real-time DAW audio.
        let samples = buffer.samples();
        let n = samples.min(self.scratch.len());
        let ready = self.audio.as_ref().is_some_and(AudioPort::is_ready);
        if ready
            && let Some(a) = self.audio.as_mut()
            && let [in_l, in_r] = buffer.as_slice()
        {
            for i in 0..n {
                let g = gain::to_gain(self.params.input_gain.smoothed.next());
                self.in_scratch[i] = [in_l[i] * g, in_r[i] * g];
            }
            match self.in_resampler.as_mut() {
                Some(r) => r.push(a, &self.in_scratch[..n]),
                None => {
                    a.push_input_frames(&self.in_scratch[..n]);
                }
            }
        } else {
            // The smoother advances every block, so the level stays in step with the host's
            // automation while the engine is not taking input.
            for _ in 0..n {
                self.params.input_gain.smoothed.next();
            }
        }
        // Audio output: silence until the engine reports ready.
        match (ready, self.audio.as_mut()) {
            (true, Some(a)) => {
                let out = &mut self.scratch[..n];
                match self.resampler.as_mut() {
                    Some(r) => r.render(a, out),
                    None => {
                        a.pop_frames(out);
                    }
                }
            }
            _ => self.scratch[..n].fill([0.0; 2]),
        }
        // The engine's own output level, before the mute and the gain, for the refresher: no
        // state is captured while the synth sounds, a tail included.
        self.hub.saved.note_output(self.output_level.swing(&self.scratch[..n]));
        // The mute ramps the output (never skipping the pop above, so the engine keeps draining):
        // while anything loads, and while the editor writes a random patch. The editor waits for the
        // acknowledgement before it rewrites the patch. With neither, the gain is exactly one.
        let fully_muted = self.mute.apply(&mut self.scratch[..n], self.hub.mute_wanted());
        self.hub.set_mute_acknowledged(fully_muted);
        for frame in &mut self.scratch[..n] {
            let g = gain::to_gain(self.params.output_gain.smoothed.next());
            frame[0] *= g;
            frame[1] *= g;
        }

        let channels = buffer.as_slice();
        if let [left, right] = channels {
            for (i, frame) in self.scratch[..n].iter().enumerate() {
                left[i] = frame[0];
                right[i] = frame[1];
            }
            for i in n..samples {
                left[i] = 0.0;
                right[i] = 0.0;
            }
        }
        let total = t0.elapsed();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "block budget in ns")]
        let budget_ns = (f64::from(u32::try_from(samples).unwrap_or(u32::MAX)) / self.sample_rate * 1e9) as u64;
        #[allow(clippy::cast_possible_truncation, reason = "durations of one audio block fit u64 ns")]
        self.perf.record(&perf::Sample {
            start_ns: perf::ns_of(t0),
            block: samples as u64,
            budget_ns,
            total_ns: total.as_nanos() as u64,
            exchange_ns: t_exchange.as_nanos() as u64,
            midi_ns: t_midi.saturating_sub(t_exchange).as_nanos() as u64,
            render_ns: total.saturating_sub(t_midi).as_nanos() as u64,
            events,
        });
        ProcessStatus::KeepAlive
    }
}

impl ClapPlugin for VxtEmulator {
    const CLAP_ID: &'static str = "dev.vxt.emulator";
    const CLAP_DESCRIPTION: Option<&'static str> =
        Some("Runs the user's own V-Synth XT OS package in an emulator. No Roland firmware or data is included.");
    const CLAP_MANUAL_URL: Option<&'static str> = None;
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] =
        &[ClapFeature::Instrument, ClapFeature::Synthesizer, ClapFeature::Stereo];
}

impl Vst3Plugin for VxtEmulator {
    const VST3_CLASS_ID: [u8; 16] = *b"VXTEmulatorXT001";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[Vst3SubCategory::Instrument, Vst3SubCategory::Synth];
}

nih_export_clap!(VxtEmulator);
nih_export_vst3!(VxtEmulator);
#[cfg(target_os = "macos")]
clap_wrapper::export_auv2!();

#[cfg(test)]
mod tests {
    use super::*;
    use nih_plug::params::persist::PersistentField;

    /// A size left behind by an older build (760 x 700, or the framed 720 x 606) is replaced by the
    /// default size.
    #[test]
    fn a_stale_persisted_editor_size_is_pinned_to_the_panel_size() {
        let params = VxtEmulator::default().params.clone();
        let stale = Arc::into_inner(EguiState::from_size(760, 700)).expect("unshared");
        <Arc<EguiState> as PersistentField<'_, EguiState>>::set(&params.editor_state, stale);
        assert_eq!(params.editor_state.size(), (760, 700), "the stale size was loaded");

        pin_editor_size(&params.editor_state, SkinMode::Hd, window_scale::default_scale(SkinMode::Hd));
        assert_eq!(params.editor_state.size(), default_editor_size(SkinMode::Hd));

        let framed = Arc::into_inner(EguiState::from_size(720, 606)).expect("unshared");
        <Arc<EguiState> as PersistentField<'_, EguiState>>::set(&params.editor_state, framed);
        pin_editor_size(&params.editor_state, SkinMode::Hd, window_scale::default_scale(SkinMode::Hd));
        assert_eq!(params.editor_state.size(), default_editor_size(SkinMode::Hd));
    }

    /// The LCD skin pins to its own, wider panel size, and the HD skin pins back to its default size.
    #[test]
    fn the_editor_size_follows_the_persisted_skin() {
        let params = VxtEmulator::default().params.clone();
        pin_editor_size(&params.editor_state, SkinMode::Lcd, window_scale::default_scale(SkinMode::Lcd));
        assert_eq!(params.editor_state.size(), default_editor_size(SkinMode::Lcd));
        pin_editor_size(&params.editor_state, SkinMode::Hd, window_scale::default_scale(SkinMode::Hd));
        assert_eq!(params.editor_state.size(), default_editor_size(SkinMode::Hd));
        assert_eq!(editor_size(SkinMode::Lcd), panels::xt::XT_SIZE);
    }

    /// A size the resize grip chose (the panel at 150 %) is kept, and kept at that scale when the
    /// skin changes.
    #[test]
    fn a_scaled_editor_size_is_kept() {
        let params = VxtEmulator::default().params.clone();
        let scaled = window_scale::scaled_size(EDITOR_SIZE, 1.5);
        let saved = Arc::into_inner(EguiState::from_size(scaled.0, scaled.1)).expect("unshared");
        <Arc<EguiState> as PersistentField<'_, EguiState>>::set(&params.editor_state, saved);
        pin_editor_size(&params.editor_state, SkinMode::Hd, window_scale::default_scale(SkinMode::Hd));
        assert_eq!(params.editor_state.size(), scaled);
    }

    /// A held note whose note-off never comes, and a playing transport, are forgotten when the host
    /// resets or deactivates the plugin, and when a new engine port comes in: none of them holds
    /// captures back afterwards.
    #[test]
    fn a_stop_forgets_held_notes_and_the_transport() {
        let playing = |plugin: &VxtEmulator| {
            plugin.hub.saved.note_midi(&[0x90, 60, 100]);
            plugin.hub.saved.note_block(true, 512, 48_000.0, std::time::Instant::now());
        };
        // Only the note-on is left, and only processed audio ends it.
        let stopped = |plugin: &VxtEmulator, what: &str| {
            assert_eq!(plugin.hub.saved.held_notes(), 0, "{what}: no note held");
            assert_eq!(plugin.hub.saved.playing_reason(std::time::Instant::now()), Some("note-on"), "{what}: the transport is not playing");
        };
        let mut plugin = VxtEmulator::default();
        playing(&plugin);
        plugin.reset();
        stopped(&plugin, "reset");

        playing(&plugin);
        let (port, _tap) = AudioPort::with_midi_tap(64);
        plugin.hub.offer_audio(port);
        plugin.take_new_port();
        stopped(&plugin, "a new port");

        playing(&plugin);
        plugin.deactivate();
        stopped(&plugin, "deactivate");
    }

    /// Deactivation parks the plugin before it asks for the flush: a parked plugin plays nothing,
    /// so the flush runs even though the last block played.
    #[test]
    fn deactivate_parks_before_it_flushes() {
        let mut plugin = VxtEmulator::default();
        plugin.hub.saved.note_change(crate::state::Change::Edit);
        // A note-on a moment ago: the synth still plays by the note-on's NOTE_QUIET.
        plugin.hub.saved.note_midi(&[0x90, 60, 100]);
        plugin.hub.saved.note_midi(&[0x80, 60, 0]);
        plugin.deactivate();
        assert_eq!(plugin.hub.saved.flushes.load(Ordering::Relaxed), 1, "the flush was asked for");
    }

    /// The host deactivates the plugin and destroys it at once, with every kind of helper thread
    /// pending: the refresher, the perf logger, a park, a flush and a background engine stop. When
    /// the drop returns none of them is running, and the drop did not wait out a tick or the grace.
    #[test]
    fn dropping_the_plugin_joins_every_helper_thread() {
        let missing = std::path::Path::new(crate::hub::tests::MISSING);
        let mut plugin = VxtEmulator::default();
        plugin.hub.set_package(missing);
        plugin.hub.start_refresher();
        let log = std::env::temp_dir().join(format!("vxt-perf-drop-test-{}.log", std::process::id()));
        plugin.perf.start_logger_to(log.clone(), &plugin.hub.helpers);
        plugin.hub.set_package(missing);
        plugin.hub.saved.note_change(crate::state::Change::Other);
        plugin.deactivate();
        let live = plugin.hub.helpers.live();
        assert!(live.load(Ordering::SeqCst) >= 3, "the refresher, the logger and the park are pending");

        let started = std::time::Instant::now();
        drop(plugin);
        let took = started.elapsed();
        eprintln!("plugin drop: took {took:?}");
        assert_eq!(live.load(Ordering::SeqCst), 0, "a helper thread outlived the plugin");
        assert!(took < crate::hub::tests::STOP_BOUND, "the drop took {took:?}");
        let _ = std::fs::remove_file(log);
    }

    const GLOBALS: &str =
        "skin = lcd\nbacklight = amber\nbuffer = low\ndaw-sync = off\nscale-hd = 1.5\nscale-lcd = 1.0\n";

    /// A plugin made as a host makes one, with the global settings in `dir`.
    fn plugin_with_globals(dir: &settings::tests::TempDir) -> VxtEmulator {
        VxtEmulator::with_settings(settings::Global::load(Some(dir.0.clone())))
    }

    /// A new instance starts from the global settings, and its window opens at the global scale
    /// for its skin, which pinning keeps.
    #[test]
    fn a_new_instance_starts_from_the_global_settings() {
        let dir = settings::tests::TempDir::new("new-instance");
        std::fs::write(dir.file(), GLOBALS).expect("written");
        let plugin = plugin_with_globals(&dir);
        let params = &plugin.params;
        assert_eq!(persisted_skin(params), SkinMode::Lcd);
        assert_eq!(params.backlight.lock().expect("not poisoned").as_str(), "amber");
        assert_eq!(params.buffer.get(), buffer::Buffer::Low);
        assert_eq!(params.daw_sync.lock().expect("not poisoned").as_str(), "off");
        assert!(!plugin.daw_sync);
        let at_global = window_scale::scaled_size(editor_size(SkinMode::Lcd), 1.0);
        assert_eq!(params.editor_state.size(), at_global);
        pin_persisted_editor_size(params);
        assert_eq!(params.editor_state.size(), at_global, "pinning keeps the global scale");
        // What the host saves for this instance carries the global values.
        let fields = params.serialize_fields();
        assert_eq!(fields.get("skin").map(String::as_str), Some("\"lcd\""));
        assert_eq!(fields.get("buffer").map(String::as_str), Some("\"low\""));

        // A project with the HD skin and no size it can use opens at the global HD scale.
        "hd".clone_into(&mut params.skin.lock().expect("not poisoned"));
        pin_persisted_editor_size(params);
        assert_eq!(params.editor_state.size(), window_scale::scaled_size(EDITOR_SIZE, 1.5));
    }

    /// Without a settings file a new instance has the built-in defaults.
    #[test]
    fn without_global_settings_a_new_instance_has_the_defaults() {
        let dir = settings::tests::TempDir::new("no-file");
        let plugin = plugin_with_globals(&dir);
        assert_eq!(persisted_skin(&plugin.params), SkinMode::Hd);
        assert_eq!(plugin.params.buffer.get(), buffer::Buffer::DEFAULT);
        assert_eq!(plugin.params.editor_state.size(), default_editor_size(SkinMode::Hd));
        assert!(plugin.daw_sync);
        assert!(!dir.file().exists(), "making an instance writes nothing");
    }

    /// A project the host restores overrides the globals with its own values (a key it lacks
    /// keeps the global one), and neither the restore nor opening the window writes the file.
    #[test]
    fn a_restored_project_overrides_the_globals_and_writes_nothing() {
        let dir = settings::tests::TempDir::new("restore");
        std::fs::write(dir.file(), GLOBALS).expect("written");
        let before = std::fs::read(dir.file()).expect("file");
        // A project saved by an instance with the built-in settings, without a DAW SYNC key.
        let mut project = VxtEmulator::with_settings(settings::Global::default()).params.serialize_fields();
        assert!(project.remove("daw-sync").is_some());

        let plugin = plugin_with_globals(&dir);
        plugin.params.deserialize_fields(&project);
        let params = &plugin.params;
        assert_eq!(persisted_skin(params), SkinMode::Hd);
        assert_eq!(params.backlight.lock().expect("not poisoned").as_str(), "red");
        assert_eq!(params.buffer.get(), buffer::Buffer::Normal);
        assert_eq!(params.daw_sync.lock().expect("not poisoned").as_str(), "off", "the global value");
        pin_persisted_editor_size(params);
        assert_eq!(params.editor_state.size(), default_editor_size(SkinMode::Hd), "the project's size");

        let mut state = editor::State::new(Arc::clone(&plugin.hub), Arc::clone(&plugin.params));
        let ctx = nih_plug_egui::egui::Context::default();
        let _ = ctx.run(nih_plug_egui::egui::RawInput::default(), |ctx| editor::build(ctx, &mut state));
        let _ = ctx.run(nih_plug_egui::egui::RawInput::default(), |ctx| editor::draw(ctx, &mut state));
        assert_eq!(std::fs::read(dir.file()).expect("file"), before, "the globals are unchanged");
        assert_eq!(std::fs::read_dir(&dir.0).expect("folder").count(), 1, "nothing else was written");
    }

    /// The HD window opens at 125 %, 800 x 600; the LCD skin at two thirds of its panel's width.
    #[test]
    fn the_default_editor_size_is_the_screen_at_its_default_scale() {
        let params = VxtEmulator::default().params.clone();
        assert_eq!(params.editor_state.size(), (800, 600));
        assert_eq!(default_editor_size(SkinMode::Lcd), (1040, 381));
    }
}
