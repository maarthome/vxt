//! Flows that drive the V-Synth OS's own Disk screens: import samples, load and save the project.
//!
//! The disk operations of [`crate::disk`] put files on the disk; the OS only takes them in through
//! its own screens (DISK → Import Files, Load Project, Save Project). A flow presses the panel
//! buttons and touches the screen as a user would, and after each input waits until the OS draws
//! what the next step needs, read from its text draw calls ([`ScreenText`]): a screen title, a
//! dialog, a list row. Each wait has a timeout in emulated time; a wait that runs out, or an error
//! dialog of the OS, stops the flow with an error, and the flow then backs out to the play screen
//! (CANCEL/ACCEPT on a dialog, EXIT) and removes the files it staged, so the disk is as before.
//!
//! [`FlowRunner`] runs one flow at a time on the engine's worker, between chunks. While a flow
//! runs, the user's panel input (touches, switches, the dial, the knobs) is dropped, so a tap on
//! the synth cannot send the flow to another screen; switch releases are applied when the flow
//! ends, so no switch stays held. MIDI and sliders pass. A flow always ends on the PATCH PLAY
//! screen (the screen a user was on is not known while the screen reader is off).
//!
//! On its DISK screens the OS keeps its sound off. A state saved there (by an older build, which
//! saved during flows, or by a user who left the synth on a DISK screen) restores onto that screen
//! with no flow to bring it back, so it stays silent. After such a restore the worker asks
//! [`peek_restored`] where the OS is, and when it is on a DISK screen runs the way back to PATCH
//! PLAY as a flow of its own ([`FlowRunner::submit_leave_restored`]).
//!
//! Timings below are the OS 2.02's on the emulator, in emulated time.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};

use machine::Machine;
use machine::panel::Switch;

use crate::card_sysex::{self, Model, SysexOutbox};
use crate::card_tables;
use crate::card_work::CardWork;
use crate::disk::{
    self, AudioFile, Backing, DiskError, DiskReply, DiskRequest, DiskResult, DiskTarget, DiskWorker, Export, PatchSource,
    ProjectFile, ProjectUndo, SAMPLE_OVERHEAD_BYTES, StagedProject, StagedWave, WaveNumbers,
};
use crate::engine::PanelInput;
use crate::p00::BODY_LEN;
use crate::patch_waves::PatchLayout;
use crate::screen::{ScreenText, row_number};
use crate::synth_state::{self, UserSample};
use crate::wavefile;
use crate::work_copy::{SampleFile, WorkCopy};

const CYCLES_PER_MS: u64 = machine::dsp::CPU_HZ / 1000;

/// How long a touch is held, and how long the OS gets after a touch, tap or dial before the next
/// input (the spike's timings).
const HOLD_MS: u64 = 100;
const SETTLE_MS: u64 = 150;
/// A screen change: the OS redraws within a few hundred ms; opening a file browser reads the
/// folder first ("Please Wait a Minute.", 1.5 s for the 224 files of a stock `WAVE`).
const SCREEN_MS: u64 = 3_000;
const BROWSER_MS: u64 = 15_000;
/// Import Files took under 3 s for 3 small files; Load Project 7–8 s for the stock project; Save
/// Project about 1.4 s plus the samples it writes. Generous, since an import of many megabytes
/// takes longer.
const IMPORT_MS: u64 = 120_000;
const PROJECT_MS: u64 = 300_000;
/// PATCH Write writes the patch into its slot and its `.P00` onto the disk before it shows PATCH
/// PLAY again: about 1.3 s after Execute.
const WRITE_MS: u64 = 15_000;

/// The OS's device for a backing: which of its Disk screens' sources (`Int`, `Card`) holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    /// The internal disk (`Int:\` in the OS's browsers).
    Int,
    /// The PC card (`Card:\`).
    Card,
}

impl Device {
    /// The device that holds `backing`.
    #[must_use]
    pub const fn of(backing: Backing) -> Self {
        match backing {
            Backing::InternalNand => Self::Int,
            Backing::Card => Self::Card,
        }
    }

    /// How the OS's browsers start a path on this device.
    #[must_use]
    pub const fn path_prefix(self) -> &'static str {
        match self {
            Self::Int => "Int:\\",
            Self::Card => "Card:\\",
        }
    }

    /// Where the device's button is in the column of buttons left of the OS's file browsers.
    #[must_use]
    pub const fn button(self) -> (u16, u16) {
        match self {
            Self::Int => (18, 150),
            Self::Card => (18, 185),
        }
    }
}

/// Characters the OS's project name keyboard has (with and without Shift), besides letters and
/// digits.
const NAME_SYMBOLS: &str = " !@#$%^&`()_-+=[]{}'";
/// Characters of a project name the OS keeps.
const NAME_LEN: usize = 16;

/// Whether the OS's name keyboard can type `name` as a project name: 1 to 16 letters, digits,
/// spaces and the keyboard's symbols, not starting or ending with a space.
#[must_use]
pub fn valid_project_name(name: &str) -> bool {
    !name.is_empty()
        && name.chars().count() <= NAME_LEN
        && name.trim() == name
        && name.chars().all(|c| c.is_ascii_alphanumeric() || NAME_SYMBOLS.contains(c))
}

/// A flow, run on a project folder ([`DiskTarget`]) by [`FlowRunner`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FlowRequest {
    /// Put audio files on the disk (into `WAVE`, at the next free numbers), import each with DISK →
    /// Import Files (Mark, OK, EXECUTE), and report the numbers the OS gave them
    /// ([`FlowReply::Imported`]). The staged copies are removed again afterwards: the OS keeps its
    /// own copy in sample RAM (marked unsaved) and writes it on its next Save Project; a staged copy
    /// left behind would come back as a second sample on the next Load Project. Refused before the
    /// OS sees anything when the samples do not fit sample RAM or the disk.
    ImportSamples(Vec<AudioFile>),
    /// A preset folder (as [`DiskRequest::ExportPatch`] writes) into user slot `slot` (0-based):
    /// its samples are imported as by [`FlowRequest::ImportSamples`], the patch's oscillators are
    /// pointed at the numbers the OS gave them, and the patch is written into the slot (RAM only,
    /// like the `.p00` loader) and selected ([`FlowReply::PresetLoaded`]).
    LoadPreset { files: Vec<ProjectFile>, slot: u16 },
    /// A `.prj` project folder: staged into the project as [`DiskRequest::StageProject`] does (its
    /// samples keep their numbers), then DISK → Load Project of the project
    /// ([`FlowReply::ProjectLoaded`]). Every RAM-only patch edit is lost, as on the unit. Samples
    /// in sample RAM that were never saved would be lost too: the flow refuses with
    /// [`DiskError::UnsavedWaves`] unless `discard_unsaved`.
    LoadProject { files: Vec<ProjectFile>, discard_unsaved: bool },
    /// DISK → Save Project onto the project, overwriting it ([`FlowReply::Saved`]). The current
    /// patch's unwritten edits are written into its slot first, as the OS's WRITE does (MENU →
    /// PATCH Write → Execute), so the saved project keeps them.
    SaveProject,
    /// [`DiskRequest::ExportPatch`]; with `save_first`, a refusal for unsaved samples runs Save
    /// Project and exports again ([`FlowReply::Exported`]).
    ExportPatch { source: PatchSource, name: Option<String>, save_first: bool },
    /// [`DiskRequest::ExportProject`], with `save_first` as for `ExportPatch`. The current patch's
    /// unwritten edits are written into its slot first, as the OS's WRITE does (MENU → PATCH Write →
    /// Execute): the project holds the stored slots, so the edits (and the samples only they play)
    /// would otherwise be left out.
    ExportProject { save_first: bool },
    /// The patch as the bytes of a `.p00` file ([`FlowReply::PatchFile`]), read from RAM: no disk
    /// work, so a patch that plays unsaved samples is no reason to run Save Project (a `.p00`
    /// holds no samples).
    ExportPatchFile { source: PatchSource },
    /// Rebuild the user's work from its saved copy on a fresh boot ([`FlowReply::WorkRestored`]):
    /// import the copy's samples in ascending saved number (as [`FlowRequest::ImportSamples`]),
    /// point every saved slot and the edit buffer at the numbers the OS gave them where those
    /// differ, write the slots, select the saved patch, put the edit buffer back with its edited
    /// mark, and end with Save Project when the copy says the work was saved and every sample
    /// came back. A sample that does not import is reported and skipped; the patches are written
    /// all the same. Refused, with nothing changed, when the V-Synth OS is not running or keeps its
    /// patches in a layout the plugin does not know. Boxed: a copy holds a whole patch body inline,
    /// and every [`crate::PanelInput`] would carry its size.
    RestoreWork(Box<WorkCopy>),
    /// Put a light preset back into the running OS ([`FlowReply::WorkRestored`]): the steps of
    /// [`FlowRequest::RestoreWork`] for the copy's slots, edit buffer and selected patch, with no
    /// sample import and no Save Project, whatever the copy says. `moved` maps a saved sample
    /// number to the number the OS gave that sample since the copy was made; the slots and the edit
    /// buffer are pointed at those numbers; `boot` is written as it is, after them: the boot
    /// snapshot's bodies of the slots the machine changed and the preset does not list, which are
    /// not the preset's own work and are not remapped. Refused, with nothing changed, as
    /// `RestoreWork` is.
    RestorePreset { copy: Box<WorkCopy>, moved: BTreeMap<u16, u16>, boot: Vec<(u16, [u8; BODY_LEN])> },
    /// Put a VC-1 or VC-2 card's saved work back into the running card OS
    /// ([`FlowReply::CardRestored`]), with no screen involved: once the card's disks have been quiet
    /// it writes every changed entry into the card's patch table in RAM, selects the saved patch
    /// (VC-1: memory set with `CC 32`, then the program change; the VC-2 has no selection MIDI can
    /// make, so it gets none), and sends the saved edit buffer as one `DT1` per block, each at least
    /// [`card_sysex::SYSEX_GAP_CYCLES`] after the one before. The worker then asks the card for its
    /// patch names again. Refused, with nothing changed, when the running OS is not the record's
    /// card, when the card's tables were not verified (see [`card_tables::verify`]), or when the
    /// record does not fit the card's tables. Boxed: a record holds whole table entries.
    RestoreCard(Box<CardWork>),
}

/// What [`FlowRequest::RestoreCard`] put back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CardRestore {
    /// Table entries written.
    pub entries: usize,
    /// Whether the saved selection was sent. Never on the VC-2, whose selection MIDI cannot restore.
    pub selected: bool,
    /// Whether the card's edit buffer is the saved one: on the VC-1 read back from RAM, on the VC-2
    /// whether the record had one to send.
    pub edit_buffer: bool,
}

/// What [`FlowRequest::RestoreWork`] rebuilt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkRestore {
    /// User slots written.
    pub patches: usize,
    /// Samples imported.
    pub samples: usize,
    /// Oscillators, in the slots and the edit buffer, pointed at a sample's new number.
    pub remapped: usize,
    /// Samples that did not come back: (file name, why).
    pub failed: Vec<(String, String)>,
    /// Whether Save Project ran and succeeded.
    pub saved: bool,
    /// Why Save Project failed, when it was run and did not succeed.
    pub save_error: Option<String>,
    /// Every sample that came back, in saved number order, with the number and the name the OS
    /// gave it. A copy of the work keeps its samples' files under these.
    pub restored: Vec<RestoredSample>,
}

/// A sample [`FlowRequest::RestoreWork`] brought back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestoredSample {
    /// Its number in the copy.
    pub saved: u16,
    /// The number the OS gave it: the copy's, unless another sample has that one.
    pub number: u16,
    /// The name the OS gave it: the copy's, unless the OS does not keep that name (characters a
    /// FAT name cannot hold become `_`).
    pub name: String,
}

/// A sample [`FlowRequest::ImportSamples`] imported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportedWave {
    /// The audio file's name, as given.
    pub file: String,
    /// The number it was staged at on the disk.
    pub staged: u16,
    /// The number the OS gave it: the one patches must use.
    pub number: u16,
    /// The name the OS shows for it.
    pub name: String,
    /// The number a preset folder gave it ([`FlowRequest::LoadPreset`] only).
    pub from: Option<u16>,
}

/// What [`FlowRequest::LoadProject`] did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectLoad {
    pub staged: StagedProject,
    /// The staged samples the OS now holds, by number.
    pub loaded_waves: Vec<u16>,
    /// The staged samples it does not hold.
    pub missing_waves: Vec<u16>,
}

/// The outcome of a [`FlowRequest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FlowReply {
    Imported(Vec<ImportedWave>),
    PresetLoaded { slot: u16, waves: Vec<ImportedWave>, remapped: usize },
    ProjectLoaded(ProjectLoad),
    /// `written`: the slot (0-based) the current patch's unwritten edits were written into first.
    Saved { written: Option<u16> },
    /// `written` as for `Saved`.
    Exported { export: Export, saved_first: bool, written: Option<u16> },
    /// The `.p00` file's bytes, and the wave numbers the patch plays, in order.
    PatchFile { bytes: Vec<u8>, waves: Vec<u16> },
    WorkRestored(WorkRestore),
    CardRestored(CardRestore),
}

pub type FlowResult = Result<FlowReply, DiskError>;

/// A finished flow, for the worker to publish.
#[derive(Debug)]
pub struct FlowFinished {
    pub result: FlowResult,
    /// A slot the flow wrote, to be selected so the OS plays it.
    pub select: Option<u16>,
    /// User panel inputs dropped while the flow ran.
    pub ignored_input: u32,
    /// The runner's own flow ([`FlowRunner::submit_leave_restored`]): its `result` is for nobody
    /// and is not published.
    pub internal: bool,
    /// A [`FlowRequest::RestoreCard`]: it wrote to the card past the worker's readback, so the
    /// worker reads the card's temporary area again, whatever the result.
    pub card_flow: bool,
    /// The card flow got as far as writing table entries (and may have gone on to select a patch
    /// and send the edit buffer), even if it then failed: the card's stored names are read again
    /// too.
    pub card_written: bool,
}

// ---------------------------------------------------------------------------------------------
// Steps
// ---------------------------------------------------------------------------------------------

/// Everything a flow carries between its steps.
struct Ctx {
    target: DiskTarget,
    device: Device,
    /// [`ScreenText::seq`] just before the last panel input: "drawn since" counts from here.
    mark: u64,
    /// The result of the last [`Step::Disk`] that keeps its error.
    disk: Option<DiskResult>,
    /// Samples in sample RAM before the import.
    before: Vec<UserSample>,
    /// The import's EXECUTE was touched: from then on the OS may take samples into sample RAM.
    import_started: bool,
    /// Audio file names, staged waves (in list order) and the import's outcome.
    files: Vec<String>,
    staged: Vec<StagedWave>,
    imported: Vec<ImportedWave>,
    /// The wave folder as sorted by number, for the browser's positions.
    listing: Vec<u16>,
    /// Staged files to remove if the flow fails.
    cleanup: Vec<String>,
    reply: Option<FlowReply>,
    select: Option<u16>,
    saved_first: bool,
    /// The slot (0-based) [`write_edits`] wrote the current patch's edits into.
    written: Option<u16>,
    staged_project: Option<StagedProject>,
    /// How to undo the staged project while the OS has not been told to load it.
    unstage: Option<ProjectUndo>,
    /// [`FlowRequest::LoadPreset`]: the patch and the numbers its folder gave the samples.
    preset: Option<([u8; BODY_LEN], Vec<u16>)>,
    /// [`FlowRequest::RestoreWork`]'s work and outcome so far.
    restore: Option<Box<Restoring>>,
    /// The card whose tables were verified (see [`FlowRunner::set_card_model`]).
    card: Option<Model>,
    /// [`FlowRequest::RestoreCard`]'s record and outcome so far.
    card_restore: Option<Box<CardRestoring>>,
    /// [`FlowRequest::RestoreCard`] began writing the card's table (see
    /// [`FlowFinished::card_written`]).
    card_written: bool,
    /// The worker's disk gate as of this poll (see [`FlowRunner::note_disk_gate`]).
    disk_gate: Option<disk::QuietGate>,
    /// What to do instead of stopping when a step fails: the runner backs out to PATCH PLAY,
    /// removes the staged files, and runs the steps this gives (from the failure) in place of the
    /// rest. Taken once.
    recover: Option<Recover>,
}

type Recover = Box<dyn FnOnce(&mut Ctx, &Machine, DiskError) -> Vec<Step>>;

type Then = Box<dyn FnOnce(&mut Ctx, &mut Machine, &ScreenText) -> Result<Vec<Step>, DiskError>>;
type Check = Box<dyn Fn(&Ctx, &Machine, &ScreenText) -> bool>;

/// What a wait waits for.
enum Until {
    /// The screen's title contains this.
    Title(&'static str),
    /// A dialog (or the MODE menu) whose title contains this is up.
    Dialog(&'static str),
    /// A text containing this was drawn since the last input.
    Drawn(&'static str),
    /// A check of the machine, made at most every given ms (it may be costly).
    Every(u64, Check),
}

enum Step {
    Tap(Switch),
    Touch(u16, u16),
    /// Touch the middle of the newest text on screen containing this (a button's label).
    TouchText(&'static str),
    /// Let the OS run this many ms.
    Sleep(u64),
    Wait { until: Until, ms: u64, what: String, soft: bool },
    Disk { request: DiskRequest, keep_error: bool },
    Then(Then),
    /// Open the MODE menu from wherever the OS is (tries so far).
    ModeMenu(u8),
    /// Back to PATCH PLAY, through dialogs and menus (tries so far). Never fails.
    Home(u8),
    /// Move the browser's cursor to item `index` (1-based), which should be wave `number`.
    SelectRow { index: usize, number: u16 },
    /// Mark the browser's row under the cursor, which is wave `number` (the OS then moves the
    /// cursor to the next row).
    Mark(u16),
    /// Open the folder `WAVE` of the project in the Import Files browser (tries so far).
    WaveFolder(u8),
    /// Select the project's row in a Load/Save Project browser (tries so far).
    PickProject(u8),
    /// Make the file browser show the flow's device (tries so far).
    Device(u8),
    /// In the Save Project browser: save onto the project's row when the device has it, or make it
    /// with New Project and the name keyboard when not.
    SaveTarget,
    /// Type the project name on the OS's name keyboard: the next character, and how often Shift
    /// was tried for it.
    TypeName { name: Vec<char>, next: usize, shifts: u8 },
}

impl Step {
    /// A short description, for traces.
    fn label(&self, screen: &ScreenText) -> String {
        match self {
            Self::Tap(s) => format!("tap {s:?}"),
            Self::Touch(x, y) => format!("touch {x},{y}"),
            Self::TouchText(t) => format!("touch {t:?}"),
            Self::Sleep(ms) => format!("sleep {ms} ms"),
            Self::Wait { what, until, .. } => match until {
                Until::Title(t) => format!("wait title {t:?}"),
                Until::Dialog(t) => format!("wait dialog {t:?}"),
                Until::Drawn(t) => format!("wait drawn {t:?}"),
                Until::Every(..) => format!("wait {what:?}"),
            },
            Self::Disk { request, .. } => format!("disk {}", request_name(request)),
            Self::Then(_) => "then".into(),
            Self::ModeMenu(n) => format!("mode menu ({n})"),
            Self::Home(n) => format!("home ({n}) [title {:?}, dialog {:?}]", screen.title(), screen.dialog_title()),
            Self::SelectRow { index, number } => format!("select row {index} = {number:03} [counter {:?}]", screen.counter()),
            Self::Mark(n) => format!("mark {n:03}"),
            Self::WaveFolder(n) => format!("wave folder ({n}) [path {:?}]", screen.path()),
            Self::PickProject(n) => format!("pick project ({n})"),
            Self::Device(n) => format!("device ({n}) [path {:?}]", screen.path()),
            Self::SaveTarget => "save target".into(),
            Self::TypeName { name, next, shifts } => {
                format!("type {:?} at {next} (shift {shifts}) [field {:?}]", name.iter().collect::<String>(), name_field(screen))
            }
        }
    }
}

fn request_name(r: &DiskRequest) -> &'static str {
    match r {
        DiskRequest::Info => "Info",
        DiskRequest::StageWaves { .. } => "StageWaves",
        DiskRequest::StagePatches(_) => "StagePatches",
        DiskRequest::ExportPatch { .. } => "ExportPatch",
        DiskRequest::ExportProject => "ExportProject",
        DiskRequest::LoadPreset { .. } => "LoadPreset",
        DiskRequest::RemoveWaves(_) => "RemoveWaves",
        DiskRequest::StageProject(_) => "StageProject",
        DiskRequest::UnstageProject(_) => "UnstageProject",
        DiskRequest::ReadProjectWave { .. } => "ReadProjectWave",
    }
}

fn wait(until: Until, ms: u64, what: impl Into<String>) -> Step {
    Step::Wait { until, ms, what: what.into(), soft: false }
}

fn then(f: impl FnOnce(&mut Ctx, &mut Machine, &ScreenText) -> Result<Vec<Step>, DiskError> + 'static) -> Step {
    Step::Then(Box::new(f))
}

/// A step's progress.
enum Poll {
    Pending,
    /// Done; these steps run next.
    Done(Vec<Step>),
    Fail(DiskError),
}

/// The state of the step being run.
#[derive(Default)]
enum Active {
    #[default]
    Start,
    /// Waiting until a cycle; `release` is a touch to lift then.
    Until { cycle: u64, release: Option<(u16, u16)> },
    Waiting { deadline: u64, next_check: u64 },
    Disk,
    /// [`Step::SelectRow`]: dial turns tried, and the cycle the counter must be right by.
    Seeking { tries: u8, deadline: u64 },
}

fn after(m: &Machine, ms: u64) -> u64 {
    m.cycles + ms * CYCLES_PER_MS
}

/// The project folder's name as the OS's browsers show it (`[Internal        .prj ]`).
fn project_stem(target: &DiskTarget) -> String {
    let name = target.project.rsplit('/').next().unwrap_or(&target.project);
    name.rsplit_once('.').map_or(name, |(stem, _)| stem).to_ascii_lowercase()
}

/// A dialog's text in one line.
fn dialog_text(screen: &ScreenText) -> String {
    let lines = screen.dialog_lines();
    if lines.is_empty() { screen.dialog_title().unwrap_or("").to_owned() } else { lines.join(" ") }
}

/// Run one poll of `step`.
#[allow(clippy::too_many_lines, reason = "one arm per step kind")]
fn poll_step(
    step: &mut Step,
    active: &mut Active,
    ctx: &mut Ctx,
    m: &mut Machine,
    screen: &ScreenText,
    disk: &mut DiskWorker,
) -> Poll {
    let now = m.cycles;
    match step {
        Step::Tap(_) | Step::Touch(..) | Step::TouchText(_) | Step::Sleep(_) => {
            if let Active::Until { cycle, release } = active {
                if now < *cycle {
                    return Poll::Pending;
                }
                if let Some((x, y)) = release.take() {
                    m.set_touch(f64::from(x), f64::from(y), false);
                    *active = Active::Until { cycle: after(m, SETTLE_MS), release: None };
                    return Poll::Pending;
                }
                return Poll::Done(Vec::new());
            }
            if let Step::Sleep(wait_ms) = step {
                *active = Active::Until { cycle: after(m, *wait_ms), release: None };
                return Poll::Pending;
            }
            ctx.mark = screen.seq();
            let (x, y) = match step {
                Step::Tap(s) => {
                    m.tap_switch(*s);
                    *active = Active::Until { cycle: after(m, SETTLE_MS), release: None };
                    return Poll::Pending;
                }
                Step::Touch(x, y) => (*x, *y),
                Step::TouchText(label) => match screen.find(label) {
                    Some(t) => t.center(),
                    None => return Poll::Fail(DiskError::Screen(format!("the {label} button"))),
                },
                _ => return Poll::Fail(DiskError::Internal),
            };
            m.set_touch(f64::from(x), f64::from(y), true);
            *active = Active::Until { cycle: after(m, HOLD_MS), release: Some((x, y)) };
            Poll::Pending
        }
        Step::Wait { until, ms: wait_ms, what, soft } => {
            if !matches!(active, Active::Waiting { .. }) {
                *active = Active::Waiting { deadline: after(m, *wait_ms), next_check: now };
            }
            let Active::Waiting { deadline, next_check } = active else { return Poll::Fail(DiskError::Internal) };
            let deadline = *deadline;
            if screen.dialog_title() == Some("ERROR") && !matches!(until, Until::Dialog("ERROR")) {
                return Poll::Fail(DiskError::Os(dialog_text(screen)));
            }
            let met = match until {
                Until::Title(t) => screen.title().is_some_and(|title| title.contains(*t)) && screen.dialog_title().is_none(),
                Until::Dialog(t) => screen.dialog_title().is_some_and(|title| title.contains(*t)),
                Until::Drawn(t) => screen.drawn_since(ctx.mark, t),
                Until::Every(every, check) => {
                    if now >= *next_check {
                        *next_check = now + *every * CYCLES_PER_MS;
                        check(ctx, m, screen)
                    } else {
                        false
                    }
                }
            };
            if met {
                Poll::Done(Vec::new())
            } else if now >= deadline {
                if *soft { Poll::Done(Vec::new()) } else { Poll::Fail(DiskError::Screen(what.clone())) }
            } else {
                Poll::Pending
            }
        }
        Step::Disk { request, keep_error } => {
            if matches!(active, Active::Start) {
                disk.submit(ctx.target.clone(), request.clone());
                *active = Active::Disk;
            }
            let Some(done) = disk.poll(m) else { return Poll::Pending };
            match done.result {
                Err(e) if !*keep_error => Poll::Fail(e),
                result => {
                    ctx.disk = Some(result);
                    Poll::Done(Vec::new())
                }
            }
        }
        Step::Then(_) => {
            let Step::Then(f) = std::mem::replace(step, Step::Home(0)) else { return Poll::Fail(DiskError::Internal) };
            match f(ctx, m, screen) {
                Ok(next) => Poll::Done(next),
                Err(e) => Poll::Fail(e),
            }
        }
        Step::ModeMenu(tries) => {
            if screen.dialog_title().is_some_and(|t| t.contains("MODE MENU")) {
                return Poll::Done(Vec::new());
            }
            let menu = || wait(Until::Dialog("MODE MENU"), 1_500, "the MODE menu");
            match *tries {
                0 => Poll::Done(vec![Step::Tap(Switch::Mode), Step::Wait { until: Until::Dialog("MODE MENU"), ms: 1_500, what: String::new(), soft: true }, Step::ModeMenu(1)]),
                // The MODE menu did not open: a dialog or another screen holds the panel.
                _ => Poll::Done(vec![Step::Home(0), Step::Tap(Switch::Mode), menu()]),
            }
        }
        Step::Home(tries) => {
            let dialog = screen.dialog_title();
            if dialog.is_none() && screen.title().is_some_and(|t| t.contains("PATCH PLAY")) {
                return Poll::Done(Vec::new());
            }
            if *tries >= 8 {
                // Give up quietly: the flow's own result stands.
                return Poll::Done(Vec::new());
            }
            let action = match dialog {
                Some(t) if t.contains("MODE MENU") => Step::Touch(75, 50),
                Some("ERROR") => button(screen, "ACCEPT", (160, 204)),
                Some(_) if screen.shows("CANCEL") => button(screen, "CANCEL", (50, 204)),
                Some(_) => button(screen, "ACCEPT", (160, 204)),
                None => Step::Tap(Switch::Exit),
            };
            Poll::Done(vec![action, Step::Sleep(700), Step::Home(*tries + 1)])
        }
        Step::SelectRow { index, number } => {
            let (tries, deadline) = match active {
                Active::Seeking { tries, deadline } => (*tries, *deadline),
                _ => (0, 0),
            };
            let Some((cursor, _)) = screen.counter() else {
                return if now >= deadline && tries > 0 {
                    Poll::Fail(DiskError::Screen("the Import Files list".into()))
                } else {
                    if tries == 0 {
                        *active = Active::Seeking { tries: 1, deadline: after(m, SCREEN_MS) };
                    }
                    Poll::Pending
                };
            };
            let row = screen.cursor_row().and_then(|r| row_number(&r.text)).map(|(n, _)| n);
            if cursor == *index && row == Some(*number) {
                return Poll::Done(Vec::new());
            }
            if tries > 0 && now < deadline && cursor != *index {
                return Poll::Pending;
            }
            if tries >= 24 {
                return Poll::Fail(DiskError::Screen(format!("file {number:03} in the Import Files list")));
            }
            // Dial toward the index; once there, toward the number if the row is another file.
            let delta: i64 = if cursor == *index {
                match row {
                    Some(r) if r < *number => 1,
                    Some(_) => -1,
                    None => 1,
                }
            } else {
                *index as i64 - cursor as i64
            };
            let step = delta.clamp(-120, 120) as i8;
            m.turn_dial(step);
            if cursor == *index {
                // Off by one or more: search from here and stop expecting the index.
                *index = (cursor as i64 + i64::from(step)).max(1) as usize;
            }
            // The OS moves the cursor about one row per 11 ms; allow 30 ms a row.
            *active = Active::Seeking { tries: tries + 1, deadline: after(m, 1_000 + 30 * u64::from(step.unsigned_abs())) };
            Poll::Pending
        }
        Step::Mark(number) => {
            let number = *number;
            if row_marked(screen, number) {
                return Poll::Done(Vec::new());
            }
            Poll::Done(vec![
                Step::Touch(140, 224),
                wait(Until::Every(10, Box::new(move |_, _, s| row_marked(s, number))), SCREEN_MS, format!("file {number:03} marked in the Import Files list")),
            ])
        }
        Step::WaveFolder(tries) => {
            let Some(path) = screen.path() else {
                return Poll::Fail(DiskError::Screen("the Import Files path".into()));
            };
            let lower = path.to_ascii_lowercase();
            let project_name = project_stem(&ctx.target);
            if !path.starts_with(ctx.device.path_prefix()) {
                if *tries >= 6 {
                    return Poll::Fail(DiskError::Screen(format!("the {} device in Import Files", ctx.device.path_prefix())));
                }
                return Poll::Done(vec![Step::Device(0), Step::WaveFolder(*tries + 1)]);
            }
            if lower.ends_with(&format!("{project_name}.prj\\wave\\")) {
                return Poll::Done(Vec::new());
            }
            if *tries >= 6 {
                return Poll::Fail(DiskError::Screen("the project's Wave folder in Import Files".into()));
            }
            let row_with = |needle: &str| {
                screen.items().iter().rev().find(|t| (40..190).contains(&t.y) && t.text.to_ascii_lowercase().contains(needle))
            };
            let next = if lower.ends_with(&format!("{project_name}.prj\\")) {
                match row_with("[wave") {
                    // The project's folder: select [Wave] and Open it.
                    Some(row) => {
                        let (x, y) = row.center();
                        vec![Step::Touch(x, y), Step::Touch(180, 224), wait(Until::Drawn("Wave\\"), BROWSER_MS, "the Wave folder in Import Files")]
                    }
                    None => return Poll::Fail(DiskError::Screen(format!("the Wave folder of {} in Import Files", ctx.target.project))),
                }
            } else if lower.ends_with(":\\") {
                // The device's root: select the project's folder and Open it.
                match project_row(screen, &ctx.target) {
                    Some(row) => {
                        let (x, y) = row.center();
                        vec![Step::Touch(x, y), Step::Touch(180, 224), wait(Until::Drawn(".prj\\"), BROWSER_MS, "the project's folder in Import Files")]
                    }
                    None => return Poll::Fail(DiskError::Screen(format!("the project {} in Import Files", ctx.target.project))),
                }
            } else {
                // Elsewhere: Close goes up a folder.
                vec![Step::Touch(220, 224), wait(Until::Drawn(":\\"), BROWSER_MS, "the folder above in Import Files")]
            };
            Poll::Done(next.into_iter().chain([Step::Sleep(200), Step::WaveFolder(*tries + 1)]).collect())
        }
        Step::Device(tries) => {
            let prefix = ctx.device.path_prefix();
            if screen.path().is_some_and(|p| p.starts_with(prefix)) {
                return Poll::Done(Vec::new());
            }
            if *tries >= 3 {
                return Poll::Fail(DiskError::Screen(format!("the {prefix} device in the file browser")));
            }
            let (x, y) = ctx.device.button();
            Poll::Done(vec![
                Step::Touch(x, y),
                Step::Wait {
                    until: Until::Every(10, Box::new(move |_, _, s| s.path().is_some_and(|p| p.starts_with(prefix)))),
                    ms: BROWSER_MS,
                    what: String::new(),
                    soft: true,
                },
                Step::Sleep(300),
                Step::Device(*tries + 1),
            ])
        }
        Step::SaveTarget => {
            let Some(path) = screen.path() else {
                return Poll::Fail(DiskError::Screen("the Save Project browser's path".into()));
            };
            if !path.starts_with(ctx.device.path_prefix()) {
                return Poll::Done(vec![Step::Device(0), Step::SaveTarget]);
            }
            if project_row(screen, &ctx.target).is_some() {
                return Poll::Done(vec![Step::PickProject(0), Step::Touch(300, 224)]);
            }
            let name = ctx.target.name().to_owned();
            if !valid_project_name(&name) {
                return Poll::Fail(DiskError::BadProjectName(name));
            }
            // New Project: the OS asks for the name with its keyboard.
            Poll::Done(vec![
                Step::Touch(18, 30),
                wait(Until::Every(10, Box::new(|_, _, s| s.shows("PROJECT Name") && s.shows("Clear"))), SCREEN_MS, "the PROJECT Name keyboard"),
                Step::TouchText("Clear"),
                Step::TypeName { name: name.chars().collect(), next: 0, shifts: 0 },
                Step::Touch(300, 224),
            ])
        }
        Step::TypeName { name, next, shifts } => {
            if *next >= name.len() {
                let typed: String = name.iter().collect();
                return if name_field(screen).trim_end() == typed {
                    Poll::Done(Vec::new())
                } else {
                    Poll::Fail(DiskError::Screen(format!("the project name {typed:?} on the name keyboard")))
                };
            }
            let c = name[*next];
            let key = if c == ' ' {
                Some(SPACE_KEY)
            } else {
                let label = c.to_string();
                screen.items().iter().rev().find(|t| t.text == label && (60..175).contains(&t.y)).map(crate::screen::TextItem::center)
            };
            let (at, tried) = (*next, *shifts);
            let name = std::mem::take(name);
            match key {
                Some((x, y)) => Poll::Done(vec![Step::Touch(x, y), Step::TypeName { name, next: at + 1, shifts: 0 }]),
                // The other half of the keyboard has it.
                None if tried < 2 => Poll::Done(vec![Step::TouchText("Shift"), Step::TypeName { name, next: at, shifts: tried + 1 }]),
                None => Poll::Fail(DiskError::Screen(format!("the key {c:?} on the name keyboard"))),
            }
        }
        Step::PickProject(tries) => {
            let Some(path) = screen.path() else {
                return Poll::Fail(DiskError::Screen("the project browser's path".into()));
            };
            if !path.starts_with(ctx.device.path_prefix()) {
                if *tries >= 3 {
                    return Poll::Fail(DiskError::Screen(format!("the {} device in the project browser", ctx.device.path_prefix())));
                }
                return Poll::Done(vec![Step::Device(0), Step::PickProject(*tries + 1)]);
            }
            match project_row(screen, &ctx.target) {
                Some(row) if row.highlighted => Poll::Done(Vec::new()),
                Some(row) if *tries < 3 => {
                    let (x, y) = row.center();
                    Poll::Done(vec![Step::Touch(x, y), Step::Sleep(300), Step::PickProject(*tries + 1)])
                }
                _ => Poll::Fail(DiskError::Screen(format!("the project {} in the project browser", ctx.target.project))),
            }
        }
    }
}

/// Where a touch types a space on the name keyboard (its wide blank key).
const SPACE_KEY: (u16, u16) = (138, 193);

/// The name field of the OS's name keyboard, one character per cell.
fn name_field(screen: &ScreenText) -> String {
    let mut cells = std::collections::BTreeMap::new();
    for t in screen.items().iter().filter(|t| t.y == 37 && (80..224).contains(&t.x)) {
        cells.insert(t.x, t.text.clone());
    }
    cells.into_values().collect()
}

/// The project browser's row of the flow's project (`[Name    .prj ]`, the name padded).
fn project_row<'a>(screen: &'a ScreenText, target: &DiskTarget) -> Option<&'a crate::screen::TextItem> {
    let project_name = project_stem(target);
    screen.items().iter().rev().find(|t| {
        let lower = t.text.to_ascii_lowercase();
        let name = lower.trim_start().strip_prefix('[').and_then(|r| r.split_once(".prj")).map(|(n, _)| n.trim_end());
        (40..190).contains(&t.y) && name == Some(project_name.as_str())
    })
}

/// Whether the browser shows the row of wave `number` marked.
fn row_marked(screen: &ScreenText, number: u16) -> bool {
    screen
        .items()
        .iter()
        .filter(|t| (40..190).contains(&t.y))
        .filter_map(|t| row_number(&t.text))
        .any(|(n, marked)| n == number && marked)
}

/// Touch the button labelled `label`, or `fallback` when the label is not on screen.
fn button(screen: &ScreenText, label: &str, fallback: (u16, u16)) -> Step {
    let (x, y) = screen.find(label).map_or(fallback, crate::screen::TextItem::center);
    Step::Touch(x, y)
}

// ---------------------------------------------------------------------------------------------
// Flows
// ---------------------------------------------------------------------------------------------

/// MODE → DISK → the menu button at `at`, then wait for the screen titled `title`.
fn disk_screen(at: (u16, u16), title: &'static str) -> Vec<Step> {
    vec![
        Step::ModeMenu(0),
        Step::Touch(75, 115),
        wait(Until::Title("DISK UTILITY MENU"), SCREEN_MS, "the DISK menu"),
        Step::Touch(at.0, at.1),
        wait(Until::Title(title), BROWSER_MS, format!("the {title} screen")),
    ]
}

/// Leave a DISK browser (Cancel) and go back to PATCH PLAY.
fn leave_disk() -> Vec<Step> {
    vec![
        Step::Touch(260, 224),
        Step::Wait { until: Until::Title("DISK UTILITY MENU"), ms: SCREEN_MS, what: String::new(), soft: true },
        Step::Home(0),
    ]
}

/// The sample name the OS gives a staged file (`225 Kick.wav` → `Kick`).
fn staged_name(file_name: &str) -> &str {
    let stem = file_name.rsplit_once('.').map_or(file_name, |(stem, _)| stem);
    stem.get(4..).unwrap_or(stem)
}

fn vsynth_running(m: &Machine) -> Result<(), DiskError> {
    if synth_state::is_vsynth_os_active(m) { Ok(()) } else { Err(DiskError::NotVSynth) }
}

/// Stage `files`, check sample RAM, and import them with DISK → Import Files. Leaves the outcome
/// in `ctx.imported` (in file order) and the staged copies removed.
fn import(files: Vec<AudioFile>) -> Vec<Step> {
    vec![
        then(move |ctx, m, _| {
            vsynth_running(m)?;
            ctx.before = synth_state::user_samples(&m.board.sdram);
            ctx.files = files.iter().map(|f| f.name.clone()).collect();
            Ok(vec![Step::Disk { request: DiskRequest::StageWaves { files, numbers: WaveNumbers::NextFree }, keep_error: false }])
        }),
        then(|ctx, m, _| {
            let Some(Ok(DiskReply::WavesStaged(staged))) = ctx.disk.take() else { return Err(DiskError::Internal) };
            ctx.cleanup = staged.iter().map(|s| s.file_name.clone()).collect();
            ctx.staged = staged;
            let needed: u64 = ctx.staged.iter().map(|s| s.ram_bytes + SAMPLE_OVERHEAD_BYTES).sum();
            if let Some(free) = synth_state::sample_memory_free(&m.board.xt_ram)
                && needed > free
            {
                return Err(DiskError::NoSampleMemory { needed, free });
            }
            Ok(vec![Step::Disk { request: DiskRequest::Info, keep_error: false }])
        }),
        then(|ctx, _, _| {
            let Some(Ok(DiskReply::Info(info))) = ctx.disk.take() else { return Err(DiskError::Internal) };
            // The browser lists the folder by name, which for `NNN Name` files is by number.
            let mut listing: Vec<u16> = info.links.iter().copied().chain(info.user_waves.iter().map(|w| w.number)).collect();
            listing.sort_unstable();
            ctx.listing = listing;
            let mut order: Vec<&StagedWave> = ctx.staged.iter().collect();
            order.sort_by_key(|s| s.number);
            let mut steps = disk_screen((75, 160), "DISK Import Files");
            steps.push(Step::Touch(18, 68));
            steps.push(Step::Sleep(300));
            steps.push(Step::WaveFolder(0));
            for s in order {
                let index = ctx.listing.iter().position(|&n| n == s.number).map_or(ctx.listing.len(), |i| i + 1);
                steps.push(Step::SelectRow { index, number: s.number });
                steps.push(Step::Mark(s.number));
            }
            steps.extend([
                Step::Touch(300, 224),
                wait(Until::Dialog("WARNING"), SCREEN_MS, "the IMPORT FILE confirmation"),
                Step::TouchText("EXECUTE"),
                then(|ctx, _, _| {
                    ctx.import_started = true;
                    Ok(Vec::new())
                }),
                wait(
                    Until::Every(
                        500,
                        Box::new(|ctx, m, s| {
                            s.drawn_since(ctx.mark, "DISK Import Files")
                                && s.dialog_title().is_none()
                                && new_samples(&ctx.before, &synth_state::user_samples(&m.board.sdram)).len() >= ctx.staged.len()
                        }),
                    ),
                    IMPORT_MS,
                    "the imported samples in sample RAM",
                ),
            ]);
            steps.extend(leave_disk());
            steps.push(then(|ctx, m, _| {
                ctx.imported = match_imports(ctx, &synth_state::user_samples(&m.board.sdram))?;
                let names = std::mem::take(&mut ctx.cleanup);
                Ok(vec![Step::Disk { request: DiskRequest::RemoveWaves(names), keep_error: false }])
            }));
            Ok(steps)
        }),
    ]
}

/// `error` stopped an import after the OS began it: say which samples it has taken into sample RAM.
fn partly_imported(error: DiskError, ctx: &Ctx, m: &Machine) -> DiskError {
    let after = synth_state::user_samples(&m.board.sdram);
    let mut taken = new_samples(&ctx.before, &after);
    taken.sort_by_key(|s| s.number);
    let in_memory = taken.iter().map(|s| format!("{:03} {}", s.number, s.name)).collect();
    DiskError::PartlyImported { error: Box::new(error), in_memory }
}

/// Samples in `after` that were not in `before` (by number, name and unsaved mark).
fn new_samples<'a>(before: &[UserSample], after: &'a [UserSample]) -> Vec<&'a UserSample> {
    after.iter().filter(|s| !before.contains(s)).collect()
}

/// Pair the staged files with the samples the OS added: by name first, then in number order.
fn match_imports(ctx: &Ctx, after: &[UserSample]) -> Result<Vec<ImportedWave>, DiskError> {
    let found = pair_imports(ctx, after);
    let missing: Vec<String> =
        ctx.staged.iter().zip(&found).filter(|(_, f)| f.is_none()).map(|(st, _)| st.file_name.clone()).collect();
    if !missing.is_empty() {
        return Err(DiskError::NotImported(missing));
    }
    Ok(ctx
        .staged
        .iter()
        .zip(found.into_iter().flatten())
        .enumerate()
        .map(|(i, (st, s))| ImportedWave {
            file: ctx.files.get(i).cloned().unwrap_or_default(),
            staged: st.number,
            number: s.number,
            name: s.name.clone(),
            from: None,
        })
        .collect())
}

/// The sample the OS added for each staged file, in file order (`None` for a file it has not
/// taken): by name first, then in number order.
fn pair_imports<'a>(ctx: &Ctx, after: &'a [UserSample]) -> Vec<Option<&'a UserSample>> {
    let mut new = new_samples(&ctx.before, after);
    new.sort_by_key(|s| s.number);
    let mut taken = BTreeSet::new();
    let mut found: Vec<Option<&UserSample>> = ctx
        .staged
        .iter()
        .map(|st| {
            let s = new.iter().find(|s| !taken.contains(&s.number) && s.name == staged_name(&st.file_name))?;
            taken.insert(s.number);
            Some(*s)
        })
        .collect();
    let mut rest = new.iter().filter(|s| !taken.contains(&s.number));
    for slot in found.iter_mut().filter(|f| f.is_none()) {
        *slot = rest.next().copied();
    }
    found
}

/// DISK → Save Project onto the project.
/// Room [`save_project`] allows a sample's WAV header beyond its audio.
const SAVE_HEADER_BYTES: u64 = 512;

/// The steps of Save Project. First checks that the unsaved samples fit the disk: the OS's own
/// "Disk Full !" after a failed save leaves its view of the disk out of step with the disk, so
/// a later save can strand clusters (seen on the real OS), and the flow does not let it get there.
fn save_project() -> Vec<Step> {
    let mut steps = save_room();
    steps.extend(save_screens());
    steps
}

/// The check of [`save_project`] that the unsaved samples fit the disk.
fn save_room() -> Vec<Step> {
    vec![
        Step::Disk { request: DiskRequest::Info, keep_error: false },
        then(|ctx, m, _| {
            let Some(Ok(DiskReply::Info(info))) = ctx.disk.take() else { return Err(DiskError::Internal) };
            let cluster = (info.cluster_bytes as u64).max(1);
            let needed: u64 = synth_state::user_samples(&m.board.sdram)
                .iter()
                .filter(|s| s.edited)
                .map(|s| (s.bytes + SAVE_HEADER_BYTES).div_ceil(cluster) * cluster)
                .sum();
            if needed > info.free_bytes {
                return Err(DiskError::NoSpace { needed, free: info.free_bytes, disk: ctx.target.backing });
            }
            Ok(Vec::new())
        }),
    ]
}

/// DISK → Save Project onto the project, on the OS's screens.
fn save_screens() -> Vec<Step> {
    let mut steps = disk_screen((165, 80), "DISK Save Project");
    steps.extend([
        Step::SaveTarget,
        wait(Until::Drawn("SAVE PROJECT"), SCREEN_MS, "the SAVE PROJECT confirmation"),
        Step::TouchText("EXECUTE"),
        wait(
            Until::Every(
                50,
                Box::new(|ctx, _, s| {
                    // A save onto a project ends with "Completed!"; a new project with the browser
                    // showing it as current.
                    s.drawn_since(ctx.mark, "Completed!")
                        || (s.dialog_title().is_none()
                            && s.find("Current:").is_some_and(|t| t.text.to_ascii_lowercase().contains(&format!("{}.prj", project_stem(&ctx.target)))))
                }),
            ),
            PROJECT_MS,
            "the end of Save Project",
        ),
        Step::Wait { until: Until::Title("DISK Save Project"), ms: SCREEN_MS, what: String::new(), soft: true },
    ]);
    steps.extend(leave_disk());
    steps
}

/// Whether the temporary patch has edits not yet written into a slot: byte 0 of the edit buffer,
/// which the OS sets on an edit and clears on PATCH Write.
fn edits_unwritten(m: &Machine) -> bool {
    synth_state::edit_buffer(&m.board.xt_ram).is_some_and(|body| body[0] != 0)
}

/// Whether the PATCH Write screen shows its Destination and Execute.
fn patch_write_screen(screen: &ScreenText) -> bool {
    screen.shows("Destination") && screen.shows("Execute")
}

/// The OS's own WRITE of the current patch's unwritten edits into its slot (every patch number is
/// a user slot): from PATCH PLAY, MENU → PATCH Write → Execute onto the patch's own slot, which
/// writes the slot and its `.P00` on the disk and shows no dialog. Records the slot in
/// `ctx.written`. No steps when the patch has no unwritten edits.
fn write_edits() -> Step {
    then(|ctx, m, _| {
        if !edits_unwritten(m) {
            return Ok(Vec::new());
        }
        let slot = synth_state::SynthState::read_from_machine(m).ok_or(DiskError::NotVSynth)?.patch_num;
        let destination = format!("{:03}:", slot + 1);
        ctx.written = Some(slot);
        Ok(vec![
            // MODE → PLAY draws the PATCH PLAY screen, so its texts are known.
            Step::ModeMenu(0),
            Step::Touch(75, 50),
            wait(Until::Title("PATCH PLAY"), SCREEN_MS, "the PATCH PLAY screen"),
            // MENU, top right.
            Step::Touch(300, 8),
            wait(Until::Drawn("PATCH Write"), SCREEN_MS, "PATCH Write in the MENU"),
            Step::TouchText("PATCH Write"),
            wait(Until::Every(10, Box::new(|_, _, s| patch_write_screen(s))), SCREEN_MS, "the PATCH Write screen"),
            // The destination is the patch's own slot (its row under Destination).
            then(move |_, _, s| {
                let own = s.items().iter().any(|t| (140..160).contains(&t.y) && t.text.trim_start().starts_with(&destination));
                if own { Ok(Vec::new()) } else { Err(DiskError::Screen(format!("patch {destination} as the PATCH Write destination"))) }
            }),
            Step::TouchText("Execute"),
            wait(
                Until::Every(
                    50,
                    Box::new(move |_, m, s| {
                        let xt = &m.board.xt_ram;
                        s.title().is_some_and(|t| t.contains("PATCH PLAY"))
                            && s.dialog_title().is_none()
                            && !edits_unwritten(m)
                            && synth_state::edit_buffer(xt).is_some_and(|e| synth_state::user_slot(xt, usize::from(slot)) == Some(e))
                    }),
                ),
                WRITE_MS,
                "the end of PATCH Write",
            ),
        ])
    })
}

// ---------------------------------------------------------------------------------------------
// Rebuilding the user's work
// ---------------------------------------------------------------------------------------------

/// How long the OS gets to take a Program Change before the selected patch is checked (as long as
/// the `.p00` loads and the flow tests wait).
const SELECT_MS: u64 = 400;

/// [`FlowRequest::RestoreWork`] under way.
struct Restoring {
    /// The copy, its samples' files handed to the import.
    copy: Box<WorkCopy>,
    layout: PatchLayout,
    /// The saved number and file name of each sample sent to the import, in file order.
    sent: Vec<(u16, String)>,
    /// Saved number → the number and the name the OS gave the sample.
    map: BTreeMap<u16, (u16, String)>,
    report: WorkRestore,
}

/// The steps of [`FlowRequest::RestoreWork`]. Checks the OS and the copy before anything changes,
/// sets aside the samples that cannot be imported (an unreadable file, no room left in sample
/// memory), and imports the others in ascending saved number. An import that fails does not stop
/// the flow: the samples the OS took are kept, the others reported, and the patches written.
fn restore_work(copy: Box<WorkCopy>) -> Vec<Step> {
    vec![then(move |ctx, m, _| {
        let layout = restore_layout(m, &copy)?;
        let xt = &m.board.xt_ram;
        let mut copy = copy;
        let mut samples = std::mem::take(&mut copy.samples);
        samples.sort_by_key(|s| s.number);
        let mut report = WorkRestore {
            patches: 0,
            samples: 0,
            remapped: 0,
            failed: Vec::new(),
            saved: false,
            save_error: None,
            restored: Vec::new(),
        };
        let mut room = synth_state::sample_memory_free(xt).unwrap_or(disk::SAMPLE_MEMORY_BYTES);
        let (mut files, mut sent) = (Vec::new(), Vec::new());
        for s in samples {
            // What the import's staging converts and counts, so a file it would refuse stops only itself.
            let ram = wavefile::to_os_wav(&s.bytes).map(|wav| wavefile::os_sample_bytes(&wav).unwrap_or(wav.len() as u64));
            match ram {
                Err(e) => report.failed.push((s.file_name, e.to_string())),
                Ok(bytes) if bytes + SAMPLE_OVERHEAD_BYTES > room => {
                    report.failed.push((s.file_name, "there is no room left for it in sample memory".into()));
                }
                Ok(bytes) => {
                    room -= bytes + SAMPLE_OVERHEAD_BYTES;
                    files.push(AudioFile { name: restore_file_name(&s), bytes: s.bytes });
                    sent.push((s.number, s.file_name));
                }
            }
        }
        ctx.restore = Some(Box::new(Restoring { copy, layout, sent, map: BTreeMap::new(), report }));
        if files.is_empty() {
            return Ok(restore_patches());
        }
        ctx.recover = Some(Box::new(|ctx, m, error| {
            imports_failed(ctx, m, &error);
            restore_patches()
        }));
        let mut steps = import(files);
        steps.push(then(|ctx, _, _| {
            ctx.recover = None;
            let r = ctx.restore.as_mut().ok_or(DiskError::Internal)?;
            for ((saved, _), wave) in r.sent.iter().zip(&ctx.imported) {
                r.map.insert(*saved, (wave.number, wave.name.clone()));
            }
            r.report.samples = ctx.imported.len();
            Ok(restore_patches())
        }));
        Ok(steps)
    })]
}

/// The checks both rebuilds make before anything changes: the V-Synth OS runs, its patches keep to
/// a layout the plugin knows, and every slot the copy holds (and its selected patch) is a user
/// slot.
fn restore_layout(m: &Machine, copy: &WorkCopy) -> Result<PatchLayout, DiskError> {
    vsynth_running(m)?;
    let xt = &m.board.xt_ram;
    let layout = PatchLayout::from_xt_ram(xt).ok_or(DiskError::NotVSynth)?;
    if let Some(bad) = std::iter::once(copy.current_patch)
        .chain(copy.slots.iter().map(|(slot, _)| *slot))
        .find(|&n| synth_state::user_slot(xt, usize::from(n)).is_none())
    {
        return Err(DiskError::BadSlot(bad));
    }
    Ok(layout)
}

/// The copy of a preset as it is put back, and the samples' moves as [`Restoring::map`] holds
/// them. A preset never saves the project and never takes samples: its copy is kept without the
/// save and without samples, and each move is `saved → (new, _)`, the name not used.
fn prepare_preset(
    mut copy: WorkCopy,
    moved: BTreeMap<u16, u16>,
) -> (WorkCopy, BTreeMap<u16, (u16, String)>) {
    copy.project_saved = false;
    copy.samples.clear();
    let map = moved.into_iter().map(|(saved, new)| (saved, (new, String::new()))).collect();
    (copy, map)
}

/// The steps of [`FlowRequest::RestorePreset`]: the checks of [`restore_work`], the boot bodies
/// written as they are, then the preset's patches put back as [`restore_patches`] does, with no
/// import and no Save Project. Only the preset's own bodies are remapped.
fn restore_preset(copy: Box<WorkCopy>, moved: BTreeMap<u16, u16>, boot: Vec<(u16, [u8; BODY_LEN])>) -> Vec<Step> {
    vec![then(move |ctx, m, _| {
        let layout = restore_layout(m, &copy)?;
        for (slot, body) in &boot {
            if !synth_state::write_user_slot(&mut m.board.xt_ram, usize::from(*slot), body) {
                return Err(DiskError::BadSlot(*slot));
            }
        }
        let (copy, map) = prepare_preset(*copy, moved);
        let report = WorkRestore {
            patches: 0,
            samples: 0,
            remapped: 0,
            failed: Vec::new(),
            saved: false,
            save_error: None,
            restored: Vec::new(),
        };
        let copy = Box::new(copy);
        ctx.restore = Some(Box::new(Restoring { copy, layout, sent: Vec::new(), map, report }));
        Ok(restore_patches())
    })]
}

/// The name a copy's sample is staged under, so that the import gives it its saved OS name. The
/// import names a sample after its file, less a leading three-digit number, so the name goes
/// after the saved number, as Save Project names its files (`808 Kick` alone would come back as
/// `Kick`). With no OS name, the file's own name.
fn restore_file_name(s: &SampleFile) -> String {
    if s.os_name.trim().is_empty() {
        return s.file_name.clone();
    }
    let number = if (1..=disk::LAST_WAVE).contains(&s.number) { s.number } else { disk::FIRST_USER_WAVE };
    format!("{number:03} {}.wav", s.os_name)
}

/// The import of [`FlowRequest::RestoreWork`] stopped with `error` (the runner has backed out and
/// removed the staged files): keep the samples the OS took, report the others with the error.
fn imports_failed(ctx: &mut Ctx, m: &Machine, error: &DiskError) {
    let after = synth_state::user_samples(&m.board.sdram);
    let taken: Vec<Option<(u16, String)>> = pair_imports(ctx, &after).into_iter().map(|s| s.map(|s| (s.number, s.name.clone()))).collect();
    let Some(r) = ctx.restore.as_mut() else { return };
    let reason = error.to_string();
    for (i, (saved, file)) in r.sent.iter().enumerate() {
        match taken.get(i).cloned().flatten() {
            Some(back) => {
                r.map.insert(*saved, back);
                r.report.samples += 1;
            }
            None => r.report.failed.push((file.clone(), reason.clone())),
        }
    }
}

/// Point the copy's slots and edit buffer at the samples' new numbers where they moved, write the
/// slots, select the saved patch and put its edit buffer back.
///
/// The OS plays the edit buffer as it loads it from a slot: bytes written straight into the edit
/// buffer change what it holds but not what it plays (seen on the real OS 2.02). So an edit buffer
/// that differs from its slot goes through the slot: written into it, the patch selected (the OS
/// loads and plays it, and clears the edited mark), then the slot's own body written back. Only the
/// mark, a flag the OS reads, is then written into the edit buffer directly; the OS keeps it.
fn restore_patches() -> Vec<Step> {
    vec![then(|ctx, m, _| {
        let r = ctx.restore.as_mut().ok_or(DiskError::Internal)?;
        let moved: BTreeMap<u16, u16> =
            r.map.iter().filter(|&(saved, (new, _))| saved != new).map(|(saved, (new, _))| (*saved, *new)).collect();
        if !moved.is_empty() {
            for (_, body) in &mut r.copy.slots {
                r.report.remapped += r.layout.remap_waves(body, &moved);
            }
            r.report.remapped += r.layout.remap_waves(&mut r.copy.edit_buffer, &moved);
        }
        let xt = &mut m.board.xt_ram;
        for (slot, body) in &r.copy.slots {
            if !synth_state::write_user_slot(xt, usize::from(*slot), body) {
                return Err(DiskError::BadSlot(*slot));
            }
        }
        r.report.patches = r.copy.slots.len();
        Ok(edit_back(r.copy.current_patch, &r.copy.edit_buffer, restore_save))
    })]
}

/// Select `patch` and put its edit buffer back as `edit` (through the slot when it differs from the
/// slot's body, see [`restore_patches`]), then go on with `next`. Fails when the edit buffer is not
/// `edit` afterwards.
fn edit_back(patch: u16, edit: &[u8; BODY_LEN], next: fn() -> Vec<Step>) -> Vec<Step> {
    let edit = *edit;
    vec![then(move |ctx, m, _| {
        let xt = &mut m.board.xt_ram;
        let stored = synth_state::user_slot(xt, usize::from(patch)).ok_or(DiskError::BadSlot(patch))?;
        let through_slot = edit[1..] != stored[1..];
        if through_slot && !synth_state::write_user_slot(xt, usize::from(patch), &edit) {
            return Err(DiskError::BadSlot(patch));
        }
        // Should the OS not take the patch, the slot gets its own body back before the flow stops.
        if through_slot {
            ctx.recover = Some(Box::new(move |_, _, error| {
                vec![then(move |_, m, _| {
                    let _ = synth_state::write_user_slot(&mut m.board.xt_ram, usize::from(patch), &stored);
                    Err(error)
                })]
            }));
        }
        // Straight into MIDI IN, as the worker sends a Program Change when nothing waits before it:
        // the selection has to be done before the edit buffer's mark is put back.
        m.board.soc.serial_rx_push(1, &synth_state::midi_select_patch(patch));
        Ok(vec![
            Step::Sleep(SELECT_MS),
            wait(
                Until::Every(
                    10,
                    Box::new(move |_, m, _| {
                        let xt = &m.board.xt_ram;
                        synth_state::current_patch(xt) == Some(patch)
                            && synth_state::edit_buffer(xt)
                                .zip(synth_state::user_slot(xt, usize::from(patch)))
                                .is_some_and(|(e, s)| e[1..] == s[1..])
                    }),
                ),
                SCREEN_MS,
                format!("patch {:03} selected", patch + 1),
            ),
            then(move |ctx, m, _| {
                ctx.recover = None;
                let xt = &mut m.board.xt_ram;
                if through_slot && !synth_state::write_user_slot(xt, usize::from(patch), &stored) {
                    return Err(DiskError::BadSlot(patch));
                }
                if !synth_state::write_edit_mark(xt, edit[0]) || synth_state::edit_buffer(xt) != Some(edit) {
                    return Err(DiskError::Screen(format!("the edit buffer of patch {:03} put back", patch + 1)));
                }
                Ok(next())
            }),
        ])
    })]
}

/// Save Project when the copy says the work was saved and every sample came back; a save that
/// fails leaves the work unsaved in memory, as an unsaved copy would, and its reason goes in the
/// reply. Either way the edit buffer is checked afterwards ([`edit_after_save`]).
fn restore_save() -> Vec<Step> {
    vec![then(|ctx, _, _| {
        let r = ctx.restore.as_ref().ok_or(DiskError::Internal)?;
        if !r.copy.project_saved || !r.report.failed.is_empty() {
            return Ok(vec![restore_reply()]);
        }
        ctx.recover = Some(Box::new(|ctx, _, error| {
            if let Some(r) = ctx.restore.as_mut() {
                r.report.save_error = Some(error.to_string());
            }
            vec![edit_after_save()]
        }));
        let mut steps = save_room();
        steps.extend(save_screens());
        steps.push(then(|ctx, _, _| {
            ctx.recover = None;
            ctx.restore.as_mut().ok_or(DiskError::Internal)?.report.saved = true;
            Ok(vec![edit_after_save()])
        }));
        Ok(steps)
    })]
}

/// After Save Project (done or failed): the OS's DISK screens must not have changed the edit
/// buffer. Only its mark changed: the mark is written back. Its body changed: it is put back
/// through the slot again, and the flow fails if even that does not hold (it never reports a
/// rebuild whose edit is lost).
fn edit_after_save() -> Step {
    then(|ctx, m, _| {
        let r = ctx.restore.as_ref().ok_or(DiskError::Internal)?;
        let (patch, edit) = (r.copy.current_patch, r.copy.edit_buffer);
        let xt = &mut m.board.xt_ram;
        let now = synth_state::edit_buffer(xt).ok_or(DiskError::Internal)?;
        if now[1..] == edit[1..] {
            let _ = synth_state::write_edit_mark(xt, edit[0]);
            return Ok(vec![restore_reply()]);
        }
        Ok(edit_back(patch, &edit, || vec![restore_reply()]))
    })
}

/// The reply of [`FlowRequest::RestoreWork`].
fn restore_reply() -> Step {
    then(|ctx, _, _| {
        let mut r = ctx.restore.take().ok_or(DiskError::Internal)?;
        // A preset moves samples the OS already holds: only samples sent to an import came back.
        let sent: Vec<u16> = r.sent.iter().map(|(saved, _)| *saved).collect();
        r.report.restored = r
            .map
            .into_iter()
            .filter(|(saved, _)| sent.contains(saved))
            .map(|(saved, (number, name))| RestoredSample { saved, number, name })
            .collect();
        ctx.reply = Some(FlowReply::WorkRestored(r.report));
        Ok(Vec::new())
    })
}

// ---------------------------------------------------------------------------------------------
// A card's saved work
// ---------------------------------------------------------------------------------------------

/// [`FlowRequest::RestoreCard`] under way.
struct CardRestoring {
    work: Box<CardWork>,
    report: CardRestore,
}

/// How long the card's disks get to go quiet before the restore: the card OS reads its disk at start
/// and after a card switch.
const CARD_QUIET_MS: u64 = 30_000;

/// The steps of [`FlowRequest::RestoreCard`]. Checks the record against the card before anything
/// changes, so a refusal leaves the card as it was.
fn restore_card(work: Box<CardWork>) -> Vec<Step> {
    vec![then(move |ctx, m, _| {
        let model = work.model;
        if ctx.card != Some(model) {
            return Err(DiskError::NotThisCard);
        }
        check_card_work(m, &work)?;
        ctx.card_restore = Some(Box::new(CardRestoring { work, report: CardRestore { entries: 0, selected: false, edit_buffer: false } }));
        let deadline = after(m, CARD_QUIET_MS);
        Ok(vec![card_quiet(deadline, None), write_card_entries()])
    })]
}

/// Whether `work` fits the tables of the card `m` runs: every entry in the table and of the entry
/// length, the edit buffer of the image length, the selection a memory set and patch the VC-1 has.
fn check_card_work(m: &Machine, work: &CardWork) -> Result<(), DiskError> {
    let (model, xt) = (work.model, &m.board.xt_ram);
    let entry_len = card_tables::entry_len(model);
    for (index, body) in &work.entries {
        if body.len() != entry_len || card_tables::entry(xt, model, usize::from(*index)).is_none() {
            return Err(DiskError::BadCardRecord("table entry"));
        }
    }
    if model == Model::Vc2 && work.selected.is_some() {
        return Err(DiskError::BadCardRecord("selection (the VC-2 cannot select from MIDI)"));
    }
    if work.edit_buffer.as_ref().is_some_and(|b| b.len() != model.image_len()) {
        return Err(DiskError::BadCardRecord("edit buffer"));
    }
    if work.selected.is_some_and(|s| usize::from(s.patch) >= card_sysex::CARD_PATCHES || usize::from(s.set) * card_sysex::CARD_PATCHES >= card_tables::entries(model)) {
        return Err(DiskError::BadCardRecord("selection"));
    }
    Ok(())
}

/// Wait until the internal disk and the card have been idle for [`disk::QUIET_MS`], as the worker's
/// card reads do (see [`disk::QuietGate`]), at most until `deadline`. The worker's own gate is used
/// when the runner has it ([`FlowRunner::note_disk_gate`]), so the idle time before the restore
/// counts; otherwise the gate the step carries, or a new one. Either way the gate looks at the
/// disks now, so nothing is written while the OS is writing.
fn card_quiet(deadline: u64, gate: Option<disk::QuietGate>) -> Step {
    then(move |ctx, m, _| {
        let mut gate = ctx.disk_gate.or(gate).unwrap_or_else(|| disk::QuietGate::new(m));
        gate.observe(m);
        if gate.is_quiet(m) && (m.card().is_none() || gate.is_quiet_on(m, Backing::Card)) {
            return Ok(Vec::new());
        }
        if m.cycles >= deadline {
            return Err(DiskError::Busy);
        }
        Ok(vec![Step::Sleep(SETTLE_POLL_MS), card_quiet(deadline, Some(gate))])
    })
}

/// Write every entry of the record into the card's table in one step, between two chunks, then
/// select the saved patch.
fn write_card_entries() -> Step {
    then(|ctx, m, _| {
        ctx.card_written = true;
        let r = ctx.card_restore.as_mut().ok_or(DiskError::Internal)?;
        let model = r.work.model;
        for (index, body) in &r.work.entries {
            if !card_tables::write_entry(&mut m.board.xt_ram, model, usize::from(*index), body) {
                return Err(DiskError::Internal);
            }
        }
        r.report.entries = r.work.entries.len();
        // The card gets the program change even when it already has that patch selected: the entry
        // was rewritten, and only a program change loads it into the edit buffer. The VC-2's
        // selection is at no fixed place and its entries 64 to 127 cannot be selected, so it gets none.
        let Some(sel) = r.work.selected.filter(|_| model == Model::Vc1) else { return Ok(vec![card_edit_buffer()]) };
        // `CC 32` is the memory set; a `CC 0` would make the card ignore the program change.
        m.board.soc.serial_rx_push(1, &[0xB0, 0x20, sel.set, 0xC0, sel.patch]);
        Ok(vec![
            Step::Sleep(SELECT_MS),
            // Soft: a card that does not load the patch is reported below, in the card's own words.
            Step::Wait {
                until: Until::Every(10, Box::new(move |_, m, _| selection_loaded(&m.board.xt_ram, sel))),
                ms: SCREEN_MS,
                what: String::new(),
                soft: true,
            },
            then(|ctx, m, _| {
                let r = ctx.card_restore.as_mut().ok_or(DiskError::Internal)?;
                let sel = r.work.selected.ok_or(DiskError::Internal)?;
                if !selection_loaded(&m.board.xt_ram, sel) {
                    return Err(DiskError::CardNotLoaded);
                }
                r.report.selected = true;
                Ok(vec![card_edit_buffer()])
            }),
        ])
    })
}

/// Whether the VC-1 has `sel` selected and its edit buffer is that patch's table entry.
fn selection_loaded(xt: &[u8], sel: card_tables::Selected) -> bool {
    let index = usize::from(sel.set) * card_sysex::CARD_PATCHES + usize::from(sel.patch);
    card_tables::selected(xt, Model::Vc1) == Some(sel)
        && card_tables::edit_buffer_sysex(xt, Model::Vc1).as_deref() == card_tables::entry(xt, Model::Vc1, index)
}

/// Send the saved edit buffer, one `DT1` per block of the card's temporary area, each after the
/// previous one has been on the wire and the gap has passed. The VC-1's is left alone when it
/// already holds the saved one, which is the case when the selected entry was saved with it.
fn card_edit_buffer() -> Step {
    then(|ctx, m, _| {
        let r = ctx.card_restore.as_ref().ok_or(DiskError::Internal)?;
        let model = r.work.model;
        let Some(saved) = r.work.edit_buffer.clone() else { return Ok(vec![card_restored_reply()]) };
        if card_tables::edit_buffer_sysex(&m.board.xt_ram, model).as_deref() == Some(&saved[..]) {
            return Ok(vec![card_restored_reply()]);
        }
        let outbox = SysexOutbox::default();
        let mut steps = Vec::new();
        for block in model.blocks() {
            let message = card_sysex::dt1(model, model.address_of(block.offset), &saved[block.offset..block.offset + block.len]);
            let wire_ms = outbox.message_cycles(message.len()).div_ceil(CYCLES_PER_MS);
            steps.push(then(move |_, m, _| {
                m.board.soc.serial_rx_push(1, &message);
                Ok(Vec::new())
            }));
            steps.push(Step::Sleep(wire_ms));
        }
        steps.push(card_restored_reply());
        Ok(steps)
    })
}

/// The reply of [`FlowRequest::RestoreCard`]. The VC-1's edit buffer is read back from RAM; the
/// VC-2 keeps none at a fixed place, so there it is whether the record had one to send.
fn card_restored_reply() -> Step {
    then(|ctx, m, _| {
        let mut r = ctx.card_restore.take().ok_or(DiskError::Internal)?;
        let model = r.work.model;
        r.report.edit_buffer = match (&r.work.edit_buffer, model) {
            (None, _) => false,
            (Some(saved), Model::Vc1) => card_tables::edit_buffer_sysex(&m.board.xt_ram, model).as_deref() == Some(&saved[..]),
            (Some(_), Model::Vc2) => true,
        };
        ctx.reply = Some(FlowReply::CardRestored(r.report));
        Ok(Vec::new())
    })
}

// ---------------------------------------------------------------------------------------------
// A restored state on a DISK screen
// ---------------------------------------------------------------------------------------------

/// How long [`peek_restored`] watches the disks: longer than the gaps between two accesses inside
/// one of the OS's disk operations, which stay under half of [`disk::QUIET_MS`].
const PEEK_WATCH_MS: u64 = 1_500;
/// How long [`peek_restored`] waits for the OS to draw a title after EXIT: a DISK screen redraws
/// within a few hundred ms (from anywhere else nothing need be drawn, so the wait runs out).
const PEEK_EXIT_MS: u64 = 1_500;
/// The step [`peek_restored`] runs the machine in, between two looks.
const PEEK_STEP_MS: u64 = 10;
/// How often the way back from a disk operation looks again whether it has ended.
const SETTLE_POLL_MS: u64 = 100;

/// Where the OS of a machine restored from a saved state is, as far as its sound goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Restored {
    /// Not on a DISK screen: PATCH PLAY, an edit page, a menu. Left as it is: the user may have
    /// saved there on purpose.
    Elsewhere,
    /// Idle on one of the OS's DISK screens (a file browser, or a dialog over one), where the OS
    /// keeps its sound off.
    OnDisk,
    /// In the middle of a disk operation (Load Project's "Processing..."): the OS reads or writes a
    /// disk. It is let finish, and then left if it ended on a DISK screen.
    DiskBusy,
}

/// Tell where the OS of `copy`, a second machine restored from the same saved state as the one the
/// worker runs, is. The restored machine itself is not touched; `copy` is changed and is to be
/// dropped afterwards.
///
/// The screen reader only knows what the OS draws after it is attached, and an idle OS draws
/// nothing new, so the screen cannot just be read. Instead the copy's disks are watched for
/// [`PEEK_WATCH_MS`] (an operation under way touches them), and then EXIT is pressed on it: from a
/// DISK screen the OS goes back up to the DISK UTILITY MENU, or closes the dialog over the DISK
/// screen, and draws its title; from anywhere else it shows a screen of another name. The DISK
/// UTILITY MENU itself counts as elsewhere: its EXIT leads to PATCH PLAY, as an edit page's does,
/// and the OS plays there.
///
/// Returns [`Restored::Elsewhere`] at once once `cancel` is set (the engine stops).
pub fn peek_restored(copy: &mut Machine, cancel: &AtomicBool) -> Restored {
    let activity = disk::volume_activity(copy);
    if !run_peek(copy, PEEK_WATCH_MS, cancel, |_| false) {
        return Restored::Elsewhere;
    }
    let nand_busy = copy.board.nand.as_ref().is_some_and(|n| !n.is_idle());
    if nand_busy || disk::volume_activity(copy) != activity {
        return Restored::DiskBusy;
    }
    let mut screen = ScreenText::new();
    screen.attach(copy);
    copy.tap_switch(Switch::Exit);
    let _ = run_peek(copy, PEEK_EXIT_MS, cancel, |m| {
        screen.update(m);
        screen.title().is_some()
    });
    let on_disk = !cancel.load(Ordering::Relaxed) && screen.title().is_some_and(|t| t.starts_with("DISK"));
    screen.detach(copy);
    if on_disk { Restored::OnDisk } else { Restored::Elsewhere }
}

/// Run `m` for up to `ms`, in [`PEEK_STEP_MS`] steps, until `done` says so. Returns `false` if
/// `cancel` was set or the machine stopped advancing, either of which ends it early.
fn run_peek(m: &mut Machine, ms: u64, cancel: &AtomicBool, mut done: impl FnMut(&mut Machine) -> bool) -> bool {
    let end = after(m, ms);
    while m.cycles < end {
        if cancel.load(Ordering::Relaxed) {
            return false;
        }
        let before = m.cycles;
        m.run_cycles(after(m, PEEK_STEP_MS).min(end));
        if m.cycles == before {
            return false;
        }
        if done(m) {
            break;
        }
    }
    true
}

/// The way back to PATCH PLAY for a restored OS that `restored` says is on a DISK screen.
fn leave_restored(restored: Restored) -> Vec<Step> {
    match restored {
        Restored::Elsewhere => Vec::new(),
        // The title is not known yet: Home presses EXIT, and the OS draws where that leads.
        Restored::OnDisk => vec![Step::Home(0)],
        Restored::DiskBusy => vec![settle_then_leave(None, None)],
    }
}

/// Wait (at most [`PROJECT_MS`]) until the disk operation the OS was restored in has ended (the
/// disks quiet, as [`DiskWorker`] waits for them) and the OS has drawn the screen it ended on; then
/// go back to PATCH PLAY if that is a DISK screen. Never fails: a wait that runs out leaves the OS
/// as it is.
fn settle_then_leave(deadline: Option<u64>, gate: Option<disk::QuietGate>) -> Step {
    then(move |_, m, s| {
        let deadline = deadline.unwrap_or_else(|| after(m, PROJECT_MS));
        let mut gate = gate.unwrap_or_else(|| disk::QuietGate::new(m));
        gate.observe(m);
        let quiet = gate.is_quiet(m) && (m.card().is_none() || gate.is_quiet_on(m, Backing::Card));
        if quiet && let Some(title) = s.title() {
            return Ok(if title.starts_with("DISK") { vec![Step::Home(0)] } else { Vec::new() });
        }
        if m.cycles >= deadline {
            return Ok(Vec::new());
        }
        Ok(vec![Step::Sleep(SETTLE_POLL_MS), settle_then_leave(Some(deadline), Some(gate))])
    })
}

/// The steps of `request`.
#[allow(clippy::too_many_lines, reason = "one arm per request, each a short recipe")]
fn steps(request: FlowRequest) -> Vec<Step> {
    match request {
        FlowRequest::ImportSamples(files) => {
            if files.is_empty() {
                return vec![then(|ctx, _, _| {
                    ctx.reply = Some(FlowReply::Imported(Vec::new()));
                    Ok(Vec::new())
                })];
            }
            let mut steps = import(files);
            steps.push(then(|ctx, _, _| {
                ctx.reply = Some(FlowReply::Imported(std::mem::take(&mut ctx.imported)));
                Ok(Vec::new())
            }));
            steps
        }
        FlowRequest::LoadPreset { files, slot } => vec![then(move |ctx, m, _| {
            vsynth_running(m)?;
            if usize::from(slot) >= 512 {
                return Err(DiskError::BadSlot(slot));
            }
            let layout = PatchLayout::from_xt_ram(&m.board.xt_ram).ok_or(DiskError::NotVSynth)?;
            let (body, waves) = disk::preset_parts(&layout, &files)?;
            ctx.preset = Some((body, waves.iter().map(|w| w.0).collect()));
            let mut steps = if waves.is_empty() { Vec::new() } else { import(waves.into_iter().map(|w| w.1).collect()) };
            steps.push(then(move |ctx, m, _| {
                let (mut body, from) = ctx.preset.take().ok_or(DiskError::Internal)?;
                let mut map = std::collections::BTreeMap::new();
                for (w, f) in ctx.imported.iter_mut().zip(&from) {
                    w.from = Some(*f);
                    map.insert(*f, w.number);
                }
                let remapped = layout.remap_waves(&mut body, &map);
                if !synth_state::write_user_slot(&mut m.board.xt_ram, usize::from(slot), &body) {
                    return Err(DiskError::BadSlot(slot));
                }
                ctx.select = Some(slot);
                ctx.reply = Some(FlowReply::PresetLoaded { slot, waves: std::mem::take(&mut ctx.imported), remapped });
                Ok(Vec::new())
            }));
            Ok(steps)
        })],
        FlowRequest::LoadProject { files, discard_unsaved } => {
            let mut steps = vec![
                then(move |_, m, _| {
                    vsynth_running(m)?;
                    let unsaved: Vec<u16> =
                        synth_state::user_samples(&m.board.sdram).iter().filter(|s| s.edited).map(|s| s.number).collect();
                    if !unsaved.is_empty() && !discard_unsaved {
                        return Err(DiskError::UnsavedWaves(unsaved));
                    }
                    // No files: load the project as it is on its device.
                    if files.is_empty() {
                        return Ok(vec![then(|ctx, _, _| {
                            ctx.staged_project = Some(StagedProject::default());
                            Ok(Vec::new())
                        })]);
                    }
                    Ok(vec![
                        Step::Disk { request: DiskRequest::StageProject(files), keep_error: false },
                        then(|ctx, _, _| {
                            let Some(Ok(DiskReply::ProjectStaged(mut staged))) = ctx.disk.take() else { return Err(DiskError::Internal) };
                            ctx.unstage = Some(std::mem::take(&mut staged.undo));
                            ctx.staged_project = Some(staged);
                            Ok(Vec::new())
                        }),
                    ])
                }),
                Step::ModeMenu(0),
                Step::Touch(75, 115),
                wait(Until::Title("DISK UTILITY MENU"), SCREEN_MS, "the DISK menu"),
                Step::Touch(75, 80),
                // With unsaved samples the OS first warns that they will be lost.
                wait(
                    Until::Every(10, Box::new(|_, _, s| s.dialog_title().is_some() || s.title().is_some_and(|t| t.contains("DISK Load Project")))),
                    BROWSER_MS,
                    "the DISK Load Project screen",
                ),
                then(|_, _, s| {
                    Ok(if s.dialog_title().is_some() {
                        vec![button(s, "ACCEPT", (162, 204)), wait(Until::Title("DISK Load Project"), BROWSER_MS, "the DISK Load Project screen")]
                    } else {
                        Vec::new()
                    })
                }),
                Step::PickProject(0),
                Step::Touch(300, 224),
                wait(Until::Drawn("LOAD PROJECT"), SCREEN_MS, "the LOAD PROJECT confirmation"),
                Step::TouchText("EXECUTE"),
                // The OS reads the project from now on: the staged files are what it loads.
                then(|ctx, _, _| {
                    ctx.unstage = None;
                    Ok(Vec::new())
                }),
                wait(Until::Drawn("Completed!"), PROJECT_MS, "the end of Load Project"),
                Step::Sleep(1_000),
                Step::Home(0),
            ];
            steps.push(then(|ctx, m, _| {
                let staged = ctx.staged_project.take().ok_or(DiskError::Internal)?;
                let held: BTreeSet<u16> = synth_state::user_samples(&m.board.sdram).iter().map(|s| s.number).collect();
                let (loaded_waves, missing_waves) = staged.waves.iter().map(|w| w.number).partition(|n| held.contains(n));
                ctx.reply = Some(FlowReply::ProjectLoaded(ProjectLoad { staged, loaded_waves, missing_waves }));
                Ok(Vec::new())
            }));
            steps
        }
        FlowRequest::SaveProject => {
            // The room check comes before the write, so a save refused for room changes nothing.
            let mut steps = vec![then(|_, m, _| vsynth_running(m).map(|()| Vec::new()))];
            steps.extend(save_room());
            steps.push(write_edits());
            steps.extend(save_screens());
            steps.push(then(|ctx, _, _| {
                ctx.reply = Some(FlowReply::Saved { written: ctx.written });
                Ok(Vec::new())
            }));
            steps
        }
        FlowRequest::ExportPatch { source, name, save_first } => export(DiskRequest::ExportPatch { source, name }, save_first),
        FlowRequest::ExportPatchFile { source } => vec![then(move |ctx, m, _| {
            vsynth_running(m)?;
            let xt = &m.board.xt_ram;
            let layout = PatchLayout::from_xt_ram(xt).ok_or(DiskError::NotVSynth)?;
            let body = match source {
                PatchSource::EditBuffer => synth_state::edit_buffer(xt),
                PatchSource::Slot(n) => Some(synth_state::user_slot(xt, usize::from(n)).ok_or(DiskError::BadSlot(n))?),
            }
            .ok_or(DiskError::Internal)?;
            let waves = layout.used_waves(&body).into_iter().collect();
            ctx.reply = Some(FlowReply::PatchFile { bytes: crate::p00::slot_to_file(&body), waves });
            Ok(Vec::new())
        })],
        FlowRequest::ExportProject { save_first } => {
            let mut steps = vec![then(|_, m, _| vsynth_running(m).map(|()| Vec::new())), write_edits()];
            steps.extend(export(DiskRequest::ExportProject, save_first));
            steps
        }
        FlowRequest::RestoreWork(copy) => restore_work(copy),
        FlowRequest::RestorePreset { copy, moved, boot } => restore_preset(copy, moved, boot),
        FlowRequest::RestoreCard(work) => restore_card(work),
    }
}

/// Export; on a refusal for unsaved samples, with `save_first`, save the project and export again.
fn export(request: DiskRequest, save_first: bool) -> Vec<Step> {
    vec![
        Step::Disk { request: request.clone(), keep_error: true },
        then(move |ctx, _, _| match ctx.disk.take() {
            Some(Ok(DiskReply::Exported(export))) => {
                ctx.reply = Some(FlowReply::Exported { export, saved_first: ctx.saved_first, written: ctx.written });
                Ok(Vec::new())
            }
            Some(Err(DiskError::UnsavedWaves(_))) if save_first && !ctx.saved_first => {
                ctx.saved_first = true;
                let mut steps = save_project();
                steps.extend(export(request, true));
                Ok(steps)
            }
            Some(Err(e)) => Err(e),
            _ => Err(DiskError::Internal),
        }),
    ]
}

// ---------------------------------------------------------------------------------------------
// The runner
// ---------------------------------------------------------------------------------------------

/// A flow being run.
struct Run {
    steps: VecDeque<Step>,
    active: Active,
    ctx: Ctx,
    /// The error that stopped the flow; the steps left are then the way back.
    failure: Option<DiskError>,
    ignored: u32,
    /// Switches the user released while the flow ran, released again at its end.
    released: Vec<Switch>,
    /// The runner's own flow ([`Job::LeaveRestored`]): nobody waits for its result.
    internal: bool,
    /// [`FlowRequest::RestoreCard`]: no screen to read, and so no way back to PATCH PLAY to take.
    card_flow: bool,
}

/// What the runner was asked to run.
enum Job {
    /// A caller's flow; its result goes back to the caller.
    Request(FlowRequest),
    /// The way back to PATCH PLAY for a restored state saved on a DISK screen.
    LeaveRestored(Restored),
}

/// Runs [`FlowRequest`]s against a machine, one at a time, between chunks (see the module docs).
pub struct FlowRunner {
    /// Flows and their projects; `None` is the project the OS has current when the flow starts.
    queue: VecDeque<(Option<DiskTarget>, Job)>,
    run: Option<Run>,
    /// The flows' own disk worker: a request of the plugin's waits while a flow runs.
    disk: DiskWorker,
    screen: ScreenText,
    /// Finished steps with their emulated end times, when tracing.
    trace: Option<Vec<String>>,
    started: u64,
    /// The card whose tables passed [`card_tables::verify`] on the machine the engine started
    /// from; `None` for the V-Synth OS and for a check that failed.
    card: Option<Model>,
    /// The worker's long-lived disk gate, as it last saw the disks (see
    /// [`FlowRunner::note_disk_gate`]).
    disk_gate: Option<disk::QuietGate>,
}

impl Default for FlowRunner {
    fn default() -> Self {
        Self::new()
    }
}

/// Steps a poll runs at most: a flow never loops without an input or a wait, but a bound keeps a
/// bug from stalling the worker.
const STEPS_PER_POLL: usize = 64;

impl FlowRunner {
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            run: None,
            disk: DiskWorker::new(),
            screen: ScreenText::new(),
            trace: None,
            started: 0,
            card: None,
            disk_gate: None,
        }
    }

    /// The worker's disk gate, the one its card reads wait on, observed every chunk: a card
    /// restore waits on it, so a disk that has long been idle adds nothing to the restore (a gate
    /// of the flow's own would count the disk busy for [`disk::QUIET_MS`] from its start). Call
    /// before each [`poll`](Self::poll).
    pub fn note_disk_gate(&mut self, gate: disk::QuietGate) {
        self.disk_gate = Some(gate);
        if let Some(run) = self.run.as_mut() {
            run.ctx.disk_gate = Some(gate);
        }
    }

    /// Whether a [`FlowRequest::RestoreCard`] is running: the worker holds the card's own `SysEx` back
    /// while it does, since the flow pushes straight into MIDI IN.
    #[must_use]
    pub fn is_card_flow(&self) -> bool {
        self.run.as_ref().is_some_and(|r| r.card_flow)
    }

    /// The card whose tables the engine verified at start ([`FlowRequest::RestoreCard`] is refused
    /// for any other). The worker sets it once, from the same check the light card read uses.
    pub fn set_card_model(&mut self, card: Option<Model>) {
        self.card = card;
    }

    /// Record each finished step (for tests and diagnosis); [`FlowRunner::take_trace`] reads it.
    pub fn set_trace(&mut self, on: bool) {
        self.trace = on.then(Vec::new);
    }

    /// The steps finished since the last call, each with the emulated ms since its flow started.
    pub fn take_trace(&mut self) -> Vec<String> {
        self.trace.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Queue a flow on the project at `target`; it runs after those before it.
    pub fn submit(&mut self, target: DiskTarget, request: FlowRequest) {
        self.queue.push_back((Some(target), Job::Request(request)));
    }

    /// Queue a flow on the project the OS has current when it starts ([`disk::current_project`];
    /// the internal project when the OS's RAM does not say).
    pub fn submit_current(&mut self, request: FlowRequest) {
        self.queue.push_back((None, Job::Request(request)));
    }

    /// Queue the way back to PATCH PLAY for a machine restored where [`peek_restored`] found it:
    /// nothing for [`Restored::Elsewhere`]. It runs as a flow (it owns the panel, and the worker
    /// holds the load mute and answers state requests busy meanwhile), but its
    /// [`FlowFinished::internal`] result is for nobody.
    pub fn submit_leave_restored(&mut self, restored: Restored) {
        if restored != Restored::Elsewhere {
            // Ahead of any flow asked for meanwhile: those start from PATCH PLAY.
            self.queue.push_front((None, Job::LeaveRestored(restored)));
        }
    }

    /// Whether a flow is running (it owns the panel and the disk).
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.run.is_some()
    }

    /// Whether a flow is queued or running.
    #[must_use]
    pub fn is_busy(&self) -> bool {
        self.run.is_some() || !self.queue.is_empty()
    }

    /// The screen as the running flow sees it.
    #[must_use]
    pub fn screen(&self) -> &ScreenText {
        &self.screen
    }

    /// Whether to drop the user's `input` because a flow runs (see the module docs).
    pub fn intercept(&mut self, input: &PanelInput) -> bool {
        let Some(run) = self.run.as_mut() else { return false };
        match input {
            PanelInput::Touch { .. } | PanelInput::Tap { .. } | PanelInput::Dial { .. } | PanelInput::Knob { .. } => {}
            PanelInput::Switch { switch, down } => {
                if !*down {
                    run.released.push(*switch);
                }
            }
            _ => return false,
        }
        run.ignored += 1;
        true
    }

    /// Advance the running flow (or start the next) and return one that finished. Call between
    /// chunks. Cheap when no flow is queued.
    pub fn poll(&mut self, m: &mut Machine) -> Option<FlowFinished> {
        if self.run.is_none() {
            // Keep the disk worker's quiet gate current, so a flow's first disk step need not wait.
            let _ = self.disk.poll(m);
            let (target, job) = self.queue.pop_front()?;
            let target = target.unwrap_or_else(|| disk::current_project(m).unwrap_or_else(DiskTarget::internal));
            // A card has no screen to read, and the recorder would stop the JIT at the V-Synth
            // OS's drawing routines.
            let card_flow = matches!(job, Job::Request(FlowRequest::RestoreCard(_)));
            if !card_flow {
                self.screen.attach(m);
            }
            self.started = m.cycles;
            let ctx = Ctx {
                device: Device::of(target.backing),
                target,
                mark: 0,
                disk: None,
                before: Vec::new(),
                import_started: false,
                files: Vec::new(),
                staged: Vec::new(),
                imported: Vec::new(),
                listing: Vec::new(),
                cleanup: Vec::new(),
                reply: None,
                select: None,
                saved_first: false,
                written: None,
                staged_project: None,
                unstage: None,
                preset: None,
                restore: None,
                card: self.card,
                card_restore: None,
                card_written: false,
                disk_gate: self.disk_gate,
                recover: None,
            };
            let (steps, internal) = match job {
                Job::Request(request) => (steps(request), false),
                Job::LeaveRestored(restored) => (leave_restored(restored), true),
            };
            self.run = Some(Run { steps: steps.into(), active: Active::Start, ctx, failure: None, ignored: 0, released: Vec::new(), internal, card_flow });
        }
        self.screen.update(m);
        let run = self.run.as_mut()?;
        for _ in 0..STEPS_PER_POLL {
            let Some(step) = run.steps.front_mut() else { return self.finish(m) };
            let label = self.trace.is_some().then(|| step.label(&self.screen));
            let polled = poll_step(step, &mut run.active, &mut run.ctx, m, &self.screen, &mut self.disk);
            if let (Some(trace), Some(label)) = (self.trace.as_mut(), label) {
                let t = (m.cycles - self.started) / CYCLES_PER_MS;
                match &polled {
                    Poll::Pending => {}
                    Poll::Done(_) => trace.push(format!("{t:>7} ms  {label}")),
                    Poll::Fail(e) => {
                        trace.push(format!("{t:>7} ms  {label}: FAILED {e}"));
                        for item in self.screen.items() {
                            trace.push(format!("            screen ({},{}){} {:?}", item.x, item.y, if item.highlighted { " [cursor]" } else { "" }, item.text));
                        }
                    }
                }
            }
            match polled {
                Poll::Pending => return None,
                Poll::Done(next) => {
                    run.steps.pop_front();
                    run.active = Active::Start;
                    for s in next.into_iter().rev() {
                        run.steps.push_front(s);
                    }
                }
                Poll::Fail(e) => {
                    run.active = Active::Start;
                    if run.failure.is_none() {
                        let recover = run.ctx.recover.take();
                        let e = if recover.is_none() && run.ctx.import_started { partly_imported(e, &run.ctx, m) } else { e };
                        run.steps.clear();
                        if !run.card_flow {
                            run.steps.push_back(Step::Home(0));
                        }
                        let names = std::mem::take(&mut run.ctx.cleanup);
                        if !names.is_empty() {
                            run.steps.push_back(Step::Disk { request: DiskRequest::RemoveWaves(names), keep_error: true });
                        }
                        // A project staged for a load the OS never started: put the disk back.
                        if let Some(undo) = run.ctx.unstage.take() {
                            run.steps.push_back(Step::Disk { request: DiskRequest::UnstageProject(undo), keep_error: true });
                        }
                        match recover {
                            // The flow goes on from where it is: back at PATCH PLAY, the disk as before.
                            Some(recover) => {
                                run.ctx.import_started = false;
                                run.steps.push_back(then(move |ctx, m, _| Ok(recover(ctx, m, e))));
                            }
                            None => run.failure = Some(e),
                        }
                    } else {
                        // Backing out: skip what fails.
                        run.steps.pop_front();
                    }
                }
            }
        }
        None
    }

    fn finish(&mut self, m: &mut Machine) -> Option<FlowFinished> {
        let run = self.run.take()?;
        self.screen.detach(m);
        for s in run.released {
            m.set_switch(s, false);
        }
        let result = match run.failure {
            Some(e) => Err(e),
            None => run.ctx.reply.ok_or(DiskError::Internal),
        };
        let select = if result.is_ok() { run.ctx.select } else { None };
        Some(FlowFinished {
            result,
            select,
            ignored_input: run.ignored,
            internal: run.internal,
            card_flow: run.card_flow,
            card_written: run.ctx.card_written,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn saved(number: u16, os_name: &str) -> SampleFile {
        SampleFile { number, os_name: os_name.into(), file_name: "file.wav".into(), edited: false, bytes: Vec::new() }
    }

    /// A copy's sample is staged so that the import names it as the copy does, a name that starts
    /// with three digits too; a name the OS cannot keep is changed by it (the reply says how).
    #[test]
    fn a_restored_sample_is_staged_under_its_os_name() {
        for (number, os_name, staged, name) in [
            (230, "808 Kick", "230 808 Kick.wav", "808 Kick"),
            (225, "Pad", "225 Pad.wav", "Pad"),
            (2000, "100bpm Loop", "225 100bpm Loop.wav", "100bpm Loop"),
            (231, "Hit:Snare", "231 Hit:Snare.wav", "Hit_Snare"),
            (232, " ", "file.wav", "file"),
        ] {
            let file = restore_file_name(&saved(number, os_name));
            assert_eq!(file, staged);
            assert_eq!(disk::sample_name(&file), name, "{os_name:?}");
        }
    }

    /// A copy of a preset: patch 1 selected, an edit buffer, no slots and no samples.
    fn preset_copy() -> WorkCopy {
        WorkCopy {
            current_patch: 0,
            edit_buffer: [0; BODY_LEN],
            edited: false,
            project_saved: false,
            pinned: false,
            slots: Vec::new(),
            samples: Vec::new(),
        }
    }

    fn sample_file(number: u16) -> SampleFile {
        SampleFile {
            number,
            os_name: format!("Sample {number}"),
            file_name: format!("sample {number}.wav"),
            edited: false,
            bytes: Vec::new(),
        }
    }

    #[test]
    fn restore_preset_never_saves_and_takes_no_samples() {
        let copy = WorkCopy { project_saved: true, samples: vec![sample_file(3)], ..preset_copy() };
        let (copy, map) = prepare_preset(copy, BTreeMap::from([(3, 7)]));
        assert!(!copy.project_saved);
        assert!(copy.samples.is_empty());
        assert_eq!(map.get(&3).map(|(n, _)| *n), Some(7));
    }
}
