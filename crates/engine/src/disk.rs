//! The V-Synth XT's internal disk, read and edited from outside the OS: user samples, patch files,
//! and project folders for the plugin's load and save.
//!
//! The disk is a FAT16 volume inside the NAND array (see the `fat16` and `ssfdc` crates). The OS
//! keeps its project in `INTERNAL.PRJ`: `WAVE/NNN Name.wav` are the project's samples and
//! `NNN Name.w00` links to preset waves (a link wins over a WAV with the same number; on a stock
//! disk 1–224 are links, so user samples start at 225), `PATCH/NNN Name.p00` are the 512 patches,
//! and `*.s00` the system settings. The OS re-reads these folders on each Disk operation, so a file
//! written here is seen by its Import Files and Load Project.
//!
//! # When the disk may be touched
//!
//! The OS must not be in the middle of a disk operation when its NAND changes under it, and a
//! single NAND command is not the unit to watch: a file operation is many commands. So an
//! operation waits until the chip is idle ([`machine::nand::Nand::is_idle`]) and the OS has sent it
//! no command for [`QUIET_MS`] of emulated time ([`QuietGate`]). At the play screen the OS does not
//! touch the NAND at all; inside its own disk operations the gaps between accesses stay under half
//! of the quiet time.
//!
//! # How an operation runs
//!
//! [`DiskWorker`] runs on the engine's worker between chunks. Once the disk is quiet it copies the
//! raw NAND array (about 11 ms for 64 MB) and what it needs from RAM (including a scan of `SDRAM`
//! for the samples the OS holds), and hands the work to a helper thread: decoding the array
//! (`ssfdc::read_logical`, about 50 ms), the FAT16 edit, and re-encoding the changed blocks with
//! `ssfdc::write_logical_in_place` (about 60 ms) all happen there, so the worker does not stall for
//! them. A change is applied between two later chunks only if the NAND saw no access since the copy,
//! by copying the re-encoded array back (about 11 ms); otherwise the operation starts again, until
//! [`TIMEOUT`] runs out. Read-only operations apply nothing. On the real OS the longest single stop
//! of the worker was 27 ms, and a whole operation took 0.1 s (reads) to 0.6 s (writes) of wall time.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::path::Path;
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use fat16::Volume;
use machine::Machine;

use crate::p00::{self, BODY_LEN, PatchFile};
use crate::patch_waves::PatchLayout;
use crate::{setup, synth_state, wavefile};

/// The OS's internal project folder on the internal disk.
pub const INTERNAL_PROJECT: &str = "INTERNAL.PRJ";
/// Folder names inside a `.prj` folder, as the OS writes them.
const PRJ_PATCH: &str = "Patch";
const PRJ_WAVE: &str = "Wave";
/// The first wave number past the preset links of a stock disk.
pub const FIRST_USER_WAVE: u16 = 225;
/// The highest wave number a patch can name (the "PCM Wave Number" parameter's range).
pub const LAST_WAVE: u16 = 999;
/// Characters of a wave name the OS keeps (it shows `NNN:Name`).
const WAVE_NAME_LEN: usize = 12;
/// Patch slots.
const SLOTS: usize = 512;

/// Emulated quiet time before the disk is touched: no NAND access for this long. Inside its own
/// disk operations the OS 2.02 pauses for up to about 1.15 s between accesses (measured: Load
/// Project 1.15–1.16 s, Save Project 1.14 s, Import Files under 0.01 s), so this is a little over
/// twice that. At rest the OS does not touch the NAND at all, so a request at rest does not wait;
/// only one made right after a Disk operation waits this long.
pub const QUIET_MS: u64 = 2500;
const QUIET_CYCLES: u64 = QUIET_MS * (machine::dsp::CPU_HZ / 1000);
/// Wall time an operation may wait for a quiet disk (and retry after the OS touched it) before it
/// fails. Emulated time only passes while the host pulls audio, so a stopped host ends here too.
pub const TIMEOUT: Duration = Duration::from_secs(10);

/// An audio file to put on the disk as a sample.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioFile {
    /// The file's name (`Kick.aif`, `226 Pad.wav`); the sample is named after it.
    pub name: String,
    /// The whole file.
    pub bytes: Vec<u8>,
}

/// Which wave numbers [`DiskRequest::StageWaves`] uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WaveNumbers {
    /// The lowest numbers from [`FIRST_USER_WAVE`] that neither the disk nor sample RAM uses, in
    /// file order.
    NextFree,
    /// These numbers, one per file, as a project folder names them. A link or WAV already on the
    /// disk with the same number is removed first.
    Keep(Vec<u16>),
}

/// The patch [`DiskRequest::ExportPatch`] saves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchSource {
    /// The temporary patch: what plays now, with unsaved edits.
    EditBuffer,
    /// User patch slot `n`, 0-based.
    Slot(u16),
}

/// A file of a `.prj` project folder, by its path inside the folder (`Patch/001 Name.p00`,
/// `Wave/225 Kick.wav`, `V-Synth System.s00`; `/` separates folders).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectFile {
    pub path: String,
    pub bytes: Vec<u8>,
}

/// A disk operation, run by [`DiskWorker`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiskRequest {
    /// Free space and the samples on the disk ([`DiskReply::Info`]).
    Info,
    /// Convert each file to a WAV the OS imports and write it into `INTERNAL.PRJ/WAVE` as
    /// `NNN Name.wav` ([`DiskReply::WavesStaged`]). Nothing is written unless all files are
    /// readable, the numbers are valid and everything fits. The OS loads them on its next Import
    /// Files or Load Project.
    StageWaves { files: Vec<AudioFile>, numbers: WaveNumbers },
    /// Write `.p00` files into `INTERNAL.PRJ/PATCH` under their numbers and the OS's file name
    /// pattern, replacing the file of each number, so a following Load Project keeps them
    /// ([`DiskReply::PatchesStaged`]).
    StagePatches(Vec<PatchFile>),
    /// One patch as a `.prj` folder: `Patch/001 Name.p00` and `Wave/NNN Name.wav` for every sample
    /// it plays that is on the disk ([`DiskReply::Exported`]). `name` replaces the patch's own in
    /// the file name.
    ExportPatch { source: PatchSource, name: Option<String> },
    /// The whole internal project as a `.prj` folder: the 512 patches as they are in RAM, every file
    /// of `INTERNAL.PRJ/WAVE` (WAVs and links, so a load keeps the numbering) and the `.s00` files
    /// ([`DiskReply::Exported`]).
    ExportProject,
    /// Load a preset saved by [`DiskRequest::ExportPatch`] into user slot `slot` (0-based) without
    /// disturbing the samples already there: its samples are staged at the next free numbers, the
    /// patch's oscillators are pointed at them, and the patch is written into the slot (RAM only,
    /// like the `.p00` loader) and selected ([`DiskReply::PresetLoaded`]). The OS still has to
    /// import the staged samples (Import Files) for them to play.
    LoadPreset { files: Vec<ProjectFile>, slot: u16 },
    /// Delete these files from `INTERNAL.PRJ/WAVE` (file names as [`StagedWave::file_name`]);
    /// names that are not there are skipped ([`DiskReply::WavesRemoved`] lists those removed).
    RemoveWaves(Vec<String>),
    /// A `.prj` project folder written into the project, for the OS's Load Project to read
    /// ([`DiskReply::ProjectStaged`]): `Patch/NNN Name.p00` replace the patch files of their
    /// numbers, `Wave/NNN Name.wav` (or `.aif`) replace the link or sample of their numbers (as on
    /// the real unit, a project's samples keep their numbers), and root `*.s00` files replace the
    /// settings files of the same name. Other files are skipped. Nothing is written unless every
    /// file is readable and the result fits both the disk and sample RAM (all WAVs in `WAVE`).
    StageProject(Vec<ProjectFile>),
    /// Undo a [`DiskRequest::StageProject`]: remove the files it wrote and put back the files it
    /// replaced or removed ([`DiskReply::ProjectUnstaged`]). For a Load Project that fails before
    /// the OS reads the project.
    UnstageProject(ProjectUndo),
    /// The WAV of sample `number` in the OS's current project, as the disk holds it (read-only;
    /// [`DiskReply::ProjectWave`]): the file Save Project wrote for it, for the plugin's copy of a
    /// sample that never passed through it. The project is the one the OS has current when that
    /// is on the volume the request is sent to (the request's own project when the OS's RAM does
    /// not say); `None` when it is on the other disk, when the project has no WAV of that number,
    /// or when that number is a link to a preset wave.
    ReadProjectWave { number: u16 },
}

/// What [`DiskRequest::StageProject`] changed, to undo it: the files it wrote and the files it
/// replaced or removed, with their contents. Paths are the volume's (`INTERNAL.PRJ/WAVE/…`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProjectUndo {
    pub written: Vec<String>,
    pub removed: Vec<ProjectFile>,
}

/// A sample on the disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskWave {
    pub number: u16,
    /// The name after the number, without the extension.
    pub name: String,
    /// The file's name in `INTERNAL.PRJ/WAVE`.
    pub file_name: String,
    pub size: u32,
}

/// What [`DiskRequest::Info`] found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskInfo {
    pub free_bytes: u64,
    pub cluster_bytes: usize,
    /// The WAV samples in `INTERNAL.PRJ/WAVE`, by number.
    pub user_waves: Vec<DiskWave>,
    /// The numbers that are still links to preset waves (`.w00`), in order.
    pub links: Vec<u16>,
    /// The project the OS has current (its Disk screens' `Current:`), read from its RAM: where
    /// "Load samples" imports to. `None` when the OS's RAM does not show one.
    pub current: Option<DiskTarget>,
    /// Free sample RAM in bytes as the OS counts it (its Sampling screen's REMAIN TIME, at 88 200
    /// bytes a second of mono 44.1 kHz audio). `None` when the OS's counter cannot be read.
    pub sample_free: Option<u64>,
}

/// A sample written by [`DiskRequest::StageWaves`] or [`DiskRequest::LoadPreset`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedWave {
    /// The number the preset's folder gave it ([`DiskRequest::LoadPreset`] only).
    pub from: Option<u16>,
    pub number: u16,
    /// Its file name in `INTERNAL.PRJ/WAVE`.
    pub file_name: String,
    /// Bytes the OS takes for it in sample RAM (16-bit frames), without its own overhead.
    pub ram_bytes: u64,
}

/// What [`DiskRequest::StageProject`] wrote.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StagedProject {
    /// File names written into `PATCH`.
    pub patches: Vec<String>,
    /// Samples written into `WAVE`, at the numbers the folder gave them.
    pub waves: Vec<StagedWave>,
    /// Settings files written into the project folder.
    pub system_files: Vec<String>,
    /// Files of the folder that are none of these, as given.
    pub skipped: Vec<String>,
    /// Sample RAM the OS will need for all WAVs of `WAVE` after a Load Project, overheads included.
    pub ram_needed: u64,
    /// How to undo the staging. The Load Project flow takes it, so its reply has it empty.
    pub undo: ProjectUndo,
}

/// A project folder built in memory.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Export {
    pub files: Vec<ProjectFile>,
    /// Wave numbers the exported patches play that are in sample RAM but not on the disk (new or
    /// unsaved samples). Always empty in a returned export: the request fails with
    /// [`DiskError::UnsavedWaves`] instead.
    pub unsaved_waves: Vec<u16>,
    /// Wave numbers the exported patches play that are neither on the disk nor in sample RAM: the
    /// patch plays silence there on this synth too.
    pub missing_waves: Vec<u16>,
}

impl Export {
    /// Write the files under `dir` (the `.prj` folder), creating folders as needed.
    ///
    /// # Errors
    /// The first I/O error; a path that would leave `dir` is refused as `InvalidInput`.
    pub fn write_to(&self, dir: &Path) -> std::io::Result<()> {
        for file in &self.files {
            let mut path = dir.to_path_buf();
            for part in file.path.split('/') {
                if part.is_empty() || part == "." || part == ".." || part.contains(['\\', ':']) {
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, file.path.clone()));
                }
                path.push(part);
            }
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&path, &file.bytes)?;
        }
        Ok(())
    }
}

/// The outcome of a [`DiskRequest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiskReply {
    Info(DiskInfo),
    WavesStaged(Vec<StagedWave>),
    /// The file names written into `INTERNAL.PRJ/PATCH`.
    PatchesStaged(Vec<String>),
    Exported(Export),
    PresetLoaded {
        slot: u16,
        /// The preset's samples with their old and new numbers.
        waves: Vec<StagedWave>,
        /// Oscillators pointed at a new number.
        remapped: usize,
    },
    /// The file names removed from `INTERNAL.PRJ/WAVE`.
    WavesRemoved(Vec<String>),
    ProjectStaged(StagedProject),
    ProjectUnstaged,
    /// The WAV [`DiskRequest::ReadProjectWave`] read, named as on the disk (`225 Pad.wav`).
    ProjectWave(Option<AudioFile>),
}

/// Why a disk operation failed. Nothing was changed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiskError {
    /// The V-Synth OS is not running (still booting, or a VC card), so its disk and patch layout
    /// are not known.
    NotVSynth,
    /// The machine has no internal NAND, or its size matches no known geometry.
    NoDisk,
    /// The OS kept the disk busy (or the host stopped running the synth) for [`TIMEOUT`].
    Busy,
    /// The disk image could not be decoded or re-encoded.
    Nand(String),
    /// The FAT16 volume refused an operation.
    Volume(String),
    /// An audio file cannot be imported.
    Audio { file: String, error: wavefile::AudioFileError },
    /// The files need more space than the disk (`disk`: the internal disk or the card) has free.
    NoSpace { needed: u64, free: u64, disk: Backing },
    /// No free wave number is left for this many files.
    NoFreeNumber { files: usize },
    /// A wave number outside 1–999, or a list that does not match the files.
    BadNumber(String),
    /// A patch slot outside 0–511.
    BadSlot(u16),
    /// A preset folder without a usable patch file, or with a file this cannot read.
    BadPreset(String),
    /// The patch plays user samples (these numbers) that are in sample RAM but not saved to the
    /// disk, so an export would miss them. Saving the project on the synth (Disk → Save Project)
    /// first fixes it.
    UnsavedWaves(Vec<u16>),
    /// The preset's patch plays user samples (these numbers) its folder does not have.
    MissingWaves(Vec<u16>),
    /// The helper thread stopped without a result.
    Internal,
    /// The samples need more sample RAM than the synth has free (bytes).
    NoSampleMemory { needed: u64, free: u64 },
    /// A project folder file this cannot read.
    BadProject(String),
    /// The synth's screen did not show what a step waited for: the flow stopped there (see
    /// [`crate::flow`]). The text says which screen or dialog was expected.
    Screen(String),
    /// The OS showed an error dialog (its text, as drawn) and the flow stopped there.
    Os(String),
    /// The OS imported or loaded fewer samples than were put on the disk for it (their file names).
    NotImported(Vec<String>),
    /// The disk screens for this device are not driven yet.
    Unsupported(&'static str),
    /// No card is in the PC card slot.
    NoCard,
    /// A card restore for another card than the one running, or for a card whose tables were not
    /// verified against its disk files.
    NotThisCard,
    /// The card did not load the patch after the MIDI program change of a card restore. The record's
    /// table entries were already written.
    CardNotLoaded,
    /// A card record that does not fit the card's tables (what part).
    BadCardRecord(&'static str),
    /// A project name the OS's name keyboard cannot type (letters, digits, spaces and the
    /// keyboard's symbols, at most 16 characters).
    BadProjectName(String),
    /// An import stopped by `error` after the OS had begun to import: the samples it had already
    /// taken into sample RAM (`NNN Name`, unsaved) stay there.
    PartlyImported { error: Box<DiskError>, in_memory: Vec<String> },
}

/// Bytes as megabytes for messages, counted as the OS's Disk screens count them (MiB, shown as
/// "MB"), so a message matches the synth's screen.
#[allow(clippy::cast_precision_loss, reason = "shown with one decimal")]
fn megabytes(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1u32 << 20)
}

impl fmt::Display for DiskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotVSynth => f.write_str("the V-Synth OS is not running"),
            Self::NoDisk => f.write_str("the synth has no internal disk the plugin can read"),
            Self::Busy => write!(
                f,
                "the synth's disk or card stayed busy for {} s (or the host is not running the plugin); try again",
                TIMEOUT.as_secs()
            ),
            Self::Nand(e) => write!(f, "the internal disk could not be read: {e}"),
            Self::Volume(e) => write!(f, "disk: {e}"),
            Self::Audio { file, error } => write!(f, "{file}: {error}"),
            Self::NoSpace { needed, free, disk } => write!(
                f,
                "not enough space on {}: {:.1} MB needed, {:.1} MB free",
                match disk {
                    Backing::InternalNand => "the synth's internal disk",
                    Backing::Card => "the PC card",
                },
                megabytes(*needed),
                megabytes(*free)
            ),
            Self::NoFreeNumber { files } => write!(f, "no free sample numbers left for {files} files"),
            Self::BadNumber(e) => write!(f, "bad sample number: {e}"),
            Self::BadSlot(slot) => write!(f, "no patch slot {}", u32::from(*slot) + 1),
            Self::BadPreset(e) => write!(f, "not a preset folder: {e}"),
            Self::UnsavedWaves(n) => write!(
                f,
                "sample{} {} not saved on the synth's disk yet; save the project on the synth (DISK → Save Project) first",
                if n.len() == 1 { "" } else { "s" },
                list_numbers(n)
            ),
            Self::MissingWaves(n) => write!(f, "the preset plays sample{} {} but its Wave folder lacks {}", if n.len() == 1 { "" } else { "s" }, list_numbers(n), if n.len() == 1 { "it" } else { "them" }),
            Self::Internal => f.write_str("the disk operation stopped unexpectedly"),
            Self::NoSampleMemory { needed, free } => write!(
                f,
                "not enough sample memory on the synth: {:.1} MB needed, {:.1} MB free ({:.1} s of mono audio at 44.1 kHz); \
                 delete samples on the synth or load fewer",
                megabytes(*needed),
                megabytes(*free),
                seconds_mono(*free)
            ),
            Self::BadProject(e) => write!(f, "not a project folder: {e}"),
            Self::Screen(e) => write!(f, "the synth's screen did not show {e}; the operation was stopped and the synth left at its play screen"),
            Self::Os(e) => write!(f, "the synth reported an error: {e}"),
            Self::NotImported(names) => write!(f, "the synth did not import {}", names.join(", ")),
            Self::Unsupported(what) => write!(f, "not supported yet: {what}"),
            Self::NoCard => f.write_str("no card is inserted in the synth's card slot"),
            Self::NotThisCard => f.write_str("the running card OS is not the card of this record, or its patch tables were not verified"),
            Self::CardNotLoaded => f.write_str(
                "the card did not load the selected patch after the MIDI program change; its table entries were already written",
            ),
            Self::BadCardRecord(what) => write!(f, "the card record's {what} does not fit the card"),
            Self::BadProjectName(name) => write!(
                f,
                "the synth cannot name a project {name:?}: use 1 to 16 letters, digits, spaces or the symbols !@#$%^&`()_-+=[]{{}}'"
            ),
            Self::PartlyImported { error, in_memory } if in_memory.is_empty() => write!(
                f,
                "{error}. The synth had begun to import, so some of the samples may already be in its memory, not saved"
            ),
            Self::PartlyImported { error, in_memory } => write!(
                f,
                "{error}. The synth had already taken {} into its memory, not saved: {}",
                if in_memory.len() == 1 { "1 sample".to_owned() } else { format!("{} samples", in_memory.len()) },
                in_memory.join(", ")
            ),
        }
    }
}

impl std::error::Error for DiskError {}

impl DiskError {
    /// This error as it applies to the volume of `backing`: a [`DiskError::NoSpace`] names that
    /// disk. The FAT16 code below does not know which volume it edits; [`run`] does.
    #[must_use]
    pub fn on(self, backing: Backing) -> Self {
        match self {
            Self::NoSpace { needed, free, .. } => Self::NoSpace { needed, free, disk: backing },
            other => other,
        }
    }
}

impl From<fat16::Error> for DiskError {
    fn from(e: fat16::Error) -> Self {
        Self::Volume(e.to_string())
    }
}

/// Bytes of 16-bit mono sample RAM as seconds at 44.1 kHz, as the OS's REMAIN TIME counts.
#[allow(clippy::cast_precision_loss, reason = "shown with one decimal")]
fn seconds_mono(bytes: u64) -> f64 {
    bytes as f64 / 88_200.0
}

fn list_numbers(numbers: &[u16]) -> String {
    numbers.iter().map(|n| format!("{n:03}")).collect::<Vec<_>>().join(", ")
}

/// The result of a [`DiskRequest`].
pub type DiskResult = Result<DiskReply, DiskError>;

// ---------------------------------------------------------------------------------------------
// Names
// ---------------------------------------------------------------------------------------------

/// A file in `WAVE` read by its name: `NNN Name.ext`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct WaveEntry {
    number: u16,
    name: String,
    link: bool,
    file_name: String,
    size: u32,
}

/// The number, name and kind of a `WAVE` file name, or `None` for a file the OS would not use as a
/// wave (no leading number, another extension).
fn parse_wave_name(file_name: &str) -> Option<(u16, String, bool)> {
    let (stem, ext) = file_name.rsplit_once('.')?;
    let link = match ext.to_ascii_lowercase().as_str() {
        "wav" => false,
        "w00" => true,
        _ => return None,
    };
    let digits = stem.get(..3)?;
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let number: u16 = digits.parse().ok()?;
    (1..=LAST_WAVE).contains(&number).then(|| (number, stem[3..].trim_start().to_owned(), link))
}

/// `name` made safe for a FAT long name and the OS's display: printable ASCII, no characters FAT
/// forbids, at most `max` characters, no trailing spaces or dots.
fn clean_name(name: &str, max: usize) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| if c.is_ascii_graphic() || c == ' ' { c } else { '_' })
        .map(|c| if "\\/:*?\"<>|".contains(c) { '_' } else { c })
        .take(max)
        .collect();
    cleaned.trim_end_matches([' ', '.']).to_owned()
}

/// The sample name for an audio file: its name without the extension and without a leading wave
/// number (`226 Pad.wav` → `Pad`).
pub(crate) fn sample_name(file_name: &str) -> String {
    let stem = file_name.rsplit_once('.').map_or(file_name, |(stem, _)| stem);
    let stem = match parse_wave_name(&format!("{stem}.wav")) {
        Some((_, name, _)) if !name.is_empty() => name,
        _ => stem.to_owned(),
    };
    let name = clean_name(stem.trim(), WAVE_NAME_LEN);
    if name.is_empty() { "Sample".to_owned() } else { name }
}

/// The file name the OS gives a patch: `NNN Name.p00`, the name with its trailing spaces removed.
fn patch_file_name(slot: u16, name: &str) -> String {
    let name = clean_name(name, 12);
    if name.is_empty() { format!("{:03}.p00", slot + 1) } else { format!("{:03} {name}.p00", slot + 1) }
}

fn wave_file_name(number: u16, name: &str) -> String {
    format!("{number:03} {name}.wav")
}

// ---------------------------------------------------------------------------------------------
// Operations on a mounted volume (pure, tested on synthetic images)
// ---------------------------------------------------------------------------------------------

fn wave_dir(project: &str) -> String {
    format!("{project}/WAVE")
}

fn patch_dir(project: &str) -> String {
    format!("{project}/PATCH")
}

/// An export that would miss samples still only in sample RAM is refused, so the plugin can have
/// the OS save the project first; samples that are nowhere stay a note in the export.
fn finish_export(export: Export) -> Result<Export, DiskError> {
    if export.unsaved_waves.is_empty() { Ok(export) } else { Err(DiskError::UnsavedWaves(export.unsaved_waves)) }
}

fn wave_entries(vol: &Volume<'_>, project: &str) -> Result<Vec<WaveEntry>, DiskError> {
    let mut entries: Vec<WaveEntry> = vol
        .list(&wave_dir(project))?
        .into_iter()
        .filter(|e| !e.is_dir)
        .filter_map(|e| {
            let (number, name, link) = parse_wave_name(&e.name)?;
            Some(WaveEntry { number, name, link, file_name: e.name, size: e.size })
        })
        .collect();
    entries.sort_by(|a, b| (a.number, &a.file_name).cmp(&(b.number, &b.file_name)));
    Ok(entries)
}

/// Free space and samples on the disk.
fn disk_info(vol: &Volume<'_>, project: &str) -> Result<DiskInfo, DiskError> {
    // A project not on the disk yet (a Save Project that makes it) has no waves.
    let entries = match vol.list(project) {
        Err(fat16::Error::NotFound { .. }) => Vec::new(),
        _ => wave_entries(vol, project)?,
    };
    let links = entries.iter().filter(|e| e.link).map(|e| e.number).collect();
    let user_waves = entries
        .into_iter()
        .filter(|e| !e.link)
        .map(|e| DiskWave { number: e.number, name: e.name, file_name: e.file_name, size: e.size })
        .collect();
    Ok(DiskInfo { free_bytes: vol.free_bytes(), cluster_bytes: vol.cluster_bytes(), user_waves, links, current: None, sample_free: None })
}

/// Bytes `len` takes on the disk, in whole clusters.
fn on_disk(len: u64, cluster: u64) -> u64 {
    len.div_ceil(cluster) * cluster
}

/// Fail with [`DiskError::NoSpace`] unless files of `new` sizes fit once files of `freed` sizes
/// are gone. One more cluster per 32 new files covers directory growth (a long name takes 2 to 4
/// entries, a cluster holds 64).
fn check_space(vol: &Volume<'_>, new: &[usize], freed: &[u32]) -> Result<(), DiskError> {
    let cluster = vol.cluster_bytes() as u64;
    let needed = new.iter().map(|&n| on_disk(n as u64, cluster)).sum::<u64>() + cluster * (new.len() as u64).div_ceil(32);
    let free = vol.free_bytes() + freed.iter().map(|&n| on_disk(u64::from(n), cluster)).sum::<u64>();
    if needed > free { Err(DiskError::NoSpace { needed, free, disk: Backing::InternalNand }) } else { Ok(()) }
}

/// Before any of `files` is decoded: each is short enough to convert, and together they could fit
/// sample RAM (from their headers; see [`wavefile::os_bytes`]). Keeps a batch of long files from
/// taking gigabytes of this computer's memory only to be refused later.
fn check_batch<'a>(files: impl Iterator<Item = &'a AudioFile>) -> Result<(), DiskError> {
    let mut needed = 0;
    for f in files {
        needed += wavefile::os_bytes(&f.bytes).map_err(|error| DiskError::Audio { file: f.name.clone(), error })? + SAMPLE_OVERHEAD_BYTES;
    }
    if needed > SAMPLE_MEMORY_BYTES {
        return Err(DiskError::NoSampleMemory { needed, free: SAMPLE_MEMORY_BYTES });
    }
    Ok(())
}

/// Convert and write samples into `WAVE`. `in_ram` are the numbers sample RAM uses (they are not
/// free even when the disk does not have them yet).
fn stage_waves(
    vol: &mut Volume<'_>,
    project: &str,
    files: &[AudioFile],
    numbers: &WaveNumbers,
    in_ram: &BTreeSet<u16>,
) -> Result<Vec<StagedWave>, DiskError> {
    check_batch(files.iter())?;
    let converted = files
        .iter()
        .map(|f| {
            wavefile::to_os_wav(&f.bytes).map_err(|error| DiskError::Audio { file: f.name.clone(), error })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let entries = wave_entries(vol, project)?;
    let targets: Vec<u16> = match numbers {
        WaveNumbers::NextFree => {
            let used: BTreeSet<u16> = entries.iter().map(|e| e.number).chain(in_ram.iter().copied()).collect();
            let free: Vec<u16> = (FIRST_USER_WAVE..=LAST_WAVE).filter(|n| !used.contains(n)).take(files.len()).collect();
            if free.len() < files.len() {
                return Err(DiskError::NoFreeNumber { files: files.len() });
            }
            free
        }
        WaveNumbers::Keep(list) => {
            if list.len() != files.len() {
                return Err(DiskError::BadNumber(format!("{} numbers for {} files", list.len(), files.len())));
            }
            if let Some(n) = list.iter().find(|&&n| !(1..=LAST_WAVE).contains(&n)) {
                return Err(DiskError::BadNumber(format!("{n} is outside 1–{LAST_WAVE}")));
            }
            if list.iter().collect::<BTreeSet<_>>().len() != list.len() {
                return Err(DiskError::BadNumber("the same number twice".into()));
            }
            list.clone()
        }
    };
    let replaced: Vec<&WaveEntry> = match numbers {
        WaveNumbers::Keep(_) => entries.iter().filter(|e| targets.contains(&e.number)).collect(),
        WaveNumbers::NextFree => Vec::new(),
    };
    let sizes: Vec<usize> = converted.iter().map(Vec::len).collect();
    check_space(vol, &sizes, &replaced.iter().map(|e| e.size).collect::<Vec<_>>())?;
    for e in &replaced {
        vol.remove(&format!("{}/{}", wave_dir(project), e.file_name))?;
    }
    let mut staged = Vec::with_capacity(files.len());
    for ((file, bytes), number) in files.iter().zip(&converted).zip(targets) {
        let file_name = wave_file_name(number, &sample_name(&file.name));
        vol.write(&format!("{}/{file_name}", wave_dir(project)), bytes)?;
        let ram_bytes = wavefile::os_sample_bytes(bytes).unwrap_or(bytes.len() as u64);
        staged.push(StagedWave { from: None, number, file_name, ram_bytes });
    }
    Ok(staged)
}

/// Delete `names` from `WAVE`, skipping names that are not there.
fn remove_waves(vol: &mut Volume<'_>, project: &str, names: &[String]) -> Result<Vec<String>, DiskError> {
    let dir = wave_dir(project);
    let present: BTreeSet<String> = vol.list(&dir)?.into_iter().filter(|e| !e.is_dir).map(|e| e.name).collect();
    let mut removed = Vec::new();
    for name in names {
        if present.contains(name) && !removed.contains(name) {
            vol.remove(&format!("{dir}/{name}"))?;
            removed.push(name.clone());
        }
    }
    Ok(removed)
}

/// Sample RAM the OS 2.02 has for samples when it holds none: its free count at boot (the Sampling
/// screen's REMAIN TIME 272.7 s at 88 200 bytes a second).
pub const SAMPLE_MEMORY_BYTES: u64 = 24_054_360;
/// Sample RAM the OS takes per sample besides the frames (measured 1 320 bytes; rounded up).
pub const SAMPLE_OVERHEAD_BYTES: u64 = 4096;

/// A project folder's files by kind: patches, samples with their numbers, settings files, and the
/// paths of the rest.
type ProjectParts<'a> = (Vec<PatchFile>, Vec<(u16, AudioFile)>, Vec<&'a ProjectFile>, Vec<String>);

/// The WAV of sample `number` in `project`'s `WAVE` folder (see [`DiskRequest::ReadProjectWave`]).
fn read_project_wave(vol: &Volume<'_>, project: &str, number: u16) -> Result<Option<AudioFile>, DiskError> {
    // A project not on the disk (or without a `WAVE` folder) holds no samples.
    if matches!(vol.list(&wave_dir(project)), Err(fat16::Error::NotFound { .. })) {
        return Ok(None);
    }
    let entries = wave_entries(vol, project)?;
    let of_n: Vec<&WaveEntry> = entries.iter().filter(|e| e.number == number).collect();
    // A link wins over a WAV with the same number, as in the OS.
    if of_n.iter().any(|e| e.link) {
        return Ok(None);
    }
    let Some(e) = of_n.first() else { return Ok(None) };
    let bytes = vol.read(&format!("{}/{}", wave_dir(project), e.file_name))?;
    Ok(Some(AudioFile { name: e.file_name.clone(), bytes }))
}

/// The project folder [`DiskRequest::ReadProjectWave`] reads on a volume of `backing` sent to
/// `project`: the OS's current project when it is on this volume, `project` when the OS's RAM does
/// not say, `None` when the current project is on the other disk.
fn wave_project<'a>(project: &'a str, backing: Backing, current: Option<&'a DiskTarget>) -> Option<&'a str> {
    match current {
        None => Some(project),
        Some(t) if t.backing == backing => Some(&t.project),
        Some(_) => None,
    }
}

/// Split a project folder's files into patches, samples (with their numbers), settings files and
/// the rest.
fn read_project(files: &[ProjectFile]) -> Result<ProjectParts<'_>, DiskError> {
    let (mut patches, mut waves, mut system, mut skipped) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for f in files {
        let (dir, name) = match f.path.rsplit_once('/') {
            Some((dir, name)) => (dir.rsplit('/').next().unwrap_or(dir).to_ascii_lowercase(), name),
            None => (String::new(), f.path.as_str()),
        };
        let ext = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).unwrap_or_default();
        match (dir.as_str(), ext.as_str()) {
            ("patch", "p00") => {
                patches.push(p00::parse(name, &f.bytes).map_err(|e| DiskError::BadProject(format!("{}: {e}", f.path)))?);
            }
            ("wave", "wav" | "aif" | "aiff") => {
                let stem = name.rsplit_once('.').map_or(name, |(s, _)| s);
                let (number, _, _) = parse_wave_name(&format!("{stem}.wav"))
                    .ok_or_else(|| DiskError::BadProject(format!("{}: the name does not start with a sample number", f.path)))?;
                waves.push((number, AudioFile { name: name.to_owned(), bytes: f.bytes.clone() }));
            }
            ("", "s00") => system.push(f),
            _ => skipped.push(f.path.clone()),
        }
    }
    if patches.is_empty() && waves.is_empty() && system.is_empty() {
        return Err(DiskError::BadProject("no Patch/*.p00, Wave/*.wav or *.s00 files".into()));
    }
    let mut numbers = BTreeSet::new();
    if let Some((n, _)) = waves.iter().find(|(n, _)| !numbers.insert(*n)) {
        return Err(DiskError::BadProject(format!("two samples numbered {n:03}")));
    }
    let mut slots = BTreeSet::new();
    if let Some(p) = patches.iter().find(|p| !slots.insert(p.slot)) {
        return Err(DiskError::BadProject(format!("two patches numbered {:03}", p.slot + 1)));
    }
    waves.sort_by_key(|w| w.0);
    Ok((patches, waves, system, skipped))
}

/// Write a project folder into the project (see [`DiskRequest::StageProject`]).
fn stage_project(vol: &mut Volume<'_>, project: &str, layout: &PatchLayout, files: &[ProjectFile]) -> Result<StagedProject, DiskError> {
    let (patches, waves, system, skipped) = read_project(files)?;
    check_batch(waves.iter().map(|(_, f)| f))?;
    let converted = waves
        .iter()
        .map(|(_, f)| wavefile::to_os_wav(&f.bytes).map_err(|error| DiskError::Audio { file: f.name.clone(), error }))
        .collect::<Result<Vec<_>, _>>()?;
    // Sample RAM after Load Project: the new samples and every WAV of `WAVE` they do not replace.
    let numbers: BTreeSet<u16> = waves.iter().map(|w| w.0).collect();
    let entries = wave_entries(vol, project)?;
    let mut ram_needed = 0;
    for e in entries.iter().filter(|e| !e.link && !numbers.contains(&e.number)) {
        let bytes = vol.read(&format!("{}/{}", wave_dir(project), e.file_name))?;
        ram_needed += wavefile::os_sample_bytes(&bytes).unwrap_or(u64::from(e.size)) + SAMPLE_OVERHEAD_BYTES;
    }
    for bytes in &converted {
        ram_needed += wavefile::os_sample_bytes(bytes).unwrap_or(bytes.len() as u64) + SAMPLE_OVERHEAD_BYTES;
    }
    if ram_needed > SAMPLE_MEMORY_BYTES {
        return Err(DiskError::NoSampleMemory { needed: ram_needed, free: SAMPLE_MEMORY_BYTES });
    }
    // Disk space for everything at once, against everything it replaces.
    let mut new: Vec<usize> = converted.iter().map(Vec::len).collect();
    new.extend(patches.iter().map(|p| p00::HEADER.len() + p.body.len()));
    new.extend(system.iter().map(|f| f.bytes.len()));
    let mut freed: Vec<u32> = entries.iter().filter(|e| numbers.contains(&e.number)).map(|e| e.size).collect();
    let slots: BTreeSet<u16> = patches.iter().map(|p| p.slot).collect();
    freed.extend(
        vol.list(&patch_dir(project))?
            .iter()
            .filter(|e| !e.is_dir && synth_state::parse_patch_filename(&e.name).is_some_and(|(s, _)| slots.contains(&s)))
            .map(|e| e.size),
    );
    let root = vol.list(project)?;
    let mut replaced_system = Vec::new();
    for f in &system {
        if let Some(e) = root.iter().find(|e| !e.is_dir && e.name.eq_ignore_ascii_case(&f.path)) {
            freed.push(e.size);
            replaced_system.push(e.name.clone());
        }
    }
    check_space(vol, &new, &freed)?;
    // Keep what the writes below replace or remove, to undo them if the load fails.
    let mut removed = Vec::new();
    let mut keep = |vol: &Volume<'_>, path: String| -> Result<(), DiskError> {
        let bytes = vol.read(&path)?;
        removed.push(ProjectFile { path, bytes });
        Ok(())
    };
    for e in entries.iter().filter(|e| numbers.contains(&e.number)) {
        keep(vol, format!("{}/{}", wave_dir(project), e.file_name))?;
    }
    for e in vol.list(&patch_dir(project))? {
        if !e.is_dir && synth_state::parse_patch_filename(&e.name).is_some_and(|(s, _)| slots.contains(&s)) {
            keep(vol, format!("{}/{}", patch_dir(project), e.name))?;
        }
    }
    for name in &replaced_system {
        keep(vol, format!("{project}/{name}"))?;
    }
    // Write: the checks above make the per-kind checks below pass.
    let audio: Vec<AudioFile> = waves.iter().map(|(_, f)| f.clone()).collect();
    let staged_waves = if audio.is_empty() {
        Vec::new()
    } else {
        stage_waves(vol, project, &audio, &WaveNumbers::Keep(waves.iter().map(|w| w.0).collect()), &BTreeSet::new())?
    };
    let staged_patches = if patches.is_empty() { Vec::new() } else { stage_patches(vol, project, layout, &patches)? };
    for name in &replaced_system {
        vol.remove(&format!("{project}/{name}"))?;
    }
    let mut system_files = Vec::new();
    for f in &system {
        vol.write(&format!("{project}/{}", f.path), &f.bytes)?;
        system_files.push(f.path.clone());
    }
    let written = staged_waves
        .iter()
        .map(|w| format!("{}/{}", wave_dir(project), w.file_name))
        .chain(staged_patches.iter().map(|n| format!("{}/{n}", patch_dir(project))))
        .chain(system_files.iter().map(|n| format!("{project}/{n}")))
        .collect();
    let undo = ProjectUndo { written, removed };
    Ok(StagedProject { patches: staged_patches, waves: staged_waves, system_files, skipped, ram_needed, undo })
}

/// Undo [`stage_project`] (see [`DiskRequest::UnstageProject`]): remove what it wrote (a file
/// already gone is skipped), then write back what it replaced or removed.
fn unstage_project(vol: &mut Volume<'_>, undo: &ProjectUndo) -> Result<(), DiskError> {
    for path in &undo.written {
        match vol.remove(path) {
            Ok(()) | Err(fat16::Error::NotFound { .. }) => {}
            Err(e) => return Err(e.into()),
        }
    }
    for f in &undo.removed {
        vol.write(&f.path, &f.bytes)?;
    }
    Ok(())
}

/// Write `.p00` files into `PATCH` under the OS's name pattern, replacing each number's file.
fn stage_patches(vol: &mut Volume<'_>, project: &str, layout: &PatchLayout, patches: &[PatchFile]) -> Result<Vec<String>, DiskError> {
    let mut files = Vec::with_capacity(patches.len());
    for p in patches {
        if usize::from(p.slot) >= SLOTS {
            return Err(DiskError::BadSlot(p.slot));
        }
        let ram = p.ram_body().ok_or_else(|| DiskError::BadPreset(format!("patch {} has a short body", p.slot + 1)))?;
        let mut bytes = p00::HEADER.to_vec();
        bytes.extend_from_slice(&p.body);
        files.push((p.slot, patch_file_name(p.slot, &layout.name(&ram)), bytes));
    }
    let dir = patch_dir(project);
    let existing = vol.list(&dir)?;
    let slots: BTreeSet<u16> = files.iter().map(|f| f.0).collect();
    let replaced: Vec<&fat16::Entry> = existing
        .iter()
        .filter(|e| !e.is_dir && synth_state::parse_patch_filename(&e.name).is_some_and(|(s, _)| slots.contains(&s)))
        .collect();
    let sizes: Vec<usize> = files.iter().map(|f| f.2.len()).collect();
    check_space(vol, &sizes, &replaced.iter().map(|e| e.size).collect::<Vec<_>>())?;
    for e in replaced {
        vol.remove(&format!("{dir}/{}", e.name))?;
    }
    for (_, name, bytes) in &files {
        vol.write(&format!("{dir}/{name}"), bytes)?;
    }
    Ok(files.into_iter().map(|f| f.1).collect())
}

/// The samples the OS holds in sample RAM, as far as the disk operations care.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct SampleRam {
    /// Their wave numbers.
    numbers: BTreeSet<u16>,
    /// Those with changes not saved to the disk.
    edited: BTreeSet<u16>,
}

/// Sort `used` wave numbers into the files of the WAVs on the disk, and the numbers whose sample
/// is unsaved (in sample RAM only, or edited since it was saved) or nowhere. Links to preset waves
/// are none of these: a load finds the same presets.
fn collect_waves(
    vol: &Volume<'_>,
    project: &str,
    used: &BTreeSet<u16>,
    ram: &SampleRam,
    export: &mut Export,
    include_files: bool,
) -> Result<(), DiskError> {
    let entries = wave_entries(vol, project)?;
    for &n in used {
        // A link wins over a WAV with the same number, as in the OS.
        let of_n: Vec<&WaveEntry> = entries.iter().filter(|e| e.number == n).collect();
        if of_n.iter().any(|e| e.link) {
            continue;
        }
        if ram.edited.contains(&n) {
            export.unsaved_waves.push(n);
        } else if let Some(e) = of_n.first() {
            if include_files {
                let bytes = vol.read(&format!("{}/{}", wave_dir(project), e.file_name))?;
                export.files.push(ProjectFile { path: format!("{PRJ_WAVE}/{}", e.file_name), bytes });
            }
        } else if ram.numbers.contains(&n) {
            export.unsaved_waves.push(n);
        } else {
            export.missing_waves.push(n);
        }
    }
    Ok(())
}

/// One patch (RAM layout) as a preset folder.
fn export_patch(
    vol: &Volume<'_>,
    project: &str,
    layout: &PatchLayout,
    body: &[u8; BODY_LEN],
    name: Option<&str>,
    ram: &SampleRam,
) -> Result<Export, DiskError> {
    let own = layout.name(body);
    let name = name.map_or(own.as_str(), str::trim_end);
    let mut export = Export::default();
    export.files.push(ProjectFile { path: format!("{PRJ_PATCH}/{}", patch_file_name(0, name)), bytes: p00::slot_to_file(body) });
    collect_waves(vol, project, &layout.used_waves(body), ram, &mut export, true)?;
    finish_export(export)
}

/// The whole project: the 512 slots (RAM layout), the `WAVE` folder and the `.s00` files.
fn export_project(
    vol: &Volume<'_>,
    project: &str,
    layout: &PatchLayout,
    slots: &[[u8; BODY_LEN]],
    ram: &SampleRam,
) -> Result<Export, DiskError> {
    let mut export = Export::default();
    let mut used = BTreeSet::new();
    for (slot, body) in slots.iter().enumerate() {
        let name = patch_file_name(slot as u16, &layout.name(body));
        // As in RAM: no PATCH Write marker is added, the slot is saved as the OS holds it.
        let mut bytes = p00::HEADER.to_vec();
        bytes.extend_from_slice(&p00::ram_to_file(body));
        export.files.push(ProjectFile { path: format!("{PRJ_PATCH}/{name}"), bytes });
        used.extend(layout.used_waves(body));
    }
    let waves = wave_dir(project);
    for e in vol.list(&waves)? {
        if !e.is_dir {
            let bytes = vol.read(&format!("{waves}/{}", e.name))?;
            export.files.push(ProjectFile { path: format!("{PRJ_WAVE}/{}", e.name), bytes });
        }
    }
    for e in vol.list(project)? {
        if !e.is_dir && e.name.to_ascii_lowercase().ends_with(".s00") {
            let bytes = vol.read(&format!("{project}/{}", e.name))?;
            export.files.push(ProjectFile { path: e.name, bytes });
        }
    }
    collect_waves(vol, project, &used, ram, &mut export, false)?;
    finish_export(export)
}

/// A preset's patch body (RAM layout) and its samples with the numbers their names give.
pub(crate) type Preset = ([u8; BODY_LEN], Vec<(u16, AudioFile)>);

/// A preset folder's patch (RAM layout, from its first `Patch/*.p00`) and samples with the numbers
/// their names give.
fn read_preset(files: &[ProjectFile]) -> Result<Preset, DiskError> {
    let split = |f: &ProjectFile| -> Option<(String, String)> {
        let (dir, name) = f.path.rsplit_once('/')?;
        let dir = dir.rsplit('/').next().unwrap_or(dir);
        Some((dir.to_ascii_lowercase(), name.to_owned()))
    };
    let mut patches: Vec<(String, &ProjectFile)> = files
        .iter()
        .filter_map(|f| split(f).filter(|(d, n)| d == "patch" && n.to_ascii_lowercase().ends_with(".p00")).map(|(_, n)| (n, f)))
        .collect();
    patches.sort_by(|a, b| a.0.cmp(&b.0));
    let (name, file) = patches.first().ok_or_else(|| DiskError::BadPreset("no Patch/*.p00 file".into()))?;
    let patch = p00::parse(name, &file.bytes).map_err(|e| DiskError::BadPreset(format!("{name}: {e}")))?;
    let body = patch.ram_body().ok_or_else(|| DiskError::BadPreset(format!("{name}: short body")))?;
    let mut waves = Vec::new();
    for f in files {
        let Some((dir, name)) = split(f) else { continue };
        if dir != "wave" {
            continue;
        }
        let audio = Path::new(&name)
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| ["wav", "aif", "aiff"].iter().any(|x| e.eq_ignore_ascii_case(x)));
        if !audio {
            continue;
        }
        let number = parse_wave_name(&format!("{}.wav", name.rsplit_once('.').map_or(name.as_str(), |(s, _)| s)))
            .map(|(n, _, _)| n)
            .ok_or_else(|| DiskError::BadPreset(format!("{name}: the name does not start with a sample number")))?;
        waves.push((number, AudioFile { name, bytes: f.bytes.clone() }));
    }
    waves.sort_by_key(|w| w.0);
    Ok((body, waves))
}

/// A preset folder's patch (RAM layout) and the samples it plays, with the numbers their names
/// give, in number order. Fails when the patch plays a user sample the folder lacks.
pub(crate) fn preset_parts(layout: &PatchLayout, files: &[ProjectFile]) -> Result<Preset, DiskError> {
    let (body, waves) = read_preset(files)?;
    // Only the samples the patch plays are staged; a folder may carry more.
    let used = layout.used_waves(&body);
    let waves: Vec<(u16, AudioFile)> = waves.into_iter().filter(|(n, _)| used.contains(n)).collect();
    // A user sample the folder lacks would play whatever this disk has at that number. Numbers
    // below the user range are taken for preset links, which every disk has.
    let have: BTreeSet<u16> = waves.iter().map(|w| w.0).collect();
    let lacking: Vec<u16> = used.iter().copied().filter(|n| *n >= FIRST_USER_WAVE && !have.contains(n)).collect();
    if !lacking.is_empty() {
        return Err(DiskError::MissingWaves(lacking));
    }
    Ok((body, waves))
}

/// Stage a preset's samples at free numbers and point its patch at them. Returns the patch to put
/// into the slot, the staged samples, and how many oscillators were changed.
fn load_preset(
    vol: &mut Volume<'_>,
    project: &str,
    layout: &PatchLayout,
    files: &[ProjectFile],
    in_ram: &BTreeSet<u16>,
) -> Result<([u8; BODY_LEN], Vec<StagedWave>, usize), DiskError> {
    let (mut body, waves) = preset_parts(layout, files)?;
    let audio: Vec<AudioFile> = waves.iter().map(|(_, f)| f.clone()).collect();
    let mut staged = stage_waves(vol, project, &audio, &WaveNumbers::NextFree, in_ram)?;
    let mut map = BTreeMap::new();
    for (s, (from, _)) in staged.iter_mut().zip(&waves) {
        s.from = Some(*from);
        map.insert(*from, s.number);
    }
    let remapped = layout.remap_waves(&mut body, &map);
    Ok((body, staged, remapped))
}

// ---------------------------------------------------------------------------------------------
// Running against the machine
// ---------------------------------------------------------------------------------------------

/// Watches the NAND's and the card's command counters, to tell when the OS has left a volume
/// alone long enough.
#[derive(Clone, Copy, Debug)]
pub struct QuietGate {
    /// NAND data-port cycles (commands, addresses, data) seen so far.
    activity: u64,
    /// The machine cycle at which `activity` last changed.
    since: u64,
    /// The card's ATA commands seen so far (`u64::MAX` with no card), and when that last changed.
    card: u64,
    card_since: u64,
}

impl QuietGate {
    /// A gate that counts the disk as busy until [`QUIET_MS`] after `m`'s current cycle.
    #[must_use]
    pub fn new(m: &Machine) -> Self {
        Self { activity: activity(m), since: m.cycles, card: card_activity(m), card_since: m.cycles }
    }

    /// Note the NAND's and the card's counters; call once per chunk.
    pub fn observe(&mut self, m: &Machine) {
        let now = activity(m);
        if now != self.activity {
            self.activity = now;
            self.since = m.cycles;
        }
        let card = card_activity(m);
        if card != self.card {
            self.card = card;
            self.card_since = m.cycles;
        }
    }

    /// Whether the internal disk is idle and has seen no command for [`QUIET_MS`].
    #[must_use]
    pub fn is_quiet(&self, m: &Machine) -> bool {
        activity(m) == self.activity
            && m.cycles.saturating_sub(self.since) >= QUIET_CYCLES
            && m.board.nand.as_ref().is_some_and(machine::nand::Nand::is_idle)
    }

    /// Whether the volume of `backing` is idle and has seen no command for [`QUIET_MS`].
    #[must_use]
    pub fn is_quiet_on(&self, m: &Machine, backing: Backing) -> bool {
        match backing {
            Backing::InternalNand => self.is_quiet(m),
            Backing::Card => {
                card_activity(m) == self.card
                    && m.cycles.saturating_sub(self.card_since) >= QUIET_CYCLES
                    && m.card().is_some()
                    && !m.card_busy()
            }
        }
    }
}

/// The NAND data-port cycles so far; any command, address or data transfer changes it.
fn activity(m: &Machine) -> u64 {
    m.board.nand_stats.reads + m.board.nand_stats.writes
}

/// The card's ATA commands so far (any read or write starts one); `u64::MAX` with no card, so an
/// insert or eject counts as activity too.
fn card_activity(m: &Machine) -> u64 {
    m.card().map_or(u64::MAX, |c| c.commands)
}

/// The NAND's and the card's activity counters together: either changes when the OS touches its
/// disk.
pub(crate) fn volume_activity(m: &Machine) -> (u64, u64) {
    (activity(m), card_activity(m))
}

/// The activity counter of `backing`'s volume.
fn backing_activity(m: &Machine, backing: Backing) -> u64 {
    match backing {
        Backing::InternalNand => activity(m),
        Backing::Card => card_activity(m),
    }
}

/// Where a FAT16 volume lives. Each backing knows how to copy its volume out of the machine and
/// put a changed one back; the operations above work on any of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Backing {
    /// The internal disk: FAT16 inside the machine's NAND array, as `SmartMedia`.
    InternalNand,
    /// The card in the PC card slot: a FAT16 image held by the machine (see [`machine::pccard`]).
    Card,
}

/// A project folder on a volume: the volume's backing and the folder's path in it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskTarget {
    pub backing: Backing,
    /// The `.prj` folder, `/`-separated from the volume's root (`INTERNAL.PRJ`).
    pub project: String,
}

impl DiskTarget {
    /// The OS's internal project on the internal disk.
    #[must_use]
    pub fn internal() -> Self {
        Self { backing: Backing::InternalNand, project: INTERNAL_PROJECT.to_owned() }
    }

    /// The project folder `name` at the card's root (`Name.prj`; `.prj` is added when missing).
    #[must_use]
    pub fn card(name: &str) -> Self {
        let project = if name.to_ascii_lowercase().ends_with(".prj") { name.to_owned() } else { format!("{name}.prj") };
        Self { backing: Backing::Card, project }
    }

    /// The project's name without `.prj` (`Internal`, `My Song`).
    #[must_use]
    pub fn name(&self) -> &str {
        let name = self.project.rsplit('/').next().unwrap_or(&self.project);
        name.rsplit_once('.').filter(|(_, ext)| ext.eq_ignore_ascii_case("prj")).map_or(name, |(stem, _)| stem)
    }
}

/// Where the OS 2.02 keeps the path of its current project in its RAM (`xt_ram`): a NUL-ended
/// string such as `A:\Internal.prj\` (A: the internal disk, C: the card). Found by watching it
/// follow Save Project onto the card and Load Project; the screens show it as `Current: Int:\...`.
pub const CURRENT_PROJECT_ADDR: usize = 0x01CE_0348;

/// The project the OS has current, read from its RAM (see [`CURRENT_PROJECT_ADDR`]). `None` when
/// the V-Synth OS is not running or the RAM there holds no project path.
#[must_use]
pub fn current_project(m: &Machine) -> Option<DiskTarget> {
    if !synth_state::is_vsynth_os_active(m) {
        return None;
    }
    parse_current(m.board.xt_ram.get(CURRENT_PROJECT_ADDR..CURRENT_PROJECT_ADDR + 128)?)
}

/// The project in a NUL-ended OS path such as `C:\My Song.prj\`.
fn parse_current(raw: &[u8]) -> Option<DiskTarget> {
    let len = raw.iter().position(|&b| b == 0)?;
    let path = std::str::from_utf8(&raw[..len]).ok()?;
    let backing = match path.get(..3)? {
        "A:\\" => Backing::InternalNand,
        "C:\\" => Backing::Card,
        _ => return None,
    };
    let project = path[3..].strip_suffix('\\')?;
    let valid = !project.is_empty()
        && !project.contains('\\')
        && project.to_ascii_lowercase().ends_with(".prj")
        && project.bytes().all(|b| b.is_ascii_graphic() || b == b' ');
    if !valid {
        return None;
    }
    // The internal project under the name the disk code uses for it.
    if backing == Backing::InternalNand && project.eq_ignore_ascii_case(INTERNAL_PROJECT) {
        return Some(DiskTarget::internal());
    }
    Some(DiskTarget { backing, project: project.to_owned() })
}

/// A backing's volume as copied out of the machine (on the worker).
enum VolumeCopy {
    Nand { raw: Vec<u8>, geometry: ssfdc::Geometry },
    /// The card's image, copied out in slices ([`CardCopy`]), with a hash of each block taken on
    /// the helper thread before the edit, to find what changed.
    Card { image: Vec<u8> },
}

impl VolumeCopy {
    /// Copy the volume of `backing` out of `m`.
    fn take(m: &Machine, backing: Backing) -> Result<Self, DiskError> {
        match backing {
            Backing::InternalNand => {
                let nand = m.board.nand.as_ref().ok_or(DiskError::NoDisk)?;
                let geometry = setup::nand_geometry(nand.raw().len()).ok_or(DiskError::NoDisk)?;
                Ok(Self::Nand { raw: nand.raw().to_vec(), geometry })
            }
            // Copied in slices by `CardCopy`, never in one go on the worker.
            Backing::Card => Err(DiskError::Internal),
        }
    }

    /// The FAT16 image (on the helper thread).
    fn image(&self) -> Result<Vec<u8>, DiskError> {
        match self {
            Self::Nand { raw, geometry } => {
                ssfdc::read_logical(raw, *geometry).map(|(image, _)| image).map_err(|e| DiskError::Nand(e.to_string()))
            }
            // The image is edited in place (see `run`).
            Self::Card { .. } => Err(DiskError::Internal),
        }
    }

    /// Encode a changed image back into the backing's form (on the helper thread). `None` when no
    /// stored byte changes.
    fn encode(self, image: &[u8]) -> Result<Option<VolumeChange>, DiskError> {
        match self {
            Self::Nand { mut raw, geometry } => match ssfdc::write_logical_in_place(&mut raw, geometry, image) {
                Ok(0) => Ok(None),
                Ok(_) => Ok(Some(VolumeChange::Nand(raw))),
                Err(e) => Err(DiskError::Nand(e.to_string())),
            },
            Self::Card { .. } => Err(DiskError::Internal),
        }
    }
}

/// A changed volume, to be put back into the machine.
enum VolumeChange {
    /// The whole re-encoded NAND array; only the changed blocks differ from the copy.
    Nand(Vec<u8>),
    /// The card's changed blocks, as runs of whole sectors.
    Card(Vec<machine::pccard::CardWrite>),
}

impl VolumeChange {
    /// Put the change into `m`. Returns `false` (and changes nothing) when the backing is not in a
    /// state to take it.
    fn apply(&self, m: &mut Machine) -> bool {
        match self {
            Self::Nand(raw) => match m.board.nand.as_mut().and_then(machine::nand::Nand::raw_mut_if_idle) {
                Some(dst) if dst.len() == raw.len() => {
                    dst.copy_from_slice(raw);
                    true
                }
                _ => false,
            },
            Self::Card(runs) => {
                // All or nothing: a card that is gone or mid-transfer takes none of it.
                let size = m.card().map_or(0, |c| c.image().len() as u64);
                if m.card_busy() || runs.iter().any(|r| r.offset + r.data.len() as u64 > size) {
                    return false;
                }
                runs.iter().all(|r| m.write_card(r.offset, &r.data))
            }
        }
    }
}

/// Bytes per block the card's change is found in (and written back in).
const CARD_BLOCK: usize = 4096;
/// Bytes of the card's image the worker copies per poll: about 1.5 ms of copying.
const CARD_SLICE: usize = 16 << 20;

/// A 64-bit hash of each [`CARD_BLOCK`] of `image`.
fn block_hashes(image: &[u8]) -> Vec<u64> {
    image
        .chunks(CARD_BLOCK)
        .map(|block| {
            let mut h: u64 = 0xCBF2_9CE4_8422_2325 ^ block.len() as u64;
            for w in block.chunks(8) {
                let mut word = [0u8; 8];
                word[..w.len()].copy_from_slice(w);
                h = (h ^ u64::from_le_bytes(word)).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
            }
            h ^ (h >> 31)
        })
        .collect()
}

/// The blocks of `image` whose hash differs from `before`, as runs of adjacent blocks.
fn changed_runs(image: &[u8], before: &[u64]) -> Vec<machine::pccard::CardWrite> {
    let after = block_hashes(image);
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (i, (a, b)) in after.iter().zip(before).enumerate() {
        if a != b {
            match runs.last_mut() {
                Some((_, end)) if *end == i => *end += 1,
                _ => runs.push((i, i + 1)),
            }
        }
    }
    runs.into_iter()
        .map(|(a, b)| {
            let (lo, hi) = (a * CARD_BLOCK, (b * CARD_BLOCK).min(image.len()));
            machine::pccard::CardWrite { offset: lo as u64, data: image[lo..hi].to_vec() }
        })
        .collect()
}

/// The card's image being copied out of the machine, a slice per poll, while the card stays quiet.
struct CardCopy {
    image: Vec<u8>,
    /// The card's size when the copy started.
    size: usize,
    /// The card's command count when the copy started: any command since makes it stale.
    activity: u64,
}

impl CardCopy {
    fn new(m: &Machine) -> Result<Self, DiskError> {
        let card = m.card().ok_or(DiskError::NoCard)?;
        let size = card.image().len();
        Ok(Self { image: Vec::with_capacity(size), size, activity: card_activity(m) })
    }

    /// Copy the next slice. `Some(true)` when the copy is whole, `None` when it went stale (the OS
    /// touched the card, or it was ejected or replaced).
    fn step(&mut self, m: &Machine) -> Option<bool> {
        let card = m.card()?;
        let src = card.image();
        if card_activity(m) != self.activity || src.len() != self.size {
            return None;
        }
        let at = self.image.len();
        let end = (at + CARD_SLICE).min(src.len());
        self.image.extend_from_slice(&src[at..end]);
        Some(end == src.len())
    }
}

/// What a job needs from RAM, copied when it starts.
struct RamView {
    layout: PatchLayout,
    ram: SampleRam,
    /// The patch an export saves.
    patch: Option<[u8; BODY_LEN]>,
    /// All 512 slots, for a project export.
    slots: Vec<[u8; BODY_LEN]>,
    /// The project the OS has current.
    current: Option<DiskTarget>,
    /// The OS's count of free sample RAM.
    sample_free: Option<u64>,
}

/// What a helper thread returns.
struct Outcome {
    result: DiskResult,
    /// The changed volume, when the request changed it.
    change: Option<VolumeChange>,
    /// A patch to write into a slot and select.
    slot: Option<(u16, [u8; BODY_LEN])>,
}

impl Outcome {
    fn failed(e: DiskError) -> Self {
        Self { result: Err(e), change: None, slot: None }
    }
}

/// A started helper thread and the NAND activity count when its copy was taken.
struct Job {
    handle: JoinHandle<()>,
    rx: mpsc::Receiver<Outcome>,
    activity: u64,
    backing: Backing,
}

/// A request being worked on.
struct Running {
    target: DiskTarget,
    request: DiskRequest,
    deadline: Instant,
    job: Option<Job>,
    /// The card's image being copied out, for a request on the card.
    card: Option<CardCopy>,
}

/// A finished request, for the worker to publish.
#[derive(Debug)]
pub struct Finished {
    pub result: DiskResult,
    /// The slot [`DiskRequest::LoadPreset`] wrote, to be selected so the OS plays it.
    pub select: Option<u16>,
}

/// Runs [`DiskRequest`]s against a machine, one at a time, between chunks (see the module docs).
/// A request that fails leaves the volume and the machine as they were.
pub struct DiskWorker {
    gate: Option<QuietGate>,
    queue: VecDeque<(DiskTarget, DiskRequest)>,
    running: Option<Running>,
}

impl Default for DiskWorker {
    fn default() -> Self {
        Self::new()
    }
}

impl DiskWorker {
    #[must_use]
    pub const fn new() -> Self {
        Self { gate: None, queue: VecDeque::new(), running: None }
    }

    /// Queue a request on the project at `target`; it runs after those before it.
    pub fn submit(&mut self, target: DiskTarget, request: DiskRequest) {
        self.queue.push_back((target, request));
    }

    /// Whether a request is queued or running.
    #[must_use]
    pub fn is_busy(&self) -> bool {
        self.running.is_some() || !self.queue.is_empty()
    }

    /// Advance: watch the NAND, start the next request once the disk is quiet, apply a finished
    /// one. Call between chunks; returns a request that finished. Cheap when nothing is queued.
    pub fn poll(&mut self, m: &mut Machine) -> Option<Finished> {
        match self.gate.as_mut() {
            Some(gate) => gate.observe(m),
            None => self.gate = Some(QuietGate::new(m)),
        }
        if self.running.is_none() {
            let (target, request) = self.queue.pop_front()?;
            self.running = Some(Running { target, request, deadline: Instant::now() + TIMEOUT, job: None, card: None });
        }
        let gate = self.gate?;
        let running = self.running.as_mut()?;
        if let Some(job) = &running.job {
            let outcome = match job.rx.try_recv() {
                Ok(outcome) => outcome,
                Err(mpsc::TryRecvError::Empty) => return None,
                Err(mpsc::TryRecvError::Disconnected) => Outcome::failed(DiskError::Internal),
            };
            let job = running.job.take()?;
            let _ = job.handle.join();
            if let (Ok(_), Some(change)) = (&outcome.result, &outcome.change) {
                // The copy is stale if the OS touched the NAND since: start over from a new one.
                if backing_activity(m, job.backing) != job.activity || !gate.is_quiet_on(m, job.backing) || !change.apply(m) {
                    return self.expire();
                }
            }
            let mut select = None;
            if let (Ok(_), Some((slot, body))) = (&outcome.result, outcome.slot)
                && synth_state::write_user_slot(&mut m.board.xt_ram, usize::from(slot), &body)
            {
                select = Some(slot);
            }
            self.running = None;
            return Some(Finished { result: outcome.result, select });
        }
        if let Some(done) = self.expire() {
            return Some(done);
        }
        let running = self.running.as_mut()?;
        if !gate.is_quiet_on(m, running.target.backing) {
            return None;
        }
        // The card's image comes out a slice per poll; the OS touching the card starts it over.
        let card = if running.target.backing == Backing::Card {
            if running.card.is_none() {
                match CardCopy::new(m) {
                    Ok(copy) => running.card = Some(copy),
                    Err(e) => {
                        self.running = None;
                        return Some(Finished { result: Err(e), select: None });
                    }
                }
            }
            match running.card.as_mut()?.step(m) {
                Some(true) => running.card.take(),
                Some(false) => return None,
                None => {
                    running.card = None;
                    return None;
                }
            }
        } else {
            None
        };
        match start(m, &running.target, &running.request, card) {
            Ok(job) => {
                running.job = Some(job);
                None
            }
            Err(e) => {
                self.running = None;
                Some(Finished { result: Err(e), select: None })
            }
        }
    }

    /// Fail the running request with [`DiskError::Busy`] once its time is up.
    fn expire(&mut self) -> Option<Finished> {
        if Instant::now() < self.running.as_ref()?.deadline {
            return None;
        }
        self.running = None;
        Some(Finished { result: Err(DiskError::Busy), select: None })
    }
}

/// Copy what `request` needs from the machine and start its helper thread.
fn start(m: &Machine, target: &DiskTarget, request: &DiskRequest, card: Option<CardCopy>) -> Result<Job, DiskError> {
    if !synth_state::is_vsynth_os_active(m) {
        return Err(DiskError::NotVSynth);
    }
    let layout = PatchLayout::from_xt_ram(&m.board.xt_ram).ok_or(DiskError::NotVSynth)?;
    let xt = &m.board.xt_ram;
    let patch = match request {
        DiskRequest::ExportPatch { source: PatchSource::EditBuffer, .. } => synth_state::edit_buffer(xt),
        DiskRequest::ExportPatch { source: PatchSource::Slot(n), .. } => {
            Some(synth_state::user_slot(xt, usize::from(*n)).ok_or(DiskError::BadSlot(*n))?)
        }
        _ => None,
    };
    if let DiskRequest::LoadPreset { slot, .. } = request
        && usize::from(*slot) >= SLOTS
    {
        return Err(DiskError::BadSlot(*slot));
    }
    let slots = match request {
        DiskRequest::ExportProject => {
            (0..SLOTS).map(|s| synth_state::user_slot(xt, s)).collect::<Option<Vec<_>>>().ok_or(DiskError::NotVSynth)?
        }
        _ => Vec::new(),
    };
    let samples = synth_state::user_samples(&m.board.sdram);
    let ram = SampleRam {
        numbers: samples.iter().map(|s| s.number).collect(),
        edited: samples.iter().filter(|s| s.edited).map(|s| s.number).collect(),
    };
    let sample_free = synth_state::sample_memory_free(xt);
    let view = RamView { layout, ram, patch, slots, current: current_project(m), sample_free };
    let (copy, activity) = match card {
        Some(card) => (VolumeCopy::Card { image: card.image }, card.activity),
        None => (VolumeCopy::take(m, target.backing)?, activity(m)),
    };
    let (project, request) = (target.project.clone(), request.clone());
    let (tx, rx) = mpsc::channel();
    let handle = std::thread::Builder::new()
        .name("vxt-disk".into())
        .spawn(move || {
            let _ = tx.send(run(&project, &request, copy, &view));
        })
        .map_err(|_| DiskError::Internal)?;
    Ok(Job { handle, rx, activity, backing: target.backing })
}

/// Run `request` on a copy of the volume (on the helper thread).
fn run(project: &str, request: &DiskRequest, copy: VolumeCopy, view: &RamView) -> Outcome {
    let writes = matches!(
        request,
        DiskRequest::StageWaves { .. }
            | DiskRequest::StagePatches(_)
            | DiskRequest::LoadPreset { .. }
            | DiskRequest::RemoveWaves(_)
            | DiskRequest::StageProject(_)
            | DiskRequest::UnstageProject(_)
    );
    let backing = match copy {
        VolumeCopy::Nand { .. } => Backing::InternalNand,
        VolumeCopy::Card { .. } => Backing::Card,
    };
    let project = match request {
        DiskRequest::ReadProjectWave { .. } => match wave_project(project, backing, view.current.as_ref()) {
            Some(project) => project,
            None => return Outcome { result: Ok(DiskReply::ProjectWave(None)), change: None, slot: None },
        },
        _ => project,
    };
    if let VolumeCopy::Card { mut image } = copy {
        // Hashes of the blocks before the edit find what it changed without a second copy.
        let before = if writes { block_hashes(&image) } else { Vec::new() };
        let mut slot = None;
        let result = match Volume::open(&mut image) {
            Ok(mut vol) => apply(&mut vol, project, request, view, &mut slot),
            Err(e) => Err(e.into()),
        }
        .map_err(|e| e.on(Backing::Card));
        if result.is_err() || !writes {
            return Outcome { result, change: None, slot: None };
        }
        let runs = changed_runs(&image, &before);
        let change = (!runs.is_empty()).then_some(VolumeChange::Card(runs));
        return Outcome { result, change, slot };
    }
    let mut image = match copy.image() {
        Ok(image) => image,
        Err(e) => return Outcome::failed(e),
    };
    let mut slot = None;
    let result = match Volume::open(&mut image) {
        Ok(mut vol) => apply(&mut vol, project, request, view, &mut slot),
        Err(e) => Err(e.into()),
    };
    if result.is_err() || !writes {
        return Outcome { result, change: None, slot: None };
    }
    match copy.encode(&image) {
        Ok(change) => Outcome { result, change, slot },
        Err(e) => Outcome::failed(e),
    }
}

/// The FAT16 part of `request`, on the project folder `project`.
fn apply(
    vol: &mut Volume<'_>,
    project: &str,
    request: &DiskRequest,
    view: &RamView,
    slot_out: &mut Option<(u16, [u8; BODY_LEN])>,
) -> DiskResult {
    match request {
        DiskRequest::Info => disk_info(vol, project).map(|info| DiskReply::Info(DiskInfo { current: view.current.clone(), sample_free: view.sample_free, ..info })),
        DiskRequest::StageWaves { files, numbers } => {
            stage_waves(vol, project, files, numbers, &view.ram.numbers).map(DiskReply::WavesStaged)
        }
        DiskRequest::StagePatches(patches) => stage_patches(vol, project, &view.layout, patches).map(DiskReply::PatchesStaged),
        DiskRequest::ExportPatch { name, .. } => {
            let body = view.patch.as_ref().ok_or(DiskError::Internal)?;
            export_patch(vol, project, &view.layout, body, name.as_deref(), &view.ram).map(DiskReply::Exported)
        }
        DiskRequest::ExportProject => {
            export_project(vol, project, &view.layout, &view.slots, &view.ram).map(DiskReply::Exported)
        }
        DiskRequest::LoadPreset { files, slot } => {
            let (body, waves, remapped) = load_preset(vol, project, &view.layout, files, &view.ram.numbers)?;
            *slot_out = Some((*slot, body));
            Ok(DiskReply::PresetLoaded { slot: *slot, waves, remapped })
        }
        DiskRequest::RemoveWaves(names) => remove_waves(vol, project, names).map(DiskReply::WavesRemoved),
        DiskRequest::StageProject(files) => stage_project(vol, project, &view.layout, files).map(DiskReply::ProjectStaged),
        DiskRequest::UnstageProject(undo) => unstage_project(vol, undo).map(|()| DiskReply::ProjectUnstaged),
        DiskRequest::ReadProjectWave { number } => read_project_wave(vol, project, *number).map(DiskReply::ProjectWave),
    }
}

#[cfg(test)]
mod tests;
