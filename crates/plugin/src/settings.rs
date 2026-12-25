//! The settings a new instance starts from: the skin, the backlight, the buffer, DAW sync, the 3D
//! background and the window's scale for each skin.
//!
//! They are kept in `settings.txt` in the application support folder, as `key = value` lines like
//! `config.txt`:
//!
//! ```text
//! skin = lcd
//! backlight = amber
//! buffer = low
//! daw-sync = off
//! 3d-background = on
//! hd-scale = 0.75
//! scale-lcd = 0.6666667
//! ```
//!
//! A missing key, or a value that can't be read, falls back to the built-in default for that key
//! alone. A project's own values override these for its instance, and loading one never writes
//! the file: only a change the user makes in the editor does ([`Global::remember`]). Instances
//! already open keep their own settings.
//!
//! `hd-scale` is over the HD skin's 1280 × 960 canvas. Files from before it have `scale-hd`, over
//! the 640 × 480 screen the skin had: it is read at half, so the window keeps its size.

use std::fs;
use std::path::{Path, PathBuf};

use crate::buffer::Buffer;
use crate::config;
use crate::skin::layout::{Backlight, SkinMode};
use crate::window_scale;

/// The file's name in the application support folder.
pub const FILE: &str = "settings.txt";

/// The global settings, with the built-in defaults for what the file does not say.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub skin: SkinMode,
    pub backlight: Backlight,
    pub buffer: Buffer,
    pub daw_sync: bool,
    /// The HD skin's 3D background behind the native editors.
    pub bg3d: bool,
    /// The window's scale over each skin's design size (see `window_scale`).
    pub scale_hd: f32,
    pub scale_lcd: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            skin: SkinMode::default(),
            backlight: Backlight::default(),
            buffer: Buffer::DEFAULT,
            daw_sync: true,
            bg3d: true,
            scale_hd: window_scale::default_scale(SkinMode::Hd),
            scale_lcd: window_scale::default_scale(SkinMode::Lcd),
        }
    }
}

impl Settings {
    /// The settings in `text`, key by key, with the defaults for missing or unreadable values.
    #[must_use]
    pub fn parse(text: &str) -> Self {
        let defaults = Self::default();
        let value = |key| config::line_value(text, key);
        Self {
            skin: value("skin")
                .and_then(SkinMode::from_name)
                .unwrap_or(defaults.skin),
            backlight: value("backlight")
                .and_then(Backlight::from_name)
                .unwrap_or(defaults.backlight),
            buffer: value("buffer")
                .and_then(Buffer::from_name)
                .unwrap_or(defaults.buffer),
            daw_sync: value("daw-sync")
                .and_then(parse_on_off)
                .unwrap_or(defaults.daw_sync),
            bg3d: value("3d-background")
                .and_then(parse_on_off)
                .unwrap_or(defaults.bg3d),
            scale_hd: value("hd-scale")
                .and_then(|v| parse_scale(v, SkinMode::Hd))
                .or_else(|| value("scale-hd").and_then(|v| parse_scale(v, SkinMode::Lcd)).map(|old| old / 2.0))
                .unwrap_or(defaults.scale_hd),
            scale_lcd: value("scale-lcd")
                .and_then(|v| parse_scale(v, SkinMode::Lcd))
                .unwrap_or(defaults.scale_lcd),
        }
    }

    /// The settings in `dir`'s file; the defaults without a folder or a readable file.
    #[must_use]
    pub fn load(dir: Option<&Path>) -> Self {
        dir.and_then(|dir| fs::read_to_string(dir.join(FILE)).ok())
            .map_or_else(Self::default, |text| Self::parse(&text))
    }

    /// The window scale for `skin`.
    #[must_use]
    pub const fn scale(&self, skin: SkinMode) -> f32 {
        match skin {
            SkinMode::Hd => self.scale_hd,
            SkinMode::Lcd => self.scale_lcd,
        }
    }
}

fn parse_on_off(value: &str) -> Option<bool> {
    match value.to_ascii_lowercase().as_str() {
        "on" => Some(true),
        "off" => Some(false),
        _ => None,
    }
}

/// A scale in `skin`'s range. The old `scale-hd` key is read in the LCD range: that was the HD
/// screen's range before its canvas doubled.
fn parse_scale(value: &str, skin: SkinMode) -> Option<f32> {
    let (min, max) = window_scale::scale_range(crate::editor_size(skin));
    value.parse::<f32>().ok().filter(|scale| (min..=max).contains(scale))
}

/// One setting the user changed in the editor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Change {
    Skin(SkinMode),
    Backlight(Backlight),
    Buffer(Buffer),
    DawSync(bool),
    Bg3d(bool),
    /// The window scale the grip left `SkinMode`'s window at.
    Scale(SkinMode, f32),
}

impl Change {
    /// The change as its key and value in the file.
    fn line(self) -> (&'static str, String) {
        match self {
            Self::Skin(skin) => ("skin", skin.name().to_owned()),
            Self::Backlight(backlight) => ("backlight", backlight.name().to_owned()),
            Self::Buffer(buffer) => ("buffer", buffer.name().to_owned()),
            Self::DawSync(on) => ("daw-sync", (if on { "on" } else { "off" }).to_owned()),
            Self::Bg3d(on) => ("3d-background", (if on { "on" } else { "off" }).to_owned()),
            // The shortest text that reads back as the same `f32`, so the window opens at the
            // very size it had.
            Self::Scale(SkinMode::Hd, scale) => ("hd-scale", format!("{scale}")),
            Self::Scale(SkinMode::Lcd, scale) => ("scale-lcd", format!("{scale}")),
        }
    }
}

/// Set `change`'s line in `dir`'s file, keeping every other line, and replace the file atomically.
///
/// # Errors
/// Any I/O error from creating the folder or writing the file.
pub fn save(dir: &Path, change: Change) -> std::io::Result<()> {
    // A missing or unreadable file is treated as empty.
    let old = fs::read_to_string(dir.join(FILE)).unwrap_or_default();
    let (key, value) = change.line();
    config::write_atomic(dir, FILE, &config::with_line(&old, key, &value))
}

/// The folder the global settings live in: the application support folder, or none in unit tests,
/// so a test never reads or writes the user's own settings (tests pass a folder of their own).
#[must_use]
pub fn global_dir() -> Option<PathBuf> {
    if cfg!(test) {
        None
    } else {
        config::app_support_dir()
    }
}

/// The global settings an instance started from, and the folder the user's changes go to.
#[derive(Debug, Default)]
pub struct Global {
    dir: Option<PathBuf>,
    start: Settings,
}

impl Global {
    /// Read the settings in `dir` (none: the defaults, and changes are not kept).
    #[must_use]
    pub fn load(dir: Option<PathBuf>) -> Self {
        let start = Settings::load(dir.as_deref());
        Self { dir, start }
    }

    /// The settings as they were when this instance started.
    #[must_use]
    pub const fn start(&self) -> &Settings {
        &self.start
    }

    /// Keep a change the user made in the editor for new instances. Called only from the editor's
    /// controls, never for a restored project. Runs on the editor's thread; a failure is ignored,
    /// since this instance keeps the setting in its own state either way.
    pub fn remember(&self, change: Change) {
        if let Some(dir) = &self.dir {
            let _ = save(dir, change);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A fresh, empty folder for one test, removed when dropped.
    pub(crate) struct TempDir(pub(crate) PathBuf);

    impl TempDir {
        pub(crate) fn new(name: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("vxt-settings-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("temp folder");
            Self(dir)
        }

        pub(crate) fn file(&self) -> PathBuf {
            self.0.join(FILE)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn every_key_round_trips() {
        let dir = TempDir::new("round-trip");
        let changes = [
            Change::Skin(SkinMode::Lcd),
            Change::Backlight(Backlight::Amber),
            Change::Buffer(Buffer::Lowest),
            Change::DawSync(false),
            Change::Bg3d(false),
            Change::Scale(SkinMode::Hd, 0.75),
            Change::Scale(SkinMode::Lcd, 0.8),
        ];
        for change in changes {
            save(&dir.0, change).expect("written");
        }
        let loaded = Settings::load(Some(&dir.0));
        assert_eq!(loaded.skin, SkinMode::Lcd);
        assert_eq!(loaded.backlight, Backlight::Amber);
        assert_eq!(loaded.buffer, Buffer::Lowest);
        assert!(!loaded.daw_sync);
        assert!(!loaded.bg3d);
        assert!((loaded.scale_hd - 0.75).abs() < 1e-3 && (loaded.scale_lcd - 0.8).abs() < 1e-3);
        // Saving a key again replaces its line.
        save(&dir.0, Change::DawSync(true)).expect("written");
        assert!(Settings::load(Some(&dir.0)).daw_sync);
        let text = fs::read_to_string(dir.file()).expect("file");
        assert_eq!(text.lines().count(), 7, "{text}");
        assert_eq!(
            fs::read_dir(&dir.0).expect("folder").count(),
            1,
            "no temporary file is left behind"
        );
    }

    /// A saved scale opens the window at the very size it was saved at: the defaults, and every
    /// scale the grip can reach.
    #[test]
    fn a_saved_scale_reopens_at_the_same_size() {
        let dir = TempDir::new("scale-size");
        for skin in SkinMode::ALL {
            let design = crate::editor_size(skin);
            let (min, max) = window_scale::scale_range(design);
            let steps = (0..=190_u8).map(|i| min + f32::from(i) * 0.01);
            for scale in std::iter::once(window_scale::default_scale(skin)).chain(steps) {
                let scale = scale.min(max);
                save(&dir.0, Change::Scale(skin, scale)).expect("written");
                let loaded = Settings::load(Some(&dir.0)).scale(skin);
                assert_eq!(
                    window_scale::scaled_size(design, loaded),
                    window_scale::scaled_size(design, scale),
                    "{skin:?} at {scale}"
                );
            }
        }
    }

    /// A settings file from before the HD canvas doubled keeps its window size: `scale-hd` is read
    /// at half, and `hd-scale` wins when both are there.
    #[test]
    fn an_old_hd_scale_keeps_the_window_size() {
        let old = Settings::parse("scale-hd = 1.5\n");
        assert!((old.scale_hd - 0.75).abs() < 1e-6);
        assert_eq!(
            window_scale::scaled_size(crate::editor_size(SkinMode::Hd), old.scale_hd),
            (960, 720)
        );
        let both = Settings::parse("scale-hd = 1.5\nhd-scale = 1.0\n");
        assert!((both.scale_hd - 1.0).abs() < 1e-6);
        assert!((Settings::parse("hd-scale = 2.0\n").scale_hd - window_scale::default_scale(SkinMode::Hd)).abs() < 1e-6, "out of range");
    }

    #[test]
    fn the_3d_background_is_on_by_default_and_reads_on_or_off() {
        let dir = TempDir::new("bg3d");
        assert!(Settings::default().bg3d, "default");
        assert!(Settings::parse("").bg3d, "no key");
        assert!(Settings::parse("3d-background = ON\n").bg3d);
        assert!(!Settings::parse("3d-background = off\n").bg3d);
        save(&dir.0, Change::Bg3d(false)).expect("written");
        let text = fs::read_to_string(dir.file()).expect("file");
        assert_eq!(text, "3d-background = off\n");
        assert!(!Settings::load(Some(&dir.0)).bg3d);
        save(&dir.0, Change::Bg3d(true)).expect("written");
        assert!(Settings::load(Some(&dir.0)).bg3d);
    }

    #[test]
    fn a_missing_or_garbage_file_gives_the_defaults() {
        let dir = TempDir::new("garbage");
        assert_eq!(Settings::load(Some(&dir.0)), Settings::default(), "no file");
        assert_eq!(Settings::load(None), Settings::default(), "no folder");
        fs::write(dir.file(), [0xFF, 0xFE, 0x00, 0x80]).expect("written");
        assert_eq!(
            Settings::load(Some(&dir.0)),
            Settings::default(),
            "not text"
        );
        let garbage = "skin = purple\nbacklight\nbuffer = 12\ndaw-sync = maybe\n3d-background = yes\nscale-hd = 9\nscale-lcd = NaN\n= lcd\n";
        assert_eq!(Settings::parse(garbage), Settings::default());
        // A bad value only costs its own key.
        let mixed = Settings::parse("skin = LCD # mine\nbacklight = blue\nscale-hd = 2\n");
        assert_eq!(mixed.skin, SkinMode::Lcd);
        assert_eq!(mixed.backlight, Backlight::default());
        assert!((mixed.scale_hd - 1.0).abs() < 1e-6, "the old key, at half");
        assert!((mixed.scale_lcd - Settings::default().scale_lcd).abs() < 1e-6);
    }

    #[test]
    fn a_write_keeps_the_other_keys_and_leaves_config_txt_alone() {
        let dir = TempDir::new("keeps");
        let config = "package = /Users/me/VSYNTHXTv202.zip\n";
        fs::write(dir.0.join("config.txt"), config).expect("written");
        fs::write(
            dir.file(),
            "# mine\nskin = lcd\nunknown = 7\npackage = /elsewhere.zip\n",
        )
        .expect("written");
        save(&dir.0, Change::Backlight(Backlight::Green)).expect("written");
        let text = fs::read_to_string(dir.file()).expect("file");
        assert_eq!(
            text,
            "# mine\nskin = lcd\nunknown = 7\npackage = /elsewhere.zip\nbacklight = green\n"
        );
        assert_eq!(
            fs::read_to_string(dir.0.join("config.txt")).expect("config"),
            config
        );
    }

    #[test]
    fn a_missing_folder_is_made_and_no_folder_is_a_no_op() {
        let dir = TempDir::new("nested");
        let nested = dir.0.join("a/b");
        let global = Global::load(Some(nested.clone()));
        global.remember(Change::Skin(SkinMode::Lcd));
        assert_eq!(Settings::load(Some(&nested)).skin, SkinMode::Lcd);
        Global::load(None).remember(Change::Skin(SkinMode::Lcd));
    }
}
