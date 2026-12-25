//! Where the plugin finds the user's package and where it keeps its cache.
//!
//! Order for the package path: the persisted plugin state, then the `VXT_PACKAGE` environment
//! variable, then the config file `config.txt` in the application support folder, which holds a
//! line `package = /path/to/VSYNTHXTv202.zip`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Folder name under the platform's application support directory.
const APP_DIR: &str = "VXT Emulator";
/// Environment variable that names the package.
pub const PACKAGE_ENV: &str = "VXT_PACKAGE";

/// Application support folder: `~/Library/Application Support/VXT Emulator` on macOS,
/// `%APPDATA%\VXT Emulator` on Windows, `$XDG_DATA_HOME` or `~/.local/share` elsewhere.
#[must_use]
pub fn app_support_dir() -> Option<PathBuf> {
    if cfg!(target_os = "macos") {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Application Support").join(APP_DIR))
    } else if cfg!(target_os = "windows") {
        std::env::var_os("APPDATA").map(|a| PathBuf::from(a).join(APP_DIR))
    } else {
        std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
            .map(|d| d.join(APP_DIR))
    }
}

/// The cache folder of this plugin version: boot snapshots, JIT code and the JIT's entry-point
/// lists. Everything in it is generated, and each version has its own folder, so a new version
/// never runs on files an older one wrote.
#[must_use]
pub fn cache_dir() -> Option<PathBuf> {
    app_support_dir().map(|d| versioned_cache(&d))
}

fn versioned_cache(app_support: &Path) -> PathBuf {
    app_support.join("cache").join(env!("CARGO_PKG_VERSION"))
}

/// Delete the caches of other plugin versions, once per process: their version folders, and the
/// files versions before 0.2.5 kept directly in the cache folder. This version's folder is never
/// touched. A file another running instance holds open may not go; it is tried again next time.
/// Not in tests: they must never delete the developer's real caches.
#[cfg(not(test))]
pub fn prune_other_caches() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if let Some(dir) = app_support_dir() {
            prune_caches_except(&dir.join("cache"), env!("CARGO_PKG_VERSION"));
        }
    });
}

/// In `cache`: remove every version folder but `keep`, and the generated files of the old flat
/// layout. Anything else is left alone.
fn prune_caches_except(cache: &Path, keep: &str) {
    let Ok(entries) = fs::read_dir(cache) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Ok(kind) = entry.file_type() else { continue };
        if kind.is_dir() {
            // `0.2.6-beta.1` counts too: only the part before the dash has to be numbers.
            let release = name.split_once('-').map_or(name, |(release, _)| release);
            let is_version = release.split('.').all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()));
            if is_version && name != keep {
                let _ = fs::remove_dir_all(entry.path());
            }
        } else if kind.is_file()
            && [".snap", ".keys", ".code", ".code.lock"].iter().any(|ext| name.ends_with(ext))
        {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// The package path from the first source that names one: `persisted`, then the environment,
/// then the config file.
#[must_use]
pub fn resolve_package(persisted: &str) -> Option<PathBuf> {
    let persisted = persisted.trim();
    if !persisted.is_empty() {
        return Some(PathBuf::from(persisted));
    }
    if let Some(env) = std::env::var_os(PACKAGE_ENV).filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(env));
    }
    app_support_dir().and_then(|d| read_config_package(&d.join("config.txt")))
}

/// Parse `package = <path>` from a config file. `#` starts a comment; other lines are ignored.
#[must_use]
pub fn read_config_package(path: &Path) -> Option<PathBuf> {
    let text = fs::read_to_string(path).ok()?;
    parse_config_package(&text)
}

/// `text` with the active `package` line set to `path`, or `None` when `path` can't be read back.
///
/// The parser cuts at `#` and trims, so a path with `#`, edge whitespace or a line break would be
/// read back as a different path; the caller then keeps the path in the instance only.
#[must_use]
pub fn with_package_line(text: &str, path: &Path) -> Option<String> {
    let path = path.to_str()?;
    if path.is_empty() || path.trim() != path || path.contains(['#', '\n', '\r']) {
        return None;
    }
    Some(with_line(text, "package", path))
}

/// `text` with the active `key` line set to `key = value`.
///
/// The first uncommented `key` line is replaced in place; with none, a line is appended.
/// Everything else (comments, other keys, blank lines, order, line endings) stays as it was.
#[must_use]
pub fn with_line(text: &str, key: &str, value: &str) -> String {
    let eol = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let new_line = format!("{key} = {value}");
    let mut out = String::with_capacity(text.len() + new_line.len() + 2);
    let mut replaced = false;
    for raw in text.split_inclusive('\n') {
        let body = raw.trim_end_matches(['\n', '\r']);
        let active = !replaced
            && body.split('#').next().and_then(|l| l.split_once('=')).is_some_and(|(k, _)| k.trim() == key);
        if active {
            out.push_str(&new_line);
            out.push_str(&raw[body.len()..]);
            replaced = true;
        } else {
            out.push_str(raw);
        }
    }
    if !replaced {
        if !out.is_empty() && !out.ends_with('\n') {
            out.push_str(eol);
        }
        out.push_str(&new_line);
        out.push_str(eol);
    }
    out
}

/// The value of the first `key = value` line in `text` with a non-empty value, trimmed. `#`
/// starts a comment; other lines are ignored.
#[must_use]
pub fn line_value<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    text.lines().find_map(|line| {
        let (k, value) = line.split('#').next()?.split_once('=')?;
        let value = value.trim();
        (k.trim() == key && !value.is_empty()).then_some(value)
    })
}

/// Write `text` to `dir/name`, creating `dir` when it is missing. The text goes to a temporary
/// neighbour that is renamed over the file, so a crash or another instance writing at the same
/// time never leaves a half-written file.
///
/// # Errors
/// Any I/O error from creating the folder or writing the file.
pub fn write_atomic(dir: &Path, name: &str, text: &str) -> std::io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    fs::create_dir_all(dir)?;
    let tmp = dir.join(format!("{name}.{}.{}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    let result = fs::write(&tmp, text).and_then(|()| fs::rename(&tmp, dir.join(name)));
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Make `path` the default package for new instances: set the `package` line of `dir/config.txt`.
///
/// Returns `Ok(false)` when the path can't round-trip through the file (nothing is written).
/// The file is replaced atomically (see [`write_atomic`]).
///
/// # Errors
/// Any I/O error from creating the folder or writing the file.
pub fn save_package(dir: &Path, path: &Path) -> std::io::Result<bool> {
    // A missing or unreadable file is treated as empty; the write below reports real problems.
    let old = fs::read_to_string(dir.join("config.txt")).unwrap_or_default();
    let Some(new) = with_package_line(&old, path) else {
        return Ok(false);
    };
    write_atomic(dir, "config.txt", &new).map(|()| true)
}

fn parse_config_package(text: &str) -> Option<PathBuf> {
    line_value(text, "package").map(PathBuf::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cache_folder_is_named_after_the_plugin_version() {
        let dir = versioned_cache(Path::new("/support"));
        assert_eq!(dir, Path::new("/support/cache").join(env!("CARGO_PKG_VERSION")));
    }

    #[test]
    fn pruning_keeps_this_version_and_everything_not_generated() {
        let cache = std::env::temp_dir().join(format!("vxt-prune-test-{}", std::process::id())).join("cache");
        let _ = fs::remove_dir_all(&cache);
        for dir in ["0.2.5", "0.2.4", "0.10.0", "0.2.5-beta.1", "0.2.6-beta.1", "mine", "my-0.2.4"] {
            fs::create_dir_all(cache.join(dir)).unwrap();
            fs::write(cache.join(dir).join("a-v7-sealed.snap"), "x").unwrap();
        }
        for file in ["h-v7-sealed.snap", "h-v7-jit-learned.keys", "h-v7-jit-c2-1.code", "h-v7-jit-c2-1.code.lock", "notes.txt"] {
            fs::write(cache.join(file), "x").unwrap();
        }
        prune_caches_except(&cache, "0.2.5");
        let mut left: Vec<String> =
            fs::read_dir(&cache).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        left.sort();
        assert_eq!(left, ["0.2.5", "mine", "my-0.2.4", "notes.txt"]);
        assert!(cache.join("0.2.5/a-v7-sealed.snap").exists(), "this version's cache is never touched");
        let _ = fs::remove_dir_all(cache.parent().unwrap());
    }

    #[test]
    fn config_line_is_parsed_with_comments() {
        let text = "# my package\npackage = /Users/me/VSYNTHXTv202.zip  # the XT one\n";
        assert_eq!(parse_config_package(text), Some(PathBuf::from("/Users/me/VSYNTHXTv202.zip")));
    }

    #[test]
    fn empty_or_missing_package_is_none() {
        assert_eq!(parse_config_package("package =\n"), None);
        assert_eq!(parse_config_package("other = 1\n"), None);
    }

    #[test]
    fn persisted_path_wins() {
        assert_eq!(resolve_package("  /tmp/a.zip "), Some(PathBuf::from("/tmp/a.zip")));
    }

    #[test]
    fn package_line_is_added_to_empty_text() {
        assert_eq!(with_package_line("", Path::new("/a/b.zip")).as_deref(), Some("package = /a/b.zip\n"));
    }

    #[test]
    fn package_line_replaces_the_active_one_and_keeps_the_rest() {
        let text = "# header\nfoo = 1\n\npackage = /old.zip # note\nbar = 2\npackage = /second.zip\n";
        let new = with_package_line(text, Path::new("/new.zip")).unwrap();
        assert_eq!(new, "# header\nfoo = 1\n\npackage = /new.zip\nbar = 2\npackage = /second.zip\n");
        assert_eq!(parse_config_package(&new), Some(PathBuf::from("/new.zip")));
    }

    #[test]
    fn commented_package_line_is_kept_and_a_new_one_appended() {
        let text = "# package = /old.zip\nfoo = 1";
        let new = with_package_line(text, Path::new("/new.zip")).unwrap();
        assert_eq!(new, "# package = /old.zip\nfoo = 1\npackage = /new.zip\n");
        assert_eq!(parse_config_package(&new), Some(PathBuf::from("/new.zip")));
    }

    #[test]
    fn crlf_endings_are_kept() {
        let new = with_package_line("a = 1\r\npackage = /x\r\n", Path::new("/y")).unwrap();
        assert_eq!(new, "a = 1\r\npackage = /y\r\n");
        let new = with_package_line("a = 1\r\n", Path::new("/y")).unwrap();
        assert_eq!(new, "a = 1\r\npackage = /y\r\n");
    }

    #[test]
    fn windows_path_round_trips() {
        let path = Path::new(r"C:\Users\Some One\My Files\VSYNTHXTv202.zip");
        let new = with_package_line("", path).unwrap();
        assert_eq!(parse_config_package(&new).as_deref(), Some(path));
    }

    #[test]
    fn path_that_cannot_round_trip_gives_none() {
        assert_eq!(with_package_line("", Path::new("/a#b/x.zip")), None);
        assert_eq!(with_package_line("", Path::new(" /x.zip")), None);
        assert_eq!(with_package_line("", Path::new("/x.zip ")), None);
        assert_eq!(with_package_line("", Path::new("")), None);
    }

    #[test]
    fn save_package_creates_folder_and_replaces_the_line() {
        let root = std::env::temp_dir().join(format!("vxt-config-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dir = root.join("nested");
        assert!(save_package(&dir, Path::new("/one.zip")).unwrap());
        assert_eq!(read_config_package(&dir.join("config.txt")), Some(PathBuf::from("/one.zip")));
        assert!(save_package(&dir, Path::new("/two.zip")).unwrap());
        let text = fs::read_to_string(dir.join("config.txt")).unwrap();
        assert_eq!(text, "package = /two.zip\n");
        assert!(!save_package(&dir, Path::new("/bad#.zip")).unwrap());
        assert_eq!(fs::read_to_string(dir.join("config.txt")).unwrap(), text);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1, "no temporary file is left behind");
        let _ = fs::remove_dir_all(&root);
    }
}
