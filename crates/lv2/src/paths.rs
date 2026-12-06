//! Where the plugin finds the Roland OS package and where the boot snapshots live.
//!
//! The same places the nih-plug build uses (`crates/plugin/src/config.rs`), so one machine's
//! cache and config serve both: `$XDG_DATA_HOME/VXT Emulator` or `~/.local/share/VXT Emulator`,
//! holding `config.txt` with a line `package = /path/to/VSYNTHXTv202.zip`, and `cache/`.
//!
//! A host gives no environment of its own, so the order is: the path saved in the plugin's state,
//! then `VXT_PACKAGE`, then `config.txt`, then the first zip in the support folder, then the first
//! zip in the plugin's own bundle. The last two are what make this work on a Zynthian or pi-Stomp,
//! where nothing exports an environment to the host.

use std::path::{Path, PathBuf};

/// Folder name under the platform's application support directory.
const APP_DIR: &str = "VXT Emulator";

/// `$XDG_DATA_HOME/VXT Emulator`, else `~/.local/share/VXT Emulator`.
#[must_use]
pub fn app_support_dir() -> Option<PathBuf> {
	std::env::var_os("XDG_DATA_HOME")
		.map(PathBuf::from)
		.filter(|p| !p.as_os_str().is_empty())
		.or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
		.map(|d| d.join(APP_DIR))
}

/// Boot snapshots. Falls back to a temporary folder, so a missing HOME costs a cold boot
/// rather than a plugin that will not load.
#[must_use]
pub fn cache_dir() -> PathBuf {
	app_support_dir().map_or_else(|| std::env::temp_dir().join("vxt-cache"), |d| d.join("cache"))
}

/// The first `*.zip` in `dir`, by name, so the choice does not depend on the directory order.
fn first_zip(dir: &Path) -> Option<PathBuf> {
	let mut zips: Vec<PathBuf> = std::fs::read_dir(dir)
		.ok()?
		.flatten()
		.map(|e| e.path())
		.filter(|p| p.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("zip")))
		.collect();
	zips.sort();
	zips.into_iter().next()
}

/// Parse `package = <path>` out of a config file. `#` starts a comment.
fn config_package(path: &Path) -> Option<PathBuf> {
	let text = std::fs::read_to_string(path).ok()?;
	text.lines().find_map(|line| {
		let line = line.split('#').next()?.trim();
		let (key, value) = line.split_once('=')?;
		(key.trim() == "package" && !value.trim().is_empty()).then(|| PathBuf::from(value.trim()))
	})
}

/// The package to boot: `saved` (from the plugin's state) first, then the environment, then the
/// config file, then a zip dropped in the support folder or in the plugin's bundle.
#[must_use]
pub fn resolve_package(saved: Option<&Path>, bundle: Option<&Path>) -> Option<PathBuf> {
	if let Some(p) = saved.filter(|p| p.is_file()) {
		return Some(p.to_path_buf());
	}
	if let Some(p) = std::env::var_os("VXT_PACKAGE").map(PathBuf::from).filter(|p| p.is_file()) {
		return Some(p);
	}
	if let Some(dir) = app_support_dir() {
		if let Some(p) = config_package(&dir.join("config.txt")).filter(|p| p.is_file()) {
			return Some(p);
		}
		if let Some(p) = first_zip(&dir) {
			return Some(p);
		}
	}
	bundle.and_then(first_zip)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn config_package_reads_the_package_line_and_ignores_comments() {
		let dir = std::env::temp_dir().join(format!("vxt-paths-{}", std::process::id()));
		std::fs::create_dir_all(&dir).unwrap();
		let file = dir.join("config.txt");
		std::fs::write(&file, "# a comment\npackage = /tmp/VSYNTHXTv202.zip # trailing\nother = 1\n").unwrap();
		assert_eq!(config_package(&file), Some(PathBuf::from("/tmp/VSYNTHXTv202.zip")));
		std::fs::remove_dir_all(&dir).ok();
	}

	#[test]
	fn config_package_is_none_without_the_line() {
		let dir = std::env::temp_dir().join(format!("vxt-paths-none-{}", std::process::id()));
		std::fs::create_dir_all(&dir).unwrap();
		let file = dir.join("config.txt");
		std::fs::write(&file, "# nothing here\npackage =\n").unwrap();
		assert_eq!(config_package(&file), None);
		std::fs::remove_dir_all(&dir).ok();
	}

	#[test]
	fn first_zip_picks_the_first_by_name() {
		let dir = std::env::temp_dir().join(format!("vxt-paths-zip-{}", std::process::id()));
		std::fs::create_dir_all(&dir).unwrap();
		std::fs::write(dir.join("b.zip"), b"b").unwrap();
		std::fs::write(dir.join("a.zip"), b"a").unwrap();
		std::fs::write(dir.join("c.txt"), b"c").unwrap();
		assert_eq!(first_zip(&dir), Some(dir.join("a.zip")));
		std::fs::remove_dir_all(&dir).ok();
	}
}
