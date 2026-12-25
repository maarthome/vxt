//! Boot snapshot cache: the file name is the package's SHA-256 and the snapshot format version.

use std::fs::{self, File};
use std::fmt::Write as _;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use machine::Machine;
use sh4_jit::code_cache::{CODE_FORMAT, CodeKey};
use sha2::{Digest, Sha256};

/// SHA-256 of a file as lowercase hex, read in streaming fashion.
///
/// # Errors
/// Fails if the file cannot be read (a directory package is not supported: hash its ZIP instead).
pub fn hash_file(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let mut hex = String::with_capacity(64);
    for b in hasher.finalize() {
        let _ = write!(hex, "{b:02x}");
    }
    Ok(hex)
}

use crate::CardMode;
use crate::machine_id::{KeyPurpose, cache_key};
use crate::sealed;

/// The sealed snapshot file for a package hash (default V-Synth 2.0):
/// `<cache>/<hash>-v<snapshot version>-sealed.snap`.
#[must_use]
pub fn snapshot_path(cache_dir: &Path, hash: &str) -> PathBuf {
    snapshot_path_for(cache_dir, hash, CardMode::VSynth)
}

/// The sealed snapshot file for a package hash and V-Card mode:
/// - `VSynth` -> `<cache>/<hash>-v<version>-sealed.snap`
/// - `Vc1`    -> `<cache>/<hash>-vc1-v<version>-sealed.snap`
/// - `Vc2`    -> `<cache>/<hash>-vc2-v<version>-sealed.snap`
#[must_use]
pub fn snapshot_path_for(cache_dir: &Path, hash: &str, card: CardMode) -> PathBuf {
    cache_dir.join(format!("{hash}{}-v{}-sealed.snap", card_tag(card), machine::SNAPSHOT_VERSION))
}

/// The plain snapshot file an older build wrote for a package hash and V-Card mode, under the name
/// without `-sealed`: `<cache>/<hash>[-vc1|-vc2]-v<version>.snap`. Only [`adopt_plain_snapshot`] reads it.
#[must_use]
pub fn plain_snapshot_path_for(cache_dir: &Path, hash: &str, card: CardMode) -> PathBuf {
    cache_dir.join(format!("{hash}{}-v{}.snap", card_tag(card), machine::SNAPSHOT_VERSION))
}

/// The JIT code file for a package hash, V-Card mode and code key:
/// `<cache>/<hash>[-vc1|-vc2]-v<snapshot version>-jit-c<code format>-<key:016x>.code`.
#[must_use]
pub fn code_cache_path(cache_dir: &Path, hash: &str, card: CardMode, key: CodeKey) -> PathBuf {
    cache_dir.join(format!("{}-{:016x}.code", code_cache_stem(hash, card), key.0))
}

/// The key of this build's JIT code file for the code of `backend` and a package hash, bound to this
/// computer and the firmware (see [`CodeKey::bound_to`]). `None` when the computer has no machine
/// binding (see [`crate::machine_id::machine_binding`]) or the code generator cannot be set up.
#[must_use]
pub fn code_cache_key(backend: sh4_jit::Backend, block_timing: bool, hash: &str, cache_dir: &Path) -> Option<CodeKey> {
    let key = sh4_jit::code_cache::code_key(backend, block_timing).ok()?;
    let machine = crate::machine_id::machine_binding(cache_dir)?;
    Some(key.bound_to(&[hash.as_bytes(), &machine]))
}

/// The part of a JIT code file name between the hash and the version, by V-Card mode.
pub(crate) fn card_tag(card: CardMode) -> &'static str {
    match card {
        CardMode::VSynth => "",
        CardMode::Vc1 => "-vc1",
        CardMode::Vc2 => "-vc2",
    }
}

/// The part of a JIT code file name that comes before its key, shared by all keys of one hash and card.
fn code_cache_stem(hash: &str, card: CardMode) -> String {
    format!("{hash}{}-v{}-jit-c{CODE_FORMAT}", card_tag(card), machine::SNAPSHOT_VERSION)
}

/// Whether `name` is a code file of `hash` and `card`, of any snapshot version, code format and key:
/// `<hash><card>-v<digits>-jit-c<digits>-<16 hex>.code`. The card must match exactly, so `abc` does not
/// match `abc-vc1` and `abcd` does not match `abc`.
fn is_code_file(name: &str, hash: &str, card: CardMode) -> bool {
    let Some(rest) = name.strip_prefix(hash).and_then(|rest| rest.strip_prefix(card_tag(card))) else {
        return false;
    };
    let Some(rest) = rest.strip_prefix("-v").and_then(skip_digits) else { return false };
    let Some(rest) = rest.strip_prefix("-jit-c").and_then(skip_digits) else { return false };
    let Some(key) = rest.strip_prefix('-').and_then(|rest| rest.strip_suffix(".code")) else { return false };
    key.len() == 16 && key.bytes().all(|b| b.is_ascii_hexdigit())
}

/// `s` without its leading decimal digits, when there is at least one.
fn skip_digits(s: &str) -> Option<&str> {
    let n = s.bytes().take_while(u8::is_ascii_digit).count();
    (n > 0).then(|| &s[n..])
}

/// The `.code` file name that a file name belongs to: the name itself, or the name without its `.new`,
/// `.new.tmp` or `.lock` suffix (the compaction leftovers and the lock of a code file).
fn code_file_of(name: &str) -> Option<&str> {
    let base = [".new.tmp", ".new", ".lock"].iter().find_map(|suffix| name.strip_suffix(suffix)).unwrap_or(name);
    Path::new(base).extension().is_some_and(|ext| ext.eq_ignore_ascii_case("code")).then_some(base)
}

/// Delete the JIT code files of `hash` and `card` other than `keep`, of any snapshot version and code
/// format, with their `.new` and `.new.tmp` copies. A `.lock` goes only with its `.code`, once that is
/// removed. `keep` and its own siblings stay. Files of other hashes and cards, and the snapshot, are
/// left alone. Errors are ignored.
pub fn remove_stale_code_caches(cache_dir: &Path, hash: &str, card: CardMode, keep: &Path) {
    let keep_name = keep.file_name().and_then(|name| name.to_str());
    let Ok(entries) = fs::read_dir(cache_dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else { continue };
        let Some(code) = code_file_of(name) else { continue };
        if !is_code_file(code, hash, card) || Some(code) == keep_name {
            continue;
        }
        if code == name {
            if fs::remove_file(&path).is_ok() {
                let mut lock = path.clone().into_os_string();
                lock.push(".lock");
                let _ = fs::remove_file(PathBuf::from(lock));
            }
        } else if Path::new(name).extension().is_none_or(|ext| !ext.eq_ignore_ascii_case("lock")) {
            let _ = fs::remove_file(&path);
        }
    }
}

/// The key that seals the boot snapshot of a package hash in `cache_dir`, see [`write_sealed`].
fn snapshot_key(hash: &str, cache_dir: &Path) -> io::Result<[u8; 32]> {
    cache_key(KeyPurpose::Snapshot, hash, cache_dir).ok_or_else(|| io::Error::other("no cache key on this computer"))
}

/// The folder of a snapshot file: the cache folder its key is bound to.
fn snapshot_dir(path: &Path) -> &Path {
    path.parent().unwrap_or_else(|| Path::new(""))
}

/// Counts the temp files this process has made, so two writers never share a temp name.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Seal `plain` under the snapshot key of `hash`, bound to the file name of `target`, and write it to
/// `target` through a temp file of its own (`<target>.<pid>-<n>.tmp`) that is then renamed onto it. A
/// failed write removes its temp file.
fn write_sealed(target: &Path, hash: &str, plain: Vec<u8>) -> io::Result<()> {
    let key = snapshot_key(hash, snapshot_dir(target))?;
    let context = target.file_name().and_then(|name| name.to_str()).unwrap_or_default().as_bytes();
    let sealed = sealed::seal(&key, context, plain)?;
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut tmp = target.as_os_str().to_owned();
    tmp.push(format!(".{}-{n}.tmp", std::process::id()));
    let tmp = PathBuf::from(tmp);
    let result = fs::write(&tmp, sealed).and_then(|()| fs::rename(&tmp, target));
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Write `m` to `path` as a boot snapshot sealed under this computer's and the firmware's key (see
/// [`write_sealed`]). The file is the plain snapshot bytes of [`Machine::snapshot_bytes`], encrypted.
///
/// # Errors
/// Fails without a cache key on this computer, if the state cannot be encoded, or if the file cannot
/// be written.
pub fn save_snapshot(m: &Machine, path: &Path, hash: &str) -> io::Result<()> {
    write_sealed(path, hash, m.snapshot_bytes()?)
}

/// Seal an older build's plain snapshot of `hash` and `card` in place of that file, so the first start
/// after an update keeps the snapshot its saved projects were made against. Does nothing when the sealed
/// file exists or there is no plain file of the current version. The plain bytes must load as a machine
/// first, and are sealed exactly as they are (no re-encoding), through the temp file of [`save_snapshot`];
/// only then is the plain file deleted. Any error leaves both files as they are, and the normal boot path
/// then makes a sealed file.
pub fn adopt_plain_snapshot(cache_dir: &Path, hash: &str, card: CardMode) {
    let sealed_path = snapshot_path_for(cache_dir, hash, card);
    let plain_path = plain_snapshot_path_for(cache_dir, hash, card);
    if sealed_path.exists() || !plain_path.is_file() {
        return;
    }
    let Ok(plain) = fs::read(&plain_path) else { return };
    if machine::snapshot::load_from(plain.as_slice()).is_err() {
        return;
    }
    if write_sealed(&sealed_path, hash, plain).is_ok() {
        let _ = fs::remove_file(&plain_path);
    }
}

/// Load the boot snapshot that [`save_snapshot`] wrote to `path` for `hash`.
///
/// # Errors
/// Fails if the file cannot be read or does not open with this computer's and the firmware's key
/// (`InvalidData`, also for a plain snapshot of an older build), or if the state it holds is not
/// loadable.
pub fn load_snapshot(path: &Path, hash: &str) -> io::Result<Machine> {
    let plain = open_snapshot(path, hash)?;
    machine::snapshot::load_from(plain.as_slice())
}

/// The plain snapshot payload (the decompressed state, as `machine::delta` reads it) of the boot
/// snapshot at `path` for `hash`. Errors as [`load_snapshot`].
///
/// # Errors
/// As [`load_snapshot`], and `InvalidData` for a payload that is not of the current snapshot version.
pub fn snapshot_payload(path: &Path, hash: &str) -> io::Result<Vec<u8>> {
    let plain = open_snapshot(path, hash)?;
    machine::delta::snapshot_payload_from(plain.as_slice())
}

/// The plain snapshot file bytes of a sealed snapshot at `path`.
fn open_snapshot(path: &Path, hash: &str) -> io::Result<Vec<u8>> {
    let key = snapshot_key(hash, snapshot_dir(path))?;
    let context = path.file_name().and_then(|name| name.to_str()).unwrap_or_default().as_bytes();
    sealed::open(&key, context, fs::read(path)?)
}

/// Whether `name` is a boot snapshot of `hash` and `card`, of any snapshot version, sealed or plain:
/// `<hash><card>-v<digits>-sealed.snap` or `<hash><card>-v<digits>.snap`. The card must match exactly,
/// as for code files. Returns the version digits and whether the file is sealed.
fn snapshot_file_version(name: &str, hash: &str, card: CardMode) -> Option<(bool, u64)> {
    let rest = name.strip_prefix(hash)?.strip_prefix(card_tag(card))?.strip_prefix("-v")?;
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    let version = rest[..digits].parse().ok()?;
    match &rest[digits..] {
        "-sealed.snap" => Some((true, version)),
        ".snap" => Some((false, version)),
        _ => None,
    }
}

/// Whether `name` is a temp file of a boot snapshot of `hash` and `card`: `<snapshot>.tmp` or
/// `<snapshot>.<anything>.tmp`, where `<snapshot>` is a snapshot file name (see [`snapshot_file_version`]).
fn is_snapshot_temp(name: &str, hash: &str, card: CardMode) -> bool {
    let Some(stem) = name.strip_suffix(".tmp") else { return false };
    let Some(at) = stem.find(".snap") else { return false };
    let (snapshot, tail) = stem.split_at(at + ".snap".len());
    snapshot_file_version(snapshot, hash, card).is_some() && (tail.is_empty() || tail.starts_with('.'))
}

/// How long a snapshot temp file may sit before it is taken for a leftover of an interrupted write: a
/// second instance may still be writing a fresh one.
const TEMP_LEFTOVER_AGE: Duration = Duration::from_secs(10 * 60);

/// Delete the boot snapshots of `hash` and `card` other than `keep`, and the temp leftovers of their
/// writes. Removed: every sealed or plain snapshot of an older snapshot version, and the plain snapshot of
/// the current version (an older build's memory image) only when `keep` is sealed and exists. Temp files
/// (`<snapshot>.tmp`, `<snapshot>.<n>.tmp`) go only when they are more than ten minutes old. Other hashes
/// and cards, and the code files, are left alone. Errors are ignored.
pub fn remove_stale_snapshots(cache_dir: &Path, hash: &str, card: CardMode, keep: &Path) {
    let keep_name = keep.file_name().and_then(|name| name.to_str());
    let keep_sealed = keep_name.is_some_and(|name| name.ends_with("-sealed.snap")) && keep.is_file();
    let now = SystemTime::now();
    let Ok(entries) = fs::read_dir(cache_dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else { continue };
        if Some(name) == keep_name {
            continue;
        }
        if let Some((sealed, version)) = snapshot_file_version(name, hash, card) {
            let stale = if version == u64::from(machine::SNAPSHOT_VERSION) {
                !sealed && keep_sealed
            } else {
                true
            };
            if stale {
                let _ = fs::remove_file(&path);
            }
        } else if is_snapshot_temp(name, hash, card) {
            let old = entry
                .metadata()
                .and_then(|meta| meta.modified())
                .is_ok_and(|modified| now.duration_since(modified).is_ok_and(|age| age > TEMP_LEFTOVER_AGE));
            if old {
                let _ = fs::remove_file(&path);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use machine::SNAPSHOT_VERSION;
    use std::fs::OpenOptions;

    /// A fresh directory under the system temp dir, unique to this test run.
    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("vxt-code-cache-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test dir");
        dir
    }

    /// A small machine that has run a little, as the snapshot tests build theirs.
    fn small_machine() -> Machine {
        let mut flash = vec![0xFF_u8; 0x1000];
        let code: [u16; 5] = [0xD202, 0x7101, 0x2212, 0xAFFC, 0x0009];
        for (i, w) in code.iter().enumerate() {
            flash[2 * i..2 * i + 2].copy_from_slice(&w.to_le_bytes());
        }
        flash[0x0C..0x10].copy_from_slice(&0xAC00_0000_u32.to_le_bytes());
        let mut m = Machine::new(flash, machine::Model::VSynth, None);
        m.run(1_000, None);
        m
    }

    #[test]
    fn plain_snapshot_is_adopted_exactly() {
        let dir = temp_dir("adopt");
        let hash = "adoptme";
        let m = small_machine();
        let plain_path = plain_snapshot_path_for(&dir, hash, CardMode::VSynth);
        m.save_state(&plain_path).expect("write a plain snapshot");
        let plain = fs::read(&plain_path).expect("read it back");

        adopt_plain_snapshot(&dir, hash, CardMode::VSynth);

        let sealed_path = snapshot_path_for(&dir, hash, CardMode::VSynth);
        assert!(!plain_path.exists(), "the plain file is gone once it is sealed");
        assert_eq!(open_snapshot(&sealed_path, hash).expect("the sealed file opens"), plain, "the bytes are sealed as they were");
        let loaded = load_snapshot(&sealed_path, hash).expect("the adopted snapshot loads");
        assert_eq!(loaded.snapshot_bytes().expect("bytes"), m.snapshot_bytes().expect("bytes"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn garbage_plain_snapshot_is_left_alone() {
        let dir = temp_dir("adopt-garbage");
        let hash = "adoptjunk";
        let plain_path = plain_snapshot_path_for(&dir, hash, CardMode::VSynth);
        fs::write(&plain_path, b"not a snapshot at all").expect("write garbage");

        adopt_plain_snapshot(&dir, hash, CardMode::VSynth);

        assert_eq!(fs::read(&plain_path).expect("still there"), b"not a snapshot at all");
        assert!(!snapshot_path_for(&dir, hash, CardMode::VSynth).exists(), "no sealed file is made");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn code_cache_path_names_card_and_key() {
        let dir = Path::new("/cache");
        assert_eq!(
            code_cache_path(dir, "abc", CardMode::VSynth, CodeKey(0xff)),
            dir.join(format!("abc-v{SNAPSHOT_VERSION}-jit-c{CODE_FORMAT}-00000000000000ff.code"))
        );
        assert_eq!(
            code_cache_path(dir, "abc", CardMode::Vc1, CodeKey(0xff)),
            dir.join(format!("abc-vc1-v{SNAPSHOT_VERSION}-jit-c{CODE_FORMAT}-00000000000000ff.code"))
        );
        assert_eq!(
            code_cache_path(dir, "abc", CardMode::Vc2, CodeKey(0xff)),
            dir.join(format!("abc-vc2-v{SNAPSHOT_VERSION}-jit-c{CODE_FORMAT}-00000000000000ff.code"))
        );
    }

    /// `path` with `suffix` added to its name.
    fn suffixed(path: &Path, suffix: &str) -> PathBuf {
        let mut name = path.as_os_str().to_owned();
        name.push(suffix);
        PathBuf::from(name)
    }

    #[test]
    fn stale_code_files_are_removed() {
        let dir = temp_dir("stale");
        let keep = code_cache_path(&dir, "abc", CardMode::VSynth, CodeKey(2));
        let older = code_cache_path(&dir, "abc", CardMode::VSynth, CodeKey(1));
        let other_card = code_cache_path(&dir, "abc", CardMode::Vc1, CodeKey(1));
        let other_hash = code_cache_path(&dir, "abd", CardMode::VSynth, CodeKey(1));
        let snapshot = snapshot_path_for(&dir, "abc", CardMode::VSynth);
        // Files of an older snapshot version, an older code format, and of a hash that is a prefix of "abc".
        let older_snapshot =
            dir.join(format!("abc-v{}-jit-c{CODE_FORMAT}-0000000000000003.code", SNAPSHOT_VERSION - 1));
        let older_format = dir.join(format!("abc-v{SNAPSHOT_VERSION}-jit-c0-0000000000000004.code"));
        let longer_hash = dir.join(format!("abcd-v{SNAPSHOT_VERSION}-jit-c{CODE_FORMAT}-0000000000000001.code"));
        let other_card_name = dir.join(format!("abc-vc2-v{SNAPSHOT_VERSION}-jit-c{CODE_FORMAT}-0000000000000001.code"));
        // Names that are not code files of this key format.
        let short_key = dir.join(format!("abc-v{SNAPSHOT_VERSION}-jit-c{CODE_FORMAT}-000000000000001.code"));
        let no_format = dir.join(format!("abc-v{SNAPSHOT_VERSION}-jit-c-0000000000000001.code"));
        // Compaction leftovers of the kept key stay; those of older keys go.
        let keep_new = suffixed(&keep, ".new");
        let older_new = suffixed(&older, ".new");
        let older_tmp = suffixed(&older, ".new.tmp");
        let older_snapshot_new = suffixed(&older_snapshot, ".new");
        let older_format_tmp = suffixed(&older_format, ".new.tmp");
        let files = [
            &keep,
            &older,
            &other_card,
            &other_hash,
            &snapshot,
            &older_snapshot,
            &older_format,
            &longer_hash,
            &other_card_name,
            &short_key,
            &no_format,
            &keep_new,
            &older_new,
            &older_tmp,
            &older_snapshot_new,
            &older_format_tmp,
        ];
        for file in files {
            fs::write(file, b"fake").expect("write fake file");
        }
        let older_lock = suffixed(&older, ".lock");
        let other_card_lock = suffixed(&other_card, ".lock");
        let keep_lock = suffixed(&keep, ".lock");
        fs::write(&older_lock, b"").expect("write fake lock");
        fs::write(&other_card_lock, b"").expect("write fake lock");
        fs::write(&keep_lock, b"").expect("write fake lock");

        remove_stale_code_caches(&dir, "abc", CardMode::VSynth, &keep);

        assert!(keep.is_file(), "the kept file stays");
        assert!(keep_new.is_file(), "its own .new stays");
        assert!(keep_lock.is_file(), "and its lock");
        assert!(!older.exists(), "an older key of the same hash and card goes");
        assert!(!older_lock.exists(), "and its lock goes with it");
        assert!(!older_new.exists(), "an orphaned .new goes");
        assert!(!older_tmp.exists(), "an orphaned .new.tmp goes");
        assert!(!older_snapshot.exists(), "a file of an older snapshot version goes");
        assert!(!older_snapshot_new.exists(), "and its .new");
        assert!(!older_format.exists(), "a file of an older code format goes");
        assert!(!older_format_tmp.exists(), "and its .new.tmp");
        assert!(other_card.is_file(), "another card's file stays");
        assert!(other_card_lock.is_file(), "and its lock");
        assert!(other_card_name.is_file(), "another card's file in another name form stays");
        assert!(longer_hash.is_file(), "a hash that starts with this hash stays");
        assert!(other_hash.is_file(), "another hash's file stays");
        assert!(snapshot.is_file(), "the snapshot stays");
        assert!(short_key.is_file(), "a malformed name stays");
        assert!(no_format.is_file(), "and so does a name with no code format");
        let _ = fs::remove_dir_all(&dir);
    }

    /// Make `path` a temp file last written `age` ago.
    fn aged(path: &Path, age: Duration) {
        let file = OpenOptions::new().write(true).open(path).expect("open temp file");
        file.set_modified(SystemTime::now() - age).expect("set the modification time");
    }

    #[test]
    fn stale_snapshots_are_removed() {
        let dir = temp_dir("stale-snapshots");
        let version = SNAPSHOT_VERSION;
        let keep = snapshot_path_for(&dir, "abc", CardMode::VSynth);
        let older = dir.join(format!("abc-v{}-sealed.snap", version - 1));
        let older_plain = dir.join(format!("abc-v{}.snap", version - 1));
        let older_tmp = dir.join(format!("abc-v{}-sealed.snap.4321-0.tmp", version - 1));
        let other_card = snapshot_path_for(&dir, "abc", CardMode::Vc1);
        let other_hash = snapshot_path_for(&dir, "abd", CardMode::VSynth);
        let longer_hash = dir.join(format!("abcd-v{version}-sealed.snap"));
        let code = code_cache_path(&dir, "abc", CardMode::VSynth, CodeKey(1));
        let malformed = dir.join(format!("abc-v{version}-sealed.snap.new"));
        let files = [&keep, &older, &older_plain, &other_card, &other_hash, &longer_hash, &code, &malformed, &older_tmp];
        for file in files {
            fs::write(file, b"fake").expect("write fake file");
        }
        aged(&older_tmp, Duration::from_secs(3600));
        let old_legacy_tmp = dir.join(format!("abc-v{version}.snap.tmp"));
        fs::write(&old_legacy_tmp, b"fake").expect("write fake file");
        aged(&old_legacy_tmp, Duration::from_secs(3600));

        remove_stale_snapshots(&dir, "abc", CardMode::VSynth, &keep);

        assert!(keep.is_file(), "the kept snapshot stays");
        assert!(!older.exists(), "an older sealed snapshot version goes");
        assert!(!older_plain.exists(), "an older plain snapshot goes");
        assert!(!older_tmp.exists(), "an old temp file of an older snapshot goes");
        assert!(!old_legacy_tmp.exists(), "an old .snap.tmp leftover goes");
        assert!(other_card.is_file(), "another card's snapshot stays");
        assert!(other_hash.is_file(), "another hash's snapshot stays");
        assert!(longer_hash.is_file(), "a hash that starts with this hash stays");
        assert!(code.is_file(), "a code file stays");
        assert!(malformed.is_file(), "a name that is not a snapshot stays");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fresh_temp_files_stay_and_old_ones_go() {
        let dir = temp_dir("stale-temps");
        let keep = snapshot_path_for(&dir, "abc", CardMode::VSynth);
        let fresh = suffixed(&keep, ".4321-7.tmp");
        let old = suffixed(&keep, ".4321-8.tmp");
        let other_card_old = suffixed(&snapshot_path_for(&dir, "abc", CardMode::Vc1), ".4321-0.tmp");
        let other_hash_old = suffixed(&snapshot_path_for(&dir, "abd", CardMode::VSynth), ".4321-0.tmp");
        for file in [&keep, &fresh, &old, &other_card_old, &other_hash_old] {
            fs::write(file, b"fake").expect("write fake file");
        }
        aged(&old, Duration::from_secs(11 * 60));
        aged(&other_card_old, Duration::from_secs(3600));
        aged(&other_hash_old, Duration::from_secs(3600));

        remove_stale_snapshots(&dir, "abc", CardMode::VSynth, &keep);

        assert!(fresh.is_file(), "a temp file of a write that may still be running stays");
        assert!(!old.exists(), "a temp file older than ten minutes goes");
        assert!(other_card_old.is_file(), "an old temp file of another card stays");
        assert!(other_hash_old.is_file(), "an old temp file of another hash stays");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn plain_current_snapshot_goes_only_beside_a_sealed_keep() {
        let dir = temp_dir("stale-plain");
        let keep = snapshot_path_for(&dir, "abc", CardMode::VSynth);
        let plain = plain_snapshot_path_for(&dir, "abc", CardMode::VSynth);
        fs::write(&plain, b"fake").expect("write fake file");
        // No sealed keep yet: the plain file is the only snapshot, so it stays.
        remove_stale_snapshots(&dir, "abc", CardMode::VSynth, &keep);
        assert!(plain.is_file(), "a plain snapshot stays while there is no sealed one");
        fs::write(&keep, b"fake").expect("write fake file");
        remove_stale_snapshots(&dir, "abc", CardMode::VSynth, &keep);
        assert!(!plain.exists(), "a plain snapshot of the current version goes beside a sealed one");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn snapshot_card_matching_is_exact() {
        let sealed_name = format!("abc-v{SNAPSHOT_VERSION}-sealed.snap");
        assert_eq!(snapshot_file_version(&sealed_name, "abc", CardMode::VSynth), Some((true, u64::from(SNAPSHOT_VERSION))));
        assert_eq!(snapshot_path_for(Path::new("/c"), "abc", CardMode::Vc1), Path::new("/c").join(format!("abc-vc1-v{SNAPSHOT_VERSION}-sealed.snap")));
        assert_eq!(snapshot_file_version(&sealed_name, "abc", CardMode::Vc1), None);
        let plain = format!("abc-v{SNAPSHOT_VERSION}.snap");
        assert_eq!(snapshot_file_version(&plain, "abc", CardMode::VSynth), Some((false, u64::from(SNAPSHOT_VERSION))));
        assert_eq!(snapshot_file_version(&format!("abc-vc1-v{SNAPSHOT_VERSION}.snap"), "abc", CardMode::VSynth), None);
        assert_eq!(snapshot_file_version(&format!("abc-v{SNAPSHOT_VERSION}.code"), "abc", CardMode::VSynth), None);
    }
}
