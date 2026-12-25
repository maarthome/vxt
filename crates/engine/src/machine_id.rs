//! This computer's ID, hashed, and the cache keys derived from it, which bind the JIT code cache and
//! the boot snapshots to this computer and the firmware. The raw ID is never stored, logged or returned.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::OnceLock;
use std::thread;
use std::time::Duration;

use chacha20poly1305::aead::OsRng;
use chacha20poly1305::aead::rand_core::RngCore;
use sha2::{Digest, Sha256};

static BINDING: OnceLock<Option<[u8; 32]>> = OnceLock::new();

/// The name of the install secret, in the app-support folder that holds the cache folder.
const INSTALL_KEY_FILE: &str = "install-key";

/// SHA-256 of this computer's ID, read once. Without a readable ID (a Linux system with no machine-id
/// file, say) it is the hash of the host name and a per-install secret instead: 32 random bytes kept in
/// `install-key` in the parent of `cache_dir`, made on first use. The secret is what keeps the binding
/// private, since the host name is guessable. If that file cannot be read or written, the hash of the
/// user's home folder path is used. `None` only when none of these can be had.
///
/// The binding is read once: the first caller's `cache_dir` decides where the install secret is, which
/// is the same folder for every caller in the plugin.
pub(crate) fn machine_binding(cache_dir: &Path) -> Option<[u8; 32]> {
    *BINDING.get_or_init(|| {
        let hash = |label: &[u8], id: &str| -> [u8; 32] {
            let mut hasher = Sha256::new();
            hasher.update(label);
            hasher.update(id.as_bytes());
            hasher.finalize().into()
        };
        if let Ok(raw) = machine_uid::get()
            && !raw.trim().is_empty()
        {
            return Some(hash(b"vxt-code-cache-machine-v1:", raw.trim()));
        }
        secret_binding(cache_dir).or_else(|| {
            let home = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")).ok()?;
            (!home.trim().is_empty()).then(|| hash(b"vxt-cache-home-v1:", home.trim()))
        })
    })
}

/// The binding without a machine ID: SHA-256 of a label, the host name (if the environment names one) and
/// the install secret. `None` when the secret cannot be had.
fn secret_binding(cache_dir: &Path) -> Option<[u8; 32]> {
    let secret = install_secret(&cache_dir.parent()?.join(INSTALL_KEY_FILE))?;
    let host = std::env::var("HOSTNAME").or_else(|_| std::env::var("COMPUTERNAME")).unwrap_or_default();
    let mut hasher = Sha256::new();
    hasher.update(b"vxt-code-cache-install-v1:");
    hasher.update(host.trim().as_bytes());
    hasher.update([0]);
    hasher.update(secret);
    Some(hasher.finalize().into())
}

/// The 32-byte install secret at `path`. It is made once, with permissions 0600 on unix, and created
/// with `create_new`, so two processes never overwrite each other's: when the file already exists it is
/// read, retrying briefly in case the process that made it has not written the bytes yet.
fn install_secret(path: &Path) -> Option<[u8; 32]> {
    let read = || -> Option<[u8; 32]> { fs::read(path).ok()?.try_into().ok() };
    if let Some(secret) = read() {
        return Some(secret);
    }
    let mut secret = [0u8; 32];
    OsRng.try_fill_bytes(&mut secret).ok()?;
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    match options.open(path) {
        Ok(mut file) => match file.write_all(&secret).and_then(|()| file.sync_all()) {
            Ok(()) => Some(secret),
            Err(_) => {
                let _ = fs::remove_file(path);
                None
            }
        },
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            (0..10).find_map(|attempt| {
                if attempt > 0 {
                    thread::sleep(Duration::from_millis(20));
                }
                read()
            })
        }
        Err(_) => None,
    }
}

/// What a key derived by [`cache_key`] protects. Each purpose gets its own key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeyPurpose {
    /// The HMAC key that signs each entry of a JIT code cache file.
    CodeCache,
    /// The encryption key of a boot snapshot file.
    Snapshot,
}

impl KeyPurpose {
    fn label(self) -> &'static [u8] {
        match self {
            Self::CodeCache => b"vxt-code-cache-mac-v1",
            Self::Snapshot => b"vxt-snapshot-seal-v1",
        }
    }
}

/// A 32-byte key for `purpose`, bound to this computer and to the firmware whose package hash is
/// `firmware_hash`: HMAC-SHA256 keyed with [`machine_binding`] over the purpose's label, a zero byte
/// and the hash. `None` without a machine binding, so the caller keeps no cache file.
pub(crate) fn cache_key(purpose: KeyPurpose, firmware_hash: &str, cache_dir: &Path) -> Option<[u8; 32]> {
    use hmac::{Hmac, Mac};
    let machine = machine_binding(cache_dir)?;
    let mut mac = <Hmac<Sha256> as Mac>::new_from_slice(&machine).ok()?;
    mac.update(purpose.label());
    mac.update(&[0]);
    mac.update(firmware_hash.as_bytes());
    Some(mac.finalize().into_bytes().into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_differ_by_purpose_and_firmware() {
        let dir = Path::new("/nonexistent-vxt-test/cache");
        let Some(code) = cache_key(KeyPurpose::CodeCache, "abc", dir) else { return };
        assert_eq!(Some(code), cache_key(KeyPurpose::CodeCache, "abc", dir));
        assert_ne!(Some(code), cache_key(KeyPurpose::Snapshot, "abc", dir));
        assert_ne!(Some(code), cache_key(KeyPurpose::CodeCache, "abd", dir));
        assert_ne!(Some(code), machine_binding(dir));
    }

    #[test]
    fn install_secret_is_made_once_and_read_back() {
        let dir = std::env::temp_dir().join(format!("vxt-install-key-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test dir");
        let path = dir.join(INSTALL_KEY_FILE);
        let made = install_secret(&path).expect("made");
        assert_eq!(install_secret(&path), Some(made), "a second caller reads the same secret");
        assert_eq!(fs::read(&path).expect("read").len(), 32);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(fs::metadata(&path).expect("metadata").permissions().mode() & 0o777, 0o600);
        }
        fs::write(&path, b"short").expect("write a damaged file");
        assert_eq!(install_secret(&path), None, "a damaged secret is not used");
        let _ = fs::remove_dir_all(&dir);
    }
}
