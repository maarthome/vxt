//! Sealed files: a boot snapshot encrypted under a key bound to this computer and the firmware.
//!
//! Layout: the eight bytes [`MAGIC`], a random 24-byte nonce, then the XChaCha20-Poly1305 ciphertext
//! of the plain file with its 16-byte tag. The associated data is the magic followed by a context the
//! caller passes (the file's name, which carries the card and the snapshot version), so a file renamed
//! to another card or version does not open either. Encryption and decryption work in place on the one
//! buffer, so a save or load holds the snapshot once.

use std::io;

use chacha20poly1305::aead::rand_core::RngCore;
use chacha20poly1305::aead::{AeadInPlace, OsRng};
use chacha20poly1305::{KeyInit, XChaCha20Poly1305, XNonce};

/// File magic of a sealed snapshot. A plain snapshot starts with `VSEMSNAP` instead.
pub(crate) const MAGIC: &[u8; 8] = b"VXTSEAL1";
/// Bytes of nonce after the magic.
const NONCE_LEN: usize = 24;
/// Bytes of the magic and the nonce, the file's header.
const HEADER_LEN: usize = MAGIC.len() + NONCE_LEN;
/// Bytes of the AEAD tag at the end of the ciphertext.
const TAG_LEN: usize = 16;

/// The associated data for `context`: the magic, then the caller's context.
fn associated_data(context: &[u8]) -> Vec<u8> {
    let mut aad = Vec::with_capacity(MAGIC.len() + context.len());
    aad.extend_from_slice(MAGIC);
    aad.extend_from_slice(context);
    aad
}

/// Encrypt `plain` under `key` with a fresh random nonce, bound to `context`. The buffer is encrypted
/// in place and the header is put in front of it, so no second copy of the file is made.
///
/// # Errors
/// `Other` if the system has no random bytes for the nonce, or the cipher rejects the input.
pub(crate) fn seal(key: &[u8; 32], context: &[u8], mut plain: Vec<u8>) -> io::Result<Vec<u8>> {
    let mut nonce = XNonce::default();
    OsRng
        .try_fill_bytes(&mut nonce)
        .map_err(|e| io::Error::other(format!("no random bytes for the nonce: {e}")))?;
    plain.reserve_exact(HEADER_LEN + TAG_LEN);
    XChaCha20Poly1305::new(key.into())
        .encrypt_in_place(&nonce, &associated_data(context), &mut plain)
        .map_err(|_| io::Error::other("sealing failed"))?;
    let mut header = [0u8; HEADER_LEN];
    header[..MAGIC.len()].copy_from_slice(MAGIC);
    header[MAGIC.len()..].copy_from_slice(&nonce);
    plain.splice(0..0, header);
    Ok(plain)
}

/// Decrypt a file written by [`seal`] under `key` with the same `context`. The buffer is decrypted in
/// place: the header is dropped from its front and the tag from its end.
///
/// # Errors
/// `InvalidData` for a file without the sealed magic, a file too short to hold a nonce and a tag, or
/// a failed tag check (a wrong key or context, a changed byte, or another computer's file).
pub(crate) fn open(key: &[u8; 32], context: &[u8], mut sealed: Vec<u8>) -> io::Result<Vec<u8>> {
    let invalid = |why: &str| io::Error::new(io::ErrorKind::InvalidData, why.to_owned());
    if sealed.len() < HEADER_LEN + TAG_LEN || sealed[..MAGIC.len()] != MAGIC[..] {
        return Err(invalid("not a sealed V-Synth snapshot"));
    }
    let mut nonce = XNonce::default();
    nonce.copy_from_slice(&sealed[MAGIC.len()..HEADER_LEN]);
    sealed.drain(..HEADER_LEN);
    XChaCha20Poly1305::new(key.into())
        .decrypt_in_place(&nonce, &associated_data(context), &mut sealed)
        .map_err(|_| invalid("the sealed snapshot does not open with this computer's key"))?;
    Ok(sealed)
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: [u8; 32] = [7; 32];
    const CONTEXT: &[u8] = b"-vc1-v7";

    #[test]
    fn round_trip() {
        let plain = b"the snapshot bytes".to_vec();
        let sealed = seal(&KEY, CONTEXT, plain.clone()).expect("seal");
        assert_eq!(&sealed[..8], MAGIC);
        assert_eq!(open(&KEY, CONTEXT, sealed).expect("open"), plain);
    }

    #[test]
    fn wrong_key_fails() {
        let sealed = seal(&KEY, CONTEXT, b"data".to_vec()).expect("seal");
        let err = open(&[8; 32], CONTEXT, sealed).expect_err("a wrong key must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn other_context_fails() {
        let sealed = seal(&KEY, CONTEXT, b"data".to_vec()).expect("seal");
        let err = open(&KEY, b"-v7", sealed).expect_err("a file of another card or version must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn flipped_byte_fails() {
        let mut sealed = seal(&KEY, CONTEXT, b"data that is long enough to flip".to_vec()).expect("seal");
        let last = sealed.len() - 1;
        sealed[last] ^= 1;
        let err = open(&KEY, CONTEXT, sealed).expect_err("a changed byte must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn plain_snapshot_is_refused() {
        let mut plain = b"VSEMSNAP".to_vec();
        plain.extend_from_slice(&[0; 64]);
        let err = open(&KEY, CONTEXT, plain).expect_err("a plain snapshot must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn short_file_is_refused() {
        let err = open(&KEY, CONTEXT, b"VXTSEAL1short".to_vec()).expect_err("a short file must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn two_seals_differ() {
        assert_ne!(
            seal(&KEY, CONTEXT, b"same".to_vec()).expect("seal"),
            seal(&KEY, CONTEXT, b"same".to_vec()).expect("seal")
        );
    }
}
