//! The work copy: a version-independent record of the user's own patches and samples.
//!
//! The machine-state delta is tied to the exact OS and snapshot format, so an update of either
//! discards it. The work copy holds only what the user made (the edit buffer, the patch slots that
//! differ from the boot snapshot, the sample files they imported) in bodies and files the plugin
//! can replay through the normal import paths, so it stays valid across those updates. Its format
//! has its own version, independent of `SNAPSHOT_VERSION`.
//!
//! The layout is hand-written little-endian, with no dependency: the magic, the version, the patch
//! part, then the samples section as a self-contained trailing block (count, then entries). The
//! samples are by far the largest part and change rarely, so keeping them a separate block lets
//! the sections be encoded apart. Every count is checked against the bytes left before anything is
//! allocated, so a damaged or hostile record cannot make [`WorkCopy::decode`] allocate or panic.

use std::fmt;

use crate::p00::BODY_LEN;

/// Version of the work copy layout, independent of the machine-state snapshot version.
pub const WORK_COPY_VERSION: u16 = 1;

/// First bytes of every encoded work copy.
const MAGIC: [u8; 4] = *b"VXWC";

/// A user sample file the plugin imported, kept with its original bytes so it can be imported again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SampleFile {
    /// The wave number the sample holds in sample RAM.
    pub number: u16,
    /// The name the OS shows for the sample.
    pub os_name: String,
    /// The name of the file it was imported from.
    pub file_name: String,
    /// Whether the sample was edited on the synth after the import.
    pub edited: bool,
    /// The file as it was imported.
    pub bytes: Vec<u8>,
}

/// The user's patches and samples at one moment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkCopy {
    /// The patch selected on the play screen.
    pub current_patch: u16,
    /// The edit buffer body, in the RAM layout `.p00` bodies use.
    pub edit_buffer: [u8; BODY_LEN],
    /// The OS's "edited" byte for the edit buffer.
    pub edited: bool,
    /// The OS's "project saved" byte.
    pub project_saved: bool,
    /// Kept as it is: a rebuild of this copy did not bring all of it back (or did not end), so
    /// the plugin must not write the machine's work over it until that work is back. Saved with
    /// the copy, so the pin holds when the project is opened again.
    pub pinned: bool,
    /// Every user slot whose body differs from the boot snapshot, as `(slot, body)`.
    pub slots: Vec<(u16, [u8; BODY_LEN])>,
    /// The user samples the plugin has a file for.
    pub samples: Vec<SampleFile>,
}

/// Why [`WorkCopy::decode`] refused a record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkCopyError {
    /// A record written by a layout version this build does not know.
    UnknownVersion(u16),
    /// Not a work copy, or cut short or inconsistent; the text says where.
    Damaged(&'static str),
}

impl fmt::Display for WorkCopyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownVersion(v) => write!(f, "work copy version {v} is not supported"),
            Self::Damaged(why) => write!(f, "work copy is damaged: {why}"),
        }
    }
}

impl std::error::Error for WorkCopyError {}

impl WorkCopy {
    /// The record as bytes: [`encode_patch_part`](Self::encode_patch_part) followed by
    /// [`encode_samples`] of the samples.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = self.encode_patch_part();
        out.extend_from_slice(&encode_samples(&self.samples));
        out
    }

    /// The record up to its samples section, which `self.samples` is left out of. Followed by any
    /// [`encode_samples`] output, the bytes are a whole record: the samples, by far the largest
    /// part and rarely changed, can be encoded once and joined to each new patch part.
    #[must_use]
    pub fn encode_patch_part(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(17 + BODY_LEN * (1 + self.slots.len()) + 2 * self.slots.len());
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&WORK_COPY_VERSION.to_le_bytes());
        out.extend_from_slice(&self.current_patch.to_le_bytes());
        out.extend_from_slice(&self.edit_buffer);
        out.push(u8::from(self.edited));
        out.push(u8::from(self.project_saved));
        out.push(u8::from(self.pinned));
        put_len(&mut out, self.slots.len());
        for (slot, body) in &self.slots {
            out.extend_from_slice(&slot.to_le_bytes());
            out.extend_from_slice(body);
        }
        out
    }

    /// Read a record written by [`encode`](Self::encode).
    ///
    /// # Errors
    /// [`WorkCopyError::UnknownVersion`] for another layout version, [`WorkCopyError::Damaged`] for
    /// anything else that is not a whole, consistent record.
    pub fn decode(bytes: &[u8]) -> Result<Self, WorkCopyError> {
        let mut r = Reader(bytes);
        if r.take(4, "magic")? != MAGIC {
            return Err(WorkCopyError::Damaged("not a work copy"));
        }
        let version = r.u16("version")?;
        if version != WORK_COPY_VERSION {
            return Err(WorkCopyError::UnknownVersion(version));
        }
        let current_patch = r.u16("current patch")?;
        let edit_buffer = r.body("edit buffer")?;
        let edited = r.flag("edited")?;
        let project_saved = r.flag("project saved")?;
        let pinned = r.flag("pinned")?;

        let count = r.u32("slot count")? as usize;
        // Each slot is at least 2 + BODY_LEN bytes, so a count the data cannot hold is refused
        // before anything is reserved.
        if count > r.0.len() / (2 + BODY_LEN) {
            return Err(WorkCopyError::Damaged("slot count exceeds the data"));
        }
        let mut slots = Vec::with_capacity(count);
        for _ in 0..count {
            slots.push((r.u16("slot")?, r.body("slot body")?));
        }

        let count = r.u32("sample count")? as usize;
        // An entry is at least 2 + 1 + 3 * 4 bytes.
        if count > r.0.len() / 15 {
            return Err(WorkCopyError::Damaged("sample count exceeds the data"));
        }
        let mut samples = Vec::with_capacity(count);
        for _ in 0..count {
            let number = r.u16("sample number")?;
            let edited = r.flag("sample edited")?;
            let os_name = r.string("sample name")?;
            let file_name = r.string("sample file name")?;
            let bytes = r.blob("sample bytes")?.to_vec();
            samples.push(SampleFile { number, os_name, file_name, edited, bytes });
        }
        if !r.0.is_empty() {
            return Err(WorkCopyError::Damaged("trailing bytes"));
        }
        Ok(Self { current_patch, edit_buffer, edited, project_saved, pinned, slots, samples })
    }
}

/// The samples section of a record: a count, then the entries. Self-contained, so it can be encoded
/// apart and joined to a [`WorkCopy::encode_patch_part`].
#[must_use]
pub fn encode_samples(samples: &[SampleFile]) -> Vec<u8> {
    let mut out =
        Vec::with_capacity(4 + samples.iter().map(|s| 15 + s.os_name.len() + s.file_name.len() + s.bytes.len()).sum::<usize>());
    put_len(&mut out, samples.len());
    for s in samples {
        out.extend_from_slice(&s.number.to_le_bytes());
        out.push(u8::from(s.edited));
        put_bytes(&mut out, s.os_name.as_bytes());
        put_bytes(&mut out, s.file_name.as_bytes());
        put_bytes(&mut out, &s.bytes);
    }
    out
}

/// Append a length as the u32 the layout uses.
fn put_len(out: &mut Vec<u8>, len: usize) {
    out.extend_from_slice(&u32::try_from(len).expect("work copy part under 4 GiB").to_le_bytes());
}

/// Append a length-prefixed byte run.
fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    put_len(out, bytes.len());
    out.extend_from_slice(bytes);
}

/// A cursor over the bytes left; every read checks the length first.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize, what: &'static str) -> Result<&'a [u8], WorkCopyError> {
        if self.0.len() < n {
            return Err(WorkCopyError::Damaged(what));
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }

    fn u16(&mut self, what: &'static str) -> Result<u16, WorkCopyError> {
        Ok(u16::from_le_bytes(self.take(2, what)?.try_into().expect("two bytes")))
    }

    fn u32(&mut self, what: &'static str) -> Result<u32, WorkCopyError> {
        Ok(u32::from_le_bytes(self.take(4, what)?.try_into().expect("four bytes")))
    }

    fn flag(&mut self, what: &'static str) -> Result<bool, WorkCopyError> {
        match self.take(1, what)?[0] {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(WorkCopyError::Damaged(what)),
        }
    }

    fn body(&mut self, what: &'static str) -> Result<[u8; BODY_LEN], WorkCopyError> {
        Ok(self.take(BODY_LEN, what)?.try_into().expect("body length"))
    }

    /// A u32 length, then that many bytes; the length is checked against what is left.
    fn blob(&mut self, what: &'static str) -> Result<&'a [u8], WorkCopyError> {
        let len = self.u32(what)? as usize;
        self.take(len, what)
    }

    fn string(&mut self, what: &'static str) -> Result<String, WorkCopyError> {
        String::from_utf8(self.blob(what)?.to_vec()).map_err(|_| WorkCopyError::Damaged(what))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> WorkCopy {
        WorkCopy {
            current_patch: 12,
            edit_buffer: [7; BODY_LEN],
            edited: true,
            project_saved: false,
            pinned: false,
            slots: vec![(3, [1; BODY_LEN]), (511, [2; BODY_LEN])],
            samples: vec![
                SampleFile {
                    number: 1,
                    os_name: "Kick".into(),
                    file_name: "kick.wav".into(),
                    edited: false,
                    bytes: vec![1, 2, 3, 4],
                },
                SampleFile {
                    number: 200,
                    os_name: "Pad".into(),
                    file_name: "Pad \u{00e9}t\u{00e9} \u{30c9}.wav".into(),
                    edited: true,
                    bytes: vec![9; 100],
                },
            ],
        }
    }

    #[test]
    fn a_copy_round_trips() {
        let c = sample();
        assert_eq!(WorkCopy::decode(&c.encode()), Ok(c));
    }

    /// The patch part and a samples section encoded apart, and joined, are the record.
    #[test]
    fn a_split_encoding_decodes_as_the_whole() {
        let c = sample();
        let mut split = WorkCopy { samples: Vec::new(), ..c.clone() }.encode_patch_part();
        split.extend_from_slice(&encode_samples(&c.samples));
        assert_eq!(split, c.encode());
        assert_eq!(WorkCopy::decode(&split), WorkCopy::decode(&c.encode()));
        assert_eq!(WorkCopy::decode(&split), Ok(c));
    }

    /// The pin goes with the record, and only 0 or 1 is a flag.
    #[test]
    fn a_pinned_copy_round_trips() {
        let c = WorkCopy { pinned: true, ..sample() };
        let bytes = c.encode();
        assert_eq!(WorkCopy::decode(&bytes), Ok(c));
        let at = 4 + 2 + 2 + BODY_LEN + 2;
        assert_eq!(bytes[at], 1, "the flag follows the project-saved byte");
        let mut bad = bytes;
        bad[at] = 2;
        assert!(matches!(WorkCopy::decode(&bad), Err(WorkCopyError::Damaged(_))));
    }

    #[test]
    fn an_unknown_version_is_refused() {
        let mut bytes = sample().encode();
        bytes[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert_eq!(WorkCopy::decode(&bytes), Err(WorkCopyError::UnknownVersion(2)));
    }

    #[test]
    fn a_truncated_copy_is_damaged() {
        let bytes = sample().encode();
        for len in 0..bytes.len() {
            assert!(matches!(WorkCopy::decode(&bytes[..len]), Err(WorkCopyError::Damaged(_))), "prefix {len}");
        }
    }

    #[test]
    fn counts_larger_than_the_data_are_damaged() {
        let mut c = sample();
        c.slots.clear();
        c.samples.clear();
        let bytes = c.encode();
        let slots_at = 4 + 2 + 2 + BODY_LEN + 3;
        let mut bad = bytes.clone();
        bad[slots_at..slots_at + 4].copy_from_slice(&60_000u32.to_le_bytes());
        assert!(matches!(WorkCopy::decode(&bad), Err(WorkCopyError::Damaged(_))));
        let mut bad = bytes;
        let samples_at = slots_at + 4;
        bad[samples_at..samples_at + 4].copy_from_slice(&60_000u32.to_le_bytes());
        assert!(matches!(WorkCopy::decode(&bad), Err(WorkCopyError::Damaged(_))));
    }
}
