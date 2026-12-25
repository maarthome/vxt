//! The `CardWork` record: a V-Card's user patches, saved into the plugin's project.
//!
//! A V-Card (VC-1 or VC-2) keeps its stored patches in one table in emulated RAM, and its edit
//! buffer and selection beside or within that table (see [`card_tables`]). The record holds only
//! what the user changed: the entries that differ from the card's own factory copy, the edit
//! buffer as its `SysEx` linear image, the selected patch, and the pin. It is version-independent in
//! the same way as the work copy: it is not tied to one OS, so an update of the card or the synth
//! does not discard it.
//!
//! The layout is hand-written little-endian, like `work_copy.rs`: the magic, the version, the model,
//! the selection and the edit buffer (each optional, behind a flag), the pin, then the entries. The
//! entries are an uncompressed list of indices and one deflate stream of their bodies, so the
//! stream's length is the count times the entry length and is checked before the stream is trusted.
//! Every count is checked against the bytes that are present, so a damaged or hostile record cannot
//! make [`CardWork::decode`] allocate without bound or panic.

use std::fmt;
use std::io::{Read, Write};

use flate2::Compression;
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;

use crate::card_sysex::{CARD_PATCHES, Model};
use crate::card_tables::{self, Selected};

/// Version of the card work layout, independent of the work copy and the machine-state snapshot.
pub const CARD_WORK_VERSION: u16 = 1;

/// First bytes of every encoded card work record.
const MAGIC: [u8; 4] = *b"VXCW";

/// A V-Card's user patches at one moment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardWork {
    /// The card the record belongs to.
    pub model: Model,
    /// The patch the card had selected, when the card's RAM holds it (see [`card_tables::selected`]).
    pub selected: Option<Selected>,
    /// The edit buffer as the card's `SysEx` linear image, [`Model::image_len`] bytes, when known.
    pub edit_buffer: Option<Vec<u8>>,
    /// The changed table entries as `(index, body)`, in ascending index order.
    pub entries: Vec<(u16, Vec<u8>)>,
    /// Kept as it is: the plugin must not write the card's work over this record until it is
    /// restored. Saved with the record, so the pin holds when the project is opened again.
    pub pinned: bool,
}

/// Why [`CardWork::decode`] refused a record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CardWorkError {
    /// Not a card work record.
    Magic,
    /// A record written by a layout version this build does not know.
    Version(u16),
    /// The record ends before its last field.
    Truncated,
    /// The record is whole but inconsistent; the text says what is wrong.
    Invalid(&'static str),
}

impl fmt::Display for CardWorkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Magic => write!(f, "not a card work record"),
            Self::Version(v) => write!(f, "card work version {v} is not supported"),
            Self::Truncated => write!(f, "card work is cut short"),
            Self::Invalid(why) => write!(f, "card work is damaged: {why}"),
        }
    }
}

impl std::error::Error for CardWorkError {}

impl CardWork {
    /// The record as bytes, as [`decode`](Self::decode) reads them back.
    ///
    /// The edit buffer must be [`Model::image_len`] bytes, which is what the decoder reads.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&CARD_WORK_VERSION.to_le_bytes());
        out.push(match self.model {
            Model::Vc1 => 1,
            Model::Vc2 => 2,
        });
        match self.selected {
            Some(s) => out.extend_from_slice(&[1, s.set, s.patch]),
            None => out.push(0),
        }
        match &self.edit_buffer {
            Some(buffer) => {
                debug_assert_eq!(buffer.len(), self.model.image_len(), "edit buffer length");
                out.push(1);
                out.extend_from_slice(buffer);
            }
            None => out.push(0),
        }
        out.push(u8::from(self.pinned));

        out.extend_from_slice(
            &u32::try_from(self.entries.len())
                .expect("card work entries under 4 GiB")
                .to_le_bytes(),
        );
        let mut bodies =
            Vec::with_capacity(self.entries.len() * card_tables::entry_len(self.model));
        for (index, body) in &self.entries {
            out.extend_from_slice(&index.to_le_bytes());
            bodies.extend_from_slice(body);
        }
        let packed = deflate(&bodies);
        out.extend_from_slice(
            &u32::try_from(packed.len())
                .expect("card work entries under 4 GiB")
                .to_le_bytes(),
        );
        out.extend_from_slice(&packed);
        out
    }

    /// Read a record written by [`encode`](Self::encode).
    ///
    /// # Errors
    /// [`CardWorkError::Magic`] when the record does not start with the magic,
    /// [`CardWorkError::Version`] for another layout version, [`CardWorkError::Truncated`] when it
    /// ends early, and [`CardWorkError::Invalid`] for anything else that is not a consistent record.
    pub fn decode(bytes: &[u8]) -> Result<Self, CardWorkError> {
        let mut r = Reader(bytes);
        if r.take(4)? != MAGIC {
            return Err(CardWorkError::Magic);
        }
        let version = r.u16()?;
        if version != CARD_WORK_VERSION {
            return Err(CardWorkError::Version(version));
        }
        let model = match r.u8()? {
            1 => Model::Vc1,
            2 => Model::Vc2,
            _ => return Err(CardWorkError::Invalid("unknown card model")),
        };
        let selected = match r.u8()? {
            0 => None,
            1 => {
                let set = r.u8()?;
                let patch = r.u8()?;
                if usize::from(set) * CARD_PATCHES + usize::from(patch)
                    >= card_tables::entries(model)
                {
                    return Err(CardWorkError::Invalid("selection out of range"));
                }
                Some(Selected { set, patch })
            }
            _ => return Err(CardWorkError::Invalid("selection flag")),
        };
        let edit_buffer = match r.u8()? {
            0 => None,
            1 => Some(r.take(model.image_len())?.to_vec()),
            _ => return Err(CardWorkError::Invalid("edit buffer flag")),
        };
        let pinned = match r.u8()? {
            0 => false,
            1 => true,
            _ => return Err(CardWorkError::Invalid("pinned flag")),
        };

        let count = r.u32()? as usize;
        // The indices are read before anything is reserved for them, so a count the data cannot
        // hold is cut short here rather than allocated.
        let raw_indices = r.take(count.saturating_mul(2))?;
        let mut indices = Vec::with_capacity(count);
        for pair in raw_indices.chunks_exact(2) {
            let index = u16::from_le_bytes(pair.try_into().expect("two bytes"));
            if usize::from(index) >= card_tables::entries(model) {
                return Err(CardWorkError::Invalid("entry index out of range"));
            }
            if indices.last().is_some_and(|&previous| previous >= index) {
                return Err(CardWorkError::Invalid("entry indices not ascending"));
            }
            indices.push(index);
        }

        let packed_len = r.u32()? as usize;
        let packed = r.take(packed_len)?;
        let entry_len = card_tables::entry_len(model);
        let expected = indices
            .len()
            .checked_mul(entry_len)
            .ok_or(CardWorkError::Invalid("entry data length"))?;
        // Reading at most one byte past the expected length caps the inflation at the length the
        // count gives, so a stream that inflates further is refused without being read to its end.
        let mut bodies = Vec::with_capacity(expected);
        DeflateDecoder::new(packed)
            .take(expected as u64 + 1)
            .read_to_end(&mut bodies)
            .map_err(|_| CardWorkError::Invalid("entry data is not deflate"))?;
        if bodies.len() != expected {
            return Err(CardWorkError::Invalid("entry data length"));
        }
        let entries = indices
            .into_iter()
            .zip(bodies.chunks_exact(entry_len))
            .map(|(index, body)| (index, body.to_vec()))
            .collect();

        if !r.0.is_empty() {
            return Err(CardWorkError::Invalid("trailing bytes"));
        }
        Ok(Self {
            model,
            selected,
            edit_buffer,
            entries,
            pinned,
        })
    }

    /// Whether every entry and the edit buffer of `other` are held by `self` with equal bytes.
    ///
    /// An entry of `other` holds when `self` has the same index with the same body; an edit buffer
    /// of `other` holds when `other` has none or `self` has the same one. The selection and the pin
    /// are not compared. The entries of both must be in ascending index order, as
    /// [`decode`](Self::decode) gives them.
    #[must_use]
    pub fn holds(&self, other: &CardWork) -> bool {
        let entries_held = other.entries.iter().all(|(index, body)| {
            self.entries
                .binary_search_by_key(index, |(i, _)| *i)
                .is_ok_and(|at| self.entries[at].1 == *body)
        });
        entries_held
            && other
                .edit_buffer
                .as_ref()
                .is_none_or(|buffer| self.edit_buffer.as_ref() == Some(buffer))
    }
}

/// The bytes as one deflate stream.
fn deflate(bytes: &[u8]) -> Vec<u8> {
    let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(bytes)
        .expect("writing to a Vec cannot fail");
    encoder.finish().expect("finishing a Vec cannot fail")
}

/// A cursor over the bytes left; every read checks the length first.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], CardWorkError> {
        if self.0.len() < n {
            return Err(CardWorkError::Truncated);
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }

    fn u8(&mut self) -> Result<u8, CardWorkError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, CardWorkError> {
        Ok(u16::from_le_bytes(
            self.take(2)?.try_into().expect("two bytes"),
        ))
    }

    fn u32(&mut self) -> Result<u32, CardWorkError> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("four bytes"),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(model: Model) -> CardWork {
        let entry_len = card_tables::entry_len(model);
        CardWork {
            model,
            selected: Some(Selected { set: 0, patch: 5 }),
            edit_buffer: Some(vec![0x11; model.image_len()]),
            entries: vec![
                (0, vec![1; entry_len]),
                (5, vec![2; entry_len]),
                (63, vec![3; entry_len]),
            ],
            pinned: true,
        }
    }

    #[test]
    fn round_trip_both_models() {
        for model in [Model::Vc1, Model::Vc2] {
            let work = sample(model);
            assert_eq!(CardWork::decode(&work.encode()), Ok(work), "{model:?}");
        }
    }

    #[test]
    fn refuses_wrong_magic() {
        let mut bytes = sample(Model::Vc1).encode();
        bytes[0] = b'X';
        assert_eq!(CardWork::decode(&bytes), Err(CardWorkError::Magic));
    }

    #[test]
    fn later_version_is_reported() {
        let mut bytes = sample(Model::Vc1).encode();
        bytes[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert_eq!(CardWork::decode(&bytes), Err(CardWorkError::Version(2)));
    }

    #[test]
    fn truncated_at_every_length_never_panics() {
        for model in [Model::Vc1, Model::Vc2] {
            let bytes = sample(model).encode();
            for len in 0..bytes.len() {
                assert!(
                    CardWork::decode(&bytes[..len]).is_err(),
                    "{model:?} prefix {len}"
                );
            }
        }
    }

    #[test]
    fn wrong_entry_size_is_refused() {
        let mut work = sample(Model::Vc1);
        work.entries[1].1.pop();
        assert!(matches!(
            CardWork::decode(&work.encode()),
            Err(CardWorkError::Invalid(_))
        ));
    }

    #[test]
    fn entry_index_out_of_range_is_refused() {
        let mut work = sample(Model::Vc2);
        let entry_len = card_tables::entry_len(Model::Vc2);
        work.entries
            .push((card_tables::entries(Model::Vc2) as u16, vec![0; entry_len]));
        assert!(matches!(
            CardWork::decode(&work.encode()),
            Err(CardWorkError::Invalid(_))
        ));
    }

    #[test]
    fn huge_counts_do_not_allocate() {
        let work = CardWork {
            model: Model::Vc1,
            selected: None,
            edit_buffer: None,
            entries: Vec::new(),
            pinned: false,
        };
        let mut bytes = work.encode();
        // Magic (4), version (2), model (1), selection flag (1), edit buffer flag (1) and pin (1):
        // the entry count is the four bytes at 10.
        assert_eq!(bytes[10..14], [0, 0, 0, 0]);
        bytes[10..14].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(CardWork::decode(&bytes), Err(CardWorkError::Truncated));
    }

    #[test]
    fn holds_compares_entries_and_edit_buffer() {
        let full = sample(Model::Vc1);
        let subset = CardWork {
            selected: None,
            pinned: false,
            edit_buffer: None,
            entries: full.entries[..2].to_vec(),
            ..full.clone()
        };
        assert!(
            full.holds(&subset),
            "a subset of entries and no edit buffer is held"
        );
        assert!(!subset.holds(&full), "an entry the other lacks is not held");

        let mut changed = full.clone();
        changed.entries[0].1[0] ^= 1;
        assert!(
            !full.holds(&changed),
            "an entry with other bytes is not held"
        );

        let other_buffer = CardWork {
            edit_buffer: Some(vec![0; Model::Vc1.image_len()]),
            ..subset.clone()
        };
        assert!(
            !full.holds(&other_buffer),
            "a different edit buffer is not held"
        );

        let bare = CardWork {
            edit_buffer: None,
            ..full.clone()
        };
        assert!(
            !bare.holds(&full),
            "an edit buffer the other has and this lacks is not held"
        );
        assert!(
            bare.holds(&subset),
            "no edit buffer in the other is held by any record"
        );

        let other_selection = CardWork {
            selected: Some(Selected { set: 1, patch: 2 }),
            pinned: false,
            ..subset.clone()
        };
        assert!(
            full.holds(&other_selection),
            "the selection and the pin are not compared"
        );
    }
}
