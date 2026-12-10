//! Which waves a patch plays, and moving a patch onto other wave numbers.
//!
//! A patch names its samples by wave number: each of its 16 zones has two oscillators, and an
//! oscillator of type PCM plays the wave whose number its "PCM Wave Number" parameter holds. Numbers
//! 1–224 are links to the preset waves on a stock disk; user samples start at 225, but a project may
//! replace any number with its own WAV. The offsets of these parameters come from the OS's own
//! descriptor table (as [`crate::synth_state`] reads the live patch), applied to a copy of a body in
//! RAM layout: a user slot, the temporary patch, or a `.p00` body after [`crate::p00::file_to_ram`].

use std::collections::{BTreeMap, BTreeSet};

use crate::p00::{BODY_LEN, ZONES};
use crate::synth_state::{BODY_ZONE_OFFSET, BODY_ZONE_STRIDE, ParamField};

/// Parameter id of the first patch name character (12 in a row).
const NAME_PID: usize = 0x0103;
/// Characters in a patch name.
const NAME_LEN: usize = 12;
/// Parameter id of the first zone split key (15 in a row, one per zone boundary).
const SPLIT_PID: usize = 0x0124;
/// Zone boundaries: the top key of zones 0..15.
const SPLITS: usize = ZONES - 1;
/// The highest key: a zone whose split is this reaches the top, and the zones after it get no key.
const TOP_KEY: i32 = 127;
/// Parameter ids of OSC1's type and wave number inside a zone record; OSC2's are `OSC2_DELTA` higher.
const OSC_TYPE_PID: usize = 0x02A5;
const WAVE_PID: usize = 0x02BB;
const OSC2_DELTA: usize = 0x34;
/// The oscillator type that plays a wave (`synth_state::OSC_TYPES[1]`).
const TYPE_PCM: i32 = 1;

/// The fields of one oscillator this module needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OscFields {
    kind: ParamField,
    wave: ParamField,
}

/// The places of the patch parameters that decide which waves a patch plays, read once from the
/// OS's descriptor table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatchLayout {
    name: [ParamField; NAME_LEN],
    splits: [ParamField; SPLITS],
    osc: [OscFields; 2],
}

/// One oscillator that plays a wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WaveRef {
    /// Zone, 0..16.
    pub zone: u8,
    /// Oscillator, 1 or 2.
    pub osc: u8,
    /// The wave number it plays.
    pub number: u16,
}

impl PatchLayout {
    /// The layout from the descriptor table of the running OS. `None` when the table lacks one of
    /// the parameters (the V-Synth OS is not running, or keeps its table elsewhere).
    #[must_use]
    pub fn from_xt_ram(xt_ram: &[u8]) -> Option<Self> {
        let field = |pid| ParamField::from_table(xt_ram, pid);
        let osc = |delta: usize| Some(OscFields { kind: field(OSC_TYPE_PID + delta)?, wave: field(WAVE_PID + delta)? });
        Some(Self {
            name: array(|i| field(NAME_PID + i))?,
            splits: array(|i| field(SPLIT_PID + i))?,
            osc: [osc(0)?, osc(OSC2_DELTA)?],
        })
    }

    /// The patch's name with trailing spaces removed, as the OS shows it (and names its file).
    /// A character outside printable ASCII reads as a space.
    #[must_use]
    pub fn name(&self, body: &[u8; BODY_LEN]) -> String {
        let name: String = self
            .name
            .iter()
            .map(|f| match f.read(body).and_then(|c| u8::try_from(c).ok()) {
                Some(c @ 0x20..=0x7E) => char::from(c),
                _ => ' ',
            })
            .collect();
        name.trim_end().to_owned()
    }

    /// How many zones get keys. Zone `z` ends at split `z` (its top key); once a zone reaches the
    /// top key, the zones after it are never played. Zone 0 always plays.
    #[must_use]
    pub fn active_zones(&self, body: &[u8; BODY_LEN]) -> usize {
        1 + self.splits.iter().take_while(|f| f.read(body).is_some_and(|key| key < TOP_KEY)).count()
    }

    /// Every oscillator of a played zone whose type is PCM, with its wave number. Oscillators of
    /// another type keep a wave number too, but do not play it, so they are left out; so are zones
    /// that get no key. An oscillator switched off is included: one switch brings it back.
    #[must_use]
    pub fn wave_refs(&self, body: &[u8; BODY_LEN]) -> Vec<WaveRef> {
        let mut refs = Vec::new();
        for zone in 0..self.active_zones(body) {
            let record = zone_record(body, zone);
            for (i, osc) in self.osc.iter().enumerate() {
                if osc.kind.read(record) != Some(TYPE_PCM) {
                    continue;
                }
                // Number 0 names no wave.
                if let Some(number) = osc.wave.read(record).and_then(|n| u16::try_from(n).ok()).filter(|&n| n > 0) {
                    refs.push(WaveRef { zone: zone as u8, osc: i as u8 + 1, number });
                }
            }
        }
        refs
    }

    /// The wave numbers the patch plays, each once, in order.
    #[must_use]
    pub fn used_waves(&self, body: &[u8; BODY_LEN]) -> BTreeSet<u16> {
        self.wave_refs(body).into_iter().map(|r| r.number).collect()
    }

    /// Point the patch at other wave numbers: every oscillator, in all 16 zones and of any type,
    /// whose wave number is a key of `map` gets the mapped number. Zones without keys and other
    /// oscillator types are rewritten too, so the patch keeps naming the same samples if the user
    /// later switches them on. Returns how many oscillators changed; one the parameter's range
    /// refuses is left as it was and not counted.
    pub fn remap_waves(&self, body: &mut [u8; BODY_LEN], map: &BTreeMap<u16, u16>) -> usize {
        let mut changed = 0;
        for zone in 0..ZONES {
            let start = BODY_ZONE_OFFSET + zone * BODY_ZONE_STRIDE;
            let record = &mut body[start..start + BODY_ZONE_STRIDE];
            for osc in &self.osc {
                let Some(old) = osc.wave.read(record).and_then(|n| u16::try_from(n).ok()) else { continue };
                if let Some(&new) = map.get(&old)
                    && new != old
                    && osc.wave.write(record, i32::from(new))
                {
                    changed += 1;
                }
            }
        }
        changed
    }
}

/// The bytes of zone `zone`'s record in a body in RAM layout.
fn zone_record(body: &[u8; BODY_LEN], zone: usize) -> &[u8] {
    let start = BODY_ZONE_OFFSET + zone * BODY_ZONE_STRIDE;
    &body[start..start + BODY_ZONE_STRIDE]
}

/// An array of `N` fields, or `None` if any is missing.
fn array<const N: usize>(f: impl Fn(usize) -> Option<ParamField>) -> Option<[ParamField; N]> {
    let fields: Vec<ParamField> = (0..N).map(f).collect::<Option<_>>()?;
    fields.try_into().ok()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A synthetic layout with the same kinds of fields as the OS's (bit-packed, some across bytes,
    /// a biased one), at offsets of this test's choosing.
    pub(crate) fn layout() -> PatchLayout {
        PatchLayout {
            // Name characters: 7 bits each, packed from byte 1 (as the OS's are).
            name: std::array::from_fn(|i| {
                let bit = 7 * i;
                ParamField::new(1 + bit / 8, 7, (bit % 8) as u32, 0, 0x20, 0x7F)
            }),
            // Splits: one byte each from byte 20.
            splits: std::array::from_fn(|i| ParamField::new(20 + i, 7, 1, 0, 0, 127)),
            osc: [
                OscFields { kind: ParamField::new(2, 2, 3, 0, 0, 2), wave: ParamField::new(10, 10, 5, 0, 0, 999) },
                OscFields { kind: ParamField::new(3, 2, 0, 0, 0, 2), wave: ParamField::new(40, 10, 2, 0, 0, 999) },
            ],
        }
    }

    fn zone_mut(body: &mut [u8; BODY_LEN], zone: usize) -> &mut [u8] {
        let start = BODY_ZONE_OFFSET + zone * BODY_ZONE_STRIDE;
        &mut body[start..start + BODY_ZONE_STRIDE]
    }

    /// A body with `name`, the given splits (the rest at the top key) and, per zone, the
    /// oscillators' (type, wave) pairs.
    pub(crate) fn body(layout: &PatchLayout, name: &str, splits: &[i32], zones: &[[(i32, u16); 2]]) -> [u8; BODY_LEN] {
        let mut b = [0xA5u8; BODY_LEN];
        let padded = format!("{name:<12}");
        for (f, c) in layout.name.iter().zip(padded.bytes()) {
            assert!(f.write(&mut b, i32::from(c)));
        }
        for (i, f) in layout.splits.iter().enumerate() {
            assert!(f.write(&mut b, splits.get(i).copied().unwrap_or(TOP_KEY)));
        }
        for zone in 0..ZONES {
            let oscs = zones.get(zone).copied().unwrap_or([(0, 1), (0, 1)]);
            for (osc, (kind, wave)) in layout.osc.iter().zip(oscs) {
                let record = zone_mut(&mut b, zone);
                assert!(osc.kind.write(record, kind));
                assert!(osc.wave.write(record, i32::from(wave)));
            }
        }
        b
    }

    #[test]
    fn the_name_reads_back_without_trailing_spaces() {
        let l = layout();
        assert_eq!(l.name(&body(&l, "Da 'V' Code", &[], &[])), "Da 'V' Code");
        assert_eq!(l.name(&body(&l, " HipTronic 5", &[], &[])), " HipTronic 5", "leading spaces stay");
    }

    #[test]
    fn active_zones_end_at_the_first_split_on_the_top_key() {
        let l = layout();
        assert_eq!(l.active_zones(&body(&l, "x", &[], &[])), 1);
        assert_eq!(l.active_zones(&body(&l, "x", &[66, 80, 126], &[])), 4, "a zone for key 127 alone still plays");
        let all: Vec<i32> = (0..15).map(|i| 38 + 4 * i).collect();
        assert_eq!(l.active_zones(&body(&l, "x", &all, &[])), 16);
    }

    #[test]
    fn wave_refs_list_pcm_oscillators_of_played_zones_only() {
        let l = layout();
        let b = body(&l, "x", &[60], &[[(1, 225), (0, 300)], [(2, 7), (1, 17)], [(1, 999), (1, 998)]]);
        assert_eq!(
            l.wave_refs(&b),
            [WaveRef { zone: 0, osc: 1, number: 225 }, WaveRef { zone: 1, osc: 2, number: 17 }],
            "the analog OSC2 of zone 0, the Ext In OSC1 of zone 1 and all of zone 2 (no keys) are left out"
        );
        assert_eq!(l.used_waves(&b), BTreeSet::from([17, 225]));
        let none = body(&l, "x", &[], &[[(1, 0), (1, 5)]]);
        assert_eq!(l.used_waves(&none), BTreeSet::from([5]), "wave 0 is no wave");
    }

    #[test]
    fn remap_rewrites_every_matching_oscillator_and_nothing_else() {
        let l = layout();
        let mut b = body(&l, "Keep Me", &[60], &[[(1, 17), (0, 17)], [(1, 23), (1, 5)], [(1, 17), (1, 1)]]);
        let before = b;
        let map = BTreeMap::from([(17, 225), (23, 226), (40, 227)]);
        assert_eq!(l.remap_waves(&mut b, &map), 4);
        let r = |b: &[u8; BODY_LEN], zone, osc: usize| l.osc[osc].wave.read(zone_record(b, zone)).unwrap();
        assert_eq!([r(&b, 0, 0), r(&b, 0, 1), r(&b, 1, 0), r(&b, 1, 1), r(&b, 2, 0), r(&b, 2, 1)], [225, 225, 226, 5, 225, 1]);
        assert_eq!(l.name(&b), "Keep Me");
        // Only the bits of the four wave fields differ.
        let mut back = b;
        let undo: BTreeMap<u16, u16> = map.iter().map(|(&k, &v)| (v, k)).collect();
        assert_eq!(l.remap_waves(&mut back, &undo), 4);
        assert_eq!(back, before);
        let changed: Vec<usize> = (0..BODY_LEN).filter(|&i| b[i] != before[i]).collect();
        assert!(changed.iter().all(|&i| {
            let rel = (i - BODY_ZONE_OFFSET) % BODY_ZONE_STRIDE;
            i >= BODY_ZONE_OFFSET && ((10..12).contains(&rel) || (40..42).contains(&rel))
        }), "changed bytes {changed:?}");
    }

    #[test]
    fn remap_refuses_numbers_out_of_range() {
        let l = layout();
        let mut b = body(&l, "x", &[], &[[(1, 17), (1, 17)]]);
        assert_eq!(l.remap_waves(&mut b, &BTreeMap::from([(17, 1000)])), 0);
        assert_eq!(l.used_waves(&b), BTreeSet::from([17]));
    }
}
