//! FAT16 volume access with VFAT long names, over a disk image held in memory.
//!
//! [`Volume`] works on the whole image of a disk (an MBR with a FAT16 partition, or an image that
//! starts with the boot sector) and edits it in place: list, read, write (create or replace),
//! remove, and create directories. It is written for the V-Synth XT's internal disk, which the OS
//! formats as one FAT16 partition with 2 KB clusters and names files with long names such as
//! `001 Da 'V' Code.P00`, so it follows what that OS and Windows write: `~N` short names, long-name
//! entries with checksums, both FAT copies kept equal.
//!
//! [`format`] makes a new image of that kind (an MBR and one empty FAT16 partition), for the PC
//! card the XT's OS also reads.
//!
//! Every operation checks what it needs (names, paths, free space, directory room, intact cluster
//! chains) before it changes a byte, so a failed call leaves the image as it was. The volume does
//! not track which bytes changed: callers that mirror the image onto storage compare it with the
//! previous copy (as `ssfdc::write_logical_in_place` does for the XT's NAND).

mod format;
mod name;
#[cfg(test)]
mod tests;

pub use format::{FormatError, MAX_FORMAT_BYTES, MIN_FORMAT_BYTES, format};

use thiserror::Error;

/// Bytes per directory entry.
const DIR_ENTRY: usize = 32;
/// First byte of a deleted entry.
const DELETED: u8 = 0xE5;
/// First byte of the entry that ends a directory: it and everything after it are unused.
const END: u8 = 0x00;
/// Entry attribute: volume label.
const ATTR_VOLUME: u8 = 0x08;
/// Entry attribute: directory.
const ATTR_DIR: u8 = 0x10;
/// Entry attribute: archive, set on files written here like any FAT driver does.
const ATTR_ARCHIVE: u8 = 0x20;
/// FAT value of a free cluster.
const FAT_FREE: u16 = 0x0000;
/// FAT value of a bad cluster.
const FAT_BAD: u16 = 0xFFF7;
/// FAT values from here up end a chain.
const FAT_EOC_MIN: u16 = 0xFFF8;
/// FAT value written to end a chain.
const FAT_EOC: u16 = 0xFFFF;
/// Fewest clusters a FAT16 volume has; fewer means FAT12, which this crate does not read.
const MIN_CLUSTERS: usize = 4085;
/// Most clusters a FAT16 volume has.
const MAX_CLUSTERS: usize = 65_524;
/// Most entries a directory may hold (FAT limits a directory to 2 MB).
const MAX_DIR_ENTRIES: usize = 65_536;
/// MBR partition types of FAT16 partitions (small, large, LBA).
const FAT16_TYPES: [u8; 3] = [0x04, 0x06, 0x0E];
/// Write date of new entries: 2005-03-17, the date the V-Synth XT's OS stamps on its own files
/// (it has no clock and leaves the times and the other dates zero).
const WRITE_DATE: u16 = 0x3271;

/// Errors from [`Volume`] operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum Error {
    /// The image holds no FAT16 volume this crate can read.
    #[error("not a FAT16 volume: {0}")]
    NotFat16(&'static str),
    /// A path component does not exist.
    #[error("{path}: not found")]
    NotFound { path: String },
    /// A path component that must be a directory is a file.
    #[error("{path}: not a directory")]
    NotADirectory { path: String },
    /// The operation needs a file but the path names a directory.
    #[error("{path}: is a directory")]
    IsADirectory { path: String },
    /// [`Volume::create_dir`] found a file or directory with that name.
    #[error("{path}: already exists")]
    AlreadyExists { path: String },
    /// [`Volume::remove`] was asked to remove a directory that still has entries.
    #[error("{path}: directory not empty")]
    DirectoryNotEmpty { path: String },
    /// The name cannot be stored as a FAT long name.
    #[error("invalid name {name:?}: {reason}")]
    InvalidName { name: String, reason: &'static str },
    /// The name has more than 255 UTF-16 units.
    #[error("name {name:?} is too long ({units} UTF-16 units, at most 255)")]
    NameTooLong { name: String, units: usize },
    /// The file is larger than a FAT directory entry can describe (4 GB - 1).
    #[error("{size} bytes is too large for a FAT file")]
    FileTooLarge { size: usize },
    /// Not enough free clusters; nothing was changed.
    #[error("not enough space: {needed} bytes needed, {free} free")]
    NoSpace { needed: u64, free: u64 },
    /// The directory has no room for the entries (the root's size is fixed).
    #[error("{path}: directory full")]
    DirectoryFull { path: String },
    /// Every `~N` short name for this name is taken.
    #[error("no free short name for {name:?}")]
    NoShortName { name: String },
    /// The cluster chain starting at `cluster` loops, leaves the volume, reaches a free or bad
    /// cluster, or is shorter than the file's size.
    #[error("corrupt cluster chain starting at cluster {cluster}")]
    CorruptChain { cluster: u16 },
}

/// A file or directory found by [`Volume::list`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// The long name, or the short name when the entry has no (valid) long name.
    pub name: String,
    /// The 8.3 name, as `BASE.EXT`.
    pub short_name: String,
    /// Size in bytes (0 for directories).
    pub size: u32,
    /// Whether the entry is a directory.
    pub is_dir: bool,
}

/// A directory: the fixed root area, or a subdirectory by its first cluster.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dir {
    Root,
    Sub(u16),
}

/// A directory entry as found on disk, with where it lives.
#[derive(Clone, Debug)]
struct Found {
    entry: Entry,
    raw_short: [u8; 11],
    attr: u8,
    cluster: u16,
    /// Byte offsets of the entry's long-name slots followed by its short-name slot.
    slots: Vec<usize>,
}

impl Found {
    /// `.` and `..` and the volume label: present on disk, never matched by name.
    fn is_special(&self) -> bool {
        self.attr & ATTR_VOLUME != 0 || self.raw_short[0] == b'.'
    }

    fn matches(&self, name: &str) -> bool {
        !self.is_special()
            && (name::same_name(&self.entry.name, name)
                || name::same_name(&self.entry.short_name, name))
    }
}

/// Where the entries of a new name go in a directory.
struct Placement {
    /// Byte offsets of existing free slots to use, in order.
    slots: Vec<usize>,
    /// Clusters to add to the directory for the remaining slots.
    grow: usize,
    /// Whether the slots reach the directory's end marker, so a new one must follow them.
    past_end: bool,
}

/// A FAT16 volume inside a disk image.
pub struct Volume<'a> {
    disk: &'a mut [u8],
    geo: Geometry,
}

/// Where the parts of a volume are. All offsets are byte offsets into the whole image.
#[derive(Clone, Copy, Debug)]
struct Geometry {
    /// First FAT copy.
    fat: usize,
    /// Bytes per FAT copy.
    fat_bytes: usize,
    /// Number of FAT copies.
    fats: usize,
    /// Root directory area.
    root: usize,
    /// Entries in the root directory area.
    root_entries: usize,
    /// First data cluster (cluster 2).
    data: usize,
    cluster_bytes: usize,
    /// Data clusters; valid cluster numbers are `2..clusters + 2`.
    clusters: usize,
}

fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// Splits `path` into its components; `/` and `\` both separate, empty components are ignored.
fn components(path: &str) -> Vec<&str> {
    path.split(['/', '\\']).filter(|c| !c.is_empty()).collect()
}

impl Geometry {
    /// Reads and checks the BPB of the boot sector at byte `start`.
    fn read(disk: &[u8], start: usize) -> Result<Self, Error> {
        let bpb = disk
            .get(start..start + 512)
            .ok_or(Error::NotFat16("boot sector beyond the end of the image"))?;
        let bps = u16_at(bpb, 11) as usize;
        let spc = bpb[13] as usize;
        let reserved = u16_at(bpb, 14) as usize;
        let fats = bpb[16] as usize;
        let root_entries = u16_at(bpb, 17) as usize;
        let total16 = u16_at(bpb, 19) as usize;
        let spf = u16_at(bpb, 22) as usize;
        let total = if total16 == 0 {
            u32_at(bpb, 32) as usize
        } else {
            total16
        };
        if !matches!(bps, 512 | 1024 | 2048 | 4096) {
            return Err(Error::NotFat16("bad sector size"));
        }
        if !spc.is_power_of_two() || spc * bps > 65_536 {
            return Err(Error::NotFat16("bad sectors per cluster"));
        }
        if reserved == 0 || fats == 0 || spf == 0 || root_entries == 0 {
            return Err(Error::NotFat16(
                "zero reserved sectors, FATs, FAT size or root entries",
            ));
        }
        let root_sectors = (root_entries * DIR_ENTRY).div_ceil(bps);
        let meta = reserved + fats * spf + root_sectors;
        if total <= meta {
            return Err(Error::NotFat16("no data area"));
        }
        let clusters = (total - meta) / spc;
        if !(MIN_CLUSTERS..=MAX_CLUSTERS).contains(&clusters) {
            return Err(Error::NotFat16("cluster count outside the FAT16 range"));
        }
        if spf * bps / 2 < clusters + 2 {
            return Err(Error::NotFat16("FAT too small for the clusters"));
        }
        if start + total * bps > disk.len() {
            return Err(Error::NotFat16(
                "volume extends beyond the end of the image",
            ));
        }
        let fat = start + reserved * bps;
        let root = fat + fats * spf * bps;
        let data = start + meta * bps;
        Ok(Self {
            fat,
            fat_bytes: spf * bps,
            fats,
            root,
            root_entries,
            data,
            cluster_bytes: spc * bps,
            clusters,
        })
    }
}

/// The geometry of the FAT16 volume in `disk`: the first FAT16 partition of its MBR, or the whole
/// image when it starts with a FAT16 boot sector.
fn locate(disk: &[u8]) -> Result<Geometry, Error> {
    if disk.len() < 512 {
        return Err(Error::NotFat16("image smaller than one sector"));
    }
    // A boot sector starts with a jump instruction; an MBR starts with code or zeros.
    if matches!(disk[0], 0xEB | 0xE9)
        && let Ok(geo) = Geometry::read(disk, 0)
    {
        return Ok(geo);
    }
    if u16_at(disk, 510) != 0xAA55 {
        return Err(Error::NotFat16("no boot signature in sector 0"));
    }
    let mut last = Error::NotFat16("no FAT16 partition in the MBR");
    for i in 0..4 {
        let entry = 446 + i * 16;
        let lba = u32_at(disk, entry + 8) as usize;
        if !FAT16_TYPES.contains(&disk[entry + 4]) || lba == 0 {
            continue;
        }
        // MBR addresses are in 512-byte sectors whatever the volume's sector size.
        match lba.checked_mul(512) {
            Some(start) => match Geometry::read(disk, start) {
                Ok(geo) => return Ok(geo),
                Err(e) => last = e,
            },
            None => last = Error::NotFat16("partition start out of range"),
        }
    }
    Err(last)
}

/// Size and free space of a FAT16 volume, read without changing or borrowing the image mutably.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Usage {
    /// Bytes in data clusters.
    pub total_bytes: u64,
    /// Bytes in free clusters.
    pub free_bytes: u64,
    /// Bytes per cluster.
    pub cluster_bytes: usize,
}

/// The size and free space of the FAT16 volume in `disk` (as [`Volume::open`] finds it), from its
/// boot sector and first FAT only.
///
/// # Errors
///
/// [`Error::NotFat16`] as for [`Volume::open`].
pub fn usage(disk: &[u8]) -> Result<Usage, Error> {
    let geo = locate(disk)?;
    let free = (2..geo.clusters + 2).filter(|&c| u16_at(disk, geo.fat + c * 2) == FAT_FREE).count();
    Ok(Usage {
        total_bytes: (geo.clusters * geo.cluster_bytes) as u64,
        free_bytes: (free * geo.cluster_bytes) as u64,
        cluster_bytes: geo.cluster_bytes,
    })
}

impl<'a> Volume<'a> {
    /// Opens the FAT16 volume in `disk`: the first FAT16 partition of its MBR, or the whole image
    /// when it starts with a FAT16 boot sector.
    ///
    /// # Errors
    ///
    /// [`Error::NotFat16`] when no partition or boot sector describes a FAT16 volume that fits in
    /// the image.
    pub fn open(disk: &'a mut [u8]) -> Result<Self, Error> {
        let geo = locate(disk)?;
        Ok(Self { disk, geo })
    }

    /// Bytes per cluster, the unit files are allocated in.
    #[must_use]
    pub fn cluster_bytes(&self) -> usize {
        self.geo.cluster_bytes
    }

    /// Bytes in free clusters.
    #[must_use]
    pub fn free_bytes(&self) -> u64 {
        (self.free_clusters() * self.geo.cluster_bytes) as u64
    }

    /// Lists the directory at `path` (`""` or `"/"` is the root), without `.`, `..` and the
    /// volume label. Names match case-insensitively on the long or the short name.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] or [`Error::NotADirectory`] for a bad path, [`Error::CorruptChain`] for a
    /// damaged directory.
    pub fn list(&self, path: &str) -> Result<Vec<Entry>, Error> {
        let dir = self.resolve_dir(&components(path))?;
        Ok(self
            .scan(dir)?
            .into_iter()
            .filter(|f| !f.is_special())
            .map(|f| f.entry)
            .collect())
    }

    /// Reads the file at `path`.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`], [`Error::NotADirectory`] or [`Error::IsADirectory`] for a bad path,
    /// [`Error::CorruptChain`] when the file's clusters do not form a chain as long as its size.
    pub fn read(&self, path: &str) -> Result<Vec<u8>, Error> {
        let (_, found) = self.find(path)?;
        if found.entry.is_dir {
            return Err(Error::IsADirectory {
                path: path.to_owned(),
            });
        }
        let size = found.entry.size as usize;
        let mut out = Vec::with_capacity(size);
        for c in self.file_chain(&found)? {
            let o = self.cluster_off(c);
            let n = self.geo.cluster_bytes.min(size - out.len());
            out.extend_from_slice(&self.disk[o..o + n]);
        }
        Ok(out)
    }

    /// Writes `data` as the file at `path`, replacing a file of the same name (matched
    /// case-insensitively on its long or short name; the new name is stored as given). The parent
    /// directory must exist.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidName`] or [`Error::NameTooLong`] for the file name, [`Error::NotFound`] or
    /// [`Error::NotADirectory`] for the parent, [`Error::IsADirectory`] when `path` is a directory,
    /// [`Error::NoSpace`], [`Error::DirectoryFull`], [`Error::FileTooLarge`],
    /// [`Error::NoShortName`], or [`Error::CorruptChain`] when the replaced file or the directory
    /// is damaged. On error nothing has been changed.
    pub fn write(&mut self, path: &str, data: &[u8]) -> Result<(), Error> {
        let size =
            u32::try_from(data.len()).map_err(|_| Error::FileTooLarge { size: data.len() })?;
        let clusters = data.len().div_ceil(self.geo.cluster_bytes);
        let chain = self.create(path, ATTR_ARCHIVE, size, clusters)?;
        for (c, part) in chain.iter().zip(data.chunks(self.geo.cluster_bytes)) {
            let o = self.cluster_off(*c);
            self.disk[o..o + part.len()].copy_from_slice(part);
            // Zero the slack so the image does not depend on what the cluster held before.
            self.disk[o + part.len()..o + self.geo.cluster_bytes].fill(0);
        }
        Ok(())
    }

    /// Creates the directory `path` (with its `.` and `..` entries). The parent must exist.
    ///
    /// # Errors
    ///
    /// [`Error::AlreadyExists`] when the name is taken, and the errors of [`Volume::write`].
    pub fn create_dir(&mut self, path: &str) -> Result<(), Error> {
        let comps = components(path);
        let Some((name, parent)) = comps.split_last() else {
            return Err(Error::AlreadyExists {
                path: path.to_owned(),
            });
        };
        let parent_dir = self.resolve_dir(parent)?;
        if self.scan(parent_dir)?.iter().any(|f| f.matches(name)) {
            return Err(Error::AlreadyExists {
                path: path.to_owned(),
            });
        }
        let chain = self.create(path, ATTR_DIR, 0, 1)?;
        let c = chain[0];
        let o = self.cluster_off(c);
        self.disk[o..o + self.geo.cluster_bytes].fill(0);
        let parent_cluster = match parent_dir {
            Dir::Root => 0,
            Dir::Sub(p) => p,
        };
        let dots = [(b".          ", c), (b"..         ", parent_cluster)];
        for (i, (raw, cluster)) in dots.into_iter().enumerate() {
            let e = short_entry(raw, ATTR_DIR, cluster, 0);
            self.disk[o + i * DIR_ENTRY..o + (i + 1) * DIR_ENTRY].copy_from_slice(&e);
        }
        Ok(())
    }

    /// Removes the file or empty directory at `path`.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] or [`Error::NotADirectory`] for a bad path, [`Error::DirectoryNotEmpty`],
    /// [`Error::CorruptChain`]. On error nothing has been changed.
    pub fn remove(&mut self, path: &str) -> Result<(), Error> {
        let (_, found) = self.find(path)?;
        let chain = if found.entry.is_dir {
            let dir = Dir::Sub(found.cluster);
            if found.cluster == 0 {
                return Err(Error::CorruptChain { cluster: 0 });
            }
            if self.scan(dir)?.iter().any(|f| !f.is_special()) {
                return Err(Error::DirectoryNotEmpty {
                    path: path.to_owned(),
                });
            }
            self.chain(found.cluster)?
        } else {
            self.file_chain(&found)?
        };
        self.release(&found, &chain);
        Ok(())
    }

    /// Makes a directory entry named by the last component of `path` with `clusters` clusters
    /// allocated (chained, contents untouched), replacing a file of that name. Returns the chain.
    /// Checks everything before it changes anything.
    fn create(
        &mut self,
        path: &str,
        attr: u8,
        size: u32,
        clusters: usize,
    ) -> Result<Vec<u16>, Error> {
        let comps = components(path);
        let Some((name, parent)) = comps.split_last() else {
            return Err(Error::InvalidName {
                name: path.to_owned(),
                reason: "empty",
            });
        };
        let units = name::validate(name)?;
        let dir = self.resolve_dir(parent)?;
        let found = self.scan(dir)?;
        let existing = found.iter().find(|f| f.matches(name));
        if existing.is_some_and(|f| f.entry.is_dir) {
            return Err(Error::IsADirectory {
                path: path.to_owned(),
            });
        }
        let old_chain = existing
            .map(|f| self.file_chain(f))
            .transpose()?
            .unwrap_or_default();
        let short = name::short_name(name, |raw| {
            found
                .iter()
                .any(|f| f.raw_short == *raw && existing.is_none_or(|e| e.slots != f.slots))
        })
        .ok_or_else(|| Error::NoShortName {
            name: (*name).to_owned(),
        })?;
        let lfn = if short.needs_lfn {
            name::lfn_entries(&units, name::checksum(&short.raw))
        } else {
            Vec::new()
        };
        let freed: &[usize] = existing.map_or(&[], |f| &f.slots);
        let place = self.place(dir, freed, lfn.len() + 1, parent)?;

        let needed = clusters + place.grow;
        let free = self.free_clusters() + old_chain.len();
        if needed > free {
            return Err(Error::NoSpace {
                needed: (needed * self.geo.cluster_bytes) as u64,
                free: (free * self.geo.cluster_bytes) as u64,
            });
        }

        // Checks done: from here on nothing fails.
        if let Some(f) = existing.cloned() {
            self.release(&f, &old_chain);
        }
        let mut slots = place.slots;
        if place.grow > 0 {
            slots.extend(self.grow_dir(dir, place.grow));
        }
        let chain = self.alloc(clusters);
        let first = chain.first().copied().unwrap_or(0);
        let entries = lfn
            .iter()
            .copied()
            .chain([short_entry(&short.raw, attr, first, size)]);
        let mut last = 0;
        for (o, e) in slots.iter().zip(entries) {
            self.disk[*o..*o + DIR_ENTRY].copy_from_slice(&e);
            last = *o;
        }
        if place.past_end {
            self.mark_end_after(dir, last);
        }
        Ok(chain)
    }

    /// Finds room for `n` consecutive entries in `dir`, counting `freed` (the slots of the entry
    /// being replaced) as free. Grows a subdirectory by whole clusters when it has no such run.
    fn place(
        &self,
        dir: Dir,
        freed: &[usize],
        n: usize,
        path: &[&str],
    ) -> Result<Placement, Error> {
        let slots = self.dir_slots(dir)?;
        let end = slots
            .iter()
            .position(|&o| self.disk[o] == END)
            .unwrap_or(slots.len());
        let free =
            |i: usize| i >= end || self.disk[slots[i]] == DELETED || freed.contains(&slots[i]);
        let mut run = 0;
        for i in 0..slots.len() {
            run = if free(i) { run + 1 } else { 0 };
            if run == n {
                let start = i + 1 - n;
                return Ok(Placement {
                    slots: slots[start..=i].to_vec(),
                    grow: 0,
                    past_end: i >= end,
                });
            }
        }
        let full = || Error::DirectoryFull {
            path: if path.is_empty() {
                "/".to_owned()
            } else {
                path.join("/")
            },
        };
        if dir == Dir::Root {
            return Err(full());
        }
        // The free run at the end of the directory continues into the new clusters.
        let per_cluster = self.geo.cluster_bytes / DIR_ENTRY;
        let grow = (n - run).div_ceil(per_cluster);
        if slots.len() + grow * per_cluster > MAX_DIR_ENTRIES {
            return Err(full());
        }
        Ok(Placement {
            slots: slots[slots.len() - run..].to_vec(),
            grow,
            past_end: true,
        })
    }

    /// Makes sure the directory ends right after the slot at `last`: readers stop at the first
    /// entry whose first byte is zero, and slots past an old end marker may hold stale data.
    fn mark_end_after(&mut self, dir: Dir, last: usize) {
        let Ok(slots) = self.dir_slots(dir) else {
            return;
        };
        if let Some(i) = slots.iter().position(|&o| o == last)
            && let Some(&next) = slots.get(i + 1)
        {
            self.disk[next] = END;
        }
    }

    /// Appends `n` zeroed clusters to subdirectory `dir`; returns the byte offsets of their slots.
    /// The caller has checked that the clusters are free and the chain is intact.
    fn grow_dir(&mut self, dir: Dir, n: usize) -> Vec<usize> {
        let Dir::Sub(first) = dir else {
            unreachable!("the root directory does not grow")
        };
        let last = *self
            .chain(first)
            .expect("checked")
            .last()
            .expect("non-empty");
        let added = self.alloc(n);
        self.fat_set(last, added[0]);
        let mut slots = Vec::new();
        for &c in &added {
            let o = self.cluster_off(c);
            self.disk[o..o + self.geo.cluster_bytes].fill(0);
            slots.extend((0..self.geo.cluster_bytes / DIR_ENTRY).map(|i| o + i * DIR_ENTRY));
        }
        slots
    }

    /// Frees `chain` and marks the entry's slots deleted.
    fn release(&mut self, found: &Found, chain: &[u16]) {
        for &c in chain {
            self.fat_set(c, FAT_FREE);
        }
        for &o in &found.slots {
            self.disk[o] = DELETED;
        }
    }

    /// Allocates `n` free clusters (lowest first) and links them into a chain.
    /// The caller has checked that there are enough.
    fn alloc(&mut self, n: usize) -> Vec<u16> {
        let got: Vec<u16> = (2..self.geo.clusters + 2)
            .map(|c| c as u16)
            .filter(|&c| self.fat_get(c) == FAT_FREE)
            .take(n)
            .collect();
        assert_eq!(got.len(), n, "free clusters were counted before allocating");
        for w in got.windows(2) {
            self.fat_set(w[0], w[1]);
        }
        if let Some(&last) = got.last() {
            self.fat_set(last, FAT_EOC);
        }
        got
    }

    fn free_clusters(&self) -> usize {
        (2..self.geo.clusters + 2)
            .filter(|&c| self.fat_get(c as u16) == FAT_FREE)
            .count()
    }

    fn fat_get(&self, c: u16) -> u16 {
        u16_at(self.disk, self.geo.fat + usize::from(c) * 2)
    }

    /// Sets a FAT entry in every FAT copy, so the copies stay equal.
    fn fat_set(&mut self, c: u16, v: u16) {
        for i in 0..self.geo.fats {
            let o = self.geo.fat + i * self.geo.fat_bytes + usize::from(c) * 2;
            self.disk[o..o + 2].copy_from_slice(&v.to_le_bytes());
        }
    }

    fn cluster_off(&self, c: u16) -> usize {
        self.geo.data + (usize::from(c) - 2) * self.geo.cluster_bytes
    }

    fn in_range(&self, c: u16) -> bool {
        (2..self.geo.clusters + 2).contains(&usize::from(c))
    }

    /// The cluster chain starting at `first`, checked: every link stays inside the volume, never
    /// points at a free or bad cluster, and the chain ends within as many steps as there are
    /// clusters (so a loop is an error, not a hang). Errors name the chain by its first cluster.
    fn chain(&self, first: u16) -> Result<Vec<u16>, Error> {
        let corrupt = Error::CorruptChain { cluster: first };
        let mut out = Vec::new();
        let mut c = first;
        loop {
            if !self.in_range(c) || out.len() >= self.geo.clusters {
                return Err(corrupt);
            }
            out.push(c);
            match self.fat_get(c) {
                next if next >= FAT_EOC_MIN => return Ok(out),
                FAT_FREE | FAT_BAD => return Err(corrupt),
                next => c = next,
            }
        }
    }

    /// The chain of a file, checked to hold at least its size. An empty file has no clusters.
    fn file_chain(&self, found: &Found) -> Result<Vec<u16>, Error> {
        let size = found.entry.size as usize;
        if found.cluster == 0 {
            return if size == 0 {
                Ok(Vec::new())
            } else {
                Err(Error::CorruptChain { cluster: 0 })
            };
        }
        let chain = self.chain(found.cluster)?;
        if chain.len() * self.geo.cluster_bytes < size {
            return Err(Error::CorruptChain {
                cluster: found.cluster,
            });
        }
        Ok(chain)
    }

    /// Byte offsets of every slot of a directory.
    fn dir_slots(&self, dir: Dir) -> Result<Vec<usize>, Error> {
        Ok(match dir {
            Dir::Root => (0..self.geo.root_entries)
                .map(|i| self.geo.root + i * DIR_ENTRY)
                .collect(),
            Dir::Sub(first) => self
                .chain(first)?
                .into_iter()
                .flat_map(|c| {
                    let o = self.cluster_off(c);
                    (0..self.geo.cluster_bytes / DIR_ENTRY).map(move |i| o + i * DIR_ENTRY)
                })
                .collect(),
        })
    }

    /// Every entry of `dir` with its long name, including `.`, `..` and the volume label.
    fn scan(&self, dir: Dir) -> Result<Vec<Found>, Error> {
        let mut out = Vec::new();
        // Long-name entries seen since the last short entry: (first byte, units, slot offset).
        let mut lfn: Vec<(u8, u8, [u16; 13], usize)> = Vec::new();
        for o in self.dir_slots(dir)? {
            let e = &self.disk[o..o + DIR_ENTRY];
            match e[0] {
                END => break,
                DELETED => {
                    lfn.clear();
                    continue;
                }
                _ => {}
            }
            if e[11] & 0x3F == name::ATTR_LFN {
                if e[0] & name::LAST_LFN != 0 {
                    lfn.clear();
                }
                lfn.push((e[0], e[13], name::lfn_units(e), o));
                continue;
            }
            let raw_short: [u8; 11] = e[..11].try_into().expect("11 bytes");
            let short_name = name::decode_short(&raw_short, e[12]);
            let long = long_name(&lfn, name::checksum(&raw_short));
            let mut slots: Vec<usize> = if long.is_some() {
                lfn.iter().map(|l| l.3).collect()
            } else {
                Vec::new()
            };
            slots.push(o);
            lfn.clear();
            let attr = e[11];
            out.push(Found {
                entry: Entry {
                    name: long.unwrap_or_else(|| short_name.clone()),
                    short_name,
                    size: if attr & ATTR_DIR != 0 {
                        0
                    } else {
                        u32_at(e, 28)
                    },
                    is_dir: attr & ATTR_DIR != 0,
                },
                raw_short,
                attr,
                cluster: u16_at(e, 26),
                slots,
            });
        }
        Ok(out)
    }

    /// Walks `comps` from the root; every component must be a directory.
    fn resolve_dir(&self, comps: &[&str]) -> Result<Dir, Error> {
        let mut dir = Dir::Root;
        for (i, comp) in comps.iter().enumerate() {
            let here = || comps[..=i].join("/");
            let found = self
                .scan(dir)?
                .into_iter()
                .find(|f| f.matches(comp))
                .ok_or_else(|| Error::NotFound { path: here() })?;
            if !found.entry.is_dir {
                return Err(Error::NotADirectory { path: here() });
            }
            // A `..` entry to the root has cluster 0; a directory entry should never, but treat
            // it the same way rather than reading cluster 0.
            dir = if found.cluster == 0 {
                Dir::Root
            } else {
                Dir::Sub(found.cluster)
            };
        }
        Ok(dir)
    }

    /// The entry at `path` and the directory holding it.
    fn find(&self, path: &str) -> Result<(Dir, Found), Error> {
        let comps = components(path);
        let Some((name, parent)) = comps.split_last() else {
            return Err(Error::IsADirectory {
                path: path.to_owned(),
            });
        };
        let dir = self.resolve_dir(parent)?;
        let found = self
            .scan(dir)?
            .into_iter()
            .find(|f| f.matches(name))
            .ok_or_else(|| Error::NotFound {
                path: comps.join("/"),
            })?;
        Ok((dir, found))
    }
}

/// The long name carried by `lfn` (entries in disk order) when they form a valid set for a short
/// entry with checksum `sum`: numbered N (with the last flag) down to 1, same checksum. Otherwise
/// `None`, and the entry goes by its short name, as Windows does with orphaned long names.
fn long_name(lfn: &[(u8, u8, [u16; 13], usize)], sum: u8) -> Option<String> {
    let count = lfn.len();
    if count == 0 || lfn[0].0 & name::LAST_LFN == 0 {
        return None;
    }
    let ordered = lfn.iter().enumerate().all(|(i, &(seq, s, _, _))| {
        usize::from(seq & 0x1F) == count - i && s == sum && (i == 0 || seq & name::LAST_LFN == 0)
    });
    if !ordered {
        return None;
    }
    let units: Vec<u16> = lfn
        .iter()
        .rev()
        .flat_map(|l| l.2)
        .take_while(|&u| u != 0x0000 && u != 0xFFFF)
        .collect();
    Some(String::from_utf16_lossy(&units))
}

/// A short directory entry.
fn short_entry(raw: &[u8; 11], attr: u8, cluster: u16, size: u32) -> [u8; DIR_ENTRY] {
    let mut e = [0u8; DIR_ENTRY];
    e[..11].copy_from_slice(raw);
    e[11] = attr;
    e[24..26].copy_from_slice(&WRITE_DATE.to_le_bytes());
    e[26..28].copy_from_slice(&cluster.to_le_bytes());
    e[28..32].copy_from_slice(&size.to_le_bytes());
    e
}
