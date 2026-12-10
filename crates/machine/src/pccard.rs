//! A `CompactFlash` card in the XT's PC card slot: SH7750 area 5 with its PCMCIA interface.
//!
//! The space an area-5 access goes to comes from PTEA.SA, which the OS sets before each access
//! (see [`Space::from_ptea`]). Attribute memory holds the card information structure (CIS) at even
//! addresses and the configuration registers from [`CONFIG_BASE`]. Common memory and I/O space
//! hold the ATA task file. The card decodes its own address lines only: an area-5 offset is taken
//! modulo 2 KiB, as a real card sees it.
//!
//! The ATA side is PIO and polled: the card never raises IREQ and is never busy, so a command's
//! data is ready (DRQ) as soon as the command register is written. Supported: IDENTIFY DEVICE,
//! READ/WRITE SECTORS (and their MULTIPLE and no-retry forms), READ VERIFY, CHECK POWER MODE, the
//! power commands (STANDBY, IDLE, SLEEP and their immediate forms), SET FEATURES, SET MULTIPLE
//! MODE, INITIALIZE DEVICE PARAMETERS, RECALIBRATE, SEEK and FLUSH CACHE. Any other command is
//! aborted and noted in [`PcCard::unsupported`] (nothing is logged from the emulation). LBA and CHS addressing both work; an address past the
//! end of the image ends the command with IDNF.
//!
//! The card is not part of a machine snapshot: [`crate::Machine::insert_card`] attaches one.

use std::collections::BTreeSet;
use std::fmt;

/// Bytes per sector.
pub const SECTOR: usize = 512;
/// Largest image a card takes, in bytes (the 28-bit LBA limit is far above it).
pub const MAX_CARD_BYTES: usize = 4 << 30;
/// Attribute-memory offset of the configuration registers (COR, CSR, PRR, SCR at even offsets).
pub const CONFIG_BASE: u32 = 0x200;
/// The card decodes 11 address lines: area-5 offsets repeat every 2 KiB.
const WINDOW: u32 = 0x7FF;
/// Common-memory and contiguous-I/O offsets with this bit set are the data register.
const DATA_WINDOW: u32 = 0x400;

/// Why an image cannot become a card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CardError {
    /// The image is empty.
    Empty,
    /// The image length (bytes) is not a whole number of 512-byte sectors.
    NotWholeSectors(usize),
    /// The image (bytes) is larger than [`MAX_CARD_BYTES`].
    TooLarge(usize),
    /// A card is already in the slot.
    SlotOccupied,
}

impl fmt::Display for CardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "the card image is empty"),
            Self::NotWholeSectors(n) => write!(f, "the card image ({n} bytes) is not a whole number of 512-byte sectors"),
            Self::TooLarge(n) => write!(f, "the card image ({n} bytes) is larger than {MAX_CARD_BYTES} bytes"),
            Self::SlotOccupied => write!(f, "a card is already inserted"),
        }
    }
}

impl std::error::Error for CardError {}

/// The PCMCIA space of an area-5 access, from PTEA.SA (bits 2..0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    /// SA = 0: undefined; the card does not respond.
    None,
    /// SA = 1: dynamic bus sizing I/O, SA = 2: 8-bit I/O, SA = 3: 16-bit I/O.
    Io {
        /// 16-bit cycles (SA = 1 or 3); 8-bit cycles otherwise.
        wide: bool,
    },
    /// SA = 4: 8-bit common memory, SA = 5: 16-bit common memory.
    Common {
        /// 16-bit cycles.
        wide: bool,
    },
    /// SA = 6: 8-bit attribute memory, SA = 7: 16-bit attribute memory.
    Attribute,
}

impl Space {
    /// The space PTEA selects.
    #[must_use]
    pub const fn from_ptea(ptea: u32) -> Self {
        match ptea & 7 {
            0 => Self::None,
            1 | 3 => Self::Io { wide: true },
            2 => Self::Io { wide: false },
            4 => Self::Common { wide: false },
            5 => Self::Common { wide: true },
            _ => Self::Attribute,
        }
    }
}

/// Changed sectors of a card, as one contiguous run: write `data` at byte `offset` of the image
/// file to bring it up to date.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardWrite {
    /// Byte offset in the image (a multiple of 512).
    pub offset: u64,
    /// The sectors' current contents (a multiple of 512 bytes).
    pub data: Vec<u8>,
}

/// Status register bits.
const ST_DRDY: u8 = 0x40;
const ST_DSC: u8 = 0x10;
const ST_DRQ: u8 = 0x08;
const ST_ERR: u8 = 0x01;
const ST_IDLE: u8 = ST_DRDY | ST_DSC;
/// Error register bits.
const ER_ABRT: u8 = 0x04;
const ER_IDNF: u8 = 0x10;
/// Device control: software reset.
const DC_SRST: u8 = 0x04;
/// Drive/head register: LBA addressing.
const DH_LBA: u8 = 0x40;
/// `Ata::lba` of a data phase that moves no image sector (IDENTIFY).
const NO_SECTOR: u32 = u32::MAX;
/// Configuration option register: soft reset bit, configuration index bits.
const COR_SRESET: u8 = 0x80;
const COR_INDEX: u8 = 0x3F;

/// What the data register is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Transfer {
    /// No data phase.
    None,
    /// The host reads `buf` (IDENTIFY data or a sector).
    Read,
    /// The host fills `buf`, which goes to `sector` when full.
    Write,
}

/// The ATA task file and the data phase of the current command.
#[derive(Clone, Debug)]
struct Ata {
    error: u8,
    features: u8,
    count: u8,
    sector: u8,
    cyl_lo: u8,
    cyl_hi: u8,
    head: u8,
    status: u8,
    devctl: u8,
    /// Translation for CHS addresses: heads and sectors per track (INITIALIZE DEVICE PARAMETERS
    /// changes them).
    heads: u32,
    spt: u32,
    transfer: Transfer,
    buf: [u8; SECTOR],
    /// Bytes of `buf` that belong to the transfer (512, or less for nothing).
    len: usize,
    pos: usize,
    /// The sector `buf` came from or goes to (reads and writes).
    lba: u32,
    /// Sectors of the command after the one in `buf`.
    remaining: u32,
}

impl Ata {
    /// The state after power-on or a reset: the ATA signature, ready.
    fn reset(heads: u32, spt: u32) -> Self {
        Self {
            error: 0x01, // diagnostic code: no error
            features: 0,
            count: 1,
            sector: 1,
            cyl_lo: 0,
            cyl_hi: 0,
            head: 0xA0,
            status: ST_IDLE,
            devctl: 0,
            heads,
            spt,
            transfer: Transfer::None,
            buf: [0; SECTOR],
            len: 0,
            pos: 0,
            lba: 0,
            remaining: 0,
        }
    }
}

/// One `CompactFlash` card backed by a raw disk image (sector 0 first) held in memory.
#[derive(Clone)]
pub struct PcCard {
    image: Vec<u8>,
    /// Sectors written since the last [`PcCard::take_writes`].
    dirty: BTreeSet<u32>,
    cis: Vec<u8>,
    /// Configuration registers: COR, CSR, PRR, SCR.
    config: [u8; 4],
    ata: Ata,
    /// The slot powers the card and does not hold it in reset (see [`PcCard::set_slot_lines`]).
    active: bool,
    /// Unsupported commands the OS sent (aborted), for diagnostics: see [`PcCard::unsupported`].
    unsupported: BTreeSet<u8>,
    /// Commands executed, for diagnostics.
    pub commands: u64,
}

impl fmt::Debug for PcCard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PcCard")
            .field("bytes", &self.image.len())
            .field("dirty_sectors", &self.dirty.len())
            .field("config", &self.config)
            .field("status", &self.ata.status)
            .field("active", &self.active)
            .finish_non_exhaustive()
    }
}

/// Append a CIS tuple: code, link (body length), body.
fn tuple(out: &mut Vec<u8>, code: u8, body: &[u8]) {
    out.push(code);
    out.push(body.len() as u8);
    out.extend_from_slice(body);
}

/// The card's CIS: a `CompactFlash` fixed disk with an ATA interface, configurable as memory mapped,
/// contiguous I/O, or primary or secondary ATA I/O, configuration registers at [`CONFIG_BASE`].
fn cf_cis() -> Vec<u8> {
    let mut c = Vec::new();
    tuple(&mut c, 0x01, &[0xD9, 0x01, 0xFF]); // DEVICE: function-specific, 250 ns, 2 KiB
    tuple(&mut c, 0x1C, &[0x03, 0xD9, 0x01, 0xFF]); // DEVICE_OC: 3.3 V
    tuple(&mut c, 0x18, &[0xDF, 0x01]); // JEDEC_C
    tuple(&mut c, 0x20, &[0x45, 0x00, 0x01, 0x04]); // MANFID
    let mut vers = vec![0x04, 0x01];
    for s in ["VXT", "EMULATED CF CARD", "1.0"] {
        vers.extend_from_slice(s.as_bytes());
        vers.push(0);
    }
    vers.push(0xFF);
    tuple(&mut c, 0x15, &vers); // VERS_1
    tuple(&mut c, 0x21, &[0x04, 0x01]); // FUNCID: fixed disk, configure at POST
    tuple(&mut c, 0x22, &[0x01, 0x01]); // FUNCE: ATA interface
    tuple(&mut c, 0x22, &[0x02, 0x0C, 0x0F]); // FUNCE: ATA features
    // CONFIG: 2-byte base address, last index 3, base 0x0200, registers present: COR CSR PRR SCR.
    let base = CONFIG_BASE.to_le_bytes();
    tuple(&mut c, 0x1A, &[0x01, 0x03, base[0], base[1], 0x0F]);
    // Index 0 (default): memory mapped.
    tuple(&mut c, 0x1B, &[0xC0, 0xC0, 0xA1, 0x27, 0x55, 0x4D, 0x5D, 0x75, 0x08, 0x00, 0x21]);
    tuple(&mut c, 0x1B, &[0x00, 0x01, 0x21, 0xB5, 0x1E, 0x4D]);
    // Index 1: contiguous I/O, 16 registers.
    tuple(&mut c, 0x1B, &[0xC1, 0x41, 0x99, 0x27, 0x55, 0x4D, 0x5D, 0x75, 0x64, 0xF0, 0xFF, 0xFF, 0x21]);
    tuple(&mut c, 0x1B, &[0x01, 0x01, 0x21, 0xB5, 0x1E, 0x4D]);
    // Index 2: primary ATA I/O (0x1F0, 0x3F6).
    tuple(&mut c, 0x1B, &[0xC2, 0x41, 0x99, 0x27, 0x55, 0x4D, 0x5D, 0x75, 0xEA, 0x61, 0xF0, 0x01, 0x07, 0xF6, 0x03, 0x01, 0xEE, 0x21]);
    tuple(&mut c, 0x1B, &[0x02, 0x01, 0x21, 0xB5, 0x1E, 0x4D]);
    // Index 3: secondary ATA I/O (0x170, 0x376).
    tuple(&mut c, 0x1B, &[0xC3, 0x41, 0x99, 0x27, 0x55, 0x4D, 0x5D, 0x75, 0xEA, 0x61, 0x70, 0x01, 0x07, 0x76, 0x03, 0x01, 0xEE, 0x21]);
    tuple(&mut c, 0x1B, &[0x03, 0x01, 0x21, 0xB5, 0x1E, 0x4D]);
    tuple(&mut c, 0x14, &[]); // NO_LINK
    c.push(0xFF); // END
    c
}

/// Default CHS translation: 16 heads, 63 sectors per track.
const DEFAULT_HEADS: u32 = 16;
const DEFAULT_SPT: u32 = 63;

impl PcCard {
    /// A card holding `image`.
    ///
    /// # Errors
    /// If the image is empty, not a whole number of sectors, or larger than [`MAX_CARD_BYTES`].
    pub fn new(image: Vec<u8>) -> Result<Self, CardError> {
        if image.is_empty() {
            return Err(CardError::Empty);
        }
        if !image.len().is_multiple_of(SECTOR) {
            return Err(CardError::NotWholeSectors(image.len()));
        }
        if image.len() > MAX_CARD_BYTES {
            return Err(CardError::TooLarge(image.len()));
        }
        Ok(Self {
            image,
            dirty: BTreeSet::new(),
            cis: cf_cis(),
            config: [0; 4],
            ata: Ata::reset(DEFAULT_HEADS, DEFAULT_SPT),
            active: true,
            unsupported: BTreeSet::new(),
            commands: 0,
        })
    }

    /// The image with every write so far.
    #[must_use]
    pub fn image(&self) -> &[u8] {
        &self.image
    }

    /// The image, giving up the card.
    #[must_use]
    pub fn into_image(self) -> Vec<u8> {
        self.image
    }

    /// Number of sectors.
    #[must_use]
    pub fn sectors(&self) -> u32 {
        (self.image.len() / SECTOR) as u32
    }

    /// Sectors written since the last [`PcCard::take_writes`], in order.
    #[must_use]
    pub fn dirty_sectors(&self) -> Vec<u32> {
        self.dirty.iter().copied().collect()
    }

    /// The sectors written since the last call, as contiguous runs in sector order, and forget
    /// them.
    pub fn take_writes(&mut self) -> Vec<CardWrite> {
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for s in std::mem::take(&mut self.dirty) {
            match runs.last_mut() {
                Some((_, end)) if *end == s => *end += 1,
                _ => runs.push((s, s + 1)),
            }
        }
        runs.into_iter()
            .map(|(a, b)| {
                let (lo, hi) = (a as usize * SECTOR, b as usize * SECTOR);
                CardWrite { offset: lo as u64, data: self.image[lo..hi].to_vec() }
            })
            .collect()
    }

    /// Write `data` at byte `offset` of the image from outside the OS and mark those sectors
    /// written, so [`PcCard::take_writes`] reports them. Refused (`false`, nothing written) while
    /// a command is in its data phase, or unless the range is whole sectors inside the image.
    pub fn write_image(&mut self, offset: u64, data: &[u8]) -> bool {
        let Ok(start) = usize::try_from(offset) else { return false };
        let Some(end) = start.checked_add(data.len()) else { return false };
        if self.busy() || !start.is_multiple_of(SECTOR) || !data.len().is_multiple_of(SECTOR) || end > self.image.len() {
            return false;
        }
        self.image[start..end].copy_from_slice(data);
        self.dirty.extend((start / SECTOR) as u32..(end / SECTOR) as u32);
        true
    }

    /// Whether a command is in its data phase (DRQ set): the host is part-way through a transfer.
    /// The card's transfer state is not in machine snapshots, so a snapshot should be taken while
    /// this is false (see [`crate::Machine::card_busy`]).
    #[must_use]
    pub fn busy(&self) -> bool {
        self.ata.transfer != Transfer::None
    }

    /// Set the slot's supply and reset lines. The card works only while it is powered and not
    /// held in reset; otherwise it ignores writes, reads as an undriven bus (all ones), and loses
    /// its configuration and command state, so it comes up as after power-on (configuration
    /// index 0, ATA signature, ready). A new card is powered and running.
    pub fn set_slot_lines(&mut self, powered: bool, reset: bool) {
        let active = powered && !reset;
        if !active {
            self.config = [0; 4];
            self.ata = Ata::reset(DEFAULT_HEADS, DEFAULT_SPT);
        }
        self.active = active;
    }

    /// Whether the card is powered and out of reset (see [`PcCard::set_slot_lines`]).
    #[must_use]
    pub fn active(&self) -> bool {
        self.active
    }

    /// Software reset (COR.SRESET or device control SRST): the ATA side returns to its signature.
    fn ata_reset(&mut self) {
        let (heads, spt) = (self.ata.heads, self.ata.spt);
        self.ata = Ata::reset(heads, spt);
    }

    /// The ATA commands the OS sent that this card does not support (each was aborted), in order.
    #[must_use]
    pub fn unsupported(&self) -> Vec<u8> {
        self.unsupported.iter().copied().collect()
    }

    /// CHS geometry reported by IDENTIFY: cylinders (at most 16383), heads, sectors per track.
    fn chs(&self) -> (u32, u32, u32) {
        ((self.sectors() / (DEFAULT_HEADS * DEFAULT_SPT)).min(16383), DEFAULT_HEADS, DEFAULT_SPT)
    }

    /// The IDENTIFY DEVICE data.
    fn identify(&self) -> [u8; SECTOR] {
        let mut words = [0u16; 256];
        let (cyls, heads, spt) = self.chs();
        let total = self.sectors();
        let put = |words: &mut [u16; 256], at: usize, len: usize, text: &str| {
            let mut bytes = text.as_bytes().to_vec();
            bytes.resize(len * 2, b' ');
            for (word, pair) in words[at..at + len].iter_mut().zip(bytes.chunks(2)) {
                *word = u16::from(pair[0]) << 8 | u16::from(pair[1]);
            }
        };
        words[0] = 0x848A; // CompactFlash signature: removable, not MFM
        words[1] = cyls as u16;
        words[3] = heads as u16;
        words[6] = spt as u16;
        words[7] = (total >> 16) as u16; // sectors per card
        words[8] = total as u16;
        put(&mut words, 10, 10, "VXT00000001");
        words[22] = 4; // ECC bytes on READ/WRITE LONG
        put(&mut words, 23, 4, "1.0");
        put(&mut words, 27, 20, "VXT EMULATED CF CARD");
        words[47] = 0x8001; // READ/WRITE MULTIPLE: 1 sector
        words[49] = 0x0200; // LBA supported
        words[51] = 0x0200; // PIO mode 2 timing
        words[53] = 0x0003; // words 54..58 and 64..70 valid
        let (t_heads, t_spt) = (self.ata.heads, self.ata.spt);
        let t_cyls = (total / (t_heads * t_spt).max(1)).min(16383);
        words[54] = t_cyls as u16; // current translation
        words[55] = t_heads as u16;
        words[56] = t_spt as u16;
        let capacity = t_cyls * t_heads * t_spt;
        words[57] = capacity as u16;
        words[58] = (capacity >> 16) as u16;
        words[59] = 0x0101; // multiple sector setting valid: 1
        words[60] = total as u16; // LBA capacity
        words[61] = (total >> 16) as u16;
        let mut out = [0; SECTOR];
        for (bytes, word) in out.chunks_mut(2).zip(words) {
            bytes.copy_from_slice(&word.to_le_bytes());
        }
        out
    }

    /// First sector of the command, from the task file: `None` for a CHS address that does not
    /// exist (sector 0, or a head or sector past the translation).
    fn address(&self) -> Option<u32> {
        let a = &self.ata;
        if a.head & DH_LBA != 0 {
            return Some(u32::from(a.head & 0x0F) << 24 | u32::from(a.cyl_hi) << 16 | u32::from(a.cyl_lo) << 8 | u32::from(a.sector));
        }
        let (cyl, head, sec) = (u32::from(a.cyl_hi) << 8 | u32::from(a.cyl_lo), u32::from(a.head & 0x0F), u32::from(a.sector));
        if sec == 0 || sec > a.spt || head >= a.heads {
            return None;
        }
        Some((cyl * a.heads + head) * a.spt + sec - 1)
    }

    /// Write sector `lba` back into the task file as the address of the last sector done.
    fn set_address(&mut self, lba: u32) {
        let a = &mut self.ata;
        if a.head & DH_LBA != 0 {
            a.sector = lba as u8;
            a.cyl_lo = (lba >> 8) as u8;
            a.cyl_hi = (lba >> 16) as u8;
            a.head = (a.head & 0xF0) | ((lba >> 24) as u8 & 0x0F);
        } else {
            let per_cyl = a.heads * a.spt;
            let cyl = lba / per_cyl;
            a.cyl_lo = cyl as u8;
            a.cyl_hi = (cyl >> 8) as u8;
            a.head = (a.head & 0xF0) | (((lba % per_cyl) / a.spt) as u8 & 0x0F);
            a.sector = (lba % a.spt + 1) as u8;
        }
    }

    /// End the command with an error.
    fn fail(&mut self, error: u8) {
        self.ata.error = error;
        self.ata.status = ST_IDLE | ST_ERR;
        self.ata.transfer = Transfer::None;
        self.ata.len = 0;
        self.ata.pos = 0;
    }

    /// End the command without error and without data.
    fn done(&mut self) {
        self.ata.status = ST_IDLE;
        self.ata.transfer = Transfer::None;
        self.ata.len = 0;
        self.ata.pos = 0;
    }

    /// The command's sector range, `Some((first, count))`, or the error is already set.
    fn range(&mut self) -> Option<(u32, u32)> {
        let n = if self.ata.count == 0 { 256 } else { u32::from(self.ata.count) };
        match self.address() {
            Some(a) if u64::from(a) + u64::from(n) <= u64::from(self.sectors()) => Some((a, n)),
            _ => {
                self.fail(ER_IDNF);
                None
            }
        }
    }

    /// Start a data-in phase for sector `lba`.
    fn load_sector(&mut self, lba: u32) {
        let s = lba as usize * SECTOR;
        self.ata.buf.copy_from_slice(&self.image[s..s + SECTOR]);
        self.ata.lba = lba;
        self.ata.len = SECTOR;
        self.ata.pos = 0;
        self.ata.transfer = Transfer::Read;
        self.ata.status = ST_IDLE | ST_DRQ;
    }

    /// Start a data-out phase for sector `lba`.
    fn expect_sector(&mut self, lba: u32) {
        self.ata.lba = lba;
        self.ata.len = SECTOR;
        self.ata.pos = 0;
        self.ata.transfer = Transfer::Write;
        self.ata.status = ST_IDLE | ST_DRQ;
    }

    fn command(&mut self, cmd: u8) {
        self.commands += 1;
        self.ata.error = 0;
        match cmd {
            0xEC => {
                // IDENTIFY DEVICE
                self.ata.buf = self.identify();
                self.ata.lba = NO_SECTOR;
                self.ata.len = SECTOR;
                self.ata.pos = 0;
                self.ata.remaining = 0;
                self.ata.transfer = Transfer::Read;
                self.ata.status = ST_IDLE | ST_DRQ;
            }
            0x20 | 0x21 | 0xC4 => {
                // READ SECTORS (with and without retries), READ MULTIPLE (one sector per block)
                if let Some((a, n)) = self.range() {
                    self.ata.remaining = n - 1;
                    self.load_sector(a);
                }
            }
            0x30 | 0x31 | 0xC5 | 0x38 => {
                // WRITE SECTORS, WRITE MULTIPLE, CFA WRITE WITHOUT ERASE
                if let Some((a, n)) = self.range() {
                    self.ata.remaining = n - 1;
                    self.expect_sector(a);
                }
            }
            0x40 | 0x41 => {
                // READ VERIFY SECTORS: nothing to transfer
                if let Some((a, n)) = self.range() {
                    self.set_address(a + n - 1);
                    self.ata.count = 0;
                    self.done();
                }
            }
            0xE5 | 0x98 => {
                // CHECK POWER MODE: active or idle
                self.ata.count = 0xFF;
                self.done();
            }
            0x91 => {
                // INITIALIZE DEVICE PARAMETERS: the CHS translation
                let (heads, spt) = (u32::from(self.ata.head & 0x0F) + 1, u32::from(self.ata.count));
                if spt == 0 {
                    self.fail(ER_ABRT);
                } else {
                    (self.ata.heads, self.ata.spt) = (heads, spt);
                    self.done();
                }
            }
            0x10..=0x1F | 0x70..=0x7F | 0xC6 | 0xE0..=0xE3 | 0xE6 | 0xE7 | 0xEF | 0x94..=0x97 | 0x99 => {
                // RECALIBRATE, SEEK, SET MULTIPLE MODE, the power commands, FLUSH CACHE,
                // SET FEATURES: accepted, nothing to do
                self.done();
            }
            _ => {
                self.unsupported.insert(cmd);
                self.fail(ER_ABRT);
            }
        }
    }

    /// One byte from the data register.
    fn data_read(&mut self) -> u8 {
        let a = &mut self.ata;
        if a.transfer != Transfer::Read || a.pos >= a.len {
            return 0xFF;
        }
        let v = a.buf[a.pos];
        a.pos += 1;
        if a.pos == a.len {
            self.read_block_done();
        }
        v
    }

    /// The host has read the whole buffer: record the sector as done and load the next one.
    fn read_block_done(&mut self) {
        let lba = self.ata.lba;
        if lba == NO_SECTOR {
            return self.done();
        }
        self.set_address(lba);
        self.ata.count = self.ata.count.wrapping_sub(1);
        if self.ata.remaining > 0 {
            self.ata.remaining -= 1;
            self.load_sector(lba + 1);
        } else {
            self.done();
        }
    }

    /// One byte into the data register.
    fn data_write(&mut self, v: u8) {
        let a = &mut self.ata;
        if a.transfer != Transfer::Write || a.pos >= a.len {
            return;
        }
        a.buf[a.pos] = v;
        a.pos += 1;
        if a.pos < a.len {
            return;
        }
        let lba = a.lba;
        let s = lba as usize * SECTOR;
        self.image[s..s + SECTOR].copy_from_slice(&self.ata.buf);
        self.dirty.insert(lba);
        self.set_address(lba);
        self.ata.count = self.ata.count.wrapping_sub(1);
        if self.ata.remaining > 0 {
            self.ata.remaining -= 1;
            self.expect_sector(lba + 1);
        } else {
            self.done();
        }
    }

    /// Read task-file register `reg` (0..=15, contiguous-I/O numbering; 8 and 9 are data).
    fn reg_read(&mut self, reg: u32) -> u8 {
        let a = &self.ata;
        match reg {
            0 | 8 | 9 => self.data_read(),
            1 | 0xD => a.error,
            2 => a.count,
            3 => a.sector,
            4 => a.cyl_lo,
            5 => a.cyl_hi,
            6 => a.head,
            7 | 0xE => a.status,
            // Drive address: bit 7 floats, -WTG high, inverted head bits, drive 0 selected.
            0xF => 0xC2 | (!a.head & 0x0F) << 2,
            _ => 0xFF,
        }
    }

    /// Write task-file register `reg`.
    fn reg_write(&mut self, reg: u32, v: u8) {
        match reg {
            0 | 8 | 9 => self.data_write(v),
            1 | 0xD => self.ata.features = v,
            2 => self.ata.count = v,
            3 => self.ata.sector = v,
            4 => self.ata.cyl_lo = v,
            5 => self.ata.cyl_hi = v,
            6 => self.ata.head = v | 0xA0,
            7 => self.command(v),
            0xE => {
                if self.ata.devctl & DC_SRST != 0 && v & DC_SRST == 0 {
                    self.ata_reset();
                }
                self.ata.devctl = v;
            }
            _ => {}
        }
    }

    /// The task-file register an offset of common memory or I/O space selects, `Some(0..=15)`
    /// (8 = data), or `None` when the card does not decode the offset.
    fn decode(&self, space: Space, off: u32) -> Option<u32> {
        let off = off & WINDOW;
        let io_index = self.config[0] & COR_INDEX;
        match (space, io_index) {
            (Space::Io { .. }, 2 | 3) => {
                // Primary (0x1F0..0x1F7, 0x3F6/7) or secondary (0x170.., 0x376/7) ATA I/O.
                let (base, alt) = if io_index == 2 { (0x1F0, 0x3F6) } else { (0x170, 0x376) };
                let off = off & 0x3FF;
                if (base..base + 8).contains(&off) {
                    Some(off - base)
                } else if off == alt || off == alt + 1 {
                    Some(0xE + off - alt)
                } else {
                    None
                }
            }
            _ if off & DATA_WINDOW != 0 => Some(8),
            _ => Some(off & 0xF),
        }
    }

    /// Whether register `reg` is the data register (16-bit cycles move a data word).
    const fn is_data(reg: u32) -> bool {
        matches!(reg, 0 | 8)
    }

    /// One 16-bit cycle at `off` of common memory or I/O.
    fn word_read(&mut self, space: Space, off: u32) -> u16 {
        match self.decode(space, off) {
            Some(r) if Self::is_data(r) => u16::from(self.data_read()) | u16::from(self.data_read()) << 8,
            Some(r) => u16::from(self.reg_read(r)) | u16::from(self.reg_read(r + 1)) << 8,
            None => 0xFFFF,
        }
    }

    fn word_write(&mut self, space: Space, off: u32, v: u16) {
        match self.decode(space, off) {
            Some(r) if Self::is_data(r) => {
                self.data_write(v as u8);
                self.data_write((v >> 8) as u8);
            }
            Some(r) => {
                self.reg_write(r, v as u8);
                self.reg_write(r + 1, (v >> 8) as u8);
            }
            None => {}
        }
    }

    fn byte_read(&mut self, space: Space, off: u32) -> u8 {
        self.decode(space, off).map_or(0xFF, |r| self.reg_read(r))
    }

    fn byte_write(&mut self, space: Space, off: u32, v: u8) {
        if let Some(r) = self.decode(space, off) {
            self.reg_write(r, v);
        }
    }

    /// One attribute-memory byte: the CIS at even offsets, the configuration registers.
    fn attr_read(&self, off: u32) -> u8 {
        let off = off & WINDOW;
        if (CONFIG_BASE..CONFIG_BASE + 8).contains(&off) {
            return if off & 1 == 0 { self.config[((off - CONFIG_BASE) / 2) as usize] } else { 0 };
        }
        if off & 1 != 0 {
            return 0;
        }
        self.cis.get((off / 2) as usize).copied().unwrap_or(0xFF)
    }

    fn attr_write(&mut self, off: u32, v: u8) {
        let off = off & WINDOW;
        if !(CONFIG_BASE..CONFIG_BASE + 8).contains(&off) || off & 1 != 0 {
            return;
        }
        let i = ((off - CONFIG_BASE) / 2) as usize;
        if i == 0 && v & COR_SRESET != 0 {
            // Soft reset: the configuration index returns to 0 and the ATA side resets.
            self.ata_reset();
            self.config[0] = v & COR_SRESET;
            return;
        }
        self.config[i] = v;
    }

    /// A bus read of `size` bytes at area-5 offset `off` in `space`. A wide access to a 16-bit
    /// space is made of 16-bit cycles at `off`, `off + 2`; anything else of byte cycles. The
    /// first cycle's data is in the low bits.
    pub fn read(&mut self, space: Space, off: u32, size: u8) -> u32 {
        if !self.active {
            return size_mask(size);
        }
        match space {
            Space::None => size_mask(size),
            Space::Attribute => (0..u32::from(size)).fold(0, |v, i| v | u32::from(self.attr_read(off + i)) << (8 * i)),
            Space::Io { wide } | Space::Common { wide } if wide && size >= 2 => {
                (0..u32::from(size) / 2).fold(0, |v, i| v | u32::from(self.word_read(space, off + 2 * i)) << (16 * i))
            }
            Space::Io { .. } | Space::Common { .. } => {
                (0..u32::from(size)).fold(0, |v, i| v | u32::from(self.byte_read(space, off + i)) << (8 * i))
            }
        }
    }

    /// A bus write of `size` bytes at area-5 offset `off` in `space` (cycles as for
    /// [`PcCard::read`]).
    pub fn write(&mut self, space: Space, off: u32, size: u8, v: u32) {
        if !self.active {
            return;
        }
        match space {
            Space::None => {}
            Space::Attribute => {
                for i in 0..u32::from(size) {
                    self.attr_write(off + i, (v >> (8 * i)) as u8);
                }
            }
            Space::Io { wide } | Space::Common { wide } if wide && size >= 2 => {
                for i in 0..u32::from(size) / 2 {
                    self.word_write(space, off + 2 * i, (v >> (16 * i)) as u16);
                }
            }
            Space::Io { .. } | Space::Common { .. } => {
                for i in 0..u32::from(size) {
                    self.byte_write(space, off + i, (v >> (8 * i)) as u8);
                }
            }
        }
    }
}

/// Value mask for an access of `size` bytes.
const fn size_mask(size: u8) -> u32 {
    if size >= 4 { u32::MAX } else { (1u32 << (8 * size as u32)) - 1 }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IO: Space = Space::Io { wide: true };
    const MEM: Space = Space::Common { wide: true };

    /// A card of `sectors` sectors; byte `i` of sector `s` is `s * 7 + i` (mod 256).
    fn card(sectors: usize) -> PcCard {
        let image = (0..sectors * SECTOR).map(|i| ((i / SECTOR) * 7 + i % SECTOR) as u8).collect();
        PcCard::new(image).unwrap()
    }

    fn set(c: &mut PcCard, reg: u32, v: u8) {
        c.write(IO, reg, 1, u32::from(v));
    }

    fn get(c: &mut PcCard, reg: u32) -> u8 {
        c.read(IO, reg, 1) as u8
    }

    /// Issue `cmd` for `count` sectors at LBA `lba`.
    fn lba_command(c: &mut PcCard, cmd: u8, lba: u32, count: u8) {
        set(c, 2, count);
        set(c, 3, lba as u8);
        set(c, 4, (lba >> 8) as u8);
        set(c, 5, (lba >> 16) as u8);
        set(c, 6, 0xE0 | (lba >> 24) as u8);
        set(c, 7, cmd);
    }

    /// Read one sector's worth of data words.
    fn read_block(c: &mut PcCard) -> Vec<u8> {
        (0..SECTOR / 2).flat_map(|_| (c.read(IO, 0, 2) as u16).to_le_bytes()).collect()
    }

    fn write_block(c: &mut PcCard, data: &[u8]) {
        for w in data.chunks(2) {
            c.write(IO, 0, 2, u32::from(u16::from_le_bytes([w[0], w[1]])));
        }
    }

    /// The CIS tuples read from attribute memory, as `(code, body)`, up to the end tuple.
    fn tuples(c: &mut PcCard) -> Vec<(u8, Vec<u8>)> {
        let byte = |c: &mut PcCard, i: u32| c.read(Space::Attribute, 2 * i, 1) as u8;
        let (mut out, mut i) = (Vec::new(), 0);
        loop {
            let code = byte(c, i);
            if code == 0xFF {
                return out;
            }
            let len = u32::from(byte(c, i + 1));
            out.push((code, (0..len).map(|k| byte(c, i + 2 + k)).collect()));
            i += 2 + len;
        }
    }

    #[test]
    fn outside_writes_land_in_the_image_and_are_reported_unless_busy() {
        let mut c = card(8);
        assert!(c.write_image(512, &[0xAB; 1024]));
        assert_eq!(&c.image()[512..1536], &[0xAB; 1024]);
        assert_eq!(c.take_writes(), vec![CardWrite { offset: 512, data: vec![0xAB; 1024] }]);
        // Not whole sectors, or past the end: nothing written.
        assert!(!c.write_image(100, &[0; 512]));
        assert!(!c.write_image(0, &[0; 100]));
        assert!(!c.write_image(7 * 512, &[0; 1024]));
        assert!(c.take_writes().is_empty());
        // Mid-transfer the OS owns the card.
        lba_command(&mut c, 0x20, 2, 1);
        assert!(c.busy());
        assert!(!c.write_image(0, &[1; 512]));
        assert_eq!(c.image()[0], 0);
    }

    #[test]
    fn images_must_be_whole_sectors() {
        assert_eq!(PcCard::new(Vec::new()).err(), Some(CardError::Empty));
        assert_eq!(PcCard::new(vec![0; 1000]).err(), Some(CardError::NotWholeSectors(1000)));
        assert_eq!(card(4).sectors(), 4);
    }

    #[test]
    fn cis_describes_an_ata_fixed_disk_with_configuration_registers() {
        let mut c = card(8);
        let t = tuples(&mut c);
        let find = |code: u8| t.iter().filter(move |(k, _)| *k == code).map(|(_, b)| b.clone());
        assert_eq!(find(0x21).next().unwrap(), [0x04, 0x01], "FUNCID: fixed disk");
        assert_eq!(find(0x22).next().unwrap(), [0x01, 0x01], "FUNCE: ATA interface");
        let config = find(0x1A).next().unwrap();
        let base = u32::from(config[2]) | u32::from(config[3]) << 8;
        assert_eq!(base, CONFIG_BASE);
        assert!(base <= 0x3E8);
        assert_eq!(config[4] & 1, 1, "COR present");
        let entries: Vec<u8> = find(0x1B).map(|b| b[0] & 0x3F).collect();
        assert!(entries.contains(&0) && entries.contains(&1), "{entries:?}");
        // Odd attribute bytes are not part of the CIS.
        assert_eq!(c.read(Space::Attribute, 1, 1), 0);
        // A 16-bit read has the CIS byte in the low half.
        assert_eq!(c.read(Space::Attribute, 0, 2), 0x01);
    }

    #[test]
    fn configuration_registers_hold_values_and_cor_reset_clears_the_index() {
        let mut c = card(8);
        c.write(Space::Attribute, CONFIG_BASE, 1, 0x41);
        c.write(Space::Attribute, CONFIG_BASE + 2, 1, 0x02);
        assert_eq!(c.read(Space::Attribute, CONFIG_BASE, 1), 0x41);
        assert_eq!(c.read(Space::Attribute, CONFIG_BASE + 2, 1), 0x02);
        // The window repeats every 2 KiB.
        assert_eq!(c.read(Space::Attribute, 0x800 + CONFIG_BASE, 1), 0x41);
        set(&mut c, 2, 9);
        c.write(Space::Attribute, CONFIG_BASE, 1, 0x80);
        assert_eq!(c.read(Space::Attribute, CONFIG_BASE, 1) & 0x3F, 0);
        assert_eq!(get(&mut c, 2), 1, "the ATA side reset to its signature");
    }

    #[test]
    fn identify_reports_size_and_geometry() {
        let mut c = card(100_000);
        set(&mut c, 7, 0xEC);
        assert_eq!(get(&mut c, 7), ST_IDLE | ST_DRQ);
        assert!(c.busy());
        let id = read_block(&mut c);
        assert!(!c.busy());
        assert_eq!(get(&mut c, 7), ST_IDLE);
        let w = |i: usize| u16::from_le_bytes([id[2 * i], id[2 * i + 1]]);
        assert_eq!(w(0), 0x848A);
        assert_eq!((w(1), w(3), w(6)), (99, 16, 63), "100000 / (16 * 63) = 99 cylinders");
        assert_eq!(u32::from(w(7)) << 16 | u32::from(w(8)), 100_000);
        assert_eq!(u32::from(w(61)) << 16 | u32::from(w(60)), 100_000);
        assert_ne!(w(49) & 0x0200, 0, "LBA");
        // Model number: big-endian characters in each word.
        assert_eq!(&id[54..60], b"XV TME");
    }

    #[test]
    fn read_sectors_lba_moves_each_sector_and_reports_progress() {
        let mut c = card(64);
        lba_command(&mut c, 0x20, 10, 3);
        for s in 10..13 {
            assert_eq!(get(&mut c, 7) & ST_DRQ, ST_DRQ);
            assert_eq!(read_block(&mut c), c.image()[s * SECTOR..(s + 1) * SECTOR]);
        }
        assert_eq!(get(&mut c, 7), ST_IDLE);
        assert_eq!((get(&mut c, 2), get(&mut c, 3)), (0, 12), "count 0, address of the last sector");
        // The data register gives all ones outside a data phase.
        assert_eq!(c.read(IO, 0, 2), 0xFFFF);
    }

    #[test]
    fn read_sectors_chs_uses_the_translation() {
        let mut c = card(5000);
        // Cylinder 1, head 2, sector 5: (1 * 16 + 2) * 63 + 4.
        set(&mut c, 2, 1);
        set(&mut c, 3, 5);
        set(&mut c, 4, 1);
        set(&mut c, 5, 0);
        set(&mut c, 6, 0xA2);
        set(&mut c, 7, 0x20);
        let lba = (16 + 2) * 63 + 4;
        assert_eq!(read_block(&mut c), c.image()[lba * SECTOR..(lba + 1) * SECTOR]);
        // INITIALIZE DEVICE PARAMETERS: 4 heads, 32 sectors per track.
        set(&mut c, 2, 32);
        set(&mut c, 6, 0xA3);
        set(&mut c, 7, 0x91);
        assert_eq!(get(&mut c, 7), ST_IDLE);
        set(&mut c, 2, 1);
        set(&mut c, 3, 1);
        set(&mut c, 4, 2);
        set(&mut c, 6, 0xA1);
        set(&mut c, 7, 0x20);
        let lba = (2 * 4 + 1) * 32;
        assert_eq!(read_block(&mut c), c.image()[lba * SECTOR..(lba + 1) * SECTOR]);
        // Sector 0 does not exist in CHS.
        set(&mut c, 3, 0);
        set(&mut c, 7, 0x20);
        assert_eq!((get(&mut c, 7), get(&mut c, 1)), (ST_IDLE | ST_ERR, ER_IDNF));
    }

    #[test]
    fn write_sectors_change_the_image_and_are_reported_once_in_runs() {
        let mut c = card(64);
        lba_command(&mut c, 0x30, 5, 2);
        let data: Vec<u8> = (0..2 * SECTOR).map(|i| (i % 251) as u8).collect();
        write_block(&mut c, &data[..SECTOR]);
        assert!(c.busy());
        write_block(&mut c, &data[SECTOR..]);
        assert!(!c.busy());
        assert_eq!(get(&mut c, 7), ST_IDLE);
        lba_command(&mut c, 0x30, 9, 1);
        write_block(&mut c, &data[..SECTOR]);
        assert_eq!(&c.image()[5 * SECTOR..7 * SECTOR], &data[..]);
        assert_eq!(c.dirty_sectors(), [5, 6, 9]);
        let runs = c.take_writes();
        assert_eq!(runs.len(), 2);
        assert_eq!((runs[0].offset, runs[0].data.len()), (5 * SECTOR as u64, 2 * SECTOR));
        assert_eq!(runs[0].data, data);
        assert_eq!((runs[1].offset, runs[1].data.len()), (9 * SECTOR as u64, SECTOR));
        assert!(c.take_writes().is_empty());
        // The written data reads back.
        lba_command(&mut c, 0x20, 6, 1);
        assert_eq!(read_block(&mut c), data[SECTOR..]);
    }

    #[test]
    fn out_of_range_and_unknown_commands_fail_without_a_data_phase() {
        let mut c = card(64);
        lba_command(&mut c, 0x20, 63, 2);
        assert_eq!((get(&mut c, 7), get(&mut c, 1)), (ST_IDLE | ST_ERR, ER_IDNF));
        assert!(!c.busy());
        // Count 0 means 256 sectors.
        lba_command(&mut c, 0x30, 0, 0);
        assert_eq!(get(&mut c, 1), ER_IDNF);
        lba_command(&mut c, 0x20, 0, 1);
        assert_eq!(get(&mut c, 7), ST_IDLE | ST_DRQ, "a good command clears the error");
        set(&mut c, 7, 0x00);
        assert_eq!((get(&mut c, 7), get(&mut c, 1)), (ST_IDLE | ST_ERR, ER_ABRT));
        assert!(!c.busy(), "a new command ends the old data phase");
        assert!(c.dirty_sectors().is_empty());
        set(&mut c, 7, 0x00);
        assert_eq!(c.unsupported(), [0x00], "noted once, not logged");
    }

    #[test]
    fn power_commands_complete_and_check_power_reports_active() {
        let mut c = card(64);
        for cmd in [0xE0, 0xE1, 0xEF, 0xC6, 0x10] {
            set(&mut c, 7, cmd);
            assert_eq!(get(&mut c, 7), ST_IDLE, "{cmd:#x}");
        }
        set(&mut c, 7, 0xE5);
        assert_eq!((get(&mut c, 7), get(&mut c, 2)), (ST_IDLE, 0xFF));
    }

    #[test]
    fn bus_cycles_follow_the_space_width() {
        let mut c = card(64);
        lba_command(&mut c, 0x20, 1, 1);
        let s = c.image()[SECTOR..2 * SECTOR].to_vec();
        // A 32-bit access to a 16-bit space is two word cycles: the data word, then count and
        // sector number.
        let v = c.read(IO, 0, 4);
        assert_eq!(v & 0xFFFF, u32::from(u16::from_le_bytes([s[0], s[1]])));
        assert_eq!(v >> 16, 0x0101);
        // In the data window both cycles are data.
        assert_eq!(c.read(MEM, DATA_WINDOW, 4), u32::from_le_bytes([s[2], s[3], s[4], s[5]]));
        // In an 8-bit space a word access is two byte cycles: data byte, then the error register.
        let v = c.read(Space::Io { wide: false }, 0, 2);
        assert_eq!(v, u32::from(s[6]));
        // Register 8 and 9 are the data register for byte cycles too.
        assert_eq!(c.read(IO, 8, 1), u32::from(s[7]));
        assert_eq!(c.read(IO, 9, 1), u32::from(s[8]));
        // Alternate status at 0xE does not change anything; offsets repeat every 2 KiB.
        assert_eq!(c.read(IO, 0x800 + 0xE, 1), u32::from(ST_IDLE | ST_DRQ));
        // An undefined space does not respond.
        assert_eq!(c.read(Space::None, 7, 1), 0xFF);
    }

    #[test]
    fn primary_ata_io_decodes_the_legacy_ports() {
        let mut c = card(64);
        c.write(Space::Attribute, CONFIG_BASE, 1, 2);
        c.write(IO, 0x1F2, 1, 5);
        assert_eq!(c.read(IO, 0x1F2, 1), 5);
        assert_eq!(c.read(IO, 0x3F6, 1), u32::from(ST_IDLE), "alternate status");
        assert_eq!(c.read(IO, 0x02, 1), 0xFF, "contiguous offsets are not decoded");
        c.write(Space::Attribute, CONFIG_BASE, 1, 3);
        assert_eq!(c.read(IO, 0x172, 1), 5);
    }

    #[test]
    fn device_control_reset_restores_the_signature() {
        let mut c = card(64);
        lba_command(&mut c, 0x20, 7, 1);
        set(&mut c, 0xE, DC_SRST);
        set(&mut c, 0xE, 0);
        assert!(!c.busy());
        assert_eq!((get(&mut c, 2), get(&mut c, 3), get(&mut c, 7)), (1, 1, ST_IDLE));
    }

    #[test]
    fn an_unpowered_or_reset_card_floats_and_comes_back_fresh() {
        let mut c = card(64);
        c.write(Space::Attribute, CONFIG_BASE, 1, 1);
        lba_command(&mut c, 0x20, 7, 1);
        c.set_slot_lines(false, false);
        assert!(!c.active());
        assert_eq!(c.read(IO, 7, 1), 0xFF);
        assert_eq!(c.read(Space::Attribute, 0, 2), 0xFFFF);
        c.write(Space::Attribute, CONFIG_BASE, 1, 1);
        c.set_slot_lines(true, true);
        assert_eq!(c.read(IO, 7, 1), 0xFF, "held in reset");
        c.set_slot_lines(true, false);
        assert!(c.active() && !c.busy());
        assert_eq!(c.read(Space::Attribute, CONFIG_BASE, 1), 0, "configuration lost");
        assert_eq!(c.read(IO, 7, 1), u32::from(ST_IDLE));
    }
}
