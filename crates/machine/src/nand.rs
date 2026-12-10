//! Small-page (512 + 16 byte) NAND flash chip, `SmartMedia` style.
//!
//! The chip is modelled as a byte-level command / address / data state
//! machine. It is always ready and never write-protected. Programming can
//! only clear bits, and erasing sets a whole 32-page block back to `0xFF`.

/// Data bytes per page.
const DATA_BYTES: usize = 512;
/// Spare bytes per page.
const SPARE_BYTES: usize = 16;
/// Bytes per page, data followed by spare.
pub const PAGE_SIZE: usize = DATA_BYTES + SPARE_BYTES;
/// Pages per erase block.
pub const PAGES_PER_BLOCK: usize = 32;
/// Bytes per erase block.
const BLOCK_SIZE: usize = PAGE_SIZE * PAGES_PER_BLOCK;

/// Column pointer area selected by the read commands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
enum Pointer {
    /// Columns 0..=255 of the page.
    A,
    /// Columns 256..=511 of the page.
    B,
    /// Spare area, columns 512..=527 of the page.
    C,
}

impl Pointer {
    /// Byte offset of the area's first column within a page.
    const fn base(self) -> usize {
        match self {
            Self::A => 0,
            Self::B => 256,
            Self::C => DATA_BYTES,
        }
    }
}

/// What the next data cycle means.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
enum Mode {
    Idle,
    /// Chip ID bytes; `pos` is the index of the next byte to return.
    Id {
        pos: usize,
    },
    /// Status register; every data-out returns the same byte.
    Status,
    /// Collecting address cycles for a read.
    ReadAddr,
    /// Streaming page bytes out.
    Reading,
    /// Collecting address cycles for serial data input.
    ProgAddr,
    /// Accepting bytes into the page buffer.
    Loading,
    /// Collecting row address cycles for an erase.
    EraseAddr,
    /// Erase row latched, waiting for the `0xD0` confirm.
    EraseConfirm,
}

/// Small-page NAND flash chip.
///
/// `raw` holds the whole array. Page `p` lives at byte offset `p * 528`.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Nand {
    #[serde(with = "serde_bytes")]
    raw: Vec<u8>,
    id: (u8, u8),
    pages: usize,
    dirty: bool,
    mode: Mode,
    ptr: Pointer,
    /// Page used by the current read, program or erase.
    row: usize,
    /// Read cursor within the page, or buffer cursor while loading.
    col: usize,
    addr: [u8; 4],
    addr_n: usize,
    #[serde(with = "crate::snapshot::bytes_array")]
    buffer: [u8; PAGE_SIZE],
}

impl Nand {
    /// Creates a chip backed by `raw`, which holds the whole array.
    ///
    /// `id` is the maker and device code returned by the read-ID command.
    ///
    /// # Panics
    ///
    /// Panics if `raw` is empty or its length is not a multiple of one
    /// erase block (528 * 32 bytes).
    #[must_use]
    pub fn new(raw: Vec<u8>, id: (u8, u8)) -> Self {
        assert!(
            !raw.is_empty() && raw.len().is_multiple_of(BLOCK_SIZE),
            "raw length must be a non-zero multiple of {BLOCK_SIZE}"
        );
        Self {
            pages: raw.len() / PAGE_SIZE,
            raw,
            id,
            dirty: false,
            mode: Mode::Idle,
            ptr: Pointer::A,
            row: 0,
            col: 0,
            addr: [0; 4],
            addr_n: 0,
            buffer: [0xFF; PAGE_SIZE],
        }
    }

    /// The raw array, as stored.
    #[must_use]
    pub fn raw(&self) -> &[u8] {
        &self.raw
    }

    /// Whether the chip is between operations, so the array may be edited from outside the bus.
    ///
    /// The firmware's driver must never see a page change in the middle of an operation: a page
    /// read half before and half after an edit fails its ECC or mixes two versions, and an edit
    /// under a pending program would be merged with the page buffer when the program completes.
    /// The model has no busy time, so only the command state matters. Idle means: no command, a
    /// status or ID read, or a read whose cursor sits at the start of a page or of the area the
    /// read began in (no page partly delivered). Address cycles, page-buffer loading and a latched
    /// erase are not idle, and neither is a read that stopped part-way through a page, even if the
    /// driver never resumes it: the next command ends that state.
    ///
    /// This only keeps single pages consistent. A file system operation spans many commands, so a
    /// caller that edits the disk must also make sure the firmware is not in one.
    #[must_use]
    pub fn is_idle(&self) -> bool {
        match self.mode {
            Mode::Idle | Mode::Status | Mode::Id { .. } => true,
            Mode::Reading => self.col == 0 || self.col == self.ptr.base(),
            Mode::ReadAddr
            | Mode::ProgAddr
            | Mode::Loading
            | Mode::EraseAddr
            | Mode::EraseConfirm => false,
        }
    }

    /// The raw array for edits from outside the bus, only while [`Nand::is_idle`]. Edits bypass
    /// the program/erase rules and do not set [`Nand::dirty`]: they stand for a change of the stored
    /// image, not for something the firmware did.
    pub fn raw_mut_if_idle(&mut self) -> Option<&mut [u8]> {
        if self.is_idle() {
            Some(&mut self.raw)
        } else {
            None
        }
    }

    /// `true` once any program or erase has happened.
    #[must_use]
    pub fn dirty(&self) -> bool {
        self.dirty
    }

    /// Row address cycles: 3 up to 65536 pages, otherwise 4.
    #[must_use]
    pub fn address_cycles(&self) -> u8 {
        if self.pages <= 65_536 { 3 } else { 4 }
    }

    /// Latches a command byte (CLE high).
    pub fn command(&mut self, cmd: u8) {
        // Pointer B is one-shot: it reverts to A once its read is over.
        if self.ptr == Pointer::B && self.mode == Mode::Reading {
            self.ptr = Pointer::A;
        }
        self.mode = match cmd {
            0xFF => {
                self.ptr = Pointer::A;
                Mode::Idle
            }
            0x00 => {
                self.ptr = Pointer::A;
                self.begin_address(Mode::ReadAddr)
            }
            0x01 => {
                self.ptr = Pointer::B;
                self.begin_address(Mode::ReadAddr)
            }
            0x50 => {
                self.ptr = Pointer::C;
                self.begin_address(Mode::ReadAddr)
            }
            0x80 => self.begin_address(Mode::ProgAddr),
            0x10 if self.mode == Mode::Loading => {
                self.program();
                Mode::Status
            }
            0x60 => self.begin_address(Mode::EraseAddr),
            0xD0 if self.mode == Mode::EraseConfirm => {
                self.erase();
                Mode::Status
            }
            0x70 => Mode::Status,
            0x90 => Mode::Id { pos: 0 },
            _ => Mode::Idle,
        };
    }

    /// Latches an address byte (ALE high).
    pub fn address(&mut self, a: u8) {
        match self.mode {
            // The read-ID address cycle rewinds the ID bytes.
            Mode::Id { .. } => self.mode = Mode::Id { pos: 0 },
            Mode::ReadAddr | Mode::ProgAddr | Mode::EraseAddr => {
                self.addr[self.addr_n] = a;
                self.addr_n += 1;
                if self.addr_n == self.address_len() {
                    self.finish_address();
                }
            }
            _ => {}
        }
    }

    /// Data-in cycle (WE low with data on the bus).
    pub fn write_data(&mut self, v: u8) {
        if self.mode == Mode::Loading
            && let Some(slot) = self.buffer.get_mut(self.col)
        {
            *slot = v;
        }
        if self.mode == Mode::Loading {
            self.col = self.col.saturating_add(1);
        }
    }

    /// Data-out cycle (RE low).
    pub fn read_data(&mut self) -> u8 {
        match self.mode {
            Mode::Reading => {
                let v = self.raw[self.row * PAGE_SIZE + self.col];
                self.advance();
                v
            }
            Mode::Id { pos } => {
                self.mode = Mode::Id {
                    pos: pos.saturating_add(1),
                };
                match pos {
                    0 => self.id.0,
                    1 => self.id.1,
                    _ => 0x00,
                }
            }
            // Ready, not busy; not write-protected; last operation passed.
            Mode::Status => 0xC0,
            _ => 0xFF,
        }
    }

    /// Always `true`: the model has no busy time.
    #[must_use]
    pub fn ready(&self) -> bool {
        true
    }

    fn begin_address(&mut self, mode: Mode) -> Mode {
        self.addr_n = 0;
        mode
    }

    /// Number of address cycles the pending command expects.
    fn address_len(&self) -> usize {
        let cycles = usize::from(self.address_cycles());
        if self.mode == Mode::EraseAddr {
            cycles - 1
        } else {
            cycles
        }
    }

    /// Acts on a completed address sequence.
    fn finish_address(&mut self) {
        let n = self.addr_n;
        match self.mode {
            Mode::ReadAddr => {
                self.col = self.read_column(self.addr[0]);
                self.row = le_value(&self.addr[1..n]) % self.pages;
                self.mode = Mode::Reading;
            }
            Mode::ProgAddr => {
                self.col = self.ptr.base() + usize::from(self.addr[0]);
                self.row = le_value(&self.addr[1..n]) % self.pages;
                self.buffer.fill(0xFF);
                self.mode = Mode::Loading;
            }
            Mode::EraseAddr => {
                self.row = le_value(&self.addr[..n]) % self.pages;
                self.mode = Mode::EraseConfirm;
            }
            _ => {}
        }
    }

    /// Column offset within the page for a read address byte.
    /// Pointer C only honours the low four bits.
    fn read_column(&self, byte: u8) -> usize {
        match self.ptr {
            Pointer::C => Pointer::C.base() + usize::from(byte & 0x0F),
            p => p.base() + usize::from(byte),
        }
    }

    /// Moves the read cursor to the next byte, wrapping to the next page.
    fn advance(&mut self) {
        self.col += 1;
        if self.col == PAGE_SIZE {
            self.col = if self.ptr == Pointer::C {
                DATA_BYTES
            } else {
                0
            };
            self.row = (self.row + 1) % self.pages;
        }
    }

    /// Programs the buffer into the current page; bits can only be cleared.
    fn program(&mut self) {
        let start = self.row * PAGE_SIZE;
        for (cell, &bits) in self.raw[start..start + PAGE_SIZE]
            .iter_mut()
            .zip(&self.buffer)
        {
            *cell &= bits;
        }
        self.dirty = true;
    }

    /// Sets every byte of the block containing the current row to `0xFF`.
    fn erase(&mut self) {
        let start = (self.row / PAGES_PER_BLOCK) * BLOCK_SIZE;
        self.raw[start..start + BLOCK_SIZE].fill(0xFF);
        self.dirty = true;
    }
}

/// Value of little-endian row address bytes.
fn le_value(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .rev()
        .fold(0, |acc, &b| (acc << 8) | usize::from(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: (u8, u8) = (0xEC, 0x75);
    const BLOCK: usize = BLOCK_SIZE;

    /// Chip with `blocks` erase blocks, every byte set to `fill`.
    fn chip(blocks: usize, fill: u8) -> Nand {
        Nand::new(vec![fill; blocks * BLOCK], ID)
    }

    /// Array of `blocks` erase blocks with a non-repeating-looking pattern.
    fn patterned(blocks: usize) -> Vec<u8> {
        (0..blocks * BLOCK)
            .map(|i| u8::try_from(i % 251).expect("below 251"))
            .collect()
    }

    /// Sends the row address bytes for `row`, low byte first.
    fn push_row(n: &mut Nand, row: usize) {
        let cycles = usize::from(n.address_cycles()) - 1;
        for &b in &row.to_le_bytes()[..cycles] {
            n.address(b);
        }
    }

    /// Sends a full column + row address.
    fn set_addr(n: &mut Nand, col: u8, row: usize) {
        n.address(col);
        push_row(n, row);
    }

    /// Serial-input sequence: 0x80, address, data, 0x10.
    fn program_page(n: &mut Nand, col: u8, row: usize, data: &[u8]) {
        n.command(0x80);
        set_addr(n, col, row);
        for &b in data {
            n.write_data(b);
        }
        n.command(0x10);
    }

    #[test]
    fn reads_id_bytes_then_zeros() {
        let mut n = chip(2048, 0xFF);
        assert_eq!(n.address_cycles(), 3);
        assert!(n.ready());
        n.command(0x90);
        n.address(0x00);
        assert_eq!(n.read_data(), 0xEC);
        assert_eq!(n.read_data(), 0x75);
        assert_eq!(n.read_data(), 0x00);
        assert_eq!(n.read_data(), 0x00);
    }

    #[test]
    fn read_id_tolerates_missing_address_cycle() {
        let mut n = chip(1, 0xFF);
        n.command(0x90);
        assert_eq!(n.read_data(), 0xEC);
        assert_eq!(n.read_data(), 0x75);
    }

    #[test]
    fn pointer_a_streams_across_page_boundary() {
        let raw = patterned(1);
        let mut n = Nand::new(raw.clone(), ID);
        n.command(0x00);
        set_addr(&mut n, 250, 3);
        let got: Vec<u8> = (0..300).map(|_| n.read_data()).collect();
        // Column 250 of page 3, running on into page 4 from byte 0.
        assert_eq!(got, &raw[3 * PAGE_SIZE + 250..3 * PAGE_SIZE + 550]);
    }

    #[test]
    fn pointer_b_starts_at_256_and_reverts_after_read() {
        let raw = patterned(1);
        let mut n = Nand::new(raw.clone(), ID);
        n.command(0x01);
        set_addr(&mut n, 0, 0);
        let got: Vec<u8> = (0..300).map(|_| n.read_data()).collect();
        assert_eq!(got, &raw[256..556]);

        // Pointer is A again: serial input at column 0 writes buffer[0].
        n.command(0x70);
        program_page(&mut n, 0, 0, &[0x00]);
        assert_eq!(n.raw()[0], 0x00);
        assert_eq!(n.raw()[256], raw[256]);
    }

    #[test]
    fn pointer_c_reads_spare_and_wraps_within_spare() {
        let raw = patterned(1);
        let mut n = Nand::new(raw.clone(), ID);
        n.command(0x50);
        // Only the low four bits of the column matter: column 515.
        set_addr(&mut n, 0x03, 1);
        let got: Vec<u8> = (0..20).map(|_| n.read_data()).collect();
        let mut want = raw[PAGE_SIZE + 515..2 * PAGE_SIZE].to_vec();
        want.extend_from_slice(&raw[2 * PAGE_SIZE + 512..2 * PAGE_SIZE + 519]);
        assert_eq!(got, want);
    }

    #[test]
    fn program_only_clears_bits() {
        let mut n = Nand::new(vec![0xF0; BLOCK], ID);
        assert!(!n.dirty());

        program_page(&mut n, 0, 0, &[0x0F]);
        assert!(n.dirty());
        assert_eq!(n.raw()[0], 0x00);

        // Programming 0xFF cannot set the cleared bits back.
        program_page(&mut n, 0, 0, &[0xFF]);
        n.command(0x00);
        set_addr(&mut n, 0, 0);
        assert_eq!(n.read_data(), 0x00);
    }

    #[test]
    fn status_is_c0_after_program_and_erase() {
        let mut n = chip(2, 0xFF);
        program_page(&mut n, 0, 0, &[0x00]);
        n.command(0x70);
        assert_eq!(n.read_data(), 0xC0);

        n.command(0x60);
        push_row(&mut n, 0);
        n.command(0xD0);
        n.command(0x70);
        assert_eq!(n.read_data(), 0xC0);
    }

    #[test]
    fn program_spare_via_pointer_c() {
        let mut n = chip(1, 0xFF);
        n.command(0x50);
        n.command(0x80);
        set_addr(&mut n, 0x02, 0);
        n.write_data(0x00);
        n.command(0x10);

        assert_eq!(n.raw()[PAGE_SIZE - SPARE_BYTES + 2], 0x00);
        assert_eq!(n.raw()[PAGE_SIZE - SPARE_BYTES + 1], 0xFF);
        assert_eq!(n.raw()[DATA_BYTES], 0xFF);

        n.command(0x50);
        set_addr(&mut n, 0x02, 0);
        assert_eq!(n.read_data(), 0x00);
        assert_eq!(n.read_data(), 0xFF);
    }

    #[test]
    fn erase_resets_only_its_block() {
        let mut n = Nand::new(vec![0x00; 2 * BLOCK], ID);
        n.command(0x60);
        push_row(&mut n, 33);
        n.command(0xD0);

        assert!(n.raw()[..BLOCK].iter().all(|&b| b == 0x00));
        assert!(n.raw()[BLOCK..].iter().all(|&b| b == 0xFF));
        assert!(n.dirty());
    }

    #[test]
    fn four_cycle_addressing_above_65536_pages() {
        // 4096 blocks = 131072 pages, so row addresses take three bytes.
        let mut n = chip(4096, 0xFF);
        assert_eq!(n.address_cycles(), 4);
        let row = 70_000;

        program_page(&mut n, 0, row, &[0x42]);
        assert_eq!(n.raw()[row * PAGE_SIZE], 0x42);

        n.command(0x00);
        set_addr(&mut n, 0, row);
        assert_eq!(n.read_data(), 0x42);

        // Row 70001 sits in the same 32-page block; erasing it clears row 70000.
        n.command(0x60);
        push_row(&mut n, row + 1);
        n.command(0xD0);
        assert_eq!(n.raw()[row * PAGE_SIZE], 0xFF);
    }

    #[test]
    fn idle_only_between_operations() {
        let mut n = chip(2, 0xFF);
        assert!(n.is_idle());

        // Serial input: busy from the setup command until the program confirm.
        n.command(0x80);
        assert!(!n.is_idle());
        set_addr(&mut n, 0, 1);
        n.write_data(0x00);
        assert!(!n.is_idle());
        assert!(n.raw_mut_if_idle().is_none());
        n.command(0x10);
        assert!(n.is_idle(), "status after the program");

        // Erase: busy until confirmed.
        n.command(0x60);
        push_row(&mut n, 0);
        assert!(!n.is_idle());
        n.command(0xD0);
        assert!(n.is_idle());

        // Read: idle at a page start, busy part-way through a page.
        n.command(0x00);
        assert!(!n.is_idle(), "address cycles");
        set_addr(&mut n, 0, 2);
        assert!(n.is_idle(), "nothing delivered yet");
        for _ in 0..10 {
            n.read_data();
        }
        assert!(!n.is_idle());
        for _ in 10..PAGE_SIZE {
            n.read_data();
        }
        assert!(n.is_idle(), "a whole page delivered");

        // A spare read from column 0 of the spare ends idle; one from column 5 starts busy.
        n.command(0x50);
        set_addr(&mut n, 0, 2);
        for _ in 0..SPARE_BYTES {
            n.read_data();
        }
        assert!(n.is_idle());
        n.command(0x50);
        set_addr(&mut n, 5, 2);
        assert!(!n.is_idle());

        n.command(0x90);
        assert!(n.is_idle(), "ID read");
    }

    #[test]
    fn idle_edits_reach_the_next_read_without_dirtying() {
        let mut n = chip(1, 0xFF);
        n.raw_mut_if_idle().expect("idle")[PAGE_SIZE + 3] = 0x42;
        assert!(!n.dirty());
        n.command(0x00);
        set_addr(&mut n, 3, 1);
        assert_eq!(n.read_data(), 0x42);
    }

    #[test]
    fn unknown_command_goes_idle() {
        let mut n = chip(1, 0xFF);
        n.command(0x70);
        n.command(0xAB);
        assert_ne!(n.read_data(), 0xC0);
    }
}
