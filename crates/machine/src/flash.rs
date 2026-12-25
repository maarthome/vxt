//! Bottom-boot NOR flash with the AMD/JEDEC command set (16-bit bus), 4 MiB or 8 MiB.
//!
//! Layout matches the update image: eight 8 KiB boot sectors, then 64 KiB sectors.
//! Commands complete instantly, so status polling (DQ7/DQ6) sees final data at once.

/// Flash command state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
enum State {
    Read,
    Unlock1,
    Unlock2,
    Autoselect,
    Program,
    EraseSetup,
    EraseUnlock1,
    EraseUnlock2,
}

/// The NOR flash device. Addresses are byte offsets into the device.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Flash {
    #[serde(with = "serde_bytes")]
    data: Vec<u8>,
    state: State,
    /// Manufacturer / device ID returned in autoselect mode (x16 mode).
    pub ids: (u16, u16),
    /// Set when program/erase changed the contents (so the frontend can persist them).
    pub dirty: bool,
}

/// A [`Flash`] as a state payload holds it, its contents borrowed: decoding this steps over the
/// flash in a payload without copying it (see [`crate::delta::payload_rams`]). Same fields, same
/// order as [`Flash`].
#[derive(serde::Deserialize)]
pub(crate) struct FlashInPayload<'a> {
    _data: &'a [u8],
    _state: State,
    _ids: (u16, u16),
    _dirty: bool,
}

impl Flash {
    /// Wrap a flash image (length must be a power of two).
    ///
    /// The autoselect device ID follows the size: 8 MiB reports the 64 Mbit
    /// bottom-boot part (`0x22CB`), and any other size reports the 4 MiB part
    /// (`0x22F9`).
    ///
    /// # Panics
    /// If the image length is not a power of two.
    #[must_use]
    pub fn new(data: Vec<u8>) -> Self {
        assert!(data.len().is_power_of_two(), "flash size must be a power of two");
        let device = match data.len() {
            // Am29LV640DB-style bottom boot (64 Mbit): manufacturer 0x0001, device 0x22CB.
            0x80_0000 => 0x22CB,
            // Am29LV320DB-style bottom boot (32 Mbit): manufacturer 0x0001, device 0x22F9.
            _ => 0x22F9,
        };
        Self { data, state: State::Read, ids: (0x0001, device), dirty: false }
    }

    /// Raw contents.
    #[must_use]
    pub fn contents(&self) -> &[u8] {
        &self.data
    }

    fn mask(&self, off: u32) -> usize {
        off as usize & (self.data.len() - 1)
    }

    /// 16-bit word address used by the command decoder.
    const fn word(off: u32) -> u32 {
        (off >> 1) & 0x7FF
    }

    fn sector_range(&self, off: usize) -> std::ops::Range<usize> {
        let (start, len) = if off < 0x1_0000 { (off & !0x1FFF, 0x2000) } else { (off & !0xFFFF, 0x1_0000) };
        start..(start + len).min(self.data.len())
    }

    /// Read a byte.
    #[must_use]
    pub fn read8(&self, off: u32) -> u8 {
        let w = self.read16(off & !1);
        if off & 1 == 0 { w as u8 } else { (w >> 8) as u8 }
    }

    /// Read a 16-bit word.
    #[must_use]
    pub fn read16(&self, off: u32) -> u16 {
        if self.state == State::Autoselect {
            return match Self::word(off) & 0xFF {
                0x00 => self.ids.0,
                0x01 => self.ids.1,
                _ => 0, // sector protect status etc.
            };
        }
        let i = self.mask(off & !1);
        u16::from_le_bytes([self.data[i], self.data[i + 1]])
    }

    /// Read a 32-bit longword (two 16-bit device cycles).
    #[must_use]
    pub fn read32(&self, off: u32) -> u32 {
        u32::from(self.read16(off)) | (u32::from(self.read16(off + 2)) << 16)
    }

    /// Bus write cycle (commands are 16-bit; byte writes are treated as word writes).
    pub fn write16(&mut self, off: u32, v: u16) {
        let cmd = v & 0xFF;
        let w = Self::word(off);
        self.state = match (self.state, w, cmd) {
            (_, _, 0xF0) => State::Read,
            (State::Read | State::Autoselect, 0x555, 0xAA) => State::Unlock1,
            (State::Unlock1, 0x2AA, 0x55) => State::Unlock2,
            (State::Unlock2, 0x555, 0x90) => State::Autoselect,
            (State::Unlock2, 0x555, 0xA0) => State::Program,
            (State::Unlock2, 0x555, 0x80) => State::EraseSetup,
            (State::EraseSetup, 0x555, 0xAA) => State::EraseUnlock1,
            (State::EraseUnlock1, 0x2AA, 0x55) => State::EraseUnlock2,
            (State::EraseUnlock2, 0x555, 0x10) => {
                self.data.fill(0xFF);
                self.dirty = true;
                State::Read
            }
            (State::EraseUnlock2, _, 0x30) => {
                let r = self.sector_range(self.mask(off));
                self.data[r].fill(0xFF);
                self.dirty = true;
                State::Read
            }
            (State::Program, _, _) => {
                let i = self.mask(off & !1);
                let [lo, hi] = v.to_le_bytes();
                self.data[i] &= lo;
                self.data[i + 1] &= hi;
                self.dirty = true;
                State::Read
            }
            (State::Autoselect, _, _) => State::Autoselect,
            _ => State::Read,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unlock(f: &mut Flash) {
        f.write16(0x555 << 1, 0xAA);
        f.write16(0x2AA << 1, 0x55);
    }

    #[test]
    fn program_erase_autoselect() {
        let mut f = Flash::new(vec![0xFF; 0x40_0000]);
        unlock(&mut f);
        f.write16(0x555 << 1, 0xA0);
        f.write16(0x1234, 0x0F0F);
        assert_eq!(f.read16(0x1234), 0x0F0F);
        unlock(&mut f);
        f.write16(0x555 << 1, 0x80);
        unlock(&mut f);
        f.write16(0x1000, 0x30);
        assert_eq!(f.read16(0x1234), 0xFFFF);
        unlock(&mut f);
        f.write16(0x555 << 1, 0x90);
        assert_eq!(f.read16(0), 0x0001);
        assert_eq!(f.read16(2), 0x22F9);
        f.write16(0, 0xF0);
        assert_eq!(f.read16(0), 0xFFFF);
    }

    #[test]
    fn autoselect_device_id_follows_size() {
        let mut f8 = Flash::new(vec![0xFF; 0x80_0000]);
        assert_eq!(f8.ids, (0x0001, 0x22CB));
        unlock(&mut f8);
        f8.write16(0x555 << 1, 0x90);
        assert_eq!(f8.read16(0), 0x0001);
        assert_eq!(f8.read16(2), 0x22CB);
        f8.write16(0, 0xF0);
        assert_eq!(f8.read16(2), 0xFFFF);
    }

    #[test]
    fn eight_mib_erase_clears_whole_device() {
        let mut f = Flash::new(vec![0x00; 0x80_0000]);
        unlock(&mut f);
        f.write16(0x555 << 1, 0x80);
        unlock(&mut f);
        f.write16(0x555 << 1, 0x10);
        assert!(f.contents().iter().all(|&b| b == 0xFF));
    }
}
