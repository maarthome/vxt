//! Roland `SysEx` readback for the VC-1 (D-50) and VC-2 (Vocal Designer) cards.
//!
//! The cards answer a Data Request 1 (`RQ1`) with Data Set 1 (`DT1`) messages on MIDI OUT. This
//! module builds those requests and parameter writes, parses the firmware's MIDI OUT bytes back
//! into `DT1` messages, keeps a linear image of each card's temporary area, and paces the `SysEx` the
//! host sends. It is pure: no machine, no threads. The worker feeds it bytes and applies its output.
//!
//! Interface facts only: VC-1 addresses are 3 bytes of 7 bits, VC-2 addresses are 4 bytes of 7 bits
//! based at `10 00 00 00`, and sizes use the same width as addresses. Sizes and data are sent as
//! 7-bit bytes.

use std::collections::VecDeque;

use crate::engine::CardMode;

const ROLAND_ID: u8 = 0x41;
const CMD_RQ1: u8 = 0x11;
const CMD_DT1: u8 = 0x12;
/// Largest `SysEx` body the parser keeps. A temporary-area block is far smaller; anything longer is
/// not one of ours and is dropped.
const MAX_BODY: usize = 1024;
/// CPU cycles per second of the emulated board (240 MHz).
const CPU_HZ: u64 = 240_000_000;
/// One MIDI byte on the wire: 10 bits at 31250 baud, 320 µs.
const MIDI_BYTE_CYCLES: u64 = CPU_HZ * 10 / 31_250;
/// Pause after one complete `SysEx` message before the next is sent to a card: 30 ms.
pub const SYSEX_GAP_CYCLES: u64 = CPU_HZ / 1000 * 30;
/// Byte count of the VC-1 linear image (the temporary area, `00 00 00` to `00 03 3F`).
const VC1_IMAGE_LEN: usize = 448;
/// Byte count of the VC-2 linear image: the end of the Vocoder block (offset 640 + 14).
const VC2_IMAGE_LEN: usize = 654;
/// Offset and length of the VC-2 patch name in the Common block (`00 01` to `00 0C`).
pub const VC2_NAME_OFFSET: usize = 1;
pub const VC2_NAME_LEN: usize = 12;

/// A card that answers Roland `SysEx` for its temporary area.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Model {
    /// VC-1, the D-50 linear synthesizer card.
    Vc1,
    /// VC-2, the Vocal Designer card.
    Vc2,
}

/// One block of a card's temporary area. `offset` is its position in the card's linear image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub name: &'static str,
    pub offset: usize,
    pub len: usize,
}

const VC1_BLOCKS: [Block; 7] = [
    Block { name: "Upper Partial-1", offset: 0, len: 64 },
    Block { name: "Upper Partial-2", offset: 64, len: 64 },
    Block { name: "Upper Common", offset: 128, len: 64 },
    Block { name: "Lower Partial-1", offset: 192, len: 64 },
    Block { name: "Lower Partial-2", offset: 256, len: 64 },
    Block { name: "Lower Common", offset: 320, len: 64 },
    Block { name: "Patch", offset: 384, len: 64 },
];

/// VC-2 sub-blocks, offsets from the temporary patch base `10 00 00 00`. The Carrier starts at
/// `00 00 03 00` (384), the Modulator at `00 00 04 00` (512) and the Vocoder at `00 00 05 00` (640).
const VC2_BLOCKS: [Block; 4] = [
    Block { name: "Common", offset: 0, len: 331 },
    Block { name: "Carrier", offset: 384, len: 67 },
    Block { name: "Modulator", offset: 512, len: 15 },
    Block { name: "Vocoder", offset: 640, len: 14 },
];

impl Model {
    /// The model for a card mode, or `None` for V-Synth 2.0 (which has no readback here).
    #[must_use]
    pub const fn from_card(card: CardMode) -> Option<Self> {
        match card {
            CardMode::VSynth => None,
            CardMode::Vc1 => Some(Self::Vc1),
            CardMode::Vc2 => Some(Self::Vc2),
        }
    }

    #[must_use]
    pub const fn card(self) -> CardMode {
        match self {
            Self::Vc1 => CardMode::Vc1,
            Self::Vc2 => CardMode::Vc2,
        }
    }

    /// The blocks of the temporary area, in address order.
    #[must_use]
    pub const fn blocks(self) -> &'static [Block] {
        match self {
            Self::Vc1 => &VC1_BLOCKS,
            Self::Vc2 => &VC2_BLOCKS,
        }
    }

    /// Length of the linear image.
    #[must_use]
    pub const fn image_len(self) -> usize {
        match self {
            Self::Vc1 => VC1_IMAGE_LEN,
            Self::Vc2 => VC2_IMAGE_LEN,
        }
    }

    /// Device ID the card answers to on `RQ1` and sends its `DT1` with (VC-2 verified as `10H`).
    const fn device(self) -> u8 {
        match self {
            Self::Vc1 => 0x00,
            Self::Vc2 => 0x10,
        }
    }

    const fn model_id(self) -> &'static [u8] {
        match self {
            Self::Vc1 => &[0x14],
            Self::Vc2 => &[0x00, 0x00, 0x0D],
        }
    }

    /// Bytes in an address, and in a size field.
    const fn width(self) -> usize {
        match self {
            Self::Vc1 => 3,
            Self::Vc2 => 4,
        }
    }

    /// Address of the first byte of the linear image.
    const fn base(self) -> u32 {
        match self {
            Self::Vc1 => 0,
            Self::Vc2 => 0x10 << 21,
        }
    }

    /// The address (packed 7-bit value) of image offset `offset`.
    #[must_use]
    pub const fn address_of(self, offset: usize) -> u32 {
        self.base() + offset as u32
    }

    /// The image offset of an address, or `None` outside the image.
    #[must_use]
    pub fn offset_of(self, addr: u32) -> Option<usize> {
        let offset = usize::try_from(addr.checked_sub(self.base())?).ok()?;
        (offset < self.image_len()).then_some(offset)
    }
}

/// Roland checksum of the address and data bytes: `(128 - sum mod 128) mod 128`.
#[must_use]
pub fn checksum(body: &[u8]) -> u8 {
    let sum: u32 = body.iter().map(|&b| u32::from(b)).sum();
    ((128 - sum % 128) % 128) as u8
}

/// Append `value` as `len` 7-bit bytes, most significant first.
fn pack7(value: u32, len: usize, out: &mut Vec<u8>) {
    for i in (0..len).rev() {
        out.push(((value >> (7 * i)) & 0x7F) as u8);
    }
}

/// The value of a run of 7-bit bytes, most significant first.
fn unpack7(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0, |acc, &b| (acc << 7) | u32::from(b & 0x7F))
}

/// `F0 41 dev model cmd body checksum F7`.
fn frame(model: Model, cmd: u8, body: &[u8]) -> Vec<u8> {
    let mut msg = vec![0xF0, ROLAND_ID, model.device()];
    msg.extend_from_slice(model.model_id());
    msg.push(cmd);
    msg.extend_from_slice(body);
    msg.push(checksum(body));
    msg.push(0xF7);
    msg
}

/// A Data Request 1 for `size` bytes at `addr`.
#[must_use]
pub fn rq1(model: Model, addr: u32, size: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(2 * model.width());
    pack7(addr, model.width(), &mut body);
    pack7(size, model.width(), &mut body);
    frame(model, CMD_RQ1, &body)
}

/// A Data Set 1 writing `data` at `addr`. Data bytes must be 7-bit.
#[must_use]
pub fn dt1(model: Model, addr: u32, data: &[u8]) -> Vec<u8> {
    debug_assert!(data.iter().all(|&b| b < 0x80), "SysEx data bytes are 7-bit");
    let mut body = Vec::with_capacity(model.width() + data.len());
    pack7(addr, model.width(), &mut body);
    body.extend_from_slice(data);
    frame(model, CMD_DT1, &body)
}

/// One `RQ1` per block of the temporary area, in address order.
#[must_use]
pub fn dump_requests(model: Model) -> Vec<Vec<u8>> {
    model
        .blocks()
        .iter()
        .map(|b| rq1(model, model.address_of(b.offset), b.len as u32))
        .collect()
}

/// A Data Set 1 received from the card.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dt1 {
    pub model: Model,
    /// The address as a packed 7-bit value (for VC-2 it includes the `10 00 00 00` base).
    pub addr: u32,
    pub data: Vec<u8>,
}

/// Streaming parser for the firmware's MIDI OUT. Feed it bytes as they come, in any split. Real-time
/// bytes (`F8` to `FF`) may sit anywhere, including inside a `SysEx`, and are skipped. Channel messages
/// and other system messages end a `SysEx` and are ignored.
#[derive(Debug, Default)]
pub struct SysexParser {
    body: Vec<u8>,
    in_sysex: bool,
    rejected: u64,
}

impl SysexParser {
    /// Messages dropped so far: bad checksum, unknown model, or too long.
    #[must_use]
    pub const fn rejected(&self) -> u64 {
        self.rejected
    }

    /// Feed bytes and return the `DT1` messages that completed in them.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<Dt1> {
        let mut out = Vec::new();
        for &b in bytes {
            match b {
                0xF8..=0xFF => {}
                0xF0 => {
                    self.body.clear();
                    self.in_sysex = true;
                }
                0xF7 => {
                    if self.in_sysex {
                        match decode(&self.body) {
                            Some(dt1) => out.push(dt1),
                            None => self.rejected += 1,
                        }
                    }
                    self.end();
                }
                0x00..=0x7F => {
                    if self.in_sysex {
                        if self.body.len() < MAX_BODY {
                            self.body.push(b);
                        } else {
                            self.rejected += 1;
                            self.end();
                        }
                    }
                }
                _ => {
                    // Any other status byte ends a SysEx that was still open.
                    if self.in_sysex {
                        self.rejected += 1;
                    }
                    self.end();
                }
            }
        }
        out
    }

    fn end(&mut self) {
        self.in_sysex = false;
        self.body.clear();
    }
}

/// Decode a `SysEx` body (everything between `F0` and `F7`, checksum included) if it is a valid `DT1`
/// of a known card.
fn decode(body: &[u8]) -> Option<Dt1> {
    if body.len() < 2 || body[0] != ROLAND_ID || body[1] > 0x1F {
        return None;
    }
    let device = body[1];
    for model in [Model::Vc1, Model::Vc2] {
        let id = model.model_id();
        let cmd_at = 2 + id.len();
        if body.get(2..cmd_at)? != id || body.get(cmd_at) != Some(&CMD_DT1) || device > 0x1F {
            continue;
        }
        let addr_at = cmd_at + 1;
        let end = body.len().checked_sub(1)?;
        if end < addr_at + model.width() {
            return None;
        }
        let payload = &body[addr_at..end];
        if checksum(payload) != body[end] {
            return None;
        }
        return Some(Dt1 {
            model,
            addr: unpack7(&payload[..model.width()]),
            data: payload[model.width()..].to_vec(),
        });
    }
    None
}

/// D-50 character code to character: 0 space, 1-26 `A`-`Z`, 27-52 `a`-`z`, 53-61 `1`-`9`, 62 `0`,
/// 63 `-`. Codes above 63 are not characters and show as `?`.
#[must_use]
pub const fn d50_char(code: u8) -> char {
    match code {
        0 => ' ',
        1..=26 => (b'A' + code - 1) as char,
        27..=52 => (b'a' + code - 27) as char,
        53..=61 => (b'1' + code - 53) as char,
        62 => '0',
        63 => '-',
        _ => '?',
    }
}

/// The D-50 code of a character. Characters the D-50 cannot show become a space.
#[must_use]
pub const fn d50_code(c: char) -> u8 {
    match c {
        'A'..='Z' => c as u8 - b'A' + 1,
        'a'..='z' => c as u8 - b'a' + 27,
        '1'..='9' => c as u8 - b'1' + 53,
        '0' => 62,
        '-' => 63,
        _ => 0,
    }
}

/// A D-50 name from its character codes, trailing spaces removed.
#[must_use]
pub fn d50_name(codes: &[u8]) -> String {
    codes.iter().map(|&c| d50_char(c)).collect::<String>().trim_end().to_string()
}

/// The D-50 character codes of `name`, padded with spaces to `N` and cut to `N`.
#[must_use]
pub fn d50_name_codes<const N: usize>(name: &str) -> [u8; N] {
    let mut out = [0u8; N];
    for (slot, c) in out.iter_mut().zip(name.chars()) {
        *slot = d50_code(c);
    }
    out
}

/// A VC-2 name from its bytes: printable ASCII, stopping at a zero byte, trailing spaces removed.
#[must_use]
pub fn vc2_name(bytes: &[u8]) -> String {
    let mut name = String::with_capacity(bytes.len());
    for &b in bytes {
        if b == 0 {
            break;
        }
        name.push(if (0x20..0x7F).contains(&b) { char::from(b) } else { ' ' });
    }
    name.trim_end().to_string()
}

/// The temporary area of one card as received so far. Byte `i` is the card's byte at image offset
/// `i` (see [`Model::address_of`]); `valid` tells which bytes have arrived.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardImage {
    model: Model,
    /// Bumped whenever a byte changes or arrives for the first time. Zero before any data.
    pub generation: u64,
    bytes: Vec<u8>,
    valid: Vec<bool>,
    /// How many card flows had ended when every block was last received after one (see
    /// [`CardImage::settle_flows`]): an image whose count is below the flows the engine ran may
    /// still hold bytes from before the last one. Zero until the first such image.
    flows_settled: u64,
}

impl CardImage {
    #[must_use]
    pub fn new(model: Model) -> Self {
        Self { model, generation: 0, bytes: vec![0; model.image_len()], valid: vec![false; model.image_len()], flows_settled: 0 }
    }

    /// How many card flows had ended when every block of the image was last received after one.
    /// A flow such as `FlowRequest::RestoreCard` writes the temporary area straight into MIDI IN,
    /// which the image does not see, so until the dump that follows the flow has come back whole
    /// the image may hold the card's bytes from before it.
    #[must_use]
    pub const fn flows_settled(&self) -> u64 {
        self.flows_settled
    }

    /// Every block has been received since the end of card flow `flows` (counted from 1): note it,
    /// and bump the generation even when no byte changed, so a reader waiting for the image after
    /// the flow sees it come.
    pub fn settle_flows(&mut self, flows: u64) {
        self.flows_settled = flows;
        self.generation = self.generation.wrapping_add(1).max(1);
    }

    #[must_use]
    pub const fn card(&self) -> CardMode {
        self.model.card()
    }

    /// The byte at image offset `offset`, if it has been received.
    #[must_use]
    pub fn byte(&self, offset: usize) -> Option<u8> {
        (*self.valid.get(offset)?).then(|| self.bytes[offset])
    }

    /// The bytes `offset..offset + len`, if all of them have been received.
    #[must_use]
    pub fn bytes_at(&self, offset: usize, len: usize) -> Option<&[u8]> {
        let end = offset.checked_add(len)?;
        (end <= self.valid.len() && self.valid[offset..end].iter().all(|&v| v)).then(|| &self.bytes[offset..end])
    }

    /// Whether every block of the temporary area has been received.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.model.blocks().iter().all(|b| self.bytes_at(b.offset, b.len).is_some())
    }

    /// Store a `DT1` from this card. Returns `true` and bumps the generation if any byte changed.
    /// DT1s for another card, or outside the image, are ignored.
    pub fn apply(&mut self, dt1: &Dt1) -> bool {
        if dt1.model != self.model {
            return false;
        }
        let Some(start) = self.model.offset_of(dt1.addr) else {
            return false;
        };
        let mut changed = false;
        for (i, &v) in dt1.data.iter().enumerate() {
            let at = start + i;
            if at >= self.bytes.len() {
                break;
            }
            if !self.valid[at] || self.bytes[at] != v {
                self.bytes[at] = v;
                self.valid[at] = true;
                changed = true;
            }
        }
        if changed {
            self.generation = self.generation.wrapping_add(1).max(1);
        }
        changed
    }
}

/// Stored patches per card (VC-1 and VC-2 each hold 64).
pub const CARD_PATCHES: usize = 64;

impl Model {
    /// Bytes in a stored patch name: 18 D-50 codes on the VC-1, 12 ASCII bytes on the VC-2.
    #[must_use]
    pub const fn name_len(self) -> usize {
        match self {
            Self::Vc1 => 18,
            Self::Vc2 => VC2_NAME_LEN,
        }
    }

    /// The linear address of the name of stored patch `patch` (`0..CARD_PATCHES`).
    #[must_use]
    pub const fn name_address(self, patch: usize) -> u32 {
        match self {
            Self::Vc1 => (2 << 14) + patch as u32 * 448 + 384,
            Self::Vc2 => (0x20 << 21) + ((patch as u32) << 14) + VC2_NAME_OFFSET as u32,
        }
    }
}

/// One `RQ1` per stored patch name, patch 0 first.
#[must_use]
pub fn name_requests(model: Model) -> Vec<Vec<u8>> {
    (0..CARD_PATCHES).map(|p| rq1(model, model.name_address(p), model.name_len() as u32)).collect()
}

/// The stored patch names of one card as read back so far. Each name is `None` until its `DT1` arrives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatchNames {
    model: Model,
    /// Bumped whenever a name changes. Zero before any name has arrived.
    pub generation: u64,
    names: Vec<Option<String>>,
}

impl PatchNames {
    #[must_use]
    pub fn new(model: Model) -> Self {
        Self { model, generation: 0, names: vec![None; CARD_PATCHES] }
    }

    #[must_use]
    pub const fn card(&self) -> CardMode {
        self.model.card()
    }

    /// The name of stored patch `patch`, once it has been received.
    #[must_use]
    pub fn name(&self, patch: usize) -> Option<&str> {
        self.names.get(patch)?.as_deref()
    }

    /// Number of stored patches (always [`CARD_PATCHES`]).
    #[must_use]
    pub fn len(&self) -> usize {
        self.names.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// Whether every stored patch name has been received.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.names.iter().all(Option::is_some)
    }

    /// Store every patch name that lies wholly inside a `DT1` from this card. Returns `true` and bumps
    /// the generation once if any name changed. `DT1`s for another card, and ranges that cover no name
    /// (the temporary area, for example), are ignored.
    pub fn apply(&mut self, dt1: &Dt1) -> bool {
        if dt1.model != self.model {
            return false;
        }
        let model = self.model;
        let start = u64::from(dt1.addr);
        let end = start + dt1.data.len() as u64;
        let len = model.name_len();
        let mut changed = false;
        for (patch, slot) in self.names.iter_mut().enumerate() {
            let at = u64::from(model.name_address(patch));
            if at < start || at + len as u64 > end {
                continue;
            }
            let from = (at - start) as usize;
            let bytes = &dt1.data[from..from + len];
            let name = match model {
                Model::Vc1 => d50_name(bytes),
                Model::Vc2 => vc2_name(bytes),
            };
            if slot.as_deref() != Some(name.as_str()) {
                *slot = Some(name);
                changed = true;
            }
        }
        if changed {
            self.generation = self.generation.wrapping_add(1).max(1);
        }
        changed
    }
}

/// Outgoing `SysEx` waiting for the worker. A message is sent only once the previous one has been on
/// the wire (at `byte_cycles` per byte) and the gap has passed, so the firmware is never handed two at
/// once. Order is kept.
///
/// The cards get the cable byte time and a 30 ms gap ([`Default`]). The V-Synth gets [`Self::vsynth`].
#[derive(Debug)]
pub struct SysexOutbox {
    queue: VecDeque<Queued>,
    next_at: u64,
    byte_cycles: u64,
    gap_cycles: u64,
}

/// One waiting message. A `file` entry comes from a loaded `.syx` file: it is never merged, de-duplicated
/// or dropped by the host's writes.
#[derive(Debug)]
struct Queued {
    msg: Vec<u8>,
    file: bool,
}

impl Default for SysexOutbox {
    fn default() -> Self {
        Self::with_gap(SYSEX_GAP_CYCLES)
    }
}

impl SysexOutbox {
    /// An empty outbox at cable byte time that waits `gap_cycles` after each message before the next.
    #[must_use]
    pub fn with_gap(gap_cycles: u64) -> Self {
        Self::new(MIDI_BYTE_CYCLES, gap_cycles)
    }

    /// The V-Synth outbox: host `SysEx` goes out at twice cable speed with no gap. Measured on the
    /// real OS, the firmware applies it faster than a cable delivers it: a roll of about 5.2 KB reads
    /// back complete in about 1.05 s with eight notes held, and about 720 short messages read back too.
    /// It keeps up with roughly one message per 2.7 ms, while bursts faster than one per 0.83 ms lost
    /// writes, so the pace stays at half the cable byte time rather than faster.
    #[must_use]
    pub fn vsynth() -> Self {
        Self::new(MIDI_BYTE_CYCLES / 2, 0)
    }

    fn new(byte_cycles: u64, gap_cycles: u64) -> Self {
        Self { queue: VecDeque::new(), next_at: 0, byte_cycles, gap_cycles }
    }

    /// Cycles from the start of a message of `len` bytes until the next one may start: its bytes at
    /// this outbox's byte time, then its gap.
    #[must_use]
    pub fn message_cycles(&self, len: usize) -> u64 {
        len as u64 * self.byte_cycles + self.gap_cycles
    }

    /// Whether a message equal to `msg` is still waiting (not yet handed to the firmware).
    #[must_use]
    pub fn contains(&self, msg: &[u8]) -> bool {
        self.queue.iter().any(|q| q.msg.as_slice() == msg)
    }

    /// Number of messages still waiting (not yet handed to the firmware), file messages included.
    #[must_use]
    pub fn len(&self) -> usize {
        self.queue.len()
    }

    /// Number of loaded-file messages still waiting.
    #[must_use]
    pub fn file_len(&self) -> usize {
        self.queue.iter().filter(|q| q.file).count()
    }

    /// Queue `msg`. A Roland `DT1` replaces a write to the same address and of the same length that
    /// is still waiting, in its place: a knob dragged faster than the queue drains sends its latest
    /// value, not a backlog of old ones.
    /// An exact copy of a waiting message (a dump request asked for twice) is dropped.
    /// Only `SysEx` still waiting behind the last non-`SysEx` entry is considered: a write queued
    /// before a Program Change must not be replaced or dropped in favour of one after it. A loaded-file
    /// message is never replaced, dropped or matched.
    pub fn push(&mut self, msg: Vec<u8>) {
        let tail = self.sysex_tail_start();
        if self.queue.range(tail..).any(|q| !q.file && q.msg == msg) {
            return;
        }
        if let Some(key) = dt1_target(&msg)
            && let Some(waiting) = self.queue.range_mut(tail..).find(|q| {
                !q.file && q.msg.len() == msg.len() && dt1_target(&q.msg) == Some(key)
            })
        {
            waiting.msg = msg;
            return;
        }
        self.queue.push_back(Queued { msg, file: false });
    }

    /// Queue the messages of a loaded `.syx` file, in order, behind everything already waiting. They
    /// are never merged, de-duplicated or dropped against one another.
    pub fn push_file(&mut self, messages: Vec<Vec<u8>>) {
        self.queue.extend(messages.into_iter().map(|msg| Queued { msg, file: true }));
    }

    /// Whether the message at the head of the queue matches `pred` (the queue's order is kept: a held head holds
    /// everything behind it).
    pub fn head_is(&self, pred: impl Fn(&[u8]) -> bool) -> bool {
        self.queue.front().is_some_and(|q| pred(&q.msg))
    }

    /// How many messages equal to `msg` are waiting.
    #[cfg(test)]
    #[must_use]
    pub fn count(&self, msg: &[u8]) -> usize {
        self.queue
            .iter()
            .filter(|q| q.msg.as_slice() == msg)
            .count()
    }

    /// Drop the waiting messages `drop` matches, except loaded-file messages; the rest keep their order.
    pub fn clear_where(&mut self, drop: impl Fn(&[u8]) -> bool) {
        self.queue.retain(|q| q.file || !drop(&q.msg));
    }

    /// Drop every loaded-file message still waiting, keeping the rest in order.
    pub fn clear_file(&mut self) {
        self.queue.retain(|q| !q.file);
    }

    /// Queue a non-`SysEx` message (Bank Select, Program Change) behind everything already waiting.
    /// It is never de-duplicated or merged, so the order of the queue is the order of the host's input.
    pub fn push_non_sysex(&mut self, msg: Vec<u8>) {
        self.queue.push_back(Queued { msg, file: false });
    }

    /// Drop every `SysEx` message still waiting except the ones equal to a message in `keep`, which stay
    /// in their place. Non-`SysEx` entries are kept in order, so a queued Program Change keeps its place.
    /// Loaded-file messages are kept too: a Program Change does not cancel a file being loaded.
    pub fn clear_sysex_except(&mut self, keep: &[Vec<u8>]) {
        self.queue.retain(|q| q.file || q.msg.first() != Some(&0xF0) || keep.contains(&q.msg));
    }

    /// Index of the first entry after the last non-`SysEx` entry (0 when there is none).
    fn sysex_tail_start(&self) -> usize {
        self.queue.iter().rposition(|q| q.msg.first() != Some(&0xF0)).map_or(0, |i| i + 1)
    }

    /// Hold the next message until machine cycle `cycle` at the earliest (used to let a patch load).
    pub fn hold_until(&mut self, cycle: u64) {
        self.next_at = self.next_at.max(cycle);
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// The next message, if it is due at machine cycle `now`. Its gap starts at `now`.
    pub fn due(&mut self, now: u64) -> Option<Vec<u8>> {
        if now < self.next_at {
            return None;
        }
        let msg = self.queue.pop_front()?.msg;
        self.next_at = now + self.message_cycles(msg.len());
        Some(msg)
    }
}

/// The header and address of a Roland `DT1` (the bytes up to its data), for the V-Synth (model
/// 00 53, 4-byte address), the VC-1 (model 14, 3 bytes) and the VC-2 (model 00 00 0D, 4 bytes);
/// `None` for anything else.
fn dt1_target(msg: &[u8]) -> Option<&[u8]> {
    if msg.len() < 4 || msg[0] != 0xF0 || msg[1] != 0x41 {
        return None;
    }
    let (model, address): (&[u8], usize) = match &msg[3..] {
        [0x00, 0x53, 0x12, ..] => (&[0x00, 0x53], 4),
        [0x14, 0x12, ..] => (&[0x14], 3),
        [0x00, 0x00, 0x0D, 0x12, ..] => (&[0x00, 0x00, 0x0D], 4),
        _ => return None,
    };
    let end = 3 + model.len() + 1 + address;
    (msg.len() > end + 2).then(|| &msg[..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The verified VC-1 messages, byte for byte.
    const VC1_RQ1_UPPER_COMMON: [u8; 13] = [0xF0, 0x41, 0x00, 0x14, 0x11, 0x00, 0x01, 0x00, 0x00, 0x00, 0x40, 0x3F, 0xF7];
    const VC1_DT1_WRITE: [u8; 11] = [0xF0, 0x41, 0x00, 0x14, 0x12, 0x00, 0x01, 0x00, 0x1A, 0x65, 0xF7];
    /// VC-2 `RQ1` for the Common block (331 bytes) on device 10H.
    const VC2_RQ1_COMMON: [u8; 17] =
        [0xF0, 0x41, 0x10, 0x00, 0x00, 0x0D, 0x11, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x4B, 0x23, 0xF7];
    /// Synthetic VC-2 Vocoder DT1 block (test data, not captured from any firmware). Header, address
    /// `10 00 05 00` and the 14-byte data length match the real layout. Formant Type (offset 12) is 00.
    /// The checksum is the Roland checksum over address and data.
    const VC2_VOCODER_DT1: [u8; 27] = [
        0xF0, 0x41, 0x10, 0x00, 0x00, 0x0D, 0x12, 0x10, 0x00, 0x05, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
        0x07, 0x08, 0x09, 0x0A, 0x0B, 0x00, 0x20, 0x09, 0xF7,
    ];
    /// Synthetic follow-up block: Formant Type (offset 12) is 01 and offset 13 also changes (test data).
    const VC2_VOCODER_DT1_AFTER: [u8; 27] = [
        0xF0, 0x41, 0x10, 0x00, 0x00, 0x0D, 0x12, 0x10, 0x00, 0x05, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
        0x07, 0x08, 0x09, 0x0A, 0x0B, 0x01, 0x21, 0x07, 0xF7,
    ];

    #[test]
    fn clear_sysex_drops_waiting_sysex_and_keeps_non_sysex_in_order() {
        let mut out = SysexOutbox::default();
        let pc = vec![0xC0, 0x05];
        out.push(dt1(Model::Vc1, 128, &[0x01]));
        out.push_non_sysex(pc.clone());
        out.push(dt1(Model::Vc1, 128, &[0x02]));
        out.push_non_sysex(pc.clone());
        out.push(rq1(Model::Vc1, 128, 0x40));
        assert_eq!(out.len(), 5);
        out.clear_sysex_except(&[]);
        assert_eq!(out.len(), 2);
        let mut popped = Vec::new();
        let mut now = 0;
        while !out.is_empty() {
            if let Some(msg) = out.due(now) {
                popped.push(msg);
            }
            now += 1_000_000;
        }
        assert_eq!(popped, vec![pc.clone(), pc]);
    }

    #[test]
    fn clear_sysex_except_keeps_the_listed_messages_in_order() {
        let mut out = SysexOutbox::default();
        let pc = vec![0xC0, 0x05];
        let kept_a = dt1(Model::Vc1, 128, &[0x01]);
        let kept_b = dt1(Model::Vc1, 129, &[0x02]);
        out.push(kept_a.clone());
        out.push(dt1(Model::Vc1, 130, &[0x03]));
        out.push_non_sysex(pc.clone());
        out.push(kept_b.clone());
        out.push(rq1(Model::Vc1, 128, 0x40));
        out.push_non_sysex(pc.clone());
        assert_eq!(out.len(), 6);
        out.clear_sysex_except(&[kept_a.clone(), kept_b.clone()]);
        assert_eq!(out.len(), 4);
        let mut popped = Vec::new();
        let mut now = 0;
        while !out.is_empty() {
            if let Some(msg) = out.due(now) {
                popped.push(msg);
            }
            now += 1_000_000;
        }
        assert_eq!(popped, vec![kept_a, pc.clone(), kept_b, pc]);
    }

    #[test]
    fn non_sysex_keeps_its_place_behind_waiting_sysex() {
        let mut out = SysexOutbox::default();
        let write = |addr_lo: u8, v: u8| [0xF0, 0x41, 0x10, 0x00, 0x53, 0x12, 0x10, 0x00, addr_lo, v, 0x00, 0xF7].to_vec();
        let pc = vec![0xC0, 0x05];
        out.push(write(0x07, 1));
        out.push(write(0x08, 2));
        out.push_non_sysex(pc.clone());
        let mut popped = Vec::new();
        let mut now = 0;
        while !out.is_empty() {
            if let Some(msg) = out.due(now) {
                popped.push(msg);
            }
            now += 1_000_000;
        }
        assert_eq!(popped, vec![write(0x07, 1), write(0x08, 2), pc.clone()]);

        // A write to the first address queued after the Program Change must not jump ahead of it, and
        // a write queued before it must not be replaced by one after it.
        out.push(write(0x07, 1));
        out.push_non_sysex(pc.clone());
        out.push(write(0x07, 9));
        out.push_non_sysex(pc.clone());
        out.push(write(0x07, 9));
        let mut popped = Vec::new();
        let mut now = 0;
        while !out.is_empty() {
            if let Some(msg) = out.due(now) {
                popped.push(msg);
            }
            now += 1_000_000;
        }
        assert_eq!(popped, vec![write(0x07, 1), pc.clone(), write(0x07, 9), pc.clone(), write(0x07, 9)]);
    }

    #[test]
    fn a_waiting_write_to_the_same_address_is_replaced_in_place() {
        let mut out = SysexOutbox::default();
        let vs = |v: u8| [0xF0, 0x41, 0x10, 0x00, 0x53, 0x12, 0x10, 0x00, 0x10, 0x07, v, 0x00, 0xF7].to_vec();
        out.push(vs(1));
        out.push(dt1(Model::Vc1, 128, &[0x01]));
        out.push(rq1(Model::Vc1, 128, 0x40));
        out.push(rq1(Model::Vc1, 128, 0x40));
        out.push(vs(2));
        out.push(dt1(Model::Vc1, 128, &[0x02]));
        out.push(dt1(Model::Vc1, 129, &[0x03]));
        assert_eq!(out.due(0), Some(vs(2)));
        assert_eq!(out.due(u64::MAX / 4), Some(dt1(Model::Vc1, 128, &[0x02])));
        assert_eq!(out.due(u64::MAX / 2), Some(rq1(Model::Vc1, 128, 0x40)));
        assert_eq!(out.due(u64::MAX / 4 * 3), Some(dt1(Model::Vc1, 129, &[0x03])));
        assert!(out.is_empty());
    }

    #[test]
    fn file_messages_are_never_merged_or_dropped() {
        let mut out = SysexOutbox::vsynth();
        let first = dt1(Model::Vc1, 128, &[0x01]);
        let second = dt1(Model::Vc1, 128, &[0x02]);
        out.push_file(vec![first.clone(), second.clone()]);
        assert_eq!(out.file_len(), 2);
        // A host write to the same address does not replace a file message, nor match one.
        out.push(dt1(Model::Vc1, 128, &[0x03]));
        assert_eq!(out.len(), 3);
        assert_eq!(out.file_len(), 2);
        out.clear_file();
        assert_eq!(out.file_len(), 0);
        assert_eq!(out.len(), 1);
        assert_eq!(out.due(0), Some(dt1(Model::Vc1, 128, &[0x03])));
    }

    #[test]
    fn a_host_write_does_not_drop_a_waiting_file_message_as_a_copy() {
        let mut out = SysexOutbox::vsynth();
        let msg = dt1(Model::Vc1, 128, &[0x01]);
        out.push_file(vec![msg.clone()]);
        out.push(msg.clone());
        assert_eq!(out.len(), 2);
        assert_eq!(out.file_len(), 1);
    }

    #[test]
    fn clear_sysex_keeps_file_messages_in_order() {
        let mut out = SysexOutbox::vsynth();
        let file_msg = dt1(Model::Vc1, 128, &[0x01]);
        out.push(dt1(Model::Vc1, 129, &[0x02]));
        out.push_file(vec![file_msg.clone()]);
        out.push_non_sysex(vec![0xC0, 0x05]);
        out.clear_sysex_except(&[]);
        assert_eq!(out.len(), 2);
        assert_eq!(out.file_len(), 1);
        assert_eq!(out.due(0), Some(file_msg));
    }

    #[test]
    fn checksum_matches_the_verified_vectors() {
        assert_eq!(checksum(&[0x00, 0x01, 0x00, 0x00, 0x00, 0x40]), 0x3F);
        assert_eq!(checksum(&[0x00, 0x01, 0x00, 0x1A]), 0x65);
        assert_eq!(checksum(&[0x10, 0x00, 0x05, 0x00, 0x00, 0x00, 0x7F, 0x0B, 0x40, 0x40, 0x08, 0x36, 0x00, 0x00, 0x32, 0x7F, 0x00, 0x40]), 0x32);
        // A sum that is already a multiple of 128 gives zero, not 128.
        assert_eq!(checksum(&[0x40, 0x40]), 0x00);
    }

    #[test]
    fn vc1_requests_and_writes_match_the_verified_bytes() {
        // 00 01 00 is 128 in 7-bit packing.
        assert_eq!(rq1(Model::Vc1, 128, 0x40), VC1_RQ1_UPPER_COMMON.to_vec());
        assert_eq!(dt1(Model::Vc1, 128, &[0x1A]), VC1_DT1_WRITE.to_vec());
    }

    #[test]
    fn vc2_request_matches_the_verified_bytes() {
        let base = Model::Vc2.address_of(0);
        assert_eq!(base, 0x10 << 21, "10 00 00 00 packs to 0x10 * 128^3");
        assert_eq!(rq1(Model::Vc2, base, 331), VC2_RQ1_COMMON.to_vec());
    }

    #[test]
    fn packing_round_trips_and_sizes_are_fixed_width() {
        let mut out = Vec::new();
        pack7(0x3F, 3, &mut out);
        assert_eq!(out, vec![0x00, 0x00, 0x3F]);
        out.clear();
        pack7(447, 3, &mut out);
        assert_eq!(out, vec![0x00, 0x03, 0x3F]);
        assert_eq!(unpack7(&[0x00, 0x03, 0x3F]), 447);
        assert_eq!(unpack7(&[0x10, 0x00, 0x05, 0x0C]), (0x10 << 21) + 5 * 128 + 12);
    }

    #[test]
    fn dump_requests_cover_the_whole_temporary_area() {
        let vc1 = dump_requests(Model::Vc1);
        assert_eq!(vc1.len(), 7);
        assert_eq!(vc1[0], rq1(Model::Vc1, 0, 64));
        assert_eq!(vc1[6], rq1(Model::Vc1, 384, 64));
        let vc2 = dump_requests(Model::Vc2);
        assert_eq!(vc2.len(), 4);
        assert_eq!(vc2[1], rq1(Model::Vc2, Model::Vc2.address_of(384), 67));
        assert_eq!(vc2[3], rq1(Model::Vc2, Model::Vc2.address_of(640), 14));
        // The VC-1 blocks tile the 448-byte image exactly.
        assert_eq!(Model::Vc1.blocks().iter().map(|b| b.len).sum::<usize>(), Model::Vc1.image_len());
        for model in [Model::Vc1, Model::Vc2] {
            let last = model.blocks().last().expect("blocks");
            assert_eq!(last.offset + last.len, model.image_len());
        }
    }

    #[test]
    fn parser_decodes_the_synthetic_vc2_vocoder_dt1() {
        let mut parser = SysexParser::default();
        let out = parser.push(&VC2_VOCODER_DT1);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].model, Model::Vc2);
        assert_eq!(out[0].addr, Model::Vc2.address_of(640));
        assert_eq!(out[0].data, vec![0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x00, 0x20]);
        assert_eq!(parser.rejected(), 0);
    }

    #[test]
    fn parser_skips_realtime_bytes_inside_a_message_and_handles_split_input() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&[0xFE, 0xFE]);
        bytes.extend_from_slice(&VC2_VOCODER_DT1[..10]);
        bytes.push(0xF8);
        bytes.extend_from_slice(&VC2_VOCODER_DT1[10..20]);
        bytes.push(0xFE);
        bytes.extend_from_slice(&VC2_VOCODER_DT1[20..]);
        bytes.push(0xFE);
        // Feed in odd-sized pieces, as the worker's chunks arrive.
        let mut parser = SysexParser::default();
        let mut found = Vec::new();
        for piece in bytes.chunks(3) {
            found.extend(parser.push(piece));
        }
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].data.len(), 14);
        assert_eq!(parser.rejected(), 0);
    }

    #[test]
    fn parser_takes_back_to_back_messages_and_ignores_channel_messages() {
        let mut bytes = vec![0x90, 60, 100];
        bytes.extend_from_slice(&VC2_VOCODER_DT1);
        bytes.extend_from_slice(&VC2_VOCODER_DT1_AFTER);
        bytes.extend_from_slice(&[0xB0, 0x00, 0x01]);
        let out = SysexParser::default().push(&bytes);
        assert_eq!(out.len(), 2);
        assert_eq!(out[1].data[12..14], [0x01, 0x21]);
    }

    #[test]
    fn parser_rejects_a_bad_checksum_and_unknown_models() {
        let mut bad = VC2_VOCODER_DT1;
        bad[bad.len() - 2] ^= 0x01;
        let mut parser = SysexParser::default();
        assert!(parser.push(&bad).is_empty());
        assert_eq!(parser.rejected(), 1);
        // A Universal Identity Reply is not a DT1 and is dropped.
        assert!(parser.push(&[0xF0, 0x7E, 0x10, 0x06, 0x02, 0x41, 0x0D, 0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0xF7]).is_empty());
    }

    #[test]
    fn parser_drops_a_message_cut_short_by_a_status_byte() {
        let mut parser = SysexParser::default();
        let mut cut = VC2_VOCODER_DT1[..12].to_vec();
        cut.extend_from_slice(&[0x90, 60, 100]);
        cut.extend_from_slice(&VC2_VOCODER_DT1);
        let out = parser.push(&cut);
        assert_eq!(out.len(), 1);
        assert_eq!(parser.rejected(), 1);
    }

    #[test]
    fn encoder_output_parses_back_for_both_cards() {
        for model in [Model::Vc1, Model::Vc2] {
            let addr = model.address_of(10);
            let msg = dt1(model, addr, &[1, 2, 3, 127]);
            let out = SysexParser::default().push(&msg);
            assert_eq!(out, vec![Dt1 { model, addr, data: vec![1, 2, 3, 127] }]);
        }
    }

    #[test]
    fn d50_names_use_the_manual_table() {
        assert_eq!(d50_char(0x06), 'F');
        assert_eq!(d50_char(0x1B), 'a');
        assert_eq!(d50_char(53), '1');
        assert_eq!(d50_char(61), '9');
        assert_eq!(d50_char(62), '0');
        assert_eq!(d50_char(63), '-');
        assert_eq!(d50_code('F'), 0x06);
        assert_eq!(d50_code('a'), 0x1B);
        assert_eq!(d50_code('?'), 0);
        let codes = d50_name_codes::<10>("FAT Bass");
        assert_eq!(codes, [6, 1, 20, 0, 2, 27, 45, 45, 0, 0]);
        assert_eq!(d50_name(&codes), "FAT Bass");
        assert_eq!(d50_name(&[0, 0, 0]), "");
    }

    #[test]
    fn vc2_name_stops_at_zero_and_trims() {
        assert_eq!(vc2_name(b"TestVoice 01\0\x04"), "TestVoice 01");
        // DEL and control bytes show as spaces, which are trimmed.
        assert_eq!(vc2_name(&[0x41, 0x7F, 0x05]), "A");
    }

    #[test]
    fn image_applies_dt1s_and_bumps_generation_only_on_change() {
        let mut image = CardImage::new(Model::Vc2);
        assert_eq!(image.generation, 0);
        assert!(image.byte(640).is_none());
        let first = Dt1 { model: Model::Vc2, addr: Model::Vc2.address_of(640), data: VC2_VOCODER_DT1[11..25].to_vec() };
        assert!(image.apply(&first));
        assert_eq!(image.generation, 1);
        assert_eq!(image.byte(640 + 12), Some(0x00));
        assert!(!image.apply(&first), "the same data changes nothing");
        assert_eq!(image.generation, 1);
        let formant = Dt1 { model: Model::Vc2, addr: Model::Vc2.address_of(652), data: vec![0x01] };
        assert!(image.apply(&formant));
        assert_eq!(image.byte(652), Some(0x01));
        assert_eq!(image.generation, 2);
        // Another card's data and addresses outside the image are ignored.
        assert!(!image.apply(&Dt1 { model: Model::Vc1, addr: 0, data: vec![1] }));
        assert!(!image.apply(&Dt1 { model: Model::Vc2, addr: Model::Vc2.address_of(700), data: vec![1] }));
        assert!(!image.is_complete());
    }

    #[test]
    fn vc1_image_completes_when_every_block_arrives() {
        let mut image = CardImage::new(Model::Vc1);
        for req in dump_requests(Model::Vc1) {
            assert_eq!(req.len(), 13);
        }
        for block in Model::Vc1.blocks() {
            let dt1 = Dt1 { model: Model::Vc1, addr: Model::Vc1.address_of(block.offset), data: vec![0x05; block.len] };
            assert!(image.apply(&dt1));
        }
        assert!(image.is_complete());
        assert_eq!(image.bytes_at(128, 10), Some(&[0x05; 10][..]));
    }

    #[test]
    fn outbox_paces_messages_and_keeps_order() {
        let mut outbox = SysexOutbox::default();
        let a = vec![0xF0, 1, 0xF7];
        let b = vec![0xF0, 2, 0xF7];
        outbox.push(a.clone());
        outbox.push(b.clone());
        assert_eq!(outbox.due(0), Some(a));
        let gap = outbox.message_cycles(3);
        assert!(gap >= SYSEX_GAP_CYCLES);
        assert_eq!(outbox.due(gap - 1), None);
        assert_eq!(outbox.due(gap), Some(b));
        assert!(outbox.is_empty());
        outbox.push(vec![0xF0, 3, 0xF7]);
        let hold = gap + 20_000_000;
        outbox.hold_until(hold);
        assert_eq!(outbox.due(hold - 1), None);
        assert!(outbox.due(hold).is_some());
    }

    #[test]
    fn the_vsynth_outbox_waits_half_cable_time_and_no_gap() {
        let mut outbox = SysexOutbox::vsynth();
        let first = vec![0xF0; 13];
        let second = vec![0xF7; 13];
        outbox.push(first.clone());
        outbox.push(second.clone());
        let now = 1_000;
        assert_eq!(outbox.due(now), Some(first));
        let wait = 13 * MIDI_BYTE_CYCLES / 2;
        assert_eq!(outbox.message_cycles(13), wait);
        assert_eq!(outbox.due(now + wait - 1), None);
        assert_eq!(outbox.due(now + wait), Some(second));
        assert!(outbox.is_empty());
    }

    #[test]
    fn the_default_outbox_keeps_cable_time_and_the_30_ms_gap() {
        let mut outbox = SysexOutbox::default();
        outbox.push(vec![0xF0; 13]);
        outbox.push(vec![0xF7; 13]);
        assert!(outbox.due(0).is_some());
        let wait = 13 * MIDI_BYTE_CYCLES + SYSEX_GAP_CYCLES;
        assert_eq!(outbox.message_cycles(13), wait);
        assert_eq!(outbox.due(wait - 1), None);
        assert!(outbox.due(wait).is_some());
    }

    #[test]
    fn outbox_len_counts_waiting_messages() {
        let mut outbox = SysexOutbox::vsynth();
        assert_eq!(outbox.len(), 0);
        outbox.push(vec![0xF0, 1, 0xF7]);
        outbox.push(vec![0xF0, 2, 0xF7]);
        assert_eq!(outbox.len(), 2);
        let _ = outbox.due(0);
        assert_eq!(outbox.len(), 1);
    }

    /// The verified VC-1 name requests (patches 0, 1 and 63), byte for byte.
    const VC1_NAME_RQ1_PATCH0: [u8; 13] = [0xF0, 0x41, 0x00, 0x14, 0x11, 0x02, 0x03, 0x00, 0x00, 0x00, 0x12, 0x69, 0xF7];
    const VC1_NAME_RQ1_PATCH1: [u8; 13] = [0xF0, 0x41, 0x00, 0x14, 0x11, 0x02, 0x06, 0x40, 0x00, 0x00, 0x12, 0x26, 0xF7];
    const VC1_NAME_RQ1_PATCH63: [u8; 13] = [0xF0, 0x41, 0x00, 0x14, 0x11, 0x03, 0x5F, 0x40, 0x00, 0x00, 0x12, 0x4C, 0xF7];
    /// The verified VC-2 name request for slot 0.
    const VC2_NAME_RQ1_SLOT0: [u8; 17] =
        [0xF0, 0x41, 0x10, 0x00, 0x00, 0x0D, 0x11, 0x20, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x0C, 0x53, 0xF7];

    fn vc1_name_dt1(patch: usize, name: &str) -> Dt1 {
        Dt1 { model: Model::Vc1, addr: Model::Vc1.name_address(patch), data: d50_name_codes::<18>(name).to_vec() }
    }

    fn vc2_name_dt1(patch: usize, name: &str) -> Dt1 {
        let mut data = vec![0u8; 12];
        data[..name.len()].copy_from_slice(name.as_bytes());
        Dt1 { model: Model::Vc2, addr: Model::Vc2.name_address(patch), data }
    }

    #[test]
    fn name_requests_match_the_verified_bytes() {
        assert_eq!(Model::Vc1.name_address(0), 33_152);
        assert_eq!(Model::Vc1.name_address(63), 61_376);
        assert_eq!(rq1(Model::Vc1, Model::Vc1.name_address(0), 18), VC1_NAME_RQ1_PATCH0.to_vec());
        assert_eq!(rq1(Model::Vc1, Model::Vc1.name_address(1), 18), VC1_NAME_RQ1_PATCH1.to_vec());
        assert_eq!(rq1(Model::Vc1, Model::Vc1.name_address(63), 18), VC1_NAME_RQ1_PATCH63.to_vec());
        assert_eq!(rq1(Model::Vc2, Model::Vc2.name_address(0), 12), VC2_NAME_RQ1_SLOT0.to_vec());
    }

    #[test]
    fn name_requests_cover_all_64_patches_on_both_cards() {
        for model in [Model::Vc1, Model::Vc2] {
            let reqs = name_requests(model);
            assert_eq!(reqs.len(), 64);
            assert_eq!(reqs[0], rq1(model, model.name_address(0), model.name_len() as u32));
            assert_eq!(reqs[63], rq1(model, model.name_address(63), model.name_len() as u32));
        }
        assert_eq!(name_requests(Model::Vc1)[0], VC1_NAME_RQ1_PATCH0.to_vec());
        assert_eq!(name_requests(Model::Vc2)[0], VC2_NAME_RQ1_SLOT0.to_vec());
    }

    #[test]
    fn patch_names_store_a_vc1_name_once_and_bump_generation_once_per_change() {
        let mut names = PatchNames::new(Model::Vc1);
        assert_eq!(names.card(), CardMode::Vc1);
        assert_eq!(names.len(), CARD_PATCHES);
        assert_eq!(names.generation, 0);
        assert!(names.apply(&vc1_name_dt1(0, "TEST ONE")));
        assert_eq!(names.name(0), Some("TEST ONE"));
        assert_eq!(names.generation, 1);
        assert!(!names.apply(&vc1_name_dt1(0, "TEST ONE")), "a repeat changes nothing");
        assert_eq!(names.generation, 1);
        // One DT1 covering two neighbouring names is one change for the generation.
        let mut data = vec![0u8; 448 + 18];
        data[..18].copy_from_slice(&d50_name_codes::<18>("TEST TWO"));
        data[448..].copy_from_slice(&d50_name_codes::<18>("TEST THREE"));
        assert!(names.apply(&Dt1 { model: Model::Vc1, addr: Model::Vc1.name_address(1), data }));
        assert_eq!(names.name(1), Some("TEST TWO"));
        assert_eq!(names.name(2), Some("TEST THREE"));
        assert_eq!(names.generation, 2);
    }

    #[test]
    fn patch_names_ignore_the_temporary_area_and_other_cards() {
        let mut names = PatchNames::new(Model::Vc1);
        let temp = Dt1 { model: Model::Vc1, addr: Model::Vc1.address_of(0), data: vec![0x05; 448] };
        assert!(!names.apply(&temp));
        assert_eq!(names.generation, 0);
        assert!(names.name(0).is_none());
        let mut vc2 = PatchNames::new(Model::Vc2);
        assert!(!vc2.apply(&vc1_name_dt1(0, "TEST ONE")));
        assert_eq!(vc2.generation, 0);
    }

    #[test]
    fn patch_names_store_a_vc2_name_from_ascii_bytes() {
        let mut names = PatchNames::new(Model::Vc2);
        assert!(names.apply(&vc2_name_dt1(0, "TEST ONE")));
        assert_eq!(names.name(0), Some("TEST ONE"));
        assert_eq!(names.generation, 1);
        assert!(!names.apply(&vc2_name_dt1(0, "TEST ONE")));
        assert_eq!(names.generation, 1);
    }

    #[test]
    fn patch_names_complete_after_all_64_on_both_cards() {
        for model in [Model::Vc1, Model::Vc2] {
            let mut names = PatchNames::new(model);
            for patch in 0..CARD_PATCHES {
                assert!(!names.is_complete());
                let dt1 = if model == Model::Vc1 { vc1_name_dt1(patch, "TEST ONE") } else { vc2_name_dt1(patch, "TEST ONE") };
                assert!(names.apply(&dt1));
            }
            assert!(names.is_complete());
            assert_eq!(names.generation, 64);
            assert_eq!(names.name(63), Some("TEST ONE"));
        }
    }
}
