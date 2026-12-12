//! The audio side of the engine: pops stereo frames from the ring and pushes timed MIDI.
//!
//! Everything here is wait-free and allocation-free, so it can run on a real-time audio thread.

use std::sync::Arc;

use crate::shared::Shared;

/// Length of the fade at the start and at the end of a gap in the frames, in engine frames (5 ms).
const FADE_FRAMES: f32 = 220.5;

/// Gain envelope on what the port hands out. Frames from the ring pass at the gain, which rises to
/// one. While the ring is empty, the last frame is held and faded to zero, so a gap is a short dip
/// with no step in it. The gain moves the same way in both directions, so a gap that ends mid-fade
/// continues smoothly.
#[derive(Clone, Copy, Debug)]
struct Fade {
    gain: f32,
    hold: [f32; 2],
}

impl Fade {
    const STEP: f32 = 1.0 / FADE_FRAMES;

    fn live(&mut self, frame: [f32; 2]) -> [f32; 2] {
        self.gain = (self.gain + Self::STEP).min(1.0);
        self.hold = frame;
        [frame[0] * self.gain, frame[1] * self.gain]
    }

    fn gap(&mut self) -> [f32; 2] {
        self.gain = (self.gain - Self::STEP).max(0.0);
        [self.hold[0] * self.gain, self.hold[1] * self.gain]
    }
}

/// One MIDI message queued for the worker, stamped with its position on the engine's 44.1 kHz
/// frame timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TimedMidi {
    /// Frame index on the engine timeline at which the message should take effect.
    pub frame: u64,
    /// Number of valid bytes in `bytes` (1 to 3).
    pub len: u8,
    /// The message, for example `[0x90, 60, 100]` for note-on.
    pub bytes: [u8; 3],
}

/// Audio-thread end of an engine: the output frame consumer, external audio input producer, and
/// MIDI producer.
///
/// Frame positions are counted from the first frame the port delivers. Once the port has handed
/// out `n` frames, the next frame is number `n`.
pub struct AudioPort {
    frames: rtrb::Consumer<[f32; 2]>,
    in_frames: rtrb::Producer<[f32; 2]>,
    midi: rtrb::Producer<TimedMidi>,
    shared: Arc<Shared>,
    consumed: u64,
    fade: Fade,
}

impl AudioPort {
    pub(crate) fn new(
        frames: rtrb::Consumer<[f32; 2]>,
        in_frames: rtrb::Producer<[f32; 2]>,
        midi: rtrb::Producer<TimedMidi>,
        shared: Arc<Shared>,
    ) -> Self {
        Self { frames, in_frames, midi, shared, consumed: 0, fade: Fade { gain: 1.0, hold: [0.0; 2] } }
    }

    /// True once the worker is producing audio. Lock-free, so it is safe on the audio thread.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.shared.ready.load(std::sync::atomic::Ordering::Acquire)
    }

    /// True once the V-Synth's controller CC assignments have left the worker's `SysEx` outbox: a CC
    /// sent after this reaches the OS after them. Always false on the VC cards. Lock-free.
    #[must_use]
    pub fn controllers_assigned(&self) -> bool {
        self.shared.controllers_assigned.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Choose the XT's clock source: MIDI clock (the caller sends `F8` ticks) when `external`, else
    /// its own. Takes effect on the V-Synth OS only. Lock-free.
    pub fn set_external_clock(&self, external: bool) {
        self.shared.clock_external.store(external, std::sync::atomic::Ordering::Relaxed);
    }

    /// Stereo frames waiting in the ring.
    #[must_use]
    pub fn available(&self) -> usize {
        self.frames.slots()
    }

    /// Frames delivered so far; the engine-timeline position of the next frame.
    #[must_use]
    pub const fn consumed(&self) -> u64 {
        self.consumed
    }

    /// Frames the worker keeps queued ahead of this port: the fill it is holding now. A message
    /// stamped `consumed() + target_fill()` takes effect when the audio it belongs to is played.
    #[must_use]
    pub fn target_fill(&self) -> usize {
        self.shared.fill_live.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The fill last asked for with [`set_target_fill`](Self::set_target_fill), or the engine's
    /// starting one.
    #[must_use]
    pub fn fill_setting(&self) -> usize {
        self.shared.fill_setting.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Ask the worker to keep `frames` queued ahead (clamped by the worker to its ring). Applies
    /// within an iteration of the worker, without restarting the machine. Lock-free.
    pub fn set_target_fill(&self, frames: usize) {
        self.shared.fill_setting.store(frames, std::sync::atomic::Ordering::Relaxed);
    }

    /// Tell the worker the most engine frames one host callback takes from the ring (a block,
    /// converted to the engine rate, and what the rate converter pulls ahead). A state capture
    /// keeps that much queued throughout its pause. Zero says it is not known (the host has not
    /// processed a block yet): no capture pauses the machine until it is. Lock-free.
    pub fn set_host_pull(&self, frames: usize) {
        self.shared.host_pull.store(frames, std::sync::atomic::Ordering::Relaxed);
    }

    /// The last [`set_host_pull`](Self::set_host_pull), or `Options::host_pull_frames` before any.
    #[must_use]
    pub fn host_pull(&self) -> usize {
        self.shared.host_pull.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Fill `out` with the next frames from the engine. Returns how many were real frames. The rest
    /// of `out` is a gap: it is counted as an underrun and filled by the fade (the held last frame,
    /// faded to zero), never with a hard cut to silence.
    pub fn pop_frames(&mut self, out: &mut [[f32; 2]]) -> usize {
        let n = out.len().min(self.frames.slots());
        for slot in &mut out[..n] {
            let frame = self.frames.pop().unwrap_or([0.0; 2]);
            *slot = self.fade.live(frame);
        }
        if n < out.len() {
            for slot in &mut out[n..] {
                *slot = self.fade.gap();
            }
            Shared::add(&self.shared.underrun_calls, 1);
            Shared::add(&self.shared.underrun_frames, (out.len() - n) as u64);
        }
        self.consumed += n as u64;
        n
    }

    /// Push stereo external audio input frames (at the engine's 44.1 kHz sample rate) into the
    /// lock-free ring feeding the V-Synth XT's ESP analog audio inputs (`ExtIn` / `VC-2`).
    /// Wait-free and allocation-free; excess frames are dropped silently if the ring is full.
    pub fn push_input_frames(&mut self, input: &[[f32; 2]]) -> usize {
        let mut pushed = 0usize;
        for &frame in input {
            if self.in_frames.push(frame).is_ok() {
                pushed += 1;
            } else {
                break;
            }
        }
        pushed
    }

    /// Queue a MIDI message (1 to 3 bytes) to take effect at engine frame `at_frame`. A frame
    /// that the worker has already produced is applied as soon as possible.
    ///
    /// Returns `false` when the message was not queued: the queue is full (counted in
    /// `dropped_midi` as a refused attempt) or the length is invalid. The message is not kept
    /// here; a caller that must not lose it (a note-off) keeps it and retries in order.
    pub fn send_midi(&mut self, at_frame: u64, bytes: &[u8]) -> bool {
        if bytes.is_empty() || bytes.len() > 3 {
            return false;
        }
        let mut msg = TimedMidi { frame: at_frame, len: bytes.len() as u8, bytes: [0; 3] };
        msg.bytes[..bytes.len()].copy_from_slice(bytes);
        if self.midi.push(msg).is_ok() {
            true
        } else {
            Shared::add(&self.shared.dropped_midi, 1);
            false
        }
    }
}

/// The engine end of a MIDI queue, read by a test in place of the worker. See
/// [`AudioPort::with_midi_tap`].
pub struct MidiTap {
    midi: rtrb::Consumer<TimedMidi>,
}

impl MidiTap {
    /// The next queued message as `(engine frame, bytes, length)`, in the order it was sent.
    pub fn pop(&mut self) -> Option<(u64, [u8; 3], usize)> {
        self.midi.pop().ok().map(|m| (m.frame, m.bytes, usize::from(m.len)))
    }
}

impl AudioPort {
    /// A port whose MIDI queue (`midi_capacity` messages) is read through the returned tap. No
    /// frames are produced. For tests of the MIDI path without a machine.
    #[must_use]
    pub fn with_midi_tap(midi_capacity: usize) -> (Self, MidiTap) {
        let (frame_tx, frame_rx) = rtrb::RingBuffer::new(1);
        drop(frame_tx);
        let (in_tx, _in_rx) = rtrb::RingBuffer::new(1);
        let (midi_tx, midi_rx) = rtrb::RingBuffer::new(midi_capacity);
        let shared = Arc::new(Shared::new(0, 4096));
        shared.ready.store(true, std::sync::atomic::Ordering::Release);
        (Self::new(frame_rx, in_tx, midi_tx, shared), MidiTap { midi: midi_rx })
    }

    /// A port with no engine behind it: the caller pushes frames into the returned producer. For
    /// tests and tools that need the audio side alone.
    #[must_use]
    pub fn detached(capacity: usize) -> (Self, rtrb::Producer<[f32; 2]>) {
        let (frame_tx, frame_rx) = rtrb::RingBuffer::new(capacity);
        let (in_tx, _in_rx) = rtrb::RingBuffer::new(capacity.max(1));
        let (midi_tx, _midi_rx) = rtrb::RingBuffer::new(16);
        let shared = Arc::new(Shared::new(0, 4096));
        shared.ready.store(true, std::sync::atomic::Ordering::Release);
        (Self::new(frame_rx, in_tx, midi_tx, shared), frame_tx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn midi_is_delivered_in_send_order() {
        let (mut port, mut tap) = AudioPort::with_midi_tap(64);
        for i in 0..32u8 {
            assert!(port.send_midi(u64::from(i / 4), &[0x90, 60 + i, 100]));
        }
        for i in 0..32u8 {
            assert_eq!(tap.pop(), Some((u64::from(i / 4), [0x90, 60 + i, 100], 3)));
        }
        assert_eq!(tap.pop(), None);
    }

    #[test]
    fn full_queue_refuses_and_counts_instead_of_overwriting() {
        let (mut port, mut tap) = AudioPort::with_midi_tap(4);
        for i in 0..4u8 {
            assert!(port.send_midi(0, &[0x80, i, 0]));
        }
        assert!(!port.send_midi(0, &[0x80, 9, 0]), "fifth message must be refused");
        assert_eq!(port.shared.dropped_midi.load(std::sync::atomic::Ordering::Relaxed), 1);
        // The four accepted messages are intact; once the queue has room, the caller can resend.
        assert_eq!(tap.pop(), Some((0, [0x80, 0, 0], 3)));
        assert!(port.send_midi(0, &[0x80, 9, 0]));
    }

    #[test]
    fn the_fill_the_host_asks_for_does_not_move_the_live_fill_until_the_worker_takes_it() {
        let (port, _tap) = AudioPort::with_midi_tap(4);
        assert_eq!((port.fill_setting(), port.target_fill()), (4096, 4096));
        port.set_target_fill(2048);
        assert_eq!(port.fill_setting(), 2048);
        assert_eq!(port.target_fill(), 4096, "the worker publishes the fill it keeps");
    }

    #[test]
    fn invalid_lengths_are_refused() {
        let (mut port, _tap) = AudioPort::with_midi_tap(4);
        assert!(!port.send_midi(0, &[]));
        assert!(!port.send_midi(0, &[1, 2, 3, 4]));
    }
}
