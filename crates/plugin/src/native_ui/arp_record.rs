#![cfg_attr(
    not(test),
    allow(dead_code, reason = "the ARP page uses the recorder in the next step")
)]

//! Turns the notes and controllers the host plays into ARP pattern writes.
//!
//! [`Recorder`] is pure: it is fed [`FeedEvent`]s and reads the pattern it is given, and returns the
//! writes to send. The caller applies each [`Recorded`]'s writes to its state before the next call.

use vxt_engine::synth_state::{ARP_LINES, ArpLine, ArpState, ArpStep};

use super::page_arp::ArpField;
use crate::record_feed::FeedEvent;

/// Whether a played key writes steps on the DAW timeline or at a step cursor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Real,
    Step,
}

/// What one call asks the page to write, in send order, and what went wrong.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Recorded {
    /// Each write is a field and its value. A line taken for a new pitch or controller comes first
    /// as its `LineCtrl` and `LineNumber`, then the `Step` writes on it.
    pub writes: Vec<(ArpField, i32)>,
    /// An event or a pending controller could not get a line.
    pub full: bool,
    /// Real Rec was fed a playing event with no host position.
    pub no_position: bool,
}

/// One key that is down and was recorded (or would have been, given a line).
#[derive(Clone, Debug)]
struct Held {
    channel: u8,
    note: u8,
    /// The line the note was written on, or `None` when no line was free.
    line: Option<usize>,
    /// The note-on's DAW beat (Real Rec only).
    on_beat: f64,
    /// The step the note-on landed on.
    start: usize,
}

/// The recording state for one arming of REAL REC or STEP REC.
#[derive(Debug)]
pub(super) struct Recorder {
    mode: Mode,
    /// The step the next note, TIE or REST lands on (Step Rec).
    cursor: usize,
    /// The step the current chord was written on (Step Rec).
    chord: usize,
    held: Vec<Held>,
    /// The latest value of each controller moved since the last step was entered (Step Rec).
    pending: Vec<(u8, u8)>,
}

/// The beats one step spans for each grid setting.
pub(super) fn grid_beats(grid: u8) -> f64 {
    match grid {
        1 => 0.5,
        2 => 0.75,
        3 => 0.25,
        4 => 0.375,
        5 => 0.125,
        // Grid 0 (1/4) and anything past 5 read as one beat.
        _ => 1.0,
    }
}

/// The step a DAW beat rounds to, wrapped into the pattern (a count-in wraps the same way).
pub(super) fn step_at(beat: f64, grid: u8, end_point: u8) -> usize {
    let steps = i64::from(end_point) + 1;
    ((beat / grid_beats(grid)).round() as i64).rem_euclid(steps) as usize
}

/// The step the playhead is in at a DAW beat: the step the beat falls within.
pub(super) fn playhead_at(beat: f64, grid: u8, end_point: u8) -> usize {
    let steps = i64::from(end_point) + 1;
    ((beat / grid_beats(grid)).floor() as i64).rem_euclid(steps) as usize
}

/// A recordable message, parsed from the three bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Msg {
    On { channel: u8, note: u8, velocity: u8 },
    Off { channel: u8, note: u8 },
    Cc { number: u8, value: u8 },
}

fn parse(bytes: [u8; 3]) -> Option<Msg> {
    let [status, a, b] = bytes;
    if a > 0x7F || b > 0x7F {
        return None;
    }
    let channel = status & 0x0F;
    match status & 0xF0 {
        0x90 if b > 0 => Some(Msg::On {
            channel,
            note: a,
            velocity: b,
        }),
        0x80 | 0x90 => Some(Msg::Off { channel, note: a }),
        // Bank select, sustain and the channel mode messages are never recorded.
        0xB0 if !matches!(a, 0 | 32 | 64 | 120..=127) => Some(Msg::Cc {
            number: a,
            value: b,
        }),
        _ => None,
    }
}

fn put(work: &mut ArpState, rec: &mut Recorded, field: ArpField, value: i32) {
    rec.writes.push((field, value));
    match field {
        ArpField::LineCtrl(line) => work.lines[line].ctrl = value != 0,
        ArpField::LineNumber(line) => work.lines[line].number = value as u8,
        ArpField::Step(line, step) => work.lines[line].steps[step] = value as u8,
        _ => {}
    }
}

fn has_steps(line: &ArpLine) -> bool {
    line.steps.iter().any(|&b| b != 0)
}

/// The line for a pitch or controller: the line already holding it (preferring one with steps,
/// then the lowest even when empty), else the lowest line with no steps. The flag says the line
/// must first be switched to this kind and number.
fn choose_line(lines: &[ArpLine; ARP_LINES], ctrl: bool, number: u8) -> Option<(usize, bool)> {
    let same = || {
        lines
            .iter()
            .enumerate()
            .filter(move |(_, l)| l.ctrl == ctrl && l.number == number)
            .map(|(i, _)| i)
    };
    same()
        .find(|&i| has_steps(&lines[i]))
        .or_else(|| same().next())
        .map(|i| (i, false))
        .or_else(|| lines.iter().position(|l| !has_steps(l)).map(|i| (i, true)))
}

fn ensure_line(work: &mut ArpState, rec: &mut Recorded, ctrl: bool, number: u8) -> Option<usize> {
    let Some((line, retag)) = choose_line(&work.lines, ctrl, number) else {
        rec.full = true;
        return None;
    };
    if retag {
        put(work, rec, ArpField::LineCtrl(line), i32::from(ctrl));
        put(work, rec, ArpField::LineNumber(line), i32::from(number));
    }
    Some(line)
}

/// Ends a Real Rec note at `off_beat`: ties on the steps it covers after its start, only where the
/// step is empty, never reaching its start again.
fn end_real(held: &Held, off_beat: f64, work: &mut ArpState, rec: &mut Recorded) {
    let Some(line) = held.line else { return };
    if off_beat <= held.on_beat {
        return;
    }
    let grid = grid_beats(work.grid);
    let covered = (off_beat / grid).round() as i64 - (held.on_beat / grid).round() as i64;
    let end = usize::from(work.end_point);
    let steps = end + 1;
    let ties = usize::try_from(covered - 1).map_or(0, |n| n.min(end));
    for k in 1..=ties {
        let step = (held.start + k) % steps;
        if work.lines[line].steps[step] == 0 {
            put(
                work,
                rec,
                ArpField::Step(line, step),
                i32::from(ArpStep::Tie.encode()),
            );
        }
    }
}

impl Recorder {
    #[must_use]
    pub(super) fn new(mode: Mode) -> Self {
        Self {
            mode,
            cursor: 0,
            chord: 0,
            held: Vec::new(),
            pending: Vec::new(),
        }
    }

    pub(super) fn mode(&self) -> Mode {
        self.mode
    }

    pub(super) fn cursor(&self) -> usize {
        self.cursor
    }

    pub(super) fn set_cursor(&mut self, step: usize) {
        self.cursor = step;
    }

    /// One played message. Real Rec reads its beat and playing flag; Step Rec ignores both.
    pub(super) fn event(&mut self, ev: FeedEvent, arp: &ArpState) -> Recorded {
        let mut rec = Recorded::default();
        let Some(msg) = parse(ev.bytes) else {
            return rec;
        };
        self.wrap_cursor(arp);
        let mut work = arp.clone();
        match self.mode {
            Mode::Real => {
                if !ev.playing {
                    return rec;
                }
                let Some(beat) = ev.beat else {
                    rec.no_position = true;
                    return rec;
                };
                match msg {
                    Msg::On {
                        channel,
                        note,
                        velocity,
                    } => {
                        self.real_on(&mut work, &mut rec, channel, note, velocity, beat);
                    }
                    Msg::Off { channel, note } => {
                        if let Some(held) = self.take_held(channel, note) {
                            end_real(&held, beat, &mut work, &mut rec);
                        }
                    }
                    Msg::Cc { number, value } => {
                        let step = step_at(beat, work.grid, work.end_point);
                        if let Some(line) = ensure_line(&mut work, &mut rec, true, number) {
                            let byte = ArpStep::Cc(value).encode();
                            put(
                                &mut work,
                                &mut rec,
                                ArpField::Step(line, step),
                                i32::from(byte),
                            );
                        }
                    }
                }
            }
            Mode::Step => match msg {
                Msg::On {
                    channel,
                    note,
                    velocity,
                } => {
                    self.step_on(&mut work, &mut rec, channel, note, velocity);
                }
                Msg::Off { channel, note } => {
                    self.take_held(channel, note);
                }
                Msg::Cc { number, value } => self.step_cc(number, value),
            },
        }
        rec
    }

    /// Every Real Rec note still held ends at `beat`, with its ties up to there. Step Rec: nothing.
    pub(super) fn stopped(&mut self, beat: f64, arp: &ArpState) -> Recorded {
        let mut rec = Recorded::default();
        if self.mode == Mode::Real {
            let mut work = arp.clone();
            for held in std::mem::take(&mut self.held) {
                end_real(&held, beat, &mut work, &mut rec);
            }
        }
        rec
    }

    /// TIE (Step Rec): ties every held key's line on the cursor step and moves on. With no key
    /// held it is a REST.
    pub(super) fn tie(&mut self, arp: &ArpState) -> Recorded {
        let mut rec = Recorded::default();
        if self.mode == Mode::Real {
            return rec;
        }
        self.wrap_cursor(arp);
        let mut work = arp.clone();
        let step = self.cursor;
        for line in self.held.iter().filter_map(|h| h.line) {
            put(
                &mut work,
                &mut rec,
                ArpField::Step(line, step),
                i32::from(ArpStep::Tie.encode()),
            );
        }
        self.land_pending(&mut work, &mut rec, step);
        self.advance(arp.end_point);
        rec
    }

    /// REST (Step Rec): moves on and writes no note.
    pub(super) fn rest(&mut self, arp: &ArpState) -> Recorded {
        let mut rec = Recorded::default();
        if self.mode == Mode::Real {
            return rec;
        }
        self.wrap_cursor(arp);
        let mut work = arp.clone();
        let step = self.cursor;
        self.land_pending(&mut work, &mut rec, step);
        self.advance(arp.end_point);
        rec
    }

    fn wrap_cursor(&mut self, arp: &ArpState) {
        if self.cursor > usize::from(arp.end_point) {
            self.cursor = 0;
        }
    }

    fn advance(&mut self, end_point: u8) {
        self.cursor = (self.cursor + 1) % (usize::from(end_point) + 1);
    }

    /// Removes and returns the held key for this channel and note, if any.
    fn take_held(&mut self, channel: u8, note: u8) -> Option<Held> {
        let at = self
            .held
            .iter()
            .position(|h| h.channel == channel && h.note == note)?;
        Some(self.held.remove(at))
    }

    fn real_on(
        &mut self,
        work: &mut ArpState,
        rec: &mut Recorded,
        channel: u8,
        note: u8,
        velocity: u8,
        beat: f64,
    ) {
        // A second note-on for a key still down ends the first one here.
        if let Some(old) = self.take_held(channel, note) {
            end_real(&old, beat, work, rec);
        }
        let start = step_at(beat, work.grid, work.end_point);
        let line = ensure_line(work, rec, false, note);
        if let Some(line) = line {
            put(
                work,
                rec,
                ArpField::Step(line, start),
                i32::from(ArpStep::Velocity(velocity).encode()),
            );
        }
        self.held.push(Held {
            channel,
            note,
            line,
            on_beat: beat,
            start,
        });
    }

    fn step_on(
        &mut self,
        work: &mut ArpState,
        rec: &mut Recorded,
        channel: u8,
        note: u8,
        velocity: u8,
    ) {
        self.take_held(channel, note);
        let landing = if self.held.is_empty() {
            let step = self.cursor;
            self.chord = step;
            self.advance(work.end_point);
            step
        } else {
            self.chord
        };
        let line = ensure_line(work, rec, false, note);
        if let Some(line) = line {
            put(
                work,
                rec,
                ArpField::Step(line, landing),
                i32::from(ArpStep::Velocity(velocity).encode()),
            );
        }
        self.land_pending(work, rec, landing);
        self.held.push(Held {
            channel,
            note,
            line,
            on_beat: 0.0,
            start: landing,
        });
    }

    fn step_cc(&mut self, number: u8, value: u8) {
        match self.pending.iter_mut().find(|(n, _)| *n == number) {
            Some(slot) => slot.1 = value,
            None => self.pending.push((number, value)),
        }
    }

    /// Writes every pending controller at `step` on its line, then clears the pending set.
    fn land_pending(&mut self, work: &mut ArpState, rec: &mut Recorded, step: usize) {
        for (number, value) in std::mem::take(&mut self.pending) {
            if let Some(line) = ensure_line(work, rec, true, number) {
                put(
                    work,
                    rec,
                    ArpField::Step(line, step),
                    i32::from(ArpStep::Cc(value).encode()),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use vxt_engine::synth_state::ARP_STEPS;

    use super::*;

    /// A pattern of the given grid and end point whose lines are all NOTE 60 and empty.
    fn pattern(grid: u8, end_point: u8) -> ArpState {
        ArpState {
            grid,
            end_point,
            lines: [ArpLine {
                ctrl: false,
                number: 60,
                steps: [0; ARP_STEPS],
            }; ARP_LINES],
            ..ArpState::default()
        }
    }

    /// What `page_arp::write_arp` does to the state for the three fields the recorder writes.
    fn apply(arp: &mut ArpState, rec: &Recorded) {
        for &(field, value) in &rec.writes {
            match field {
                ArpField::LineCtrl(line) => arp.lines[line].ctrl = value != 0,
                ArpField::LineNumber(line) => arp.lines[line].number = value as u8,
                ArpField::Step(line, step) => arp.lines[line].steps[step] = value as u8,
                other => panic!("the recorder never writes {other:?}"),
            }
        }
    }

    fn feed(rec: &mut Recorder, arp: &mut ArpState, ev: FeedEvent) -> Recorded {
        let out = rec.event(ev, arp);
        apply(arp, &out);
        out
    }

    fn at(bytes: [u8; 3], beat: f64) -> FeedEvent {
        FeedEvent {
            beat: Some(beat),
            playing: true,
            bytes,
        }
    }

    fn on(channel: u8, note: u8, velocity: u8, beat: f64) -> FeedEvent {
        at([0x90 | channel, note, velocity], beat)
    }

    fn off(channel: u8, note: u8, beat: f64) -> FeedEvent {
        at([0x80 | channel, note, 0], beat)
    }

    fn cc(channel: u8, number: u8, value: u8, beat: f64) -> FeedEvent {
        at([0xB0 | channel, number, value], beat)
    }

    /// A message with no host position, as Step Rec receives them.
    fn unclocked(bytes: [u8; 3]) -> FeedEvent {
        FeedEvent {
            beat: None,
            playing: false,
            bytes,
        }
    }

    fn step_steps(rec: &Recorded) -> Vec<usize> {
        let mut steps: Vec<usize> = rec
            .writes
            .iter()
            .filter_map(|(f, _)| match f {
                ArpField::Step(_, s) => Some(*s),
                _ => None,
            })
            .collect();
        steps.sort_unstable();
        steps
    }

    #[test]
    fn grid_beats_follow_the_grid_values() {
        let values: Vec<f64> = (0..6).map(grid_beats).collect();
        assert_eq!(values, [1.0, 0.5, 0.75, 0.25, 0.375, 0.125]);
    }

    #[test]
    fn a_note_lands_on_the_nearest_step() {
        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Real);
        let r = feed(&mut rec, &mut arp, on(0, 60, 100, 0.26));
        assert!(r.writes.contains(&(ArpField::Step(0, 1), 101)));

        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Real);
        let r = feed(&mut rec, &mut arp, on(0, 60, 100, 0.12));
        assert!(r.writes.contains(&(ArpField::Step(0, 0), 101)));
    }

    #[test]
    fn a_late_note_wraps_to_step_one() {
        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Real);
        let r = feed(&mut rec, &mut arp, on(0, 60, 100, 3.95));
        assert!(r.writes.contains(&(ArpField::Step(0, 0), 101)));
        assert!(
            !r.writes
                .iter()
                .any(|(f, _)| matches!(f, ArpField::Step(0, 16)))
        );
    }

    #[test]
    fn a_count_in_wraps_too() {
        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Real);
        let r = feed(&mut rec, &mut arp, on(0, 60, 100, -0.25));
        assert!(r.writes.contains(&(ArpField::Step(0, 15), 101)));
    }

    #[test]
    fn a_playhead_floors_into_the_step_it_is_in() {
        assert_eq!(playhead_at(0.26, 3, 15), 1);
        assert_eq!(playhead_at(0.24, 3, 15), 0);
        assert_eq!(playhead_at(-0.1, 3, 15), 15);
    }

    #[test]
    fn a_new_pitch_takes_the_lowest_empty_line_and_names_it() {
        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Real);
        let r = feed(&mut rec, &mut arp, on(0, 62, 100, 0.0));
        assert_eq!(
            r.writes,
            [
                (ArpField::LineCtrl(0), 0),
                (ArpField::LineNumber(0), 62),
                (ArpField::Step(0, 0), 101)
            ]
        );
    }

    #[test]
    fn a_pitch_with_a_line_reuses_it() {
        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Real);
        feed(&mut rec, &mut arp, on(0, 62, 100, 0.0));
        feed(&mut rec, &mut arp, off(0, 62, 0.0));
        let r = feed(&mut rec, &mut arp, on(0, 62, 100, 0.25));
        assert_eq!(r.writes, [(ArpField::Step(0, 1), 101)]);
    }

    #[test]
    fn an_empty_line_set_by_hand_attracts_its_pitch() {
        let mut arp = pattern(3, 15);
        arp.lines[3].number = 62;
        let mut rec = Recorder::new(Mode::Real);
        let r = feed(&mut rec, &mut arp, on(0, 62, 100, 0.0));
        assert_eq!(r.writes, [(ArpField::Step(3, 0), 101)]);
    }

    #[test]
    fn a_cc_takes_a_ctrl_line() {
        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Real);
        let r = feed(&mut rec, &mut arp, cc(0, 1, 40, 0.0));
        assert_eq!(
            r.writes,
            [
                (ArpField::LineCtrl(0), 1),
                (ArpField::LineNumber(0), 1),
                (ArpField::Step(0, 0), 41)
            ]
        );
    }

    #[test]
    fn a_seventeenth_pitch_is_dropped_and_reports_full() {
        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Real);
        for n in 0..16 {
            let r = feed(&mut rec, &mut arp, on(0, 40 + n, 100, 0.0));
            assert!(!r.full, "pitch {} should have a line", 40 + n);
            feed(&mut rec, &mut arp, off(0, 40 + n, 0.0));
        }
        let r = feed(&mut rec, &mut arp, on(0, 56, 100, 0.0));
        assert!(r.full);
        assert_eq!(r.writes, Vec::new());
    }

    #[test]
    fn a_line_renumbered_by_hand_no_longer_attracts_its_old_pitch() {
        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Real);
        feed(&mut rec, &mut arp, on(0, 62, 100, 0.0));
        feed(&mut rec, &mut arp, off(0, 62, 0.0));
        arp.lines[0].number = 70;
        let r = feed(&mut rec, &mut arp, on(0, 62, 100, 0.5));
        assert!(r.writes.contains(&(ArpField::LineNumber(1), 62)));
        assert!(r.writes.contains(&(ArpField::Step(1, 2), 101)));
    }

    #[test]
    fn excluded_controllers_are_never_recorded() {
        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Real);
        for number in [0, 32, 64, 120, 127] {
            let r = feed(&mut rec, &mut arp, cc(0, number, 50, 0.0));
            assert!(r.writes.is_empty(), "controller {number}");
            assert!(!r.full && !r.no_position);
        }
    }

    #[test]
    fn a_zero_velocity_note_on_is_a_note_off() {
        let mut arp = pattern(0, 15);
        let mut rec = Recorder::new(Mode::Real);
        feed(&mut rec, &mut arp, on(0, 60, 100, 0.0));
        let r = feed(&mut rec, &mut arp, at([0x90, 60, 0], 2.0));
        assert_eq!(r.writes, [(ArpField::Step(0, 1), 1)]);
    }

    #[test]
    fn any_channel_records() {
        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Real);
        let r = feed(&mut rec, &mut arp, on(5, 60, 100, 0.0));
        assert!(r.writes.contains(&(ArpField::Step(0, 0), 101)));
    }

    #[test]
    fn a_held_note_ties_the_steps_it_covers() {
        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Real);
        feed(&mut rec, &mut arp, on(0, 60, 100, 0.0));
        let r = feed(&mut rec, &mut arp, off(0, 60, 1.0));
        assert_eq!(
            r.writes,
            [
                (ArpField::Step(0, 1), 1),
                (ArpField::Step(0, 2), 1),
                (ArpField::Step(0, 3), 1)
            ]
        );
    }

    #[test]
    fn ties_skip_steps_that_hold_something() {
        let mut arp = pattern(3, 15);
        arp.lines[0].steps[2] = 50;
        let mut rec = Recorder::new(Mode::Real);
        feed(&mut rec, &mut arp, on(0, 60, 100, 0.0));
        let r = feed(&mut rec, &mut arp, off(0, 60, 1.0));
        assert_eq!(
            r.writes,
            [(ArpField::Step(0, 1), 1), (ArpField::Step(0, 3), 1)]
        );
    }

    #[test]
    fn a_note_held_past_the_loop_wraps_its_ties_but_not_onto_its_start() {
        let mut arp = pattern(3, 7);
        let mut rec = Recorder::new(Mode::Real);
        let r = feed(&mut rec, &mut arp, on(0, 60, 100, 1.5));
        assert!(r.writes.contains(&(ArpField::Step(0, 6), 101)));
        let r = feed(&mut rec, &mut arp, off(0, 60, 3.5));
        assert_eq!(step_steps(&r), [0, 1, 2, 3, 4, 5, 7]);
    }

    #[test]
    fn a_note_off_before_its_note_on_ties_nothing() {
        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Real);
        feed(&mut rec, &mut arp, on(0, 60, 100, 4.0));
        let r = feed(&mut rec, &mut arp, off(0, 60, 1.0));
        assert_eq!(r.writes, Vec::new());
    }

    #[test]
    fn the_stop_ends_held_notes() {
        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Real);
        feed(&mut rec, &mut arp, on(0, 60, 100, 0.0));
        let r = rec.stopped(1.0, &arp);
        assert_eq!(
            r.writes,
            [
                (ArpField::Step(0, 1), 1),
                (ArpField::Step(0, 2), 1),
                (ArpField::Step(0, 3), 1)
            ]
        );
        assert_eq!(rec.stopped(2.0, &arp).writes, Vec::new());
    }

    #[test]
    fn the_last_cc_value_in_a_step_wins() {
        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Real);
        feed(&mut rec, &mut arp, cc(0, 1, 10, 0.0));
        feed(&mut rec, &mut arp, cc(0, 1, 20, 0.1));
        assert!(arp.lines[0].ctrl);
        assert_eq!(arp.lines[0].steps[0], 21);
    }

    #[test]
    fn a_stopped_transport_records_nothing() {
        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Real);
        let stopped_on = FeedEvent {
            beat: Some(0.0),
            playing: false,
            bytes: [0x90, 60, 100],
        };
        let r = rec.event(stopped_on, &arp);
        assert!(r.writes.is_empty() && !r.no_position);
        apply(&mut arp, &r);
        assert_eq!(arp, pattern(3, 15));
    }

    #[test]
    fn no_position_while_playing_reports_it() {
        let arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Real);
        let r = rec.event(
            FeedEvent {
                beat: None,
                playing: true,
                bytes: [0x90, 60, 100],
            },
            &arp,
        );
        assert!(r.no_position);
        assert_eq!(r.writes, Vec::new());
    }

    #[test]
    fn each_key_fills_the_cursor_step_and_moves_on() {
        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Step);
        assert_eq!(rec.cursor(), 0);
        let r = feed(&mut rec, &mut arp, unclocked([0x90, 60, 100]));
        assert!(r.writes.contains(&(ArpField::Step(0, 0), 101)));
        feed(&mut rec, &mut arp, unclocked([0x80, 60, 0]));
        let r = feed(&mut rec, &mut arp, unclocked([0x90, 62, 100]));
        assert!(r.writes.contains(&(ArpField::Step(1, 1), 101)));
        assert_eq!(rec.cursor(), 2);
    }

    #[test]
    fn keys_held_together_make_a_chord() {
        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Step);
        feed(&mut rec, &mut arp, unclocked([0x90, 60, 100]));
        let r = feed(&mut rec, &mut arp, unclocked([0x90, 64, 100]));
        assert!(r.writes.contains(&(ArpField::Step(1, 0), 101)));
        assert_eq!(rec.cursor(), 1);
    }

    #[test]
    fn tie_ties_held_keys_and_moves_on() {
        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Step);
        feed(&mut rec, &mut arp, unclocked([0x90, 60, 100]));
        let r = rec.tie(&arp);
        apply(&mut arp, &r);
        assert_eq!(r.writes, [(ArpField::Step(0, 1), 1)]);
        assert_eq!(rec.cursor(), 2);
    }

    #[test]
    fn tie_with_no_key_held_is_a_rest() {
        let arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Step);
        assert_eq!(rec.mode(), Mode::Step);
        let r = rec.tie(&arp);
        assert_eq!(r.writes, Vec::new());
        assert_eq!(rec.cursor(), 1);
    }

    #[test]
    fn rest_moves_on_and_writes_no_note() {
        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Step);
        feed(&mut rec, &mut arp, unclocked([0x90, 60, 100]));
        feed(&mut rec, &mut arp, unclocked([0x80, 60, 0]));
        let r = rec.rest(&arp);
        assert_eq!(r.writes, Vec::new());
        assert_eq!(rec.cursor(), 2);
    }

    #[test]
    fn a_moved_cc_lands_on_the_next_step_entered() {
        let mut arp = pattern(3, 15);
        let mut rec = Recorder::new(Mode::Step);
        let r = feed(&mut rec, &mut arp, cc(0, 1, 50, 0.0));
        assert_eq!(r.writes, Vec::new());
        let r = feed(&mut rec, &mut arp, unclocked([0x90, 60, 100]));
        assert!(r.writes.contains(&(ArpField::Step(1, 0), 51)));
        feed(&mut rec, &mut arp, unclocked([0x80, 60, 0]));
        assert_eq!(rec.rest(&arp).writes, Vec::new());
    }

    #[test]
    fn the_cursor_wraps_at_the_end_point() {
        let arp = pattern(3, 2);
        let mut rec = Recorder::new(Mode::Step);
        rec.set_cursor(2);
        rec.rest(&arp);
        assert_eq!(rec.cursor(), 0);
    }

    #[test]
    fn a_shrunk_end_point_sends_the_cursor_home() {
        let mut arp = pattern(3, 3);
        let mut rec = Recorder::new(Mode::Step);
        rec.set_cursor(10);
        feed(&mut rec, &mut arp, cc(0, 1, 50, 0.0));
        let r = rec.rest(&arp);
        assert!(r.writes.contains(&(ArpField::Step(0, 0), 51)));
        assert_eq!(rec.cursor(), 1);
    }
}
