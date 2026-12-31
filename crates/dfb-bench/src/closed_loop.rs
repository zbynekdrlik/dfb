//! The feedback loop itself.

use crate::{
    HOP, from_db,
    hand::{Hand, Moves, Place, WAITS, WAYS},
    rms,
    room::Room,
};

/// Anything that sits in the microphone channel. Works in place on blocks of
/// [`HOP`] samples.
pub trait Processor: Send {
    fn process(&mut self, block: &mut [f32]);
    /// `back` is the return a canceller expects in this step, `sent` the newest
    /// step it knows of what went to the PA. Whoever has no opinion on them
    /// takes all of the return away.
    fn process_with(&mut self, block: &mut [f32], back: &[f32], _sent: &[f32]) {
        for (b, r) in block.iter_mut().zip(back) {
            *b -= r;
        }
        self.process(block);
    }
    /// From now on it is told what the PA plays, see `hear_pa`, and no loudspeaker can be heard sooner than
    /// `after` samples later. False for one that has no use for that.
    fn with_feed(&mut self, _after: usize) -> bool {
        false
    }
    /// Before each step of a loop: all that the loudspeaker got one step ago, the own sound in it as loud as it
    /// came out of the channel.
    fn hear_pa(&mut self, _pa: &[f32]) {}
    /// From the next step on it also notes what becomes of this voice alone, by the gains it gives for all that is
    /// heard. A reset ends that.
    fn follow(&mut self, _voice: &[f32]) {}
    /// What became of it so far, as late as the output. `None` for one that cannot say it.
    fn followed(&self) -> Option<&[f32]> {
        None
    }
    /// How far the output is moved, hertz.
    fn shift_hz(&self) -> f32 {
        0.0
    }
    fn reset(&mut self);
}

impl<P: Processor + ?Sized> Processor for Box<P> {
    fn process(&mut self, block: &mut [f32]) {
        (**self).process(block);
    }
    fn process_with(&mut self, block: &mut [f32], back: &[f32], sent: &[f32]) {
        (**self).process_with(block, back, sent);
    }
    fn with_feed(&mut self, after: usize) -> bool {
        (**self).with_feed(after)
    }
    fn hear_pa(&mut self, pa: &[f32]) {
        (**self).hear_pa(pa);
    }
    fn follow(&mut self, voice: &[f32]) {
        (**self).follow(voice);
    }
    fn followed(&self) -> Option<&[f32]> {
        (**self).followed()
    }
    fn shift_hz(&self) -> f32 {
        (**self).shift_hz()
    }
    fn reset(&mut self) {
        (**self).reset();
    }
}

/// The microphone goes straight to the loudspeaker.
pub struct Nothing;

impl Processor for Nothing {
    fn process(&mut self, _: &mut [f32]) {}
    fn reset(&mut self) {}
}

/// What one pass through the loop recorded.
pub struct Run {
    pub mic: Vec<f32>,
    pub speaker: Vec<f32>,
}

/// microphone = source + room(loudspeaker, `delay` samples later);
/// loudspeaker = limiter(gain * processing(microphone)).
pub struct ClosedLoop<'a> {
    /// The places the microphone passes: only the first one when it stays.
    way: &'a [Vec<f32>],
    here: Place,
    next: Option<Place>,
    /// Steps before the microphone walks off.
    still: usize,
    delay: usize,
    gain: f32,
    /// What the loudspeaker plays besides this microphone.
    band: &'a [f32],
    /// After which step the microphone jumps, and where to.
    jump: Option<(usize, Place)>,
    hand: Option<Hand>,
}

/// Steps that a jump takes: 0.2 s, somebody who turns or stumbles.
const JUMP: f32 = 150.0;

impl<'a> ClosedLoop<'a> {
    /// `delay` is everything outside the processing and the room: converters,
    /// Dante, Live's buffers. With `moving` the microphone walks through all
    /// places of the room during the run, at an even pace.
    pub fn new(room: &'a Room, delay: usize, gain_db: f32, moving: bool) -> Self {
        assert!(delay >= HOP, "a loop shorter than one step");
        let way = &room.places[..if moving { room.places.len() } else { 1 }];
        Self {
            here: Place::new(&way[0], false),
            next: way.get(1).map(|p| Place::new(p, false)),
            way,
            still: 0,
            delay,
            gain: from_db(gain_db),
            band: &[],
            jump: None,
            hand: None,
        }
    }

    /// The microphone moves all the time, in another way for each `seed`. Before [`Self::with_jump`].
    pub fn in_hand(mut self, moves: Moves, seed: u64) -> Self {
        if moves != Moves::default() {
            assert!(self.jump.is_none() && self.delay >= HOP + WAITS);
            self.here = Place::new(&self.way[0], true);
            self.next = self.way.get(1).map(|p| Place::new(p, true));
            self.hand = Some(Hand::new(moves, seed));
        }
        self
    }

    /// Other sound from the same loudspeaker, at the level it is given.
    pub fn with_band(mut self, band: &'a [f32]) -> Self {
        self.band = band;
        self
    }

    /// The microphone stays at its first place for so many steps, and walks after them.
    pub fn still_for(mut self, steps: usize) -> Self {
        self.still = steps;
        self
    }

    /// After `step` steps the microphone comes to `place` within 0.2 s, and stays.
    pub fn with_jump(mut self, step: usize, place: &[f32]) -> Self {
        self.jump = Some((step, Place::new(place, self.hand.is_some())));
        self
    }

    pub fn run(&mut self, source: &[f32], processor: &mut dyn Processor) -> Run {
        let steps = source.len() / HOP;
        let total = steps * HOP;
        let mut mic = vec![0.0f32; total];
        // The loudspeaker's signal starts `delay` samples into this buffer, so
        // that its delayed version is a plain slice.
        let mut speaker = vec![0.0f32; self.delay + total];
        let (mut near, mut far) = ([[0.0f32; HOP]; WAYS], [[0.0f32; HOP]; WAYS]);
        // The hand has its own part of the delay.
        let sooner = if self.hand.is_some() { WAITS } else { 0 };
        let mut pa = [0.0f32; HOP];
        let mut passed = 0;
        let (still, places) = (self.still, (self.way.len() - 1) as f32);
        let walked = |k: usize| k.saturating_sub(still) as f32 / (steps - still) as f32 * places;
        for k in 0..steps {
            let at = k * HOP;
            let heard = &speaker[at + sooner..at + sooner + HOP];
            self.here.push(heard, &mut near);
            if let Some(next) = &mut self.next {
                next.push(heard, &mut far);
                let t = walked(k);
                fade(&mut near, &far, t - passed as f32);
                // The place ahead becomes the present one; the sound that is
                // still on its way in the hall stays the same.
                let ahead = walked(k + 1);
                if ahead >= (passed + 1) as f32 && passed + 2 < self.way.len() {
                    passed += 1;
                    std::mem::swap(&mut self.here, next);
                    next.replace(&self.way[passed + 1]);
                }
            }
            if let Some((step, there)) = &mut self.jump {
                there.push(heard, &mut far);
                let t = ((k as f32 - *step as f32) / JUMP).clamp(0.0, 1.0);
                fade(&mut near, &far, t);
            }
            let mut back = near[0];
            if let Some(hand) = &mut self.hand {
                hand.hears(&near, &mut back);
            }
            let block = &mut mic[at..at + HOP];
            for ((m, s), n) in block.iter_mut().zip(&source[at..]).zip(&back) {
                *m = (s + n).clamp(-1.0, 1.0);
            }
            let out = &mut speaker[self.delay + at..self.delay + at + HOP];
            out.copy_from_slice(block);
            processor.hear_pa(&pa);
            processor.process(out);
            let band = self.band.get(at..at + HOP).unwrap_or(&[0.0; HOP]);
            for ((s, b), p) in out.iter_mut().zip(band).zip(&mut pa) {
                *p = *s + b / self.gain;
                *s = (*s * self.gain + b).tanh();
            }
        }
        speaker.drain(..self.delay);
        Run { mic, speaker }
    }
}

/// So much of the way from one place to the other.
fn fade(near: &mut [[f32; HOP]; WAYS], far: &[[f32; HOP]; WAYS], share: f32) {
    for (n, f) in near.as_flattened_mut().iter_mut().zip(far.as_flattened()) {
        *n += share * (f - *n);
    }
}

/// How far the returning sound must stand above the voice to count as ringing.
const RING_DB: f32 = 6.0;

/// True when the loop feeds itself: in the last two seconds some 200 ms carry
/// returning sound more than 6 dB above the level of the source.
pub fn rings(source: &[f32], mic: &[f32]) -> bool {
    let window = (0.2 * crate::RATE) as usize;
    let tail = (2.0 * crate::RATE) as usize;
    let limit = rms(source) * from_db(RING_DB);
    let from = mic.len().saturating_sub(tail);
    let back: Vec<f32> = mic[from..]
        .iter()
        .zip(&source[from..])
        .map(|(m, s)| m - s)
        .collect();
    back.chunks(window).any(|w| rms(w) > limit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        limit::critical_gain_db,
        testing::{noise, test_room},
    };

    /// Noise bursts, half a second on and half a second off, at -40 dBFS.
    fn bursts(seconds: usize, seed: u64) -> Vec<f32> {
        noise(seconds * 48_000, seed)
            .iter()
            .enumerate()
            .map(|(n, x)| if (n / 24_000) % 2 == 0 { x * 0.01 } else { 0.0 })
            .collect()
    }

    #[test]
    fn a_walk_can_begin_later() {
        let (room, source) = (test_room(3), bursts(4, 3));
        let mic = |moving, still| {
            let closed = ClosedLoop::new(
                &room,
                400,
                critical_gain_db(room.start(), 400) - 6.0,
                moving,
            );
            closed.still_for(still).run(&source, &mut Nothing).mic
        };
        let (stays, walks) = (mic(false, 0), mic(true, 1_500));
        let from = 1_500 * HOP;
        assert!(stays[..from] == walks[..from]);
        assert!(stays[from + 24_000..] != walks[from + 24_000..]);
    }

    #[test]
    fn loop_rings_one_db_above_the_limit_and_not_one_db_below() {
        for seed in 0..40 {
            let room = test_room(seed);
            let delay = 192 + 37 * seed as usize;
            let limit = critical_gain_db(room.start(), delay);
            let source = bursts(8, seed);
            let at = |gain| {
                let run = ClosedLoop::new(&room, delay, gain, false).run(&source, &mut Nothing);
                rings(&source, &run.mic)
            };
            assert!(
                at(limit + 1.0),
                "room {seed} is silent 1 dB above its limit {limit}"
            );
            assert!(
                !at(limit - 1.0),
                "room {seed} rings 1 dB below its limit {limit}"
            );
        }
    }

    #[test]
    fn without_gain_the_microphone_hears_only_the_source() {
        let source = bursts(1, 3);
        let run = ClosedLoop::new(&test_room(1), 480, -200.0, true).run(&source, &mut Nothing);
        assert!(
            run.mic
                .iter()
                .zip(&source)
                .all(|(m, s)| (m - s).abs() < 1e-6)
        );
    }

    #[test]
    fn the_band_comes_back_through_the_hall() {
        let room = Room {
            places: vec![std::iter::once(0.5).chain(vec![0.0; 63]).collect(); 2],
        };
        let (silence, band) = (vec![0.0; 6400], vec![0.01; 6400]);
        let run = ClosedLoop::new(&room, 64, -200.0, false)
            .with_band(&band)
            .run(&silence, &mut Nothing);
        assert!(run.mic[..64].iter().all(|m| *m == 0.0));
        assert!(run.mic[128..].iter().all(|m| (m - 0.005).abs() < 1e-5));
    }

    /// Turns down by half and keeps what it is told.
    #[derive(Default)]
    struct Listener {
        made: Vec<f32>,
        told: Vec<f32>,
    }
    impl Processor for Listener {
        fn process(&mut self, block: &mut [f32]) {
            block.iter_mut().for_each(|s| *s *= 0.5);
            self.made.extend_from_slice(block);
        }
        fn hear_pa(&mut self, pa: &[f32]) {
            self.told.extend_from_slice(pa);
        }
        fn reset(&mut self) {}
    }

    #[test]
    fn the_feed_is_all_that_the_loudspeaker_got_one_step_ago() {
        let (source, band) = (bursts(1, 7), noise(48_000, 8));
        let mut listener = Listener::default();
        ClosedLoop::new(&test_room(1), 480, -6.0, false)
            .with_band(&band)
            .run(&source, &mut listener);
        assert!(listener.told[..HOP].iter().all(|p| *p == 0.0));
        let gain = from_db(-6.0);
        let got = listener.made.iter().zip(&band).map(|(o, b)| o + b / gain);
        for (told, got) in listener.told[HOP..].iter().zip(got) {
            assert!((told - got).abs() < 1e-6, "{told} for {got}");
        }
    }

    /// The phase of a tone that comes back, in centimetres of its way, and its level, both every 10 ms.
    fn hears_of_a_tone(moves: Moves, hz: f32) -> Vec<(f32, f32)> {
        let mut place = vec![0.0; 300];
        place[200] = 0.5;
        let room = Room {
            places: vec![place; 2],
        };
        let turn =
            |n: usize| (std::f32::consts::TAU * (n as f32 * hz / 48_000.0).fract()).sin_cos();
        let tone: Vec<f32> = (0..20 * 48_000).map(|n| 0.01 * turn(n).0).collect();
        let mic = ClosedLoop::new(&room, 480, -200.0, false)
            .in_hand(moves, 5)
            .with_band(&tone)
            .run(&vec![0.0; tone.len()], &mut Nothing)
            .mic;
        let mut before = 0.0;
        (mic.chunks(480).enumerate().skip(10))
            .map(|(k, part)| {
                let (mut s, mut c) = (0.0, 0.0);
                for (n, m) in part.iter().enumerate() {
                    let (sin, cos) = turn(k * 480 + n);
                    (s, c) = (s + m * sin, c + m * cos);
                }
                let turns = c.atan2(s) / std::f32::consts::TAU;
                before = turns + (before - turns).round();
                (before * 34_300.0 / hz, s.hypot(c) / 240.0 / 0.005)
            })
            .collect()
    }

    fn hand(cm: f32) -> Moves {
        Moves {
            hand_cm: cm,
            walk_cm: 0.0,
        }
    }

    /// It comes farther away than any hand, slower than anybody runs, and is as loud there.
    #[test]
    fn a_body_moves_the_microphone_by_as_much_as_is_said() {
        for cm in [10.0, 30.0] {
            let walk = Moves {
                hand_cm: 0.0,
                walk_cm: cm,
            };
            let heard = hears_of_a_tone(walk, 1_000.0);
            let middle = heard.iter().map(|h| h.0).sum::<f32>() / heard.len() as f32;
            let away: Vec<f32> = heard.iter().map(|h| h.0 - middle).collect();
            assert!((0.5..1.5).contains(&(rms(&away) / cm)), "{away:?}");
            let fastest = (away.windows(2).map(|w| (w[1] - w[0]).abs() / 0.01)).fold(0.0, f32::max);
            assert!((0.5..5.0).contains(&(fastest / cm)), "{fastest} cm/s");
            assert!(heard.iter().all(|h| (h.1 - 1.0).abs() < 0.05));
        }
    }

    #[test]
    fn a_hand_moves_the_microphone_by_as_much_as_is_said() {
        let still = hears_of_a_tone(Moves::default(), 2_000.0);
        assert!(still.iter().all(|h| (h.0 - still[0].0).abs() < 0.01));
        for cm in [1.0, 3.0] {
            let heard = hears_of_a_tone(hand(cm), 2_000.0);
            let away: Vec<f32> = heard.iter().map(|h| h.0 - still[0].0).collect();
            let size = rms(&away);
            assert!((size / cm - 1.0).abs() < 0.35, "{size} for {cm} cm");
            let speeds = away.windows(2).map(|w| (w[1] - w[0]).abs() / 0.01);
            let mut speeds: Vec<f32> = speeds.collect();
            speeds.sort_by(f32::total_cmp);
            let middle = speeds[speeds.len() / 2];
            assert!((1.0..3.0).contains(&(middle / cm)), "{middle} cm/s");
        }
    }

    /// It is nearer or farther by nothing that counts: only the phase turns.
    #[test]
    fn a_hand_leaves_the_level_as_it_is() {
        for hz in [500.0, 4_000.0, 10_000.0] {
            for (_, level) in hears_of_a_tone(hand(1.0), hz) {
                assert!((level - 1.0).abs() < 0.05, "{level} at {hz} Hz");
            }
        }
    }

    #[test]
    fn a_hand_that_walks_passes_every_place_too() {
        let (room, source) = (test_room(3), bursts(4, 3));
        let gain = critical_gain_db(room.start(), 400) - 6.0;
        let mic = |cm| {
            ClosedLoop::new(&room, 400, gain, true)
                .in_hand(hand(cm), 1)
                .run(&source, &mut Nothing)
                .mic
        };
        let back = |cm| {
            let mic = mic(cm);
            let back: Vec<f32> = mic.iter().zip(&source).map(|(m, s)| m - s).collect();
            rms(&back[3 * 48_000..])
        };
        let (still, moves) = (back(0.0), back(0.1));
        assert!(
            (crate::db(moves / still)).abs() < 1.0,
            "{still} and {moves}"
        );
    }

    #[test]
    fn a_walk_passes_every_place_without_a_jump() {
        // Five places, each louder than the one before.
        let place = |size: f32| {
            let mut p = vec![0.0; 300];
            p[200] = size;
            p
        };
        let room = Room {
            places: (0..5).map(|k| place(k as f32)).collect(),
        };
        let source = vec![0.001; 48_000];
        let run = ClosedLoop::new(&room, 64, -40.0, true).run(&source, &mut Nothing);
        let back: Vec<f32> = run.mic.iter().map(|m| m - 0.001).collect();
        for quarter in 1..=4 {
            let want = quarter as f32 * 0.001 * 0.01;
            let got = back[quarter * 12_000 - 64];
            assert!(
                (got / want - 1.0).abs() < 0.05,
                "{quarter}: {got} for {want}"
            );
        }
        assert!(
            back.windows(2)
                .all(|w| (w[1] - w[0]).abs() < 2e-6 || w[0] == 0.0)
        );
    }

    #[test]
    fn a_jump_takes_a_moment_and_ends_at_the_other_place() {
        let place = |size: f32| -> Vec<f32> {
            let rest = vec![0.0; 63];
            std::iter::once(size).chain(rest).collect()
        };
        let room = Room {
            places: vec![place(1.0); 2],
        };
        let source = vec![0.001; 48_000];
        let run = ClosedLoop::new(&room, 64, -40.0, false)
            .with_jump(300, &place(5.0))
            .run(&source, &mut Nothing);
        let back = |step: usize| (run.mic[step * HOP + 32] - 0.001) / 0.00001;
        assert!((back(299) - 1.0).abs() < 0.03, "{}", back(299));
        assert!((back(375) - 3.0).abs() < 0.1, "{}", back(375));
        assert!((back(500) - 5.0).abs() < 0.3, "{}", back(500));
    }

    #[test]
    fn a_moving_microphone_ends_at_the_other_place() {
        // Place `a` hears nothing, place `b` everything.
        let room = Room {
            places: vec![
                vec![0.0; 64],
                std::iter::once(1.0).chain(vec![0.0; 63]).collect(),
            ],
        };
        let source = bursts(1, 5);
        let run = ClosedLoop::new(&room, 64, -6.0, true).run(&source, &mut Nothing);
        let back = |r: std::ops::Range<usize>| {
            let d: Vec<f32> = r.clone().map(|n| run.mic[n] - source[n]).collect();
            rms(&d) / rms(&source[r])
        };
        assert!(back(64..4800) < 0.06);
        assert!(back(19_200..24_000) > 0.15);
    }
}
