//! The feedback loop itself.

use crate::{HOP, fir::PartitionedFir, from_db, rms, room::Room};

/// Anything that sits in the microphone channel. Works in place on blocks of
/// [`HOP`] samples.
pub trait Processor: Send {
    fn process(&mut self, block: &mut [f32]);
    /// `back` is the return a canceller expects in this step. Whoever has no
    /// opinion on it takes all of it away.
    fn process_with(&mut self, block: &mut [f32], back: &[f32]) {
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
    fn process_with(&mut self, block: &mut [f32], back: &[f32]) {
        (**self).process_with(block, back);
    }
    fn with_feed(&mut self, after: usize) -> bool {
        (**self).with_feed(after)
    }
    fn hear_pa(&mut self, pa: &[f32]) {
        (**self).hear_pa(pa);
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
    here: PartitionedFir,
    next: Option<PartitionedFir>,
    /// Steps before the microphone walks off.
    still: usize,
    delay: usize,
    gain: f32,
    /// What the loudspeaker plays besides this microphone.
    band: &'a [f32],
    /// After which step the microphone jumps, and where to.
    jump: Option<(usize, PartitionedFir)>,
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
            here: PartitionedFir::new(&way[0], HOP),
            next: way.get(1).map(|p| PartitionedFir::new(p, HOP)),
            way,
            still: 0,
            delay,
            gain: from_db(gain_db),
            band: &[],
            jump: None,
        }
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
        self.jump = Some((step, PartitionedFir::new(place, HOP)));
        self
    }

    pub fn run(&mut self, source: &[f32], processor: &mut dyn Processor) -> Run {
        let steps = source.len() / HOP;
        let total = steps * HOP;
        let mut mic = vec![0.0f32; total];
        // The loudspeaker's signal starts `delay` samples into this buffer, so
        // that its delayed version is a plain slice.
        let mut speaker = vec![0.0f32; self.delay + total];
        let (mut near, mut far) = ([0.0f32; HOP], [0.0f32; HOP]);
        let mut pa = [0.0f32; HOP];
        let mut passed = 0;
        let (still, places) = (self.still, (self.way.len() - 1) as f32);
        let walked = |k: usize| k.saturating_sub(still) as f32 / (steps - still) as f32 * places;
        for k in 0..steps {
            let at = k * HOP;
            let heard = &speaker[at..at + HOP];
            self.here.push(heard, &mut near);
            if let Some(next) = &mut self.next {
                next.push(heard, &mut far);
                let t = walked(k);
                for (n, f) in near.iter_mut().zip(&far) {
                    *n += (t - passed as f32) * (f - *n);
                }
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
                for (n, f) in near.iter_mut().zip(&far) {
                    *n += t * (f - *n);
                }
            }
            let block = &mut mic[at..at + HOP];
            for ((m, s), n) in block.iter_mut().zip(&source[at..]).zip(&near) {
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
