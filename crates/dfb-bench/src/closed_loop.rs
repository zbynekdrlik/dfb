//! The feedback loop itself.

use crate::{HOP, fir::PartitionedFir, from_db, rms, room::Room};

/// Anything that sits in the microphone channel. Works in place on blocks of
/// [`HOP`] samples.
pub trait Processor: Send {
    fn process(&mut self, block: &mut [f32]);
    fn reset(&mut self);
}

impl<P: Processor + ?Sized> Processor for Box<P> {
    fn process(&mut self, block: &mut [f32]) {
        (**self).process(block);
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
pub struct ClosedLoop {
    here: PartitionedFir,
    there: Option<PartitionedFir>,
    delay: usize,
    gain: f32,
}

impl ClosedLoop {
    /// `delay` is everything outside the processing and the room: converters,
    /// Dante, Live's buffers. With `moving` the microphone goes from place `a`
    /// to place `b` during the run.
    pub fn new(room: &Room, delay: usize, gain_db: f32, moving: bool) -> Self {
        assert!(delay >= HOP, "a loop shorter than one step");
        Self {
            here: PartitionedFir::new(&room.a, HOP),
            there: moving.then(|| PartitionedFir::new(&room.b, HOP)),
            delay,
            gain: from_db(gain_db),
        }
    }

    pub fn run(&mut self, source: &[f32], processor: &mut dyn Processor) -> Run {
        let steps = source.len() / HOP;
        let total = steps * HOP;
        let mut mic = vec![0.0f32; total];
        // The loudspeaker's signal starts `delay` samples into this buffer, so
        // that its delayed version is a plain slice.
        let mut speaker = vec![0.0f32; self.delay + total];
        let (mut near, mut far) = ([0.0f32; HOP], [0.0f32; HOP]);
        for k in 0..steps {
            let at = k * HOP;
            let heard = &speaker[at..at + HOP];
            self.here.push(heard, &mut near);
            if let Some(there) = &mut self.there {
                there.push(heard, &mut far);
                let t = k as f32 / steps as f32;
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
            processor.process(out);
            for s in out {
                *s = (*s * self.gain).tanh();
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
    fn loop_rings_one_db_above_the_limit_and_not_one_db_below() {
        for seed in 0..40 {
            let room = test_room(seed);
            let delay = 192 + 37 * seed as usize;
            let limit = critical_gain_db(&room.a, delay);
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
    fn a_moving_microphone_ends_at_the_other_place() {
        // Place `a` hears nothing, place `b` everything.
        let room = Room {
            a: vec![0.0; 64],
            b: std::iter::once(1.0).chain(vec![0.0; 63]).collect(),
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
