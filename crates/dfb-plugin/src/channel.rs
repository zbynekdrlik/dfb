//! One microphone from the host's blocks to what goes out, without knowing a plug-in framework.

use crate::{steps::Steps, watch::Watch};
use dfb_core::{Canceller, Fault, Network};
use std::{sync::Arc, time::Instant};

/// The rate the network was trained at. At twice that rate its window and its step have twice the samples.
const RATE: u32 = 48_000;

/// The factor for so many decibels less.
pub fn lower(db: f32) -> f32 {
    10f32.powf(-db / 20.0)
}

fn energy(sound: &[f32]) -> f32 {
    sound.iter().map(|s| s * s).sum()
}

pub struct Channel {
    steps: Steps,
    canceller: Canceller<Network>,
    watch: Arc<Watch>,
}

impl Channel {
    pub fn new(rate: f32, net: Network, watch: Arc<Watch>) -> Result<Self, String> {
        let times = match rate as u32 {
            RATE => 1,
            r if r == 2 * RATE => 2,
            _ => return Err(format!("it works at 48 and 96 kHz, not at {rate} Hz")),
        };
        let (window, hop) = net.window();
        let mut canceller = Canceller::new(times * window, times * hop, net);
        canceller.cut_howls(true);
        Ok(Self {
            steps: Steps::new(times * hop),
            canceller,
            watch,
        })
    }

    /// Samples from the way in to the way out.
    pub fn delay(&self) -> usize {
        self.steps.step() + self.steps.delay()
    }

    /// `amount` from 0 to 1. Switched off, the microphone goes out `drop_db` lower: at full level it could
    /// howl, because the gain was raised with the network on.
    pub fn set(&mut self, amount: f32, off: bool, drop_db: f32) {
        self.canceller.fallback(lower(drop_db));
        if off {
            self.canceller.blend(0.0, lower(drop_db));
        } else {
            self.canceller.blend(amount, 1.0);
        }
    }

    pub fn run(&mut self, sound: &mut [f32]) {
        self.watch.block(sound.len());
        if let Some(meanwhile) = self.steps.next(sound.len()) {
            self.canceller.late(meanwhile);
        }
        let (canceller, watch) = (&mut self.canceller, &self.watch);
        self.steps.run(sound, |step| {
            let start = Instant::now();
            let mic = energy(step);
            if canceller.process_hop(step) != Fault::None {
                watch.fault();
            }
            watch.levels(mic, energy(canceller.back()), energy(step));
            if let Some(hz) = canceller.caught() {
                watch.howl(hz);
            }
            watch.step(start.elapsed());
        });
    }

    /// After a break in the sound. The host makes one whenever it starts, and the hall is still the same.
    pub fn reset(&mut self) {
        self.steps.reset();
        self.canceller.pause();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WEIGHTS: &[u8] = include_bytes!("../../../models/voice.dfnn");

    fn channel(rate: f32) -> (Channel, Arc<Watch>) {
        let watch = Arc::new(Watch::default());
        let net = Network::load(WEIGHTS).unwrap();
        (Channel::new(rate, net, watch.clone()).unwrap(), watch)
    }

    /// A tone with overtones that gets louder and quieter.
    fn sound(rate: f32, seconds: f32) -> Vec<f32> {
        (0..(rate * seconds) as usize)
            .map(|n| {
                let t = std::f32::consts::TAU * n as f32 / rate;
                let tones: f32 = (1..9)
                    .map(|k| (180.0 * t * k as f32).sin() / k as f32)
                    .sum();
                0.05 * tones * (3.0 * t).sin().max(0.0)
            })
            .collect()
    }

    /// Blocks of whole steps, and those that are none, which come out one step later.
    #[test]
    fn any_blocks_give_the_same_sound() {
        for (rate, hop) in [(48_000.0, 64), (96_000.0, 128)] {
            let sound = sound(rate, 1.0);
            let run = |size: usize| {
                let (mut channel, _) = channel(rate);
                let mut out = sound.clone();
                for block in out.chunks_mut(size) {
                    channel.run(block);
                }
                (out, channel.delay())
            };
            let same = |sizes: [usize; 2], delay: usize| {
                let [one, other] = sizes.map(run);
                assert_eq!((one.1, other.1), (delay, delay), "{sizes:?}");
                assert!(one.0 == other.0, "{rate} Hz, {sizes:?}");
            };
            same([hop, 4 * hop], hop);
            same([100, 37], 2 * hop);
        }
    }

    /// What the canceller has to be told of the host: that everything goes out later from an odd block on, and
    /// that a new start is a break, no other hall.
    #[test]
    fn the_canceller_knows_of_an_odd_block_and_of_a_break() {
        const HOP: usize = 64;
        let sound = sound(48_000.0, 3.0);
        let (one, two) = (1_000 * HOP, 1_500 * HOP);
        let (mut channel, _) = channel(48_000.0);
        let mut out = sound.clone();
        channel.run(&mut out[..one]);
        channel.run(&mut out[one..one + 48]);
        channel.run(&mut out[one + 48..two]);
        channel.reset();
        channel.run(&mut out[two..]);

        let mut canceller = Canceller::load(WEIGHTS).unwrap();
        canceller.cut_howls(true);
        let mut wanted = sound;
        for k in 0..wanted.len() / HOP {
            let at = k * HOP;
            if at == one {
                let last = &wanted[one - HOP / 2..one];
                let meanwhile: Vec<f32> = last.iter().rev().chain(last).copied().collect();
                canceller.late(&meanwhile);
            }
            if at == two {
                canceller.pause();
            }
            canceller.process_hop(&mut wanted[at..at + HOP]);
        }
        assert!(out[..one] == wanted[..one], "before the odd block");
        assert!(out[one + HOP..two] == wanted[one..two - HOP], "after it");
        assert!(out[two..] == wanted[two..], "after the break");
    }

    #[test]
    fn switched_off_it_passes_the_microphone_lower() {
        let (mut channel, _) = channel(96_000.0);
        channel.set(1.0, true, 12.0);
        let sound = sound(96_000.0, 1.0);
        let mut out = sound.clone();
        for block in out.chunks_mut(256) {
            channel.run(block);
        }
        let drop = 10f32.powf(-12.0 / 20.0);
        for (o, m) in out[9_600..].iter().zip(&sound[9_600 - 128..]) {
            assert!((o - drop * m).abs() < 1e-6);
        }
    }

    #[test]
    fn everything_is_counted() {
        let (mut channel, watch) = channel(48_000.0);
        channel.run(&mut [0.0; 128]);
        channel.run(&mut []);
        channel.run(&mut [f32::NAN; 64]);
        let r = watch.read();
        assert_eq!((r.steps, r.faults), (3, 1));
        assert_eq!(r.sizes, [(0, 1), (64, 1), (128, 1)]);
        assert!(r.longest_ms > 0.0);
    }

    /// Switched off it goes out 12 dB lower, and nothing comes back from nowhere.
    #[test]
    fn the_levels_are_counted() {
        let (mut channel, watch) = channel(96_000.0);
        channel.set(1.0, true, 12.0);
        for block in sound(96_000.0, 2.0).chunks_mut(256) {
            channel.run(block);
        }
        let r = watch.read();
        assert!((r.out_db.unwrap() + 12.0).abs() < 0.1, "{r}");
        assert!(r.back_db.unwrap() < -10.0, "{r}");
    }

    #[test]
    fn a_rate_it_does_not_know_is_refused() {
        for rate in [44_100.0, 88_200.0, 192_000.0] {
            let net = Network::load(WEIGHTS).unwrap();
            assert!(Channel::new(rate, net, Arc::default()).is_err());
        }
    }
}
