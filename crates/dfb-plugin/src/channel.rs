//! One microphone from the host's blocks to what goes out, without knowing a plug-in framework.

use crate::{beside::Beside, steps::Steps, watch::Watch};
use dfb_core::{Canceller, Fault, Network, Search};
use std::{
    io,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
    time::Instant,
};

/// The rate the network was trained at. At twice that rate its window and its step have twice the samples.
const RATE: u32 = 48_000;

/// The factor for so many decibels less.
pub fn lower(db: f32) -> f32 {
    10f32.powf(-db / 20.0)
}

fn energy(sound: &[f32]) -> f32 {
    sound.iter().map(|s| s * s).sum()
}

/// The PA is there after so many steps (0.1 s) louder than this, -80 dBFS: neither the noise of a converter nor the
/// click of a wrong route may take the place of the own output for good. In our hall speech had -60 dBFS there, and
/// music beside it is quieter.
const IS_THERE: u32 = 75;
pub(crate) const SOUND: f32 = 1e-8;

/// The hall answers louder than this only near a loudspeaker, as long as it does not ring elsewhere too.
const TOO_LOUD_DB: f32 = -3.0;

/// A microphone is muted and opened within so many milliseconds. At once it would click.
const OPENS_MS: f32 = 10.0;

/// How many there were before this one, for those in one host sleep in turns.
static BEFORE: AtomicUsize = AtomicUsize::new(0);
/// So many steps lie between the turns of two that follow each other, as far apart as it goes for any number of them.
const APART: usize = 159;

pub struct Channel {
    steps: Steps,
    canceller: Canceller<Network>,
    /// Steps in which the PA was heard, up to [`IS_THERE`]. From then on a PA that is silent sends nothing back.
    pa: u32,
    /// Whether nobody is to hear this microphone, and how far it is open just now, 0 to 1.
    muted: bool,
    open: f32,
    /// Samples in a millisecond.
    ms: f32,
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
        // Most microphones on a stage are silent most of the time.
        canceller.may_sleep(true);
        canceller.turns_over_at(BEFORE.fetch_add(1, Relaxed).wrapping_mul(APART));
        Ok(Self {
            steps: Steps::new(times * hop),
            canceller,
            pa: 0,
            muted: false,
            open: 1.0,
            ms: rate / 1000.0,
            watch,
        })
    }

    /// Starts the slow search for the way through the hall, in a thread of its own.
    pub fn beside(&mut self) -> io::Result<Beside> {
        Beside::start(self.search(), self.watch.clone())
    }

    /// The slow search, for whoever calls it by himself.
    pub fn search(&mut self) -> Search {
        self.canceller.search()
    }

    /// Samples from the way in to the way out.
    pub fn delay(&self) -> usize {
        self.steps.step() + self.steps.delay()
    }

    /// `amount` from 0 to 1. Switched off, the microphone goes out `drop_db` lower: at full level it could
    /// howl, because the gain was raised with the network on.
    pub fn set(&mut self, amount: f32, off: bool, drop_db: f32) {
        self.watch.off(off || amount <= 0.0);
        self.canceller.fallback(lower(drop_db));
        if off {
            self.canceller.blend(0.0, lower(drop_db));
        } else {
            self.canceller.blend(amount, 1.0);
        }
    }

    /// What comes back sooner than this does not come from the PA but from the stage, and stays.
    pub fn heard_after(&mut self, ms: f32) {
        self.canceller.heard_after((ms * self.ms) as usize);
    }

    /// Whether everything is turned down in front of a loudspeaker, by what the hall answers louder there than any
    /// processing can hold.
    pub fn quieter_there(&mut self, on: bool) {
        self.canceller.ride(on.then_some(TOO_LOUD_DB));
    }

    /// A microphone that is muted behind the module still hears the hall, and it would be worked on for nobody. Muted here
    /// as well it is silent, and the module falls asleep.
    pub fn mute(&mut self, on: bool) {
        self.watch.muted(on);
        self.muted = on;
    }

    /// `pa` is all that the loudspeakers play, as long as `sound`, and zeros where nobody hands it over. Once it was
    /// heard for a tenth of a second it takes the place of what goes out here, for good: between services the PA is
    /// muted, and nothing that was learned of the hall may be lost by that.
    pub fn run(&mut self, sound: &mut [f32], pa: &[f32]) {
        self.watch.block(sound.len());
        if let Some(meanwhile) = self.steps.next(sound.len()) {
            self.canceller.late(meanwhile);
        }
        let (canceller, watch, heard, open, ms) = (
            &mut self.canceller,
            &self.watch,
            &mut self.pa,
            &mut self.open,
            self.ms,
        );
        let wanted = f32::from(u8::from(!self.muted));
        self.steps.run(sound, pa, |step, pa| {
            let start = Instant::now();
            if *open == 0.0 && wanted == 0.0 {
                // Whatever comes: nothing times no number is none.
                step.fill(0.0);
            } else if *open != 1.0 || wanted != 1.0 {
                for s in step.iter_mut() {
                    let most = 1.0 / (OPENS_MS * ms);
                    *open += (wanted - *open).clamp(-most, most);
                    *s *= *open;
                }
            }
            let mic = energy(step);
            let played = energy(pa);
            if *heard < IS_THERE && played > SOUND * pa.len() as f32 {
                *heard += 1;
            }
            let there = *heard == IS_THERE;
            if canceller.process_hop_with(step, there.then_some(pa)) != Fault::None {
                watch.fault();
            }
            watch.levels(mic, energy(canceller.back()), energy(step));
            watch.followed(canceller.follows_search(), canceller.believes_hall());
            watch.down(canceller.down_db());
            watch.louder(canceller.nearer_db());
            if there {
                watch.pa(played, canceller.first_heard().map(|n| n as f32 / ms));
            }
            if canceller.asleep() {
                watch.slept();
            }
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
    use crate::watch::Report;
    use std::collections::VecDeque;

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

    /// Nobody hands over what the PA plays.
    fn alone(channel: &mut Channel, block: &mut [f32]) {
        channel.run(block, &vec![0.0; block.len()]);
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
                    alone(&mut channel, block);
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

    /// A channel that is muted behind the module costs as little as a silent one, and is there at once when it is not.
    #[test]
    fn muted_it_sleeps_and_nothing_goes_out() {
        const RATE: f32 = 48_000.0;
        let (mut channel, watch) = channel(RATE);
        let sound = sound(RATE, 4.0);
        let slept = |channel: &mut Channel, sound: &[f32]| {
            let mut out = sound.to_vec();
            for block in out.chunks_mut(128) {
                alone(channel, block);
            }
            let report = watch.read();
            assert_eq!(report.steps as usize, sound.len() / 64);
            (report.slept.unwrap_or(0.0), energy(&out))
        };
        assert_eq!(slept(&mut channel, &sound[..64 * 256]).0, 0.0);
        channel.mute(true);
        // Until the last word is out and for 2 s after it, then no more but for one step in 256.
        slept(&mut channel, &sound[..64 * 1_600]);
        let (share, out) = slept(&mut channel, &sound);
        assert!(share > 0.99 && out == 0.0, "{share} and {out}");
        assert!(watch.read().to_string().contains("; muted"));
        channel.mute(false);
        // In the middle of a word.
        let (share, out) = slept(&mut channel, &sound[64 * 256..64 * 512]);
        assert!(share == 0.0 && out > 0.01, "{share} and {out}");
    }

    /// Four modules stand in a set and two are switched on: only those may cost anything, whoever speaks into the others.
    #[test]
    fn switched_off_it_rests_whoever_speaks() {
        const RATE: f32 = 48_000.0;
        let sound = sound(RATE, 3.0);
        for (what, amount, off) in [("amount 0", 0.0, false), ("bypass", 1.0, true)] {
            let (mut channel, watch) = channel(RATE);
            let share = |channel: &mut Channel| {
                for block in sound.clone().chunks_mut(128) {
                    alone(channel, block);
                }
                let report = watch.read();
                (report.slept.unwrap_or(0.0), report.to_string())
            };
            channel.set(amount, off, 12.0);
            let (rested, log) = share(&mut channel);
            assert!(rested > 0.99, "{what}: {rested}");
            assert!(
                log.contains("; off, asleep 100 %") || log.contains(", off, asleep 100 %"),
                "{log}"
            );
            channel.set(1.0, false, 12.0);
            let (rested, log) = share(&mut channel);
            assert!(rested == 0.0 && !log.contains("off"), "{what}: {log}");
        }
    }

    /// The mixer mutes and opens in the middle of a word, and the channel behind the module may be open at that moment.
    #[test]
    fn muting_and_opening_make_no_click() {
        let (mut channel, _) = channel(48_000.0);
        // Nothing of it is taken away, so that only the muting changes it.
        channel.set(0.0, false, 0.0);
        let tone = |n: usize| 0.1 * (std::f32::consts::TAU * 200.0 * n as f32 / 48_000.0).cos();
        let mut out = Vec::new();
        for k in 0..2_000 {
            channel.mute((500..1_000).contains(&k));
            let mut block: [f32; 64] = std::array::from_fn(|n| tone(k * 64 + n));
            alone(&mut channel, &mut block);
            out.extend(block);
        }
        let steepest = |steps: std::ops::Range<usize>| {
            let pairs = out[steps.start * 64..steps.end * 64].windows(2);
            pairs.map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max)
        };
        let usual = steepest(200..490);
        for (what, steps) in [("muting", 490..520), ("opening", 990..1_020)] {
            let most = steepest(steps);
            assert!(most < 1.5 * usual, "{what}: {most}, usually {usual}");
        }
        assert!(out[520 * 64..1_000 * 64].iter().all(|s| *s == 0.0));
        assert!(steepest(1_020..2_000) > 0.9 * usual);
    }

    /// A dozen microphones are muted by one scene. Each works a whole step now and then while it sleeps, and if all did that
    /// in the same one the host would come too late.
    #[test]
    fn those_that_sleep_beside_each_other_take_turns() {
        let mut all: Vec<Channel> = (0..12).map(|_| channel(48_000.0).0).collect();
        let (mut most, mut whole) = (0, 0);
        for k in 0..2_600 {
            let mut awake = 0;
            for channel in &mut all {
                alone(channel, &mut [0.0; 64]);
                awake += usize::from(!channel.canceller.asleep());
            }
            if k >= 1_600 {
                most = awake.max(most);
                whole += awake;
            }
        }
        assert!(whole >= 12 * 3, "{whole} whole steps of all");
        assert_eq!(most, 1, "so many in one step");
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
        alone(&mut channel, &mut out[..one]);
        alone(&mut channel, &mut out[one..one + 48]);
        alone(&mut channel, &mut out[one + 48..two]);
        channel.reset();
        alone(&mut channel, &mut out[two..]);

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
            alone(&mut channel, block);
        }
        let drop = 10f32.powf(-12.0 / 20.0);
        for (o, m) in out[9_600..].iter().zip(&sound[9_600 - 128..]) {
            assert!((o - drop * m).abs() < 1e-6);
        }
    }

    #[test]
    fn everything_is_counted() {
        let (mut channel, watch) = channel(48_000.0);
        alone(&mut channel, &mut [0.0; 128]);
        alone(&mut channel, &mut []);
        alone(&mut channel, &mut [f32::NAN; 64]);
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
            alone(&mut channel, block);
        }
        let r = watch.read();
        assert!((r.out_db.unwrap() + 12.0).abs() < 0.1, "{r}");
        // It rests then, and expects nothing at all.
        assert!(r.back_db.is_none_or(|db| db < -10.0), "{r}");
    }

    /// A loop with music in it: everything the PA plays is heard again 20 ms later, and the host hands it over one
    /// block late, as Live does.
    fn in_the_hall(rate: f32, size: usize, feed: bool, after: f32) -> Report {
        let (mut channel, watch) = channel(rate);
        channel.heard_after(after);
        let voice = sound(rate, 6.0);
        let mut s = 1u32;
        let mut music = 0.0f32;
        let mut air = VecDeque::from(vec![0.0f32; (0.02 * rate) as usize]);
        let mut played = vec![0.0; size];
        for (k, v) in voice.chunks_exact(size).enumerate() {
            if k * size > 4 * rate as usize {
                break;
            }
            let mut block: Vec<f32> = v
                .iter()
                .map(|v| v + 0.5 * air.pop_front().unwrap())
                .collect();
            channel.run(
                &mut block,
                &if feed {
                    played.clone()
                } else {
                    vec![0.0; size]
                },
            );
            for (p, b) in played.iter_mut().zip(&block) {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                music = 0.8 * music + 0.01 * ((s >> 8) as f32 / (1 << 23) as f32 - 1.0);
                *p = b + music;
            }
            air.extend(&played);
        }
        watch.read()
    }

    /// The feed reaches the canceller at both rates and in blocks of any size, and the log says when the PA is heard:
    /// after 20 ms, less what a block is longer than a step, because the feed is late by that.
    #[test]
    fn it_learns_the_hall_from_what_the_pa_plays() {
        for (rate, size) in [(96_000.0, 128), (48_000.0, 64), (48_000.0, 100)] {
            let told = in_the_hall(rate, size, true, 10.0);
            let ms = 20.0 - (1000.0 * size as f32 - 1000.0 * rate / 750.0) / rate;
            assert!((told.first_ms.unwrap() - ms).abs() < 0.2, "{ms}, {told}");
            assert!(told.to_string().contains(" dB, PA heard after "), "{told}");
            let alone = in_the_hall(rate, size, false, 10.0);
            assert_eq!((alone.pa_db, alone.first_ms), (None, None), "{alone}");
        }
    }

    /// Between services the PA is muted. What was learned of the hall stays.
    #[test]
    fn a_silent_pa_is_no_missing_one() {
        let (mut channel, watch) = channel(48_000.0);
        let sound = sound(48_000.0, 2.0);
        let (loud, silent) = (vec![0.01; 64], vec![0.0; 64]);
        for block in sound.as_chunks::<64>().0.iter().take(80) {
            channel.run(&mut block.clone(), &loud);
        }
        // What it plays may still be on its way.
        for block in sound.as_chunks::<64>().0.iter().take(400) {
            channel.run(&mut block.clone(), &silent);
        }
        watch.read();
        for block in sound.as_chunks::<64>().0 {
            channel.run(&mut block.clone(), &silent);
        }
        let r = watch.read();
        // The own output is there, and it is not taken for the PA's sound.
        assert_eq!(r.back_db, None, "{r}");
        assert!(r.pa_db.is_none() && r.out_db.is_some(), "{r}");
        assert!(r.to_string().contains("PA silent"), "{r}");
    }

    /// Music 10 dB below a quiet voice. Not taken for the PA it would teach the canceller a wrong hall.
    #[test]
    fn quiet_music_is_the_pa() {
        let (mut channel, watch) = channel(48_000.0);
        let quiet = lower(72.0);
        let music = std::array::from_fn::<f32, 64, _>(|n| if n % 8 < 4 { quiet } else { -quiet });
        for block in sound(48_000.0, 0.3).as_chunks::<64>().0 {
            channel.run(&mut block.clone(), &music);
        }
        let r = watch.read();
        assert!(r.pa_db.is_some(), "{r}");
    }

    /// Neither the noise of a converter nor a click is the PA. Taken for it, they would end the canceller for good.
    #[test]
    fn noise_and_clicks_are_no_pa() {
        let sound = sound(48_000.0, 2.0);
        for (what, loud) in [("nothing", 0.0), ("dither", 1e-6), ("a click", 0.5)] {
            let (mut channel, watch) = channel(48_000.0);
            let mut all = Vec::new();
            for (k, block) in sound.as_chunks::<64>().0.iter().enumerate() {
                let mut block = *block;
                let on = loud < 0.01 || k == 100;
                let pa = std::array::from_fn::<f32, 64, _>(|n| match n % 2 {
                    _ if !on => 0.0,
                    0 => loud,
                    _ => -loud,
                });
                channel.run(&mut block, &pa);
                all.extend(block);
            }
            let r = watch.read();
            assert!(!r.to_string().contains("PA"), "{what}: {r}");
        }
    }

    /// The setting is in milliseconds, at both rates: what comes back sooner than it says is not expected.
    #[test]
    fn what_comes_sooner_than_the_setting_is_not_learned() {
        for (rate, size) in [(48_000.0, 64), (96_000.0, 128)] {
            // The hall answers after 20 ms.
            let first = |after: f32| in_the_hall(rate, size, true, after).first_ms;
            assert!(first(15.0).is_some_and(|ms| (19.0..21.0).contains(&ms)));
            assert!(first(30.0).is_none_or(|ms| ms > 30.0), "{:?}", first(30.0));
        }
    }

    #[test]
    fn a_rate_it_does_not_know_is_refused() {
        for rate in [44_100.0, 88_200.0, 192_000.0] {
            let net = Network::load(WEIGHTS).unwrap();
            assert!(Channel::new(rate, net, Arc::default()).is_err());
        }
    }
}
