//! Ends a howl that the network takes for a held note.
//!
//! From the microphone alone the two look the same: one steady tone. So the tone is taken out of what goes
//! to the PA for a moment. A howl lives from that and falls at the microphone too; a note that somebody
//! holds does not, and is given back at once.

use realfft::{RealFftPlanner, RealToComplex, num_complex::Complex32};
use std::sync::Arc;

/// A look at the last 64 steps, 85 ms, every 16 steps.
const SIZE: usize = 64;
const EVERY: usize = 16;
/// Cuts at once, and places in the spectrum that are remembered.
const CUTS: usize = 12;
const PLACES: usize = 32;
/// How far a tone stands above its neighbours, how far below the loudest one it may be, and how far its
/// double is below it, dB: a voice has strong overtones, a howl has none.
const STANDS_OUT: f32 = 15.0;
const NEAR_LOUDEST: f32 = 10.0;
const NO_DOUBLE: f32 = 25.0;
/// Looks in a row until a tone is tested, 0.3 s. A sung note seldom stands still for so long.
const PATIENCE: u32 = 14;
/// Looks until the verdict. All that is looked at then is from after the cut.
const VERDICT: u32 = 8;
/// How far a howl has fallen at the microphone by then, dB. When it has fallen a little, as in a long
/// reverberation, the test goes on for as long again.
const FALLS: f32 = 4.0;
const A_LITTLE: f32 = 1.5;
/// Looks for which a note is left alone after its first and after every later test, 2 s and 10 s, unless it
/// gets this much louder, dB.
const REST: [u32; 2] = [94, 470];
const LOUDER: f32 = 6.0;
/// Steps of 1.33 ms in a second.
const STEPS: f32 = 750.0;
/// Looks for which a howl stays cut, 1 s, twice as long each time it comes back, up to 8 s.
const CUT: u32 = 47;
/// Looks after which a place is forgotten, 10 s.
const FORGET: u32 = 470;

/// A narrow cut, a thirtieth of its frequency wide.
struct Cut {
    bin: usize,
    /// Level of the tone at the microphone before the cut.
    before: f32,
    age: u32,
    /// Looks until it goes, once it is sure that it cuts a howl.
    left: Option<u32>,
    /// b0 (b2 is the same), b1 (a1 is the same), a2
    c: [f32; 3],
    z: [f32; 2],
}

impl Cut {
    /// `turn`: the angle of the tone per sample.
    fn new(bin: usize, turn: f32, before: f32) -> Self {
        let alpha = turn.sin() / (2.0 * 30.0);
        let a0 = 1.0 + alpha;
        Self {
            bin,
            before,
            age: 0,
            left: None,
            c: [1.0 / a0, -2.0 * turn.cos() / a0, (1.0 - alpha) / a0],
            z: [0.0; 2],
        }
    }

    fn process(&mut self, block: &mut [f32]) {
        let [b, middle, a] = self.c;
        for s in block {
            let y = b * *s + self.z[0];
            self.z[0] = middle * (*s - y) + self.z[1];
            self.z[1] = b * *s - a * y;
            *s = y;
        }
    }
}

/// What the tests have said about one place in the spectrum.
struct Place {
    bin: usize,
    level: f32,
    notes: usize,
    howls: u32,
    /// Looks until the next test may be, and until all this is forgotten.
    rest: u32,
    left: u32,
}

/// A tone that may be a howl: its place, the looks it has stood there, its level at the last one.
#[derive(Clone, Copy)]
struct Suspect(usize, u32, f32);

/// Levels of the last sound over the frequencies, dB.
struct Ear {
    past: Vec<f32>,
    fft: Arc<dyn RealToComplex<f32>>,
    window: Vec<f32>,
    time: Vec<f32>,
    spectrum: Vec<Complex32>,
    scratch: Vec<Complex32>,
    level: Vec<f32>,
}

impl Ear {
    fn new(size: usize) -> Self {
        let fft = RealFftPlanner::new().plan_fft_forward(size);
        let turn = std::f32::consts::TAU / size as f32;
        Self {
            past: vec![0.0; size],
            window: (0..size)
                .map(|n| 0.5 - 0.5 * (turn * n as f32).cos())
                .collect(),
            time: vec![0.0; size],
            spectrum: fft.make_output_vec(),
            scratch: fft.make_scratch_vec(),
            level: vec![0.0; size / 2 + 1],
            fft,
        }
    }

    fn hear(&mut self, block: &[f32]) {
        self.past.copy_within(block.len().., 0);
        let at = self.past.len() - block.len();
        self.past[at..].copy_from_slice(block);
    }

    fn look(&mut self) {
        for ((t, x), w) in self.time.iter_mut().zip(&self.past).zip(&self.window) {
            *t = x * w;
        }
        self.fft
            .process_with_scratch(&mut self.time, &mut self.spectrum, &mut self.scratch)
            .expect("buffer sizes come from the plan");
        for (l, c) in self.level.iter_mut().zip(&self.spectrum) {
            *l = 10.0 * (c.norm_sqr() + 1e-20).log10();
        }
    }

    /// The loudest level within two bins.
    fn near(&self, k: usize) -> f32 {
        let near = k.saturating_sub(2)..(k + 3).min(self.level.len());
        self.level[near].iter().copied().fold(f32::MIN, f32::max)
    }

    /// Whether one tone without overtones stands at `k`. `loudest`: the loudest level of all.
    fn alone(&self, k: usize, loudest: f32) -> bool {
        let l = &self.level;
        let floor = 10.0 * (self.past.len() as f32 * 1e-5).log10();
        l[k] >= l[k - 1]
            && l[k] > l[k + 1]
            && l[k] > floor.max(loudest - NEAR_LOUDEST)
            && l[k] > STANDS_OUT + (4..=12).map(|d| l[k - d] + l[k + d]).sum::<f32>() / 18.0
            && (2 * k + 2 >= l.len()
                || l[2 * k - 2..=2 * k + 2]
                    .iter()
                    .all(|h| *h < l[k] - NO_DOUBLE))
    }

    /// The angle per sample of the tone at `k`, which is seldom in the middle of a bin.
    fn turn(&self, k: usize) -> f32 {
        let (l, m, r) = (self.level[k - 1], self.level[k], self.level[k + 1]);
        let beside = 0.5 * (l - r) / (l - 2.0 * m + r);
        std::f32::consts::TAU * (k as f32 + beside) / self.past.len() as f32
    }
}

/// Goes between the network and the canceller's learning: what is cut here counts as taken away, so the
/// canceller learns the real return and the cut is soon needed no more.
pub struct HowlFilter {
    mic: Ear,
    out: Ear,
    /// Steps since the last look.
    fresh: usize,
    cuts: Vec<Cut>,
    places: Vec<Place>,
    suspects: Vec<Suspect>,
    old: Vec<Suspect>,
    /// Place of the howl that the last step was sure of.
    caught: Option<usize>,
}

impl HowlFilter {
    /// `hop`: samples per step of 1.33 ms.
    pub fn new(hop: usize) -> Self {
        Self {
            mic: Ear::new(SIZE * hop),
            out: Ear::new(SIZE * hop),
            fresh: 0,
            cuts: Vec::with_capacity(CUTS),
            places: Vec::with_capacity(PLACES),
            suspects: Vec::with_capacity(PLACES),
            old: Vec::with_capacity(PLACES),
            caught: None,
        }
    }

    /// Cuts that are in the sound now.
    pub fn active(&self) -> usize {
        self.cuts.len()
    }

    /// The frequency (Hz) of a howl when the last step has made sure that it is one.
    pub fn caught(&self) -> Option<f32> {
        self.caught.map(|bin| bin as f32 * STEPS / SIZE as f32)
    }

    /// One step: what the microphone heard, and what is about to go out, in place.
    pub fn process(&mut self, mic: &[f32], out: &mut [f32]) {
        for cut in &mut self.cuts {
            cut.process(out);
        }
        self.mic.hear(mic);
        // After the cuts, so a tone that one cut does not end gets a second one.
        self.out.hear(out);
        self.caught = None;
        self.fresh += 1;
        if self.fresh == EVERY {
            self.fresh = 0;
            self.mic.look();
            self.out.look();
            self.judge();
            self.search();
        }
    }

    /// Takes back the cuts whose tone is still there at the microphone.
    fn judge(&mut self) {
        for p in &mut self.places {
            p.rest = p.rest.saturating_sub(1);
            p.left -= 1;
        }
        self.places.retain(|p| p.left > 0);
        let (mic, places, caught) = (&self.mic, &mut self.places, &mut self.caught);
        self.cuts.retain_mut(|cut| {
            cut.age += 1;
            if let Some(left) = &mut cut.left {
                *left -= 1;
                return *left > 0;
            }
            if cut.age < VERDICT {
                return true;
            }
            let now = mic.near(cut.bin);
            let fallen = cut.before - now;
            if (A_LITTLE..FALLS).contains(&fallen) && cut.age < 2 * VERDICT {
                return true;
            }
            let at = places.iter().position(|p| p.bin.abs_diff(cut.bin) <= 2);
            let at = at.unwrap_or_else(|| {
                if places.len() == PLACES {
                    places.remove(0);
                }
                places.push(Place {
                    bin: 0,
                    level: 0.0,
                    notes: 0,
                    howls: 0,
                    rest: 0,
                    left: 0,
                });
                places.len() - 1
            });
            let p = &mut places[at];
            (p.bin, p.level) = (cut.bin, now);
            if fallen >= FALLS {
                let stays = CUT << p.howls.min(3);
                (p.notes, p.howls, p.rest) = (0, p.howls + 1, 0);
                p.left = stays + FORGET;
                cut.left = Some(stays);
                *caught = Some(cut.bin);
            } else {
                p.rest = REST[p.notes.min(1)];
                p.notes += 1;
                p.left = p.rest + FORGET;
            }
            cut.left.is_some()
        });
    }

    /// Counts how long each tone has stood in what goes out, and starts a test when it was long enough.
    fn search(&mut self) {
        std::mem::swap(&mut self.suspects, &mut self.old);
        self.suspects.clear();
        let out = &self.out;
        let loudest = out.level.iter().copied().fold(f32::MIN, f32::max);
        for k in 12..out.level.len() - 12 {
            if !out.alone(k, loudest) {
                continue;
            }
            // One that gets quieter dies away by itself.
            let same = |s: &&Suspect| s.0.abs_diff(k) <= 1 && out.level[k] > s.2 - 1.0;
            let looks = self.old.iter().find(same).map_or(1, |s| s.1 + 1);
            if looks < PATIENCE {
                if self.suspects.len() < PLACES {
                    self.suspects.push(Suspect(k, looks, out.level[k]));
                }
                continue;
            }
            let before = self.mic.near(k);
            let known = self.places.iter().find(|p| p.bin.abs_diff(k) <= 2);
            let rests = known.is_some_and(|p| p.rest > 0 && before < p.level + LOUDER);
            let on_test = |c: &Cut| c.left.is_none() && c.bin.abs_diff(k) <= 2;
            if rests || self.cuts.iter().any(on_test) {
                continue;
            }
            if self.cuts.len() == CUTS {
                self.cuts.remove(0);
            }
            self.cuts.push(Cut::new(k, out.turn(k), before));
        }
    }

    pub fn reset(&mut self) {
        self.mic.past.fill(0.0);
        self.out.past.fill(0.0);
        self.fresh = 0;
        self.caught = None;
        self.cuts.clear();
        self.places.clear();
        self.suspects.clear();
        self.old.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    const HOP: usize = 64;
    const RATE: usize = 48_000;

    fn tone(hz: f32, size: f32, len: usize) -> Vec<f32> {
        (0..len)
            .map(|n| size * (TAU * (hz * n as f32 / RATE as f32).fract()).sin())
            .collect()
    }

    fn noise(size: f32, len: usize) -> Vec<f32> {
        let mut seed = 1u32;
        let next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            size * (seed as f32 / u32::MAX as f32 - 0.5)
        };
        std::iter::repeat_with(next).take(len).collect()
    }

    fn db(x: &[f32]) -> f32 {
        10.0 * (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-20).log10()
    }

    /// Runs `voice` through `filter`; `back` makes what the hall adds from what went out. Gives what the
    /// microphone heard, what went out, and the most cuts there were in every step.
    fn run(
        filter: Option<HowlFilter>,
        voice: &[f32],
        mut back: impl FnMut(&[f32]) -> Vec<f32>,
    ) -> (Vec<f32>, Vec<f32>, Vec<usize>) {
        let mut filter = filter;
        let (mut heard, mut sent, mut cuts) = (Vec::new(), Vec::new(), Vec::new());
        let mut add = vec![0.0; HOP];
        for v in voice.as_chunks::<HOP>().0 {
            let mic: Vec<f32> = v.iter().zip(&add).map(|(v, a)| v + a).collect();
            let mut out = mic.clone();
            if let Some(filter) = &mut filter {
                filter.process(&mic, &mut out);
            }
            add = back(&out);
            heard.extend(mic);
            sent.extend(out);
            cuts.push(filter.as_ref().map_or(0, HowlFilter::active));
        }
        (heard, sent, cuts)
    }

    /// A PA that goes no louder than 0.3, and one way back of nearly 20 ms around 1000 Hz, `gain` times as loud.
    /// With `slow` the sound dies away in the hall by that factor per sample.
    fn hall(gain: f32, slow: f32) -> impl FnMut(&[f32]) -> Vec<f32> {
        let mut late = std::collections::VecDeque::from(vec![0.0f32; 948 - HOP]);
        let turn = TAU * 1000.0 / RATE as f32;
        // A resonance that is `gain` times as loud in its middle. It is a quarter of a wave late there,
        // which the way of 948 samples makes up for.
        let size = gain * (1.0 - slow) * 2.0 * turn.sin();
        let (c, mut a, mut b) = (2.0 * slow * turn.cos(), 0.0, 0.0);
        move |out| {
            out.iter()
                .map(|x| {
                    late.push_back(x.clamp(-0.3, 0.3));
                    let y = late.pop_front().unwrap() * size + c * a - slow * slow * b;
                    (b, a) = (a, y);
                    y
                })
                .collect()
        }
    }

    #[test]
    fn a_howl_is_caught_before_it_gets_loud() {
        let voice = noise(1e-3, 4 * RATE);
        let loud = |filter| {
            let (heard, ..) = run(filter, &voice, hall(1.3, 0.999));
            let parts = heard[RATE..].chunks(4800);
            parts.map(db).fold(f32::MIN, f32::max)
        };
        let (without, with) = (loud(None), loud(Some(HowlFilter::new(HOP))));
        assert!(without > -15.0, "it does not ring: {without} dB");
        assert!(with < without - 30.0, "{with} dB, without it {without} dB");
    }

    #[test]
    fn a_howl_that_dies_away_slowly_is_still_told_from_a_note() {
        // 60 dB in 3 s, as in a chapel: at most 3.4 dB until the first verdict.
        let slow = 10f32.powf(-3.0 / (3.0 * RATE as f32));
        let mut voice = noise(1e-4, 2 * RATE);
        for (v, t) in voice.iter_mut().zip(tone(1000.0, 0.1, RATE / 4)) {
            *v += t;
        }
        let (_, _, cuts) = run(Some(HowlFilter::new(HOP)), &voice, hall(1.2, slow));
        let start = cuts.iter().position(|c| *c > 0).expect("never tested");
        // Given back it would be gone after 0.34 s at the latest.
        assert!(cuts[start..start + 600].iter().all(|c| *c > 0));
    }

    #[test]
    fn a_held_note_loses_its_tone_only_for_the_test() {
        let mut voice = tone(660.0, 0.1, 6 * RATE);
        for (v, n) in voice.iter_mut().zip(noise(1e-3, 6 * RATE)) {
            *v += n;
        }
        let (heard, sent, cuts) = run(Some(HowlFilter::new(HOP)), &voice, |out| {
            vec![0.0; out.len()]
        });
        let steps = cuts.iter().filter(|c| **c > 0).count();
        assert!(steps > 0, "it was never tested");
        // Two tests of 170 ms in 6 s.
        assert!(steps * HOP < RATE * 4 / 10, "cut for {steps} steps");
        let lost = db(&heard) - db(&sent);
        assert!(lost < 0.4, "{lost} dB");
        // Between the tests it is the same sound, not one that is nearly the same.
        assert!(
            heard[5 * RATE..] == sent[5 * RATE..],
            "changed after the test"
        );
    }

    /// Whoever asks after every step learns of each howl once, and never of a note.
    #[test]
    fn it_says_which_howl_it_caught() {
        let caught = |voice: &[f32], gain: f32| -> Vec<f32> {
            let mut filter = HowlFilter::new(HOP);
            let (mut hall, mut add) = (hall(gain, 0.999), vec![0.0; HOP]);
            let steps = voice.as_chunks::<HOP>().0.iter();
            steps
                .filter_map(|v| {
                    let mic: Vec<f32> = v.iter().zip(&add).map(|(v, a)| v + a).collect();
                    let mut out = mic.clone();
                    filter.process(&mic, &mut out);
                    add = hall(&out);
                    filter.caught()
                })
                .collect()
        };
        let howls = caught(&noise(1e-3, 3 * RATE), 1.3);
        assert!((1..=4).contains(&howls.len()), "{howls:?}");
        assert!(
            howls.iter().all(|hz| (hz - 1000.0).abs() < 12.0),
            "{howls:?}"
        );
        assert!(
            caught(&tone(660.0, 0.1, 3 * RATE), 0.0).is_empty(),
            "a note"
        );
    }

    #[test]
    fn a_voice_and_noise_are_not_touched() {
        let voice: Vec<f32> = (0..2 * RATE)
            .map(|n| {
                (1..12)
                    .map(|h| {
                        0.02 / h as f32 * (TAU * (h * 220 * n % RATE) as f32 / RATE as f32).sin()
                    })
                    .sum()
            })
            .collect();
        for x in [voice, noise(0.1, 2 * RATE), vec![0.0; RATE]] {
            let (heard, sent, _) = run(Some(HowlFilter::new(HOP)), &x, |out| vec![0.0; out.len()]);
            assert!(heard == sent, "it was changed");
        }
    }

    #[test]
    fn after_a_reset_it_knows_nothing() {
        let x = tone(660.0, 0.1, RATE);
        let mut filter = HowlFilter::new(HOP);
        let mut once = || -> Vec<f32> {
            filter.reset();
            let mut y = x.clone();
            for (m, o) in x
                .as_chunks::<HOP>()
                .0
                .iter()
                .zip(y.as_chunks_mut::<HOP>().0)
            {
                filter.process(m, o);
            }
            y
        };
        let first = once();
        assert!(first != x, "it was never tested");
        assert!(first == once(), "something was left");
    }
}
