//! Ends a howl that the network takes for a held note.
//!
//! From the microphone alone the two look the same: one steady tone. So the tone is taken out of what goes
//! to the PA for a moment. A howl lives from that and falls at the microphone too; a note that somebody
//! holds does not, and is given back at once.

/// Goes between the network and the canceller's learning: what is cut here counts as taken away, so the
/// canceller learns the real return and the cut is soon needed no more.
pub struct HowlFilter;

impl HowlFilter {
    /// `hop`: samples per step of 1.33 ms.
    pub fn new(_hop: usize) -> Self {
        Self
    }

    /// Cuts that are in the sound now.
    pub fn active(&self) -> usize {
        0
    }

    /// One step: what the microphone heard, and what is about to go out, in place.
    pub fn process(&mut self, _mic: &[f32], _out: &mut [f32]) {}

    pub fn reset(&mut self) {}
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
        for v in voice.chunks_exact(HOP) {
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
            for (m, o) in x.chunks_exact(HOP).zip(y.chunks_exact_mut(HOP)) {
                filter.process(m, o);
            }
            y
        };
        let first = once();
        assert!(first != x, "it was never tested");
        assert!(first == once(), "something was left");
    }
}
