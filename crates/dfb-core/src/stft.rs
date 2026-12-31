//! Short windows: the network sees the last 21 ms, the output is built from the
//! last two steps only, so the sound comes out one step later.

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};
use std::sync::Arc;

/// Gives one gain (0 to 1) per frequency for each step.
pub trait FrameGain {
    /// `power` and `out` have `n_fft / 2 + 1` values. A full-scale tone has the
    /// power 1 in its bin at every rate.
    fn gains(&mut self, power: &[f32], out: &mut [f32]);
    fn reset(&mut self);
}

/// What there is to hear in a step, a power for each frequency.
pub struct Heard<'a> {
    pub mic: &'a [f32],
    /// The return a canceller expects.
    pub back: &'a [f32],
    /// How much of these two is the same sound: as much as they are when they are equal, negative when one stands on
    /// its head. Only for a gain that [`PairGain::hears_all`].
    pub same: &'a [f32],
    /// What goes to the PA. Only for a gain that [`PairGain::hears_all`].
    pub sent: &'a [f32],
}

/// Also hears what a canceller expects to return from the PA, and decides how
/// much of it to take away before the gain.
pub trait PairGain: FrameGain {
    /// Whether it makes use of all that is [`Heard`]. What it does not want is not worked out.
    fn hears_all(&self) -> bool {
        false
    }
    /// How the hall fades: the part of the power sent to the PA that comes back, one row of [`crate::PLACES`]
    /// frequencies for each of [`crate::DELAYS`] delays. Until somebody says so nothing is expected by it.
    fn hall_fades(&mut self, _table: &[f32]) {}
    /// Four steps in which nothing else was asked: only what was `sent` meanwhile is to be remembered.
    fn slept(&mut self, _sent: &[f32]) {}
    /// `share` (0 to 1) is the part of the prediction that is subtracted.
    fn gains_and_shares(&mut self, heard: &Heard, gains: &mut [f32], shares: &mut [f32]);
}

/// What went wrong in a step. The output of a faulty step is silence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    None,
    /// The input held something that is no sound.
    Input,
    /// The gains held something that is not a number.
    Gain,
}

/// 40 dB above full scale. No sound is louder; what a broken driver sends is.
const LOUDEST: f32 = 100.0;

/// False also for what is not a number.
pub(crate) fn is_sound(v: f32) -> bool {
    v.abs() <= LOUDEST
}

/// The last window of one signal and its spectrum.
pub(crate) struct Ear {
    forward: Arc<dyn RealToComplex<f32>>,
    analysis: Vec<f32>,
    /// `2 / sum(window)`: turns a bin's size into the level of a tone.
    level: f32,
    input: Vec<f32>,
    time: Vec<f32>,
    spectrum: Vec<Complex32>,
    pub(crate) power: Vec<f32>,
    scratch: Vec<Complex32>,
}

impl Ear {
    pub(crate) fn new(forward: Arc<dyn RealToComplex<f32>>, n_fft: usize, hop: usize) -> Self {
        let analysis = analysis_window(n_fft, hop);
        Self {
            level: 2.0 / analysis.iter().sum::<f32>(),
            analysis,
            input: vec![0.0; n_fft],
            time: vec![0.0; n_fft],
            spectrum: forward.make_output_vec(),
            power: vec![0.0; n_fft / 2 + 1],
            scratch: forward.make_scratch_vec(),
            forward,
        }
    }

    /// Takes the newest step. Says no when it held something that is no sound;
    /// that counts as zero.
    pub(crate) fn hear(&mut self, block: &[f32]) -> bool {
        let good = self.keep(block);
        self.look();
        good
    }

    /// Only remembers the newest step.
    fn keep(&mut self, block: &[f32]) -> bool {
        let (n, hop) = (self.input.len(), block.len());
        self.input.copy_within(hop.., 0);
        let mut good = true;
        for (i, b) in self.input[n - hop..].iter_mut().zip(block) {
            good &= is_sound(*b);
            *i = if is_sound(*b) { *b } else { 0.0 };
        }
        good
    }

    /// The spectrum of all that is remembered.
    fn look(&mut self) {
        for ((t, i), w) in self.time.iter_mut().zip(&self.input).zip(&self.analysis) {
            *t = i * w;
        }
        self.forward
            .process_with_scratch(&mut self.time, &mut self.spectrum, &mut self.scratch)
            .expect("buffer sizes come from the plan");
        for (p, s) in self.power.iter_mut().zip(&self.spectrum) {
            *p = s.norm_sqr() * self.level * self.level;
        }
    }

    /// What was heard before a break is gone.
    pub(crate) fn pause(&mut self) {
        self.input.fill(0.0);
        self.power.fill(0.0);
    }
}

pub struct Stft<G> {
    gain: G,
    hop: usize,
    mic: Ear,
    /// The predicted return.
    back: Ear,
    /// What goes to the PA.
    sent: Ear,
    /// How much of the first two is the same.
    same: Vec<f32>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    /// Output window over the last two steps, with the FFT's scale in it.
    synthesis: Vec<f32>,
    gains: Vec<f32>,
    shares: Vec<f32>,
    /// Power of what the gains and the shares take away.
    taken: Vec<f32>,
    time: Vec<f32>,
    /// The half-finished output of the newest step.
    tail: Vec<f32>,
    scratch: Vec<Complex32>,
}

/// Rises slowly over `n_fft - hop` samples and falls over the last `hop`.
pub fn analysis_window(n_fft: usize, hop: usize) -> Vec<f32> {
    let half_cosine = |x: f64| (0.5 - 0.5 * (std::f64::consts::PI * x).cos()).sqrt() as f32;
    let rise = n_fft - hop;
    (0..n_fft)
        .map(|n| {
            if n < rise {
                half_cosine((n as f64 + 0.5) / rise as f64)
            } else {
                half_cosine(1.0 - ((n - rise) as f64 + 0.5) / hop as f64)
            }
        })
        .collect()
}

/// A Hann window over the last two steps, divided by the analysis window, so
/// that both together add up to one.
pub fn synthesis_window(n_fft: usize, hop: usize) -> Vec<f32> {
    let analysis = analysis_window(n_fft, hop);
    (0..2 * hop)
        .map(|k| {
            let x = (k as f64 + 0.5) / hop as f64;
            let hann = 0.5 - 0.5 * (std::f64::consts::PI * x).cos();
            hann as f32 / analysis[n_fft - 2 * hop + k]
        })
        .collect()
}

impl<G: FrameGain> Stft<G> {
    pub fn new(n_fft: usize, hop: usize, gain: G) -> Self {
        assert!(
            n_fft.is_multiple_of(2) && hop > 0 && 4 * hop <= n_fft,
            "window {n_fft} with step {hop}"
        );
        let mut planner = RealFftPlanner::<f32>::new();
        let forward = planner.plan_fft_forward(n_fft);
        let inverse = planner.plan_fft_inverse(n_fft);
        let scale = 1.0 / n_fft as f32;
        Self {
            hop,
            synthesis: synthesis_window(n_fft, hop)
                .iter()
                .map(|w| w * scale)
                .collect(),
            mic: Ear::new(forward.clone(), n_fft, hop),
            back: Ear::new(forward.clone(), n_fft, hop),
            sent: Ear::new(forward, n_fft, hop),
            same: vec![0.0; n_fft / 2 + 1],
            gains: vec![0.0; n_fft / 2 + 1],
            shares: vec![0.0; n_fft / 2 + 1],
            taken: vec![0.0; n_fft / 2 + 1],
            time: vec![0.0; n_fft],
            tail: vec![0.0; hop],
            scratch: inverse.make_scratch_vec(),
            inverse,
            gain,
        }
    }

    /// One step in place: takes `hop` samples and gives the ones of the step
    /// before, filtered.
    pub fn process_hop(&mut self, block: &mut [f32]) -> Fault {
        assert_eq!(block.len(), self.hop, "one step is {} samples", self.hop);
        let good = self.mic.hear(block);
        self.gain.gains(&self.mic.power, &mut self.gains);
        self.finish(block, good)
    }

    /// From the gains to the sound.
    fn finish(&mut self, block: &mut [f32], good: bool) -> Fault {
        let (n, hop) = (self.time.len(), self.hop);
        if self.gains.iter().any(|g| !g.is_finite()) {
            self.gain.reset();
            self.tail.fill(0.0);
            block.fill(0.0);
            return Fault::Gain;
        }
        let spectrum = &mut self.mic.spectrum;
        for (s, g) in spectrum.iter_mut().zip(&self.gains) {
            *s *= *g;
        }
        spectrum[0].im = 0.0;
        spectrum[n / 2].im = 0.0;
        self.inverse
            .process_with_scratch(spectrum, &mut self.time, &mut self.scratch)
            .expect("buffer sizes come from the plan");
        let last = &self.time[n - 2 * hop..];
        for (k, b) in block.iter_mut().enumerate() {
            *b = self.tail[k] + last[k] * self.synthesis[k];
            self.tail[k] = last[hop + k] * self.synthesis[hop + k];
        }
        if good {
            Fault::None
        } else {
            block.fill(0.0);
            Fault::Input
        }
    }

    pub fn reset(&mut self) {
        self.mic.input.fill(0.0);
        self.back.input.fill(0.0);
        self.sent.input.fill(0.0);
        self.tail.fill(0.0);
        self.gain.reset();
    }

    /// What it gave each frequency in the last step.
    pub fn gains(&self) -> &[f32] {
        &self.gains
    }

    pub fn gain(&self) -> &G {
        &self.gain
    }

    pub(crate) fn gain_mut(&mut self) -> &mut G {
        &mut self.gain
    }

    /// Power of each frequency in the last step: what was taken away of the microphone, and what was sent. Only for a
    /// gain that [`PairGain::hears_all`].
    pub(crate) fn taken_and_sent(&self) -> [&[f32]; 2] {
        [&self.taken, &self.sent.power]
    }

    /// Another ear like its own.
    pub(crate) fn ear(&self) -> Ear {
        Ear::new(self.mic.forward.clone(), self.mic.input.len(), self.hop)
    }
}

impl<G: PairGain> Stft<G> {
    /// A step of a microphone that nobody hears. It only remembers what will be needed when it is heard again: what
    /// came in, that nothing was to come back, and what was `sent`. That is looked at when `looks`, once in four steps.
    pub(crate) fn sleep(&mut self, block: &[f32], sent: &[f32], looks: bool) {
        self.mic.keep(block);
        self.back.input.copy_within(self.hop.., 0);
        let newest = self.back.input.len() - self.hop;
        self.back.input[newest..].fill(0.0);
        self.tail.fill(0.0);
        if self.gain.hears_all() {
            self.sent.keep(sent);
            if looks {
                self.sent.look();
                self.gain.slept(&self.sent.power);
            }
        }
    }

    /// Like `process_hop`, with the return a canceller expects in this step, and the newest step it knows of what
    /// was `sent` to the PA.
    pub fn process_hop_with(&mut self, block: &mut [f32], back: &[f32], sent: &[f32]) -> Fault {
        for x in [&*block, back, sent] {
            assert_eq!(x.len(), self.hop, "one step is {} samples", self.hop);
        }
        // Both are heard in any case, so that the two histories stay together.
        let good = self.mic.hear(block) & self.back.hear(back);
        if self.gain.hears_all() {
            self.sent.hear(sent);
            let level = self.mic.level * self.mic.level;
            let both = self.mic.spectrum.iter().zip(&self.back.spectrum);
            for (s, (m, b)) in self.same.iter_mut().zip(both) {
                *s = (m.re * b.re + m.im * b.im) * level;
            }
        }
        let heard = Heard {
            mic: &self.mic.power,
            back: &self.back.power,
            same: &self.same,
            sent: &self.sent.power,
        };
        self.gain
            .gains_and_shares(&heard, &mut self.gains, &mut self.shares);
        if self.shares.iter().any(|s| !s.is_finite()) {
            self.gains.fill(f32::NAN);
        }
        if self.gain.hears_all() {
            let sizes = (self.mic.power.iter().zip(&self.back.power)).zip(&self.same);
            let parts = self.gains.iter().zip(&self.shares);
            for ((t, ((mic, back), same)), (gain, share)) in
                self.taken.iter_mut().zip(sizes).zip(parts)
            {
                // The microphone less `gain * (mic - share * back)`.
                let (of_mic, of_back) = (1.0 - gain, gain * share);
                *t = of_mic * of_mic * mic
                    + of_back * of_back * back
                    + 2.0 * of_mic * of_back * same;
            }
        }
        let mic = self.mic.spectrum.iter_mut();
        for ((m, b), s) in mic.zip(&self.back.spectrum).zip(&self.shares) {
            *m -= b * s;
        }
        self.finish(block, good)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Passes everything and remembers the loudest power it saw.
    struct Pass(f32);
    impl FrameGain for Pass {
        fn gains(&mut self, power: &[f32], out: &mut [f32]) {
            self.0 = power.iter().copied().fold(0.0, f32::max);
            out.fill(1.0);
        }
        fn reset(&mut self) {}
    }

    fn signal(len: usize) -> Vec<f32> {
        let mut s = 1u32;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect()
    }

    #[test]
    fn unit_gain_returns_the_input_one_hop_later() {
        for (n_fft, hop) in [(1024, 64), (2048, 128)] {
            let mut stft = Stft::new(n_fft, hop, Pass(0.0));
            let x = signal(hop * 50);
            let mut y = x.clone();
            for b in y.chunks_mut(hop) {
                assert_eq!(stft.process_hop(b), Fault::None);
            }
            for n in hop..x.len() {
                assert!((y[n] - x[n - hop]).abs() < 1e-5, "{n_fft}: sample {n}");
            }
        }
    }

    #[test]
    fn power_of_a_tone_is_equal_at_48_and_96_khz() {
        let level = |n_fft: usize, hop: usize, rate: f32| {
            let mut stft = Stft::new(n_fft, hop, Pass(0.0));
            let mut x: Vec<f32> = (0..n_fft * 3 / hop * hop)
                .map(|n| 0.1 * (std::f32::consts::TAU * 1500.0 * n as f32 / rate).sin())
                .collect();
            for b in x.chunks_mut(hop) {
                stft.process_hop(b);
            }
            10.0 * stft.gain().0.log10()
        };
        let (low, high) = (level(1024, 64, 48_000.0), level(2048, 128, 96_000.0));
        assert!((low - high).abs() < 0.1, "{low} and {high} dB");
        assert!(
            (low + 20.0).abs() < 0.2,
            "a tone at -20 dBFS reads {low} dB"
        );
    }

    #[test]
    fn a_number_that_is_no_sound_is_invalid_input() {
        for bad in [3e19, -1e10, 1e3] {
            let mut stft = Stft::new(1024, 64, Pass(0.0));
            let mut block = [0.1; 64];
            block[7] = bad;
            assert_eq!(stft.process_hop(&mut block), Fault::Input);
            for _ in 0..20 {
                let mut block = [0.1; 64];
                assert_eq!(stft.process_hop(&mut block), Fault::None);
                assert!(block.iter().all(|v| v.abs() < 0.2), "{bad}");
            }
        }
    }

    #[test]
    fn invalid_input_gives_silence_and_recovers() {
        for bad in [f32::NAN, f32::INFINITY] {
            let mut stft = Stft::new(1024, 64, Pass(0.0));
            let x = signal(64 * 60);
            let mut y = x.clone();
            y[64 * 20 + 7] = bad;
            for (k, b) in y.chunks_mut(64).enumerate() {
                let fault = stft.process_hop(b);
                assert_eq!(fault == Fault::Input, k == 20);
                assert!(b.iter().all(|v| v.is_finite()));
                assert!(k != 20 || b.iter().all(|v| *v == 0.0));
            }
            for n in 64 * 20 + 1024 + 64..x.len() {
                assert!((y[n] - x[n - 64]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn a_trusted_prediction_is_taken_away() {
        struct Trust(f32);
        impl FrameGain for Trust {
            fn gains(&mut self, _: &[f32], out: &mut [f32]) {
                out.fill(1.0);
            }
            fn reset(&mut self) {}
        }
        impl PairGain for Trust {
            fn gains_and_shares(&mut self, _: &Heard, g: &mut [f32], s: &mut [f32]) {
                g.fill(1.0);
                s.fill(self.0);
            }
        }
        let (x, back) = (signal(64 * 50), signal(64 * 90)[64 * 40..].to_vec());
        for share in [0.0, 0.4, 1.0] {
            let mut stft = Stft::new(1024, 64, Trust(share));
            let mut y = x.clone();
            for (b, p) in y.chunks_mut(64).zip(back.chunks(64)) {
                assert_eq!(stft.process_hop_with(b, p, p), Fault::None);
            }
            for n in 64..x.len() {
                let want = x[n - 64] - share * back[n - 64];
                assert!((y[n] - want).abs() < 1e-5, "share {share}, sample {n}");
            }
        }
        // A share that is not a number: silence, not noise.
        let mut stft = Stft::new(1024, 64, Trust(f32::NAN));
        let mut b = x[..64].to_vec();
        assert_eq!(
            stft.process_hop_with(&mut b, &back[..64], &back[..64]),
            Fault::Gain
        );
        assert!(b.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn invalid_gains_give_silence_and_reset_the_network() {
        struct Broken {
            steps: usize,
            resets: usize,
        }
        impl FrameGain for Broken {
            fn gains(&mut self, _: &[f32], out: &mut [f32]) {
                self.steps += 1;
                out.fill(if self.steps == 3 { f32::NAN } else { 1.0 });
            }
            fn reset(&mut self) {
                self.resets += 1;
            }
        }
        let mut stft = Stft::new(
            1024,
            64,
            Broken {
                steps: 0,
                resets: 0,
            },
        );
        let mut x = signal(64 * 6);
        let faults: Vec<_> = x.chunks_mut(64).map(|b| stft.process_hop(b)).collect();
        assert_eq!(faults[2], Fault::Gain);
        assert!(
            faults
                .iter()
                .enumerate()
                .all(|(k, f)| k == 2 || *f == Fault::None)
        );
        assert!(x[128..192].iter().all(|v| *v == 0.0));
        assert!(x.iter().all(|v| v.is_finite()));
        assert_eq!(stft.gain().resets, 1);
    }
}
