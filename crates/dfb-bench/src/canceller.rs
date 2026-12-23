//! Subtracts the loudspeaker's return before the voice filter. The plug-in
//! knows its own output, so it needs no other signal: it learns the way
//! output -> PA -> hall -> microphone and takes the predicted return away.
//!
//! A partitioned-block Kalman filter in the frequency domain (Enzner and Vary
//! 2006; Kuech et al. 2014). The voice at the microphone looks like its own
//! return, so a plain adaptive filter would cancel the voice; both signals are
//! therefore whitened with a linear prediction of the voice before the filter
//! learns from them (prediction error method, Spriet et al. 2005).

use crate::{HOP, closed_loop::Processor, fir::PartitionedFir};
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};
use std::sync::Arc;

/// Samples between two looks of the learning part.
const BLOCK: usize = 256;
const SIZE: usize = 2 * BLOCK;
/// Order of the voice's linear prediction.
const ORDER: usize = 32;
/// Samples the prediction is made from.
const LOOK: usize = 1024;
/// How fast the proof of the prediction follows: about a quarter of a second.
const PROOF: f32 = 0.02;
/// Shares of the prediction seen by the judge: up to the first nothing is
/// subtracted, from the second on everything.
const DOUBT: f32 = 0.1;
const ENOUGH: f32 = 0.5;

#[derive(Clone, Copy)]
pub struct Settings {
    /// Length of the learned way, samples.
    pub taps: usize,
    /// How much of the way is trusted to stay the same from block to block.
    pub stays: f32,
    /// Uncertainty at the start.
    pub open: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            taps: 12288,
            stays: 0.9995,
            open: 0.01,
        }
    }
}

struct Learner {
    s: Settings,
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    /// The way, one spectrum per partition, and its uncertainty.
    way: Vec<Vec<Complex32>>,
    doubt: Vec<Vec<f32>>,
    /// Smoothed power of what is left after the prediction.
    rest: Vec<f32>,
    /// How well the prediction met what came, before learning from it: the
    /// product of both, and the power of the prediction.
    met: Vec<f32>,
    made: Vec<f32>,
    /// Whether only the proven share is used.
    judged: bool,
}

impl Learner {
    fn new(s: Settings) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let parts = s.taps / BLOCK;
        Self {
            forward: planner.plan_fft_forward(SIZE),
            inverse: planner.plan_fft_inverse(SIZE),
            way: vec![vec![Complex32::default(); BLOCK + 1]; parts],
            doubt: vec![vec![s.open; BLOCK + 1]; parts],
            rest: vec![0.0; BLOCK + 1],
            met: vec![0.0; BLOCK + 1],
            made: vec![1e-9; BLOCK + 1],
            judged: false,
            s,
        }
    }

    fn spectrum(&self, x: &[f32]) -> Vec<Complex32> {
        let mut time = x.to_vec();
        let mut out = self.forward.make_output_vec();
        self.forward
            .process(&mut time, &mut out)
            .expect("buffer sizes come from the plan");
        out
    }

    fn time(&self, mut x: Vec<Complex32>) -> Vec<f32> {
        x[0].im = 0.0;
        x[BLOCK].im = 0.0;
        let mut out = self.inverse.make_output_vec();
        self.inverse
            .process(&mut x, &mut out)
            .expect("buffer sizes come from the plan");
        out.iter().map(|v| v / SIZE as f32).collect()
    }

    /// Learns from the newest block. `mic` holds the last `BLOCK` samples and
    /// `sent` the output that could have reached them, both whitened.
    fn learn(&mut self, mic: &[f32], sent: &[f32], proof: &[f32]) {
        let end = sent.len();
        let x: Vec<Vec<Complex32>> = (0..self.way.len())
            .map(|p| self.spectrum(&sent[end - SIZE - p * BLOCK..end - p * BLOCK]))
            .collect();
        let mut sum = vec![Complex32::default(); BLOCK + 1];
        for (w, x) in self.way.iter().zip(&x) {
            for ((s, w), x) in sum.iter_mut().zip(w).zip(x) {
                *s += w * x;
            }
        }
        let expected = self.time(sum);
        let half = |x: &[f32]| {
            let mut padded = vec![0.0; SIZE];
            padded[BLOCK..].copy_from_slice(x);
            padded
        };
        let (came, predicted) = (
            self.spectrum(&half(proof)),
            self.spectrum(&half(&expected[BLOCK..])),
        );
        for k in 0..=BLOCK {
            let both = (came[k] * predicted[k].conj()).re;
            self.met[k] += PROOF * (both - self.met[k]);
            self.made[k] += PROOF * (predicted[k].norm_sqr() + 1e-12 - self.made[k]);
        }
        let mut left = vec![0.0; SIZE];
        for (k, l) in left[BLOCK..].iter_mut().enumerate() {
            *l = mic[k] - expected[BLOCK + k];
        }
        let left = self.spectrum(&left);
        for (r, l) in self.rest.iter_mut().zip(&left) {
            *r += 0.3 * (l.norm_sqr() - *r);
        }
        // Expected power of the error: what the doubt about the way makes of
        // the sent sound, and the voice itself.
        let mut noise: Vec<f32> = self.rest.iter().map(|r| 2.0 * r + 1e-9).collect();
        for (d, x) in self.doubt.iter().zip(&x) {
            for ((n, d), x) in noise.iter_mut().zip(d).zip(x) {
                *n += 0.5 * d * x.norm_sqr();
            }
        }
        let keep = self.s.stays * self.s.stays;
        for (p, x) in x.iter().enumerate() {
            let mut next = self.way[p].clone();
            for k in 0..=BLOCK {
                let step = self.doubt[p][k] / noise[k];
                next[k] += step * x[k].conj() * left[k];
                let d = (1.0 - 0.5 * step * x[k].norm_sqr()).max(0.0) * self.doubt[p][k];
                self.doubt[p][k] = keep * d + (1.0 - keep) * (next[k].norm_sqr() + 1e-5);
            }
            // A partition is only `BLOCK` samples long.
            let mut time = self.time(next);
            time[BLOCK..].fill(0.0);
            self.way[p] = self.spectrum(&time);
        }
    }

    fn forget(&mut self) {
        let judged = self.judged;
        *self = Self::new(self.s);
        self.judged = judged;
    }

    /// The share of the prediction that is proven, per frequency: 0 when it
    /// has nothing to do with what comes, 1 when it fits.
    fn proven(&self) -> Vec<f32> {
        (0..=BLOCK)
            .map(|k| {
                // Neighbours together, a single frequency is too uncertain.
                let near = k.saturating_sub(3)..(k + 4).min(BLOCK + 1);
                let met: f32 = self.met[near.clone()].iter().sum();
                let made: f32 = self.made[near].iter().sum();
                // The judge sees only a part of a true return, and a little of
                // every voice: little proof is none, half of it is enough.
                ((met / made - DOUBT) / (ENOUGH - DOUBT)).clamp(0.0, 1.0)
            })
            .collect()
    }

    fn taps(&self) -> Vec<f32> {
        // The plain one stays as the training computes it.
        let share = if self.judged {
            self.proven()
        } else {
            vec![1.0; BLOCK + 1]
        };
        self.way
            .iter()
            .flat_map(|w| {
                let w = w.iter().zip(&share).map(|(w, s)| w * s).collect();
                self.time(w).into_iter().take(BLOCK)
            })
            .collect()
    }
}

/// Coefficients that turn a voice into noise (Levinson and Durbin).
fn whitener(x: &[f32]) -> [f32; ORDER + 1] {
    let n = x.len() as f32;
    let w: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(k, v)| v * (0.5 - 0.5 * (std::f32::consts::TAU * k as f32 / n).cos()))
        .collect();
    let r: Vec<f32> = (0..=ORDER)
        .map(|lag| w.iter().zip(&w[lag..]).map(|(a, b)| a * b).sum())
        .collect();
    let mut a = [0.0; ORDER + 1];
    a[0] = 1.0;
    let mut left = r[0] * 1.0001 + 1e-9;
    for i in 1..=ORDER {
        let k = -(0..i).map(|j| a[j] * r[i - j]).sum::<f32>() / left;
        let old = a;
        for j in 1..=i {
            a[j] = old[j] + k * old[i - j];
        }
        left *= 1.0 - k * k;
        if left <= 0.0 {
            return old;
        }
    }
    a
}

fn whiten(x: &[f32], a: &[f32; ORDER + 1]) -> Vec<f32> {
    (ORDER..x.len())
        .map(|n| a.iter().enumerate().map(|(k, c)| c * x[n - k]).sum())
        .collect()
}

pub struct Canceller<P> {
    inner: P,
    /// The same voice filter, but it hears the microphone before anything is
    /// subtracted. What it takes away cannot be the canceller's own mistake.
    judge: Option<P>,
    /// Learn from what `inner` took away, not from the whole microphone.
    guided: bool,
    /// What the judge let through, one step late.
    judged: Vec<f32>,
    learner: Learner,
    /// The learned way, ready to use, and what it is fed with.
    way: PartitionedFir,
    /// Histories, newest last: microphone, output, microphone without return.
    mic: Vec<f32>,
    /// What the voice filter let through, one step late.
    kept: Vec<f32>,
    sent: Vec<f32>,
    clean: Vec<f32>,
    fresh: usize,
    /// The way as learned from this block. It is used from the next block on,
    /// so that the work can be spread over the steps between.
    next: Vec<f32>,
    /// Smoothed power before and after the subtraction.
    before: f32,
    after: f32,
}

impl<P: Processor> Canceller<P> {
    pub fn new(inner: P, s: Settings) -> Self {
        let taps = s.taps;
        Self {
            inner,
            judge: None,
            guided: false,
            judged: vec![0.0; BLOCK + ORDER],
            way: PartitionedFir::new(&vec![0.0; taps], HOP),
            mic: vec![0.0; BLOCK + ORDER + HOP],
            kept: vec![0.0; BLOCK + ORDER],
            sent: vec![0.0; taps + SIZE + ORDER + 2 * HOP],
            clean: vec![0.0; LOOK],
            fresh: 0,
            next: vec![0.0; taps],
            before: 0.0,
            after: 0.0,
            learner: Learner::new(s),
        }
    }

    /// It learns only from what `inner` took away, so that a voice is not
    /// mistaken for its own return. Only for a filter that decides itself how
    /// much of the prediction to trust: with any other one a mistake would
    /// confirm itself. `inner` answers one step late.
    pub fn guided(inner: P, s: Settings) -> Self {
        Self {
            guided: true,
            ..Self::new(inner, s)
        }
    }

    /// Guided, for a filter that trusts every prediction: only what `judge`
    /// has seen too is subtracted. Both answer one step late.
    pub fn judged(inner: P, judge: P, s: Settings) -> Self {
        let mut c = Self::guided(inner, s);
        c.judge = Some(judge);
        c.learner.judged = true;
        c
    }
}

fn push(history: &mut [f32], block: &[f32]) {
    history.copy_within(block.len().., 0);
    let at = history.len() - block.len();
    history[at..].copy_from_slice(block);
}

impl<P: Processor> Processor for Canceller<P> {
    fn process(&mut self, block: &mut [f32]) {
        push(&mut self.mic, block);
        if let Some(judge) = &mut self.judge {
            let mut raw = block.to_vec();
            judge.process(&mut raw);
            push(&mut self.judged, &raw);
        }
        // Nothing comes back sooner than one step after it was sent.
        let mut back = vec![0.0; HOP];
        let newest = self.sent.len() - HOP;
        self.way.push(&self.sent[newest..], &mut back);
        let power = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>();
        self.before += 0.05 * (power(block) - self.before);
        let taken: Vec<f32> = block.iter().zip(&back).map(|(m, b)| m - b).collect();
        self.after += 0.05 * (power(&taken) - self.after);
        if self.after > 2.0 * self.before {
            // The prediction makes it worse: the way has changed. Start again.
            self.learner.forget();
            self.next.fill(0.0);
            self.way.replace(&self.next);
            self.after = self.before;
            back.fill(0.0);
            push(&mut self.clean, block);
        } else {
            push(&mut self.clean, &taken);
        }
        self.inner.process_with(block, &back);
        push(&mut self.kept, block);
        self.fresh += HOP;
        if self.fresh == BLOCK {
            self.fresh = 0;
            let a = whitener(&self.clean);
            // `sent` still ends with the step before this one.
            if self.guided {
                // Everything one step back, where the filter's answer is.
                let without = |kept: &[f32]| {
                    let taken: Vec<f32> = self.mic.iter().zip(kept).map(|(m, k)| m - k).collect();
                    whiten(&taken, &a)
                };
                let sent = whiten(&self.sent[..self.sent.len() - HOP], &a);
                let taken = without(&self.kept);
                if self.judge.is_some() {
                    self.learner.learn(&taken, &sent, &without(&self.judged));
                } else {
                    self.learner.learn(&taken, &sent, &taken);
                }
            } else {
                let mic = whiten(&self.mic[HOP..], &a);
                self.learner
                    .learn(&mic, &whiten(&self.sent[HOP..], &a), &mic);
            }
            self.way.replace(&self.next);
            self.next = self.learner.taps();
        }
        push(&mut self.sent, block);
    }

    fn reset(&mut self) {
        self.inner.reset();
        if let Some(judge) = &mut self.judge {
            judge.reset();
        }
        self.judged.fill(0.0);
        self.learner.forget();
        self.next.fill(0.0);
        self.way = PartitionedFir::new(&vec![0.0; self.learner.s.taps], HOP);
        for h in [
            &mut self.mic,
            &mut self.kept,
            &mut self.sent,
            &mut self.clean,
        ] {
            h.fill(0.0);
        }
        (self.fresh, self.before, self.after) = (0, 0.0, 0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    use crate::{
        closed_loop::{ClosedLoop, Nothing},
        limit::critical_gain_db,
        rms,
        testing::{noise, test_room},
    };

    #[test]
    fn learns_the_way_and_keeps_a_loop_quiet_that_would_howl() {
        let room = test_room(3);
        let source: Vec<f32> = noise(6 * 48_000, 9).iter().map(|v| v * 0.01).collect();
        let gain = critical_gain_db(room.start(), 500) + 6.0;
        let late = |p: &mut dyn Processor| {
            let run = ClosedLoop::new(&room, 500, gain, false).run(&source, p);
            rms(&run.mic[5 * 48_000..])
        };
        let howl = late(&mut Nothing);
        let quiet = late(&mut Canceller::new(Nothing, Settings::default()));
        assert!(howl > 0.1, "without it: {howl}");
        assert!(quiet < 0.03, "with it: {quiet}");
    }

    /// A held note with overtones and a slow vibrato, the hardest voice for a
    /// canceller: it resembles its own return.
    fn held_note() -> Vec<f32> {
        let mut phase = 0.0f32;
        (0..96_000)
            .map(|n| {
                let t = n as f32 / 48_000.0;
                phase += TAU * 220.0 * (1.0 + 0.01 * (TAU * 5.0 * t).sin()) / 48_000.0;
                (1..=8)
                    .map(|k| (phase * k as f32).sin() / k as f32)
                    .sum::<f32>()
                    * 0.05
            })
            .collect()
    }

    /// A voice filter that lets a share of everything through and answers one
    /// step late, as the network does.
    struct Late(f32, [f32; HOP]);

    impl Processor for Late {
        fn process(&mut self, block: &mut [f32]) {
            block.swap_with_slice(&mut self.1);
            block.iter_mut().for_each(|v| *v *= self.0);
        }

        fn reset(&mut self) {
            self.1 = [0.0; HOP];
        }
    }

    /// How much of the held note is changed without any loop, dB, beyond what
    /// the voice filter itself does.
    fn harm(share: f32, make: impl Fn(Late, Late) -> Canceller<Late>) -> f32 {
        let late = || Late(share, [0.0; HOP]);
        let mut c = make(late(), late());
        let note = held_note();
        let mut out = note.clone();
        for block in out.as_chunks_mut::<HOP>().0 {
            c.process(block);
        }
        let power = |x: &mut dyn Iterator<Item = f32>| x.map(|v| v * v).sum::<f32>();
        let miss = power(&mut note.iter().zip(&out[HOP..]).map(|(a, b)| a * share - b));
        10.0 * (miss / power(&mut note.iter().copied()) + 1e-12).log10()
    }

    #[test]
    fn a_held_note_is_not_taken_for_its_own_return() {
        let s = Settings::default();
        let plain = harm(0.95, |p, _| Canceller::new(p, s));
        let judged = harm(0.95, |p, j| Canceller::judged(p, j, s));
        println!("plain {plain:.1}, judged {judged:.1} dB");
        assert!(judged < -20.0 && plain > judged + 6.0);
    }

    #[test]
    fn a_whitened_tone_is_nearly_gone() {
        let x: Vec<f32> = (0..2048).map(|n| (n as f32 * 0.07).sin()).collect();
        let y = whiten(&x, &whitener(&x[..LOOK]));
        assert!(rms(&y) < 0.05 * rms(&x));
    }
}
