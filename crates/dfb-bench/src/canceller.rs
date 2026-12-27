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
use dfb_core::Shift;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};
use std::sync::Arc;

/// Samples between two looks of the learning part.
const BLOCK: usize = 256;
const SIZE: usize = 2 * BLOCK;
/// Order of the voice's linear prediction.
const ORDER: usize = 32;
/// Samples the prediction is made from.
const LOOK: usize = 1024;
#[derive(Clone, Copy)]
pub struct Settings {
    /// Length of the learned way, samples.
    pub taps: usize,
    /// How much of the way is trusted to stay the same from block to block.
    pub stays: f32,
    /// Uncertainty at the start.
    pub open: f32,
    /// How far everything that goes out is moved, hertz.
    pub shift: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            taps: 12288,
            stays: 0.9995,
            open: 0.01,
            shift: 0.0,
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
    fn learn(&mut self, mic: &[f32], sent: &[f32]) {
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
        // A hand that moves turns the phase of a short wave farther: the higher the tone, the less stays the same.
        let keep: Vec<f32> = (0..=BLOCK)
            .map(|k| {
                let above = (k as f32 * 24_000.0 / BLOCK as f32 - 2_000.0).max(0.0) / 8_000.0;
                (self.s.stays - (0.1 * above.powi(2)).min(0.3)).powi(2)
            })
            .collect();
        for (p, x) in x.iter().enumerate() {
            let mut next = self.way[p].clone();
            let usual = next.iter().map(|w| w.norm_sqr()).sum::<f32>() / next.len() as f32;
            for k in 0..=BLOCK {
                let turns = self.s.stays.powi(2) - keep[k];
                let step = self.doubt[p][k] / noise[k];
                next[k] += step * x[k].conj() * left[k];
                let d = (1.0 - 0.5 * step * x[k].norm_sqr()).max(0.0) * self.doubt[p][k];
                let open = next[k].norm_sqr() + 1e-5;
                self.doubt[p][k] = keep[k] * d + (1.0 - keep[k]) * open + turns * usual;
            }
            // A partition is only `BLOCK` samples long.
            let mut time = self.time(next);
            time[BLOCK..].fill(0.0);
            self.way[p] = self.spectrum(&time);
        }
    }

    fn forget(&mut self) {
        *self = Self::new(self.s);
    }

    fn taps(&self) -> Vec<f32> {
        self.way
            .iter()
            .flat_map(|w| self.time(w.clone()).into_iter().take(BLOCK))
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
    /// Learn from what `inner` took away, not from the whole microphone.
    guided: bool,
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
    /// The prediction of the step before.
    back_before: Vec<f32>,
    /// Smoothed power of the microphone, and without and with the prediction:
    /// of the microphone, or for a guided one of what `inner` took away.
    heard: f32,
    before: f32,
    after: f32,
    shift: Shift,
}

impl<P: Processor> Canceller<P> {
    pub fn new(inner: P, s: Settings) -> Self {
        let taps = s.taps;
        Self {
            inner,
            guided: false,
            way: PartitionedFir::new(&vec![0.0; taps], HOP),
            mic: vec![0.0; BLOCK + ORDER + HOP],
            kept: vec![0.0; BLOCK + ORDER],
            sent: vec![0.0; taps + SIZE + ORDER + 2 * HOP],
            clean: vec![0.0; LOOK],
            fresh: 0,
            next: vec![0.0; taps],
            back_before: vec![0.0; HOP],
            heard: 0.0,
            before: 0.0,
            after: 0.0,
            shift: Shift::new(s.shift, HOP),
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
}

fn push(history: &mut [f32], block: &[f32]) {
    history.copy_within(block.len().., 0);
    let at = history.len() - block.len();
    history[at..].copy_from_slice(block);
}

impl<P> Canceller<P> {
    /// Starts again when the prediction makes it worse: the way has changed.
    /// A mistake that nobody hears beside the microphone does not count.
    fn got_worse(&mut self, mic: &[f32], without: &[f32], with: &[f32]) -> bool {
        let power = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>();
        self.heard += 0.05 * (power(mic) - self.heard);
        self.before += 0.05 * (power(without) - self.before);
        self.after += 0.05 * (power(with) - self.after);
        let worse = self.after > 2.0 * self.before + 0.01 * self.heard;
        if worse {
            self.learner.forget();
            self.next.fill(0.0);
            self.way.replace(&self.next);
            self.after = self.before;
        }
        worse
    }
}

impl<P: Processor> Processor for Canceller<P> {
    fn process(&mut self, block: &mut [f32]) {
        push(&mut self.mic, block);
        // Nothing comes back sooner than one step after it was sent.
        let mut back = vec![0.0; HOP];
        let newest = self.sent.len() - HOP;
        self.way.push(&self.sent[newest..], &mut back);
        let less =
            |x: &[f32], y: &[f32]| -> Vec<f32> { x.iter().zip(y).map(|(x, y)| x - y).collect() };
        if !self.guided && self.got_worse(block, block, &less(block, &back)) {
            back.fill(0.0);
        }
        push(&mut self.clean, &less(block, &back));
        self.inner.process_with(block, &back, &self.sent[newest..]);
        push(&mut self.kept, block);
        if self.guided {
            // The prediction of the step before against what `inner` took away
            // of it. Not against the microphone: a voice and its return can
            // cancel each other there.
            let end = self.mic.len() - HOP;
            let mic = self.mic[end - HOP..end].to_vec();
            let taken = less(&mic, block);
            if self.got_worse(&mic, &taken, &less(&taken, &self.back_before)) {
                back.fill(0.0);
            }
            self.back_before.copy_from_slice(&back);
        }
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
                self.learner.learn(&taken, &sent);
            } else {
                let mic = whiten(&self.mic[HOP..], &a);
                self.learner.learn(&mic, &whiten(&self.sent[HOP..], &a));
            }
            self.way.replace(&self.next);
            self.next = self.learner.taps();
        }
        if self.learner.s.shift != 0.0 {
            self.shift.process(block);
        }
        push(&mut self.sent, block);
    }

    fn shift_hz(&self) -> f32 {
        self.learner.s.shift + self.inner.shift_hz()
    }

    fn reset(&mut self) {
        self.inner.reset();
        self.shift.reset();
        self.learner.forget();
        self.next.fill(0.0);
        self.way = PartitionedFir::new(&vec![0.0; self.learner.s.taps], HOP);
        for h in [
            &mut self.mic,
            &mut self.kept,
            &mut self.sent,
            &mut self.clean,
            &mut self.back_before,
        ] {
            h.fill(0.0);
        }
        (self.fresh, self.heard, self.before, self.after) = (0, 0.0, 0.0, 0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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

    #[test]
    fn a_shift_inside_is_told_to_the_score() {
        let inside = crate::filter::PlainShift::new(3.0);
        let p = Canceller::new(inside, Settings::default());
        assert_eq!(p.shift_hz(), 3.0);
    }

    #[test]
    fn a_whitened_tone_is_nearly_gone() {
        let x: Vec<f32> = (0..2048).map(|n| (n as f32 * 0.07).sin()).collect();
        let y = whiten(&x, &whitener(&x[..LOOK]));
        assert!(rms(&y) < 0.05 * rms(&x));
    }
}
