//! Expects what the PA sends back and hands it to the network, which decides
//! how much of it to take away. In turn it learns only from what the network
//! took away, so that a held note is not mistaken for its own return.
//!
//! The way output -> PA -> hall -> microphone is learned by a Kalman filter in
//! the frequency domain (Enzner and Vary 2006; Kuech et al. 2014) on signals
//! whitened by a linear prediction of the voice (Spriet et al. 2005).
//! `training/dfbtrain/canceller.py` is the same thing for training.
//!
//! A look at a block of four steps is more work than one step may take, so it
//! is cut into pieces and done over the four steps until the next one.

use crate::{Fault, PairGain, Stft};
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};
use std::sync::Arc;

/// Steps between two looks.
const STEPS: usize = 4;
/// Blocks of the learned way: 256 ms.
const PARTS: usize = 48;
/// Order of the voice's linear prediction, and the steps it is made from.
const ORDER: usize = 32;
const LOOK_STEPS: usize = 16;
/// How much of the way is trusted to stay the same from block to block.
const STAYS: f32 = 0.9995;
/// Uncertainty at the start.
const OPEN: f32 = 0.01;
/// Numbers below this are nothing. Without it silence would end in the
/// smallest numbers a processor knows, which are slow to work with.
const NOTHING: f32 = 1e-25;

/// Forward and back, with their memory.
struct Fourier {
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    time: Vec<f32>,
    spectrum: Vec<Complex32>,
    scratch_f: Vec<Complex32>,
    scratch_i: Vec<Complex32>,
}

impl Fourier {
    fn new(size: usize) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let (forward, inverse) = (
            planner.plan_fft_forward(size),
            planner.plan_fft_inverse(size),
        );
        Self {
            time: vec![0.0; size],
            spectrum: forward.make_output_vec(),
            scratch_f: forward.make_scratch_vec(),
            scratch_i: inverse.make_scratch_vec(),
            forward,
            inverse,
        }
    }

    /// From `time` to `out`; `time` is used up.
    fn there(&mut self, out: &mut [Complex32]) {
        self.forward
            .process_with_scratch(&mut self.time, out, &mut self.scratch_f)
            .expect("buffer sizes come from the plan");
    }

    /// From `spectrum` to `time`; `spectrum` is used up. Not scaled.
    fn back(&mut self) {
        let last = self.spectrum.len() - 1;
        self.spectrum[0].im = 0.0;
        self.spectrum[last].im = 0.0;
        self.inverse
            .process_with_scratch(&mut self.spectrum, &mut self.time, &mut self.scratch_i)
            .expect("buffer sizes come from the plan");
    }
}

/// Convolution with the learned way, step by step and without delay.
struct Convolver {
    hop: usize,
    fourier: Fourier,
    /// Spectra of the way, one per step of it, and of the past sound, a ring.
    way: Vec<Complex32>,
    past: Vec<Complex32>,
    newest: usize,
    input: Vec<f32>,
}

impl Convolver {
    fn new(hop: usize) -> Self {
        let size = PARTS * STEPS * (hop + 1);
        Self {
            hop,
            fourier: Fourier::new(2 * hop),
            way: vec![Complex32::default(); size],
            past: vec![Complex32::default(); size],
            newest: 0,
            input: vec![0.0; 2 * hop],
        }
    }

    fn push(&mut self, sent: &[f32], out: &mut [f32]) {
        let (hop, bins, count) = (self.hop, self.hop + 1, PARTS * STEPS);
        self.input.copy_within(hop.., 0);
        self.input[hop..].copy_from_slice(sent);
        self.fourier.time.copy_from_slice(&self.input);
        self.newest = (self.newest + count - 1) % count;
        self.fourier
            .there(&mut self.past[self.newest * bins..(self.newest + 1) * bins]);
        self.fourier.spectrum.fill(Complex32::default());
        // The ring from the newest on, then its other end.
        let (late, early) = self.past.split_at(self.newest * bins);
        let past = early.chunks_exact(bins).chain(late.chunks_exact(bins));
        for (way, past) in self.way.chunks_exact(bins).zip(past) {
            for ((s, a), b) in self.fourier.spectrum.iter_mut().zip(way).zip(past) {
                *s += a * b;
            }
        }
        self.fourier.back();
        out.copy_from_slice(&self.fourier.time[hop..]);
    }
}

struct Learner {
    hop: usize,
    block: usize,
    whole: Fourier,
    step: Fourier,
    look: Vec<f32>,
    /// The next piece of work; `PIECES` when all is done.
    piece: usize,
    /// The signals of this look, frozen: what the network took away, what was
    /// sent, and the voice without its return.
    taken: Vec<f32>,
    sent: Vec<f32>,
    clean: Vec<f32>,
    /// Whitened.
    sent_white: Vec<f32>,
    /// Coefficients that turn the voice into noise, the oldest sample first.
    whitener: [f32; ORDER + 1],
    /// Spectra of the sent sound, the way and its uncertainty, by part.
    x: Vec<Complex32>,
    way: Vec<Complex32>,
    doubt: Vec<f32>,
    /// Smoothed power of what is left after the prediction.
    rest: Vec<f32>,
    left: Vec<Complex32>,
    noise: Vec<f32>,
    /// The way ready for the convolver.
    next: Vec<Complex32>,
}

/// One for the whitener, one for each block of the sent sound, one for what is
/// left, one for each part of the way.
const PIECES: usize = 1 + (PARTS + 1) + 1 + PARTS;

impl Learner {
    fn new(hop: usize) -> Self {
        let block = STEPS * hop;
        let look = LOOK_STEPS * hop;
        let bins = block + 1;
        Self {
            hop,
            block,
            whole: Fourier::new(2 * block),
            step: Fourier::new(2 * hop),
            look: (0..look)
                .map(|k| 0.5 - 0.5 * (std::f32::consts::TAU * k as f32 / look as f32).cos())
                .collect(),
            piece: PIECES,
            taken: vec![0.0; block + ORDER],
            sent: vec![0.0; (PARTS + 1) * block + ORDER],
            clean: vec![0.0; look],
            sent_white: vec![0.0; (PARTS + 1) * block],
            whitener: [0.0; ORDER + 1],
            x: vec![Complex32::default(); PARTS * bins],
            way: vec![Complex32::default(); PARTS * bins],
            doubt: vec![OPEN; PARTS * bins],
            rest: vec![0.0; bins],
            left: vec![Complex32::default(); bins],
            noise: vec![0.0; bins],
            next: vec![Complex32::default(); PARTS * STEPS * (hop + 1)],
        }
    }

    fn forget(&mut self) {
        self.piece = PIECES;
        self.way.fill(Complex32::default());
        self.next.fill(Complex32::default());
        self.doubt.fill(OPEN);
        self.rest.fill(0.0);
    }

    /// A quarter of the work.
    fn work(&mut self) {
        for _ in 0..PIECES.div_ceil(STEPS) {
            match self.piece {
                0 => self.find_whitener(),
                p if p <= PARTS + 1 => self.hear_sent(PARTS + 1 - p),
                p if p == PARTS + 2 => self.compare(),
                p if p < PIECES => self.improve(p - PARTS - 3),
                _ => return,
            }
            self.piece += 1;
        }
    }

    /// Levinson and Durbin.
    fn find_whitener(&mut self) {
        for (v, w) in self.clean.iter_mut().zip(&self.look) {
            *v *= w;
        }
        let mut r = [0.0f32; ORDER + 1];
        for (lag, r) in r.iter_mut().enumerate() {
            *r = dot(&self.clean[..self.clean.len() - lag], &self.clean[lag..]);
        }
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
                a = old;
                break;
            }
        }
        a.reverse();
        self.whitener = a;
    }

    /// Whitens block `b` of the sent sound, counted back from the newest, and
    /// makes the spectrum of part `b`, which also needs the block before it.
    fn hear_sent(&mut self, b: usize) {
        let block = self.block;
        let at = (PARTS - b) * block;
        for (k, o) in self.sent_white[at..at + block].iter_mut().enumerate() {
            *o = dot(&self.whitener, &self.sent[at + k..at + k + ORDER + 1]);
        }
        if b < PARTS {
            self.whole
                .time
                .copy_from_slice(&self.sent_white[at - block..at + block]);
            self.whole
                .there(&mut self.x[b * (block + 1)..(b + 1) * (block + 1)]);
        }
    }

    /// What is left of the return after the prediction, and how far to trust it.
    fn compare(&mut self) {
        let (block, bins) = (self.block, self.block + 1);
        self.whole.spectrum.fill(Complex32::default());
        for (w, x) in self.way.chunks_exact(bins).zip(self.x.chunks_exact(bins)) {
            for ((s, w), x) in self.whole.spectrum.iter_mut().zip(w).zip(x) {
                *s += w * x;
            }
        }
        self.whole.back();
        let scale = 1.0 / (2 * block) as f32;
        let (first, second) = self.whole.time.split_at_mut(block);
        first.fill(0.0);
        for (k, v) in second.iter_mut().enumerate() {
            *v = dot(&self.whitener, &self.taken[k..k + ORDER + 1]) - *v * scale;
        }
        self.whole.there(&mut self.left);
        for ((r, l), n) in self.rest.iter_mut().zip(&self.left).zip(&mut self.noise) {
            *r += 0.3 * (l.norm_sqr() - *r);
            if *r < NOTHING {
                *r = 0.0;
            }
            *n = 2.0 * *r + 1e-9;
        }
        // What the doubt about the way makes of the sent sound.
        for (d, x) in self.doubt.chunks_exact(bins).zip(self.x.chunks_exact(bins)) {
            for ((n, d), x) in self.noise.iter_mut().zip(d).zip(x) {
                *n += 0.5 * d * x.norm_sqr();
            }
        }
    }

    /// Improves part `p` of the way and makes it ready for the convolver.
    fn improve(&mut self, p: usize) {
        let (hop, block, bins) = (self.hop, self.block, self.block + 1);
        let part = p * bins..(p + 1) * bins;
        let (way, x) = (&mut self.way[part.clone()], &self.x[part.clone()]);
        let doubt = &mut self.doubt[part];
        let keep = STAYS * STAYS;
        for k in 0..bins {
            let step = doubt[k] / self.noise[k];
            way[k] += step * x[k].conj() * self.left[k];
            let d = (1.0 - 0.5 * step * x[k].norm_sqr()).max(0.0) * doubt[k];
            doubt[k] = keep * d + (1.0 - keep) * (way[k].norm_sqr() + 1e-5);
        }
        // A part is only one block long.
        self.whole.spectrum.copy_from_slice(way);
        self.whole.back();
        let scale = 1.0 / (2 * block) as f32;
        let (taps, rest) = self.whole.time.split_at_mut(block);
        rest.fill(0.0);
        for t in &mut *taps {
            *t *= scale;
            if t.abs() < NOTHING {
                *t = 0.0;
            }
        }
        let next = &mut self.next[p * STEPS * (hop + 1)..(p + 1) * STEPS * (hop + 1)];
        let scale = 1.0 / (2 * hop) as f32;
        for (taps, out) in taps.chunks_exact(hop).zip(next.chunks_exact_mut(hop + 1)) {
            let (first, second) = self.step.time.split_at_mut(hop);
            for (f, t) in first.iter_mut().zip(taps) {
                *f = t * scale;
            }
            second.fill(0.0);
            self.step.there(out);
        }
        self.whole.there(way);
    }
}

/// In lanes, which the compiler turns into vector instructions.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 8;
    let (a, a_rest) = a.as_chunks::<LANES>();
    let (b, b_rest) = b.as_chunks::<LANES>();
    let mut sums = [0.0f32; LANES];
    for (a, b) in a.iter().zip(b) {
        for ((s, a), b) in sums.iter_mut().zip(a).zip(b) {
            *s = a.mul_add(*b, *s);
        }
    }
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f32>() + rest
}

fn push(history: &mut [f32], block: &[f32]) {
    history.copy_within(block.len().., 0);
    let at = history.len() - block.len();
    history[at..].copy_from_slice(block);
}

fn power(x: &[f32]) -> f32 {
    dot(x, x)
}

/// The network with the expected return as its second input.
pub struct Canceller<G> {
    stft: Stft<G>,
    convolver: Convolver,
    learner: Learner,
    /// Histories, the newest last: microphone, what the network let through
    /// (one step late), output, microphone without the expected return.
    mic: Vec<f32>,
    kept: Vec<f32>,
    sent: Vec<f32>,
    clean: Vec<f32>,
    back: Vec<f32>,
    without: Vec<f32>,
    /// Steps since the last look.
    fresh: usize,
    /// Smoothed power of the microphone and of what the prediction leaves.
    before: f32,
    after: f32,
}

impl<G: PairGain> Canceller<G> {
    pub fn new(n_fft: usize, hop: usize, gain: G) -> Self {
        let learner = Learner::new(hop);
        Self {
            stft: Stft::new(n_fft, hop, gain),
            convolver: Convolver::new(hop),
            mic: vec![0.0; learner.taken.len() + hop],
            kept: vec![0.0; learner.taken.len()],
            sent: vec![0.0; learner.sent.len() + hop],
            clean: vec![0.0; learner.clean.len()],
            back: vec![0.0; hop],
            without: vec![0.0; hop],
            fresh: 0,
            before: 0.0,
            after: 0.0,
            learner,
        }
    }

    /// One step in place, as `Stft::process_hop`.
    pub fn process_hop(&mut self, block: &mut [f32]) -> Fault {
        let hop = self.back.len();
        assert_eq!(block.len(), hop, "one step is {hop} samples");
        let good = block.iter().all(|v| v.is_finite());
        if !good {
            // One bad sample must not reach what is learned.
            block.fill(0.0);
        }
        push(&mut self.mic, block);
        // Nothing comes back sooner than one step after it was sent.
        let newest = self.sent.len() - hop;
        self.convolver.push(&self.sent[newest..], &mut self.back);
        for ((o, m), b) in self.without.iter_mut().zip(&*block).zip(&self.back) {
            *o = m - b;
        }
        self.before += 0.05 * (power(block) - self.before) + NOTHING;
        self.after += 0.05 * (power(&self.without) - self.after) + NOTHING;
        // The prediction makes it worse, or is no number: the way has changed.
        if self.after > 2.0 * self.before || !self.after.is_finite() {
            self.forget();
            self.after = self.before;
            self.back.fill(0.0);
            self.without.copy_from_slice(block);
        }
        push(&mut self.clean, &self.without);
        let fault = self.stft.process_hop_with(block, &self.back);
        push(&mut self.kept, block);
        self.fresh += 1;
        if self.fresh == STEPS {
            self.fresh = 0;
            self.look();
        }
        self.learner.work();
        if !good {
            block.fill(0.0);
        }
        // What really goes out, also when it is silence after a fault.
        push(&mut self.sent, block);
        if good { fault } else { Fault::Input }
    }

    /// Takes the way from the last look into use and starts the next look.
    fn look(&mut self) {
        let l = &mut self.learner;
        std::mem::swap(&mut self.convolver.way, &mut l.next);
        // Everything one step back, where the network's answer is.
        for ((t, m), k) in l.taken.iter_mut().zip(&self.mic).zip(&self.kept) {
            *t = m - k;
        }
        l.sent
            .copy_from_slice(&self.sent[..self.sent.len() - self.back.len()]);
        l.clean.copy_from_slice(&self.clean);
        l.piece = 0;
    }

    fn forget(&mut self) {
        self.learner.forget();
        self.convolver.way.fill(Complex32::default());
    }

    pub fn reset(&mut self) {
        self.stft.reset();
        self.forget();
        self.convolver.past.fill(Complex32::default());
        self.convolver.input.fill(0.0);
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
