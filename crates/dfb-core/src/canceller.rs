//! Expects what the PA sends back and hands it to the network, which decides
//! how much of it to take away. In turn it learns only from what the network
//! took away, so that a held note is not mistaken for its own return.
//!
//! The way output -> PA -> hall -> microphone is learned by a Kalman filter in
//! the frequency domain (Enzner and Vary 2006; Kuech et al. 2014) on signals
//! whitened by a linear prediction of the voice (Spriet et al. 2005).
//! `training/dfbtrain/canceller.py` is the same thing for training.
//!
//! What the PA plays is the own output, or, when the host has it, all that goes
//! to the loudspeakers, with the own sound in it. Then music does not disturb
//! the learning any more, it teaches the hall before the first word.
//!
//! A look at a block of four steps is more work than one step may take, so it
//! is cut into pieces and done over the four steps until the next one.

use crate::{
    Fault, HowlFilter, LoadError, Network, PairGain, Shift, Stft, network::bad, stft::is_sound,
};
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
/// A mistake of the prediction counts only when it is more than this part of
/// the microphone's power. Else a pause, when the network takes nothing away,
/// makes every prediction look wrong.
const AUDIBLE: f32 = 0.01;
/// A microphone is switched off when it is quieter than -100 dBFS and 20 dB
/// below what must come back from the PA. A live one gets as quiet as -95 dBFS.
/// The training and the benchmark know no microphone that is switched off.
const OFF: f32 = 1e-10;
/// With the sound of the PA it is off below -100 dBFS whatever is expected, for
/// before the first songs nothing is, and also when it hisses 50 dB below what
/// the PA plays: in a hall the two are about as loud.
const DEAF: f32 = 1e-5;
const FAR_BELOW: f32 = 0.01;
/// The first sound of the PA is the first sample of the way that is not more than 14 dB below the loudest one.
/// What was learned by chance before it is quieter.
const FIRST: f32 = 0.2;
/// Numbers below this are nothing. Without it silence would end in the
/// smallest numbers a processor knows, which are slow to work with.
const NOTHING: f32 = 1e-25;
/// Largest change of amount and level in one step of 1.33 ms: from nothing to all in 20 ms.
const BLEND_STEP: f32 = 1.0 / 15.0;
/// 12 dB lower, until somebody sets it.
const FALLBACK: f32 = 0.251_188_64;
/// With less of everything taken away than this a cut takes less than 6 dB. A howl may not fall from that, and
/// would be remembered as a held note.
const CUTS_FROM: f32 = 0.5;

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
    /// So many samples at the beginning of the way stay empty: no loudspeaker is heard that soon.
    empty: usize,
    /// The loudest sample of each part of the way, and the first one that is not far below the loudest of all.
    loudest: [f32; PARTS],
    first: [Option<usize>; PARTS],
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
            empty: 0,
            loudest: [0.0; PARTS],
            first: [None; PARTS],
        }
    }

    fn forget(&mut self) {
        self.piece = PIECES;
        self.way.fill(Complex32::default());
        self.next.fill(Complex32::default());
        self.doubt.fill(OPEN);
        self.rest.fill(0.0);
        self.loudest.fill(0.0);
        self.first.fill(None);
    }

    /// The way stays empty before this sample. What was held empty until now is not known.
    fn begin_at(&mut self, empty: usize) {
        if empty < self.empty {
            let parts = empty / self.block..self.empty.div_ceil(self.block).min(PARTS);
            let bins = self.block + 1;
            self.doubt[parts.start * bins..parts.end * bins].fill(OPEN);
        }
        self.empty = empty;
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
        let empty = self.empty.saturating_sub(p * block).min(block);
        taps[..empty].fill(0.0);
        for t in &mut *taps {
            *t *= scale;
            if t.abs() < NOTHING {
                *t = 0.0;
            }
        }
        self.loudest[p] = taps.iter().fold(0.0, |most, t| t.abs().max(most));
        let heard = FIRST * self.loudest.iter().fold(0.0, |most: f32, l| l.max(most));
        self.first[p] = taps
            .iter()
            .position(|t| t.abs() > heard)
            .map(|t| p * block + t);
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
    /// Steps until the microphone's silence is out of sight.
    off: usize,
    /// The prediction of the step before.
    back_before: Vec<f32>,
    /// Cuts out a howl that the network takes for a held note.
    howls: Option<HowlFilter>,
    /// Amount and level: what they are now and what they are to become. The first setting holds at once.
    blend: [f32; 2],
    wanted: [f32; 2],
    begun: bool,
    /// How loud the microphone goes out when the network fails.
    fallback: f32,
    /// What is made now goes out one step later, after this.
    waits: Vec<f32>,
    late: bool,
    /// What goes out may be moved by a few hertz.
    shift: Option<Shift>,
    /// Whether the way was learned from what the PA gets, not from the own output.
    from_pa: bool,
    /// Energy of the loudest step of what was sent, fading as fast as the way.
    played: f32,
    /// Smoothed power of the microphone, of what the network took away, and of
    /// what the prediction missed of it.
    heard: f32,
    taken: f32,
    wrong: f32,
}

impl Canceller<Network> {
    /// The canceller with the network of a weights file, at its own rate.
    /// Refuses one that does not hear the return: it would trust no
    /// prediction, and nothing would be cancelled.
    pub fn load(weights: &[u8]) -> Result<Self, LoadError> {
        let net = Network::load(weights)?;
        if !net.hears_return() {
            return Err(bad("this network does not hear the return"));
        }
        let (window, hop) = net.window();
        Ok(Self::new(window, hop, net))
    }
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
            off: 0,
            back_before: vec![0.0; hop],
            howls: None,
            blend: [1.0; 2],
            wanted: [1.0; 2],
            begun: false,
            fallback: FALLBACK,
            waits: vec![0.0; hop],
            late: false,
            shift: None,
            from_pa: false,
            played: 0.0,
            heard: 0.0,
            taken: 0.0,
            wrong: 0.0,
            learner,
        }
    }

    /// Whether howls that the network leaves alone are cut out.
    pub fn cut_howls(&mut self, on: bool) {
        self.howls = on.then(|| HowlFilter::new(self.back.len()));
    }

    /// The frequency (Hz) of a howl that the last step has made sure of.
    pub fn caught(&self) -> Option<f32> {
        self.howls.as_ref().and_then(HowlFilter::caught)
    }

    /// What it expected in the last step to come back from the hall.
    pub fn back(&self) -> &[f32] {
        &self.back
    }

    /// How soon a loudspeaker can be heard at all, in samples from what goes out (or from the PA's sound, see
    /// [`Self::process_hop_with`]) to the microphone. What comes sooner is not learned: with the PA's sound it is
    /// the stage itself, which is to stay as it is, without it only chance.
    pub fn heard_after(&mut self, samples: usize) {
        // The first sample of the way is one step old.
        self.learner
            .begin_at(samples.saturating_sub(self.back.len()));
    }

    /// How soon the PA is really heard: samples as in [`Self::heard_after`]. Nothing while the way explains less than
    /// half of what is taken away, and nothing when the way begins right where it may: the PA is heard sooner then,
    /// or what is there is chance.
    pub fn first_heard(&self) -> Option<usize> {
        let first = *self.learner.first.iter().flatten().next()?;
        let known = self.wrong < 0.5 * self.taken && first > self.learner.empty;
        known.then_some(first + self.back.len())
    }

    /// Moves everything that goes out by `hz`; 0 for not at all.
    pub fn shift(&mut self, hz: f32) {
        self.shift = (hz != 0.0).then(|| Shift::new(hz, self.back.len()));
    }

    /// How much of what the network and the cuts take away is really taken (0 for nothing, 1 for all of it),
    /// and how loud everything goes out. A new setting is reached within 20 ms.
    pub fn blend(&mut self, amount: f32, level: f32) {
        self.wanted = [amount.clamp(0.0, 1.0), level.clamp(0.0, 1.0)];
        if !self.begun {
            self.blend = self.wanted;
        }
    }

    /// How loud the microphone goes out when the network fails. Silence would lose the preacher, and at
    /// full level it could howl.
    pub fn fallback(&mut self, level: f32) {
        self.fallback = level.clamp(0.0, 1.0);
    }

    /// From now on everything goes out one step later than it is made: the host's blocks are no whole
    /// steps any more. `first` is what goes out in the meantime.
    pub fn late(&mut self, first: &[f32]) {
        self.waits.copy_from_slice(first);
        self.late = true;
    }

    /// After a break in the sound. What was under way is gone, what was learned of the hall stays.
    pub fn pause(&mut self) {
        self.stft.reset();
        if let Some(howls) = &mut self.howls {
            howls.reset();
        }
        if let Some(shift) = &mut self.shift {
            shift.reset();
        }
        // A look that is under way has lost its sound.
        self.learner.piece = PIECES;
        self.learner.next.copy_from_slice(&self.convolver.way);
        self.convolver.past.fill(Complex32::default());
        self.convolver.input.fill(0.0);
        for h in [
            &mut self.mic,
            &mut self.kept,
            &mut self.sent,
            &mut self.clean,
            &mut self.back,
            &mut self.back_before,
        ] {
            h.fill(0.0);
        }
        (self.fresh, self.off) = (0, 0);
        (self.played, self.heard, self.taken, self.wrong) = (0.0, 0.0, 0.0, 0.0);
        (self.begun, self.late) = (false, false);
    }

    /// Between what came in one step ago and what is left of it. When the network `failed`, the block is the
    /// lowered microphone, and none of the full one comes on top.
    fn mix(&mut self, block: &mut [f32], failed: bool) {
        const ALL: [f32; 2] = [1.0, 1.0];
        let from = self.blend;
        if from == ALL && self.wanted == ALL {
            return;
        }
        for (now, wanted) in self.blend.iter_mut().zip(self.wanted) {
            *now += (wanted - *now).clamp(-BLEND_STEP, BLEND_STEP);
        }
        let hop = block.len();
        let late = &self.mic[self.mic.len() - 2 * hop..];
        for (k, (b, m)) in block.iter_mut().zip(late).enumerate() {
            let t = (k + 1) as f32 / hop as f32;
            let [mut amount, level] =
                std::array::from_fn(|i| from[i] + t * (self.blend[i] - from[i]));
            if failed && amount > 0.0 {
                amount = 1.0;
            }
            *b = level * (m + amount * (*b - m));
        }
    }

    /// One step in place, as `Stft::process_hop`.
    pub fn process_hop(&mut self, block: &mut [f32]) -> Fault {
        self.process_hop_with(block, None)
    }

    /// As `process_hop`, with the newest step of all that the PA plays, the own sound in it. It takes the place
    /// of the own output. It should be about as loud as that: 20 dB below it the hall is learned more slowly.
    pub fn process_hop_with(&mut self, block: &mut [f32], pa: Option<&[f32]>) -> Fault {
        let hop = self.back.len();
        assert_eq!(block.len(), hop, "one step is {hop} samples");
        if pa.is_some() != self.from_pa {
            // The way from the one is not the way from the other.
            self.from_pa = pa.is_some();
            self.forget();
        }
        if let Some(pa) = pa {
            let newest = self.sent.len() - hop;
            let good = pa.iter().all(|v| is_sound(*v));
            for (s, v) in self.sent[newest..].iter_mut().zip(pa) {
                *s = if good { *v } else { 0.0 };
            }
        }
        self.begun = true;
        let good = block.iter().all(|v| is_sound(*v));
        if !good {
            // One bad sample must not reach what is learned.
            block.fill(0.0);
        }
        self.expect(block);
        let fault = self.stft.process_hop_with(block, &self.back);
        if fault == Fault::Gain {
            let late = &self.mic[self.mic.len() - 2 * hop..];
            (block.iter_mut().zip(late)).for_each(|(b, m)| *b = self.fallback * m);
        }
        if let Some(howls) = &mut self.howls {
            if self.blend[0] < CUTS_FROM {
                howls.reset();
            } else {
                howls.process(&self.mic[self.mic.len() - hop..], block);
            }
        }
        // It learns from what the network and the cuts did, not from what is done to it afterwards.
        self.learn_from(block);
        self.mix(block, fault == Fault::Gain);
        if let Some(shift) = &mut self.shift {
            shift.process(block);
        }
        if !good {
            block.fill(0.0);
        }
        // What really goes out, also when it is silence after a fault.
        self.goes_out(block);
        if good { fault } else { Fault::Input }
    }

    fn goes_out(&mut self, block: &[f32]) {
        if self.late {
            push(&mut self.sent, &self.waits);
            self.waits.copy_from_slice(block);
        } else {
            push(&mut self.sent, block);
        }
    }

    /// Makes `back`, the part of this step that is expected to be the return.
    fn expect(&mut self, block: &[f32]) {
        push(&mut self.mic, block);
        // Nothing comes back sooner than one step after it was sent.
        let newest = self.sent.len() - block.len();
        self.convolver.push(&self.sent[newest..], &mut self.back);
        let heard = dot(block, block);
        // As long as the way is, the PA is still heard.
        self.played = dot(&self.sent[newest..], &self.sent[newest..])
            .max(self.played * (1.0 - 1.0 / (PARTS * STEPS) as f32));
        let below_back = heard < FAR_BELOW * dot(&self.back, &self.back);
        let silent = heard < OFF * block.len() as f32;
        // The own output is silent when the microphone is, the PA is not.
        let deaf = self.from_pa && (silent || heard < DEAF * self.played);
        let off = silent && below_back || deaf;
        if off {
            // A look goes this many steps back.
            self.off = STEPS + 2;
        }
        if off && below_back {
            // Nothing can be taken away from nothing: it would go to the PA.
            self.back.fill(0.0);
        }
        for ((o, m), b) in self.without.iter_mut().zip(block).zip(&self.back) {
            *o = m - b;
        }
        push(&mut self.clean, &self.without);
    }

    /// `kept` is what the network let through, one step late.
    fn learn_from(&mut self, kept: &[f32]) {
        push(&mut self.kept, kept);
        // The prediction of the step before against what the network took away
        // of it. Not against the microphone: a voice and its return can cancel
        // each other there, and the right prediction would look wrong.
        let step = self.mic.len() - 2 * kept.len()..;
        let (mut heard, mut taken, mut wrong) = (0.0, 0.0, 0.0);
        for ((m, k), b) in self.mic[step].iter().zip(kept).zip(&self.back_before) {
            heard += m * m;
            taken += (m - k).powi(2);
            wrong += (m - k - b).powi(2);
        }
        self.back_before.copy_from_slice(&self.back);
        self.heard += 0.05 * (heard - self.heard) + NOTHING;
        self.taken += 0.05 * (taken - self.taken) + NOTHING;
        self.wrong += 0.05 * (wrong - self.wrong) + NOTHING;
        // Worse than no prediction, or no number: the way has changed.
        let limit = 2.0 * self.taken + AUDIBLE * self.heard;
        if self.wrong > limit || !self.wrong.is_finite() {
            self.forget();
            self.wrong = self.taken;
        }
        self.fresh += 1;
        if self.fresh == STEPS {
            self.fresh = 0;
            // It would learn that the hall has gone silent.
            if self.off == 0 {
                self.look();
            }
        }
        self.off = self.off.saturating_sub(1);
        self.learner.work();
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
        self.back.fill(0.0);
        self.back_before.fill(0.0);
    }

    /// As new: another microphone or another hall.
    pub fn reset(&mut self) {
        self.forget();
        self.pause();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FrameGain;

    fn power(x: &[f32]) -> f32 {
        dot(x, x)
    }

    struct Unused;
    impl FrameGain for Unused {
        fn gains(&mut self, _: &[f32], _: &mut [f32]) {}
        fn reset(&mut self) {}
    }
    impl PairGain for Unused {
        fn gains_and_shares(&mut self, _: &[f32], _: &[f32], _: &mut [f32], _: &mut [f32]) {}
    }

    fn noise(len: usize, mut s: u32) -> Vec<f32> {
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// The same sound at 96 kHz.
    fn twice(x: &[f32]) -> Vec<f32> {
        let half: Vec<f32> = (-16..16)
            .map(|k| {
                let t = std::f32::consts::PI * (k as f32 + 0.5);
                t.sin() / t * (t / 32.0).cos().powi(2)
            })
            .collect();
        (0..x.len() * 2)
            .map(|n| {
                if n % 2 == 0 {
                    return x[n / 2];
                }
                let at = |k: usize| (n / 2 + k).checked_sub(15).and_then(|i| x.get(i));
                (0..32).map(|k| half[k] * at(k).unwrap_or(&0.0)).sum()
            })
            .collect()
    }

    /// Syllables of a voice: overtones that glide, and hiss.
    fn voice(len: usize) -> Vec<f32> {
        let hiss = noise(len, 5);
        let mut phase = 0.0f32;
        (0..len)
            .map(|n| {
                let t = n as f32 / 48_000.0;
                phase = (phase + 150.0 * (1.0 + 0.3 * (t * 4.0).sin()) / 48_000.0).fract();
                let tones: f32 = (1..40)
                    .map(|k| (std::f32::consts::TAU * phase * k as f32).sin() / k as f32)
                    .sum();
                let loud = (t * 9.0).sin().max(0.0);
                (tones * loud + 0.05 * hiss[n]) * 0.05
            })
            .collect()
    }

    /// In the pauses the noise of the stage is all that is left.
    fn voice_with_pauses(len: usize) -> Vec<f32> {
        let mut voice = voice(len);
        for part in voice.chunks_mut(36_000) {
            let pause = part.len().min(18_000);
            part[..pause].iter_mut().for_each(|v| *v *= 1e-2);
        }
        voice
    }

    /// How far below the return the error of the prediction ends up, dB, when
    /// the network is right about what the voice is. Read in the last quarter.
    /// The rooms follow each other in equal parts of the time.
    fn learned_db(voice: &[f32], rooms: &[&[f32]], hop: usize) -> f32 {
        learned_from_db(voice, rooms, hop, 0..0, voice.len() / 4 * 3)
    }

    /// The microphone is switched off in `muted`; read from `from` on (samples).
    fn learned_from_db(
        voice: &[f32],
        rooms: &[&[f32]],
        hop: usize,
        muted: std::ops::Range<usize>,
        from: usize,
    ) -> f32 {
        Hall {
            rooms,
            muted,
            from,
            ..Hall::default()
        }
        .learned_db(&mut Canceller::new(16 * hop, hop, Unused), voice)
    }

    /// What the PA plays beside the voice, and how the canceller hears it.
    #[derive(Default)]
    struct Hall<'a> {
        rooms: &'a [&'a [f32]],
        muted: std::ops::Range<usize>,
        /// How loud a microphone hisses that is switched off.
        hiss: f32,
        from: usize,
        /// Empty for none.
        music: &'a [f32],
        /// The music reaches the microphone from the stage too, so many samples later and so loud. The network
        /// takes that away, as if the PA had sent it.
        direct: (usize, f32),
        /// The canceller gets all that the PA plays, not only what went out.
        feed: bool,
    }

    impl Hall<'_> {
        fn learned_db(&self, c: &mut Canceller<Unused>, voice: &[f32]) -> f32 {
            let (rooms, hop) = (self.rooms, c.back.len());
            c.from_pa = self.feed;
            let mut hall = Convolver::new(hop);
            let mut fourier = Fourier::new(2 * hop);
            let mut enter = |room: &[f32], hall: &mut Convolver| {
                for (taps, way) in room.chunks(hop).zip(hall.way.chunks_exact_mut(hop + 1)) {
                    fourier.time.fill(0.0);
                    for (t, r) in fourier.time.iter_mut().zip(taps) {
                        *t = r / (2 * hop) as f32;
                    }
                    fourier.there(way);
                }
            };
            let music = |n: usize| self.music.get(n).copied().unwrap_or(0.0);
            let from_stage =
                |n: usize| self.direct.1 * n.checked_sub(self.direct.0).map_or(0.0, music);
            // The voice one step ago, what the PA got one step ago, what returns now.
            let (mut late, mut out, mut ret) = (vec![0.0; hop], vec![0.0; hop], vec![0.0; hop]);
            let (mut all, mut wrong) = (0.0, 1e-20);
            for (k, v) in voice.chunks_exact(hop).enumerate() {
                if (k * hop).is_multiple_of(voice.len() / rooms.len()) {
                    enter(rooms[k * hop * rooms.len() / voice.len()], &mut hall);
                }
                hall.push(&out, &mut ret);
                let off = self.muted.contains(&(k * hop));
                let hiss = noise(hop, k as u32 + 1);
                let mic: Vec<f32> = (v.iter().zip(&ret).enumerate())
                    .map(|(n, (v, r))| {
                        if off {
                            self.hiss * hiss[n]
                        } else {
                            v + from_stage(k * hop + n) + r
                        }
                    })
                    .collect();
                c.expect(&mic);
                if k * hop > self.from {
                    all += power(&ret);
                    wrong += ret
                        .iter()
                        .zip(&c.back)
                        .map(|(r, b)| (r - b).powi(2))
                        .sum::<f32>();
                }
                // The right answer of the network, one step late.
                c.learn_from(&late);
                for (n, (o, l)) in out.iter_mut().zip(&late).enumerate() {
                    *o = l + music(k * hop + n);
                }
                push(&mut c.sent, if self.feed { &out } else { &late });
                // It does not touch a return that nobody can hear.
                let unheard = power(&ret) < 1e-4 * power(v);
                late.copy_from_slice(if unheard || off { &mic } else { v });
            }
            10.0 * (all / wrong).log10()
        }
    }

    /// Not white, as no music is.
    fn music(len: usize) -> Vec<f32> {
        let mut last = 0.0;
        (noise(len, 11).iter())
            .map(|x| {
                last = 0.8 * last + 0.01 * x;
                last
            })
            .collect()
    }

    fn room() -> Vec<f32> {
        noise(9_000, 3)
            .iter()
            .enumerate()
            .map(|(n, r)| r * 0.05 * (-(n as f32) / 2_000.0).exp())
            .collect()
    }

    #[test]
    fn it_learns_at_96_khz_as_well_as_at_48() {
        let (voice, room) = (voice(4 * 48_000), room());
        let low = learned_db(&voice, &[&room], 64);
        let room: Vec<f32> = twice(&room).iter().map(|r| r * 0.5).collect();
        let high = learned_db(&twice(&voice), &[&room], 128);
        println!("learned at 48 kHz {low:.1} dB, at 96 kHz {high:.1} dB");
        assert!(low > 10.0 && high > low - 3.0, "{low} and {high} dB");
    }

    /// A held note whose return arrives upside down: nearly nothing is left of
    /// both in the microphone, but the prediction is right.
    #[test]
    fn a_voice_and_its_return_that_cancel_each_other_are_no_mistake() {
        let mut room = vec![0.0; 3_000];
        room[1_000] = 0.9;
        // One step in the network, one through the air.
        let way = (1_000 + 2 * 64) as f32;
        let mut voice = voice(4 * 48_000);
        for (n, v) in voice[3 * 48_000..].iter_mut().enumerate() {
            *v = 0.05 * (std::f32::consts::TAU * 20.5 / way * n as f32).sin();
        }
        let learned = learned_db(&voice, &[&room], 64);
        assert!(learned > 15.0, "{learned} dB");
    }

    /// When the voice begins, the return of the silence before it is too faint
    /// to be heard. The network takes nothing away and the prediction is a
    /// little more than nothing, which is no mistake.
    #[test]
    fn a_pause_is_no_reason_to_start_again() {
        let voice = voice_with_pauses(6 * 48_000);
        // The loudspeaker is 14 m away.
        let mut far = vec![0.0; 2_000];
        far.extend(room());
        let learned = learned_db(&voice, &[&far], 64);
        println!("learned with pauses {learned:.1} dB");
        assert!(learned > 12.0, "{learned} dB");
    }

    /// Music by the same loudspeakers hides what comes back of the voice, until the canceller hears it as well.
    #[test]
    fn music_from_the_pa_teaches_the_hall_when_it_is_heard() {
        let (voice, room) = (voice(4 * 48_000), room());
        let music = music(voice.len());
        let learned = |feed: bool| {
            let hall = Hall {
                rooms: &[&room],
                from: voice.len() / 4 * 3,
                music: &music,
                feed,
                ..Hall::default()
            };
            hall.learned_db(&mut Canceller::new(1024, 64, Unused), &voice)
        };
        let (deaf, hears) = (learned(false), learned(true));
        println!("beside music: {deaf:.1} dB without the PA's sound, {hears:.1} dB with it");
        assert!(hears > 10.0 && hears > deaf + 6.0, "{deaf}, {hears} dB");
    }

    /// Songs, and then somebody begins to speak: the hall is known at the first word.
    #[test]
    fn the_hall_is_known_before_the_first_word() {
        const WORD: usize = 3 * 48_000;
        let (mut voice, room) = (vec![0.0; WORD], room());
        voice.extend(self::voice(48_000));
        let mut music = music(WORD);
        music.resize(voice.len(), 0.0);
        let hall = Hall {
            rooms: &[&room],
            from: WORD,
            music: &music,
            feed: true,
            ..Hall::default()
        };
        let learned = hall.learned_db(&mut Canceller::new(1024, 64, Unused), &voice);
        println!("in the first second of the voice {learned:.1} dB");
        assert!(learned > 10.0, "{learned} dB");
    }

    /// How well the hall is known one second after the PA can be heard at last. Songs have been playing for `before`
    /// seconds.
    fn after_songs(before: usize, hall: Hall) -> f32 {
        let end = (before + 2) * 48_000;
        // The room is not silent either.
        let quiet: Vec<f32> = noise(end, 7).iter().map(|x| 1e-4 * x).collect();
        let hall = Hall {
            from: (before + 1) * 48_000,
            music: &music(end),
            feed: true,
            ..hall
        };
        hall.learned_db(&mut Canceller::new(1024, 64, Unused), &quiet)
    }

    /// Songs play while the preacher's microphone is still off. It hears nothing of them, and that says nothing about
    /// the hall.
    #[test]
    fn songs_before_the_microphone_is_on_teach_nothing_wrong() {
        let room = room();
        let rooms: &[&[f32]] = &[&room];
        let fresh = after_songs(
            0,
            Hall {
                rooms,
                ..Hall::default()
            },
        );
        // Digital silence, and a receiver that hisses at -97 dBFS, 56 dB below the songs.
        for hiss in [0.0, 2.5e-5] {
            let muted = 0..4 * 48_000;
            let late = after_songs(
                4,
                Hall {
                    rooms,
                    muted,
                    hiss,
                    ..Hall::default()
                },
            );
            println!("just switched on {fresh:.1} dB, after songs with hiss {hiss} {late:.1} dB");
            assert!(late > fresh - 3.0, "{hiss}: {fresh} and {late} dB");
        }
    }

    /// While nobody speaks a drum is heard straight from the stage and by the PA. The first is to stay, and what is
    /// not learned is not expected.
    #[test]
    fn what_comes_sooner_than_any_loudspeaker_is_not_learned() {
        let voice = vec![0.0; 4 * 48_000];
        let mut far = vec![0.0; 900];
        far.extend(room());
        let music = music(voice.len());
        let learned = |samples: usize| {
            let hall = Hall {
                rooms: &[&far],
                from: voice.len() / 4 * 3,
                music: &music,
                direct: (100, 0.5),
                feed: true,
                ..Hall::default()
            };
            let mut c = Canceller::new(1024, 64, Unused);
            c.heard_after(samples);
            let learned = hall.learned_db(&mut c, &voice);
            (learned, c.first_heard())
        };
        let ((any, stage), (late, pa)) = (learned(0), learned(64 + 850));
        println!("the return beside a drum: {any:.1} dB, nothing before the PA {late:.1} dB");
        assert!(late > 10.0 && late > any + 6.0, "{any}, {late} dB");
        // One step in the PA, 900 samples in the air.
        assert_eq!(stage, Some(100));
        assert!(pa.is_some_and(|pa| (964..974).contains(&pa)), "{pa:?}");
    }

    /// Nobody may set the time by a number that was never measured.
    #[test]
    fn when_the_pa_is_heard_is_said_only_when_it_is_known() {
        let (quiet, mut far) = (vec![0.0; 2 * 48_000], vec![0.0; 900]);
        far.extend(room());
        let nothing = vec![0.0; 9_000];
        let music = music(quiet.len());
        let said = |room: &[f32], set: usize| {
            let mut c = Canceller::new(1024, 64, Unused);
            c.heard_after(set);
            let hall = Hall {
                rooms: &[room],
                music: &music,
                feed: true,
                ..Hall::default()
            };
            hall.learned_db(&mut c, &quiet);
            c.first_heard()
        };
        assert!(said(&far, 240).is_some_and(|n| (964..974).contains(&n)));
        assert_eq!(said(&nothing, 240), None);
        // The setting is behind the first sound.
        assert_eq!(said(&far, 1_400), None);
    }

    /// Set too high and lowered while it plays, it finds what it was not allowed to hear as fast as a new one.
    #[test]
    fn a_lower_start_of_the_way_is_learned_at_once() {
        let (room, second) = (room(), 48_000);
        let (quiet, music) = (vec![0.0; 3 * second], music(3 * second));
        let rooms: &[&[f32]] = &[&room];
        let hall = |from: usize| Hall {
            rooms,
            from,
            music: &music,
            feed: true,
            ..Hall::default()
        };
        let mut new = Canceller::new(1024, 64, Unused);
        let fresh = hall(second).learned_db(&mut new, &quiet[..2 * second]);
        let mut c = Canceller::new(1024, 64, Unused);
        c.heard_after(3_000);
        hall(0).learned_db(&mut c, &quiet);
        c.heard_after(0);
        let lowered = hall(second).learned_db(&mut c, &quiet[..2 * second]);
        println!("new {fresh:.1} dB, lowered {lowered:.1} dB");
        assert!(lowered > fresh - 3.0, "{fresh} and {lowered} dB");
    }

    /// The PA that plays nothing else gets what went out, one step ago.
    #[test]
    fn the_own_output_as_the_sound_of_the_pa_changes_nothing() {
        let sound = voice(48_000);
        let (mut alone, mut told) = [0; 2].map(|_| Canceller::new(1024, 64, Trusting)).into();
        let mut last = [0.0; 64];
        for (k, block) in sound.as_chunks::<64>().0.iter().enumerate() {
            let (mut a, mut b) = (*block, *block);
            alone.process_hop(&mut a);
            told.process_hop_with(&mut b, Some(&last));
            assert!(a == b, "step {k}");
            last = b;
        }
        assert!(power(told.back()) > 0.0, "nothing was learned");
    }

    #[test]
    fn the_way_of_the_own_output_is_forgotten_when_the_pa_is_heard() {
        let sound = voice(48_000);
        let mut c = Canceller::new(1024, 64, Trusting);
        for block in sound.as_chunks::<64>().0 {
            c.process_hop(&mut block.clone());
        }
        assert!(power(c.back()) > 0.0, "nothing was learned");
        let mut bad = [0.1; 64];
        bad[3] = f32::NAN;
        c.process_hop_with(&mut [0.01; 64], Some(&bad));
        assert_eq!(power(c.back()), 0.0);
        // A broken sample of the PA is no reason to lose the microphone.
        for _ in 0..200 {
            let fault = c.process_hop_with(&mut [0.01; 64], Some(&bad));
            assert_eq!(fault, Fault::None);
        }
        assert_eq!(power(c.back()), 0.0);
    }

    /// Lets everything through and takes the whole prediction away.
    struct Trusting;
    impl FrameGain for Trusting {
        fn gains(&mut self, _: &[f32], _: &mut [f32]) {}
        fn reset(&mut self) {}
    }
    impl PairGain for Trusting {
        fn gains_and_shares(&mut self, _: &[f32], _: &[f32], g: &mut [f32], s: &mut [f32]) {
            g.fill(1.0);
            s.fill(1.0);
        }
    }

    /// The same gain for everything, and nothing is expected to return.
    struct Takes(f32);
    impl FrameGain for Takes {
        fn gains(&mut self, _: &[f32], _: &mut [f32]) {}
        fn reset(&mut self) {}
    }
    impl PairGain for Takes {
        fn gains_and_shares(&mut self, _: &[f32], _: &[f32], g: &mut [f32], s: &mut [f32]) {
            g.fill(self.0);
            s.fill(0.0);
        }
    }

    /// Only listens.
    struct Listens(Vec<f32>);
    impl FrameGain for Listens {
        fn gains(&mut self, power: &[f32], g: &mut [f32]) {
            self.0.copy_from_slice(power);
            g.fill(1.0);
        }
        fn reset(&mut self) {}
    }

    /// Knows how loud the voice is in each bin and lets as much through. Keeps how loud the return is and how loud it
    /// was expected in 4 to 11 kHz.
    struct Knows {
        voice: Vec<f32>,
        comes: Vec<f32>,
        expected: f32,
    }
    const TOP: std::ops::Range<usize> = 85..235;
    impl FrameGain for Knows {
        fn gains(&mut self, _: &[f32], _: &mut [f32]) {}
        fn reset(&mut self) {}
    }
    impl PairGain for Knows {
        fn gains_and_shares(&mut self, p: &[f32], b: &[f32], g: &mut [f32], s: &mut [f32]) {
            self.expected += b[TOP].iter().sum::<f32>();
            for ((g, p), v) in g.iter_mut().zip(p).zip(&self.voice) {
                *g = (v / (p + 1e-20)).min(1.0).sqrt();
            }
            s.fill(0.0);
        }
    }

    /// Somebody speaks in front of a loudspeaker that brings the voice back 12 ms later, as loud as it is, to a hand
    /// that moves by `cm` back and forth. How far what is expected in the top is from what comes, dB, in the last
    /// three of eight seconds.
    fn expected_from_a_hand_db(cm: f32) -> f32 {
        let turn = std::f32::consts::TAU;
        let any = noise(240, 21);
        // Tones up to 11 kHz, weaker towards the top as in a voice, each with syllables of its own.
        let tones: Vec<[f32; 4]> = (any.as_chunks::<4>().0.iter().enumerate())
            .map(|(k, a)| {
                let hz = 300.0 + 180.0 * k as f32 + 80.0 * a[0];
                [
                    hz,
                    a[1] * 4.0,
                    4.0 + a[2],
                    0.02 / (1.0 + (hz / 1_000.0).powi(2)),
                ]
            })
            .collect();
        let voice = |t: f32| -> f32 {
            if t.max(0.0) % 1.5 > 1.0 {
                return 0.0;
            }
            (tones.iter())
                .map(|[hz, phase, syllables, size]| {
                    let loud = (turn * syllables * t + phase).sin().max(0.0);
                    size * loud * (turn * (hz * t).fract() + phase).sin()
                })
                .sum()
        };
        let mut ears = [0, 1].map(|_| Stft::new(1024, 64, Listens(vec![0.0; 513])));
        let knows = Knows {
            voice: vec![0.0; 513],
            comes: Vec::new(),
            expected: 0.0,
        };
        let mut c = Canceller::new(1024, 64, knows);
        for k in 0..6_000 {
            let at = |n: usize| (k * 64 + n) as f32 / 48_000.0;
            let of = |sound: &dyn Fn(f32) -> f32| -> Vec<f32> {
                (0..64).map(|n| sound(at(n))).collect()
            };
            // What was played one step ago, and that is the voice of one more step before.
            let pa = of(&|t| voice(t - 128.0 / 48_000.0));
            let own = of(&voice);
            let back = of(&|t| {
                let away = 1.4 * cm * (turn * 0.7 * t).sin();
                voice(t - 64.0 / 48_000.0 - 0.012 - away / 34_300.0)
            });
            let mut block: Vec<f32> = own.iter().zip(&back).map(|(v, b)| v + b).collect();
            for (ear, sound) in ears.iter_mut().zip([own, back]) {
                ear.process_hop(&mut sound.clone());
            }
            let knows = c.stft.gain_mut();
            knows.voice.copy_from_slice(&ears[0].gain().0);
            knows.comes.push(ears[1].gain().0[TOP].iter().sum());
            if k == 3_750 {
                knows.expected = 0.0;
                knows.comes.clear();
            }
            assert_eq!(c.process_hop_with(&mut block, Some(&pa)), Fault::None);
        }
        let knows = c.stft.gain();
        10.0 * (knows.expected / knows.comes.iter().sum::<f32>()).log10()
    }

    /// The way of the wave turns by a whole circle within 3.4 cm at 10 kHz, and cannot be learned. How loud the PA
    /// comes back can (it whistled at 6 to 10 kHz in front of the loudspeakers, 27.12.2026).
    #[test]
    fn the_top_is_expected_as_loud_as_it_comes_back_also_in_a_hand_that_moves() {
        let [still, calm, lively] = [0.0, 1.0, 3.0].map(expected_from_a_hand_db);
        println!(
            "expected against what comes: {still:.1} dB on a stand, {calm:.1} and {lively:.1} dB in a hand"
        );
        assert!(still.abs() < 4.0, "on a stand {still} dB");
        assert!(calm.abs() < 4.0, "in a calm hand {calm} dB");
        assert!(lively.abs() < 4.0, "in a lively hand {lively} dB");
    }

    #[test]
    fn a_muted_microphone_sends_nothing() {
        let mut c = Canceller::new(1024, 64, Trusting);
        // A way that gives back twice what was sent, as above the ringing point.
        for way in c.convolver.way.as_chunks_mut::<65>().0.iter_mut().take(20) {
            way.fill(Complex32::new(0.1 / 128.0, 0.0));
        }
        // Before the first look, which would replace that way.
        let sound = noise(64 * (STEPS - 1), 7);
        for block in sound.as_chunks::<64>().0 {
            c.process_hop(&mut block.clone());
        }
        assert!(power(&c.back) > 0.01, "nothing was expected");
        // The answer comes one step late.
        c.process_hop(&mut [0.0; 64]);
        for k in 0..400 {
            let mut block = [0.0; 64];
            c.process_hop(&mut block);
            assert!(
                power(&block).sqrt() < 1e-4,
                "step {k}: {}",
                power(&block).sqrt()
            );
        }
    }

    /// The network lets a steady tone through as a held note, and the canceller learns only from what is
    /// taken away: without the cut neither of them ever ends a howl.
    #[test]
    fn a_howl_that_the_network_leaves_alone_is_learned_from_the_cut() {
        let voice: Vec<f32> = noise(6 * 48_000, 9).iter().map(|v| v * 1e-3).collect();
        let run = |cut: bool| {
            let mut c = Canceller::new(1024, 64, Trusting);
            c.cut_howls(cut);
            let mut hall = std::collections::VecDeque::from(vec![0.0f32; 1_000]);
            // One way back that is loudest around 1000 Hz, 3 dB above the ringing point.
            let (turn, slow) = (std::f32::consts::TAU * 1000.0 / 48_000.0, 0.99f32);
            let size = 1.4 * (1.0 - slow) * 2.0 * turn.sin();
            let mut last = [0.0; 2];
            let mut caught = Vec::new();
            let heard: Vec<f32> = voice
                .as_chunks::<64>()
                .0
                .iter()
                .flat_map(|v| {
                    let mut block = v.map(|v| {
                        let back = hall.pop_front().unwrap() * size
                            + 2.0 * slow * turn.cos() * last[0]
                            - slow * slow * last[1];
                        last = [back, last[0]];
                        v + back
                    });
                    let mic = block;
                    c.process_hop(&mut block);
                    caught.extend(c.caught());
                    hall.extend(block.map(|x| x.clamp(-0.3, 0.3)));
                    mic
                })
                .collect();
            let end = &heard[5 * 48_000..];
            // What it expects to come back is what it has learned from the cut.
            let expected = 10.0 * (power(c.back()) / power(&heard[heard.len() - 64..])).log10();
            (
                10.0 * (power(end) / end.len() as f32).log10(),
                caught,
                expected,
            )
        };
        let ((without, none, _), (with, caught, expected)) = (run(false), run(true));
        assert!(none.is_empty(), "{none:?}");
        assert!(
            !caught.is_empty() && caught.iter().all(|hz| (700.0..1300.0).contains(hz)),
            "{caught:?}"
        );
        assert!((-20.0..10.0).contains(&expected), "{expected} dB come back");
        assert!(without > -25.0, "it does not ring: {without} dB");
        assert!(
            with < without - 30.0,
            "{with} dB, without the cut {without} dB"
        );
    }

    /// A broken driver sends bits, and most of those that are no sound are
    /// numbers all the same. Squared, the largest ones are infinite.
    #[test]
    fn a_number_that_is_no_sound_leaves_nothing_behind() {
        let sound = noise(64 * 600, 5);
        let run = |bad: f32| {
            let mut c = Canceller::new(1024, 64, Trusting);
            let mut all = Vec::new();
            for (k, b) in sound.as_chunks::<64>().0.iter().enumerate() {
                let mut block = b.map(|v| 0.1 * v);
                if k == 200 {
                    block[9] = bad;
                }
                let fault = c.process_hop(&mut block);
                assert_eq!(fault == Fault::Input, k == 200, "{bad}, step {k}");
                assert!(k != 200 || block == [0.0; 64], "{bad}");
                all.extend_from_slice(&block);
                for h in [&c.mic, &c.kept, &c.sent, &c.clean] {
                    assert!(h.iter().all(|v| v.abs() < 2.0), "{bad}, step {k}");
                }
                for average in [c.heard, c.taken, c.wrong] {
                    assert!(average.is_finite(), "{bad}, step {k}");
                }
            }
            all
        };
        let nothing = run(f32::NAN);
        for bad in [f32::INFINITY, 3e19, -1e10, 1e3] {
            assert!(run(bad) == nothing, "{bad} is remembered");
        }
    }

    /// What the engineer sets: how much is taken away, and how loud everything goes out.
    #[test]
    fn switched_off_the_microphone_goes_out_one_step_late_and_lower() {
        let mut c = Canceller::new(1024, 64, Takes(0.0));
        c.blend(0.0, 0.25);
        let sound = noise(64 * 200, 7);
        let mut before = [0.0; 64];
        for (k, b) in sound.as_chunks::<64>().0.iter().enumerate() {
            let mut block = *b;
            c.process_hop(&mut block);
            if k > 50 {
                assert_eq!(block, before.map(|v| 0.25 * v), "step {k}");
                assert_eq!(
                    c.sent[c.sent.len() - 64..],
                    block,
                    "it must know what went out"
                );
            }
            before = *b;
        }
    }

    #[test]
    fn half_the_amount_takes_half_away() {
        let mut c = Canceller::new(1024, 64, Takes(0.2));
        c.blend(0.5, 1.0);
        let sound = noise(64 * 200, 7);
        let mut out = sound.clone();
        for block in out.as_chunks_mut::<64>().0 {
            c.process_hop(block);
        }
        for (o, m) in out[64 * 100..].iter().zip(&sound[64 * 99..]) {
            assert!((o - 0.6 * m).abs() < 1e-4, "{o} of {m}");
        }
    }

    #[test]
    fn a_new_setting_comes_without_a_click() {
        let mut c = Canceller::new(1024, 64, Takes(1.0));
        let tone = |n: usize| (std::f32::consts::TAU * 100.0 / 48_000.0 * n as f32).sin();
        let mut out: Vec<f32> = (0..64 * 400).map(tone).collect();
        for (k, block) in out.as_chunks_mut::<64>().0.iter_mut().enumerate() {
            match k {
                150 => c.blend(1.0, 0.25),
                250 => c.blend(1.0, 1.0),
                _ => {}
            }
            c.process_hop(block);
        }
        // The tone itself moves by 0.0131 at most from one sample to the next.
        let jump = |w: &[f32]| (w[1] - w[0]).abs();
        let most = out[64 * 100..].windows(2).map(jump).fold(0.0, f32::max);
        assert!(most < 0.0145, "{most}");
        let loud = |from: usize| {
            out[64 * from..64 * (from + 40)]
                .iter()
                .fold(0.0f32, |a, v| a.max(v.abs()))
        };
        assert!((loud(200) - 0.25).abs() < 1e-3 && (loud(350) - 1.0).abs() < 1e-3);
    }

    /// The way it has learned, against the real one, dB; the sound goes out `late` steps later from
    /// two thirds on, after `event`.
    fn learned_through_db(late: usize, event: impl Fn(&mut Canceller<Takes>, &[f32])) -> f32 {
        const HOP: usize = 64;
        let voice = voice(9 * 48_000);
        let room = room();
        // The network takes away nothing, so the return is taught by hand: the voice is known.
        let mut c = Canceller::new(16 * HOP, HOP, Takes(1.0));
        let mut out = vec![0.0f32; room.len() + HOP];
        let mut waits = std::collections::VecDeque::new();
        let steps = voice.len() / HOP;
        let (mut all, mut wrong) = (0.0, 1e-20);
        let mut before = [0.0; HOP];
        for (k, v) in voice.as_chunks::<HOP>().0.iter().enumerate() {
            let ret: Vec<f32> = (0..HOP)
                .map(|n| {
                    let end = out.len() - HOP + n;
                    (room.iter().step_by(37).enumerate())
                        .map(|(t, r)| 4.0 * r * out[end - 37 * t.min(end / 37)])
                        .sum()
                })
                .collect();
            let mic: Vec<f32> = v.iter().zip(&ret).map(|(v, r)| v + r).collect();
            if k == steps / 3 * 2 {
                event(&mut c, &out[out.len() - HOP..]);
                (0..late).for_each(|_| waits.push_back(out[out.len() - HOP..].to_vec()));
            }
            c.expect(&mic);
            // Half a second right after it.
            if (steps / 3 * 2 + 40..steps / 3 * 2 + 400).contains(&k) {
                all += power(&ret);
                let miss = ret.iter().zip(&c.back).map(|(r, b)| (r - b).powi(2));
                wrong += miss.sum::<f32>();
            }
            c.learn_from(&before);
            c.goes_out(&before);
            waits.push_back(before.to_vec());
            push(&mut out, &waits.pop_front().unwrap());
            before = *v;
        }
        10.0 * (all / wrong).log10()
    }

    /// One block of the host that is no whole step, and everything goes out one step later from there on.
    #[test]
    fn what_goes_out_later_is_expected_later() {
        let on = learned_through_db(0, |_, _| {});
        let later = learned_through_db(1, |c, first| c.late(first));
        println!("learned {on:.1} dB, one step later {later:.1} dB");
        assert!(on > 10.0 && later > on - 2.0, "{on}, then {later} dB");
    }

    /// The host stops and starts again, the hall is the same.
    #[test]
    fn a_break_in_the_sound_forgets_nothing_of_the_hall() {
        let on = learned_through_db(0, |_, _| {});
        let again = learned_through_db(0, |c, _| c.pause());
        println!("learned {on:.1} dB, after a break {again:.1} dB");
        assert!(again > on - 3.0, "{on}, then {again} dB");
    }

    /// Without a number from the network the microphone goes out lower. Silence would lose the preacher.
    #[test]
    fn a_network_that_fails_leaves_the_microphone_lower() {
        let mut c = Canceller::new(1024, 64, Takes(f32::NAN));
        c.cut_howls(true);
        let sound: Vec<f32> = noise(64 * 100, 7).iter().map(|v| 0.1 * v).collect();
        let mut before = [0.0; 64];
        for b in sound.as_chunks::<64>().0 {
            let mut block = *b;
            assert_eq!(c.process_hop(&mut block), Fault::Gain);
            let lower = before.map(|m| 10f32.powf(-12.0 / 20.0) * m);
            for (o, l) in block.iter().zip(lower) {
                assert!((o - l).abs() < 1e-6, "{o} instead of {l}");
            }
            before = *b;
        }
    }

    /// However little of the network is asked for, the gain was set with it. Without any of it nothing has failed.
    #[test]
    fn a_network_that_fails_leaves_it_as_low_at_any_amount() {
        for (amount, level, wanted_db) in [
            (0.5, 1.0, -12.0),
            (0.2, 1.0, -12.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.25, -12.0412),
        ] {
            let mut c = Canceller::new(1024, 64, Takes(f32::NAN));
            c.blend(amount, level);
            let mut before = [0.0; 64];
            for b in noise(64 * 20, 7).as_chunks::<64>().0 {
                let mut block = *b;
                assert_eq!(c.process_hop(&mut block), Fault::Gain);
                let wanted = before.map(|m| 10f32.powf(wanted_db / 20.0) * m);
                for (o, w) in block.iter().zip(wanted) {
                    assert!((o - w).abs() < 1e-5, "{amount}: {o} instead of {w}");
                }
                before = *b;
            }
        }
    }

    /// The gain was raised with the network on, so its first step must not be louder than it was set.
    #[test]
    fn switched_on_while_off_it_is_low_from_the_first_step() {
        let mut c = Canceller::new(1024, 64, Takes(1.0));
        c.blend(0.0, 0.25);
        let mut before = [0.0; 64];
        for b in noise(64 * 20, 7).as_chunks::<64>().0 {
            let mut block = *b;
            c.process_hop(&mut block);
            assert_eq!(block, before.map(|v| 0.25 * v));
            before = *b;
        }
    }

    /// While it is off a cut does nothing, so a howl looks like a held note. It must not be remembered as one.
    #[test]
    fn a_howl_while_switched_off_is_cut_as_soon_as_it_is_on() {
        let seconds_until_quiet = |off: f32| {
            let mut c = Canceller::new(1024, 64, Trusting);
            c.cut_howls(true);
            let hiss = noise(20 * 48_000, 9);
            let mut hall = std::collections::VecDeque::from(vec![0.0f32; 1_000]);
            let (turn, slow) = (std::f32::consts::TAU * 1000.0 / 48_000.0, 0.99f32);
            let size = 1.2 * (1.0 - slow) * 2.0 * turn.sin();
            let mut last = [0.0; 2];
            let on = (off * 750.0) as usize;
            let mut loud = on;
            for (k, v) in hiss.as_chunks::<64>().0.iter().enumerate() {
                c.blend(if k < on { 0.0 } else { 1.0 }, 1.0);
                let mut block = v.map(|v| {
                    let back = hall.pop_front().unwrap() * size + 2.0 * slow * turn.cos() * last[0]
                        - slow * slow * last[1];
                    last = [back, last[0]];
                    1e-4 * v + back
                });
                c.process_hop(&mut block);
                hall.extend(block.map(|x| x.clamp(-0.3, 0.3)));
                if power(&block) / 64.0 > 1e-3 {
                    loud = k;
                }
            }
            (loud - on) as f32 / 750.0
        };
        let later = seconds_until_quiet(8.0);
        assert!(later < 1.5, "it howls for {later} s more");
    }

    /// Switched on again, the microphone hears the same hall as before.
    #[test]
    fn a_muted_microphone_teaches_nothing() {
        // Read in the first 0.3 s after it, which are no pause.
        let (from, end) = (201_600, 249_600);
        let voice = voice_with_pauses(end + 14_400);
        let on = learned_from_db(&voice, &[&room()], 64, 0..0, end);
        let off = learned_from_db(&voice, &[&room()], 64, from..end, end);
        println!("never muted {on:.1} dB, just switched on again {off:.1} dB");
        assert!(off > on - 3.0, "{off} instead of {on} dB");
    }

    #[test]
    fn it_learns_again_when_the_way_has_changed() {
        let room = room();
        let other: Vec<f32> = room.iter().map(|r| -r).collect();
        let learned = learned_db(&voice(6 * 48_000), &[&room, &other], 64);
        assert!(learned > 8.0, "{learned} dB");
    }
}
