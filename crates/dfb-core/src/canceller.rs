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
//!
//! With a [`Search`] beside it, which finds the same way slowly and better as
//! long as nobody moves, it takes at each frequency as much of that one as has
//! lately explained the microphone better.

use crate::{
    Fault, HowlFilter, LoadError, Network, PairGain, Search, Shift, Stft,
    nearer::Nearer,
    network::bad,
    ride::Ride,
    slow::{self, Found, Spectra},
    stft::{Ear, is_sound},
};
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};
use std::sync::Arc;

/// Steps between two looks.
pub(crate) const STEPS: usize = 4;
/// Blocks of the learned way: 256 ms.
pub(crate) const PARTS: usize = 48;
/// Order of the voice's linear prediction, and the steps it is made from.
const ORDER: usize = 32;
const LOOK_STEPS: usize = 16;
/// How much of the way is trusted to stay the same from block to block.
const STAYS: f32 = 0.9995;
/// And how much less at 10 kHz. It grows from 2 kHz on with the square of the distance to it: a hand that moves by a
/// millimetre turns a short wave farther than a long one. More of it, or some of it lower down, follows a hand even
/// better, but then a howl that had begun goes on for seconds and wanders about.
const TURNS: f32 = 0.1;
const TURNS_FROM: f32 = 2_000.0;
/// Above 16 kHz it grows no more.
const TURNS_MOST: f32 = 0.3;
/// Frequencies of a block up to 24 kHz.
const HEARD: usize = 64 * STEPS + 1;
/// Uncertainty at the start.
const OPEN: f32 = 0.01;
/// A mistake of the prediction counts only when it is more than this part of
/// the microphone's power. Else a pause, when the network takes nothing away,
/// makes every prediction look wrong.
const AUDIBLE: f32 = 0.01;
/// A microphone is switched off when it is quieter than -100 dBFS and 20 dB
/// below what must come back from the PA. A live one gets as quiet as -95 dBFS.
/// The training and the benchmark know no microphone that is switched off. The
/// slow search is not told of anything below -100 dBFS, whatever is expected:
/// soon nothing is any more, and silence would push out what it remembers.
const OFF: f32 = 1e-10;
/// With the sound of the PA it is off below -100 dBFS whatever is expected, for
/// before the first songs nothing is, and also when it hisses 50 dB below what
/// the PA plays: in a hall the two are about as loud.
const DEAF: f32 = 1e-5;
const FAR_BELOW: f32 = 0.01;
/// Quieter than this, -80 dBFS, there is nothing on a microphone that has to be worked on. After so many steps of it, 2 s,
/// a canceller that may falls asleep, and at once when it is switched off. One step in `TURNS_OVER` is a whole one all the
/// same: what is not used for hours is moved out of the memory, and comes back too late.
const NOBODY: f32 = 1e-8;
const SLEEPS_AFTER: usize = 1_500;
const TURNS_OVER: usize = 256;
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
pub(crate) struct Fourier {
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    pub(crate) time: Vec<f32>,
    pub(crate) spectrum: Vec<Complex32>,
    scratch_f: Vec<Complex32>,
    scratch_i: Vec<Complex32>,
}

impl Fourier {
    pub(crate) fn new(size: usize) -> Self {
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
    pub(crate) fn there(&mut self, out: &mut [Complex32]) {
        self.forward
            .process_with_scratch(&mut self.time, out, &mut self.scratch_f)
            .expect("buffer sizes come from the plan");
    }

    /// From `spectrum` to `time`; `spectrum` is used up. Not scaled.
    pub(crate) fn back(&mut self) {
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
    /// The way before, while the next step still goes from it to the new one.
    before: Vec<Complex32>,
    fades: bool,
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
            before: vec![Complex32::default(); size],
            fades: false,
        }
    }

    /// Only remembers what was sent.
    fn hear(&mut self, sent: &[f32]) {
        let (hop, bins, count) = (self.hop, self.hop + 1, PARTS * STEPS);
        self.input.copy_within(hop.., 0);
        self.input[hop..].copy_from_slice(sent);
        self.fourier.time.copy_from_slice(&self.input);
        self.newest = (self.newest + count - 1) % count;
        self.fourier
            .there(&mut self.past[self.newest * bins..(self.newest + 1) * bins]);
    }

    fn push(&mut self, sent: &[f32], out: &mut [f32]) {
        let hop = self.hop;
        debug_assert_eq!(out.len(), hop);
        self.hear(sent);
        self.arrives(false);
        out.copy_from_slice(&self.fourier.time[hop..]);
        if std::mem::take(&mut self.fades) {
            self.arrives(true);
            for (k, (o, b)) in out.iter_mut().zip(&self.fourier.time[hop..]).enumerate() {
                let new = (k as f32 + 0.5) / hop as f32;
                *o = new * *o + (1.0 - new) * b;
            }
        }
    }

    /// What arrives in this step, in the second half of `fourier.time`: by the way in use, or by the one `before`.
    fn arrives(&mut self, before: bool) {
        let bins = self.hop + 1;
        let way = if before { &self.before } else { &self.way };
        self.fourier.spectrum.fill(Complex32::default());
        // The ring from the newest on, then its other end.
        let (late, early) = self.past.split_at(self.newest * bins);
        let past = early.chunks_exact(bins).chain(late.chunks_exact(bins));
        for (way, past) in way.chunks_exact(bins).zip(past) {
            for ((s, a), b) in self.fourier.spectrum.iter_mut().zip(way).zip(past) {
                *s += a * b;
            }
        }
        self.fourier.back();
    }

    /// Takes the way in `next` into use, at once or from the old one to the new one within a step. What is in `next`
    /// afterwards is of no use.
    fn change(&mut self, next: &mut Vec<Complex32>, fades: bool) {
        std::mem::swap(&mut self.way, next);
        if fades {
            self.before.copy_from_slice(next);
        }
        self.fades = fades;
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
    /// How much of the certainty stays from look to look, at each frequency.
    keeps: Vec<f32>,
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
    /// The way that was found slowly, and what it needs: the whole microphone of this look, and the spectra by which it
    /// is compared with the quick one.
    slow: Option<Found>,
    heard: Vec<f32>,
    spectra: Spectra,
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
            keeps: (0..bins)
                .map(|k| {
                    // The step is as long at 96 kHz as at 48.
                    let hz = 24_000.0 / 64.0 * (k as f32 / STEPS as f32);
                    let above = (hz - TURNS_FROM).max(0.0) / (10_000.0 - TURNS_FROM);
                    let turns = (TURNS * above * above).min(TURNS_MOST);
                    (STAYS - turns).powi(2)
                })
                .collect(),
            rest: vec![0.0; bins],
            left: vec![Complex32::default(); bins],
            noise: vec![0.0; bins],
            next: vec![Complex32::default(); PARTS * STEPS * (hop + 1)],
            empty: 0,
            loudest: [0.0; PARTS],
            first: [None; PARTS],
            slow: None,
            heard: vec![0.0; block + ORDER],
            spectra: [(); 4].map(|()| vec![Complex32::default(); bins]),
        }
    }

    /// The slow way, as long as it is followed anywhere. Without that everything is as if there were none.
    fn followed(&self) -> Option<&Found> {
        self.slow.as_ref().filter(|slow| slow.used)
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
        if let Some(slow) = &self.slow {
            slow.begin_at(empty);
        }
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

    /// What the microphone heard in this look, what the network took of it, and what each of the two ways expects, all
    /// whitened. With that it is known which way to follow. Both were made before this sound came.
    fn choose(&mut self) {
        let Some(mut slow) = self.slow.take_if(|slow| slow.known) else {
            return;
        };
        slow.glide();
        let (block, bins, whole) = (self.block, self.block + 1, &mut self.whole);
        let [mic, taken, quick, other] = &mut self.spectra;
        // The microphone as it is, with soft ends, so that a hum does not reach into the band.
        whole.time[..block].fill(0.0);
        for ((v, h), n) in whole.time[block..]
            .iter_mut()
            .zip(&self.heard[ORDER..])
            .zip(0..)
        {
            let at = (n as f32 + 0.5) / block as f32;
            *v = h * (4.0 * at * (1.0 - at)).powi(2);
        }
        whole.there(mic);
        // Half of the frequencies stand for all, and the soft ends leave 0.41 of the power.
        let whole_power = 0.5 * 0.41 * (2 * block * block) as f32;
        let power = mic[slow::TRUSTED].iter().map(|c| c.norm_sqr()).sum::<f32>() / whole_power;
        for (sound, out) in [(&self.heard, mic), (&self.taken, taken)] {
            whole.time[..block].fill(0.0);
            for (k, v) in whole.time[block..].iter_mut().enumerate() {
                *v = dot(&self.whitener, &sound[k..k + ORDER + 1]);
            }
            whole.there(out);
        }
        for (way, out) in [(&self.way, quick), (&slow.way, other)] {
            whole.spectrum.fill(Complex32::default());
            for (w, x) in way.chunks_exact(bins).zip(self.x.chunks_exact(bins)) {
                for ((s, w), x) in whole.spectrum.iter_mut().zip(w).zip(x) {
                    *s += w * x;
                }
            }
            whole.back();
            let scale = 1.0 / (2 * block) as f32;
            whole.time[..block].fill(0.0);
            whole.time[block..].iter_mut().for_each(|v| *v *= scale);
            whole.there(out);
        }
        slow.judge(&self.spectra, power);
        self.slow = Some(slow);
    }

    /// What is left of the return after the prediction, and how far to trust it.
    fn compare(&mut self) {
        self.choose();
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
        if let Some(slow) = self.slow.as_ref().filter(|slow| slow.used) {
            // Beside the slow way the quick one is there for what moves, and may believe more.
            for ((n, r), share) in self.noise.iter_mut().zip(&self.rest).zip(&slow.share) {
                *n -= 0.6 * share * r;
            }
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
        let doubt = &mut self.doubt[part.clone()];
        // What arrives in this part of the way does so at all frequencies: where it is not known, it may be as loud
        // as it is elsewhere below 24 kHz.
        let usual = way[..HEARD].iter().map(|w| w.norm_sqr()).sum::<f32>() / HEARD as f32;
        for k in 0..bins {
            let keep = self.keeps[k];
            let step = doubt[k] / self.noise[k];
            way[k] += step * x[k].conj() * self.left[k];
            let d = (1.0 - 0.5 * step * x[k].norm_sqr()).max(0.0) * doubt[k];
            let open = way[k].norm_sqr() + 1e-5;
            doubt[k] = keep * d + (1.0 - keep) * open + (STAYS * STAYS - keep) * usual;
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
        let slow = self.slow.as_ref().filter(|slow| slow.used);
        if let Some(slow) = slow {
            // Only what goes to the convolver. The quick way goes on learning by itself.
            self.whole.there(way);
            let ways = way.iter().zip(&slow.way[part.clone()]);
            let out = self.whole.spectrum.iter_mut();
            for ((o, (quick, slow)), share) in out.zip(ways).zip(&slow.share) {
                *o = (quick + (slow - quick) * share) * scale;
            }
            self.whole.back();
            self.whole.time[..empty].fill(0.0);
        }
        let next = &mut self.next[p * STEPS * (hop + 1)..(p + 1) * STEPS * (hop + 1)];
        let scale = 1.0 / (2 * hop) as f32;
        let taps = self.whole.time[..block].chunks_exact(hop);
        for (taps, out) in taps.zip(next.chunks_exact_mut(hop + 1)) {
            let (first, second) = self.step.time.split_at_mut(hop);
            for (f, t) in first.iter_mut().zip(taps) {
                *f = t * scale;
            }
            second.fill(0.0);
            self.step.there(out);
        }
        if slow.is_none() {
            self.whole.there(way);
        }
    }
}

/// In lanes, which the compiler turns into vector instructions.
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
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

pub(crate) fn push(history: &mut [f32], block: &[f32]) {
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
    /// The same for the slow search, which is told of nothing below -100 dBFS.
    silent: usize,
    /// Whether it may sleep, since how many steps nobody is heard, the count that its turns go by, and whether it sleeps
    /// now.
    may_sleep: bool,
    /// Of every `TURNS_OVER` steps.
    turns_over_at: usize,
    quiet: usize,
    idle: usize,
    asleep: bool,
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
    /// Turns everything down where the hall answers too loud.
    ride: Ride,
    /// Tells the network of a louder hall before that is learned.
    nearer: Nearer,
    /// Hears what goes out, when `sent` is all that the PA plays.
    own: Ear,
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
        let stft = Stft::new(n_fft, hop, gain);
        Self {
            ride: Ride::new(),
            nearer: Nearer::new(),
            own: stft.ear(),
            stft,
            convolver: Convolver::new(hop),
            mic: vec![0.0; learner.taken.len() + hop],
            kept: vec![0.0; learner.taken.len()],
            sent: vec![0.0; learner.sent.len() + hop],
            clean: vec![0.0; learner.clean.len()],
            back: vec![0.0; hop],
            without: vec![0.0; hop],
            fresh: 0,
            off: 0,
            silent: 0,
            may_sleep: false,
            turns_over_at: 0,
            quiet: 0,
            idle: 0,
            asleep: false,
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

    /// The slow search beside it, to be called in a thread of its own. From the first way that it finds on, the
    /// canceller uses it.
    pub fn search(&mut self) -> Search {
        let (found, search) = slow::pair(self.back.len());
        found.begin_at(self.learner.empty);
        self.learner.slow = Some(found);
        search
    }

    /// How far to believe what the slow search learned of how the hall fades, from 0 to 1. Without any return it is 0.
    pub fn believes_hall(&self) -> f32 {
        (self.learner.slow.as_ref()).map_or(0.0, |slow| slow.believed)
    }

    /// How far the way that was found slowly is followed, from 0 to 1: the mean over all frequencies up to 12 kHz.
    pub fn follows_search(&self) -> f32 {
        let share = |slow: &Found| {
            let part = &slow.share[..slow.share.len().min(HEARD) / 2];
            part.iter().sum::<f32>() / part.len() as f32
        };
        self.learner.slow.as_ref().map_or(0.0, share)
    }

    /// Whether howls that the network leaves alone are cut out.
    pub fn cut_howls(&mut self, on: bool) {
        self.howls = on.then(|| HowlFilter::new(self.back.len()));
    }

    /// Turns everything down where the hall answers louder than this (dB) at its loudest tones, by what it is louder:
    /// nothing holds a loop in front of a loudspeaker. `None` never does. Only for a network that hears the hall fade.
    pub fn ride(&mut self, limit_db: Option<f32>) {
        self.ride.limit = limit_db;
    }

    /// How far everything is turned down for that now, dB, never above 0.
    pub fn down_db(&self) -> f32 {
        self.ride.down_db()
    }

    /// Whether it may sleep while nobody is heard, and while nothing is to be taken away ([`Self::blend`] with the amount
    /// 0). It then costs next to nothing and lets everything through as it is. What the PA plays is remembered meanwhile,
    /// and the first step with something to do is a whole one again. Of the hall it learns nothing in its sleep.
    pub fn may_sleep(&mut self, on: bool) {
        self.may_sleep = on;
    }

    /// Which of the steps it sleeps through is a whole one all the same. Those that sleep beside each other should have
    /// different ones, or the host has to wait for all of them in one step.
    pub fn turns_over_at(&mut self, step: usize) {
        self.turns_over_at = step % TURNS_OVER;
    }

    /// The gain of each frequency in the last step that was not slept through, without the cuts.
    pub fn gains(&self) -> &[f32] {
        self.stft.gains()
    }

    /// Whether the last step was slept through.
    pub fn asleep(&self) -> bool {
        self.asleep
    }

    /// How much louder the hall answers now than was learned, dB, never below 0. The network is told so.
    pub fn nearer_db(&self) -> f32 {
        self.nearer.added_db()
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
        self.ride.pause();
        self.hall_is_as_learned();
        self.own.pause();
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
        (self.fresh, self.off, self.silent) = (0, 0, 0);
        (self.quiet, self.idle, self.asleep) = (0, 0, false);
        (self.played, self.heard, self.taken, self.wrong) = (0.0, 0.0, 0.0, 0.0);
        (self.begun, self.late) = (false, false);
    }

    /// Nobody knows any more whether somebody stands nearer to a loudspeaker than before.
    fn hall_is_as_learned(&mut self) {
        if let Some(table) = self.nearer.pause() {
            self.stft.gain_mut().hall_fades(table);
        }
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
            self.forget_all();
        }
        if let Some(pa) = pa {
            let newest = self.sent.len() - hop;
            let good = pa.iter().all(|v| is_sound(*v));
            for (s, v) in self.sent[newest..].iter_mut().zip(pa) {
                *s = if good { *v } else { 0.0 };
            }
        }
        self.begun = true;
        let slept = self.asleep;
        self.asleep = self.falls_asleep(block);
        if self.asleep && !slept {
            // Whoever takes the microphone next stands somewhere else.
            self.hall_is_as_learned();
        }
        if self.asleep {
            self.sleep(block);
            return Fault::None;
        }
        let good = block.iter().all(|v| is_sound(*v));
        if !good {
            // One bad sample must not reach what is learned.
            block.fill(0.0);
        }
        self.expect(block);
        let newest = &self.sent[self.sent.len() - hop..];
        let fault = self.stft.process_hop_with(block, &self.back, newest);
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
        if self.stft.gain().hears_all() {
            let [taken, sent] = self.stft.taken_and_sent();
            let own = self.from_pa.then_some(&self.own.power[..]);
            self.ride.hear(taken, sent, own);
            self.ride.process(block);
            if let Some(table) = self.nearer.hear(taken, sent) {
                self.stft.gain_mut().hall_fades(table);
            }
        }
        self.mix(block, fault == Fault::Gain);
        if let Some(shift) = &mut self.shift {
            shift.process(block);
        }
        if !good {
            block.fill(0.0);
        }
        // What really goes out, also when it is silence after a fault.
        self.goes_out(block);
        if self.from_pa && self.stft.gain().hears_all() {
            self.own.hear(block);
        }
        if good { fault } else { Fault::Input }
    }

    /// Whether there is nothing to do in this step, and it is not one that is worked on all the same.
    fn falls_asleep(&mut self, block: &[f32]) -> bool {
        // What is no number is not quiet either, and gets its fault.
        self.quiet = if dot(block, block) < NOBODY * block.len() as f32 {
            self.quiet + 1
        } else {
            0
        };
        // On the way to another setting the steps are whole ones, for only those get there without a click.
        let off = self.wanted[0] == 0.0
            && self.blend == self.wanted
            && block.iter().all(|v| is_sound(*v));
        self.idle = if off { self.idle + 1 } else { self.quiet };
        // Moved sound has a past of its own.
        self.may_sleep
            && self.shift.is_none()
            && (off || self.quiet >= SLEEPS_AFTER)
            && self.idle % TURNS_OVER != self.turns_over_at
    }

    /// One step of a microphone that nobody hears or that is switched off: only what the PA plays is remembered, for that
    /// is still on its way when there is something to do again.
    fn sleep(&mut self, block: &mut [f32]) {
        let hop = block.len();
        let newest = self.sent.len() - hop;
        push(&mut self.mic, block);
        self.plays(newest);
        self.convolver.hear(&self.sent[newest..]);
        self.back.fill(0.0);
        self.back_before.fill(0.0);
        push(&mut self.clean, block);
        let looks = self.idle.is_multiple_of(STEPS);
        self.stft.sleep(block, &self.sent[newest..], looks);
        // It goes out one step late, as always.
        self.blend = self.wanted;
        let late = &self.mic[self.mic.len() - 2 * hop..];
        (block.iter_mut().zip(late)).for_each(|(b, m)| *b = self.blend[1] * m);
        push(&mut self.kept, block);
        if let Some(slow) = &mut self.learner.slow {
            slow.hear(None, &self.sent[..newest], hop);
        }
        // As if it were switched off: no look goes back into this.
        (self.off, self.silent) = (STEPS + 2, 2);
        self.goes_out(block);
    }

    /// The energy of the loudest step that was sent. As long as the way is, the PA is still heard.
    fn plays(&mut self, newest: usize) {
        self.played = dot(&self.sent[newest..], &self.sent[newest..])
            .max(self.played * (1.0 - 1.0 / (PARTS * STEPS) as f32));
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
        self.plays(newest);
        let below_back = heard < FAR_BELOW * dot(&self.back, &self.back);
        let silent = heard < OFF * block.len() as f32;
        // The own output is silent when the microphone is, the PA is not.
        let deaf = self.from_pa && (silent || heard < DEAF * self.played);
        let off = silent && below_back || deaf;
        if off {
            // A look goes this many steps back.
            self.off = STEPS + 2;
        }
        if silent {
            // This step and the next one, which is handed over then.
            self.silent = 2;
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
        if let Some(slow) = &mut self.learner.slow {
            // The step before too, where the network's answer is.
            let [mic, sent] = [&self.mic, &self.sent].map(|h| &h[..h.len() - kept.len()]);
            let heard = [&mic[mic.len() - kept.len()..], kept];
            let live = self.off == 0 && self.silent == 0;
            slow.hear(live.then_some(heard), sent, kept.len());
            // Without the PA's sound there is no song beside the own output, and a moved one would look like one.
            let moved = self.shift.is_some();
            if let Some((table, believed)) = slow.fades(self.from_pa, moved) {
                let table = self.nearer.learn(table, believed);
                self.stft.gain_mut().hall_fades(table);
            }
        }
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
        self.silent = self.silent.saturating_sub(1);
        self.learner.work();
    }

    /// Takes the way from the last look into use and starts the next look.
    fn look(&mut self) {
        let l = &mut self.learner;
        let fades = l.followed().is_some();
        self.convolver.change(&mut l.next, fades);
        // Everything one step back, where the network's answer is.
        for ((t, m), k) in l.taken.iter_mut().zip(&self.mic).zip(&self.kept) {
            *t = m - k;
        }
        let looked_at = l.heard.len();
        l.heard.copy_from_slice(&self.mic[..looked_at]);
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

    fn forget_all(&mut self) {
        self.forget();
        self.ride.forget();
        if let Some(slow) = &mut self.learner.slow {
            slow.forget();
            if let Some((nothing, believed)) = slow.fades(false, false) {
                let nothing = self.nearer.learn(nothing, believed);
                self.stft.gain_mut().hall_fades(nothing);
            }
        }
    }

    /// As new: another microphone or another hall.
    pub fn reset(&mut self) {
        self.forget_all();
        self.ride.reset();
        self.pause();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FrameGain, Heard};

    fn power(x: &[f32]) -> f32 {
        dot(x, x)
    }

    struct Unused;
    impl FrameGain for Unused {
        fn gains(&mut self, _: &[f32], _: &mut [f32]) {}
        fn reset(&mut self) {}
    }
    impl PairGain for Unused {
        fn gains_and_shares(&mut self, _: &Heard, _: &mut [f32], _: &mut [f32]) {}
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

    /// Words without any tone: hiss through a mouth that has another shape every 80 ms, and is shut for a while. What
    /// comes next cannot be foretold from it.
    fn whisper(len: usize) -> Vec<f32> {
        const LENGTH: usize = 3_840;
        let dice = noise(2 * len / LENGTH + 2, 21);
        let (mut one, mut two) = (0.0, 0.0);
        (noise(len, 5).iter().enumerate())
            .map(|(n, hiss)| {
                let at = n as f32 / LENGTH as f32;
                let [shape, open] = [0, 1].map(|k| dice[2 * (at as usize) + k]);
                let turn = std::f32::consts::TAU * 1_500.0 * 3f32.powf(shape) / 48_000.0;
                let now = hiss + 2.0 * 0.95 * turn.cos() * one - 0.95 * 0.95 * two;
                (two, one) = (one, now);
                let loud = (std::f32::consts::PI * at.fract()).sin() * open.max(0.0);
                0.05 * now * loud + 1e-4 * hiss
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

    /// The loudest part of all that it was told about how the hall fades.
    struct Told(f32);
    impl FrameGain for Told {
        fn gains(&mut self, _: &[f32], _: &mut [f32]) {}
        fn reset(&mut self) {}
    }
    impl PairGain for Told {
        fn gains_and_shares(&mut self, _: &Heard, _: &mut [f32], _: &mut [f32]) {}
        fn hall_fades(&mut self, table: &[f32]) {
            self.0 = table.iter().fold(self.0, |most, part| most.max(*part));
        }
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
        /// So much of the voice the network takes away too, by mistake.
        mistake: f32,
        /// So much of the return it leaves.
        misses: f32,
        /// The network takes nothing away at all.
        keeps: bool,
    }

    impl Hall<'_> {
        fn learned_db(&self, c: &mut Canceller<Unused>, voice: &[f32]) -> f32 {
            self.learned_beside_db(c, voice, || ())
        }

        /// `beside` is what somebody else does after each step.
        fn learned_beside_db(
            &self,
            c: &mut Canceller<impl PairGain>,
            voice: &[f32],
            mut beside: impl FnMut(),
        ) -> f32 {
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
                let kept = unheard || off || self.keeps;
                late.copy_from_slice(if kept { &mic } else { v });
                if !kept {
                    for (l, r) in late.iter_mut().zip(&ret) {
                        *l = (*l + self.misses * r) * (1.0 - self.mistake);
                    }
                }
                beside();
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

    /// The hall with the canceller alone, and with the slow search beside it.
    fn alone_and_with_search(hall: &Hall, hop: usize, voice: &[f32]) -> [f32; 2] {
        let alone = hall.learned_db(&mut Canceller::new(16 * hop, hop, Unused), voice);
        let mut c = Canceller::new(16 * hop, hop, Told(0.0));
        let mut search = c.search();
        let with = hall.learned_beside_db(&mut c, voice, || {
            search.work();
        });
        assert!(
            c.stft.gain_mut().0 > 0.0 && c.believes_hall() > 0.5,
            "and how the hall fades"
        );
        [alone, with]
    }

    /// The network takes a part of the voice for a return, as every network does, and that is as loud as the return
    /// itself. Between the tones and the words the hall can be told from the voice all the same, at both rates.
    #[test]
    fn a_slow_search_knows_the_hall_better() {
        let voice = whisper(8 * 48_000);
        // The loudspeaker is 3 m away.
        let mut far = vec![0.0; 480];
        far.extend(room());
        let (room, music) = (far, music(voice.len()));
        let half: Vec<f32> = twice(&room).iter().map(|r| r * 0.5).collect();
        for (hop, voice, room, music) in [
            (64, voice.clone(), room, music.clone()),
            (128, twice(&voice), half, twice(&music)),
        ] {
            let hall = Hall {
                rooms: &[&room],
                from: voice.len() / 4 * 3,
                music: &music,
                feed: true,
                mistake: 0.3,
                ..Hall::default()
            };
            let [alone, with] = alone_and_with_search(&hall, hop, &voice);
            println!("steps of {hop}: {alone:.1} dB alone, {with:.1} dB with the slow search");
            assert!(with > alone + 3.0, "{alone} and {with} dB");
        }
    }

    /// A song of a few held notes, and nothing comes back. Each of them can be foretold from its own beginning, but
    /// the network did not take it for a return.
    #[test]
    fn a_slow_search_leaves_held_notes_alone() {
        let mut phase = 0.0f32;
        let song: Vec<f32> = (0..10 * 48_000)
            .map(|n| {
                let hz = [220.0, 247.0, 294.0, 247.0, 330.0][n / 30_000 % 5];
                phase = (phase + hz / 48_000.0).fract();
                let tones =
                    (1..8).map(|k| (std::f32::consts::TAU * phase * k as f32).sin() / k as f32);
                0.1 * tones.sum::<f32>()
            })
            .collect();
        let hiss = noise(song.len(), 5);
        let mut c = Canceller::new(1024, 64, Told(0.0));
        let mut search = c.search();
        let mut late = [0.0; 64];
        let (mut all, mut taken) = (0.0, 0.0);
        for (k, (note, hiss)) in song
            .as_chunks::<64>()
            .0
            .iter()
            .zip(hiss.chunks(64))
            .enumerate()
        {
            let mic: [f32; 64] = std::array::from_fn(|n| note[n] + 1e-4 * hiss[n]);
            c.expect(&mic);
            if k > 6 * 750 {
                all += power(&mic);
                taken += power(&c.back);
            }
            c.learn_from(&late);
            push(&mut c.sent, &late);
            late = mic;
            search.work();
        }
        let taken = 10.0 * (taken / all).log10();
        println!("of held notes {taken:.1} dB are taken for a return");
        assert!(taken < -30.0, "{taken} dB");
        assert_eq!(
            (c.stft.gain_mut().0, c.believes_hall()),
            (0.0, 0.0),
            "nor is a hall that fades"
        );
    }

    /// In front of a loudspeaker the return comes soon and sounds like the voice, and a network takes only a fifth of it. When
    /// the canceller hears what the PA plays, that is enough: a PA that sends something is foretold by nothing but its
    /// return. The own output says as much of a held note, so there it is not.
    #[test]
    fn a_hall_of_which_the_network_takes_little_is_believed_with_the_sound_of_the_pa() {
        let voice = whisper(8 * 48_000);
        let room: Vec<f32> = room().iter().map(|r| 0.5 * r).collect();
        for (feed, least, most) in [(true, 0.6, 1.0), (false, 0.0, 0.1)] {
            let hall = Hall {
                rooms: &[&room],
                misses: 0.8,
                feed,
                ..Hall::default()
            };
            let mut c = Canceller::new(1024, 64, Told(0.0));
            let mut search = c.search();
            hall.learned_beside_db(&mut c, &voice, || {
                search.work();
            });
            let believed = c.believes_hall();
            println!("the PA heard: {feed}, a fifth of the return taken: believed to {believed}");
            assert!((least..=most).contains(&believed), "{feed}: {believed}");
        }
    }

    /// Whoever speaks in a quiet room is answered by the room itself, about 20 dB below the voice, and a network takes some of
    /// that as well. A PA that answers so quietly is far from ringing. So without the sound of the PA nothing of it is
    /// believed, and the room stays around the voice.
    #[test]
    fn the_room_around_the_voice_is_no_hall() {
        let voice = whisper(8 * 48_000);
        for (loud, least, most) in [(0.1, 0.0, 0.1), (0.5, 0.9, 1.0)] {
            let room: Vec<f32> = room().iter().map(|r| loud * r).collect();
            let hall = Hall {
                rooms: &[&room],
                ..Hall::default()
            };
            let mut c = Canceller::new(1024, 64, Told(0.0));
            let mut search = c.search();
            hall.learned_beside_db(&mut c, &voice, || {
                search.work();
            });
            let believed = c.believes_hall();
            let db = 10.0 * power(&room).log10();
            println!("an answer of {db:.1} dB is believed to {believed}");
            assert!((least..=most).contains(&believed), "{db} dB: {believed}");
        }
    }

    /// What is left of vowels when all that can be foretold of them is gone is hardly louder than what is left of the hiss
    /// in the room. It is the sound itself that says whether somebody speaks.
    #[test]
    fn vowels_in_a_room_that_hisses_say_that_there_is_a_hall() {
        let mut phase = 0.0f32;
        let voice: Vec<f32> = (noise(10 * 48_000, 5).iter().enumerate())
            .map(|(n, hiss)| {
                let at = n as f32 / 48_000.0;
                phase = (phase + (130.0 + 20.0 * (2.1 * at).sin()) / 48_000.0).fract();
                let tones =
                    (1..25).map(|k| (std::f32::consts::TAU * phase * k as f32).sin() / k as f32);
                let open = (std::f32::consts::PI * 3.0 * at).sin().max(0.0);
                0.05 * open * tones.sum::<f32>() + 5e-3 * hiss
            })
            .collect();
        let room: Vec<f32> = room().iter().map(|r| 0.5 * r).collect();
        for feed in [true, false] {
            let hall = Hall {
                rooms: &[&room],
                feed,
                ..Hall::default()
            };
            let mut c = Canceller::new(1024, 64, Told(0.0));
            let mut search = c.search();
            hall.learned_beside_db(&mut c, &voice, || {
                search.work();
            });
            let believed = c.believes_hall();
            println!("vowels, the PA heard: {feed}: believed to {believed}");
            assert!(believed > 0.9, "{feed}: {believed}");
        }
    }

    /// A room in which nobody speaks and no PA plays hums and hisses. That can be foretold from its own beginning too, and
    /// a network takes some of every noise. Each would confirm the other until half of the noise is gone.
    #[test]
    fn a_noise_that_stays_as_it_is_says_nothing_of_a_hall() {
        let words = whisper(5 * 48_000);
        let hiss = noise(20 * 48_000, 5);
        let room = |n: usize| {
            let hum = (4..12)
                .map(|k| (std::f32::consts::TAU * (100 * k * n % 48_000) as f32 / 48_000.0).sin());
            1e-3 * hum.sum::<f32>() + 1e-3 * hiss[n]
        };
        let mut c = Canceller::new(1024, 64, Told(0.0));
        let mut search = c.search();
        let mut late = [0.0; 64];
        let mut most = 0.0f32;
        for k in 0..hiss.len() / 64 {
            let mic: [f32; 64] = std::array::from_fn(|n| {
                let n = k * 64 + n;
                room(n) + words.get(n).unwrap_or(&0.0)
            });
            c.expect(&mic);
            c.learn_from(&late);
            push(&mut c.sent, &late);
            // Of words nothing is taken, of the noise behind them a half.
            let part = if k * 64 < words.len() { 1.0 } else { 0.5 };
            late = mic.map(|m| part * m);
            search.work();
            most = most.max(c.believes_hall());
        }
        println!("a noise alone is believed to be a hall up to {most}");
        assert!(most < 0.1, "{most}");
    }

    /// Steps and a door far away, at -82 dBFS in a room at -100, are nobody who speaks into the microphone.
    #[test]
    fn steps_in_a_quiet_room_say_nothing_of_a_hall() {
        let hiss = noise(12 * 48_000, 5);
        let room = |n: usize| {
            let step = n % 33_600 > 24_000;
            let hum = (4..12)
                .map(|k| (std::f32::consts::TAU * (100 * k * n % 48_000) as f32 / 48_000.0).sin());
            (if step { 4e-5 } else { 5e-6 }) * (hum.sum::<f32>() + hiss[n])
        };
        let mut c = Canceller::new(1024, 64, Told(0.0));
        let mut search = c.search();
        let mut late = [0.0; 64];
        let mut most = 0.0f32;
        for k in 0..hiss.len() / 64 {
            let mic: [f32; 64] = std::array::from_fn(|n| room(k * 64 + n));
            c.expect(&mic);
            c.learn_from(&late);
            push(&mut c.sent, &late);
            late = mic.map(|m| 0.5 * m);
            search.work();
            most = most.max(c.believes_hall());
        }
        println!("steps in a quiet room are believed to be a hall up to {most}");
        assert!(most < 0.1, "{most}");
    }

    /// Songs from the PA alone. A network that does not know the hall yet takes them for the stage and keeps them, and
    /// so nothing of the hall was ever learned from them, nor from what was said after them.
    #[test]
    fn songs_that_the_network_keeps_say_that_there_is_a_hall() {
        let quiet: Vec<f32> = noise(6 * 48_000, 7).iter().map(|x| 1e-4 * x).collect();
        // So that nothing rings when all of it is sent again.
        let room: Vec<f32> = room().iter().map(|r| 0.2 * r).collect();
        // With a beat. While all stays as loud as it is nobody can tell how a hall fades.
        let music: Vec<f32> = (music(quiet.len()).iter().enumerate())
            .map(|(n, m)| if n / 9_600 % 2 == 0 { *m } else { 0.01 * m })
            .collect();
        let hall = Hall {
            rooms: &[&room],
            music: &music,
            feed: true,
            keeps: true,
            ..Hall::default()
        };
        let mut c = Canceller::new(1024, 64, Told(0.0));
        let mut search = c.search();
        hall.learned_beside_db(&mut c, &quiet, || {
            search.work();
        });
        let (told, believed) = (c.stft.gain_mut().0, c.believes_hall());
        println!("after 6 s of songs the hall is believed to {believed}, the table says {told}");
        assert!(believed > 0.9 && told > 0.0, "{believed}, {told}");
    }

    /// The amplifiers are off, or the PA is far too quiet to be heard: songs say nothing then, and neither does a note
    /// that is held while they play, though it can be foretold from its own beginning.
    #[test]
    fn songs_that_nobody_hears_say_nothing_of_a_hall() {
        let mut phase = 0.0f32;
        let song: Vec<f32> = (0..10 * 48_000)
            .map(|n| {
                let hz = [220.0, 247.0, 294.0, 247.0, 330.0][n / 60_000 % 5];
                phase = (phase + hz / 48_000.0).fract();
                let sung = n / 24_000 % 4 > 0;
                let tones =
                    (1..8).map(|k| (std::f32::consts::TAU * phase * k as f32).sin() / k as f32);
                f32::from(sung) * 0.02 * tones.sum::<f32>()
            })
            .collect();
        let hiss = noise(song.len(), 7);
        let words = whisper(song.len());
        let (nowhere, music) = (vec![0.0; 9_000], music(song.len()));
        for (name, voice) in [("words", words), ("held notes", song)] {
            let voice: Vec<f32> = voice.iter().zip(&hiss).map(|(v, h)| v + 1e-4 * h).collect();
            for loud in [0.3, 3.0] {
                let music: Vec<f32> = music.iter().map(|m| loud * m).collect();
                let hall = Hall {
                    rooms: &[&nowhere],
                    music: &music,
                    feed: true,
                    keeps: true,
                    ..Hall::default()
                };
                let mut c = Canceller::new(1024, 64, Told(0.0));
                let mut search = c.search();
                hall.learned_beside_db(&mut c, &voice, || {
                    search.work();
                });
                let believed = c.believes_hall();
                println!("{name} beside songs {loud} times as loud: believed to {believed}");
                assert!(believed < 0.1, "{name}, {loud}: {believed}");
            }
        }
    }

    /// All that goes out is moved by a few hertz, and nothing comes back. After a second it does not go along with what the
    /// network kept any more, but it is no song of the PA for that.
    #[test]
    fn an_output_that_is_moved_is_no_song_of_the_pa() {
        // A drum that is struck three times in a second and rings on.
        let notes: Vec<f32> = (0..12 * 48_000)
            .map(|n| {
                let since = (n % 16_000) as f32 / 48_000.0;
                let tones = [190.0f32, 430.0, 610.0, 790.0, 1_050.0]
                    .map(|hz| (std::f32::consts::TAU * hz * since).sin() * (-6.0 * since).exp());
                0.05 * tones.iter().sum::<f32>()
            })
            .collect();
        let hiss = noise(notes.len(), 3);
        for (hz, feed) in [(0.0, false), (3.0, false), (3.0, true)] {
            // A network that keeps everything.
            let sent = vec![vec![0.0; 513]; 1].into();
            let mut c = Canceller::new(1024, 64, Knows { answer: 0.0, sent });
            let mut search = c.search();
            c.shift(hz);
            let (mut pa, mut most) = ([0.0f32; 64], 0.0f32);
            for (note, hiss) in notes.as_chunks::<64>().0.iter().zip(hiss.chunks(64)) {
                let mut block: [f32; 64] = std::array::from_fn(|n| note[n] + 1e-4 * hiss[n]);
                c.process_hop_with(&mut block, feed.then_some(&pa[..]));
                pa = block.map(|b| 2.0 * b);
                search.work();
                most = most.max(c.believes_hall());
            }
            println!("moved by {hz} Hz, the PA heard: {feed}, the hall is believed up to {most}");
            assert!(most < 0.1, "{hz} Hz, {feed}: {most}");
        }
    }

    /// The microphone is off during a song and longer, and the search goes on as if that time had not been. What the PA
    /// still plays into it when it is on again is no mistake. The same when nobody tells the canceller what the PA plays.
    #[test]
    fn a_slow_search_forgets_nothing_while_the_microphone_is_off() {
        const ON: usize = 8 * 48_000;
        const OFF: usize = 14 * 48_000;
        let mut words = whisper(ON);
        words.resize(OFF, 0.0);
        words.extend(whisper(3 * 48_000));
        let (room, music) = (room(), music(words.len()));
        for feed in [true, false] {
            let known = |from: usize, muted: std::ops::Range<usize>, words: &[f32]| {
                let hall = Hall {
                    rooms: &[&room],
                    from,
                    muted,
                    music: if feed { &music } else { &[] },
                    feed,
                    mistake: 0.3,
                    ..Hall::default()
                };
                let mut c = Canceller::new(1024, 64, Unused);
                let mut search = c.search();
                let known = hall.learned_beside_db(&mut c, words, || {
                    search.work();
                });
                (known, c.follows_search())
            };
            let before = known(ON - 48_000, 0..0, &words[..ON]);
            let after = known(OFF + 24_000, ON..OFF, &words);
            println!("feed {feed}: known {before:?} before the song, {after:?} after it");
            assert!(after.0 > before.0 - 2.0, "{feed}: {before:?} and {after:?}");
        }
    }

    /// Another microphone, or the PA's own sound in place of what went out: the way is another one, and so is the way
    /// it fades. Nothing of the old one is expected until something new was found.
    #[test]
    fn how_the_old_hall_faded_is_not_expected_of_a_new_one() {
        /// The loudest part of the newest table.
        struct Newest(f32);
        impl FrameGain for Newest {
            fn gains(&mut self, _: &[f32], _: &mut [f32]) {}
            fn reset(&mut self) {}
        }
        impl PairGain for Newest {
            fn gains_and_shares(&mut self, _: &Heard, _: &mut [f32], _: &mut [f32]) {}
            fn hall_fades(&mut self, table: &[f32]) {
                self.0 = table.iter().copied().fold(0.0, f32::max);
            }
        }
        let words = whisper(6 * 48_000);
        let (room, music) = (room(), music(words.len()));
        let hall = Hall {
            rooms: &[&room],
            music: &music,
            feed: true,
            mistake: 0.3,
            ..Hall::default()
        };
        for another_microphone in [true, false] {
            let mut c = Canceller::new(1024, 64, Newest(0.0));
            let mut search = c.search();
            hall.learned_beside_db(&mut c, &words, || {
                search.work();
            });
            assert!(c.stft.gain_mut().0 > 0.0, "nothing was learned");
            if another_microphone {
                c.reset();
            } else {
                // No sound of the PA any more.
                c.process_hop(&mut [0.0; 64]);
            }
            assert_eq!(c.stft.gain_mut().0, 0.0, "{another_microphone}");
        }
    }

    /// Somebody stands for 8 s and then walks: every tenth of a second the way is another one, and only its loudness
    /// stays. No wave that was found fits any more, but how the hall fades is as true as before.
    #[test]
    fn how_the_hall_fades_stays_believed_while_somebody_walks() {
        // So much else is to be heard that the time in which he stood is soon outweighed, as in the hall.
        let words: Vec<f32> = (whisper(14 * 48_000).iter())
            .zip(noise(14 * 48_000, 8))
            .map(|(w, n)| w + 0.03 * n)
            .collect();
        let ways: Vec<Vec<f32>> = (3..63).map(a_room).collect();
        let stands = std::iter::repeat_n(&ways[0][..], 80);
        let rooms: Vec<&[f32]> = stands.chain(ways.iter().map(|w| &w[..])).collect();
        let music = music(words.len());
        let hall = Hall {
            rooms: &rooms,
            from: 9 * 48_000,
            music: &music,
            feed: true,
            mistake: 0.3,
            ..Hall::default()
        };
        let mut c = Canceller::new(1024, 64, Told(0.0));
        let mut search = c.search();
        let known = hall.learned_beside_db(&mut c, &words, || {
            search.work();
        });
        let (followed, believed) = (c.follows_search(), c.believes_hall());
        println!(
            "while somebody walks {known:.1} dB are known, followed {followed}, believed {believed}"
        );
        assert!(
            known < 3.0,
            "this is nobody who walks: {known} dB are known"
        );
        assert!(believed > 0.7, "{believed}");
    }

    /// Nobody knows how a number that is none could get into the sums by which the slow way is judged. It would stay
    /// there, and everything that is made of them would be none either.
    #[test]
    fn a_broken_number_beside_the_slow_way_does_not_stay() {
        let words = whisper(6 * 48_000);
        let (room, music) = (room(), music(words.len()));
        let hall = Hall {
            rooms: &[&room],
            from: words.len() - 48_000,
            music: &music,
            feed: true,
            mistake: 0.3,
            ..Hall::default()
        };
        // What a second time brings after something happened to the slow way.
        let after = |happens: fn(&mut Found)| {
            let mut c = Canceller::new(1024, 64, Told(0.0));
            let mut search = c.search();
            let mut learned = |c: &mut Canceller<Told>| {
                hall.learned_beside_db(c, &words, || {
                    search.work();
                })
            };
            learned(&mut c);
            happens(c.learner.slow.as_mut().unwrap());
            (learned(&mut c), c.follows_search(), c.believes_hall())
        };
        let (forgotten, broken) = (after(Found::forget), after(Found::break_a_number));
        println!("known, followed, believed: {forgotten:?} when forgotten, {broken:?} when broken");
        assert!(broken.0 > forgotten.0 - 1.0, "{forgotten:?}, {broken:?}");
        assert!(broken.1 > 0.5 && broken.2 > 0.5, "{broken:?}");
    }

    /// A search that nobody calls changes nothing at all.
    #[test]
    fn without_an_answer_everything_is_as_without_a_search() {
        let (voice, room) = (voice(2 * 48_000), room());
        let hall = Hall {
            rooms: &[&room],
            from: 48_000,
            ..Hall::default()
        };
        let mut c = Canceller::new(1024, 64, Unused);
        let _search = c.search();
        let alone = hall.learned_db(&mut Canceller::new(1024, 64, Unused), &voice);
        assert_eq!(hall.learned_db(&mut c, &voice), alone);
    }

    /// In another hall the slow search is wrong for seconds. Until it is right again the quick way counts.
    #[test]
    fn a_slow_search_is_not_believed_when_the_hall_has_changed() {
        let voice = voice(8 * 48_000);
        let (one, mut other) = (room(), room());
        other.reverse();
        other.drain(..5_000);
        let hall = Hall {
            rooms: &[&one, &other],
            from: voice.len() / 2 + 48_000,
            ..Hall::default()
        };
        let [alone, with] = alone_and_with_search(&hall, 64, &voice);
        println!("after a change {alone:.1} dB alone, {with:.1} dB with the slow search");
        assert!(with > alone - 1.0, "{alone} and {with} dB");
    }

    fn room() -> Vec<f32> {
        a_room(3)
    }

    /// As loud as every other one, and another one.
    fn a_room(seed: u32) -> Vec<f32> {
        noise(9_000, seed)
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
        fn gains_and_shares(&mut self, _: &Heard, g: &mut [f32], s: &mut [f32]) {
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
        fn gains_and_shares(&mut self, _: &Heard, g: &mut [f32], s: &mut [f32]) {
            g.fill(self.0);
            s.fill(0.0);
        }
    }

    /// The PA plays music, and then a tone, as when it whistles. Both come back after 12 ms, as loud as they are, to a
    /// hand that moves back and forth by `cm`. How much of the tone is expected rightly, dB.
    fn whistle_in_a_hand_db(hz: f32, cm: f32) -> f32 {
        const TONE: usize = 2 * 48_000;
        let turn = std::f32::consts::TAU;
        let mut c = Canceller::new(1024, 64, Unused);
        c.from_pa = true;
        let (room, music) = (noise(TONE * 2, 5), music(TONE + 1_000));
        // What the PA plays at a moment that may lie between two samples.
        let plays = |t: f32, n: usize, between: f32| -> f32 {
            if n >= TONE {
                return 0.01 * (turn * (hz * t).fract()).sin();
            }
            music[n] + between * (music[n + 1] - music[n])
        };
        let mut late = [0.0; 64];
        let (mut all, mut wrong) = (0.0, 1e-20);
        for (k, quiet) in room.as_chunks::<64>().0.iter().enumerate() {
            let comes: [f32; 64] = std::array::from_fn(|n| {
                let n = (k * 64 + n) as f32;
                let away = 1.4 * cm * (turn * 0.7 * n / 48_000.0).sin();
                let at = (n - 576.0 - away / 34_300.0 * 48_000.0).max(0.0);
                plays(at / 48_000.0, at as usize, at.fract())
            });
            let quiet = quiet.map(|q| 1e-4 * q);
            let mic: Vec<f32> = quiet.iter().zip(&comes).map(|(q, r)| q + r).collect();
            c.expect(&mic);
            // It needs a moment to be heard, and may not take longer.
            if k * 64 >= TONE + 4_800 {
                all += power(&comes);
                wrong += (comes.iter().zip(&c.back))
                    .map(|(r, b)| (r - b).powi(2))
                    .sum::<f32>();
            }
            // The right answer of the network, one step late.
            c.learn_from(&late);
            late = quiet;
            let pa: [f32; 64] =
                std::array::from_fn(|n| plays((k * 64 + n) as f32 / 48_000.0, k * 64 + n, 0.0));
            push(&mut c.sent, &pa);
        }
        10.0 * (all / wrong).log10()
    }

    /// Where the wave is as short as the way of the hand the learned way has to follow it. In front of the
    /// loudspeakers it whistled at 6 to 10 kHz (27.12.2026).
    #[test]
    fn a_whistle_is_known_also_in_a_hand_that_moves() {
        for hz in [6_500.0, 8_200.0] {
            let [still, calm, lively] = [0.0, 1.0, 3.0].map(|cm| whistle_in_a_hand_db(hz, cm));
            println!("{hz} Hz: {still:.1} dB on a stand, {calm:.1} and {lively:.1} dB in a hand");
            assert!(still > 25.0, "{hz} Hz on a stand: {still} dB");
            assert!(calm > 15.0, "{hz} Hz in a calm hand: {calm} dB");
            assert!(lively > 8.0, "{hz} Hz in a lively hand: {lively} dB");
        }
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

    /// Knows how loud the hall answers after 1000 samples, and takes so much away.
    struct Knows {
        answer: f32,
        sent: std::collections::VecDeque<Vec<f32>>,
    }
    impl FrameGain for Knows {
        fn gains(&mut self, _: &[f32], _: &mut [f32]) {}
        fn reset(&mut self) {}
    }
    impl PairGain for Knows {
        fn hears_all(&self) -> bool {
            true
        }
        fn gains_and_shares(&mut self, heard: &Heard, g: &mut [f32], s: &mut [f32]) {
            self.sent.push_back(heard.sent.to_vec());
            let sent = self.sent.pop_front().unwrap();
            for ((g, m), sent) in g.iter_mut().zip(heard.mic).zip(sent) {
                *g = (1.0 - (self.answer * sent / (m + 1e-12)).sqrt()).max(0.0);
            }
            s.fill(0.0);
        }
    }

    /// Somebody walks in front of a loudspeaker after 5 s, stays there for 5 s and walks back. The hall answers the own
    /// output 6 dB below it, 4 dB above it, and as before.
    #[test]
    fn everything_is_turned_down_in_front_of_a_loudspeaker_and_nowhere_else() {
        const S: usize = 48_000;
        let voice = voice(17 * S);
        let music = noise(17 * S, 77);
        // Whether the canceller hears what the PA plays: the own output twice as loud, and the music.
        for feed in [false, true] {
            // It hears what was sent as long as the way is.
            let sent = vec![vec![0.0; 513]; 1_000 / 64].into();
            let mut c = Canceller::new(1024, 64, Knows { answer: 0.0, sent });
            c.ride(Some(-1.0));
            let mut hall = std::collections::VecDeque::from(vec![0.0f32; 1_000]);
            let mut pa = [0.0f32; 64];
            let mut down = Vec::new();
            for (k, v) in voice.as_chunks::<64>().0.iter().enumerate() {
                let near = (5 * S..10 * S).contains(&(k * 64));
                let mut size = 10f32.powf(if near { 4.0 } else { -6.0 } / 20.0);
                if feed {
                    size *= 0.5;
                }
                c.stft.gain_mut().answer = size * size;
                let mut block = v.map(|v| v + size * hall.pop_front().unwrap());
                c.process_hop_with(&mut block, feed.then_some(&pa[..]));
                pa = block;
                if feed {
                    // Two beats in a second.
                    let beat = (k as f32 / 750.0 * 2.0).fract();
                    for (p, m) in pa.iter_mut().zip(&music[k * 64..]) {
                        *p = 2.0 * *p + 0.01 * (1.0 - beat) * m;
                    }
                }
                hall.extend(pa.map(|x| x.clamp(-0.5, 0.5)));
                down.push(c.down_db());
            }
            let at = |second: usize| down[second * 750 - 1];
            assert!(at(5) > -0.3, "{feed}: {} dB before", at(5));
            assert!((-6.5..-2.0).contains(&at(10)), "{feed}: {} dB", at(10));
            assert!(at(17) > -0.3, "{feed}: {} dB afterwards", at(17));
        }
    }

    /// Somebody stands for 10 s and then steps in front of a loudspeaker, where the hall answers 6 dB louder. The table
    /// needs some 10 s to say so, the network is told within one.
    #[test]
    fn the_network_is_told_at_once_when_the_hall_answers_louder() {
        /// Knows how loud the hall answers, and the loudest part of the table that it was told of.
        struct Hears(Knows, f32);
        impl FrameGain for Hears {
            fn gains(&mut self, _: &[f32], _: &mut [f32]) {}
            fn reset(&mut self) {}
        }
        impl PairGain for Hears {
            fn hears_all(&self) -> bool {
                true
            }
            fn gains_and_shares(&mut self, heard: &Heard, g: &mut [f32], s: &mut [f32]) {
                self.0.gains_and_shares(heard, g, s);
            }
            fn hall_fades(&mut self, table: &[f32]) {
                self.1 = table.iter().copied().fold(0.0, f32::max);
            }
        }
        const S: usize = 48_000;
        let words = whisper(12 * S);
        let music = music(words.len());
        // All that the PA plays comes back after 1000 samples, 12 dB below it and then 6.
        let sent = vec![vec![0.0; 513]; 1_000 / 64].into();
        let answer = 0.0;
        let mut c = Canceller::new(1024, 64, Hears(Knows { answer, sent }, 0.0));
        let mut search = c.search();
        let mut hall = std::collections::VecDeque::from(vec![0.0f32; 1_000]);
        let mut pa = [0.0f32; 64];
        let mut told = Vec::new();
        for (k, v) in words.as_chunks::<64>().0.iter().enumerate() {
            let size = if k * 64 < 10 * S { 0.25 } else { 0.5 };
            c.stft.gain_mut().0.answer = size * size;
            let mut block = v.map(|v| v + size * hall.pop_front().unwrap());
            c.process_hop_with(&mut block, Some(&pa));
            // Five beats in a second.
            let loud = if k / 75 % 2 == 0 { 1.0 } else { 0.01 };
            pa = std::array::from_fn(|n| block[n] + loud * music[k * 64 + n]);
            hall.extend(pa);
            search.work();
            told.push([c.nearer_db(), 10.0 * (c.stft.gain_mut().1 + 1e-9).log10()]);
        }
        let at = |tenths: usize| told[tenths * 75 - 1];
        println!(
            "added and told, dB: {:?}, {:?}, {:?}",
            at(100),
            at(105),
            at(110)
        );
        assert!(at(100)[0] < 1.0, "{:?} while he stands", at(100));
        assert!(at(110)[0] > 3.0, "{:?} a second later", at(110));
        assert!(
            at(110)[1] > at(100)[1] + 3.0,
            "told {:?} and {:?}",
            at(100),
            at(110)
        );
    }

    /// Somebody stands in front of a loudspeaker and puts the microphone away. Whoever takes it next stands somewhere else.
    #[test]
    fn a_hall_that_came_nearer_is_forgotten_in_sleep() {
        let mut c = Canceller::new(1024, 64, Unused);
        c.may_sleep(true);
        c.nearer
            .learn(&vec![0.001; crate::DELAYS * crate::PLACES], 1.0);
        let (taken, sent) = ([1.0; 513], [1.0; 513]);
        for _ in 0..750 {
            c.nearer.hear(&taken, &sent);
        }
        assert!(c.nearer_db() > 3.0, "{} dB", c.nearer_db());
        for _ in 0..3 * 750 {
            c.process_hop_with(&mut [0.0; 64], Some(&[0.0; 64]));
        }
        assert!(c.asleep());
        assert_eq!(c.nearer_db(), 0.0);
    }

    /// The PA was muted since the plug-in was loaded, and its sound is connected while somebody stands in front of a
    /// loudspeaker.
    #[test]
    fn the_first_sound_of_the_pa_makes_nobody_louder_at_once() {
        let sent = vec![vec![0.0; 513]; 1].into();
        let mut c = Canceller::new(1024, 64, Knows { answer: 4.0, sent });
        c.ride(Some(-1.0));
        let voice = voice(4 * 48_000);
        let mut before = 0.0;
        for (k, v) in voice.as_chunks::<64>().0.iter().enumerate() {
            let (mut block, there) = (*v, k >= 1_500);
            c.process_hop_with(&mut block, there.then_some(&[0.0; 64]));
            let now = c.down_db();
            assert!(k != 1_500 || before < -6.0, "{before} dB");
            assert!(now - before < 0.01, "from {before} to {now} dB in one step");
            before = now;
        }
        c.reset();
        assert_eq!(c.down_db(), 0.0, "another microphone begins anew");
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
