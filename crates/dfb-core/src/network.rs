//! The network: a gain for each band from the present and the past only.
//! `training/dfbtrain/{features,model}.py` is the same thing for training.

use crate::{FrameGain, Heard, PairGain, fading::Fading};
use serde::Deserialize;
use std::{
    arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_add_epi32, _mm256_cvtepi8_epi16, _mm256_madd_epi16,
        _mm256_set1_epi32, _mm256_setzero_si256, _mm256_storeu_si256,
    },
    fmt,
    sync::Arc,
};

const MAGIC: &[u8; 5] = b"DFNN1";
/// Power in a band below which nothing is compared, -120 dB.
const NOTHING: f32 = 1e-12;
/// What the level that must come back leaves of a band at least, -26 dB.
const LEAST: f32 = 0.05;
/// A band with this part of its power left goes out as loud as this power of it: 1 is what takes most of the return,
/// 0.5 is what leaves the stage as loud as it was. With 1 the stage loses more beside a PA that plays it than it may.
const GENTLE: f32 = 0.8;
/// The return is taken to be alone when the microphone is so many times as loud as expected, and that is not below
/// -90 dB.
const ALONE: std::ops::Range<f32> = 0.3..3.0;
const AUDIBLE: f32 = 1e-9;
/// How much of it stays is remembered from step to step with this share, about 2 s, and judged over so many bands to
/// each side together.
const HOLD: f32 = 0.9993;
const BESIDE: usize = 3;
/// How much louder than its neighbours a band comes back is remembered for about 4 s and judged against so many bands
/// to each side. It begins with this much of "as loud as they are".
const REMEMBERS: f32 = 0.9997;
const NEIGHBOURS: usize = 4;
const ALIKE: f32 = 2.0;
/// `push` acts from here on, the level that must come back against the microphone in dB, and in full from there on.
const RETURNS: [f32; 2] = [-15.0, -5.0];

#[derive(Debug, PartialEq, Eq)]
pub struct LoadError(String);

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "weights: {}", self.0)
    }
}

impl std::error::Error for LoadError {}

pub(crate) fn bad(what: impl Into<String>) -> LoadError {
    LoadError(what.into())
}

#[derive(Deserialize)]
struct Head {
    about: serde_json::Value,
    hidden: usize,
    /// 1: the microphone. 2: also the return a canceller expects. 4: also how well that fits, and how loud it must
    /// be by how the hall fades.
    #[serde(default = "one")]
    inputs: usize,
    /// How much harder than the network says a band is turned down where the return is a part of it, as a power.
    #[serde(default = "as_it_says")]
    push: f32,
    setup: Setup,
    edges: Vec<usize>,
    tensors: Vec<Entry>,
}

fn one() -> usize {
    1
}

fn as_it_says() -> f32 {
    1.0
}

#[derive(Deserialize)]
struct Entry {
    name: String,
    shape: Vec<usize>,
    at: usize,
}

/// How the input is made. It travels with the weights, because weights trained
/// on one input are useless on another.
#[derive(Clone, Deserialize)]
struct Setup {
    window: usize,
    hop: usize,
    bands: usize,
    floor_db: f32,
    rise: f32,
    fall: f32,
    fall_in_pause: f32,
    pause_db: f32,
    voice_bins: [usize; 2],
    range_db: [f32; 2],
}

/// Outputs that are worked out together: their sums stay in four registers of eight.
const ROWS: usize = 32;
/// The weights of two inputs for these outputs, one byte each, the two of each output side by side.
type Pair = [__m128i; ROWS / 8];

const _: () = assert!(
    cfg!(target_feature = "avx2"),
    "a step is too slow without AVX2; `.cargo/config.toml` asks for it"
);

/// A large network spends its time on fetching weights that do not fit the fast memory of the processor. So each is one
/// byte, a share of the largest one in its column, and they lie in the order in which they are needed. The sound
/// differs by less than -80 dB from that of the whole weights.
///
/// Several microphones in one program read the same ones, or they would push each other's out of that memory.
struct Weights {
    /// 32 outputs after 32 outputs, and for these all inputs, two at a time. What is missing at the end is zero.
    pairs: Vec<Pair>,
    /// What one step of a column is worth.
    unit: Vec<f32>,
}

#[derive(Clone)]
struct Matrix {
    weights: Arc<Weights>,
    /// The inputs of one product as whole numbers.
    whole: Vec<[i16; 2]>,
}

impl Matrix {
    fn new(rows: &[f32], out: usize, input: usize) -> Self {
        let mut unit = vec![0.0f32; input];
        for row in rows.chunks_exact(input) {
            for (u, w) in unit.iter_mut().zip(row) {
                *u = u.max(w.abs() / f32::from(i8::MAX));
            }
        }
        let twos = input.div_ceil(2);
        let mut pairs = vec![[[0i8; 16]; ROWS / 8]; out.div_ceil(ROWS) * twos];
        for (o, row) in rows.chunks_exact(input).enumerate() {
            for (i, (w, u)) in row.iter().zip(&unit).enumerate() {
                // A column of zeros gives no number here, and that becomes 0.
                let pair = &mut pairs[o / ROWS * twos + i / 2];
                pair[o % ROWS / 8][o % 8 * 2 + i % 2] = (w / u).round() as i8;
            }
        }
        // SAFETY: 16 bytes are read from 16 bytes.
        let load = |bytes: [i8; 16]| unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) };
        Self {
            weights: Arc::new(Weights {
                pairs: pairs.into_iter().map(|pair| pair.map(load)).collect(),
                unit,
            }),
            whole: vec![[0; 2]; twos],
        }
    }

    /// `y += self * x`, in whole numbers: two products and their sum are one instruction then.
    fn add(&mut self, x: &[f32], y: &mut [f32]) {
        let inputs = x.iter().zip(&self.weights.unit).map(|(x, u)| x * u);
        let (most, all) = inputs
            .clone()
            .fold((0.0f32, 0.0), |(most, all), v| (most.max(v.abs()), all + v));
        if !all.is_finite() {
            // A whole number could not say so.
            y.fill(f32::NAN);
            return;
        }
        // As fine as it can be without a sum that is too large: 84 dB below the loudest of 1024 inputs.
        let fine = i32::MAX / (i32::from(i8::MAX) * x.len() as i32);
        let step = most / fine.min(i16::MAX.into()) as f32;
        for (w, v) in self.whole.as_flattened_mut().iter_mut().zip(inputs) {
            // Silence gives no number here, and that becomes 0.
            *w = (v / step).round_ties_even() as i16;
        }
        let blocks = self.weights.pairs.chunks_exact(self.whole.len());
        for (y, pairs) in y.chunks_mut(ROWS).zip(blocks) {
            // SAFETY: nothing is built without AVX2, see above.
            let sums = unsafe { products(pairs, &self.whole) };
            for (y, sum) in y.iter_mut().zip(sums) {
                *y += sum as f32 * step;
            }
        }
    }
}

/// The products of one block of outputs with all inputs.
#[target_feature(enable = "avx2")]
fn products(pairs: &[Pair], inputs: &[[i16; 2]]) -> [i32; ROWS] {
    let mut sums = [_mm256_setzero_si256(); ROWS / 8];
    for (weights, [first, second]) in pairs.iter().zip(inputs) {
        let two = _mm256_set1_epi32(i32::from(*second) << 16 | i32::from(first.cast_unsigned()));
        for (sum, weights) in sums.iter_mut().zip(weights) {
            let products = _mm256_madd_epi16(_mm256_cvtepi8_epi16(*weights), two);
            *sum = _mm256_add_epi32(*sum, products);
        }
    }
    let mut out = [0; ROWS];
    for (out, sum) in out.as_chunks_mut::<8>().0.iter_mut().zip(sums) {
        // SAFETY: 32 bytes are written to 32 bytes.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), sum) };
    }
    out
}

#[derive(Clone)]
struct Dense {
    w: Matrix,
    b: Vec<f32>,
}

impl Dense {
    fn run(&mut self, x: &[f32], y: &mut [f32]) {
        y.copy_from_slice(&self.b);
        self.w.add(x, y);
    }
}

#[derive(Clone)]
struct Gru {
    input: Matrix,
    state: Matrix,
    input_b: Vec<f32>,
    state_b: Vec<f32>,
    from_input: Vec<f32>,
    from_state: Vec<f32>,
    h: Vec<f32>,
}

/// The library works out one exponential after the other, this one is written so that the compiler does eight at once.
/// It is as exact, within the range that matters: beyond +-87 a gate is open or closed anyway.
#[inline(always)]
fn exp(x: f32) -> f32 {
    const LN_2: [f32; 2] = [0.693_359_4, -2.121_944_4e-4];
    let x = x.clamp(-87.0, 87.0);
    let twos = (x * std::f32::consts::LOG2_E).round_ties_even();
    let rest = twos.mul_add(-LN_2[1], twos.mul_add(-LN_2[0], x));
    let series = [
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ];
    let small = series.iter().fold(0.0, |sum: f32, c| sum.mul_add(rest, *c));
    small * f32::from_bits(((twos as i32 + 127) << 23).cast_unsigned())
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

#[inline(always)]
fn tanh(x: f32) -> f32 {
    1.0 - 2.0 / (1.0 + exp(2.0 * x))
}

impl Gru {
    fn step(&mut self, x: &[f32]) {
        let n = self.h.len();
        self.from_input.copy_from_slice(&self.input_b);
        self.input.add(x, &mut self.from_input);
        self.from_state.copy_from_slice(&self.state_b);
        self.state.add(&self.h, &mut self.from_state);
        let (gates, new) = self.from_input.split_at_mut(2 * n);
        let (for_gates, for_new) = self.from_state.split_at(2 * n);
        for (gate, state) in gates.iter_mut().zip(for_gates) {
            *gate = sigmoid(*gate + state);
        }
        let (reset, keep) = gates.split_at(n);
        for ((new, state), reset) in new.iter_mut().zip(for_new).zip(reset) {
            *new = tanh(*new + reset * state);
        }
        for ((h, new), keep) in self.h.iter_mut().zip(new).zip(keep) {
            *h = (1.0 - keep) * *new + keep * *h;
        }
    }
}

/// A copy has a past of its own, the large weights are the same ones.
#[derive(Clone)]
pub struct Network {
    about: serde_json::Value,
    setup: Setup,
    edges: Vec<usize>,
    /// For each bin: its lower band and the share of the next one.
    spread: Vec<(usize, f32)>,
    mean: Vec<f32>,
    scale: Vec<f32>,
    into: Dense,
    first: Gru,
    second: Gru,
    out: Dense,
    level: f32,
    seen: Vec<f32>,
    x: Vec<f32>,
    both: Vec<f32>,
    /// Gains, and with two inputs the shares behind them.
    bands: Vec<f32>,
    fading: Fading,
    /// Whether somebody has said how the hall fades.
    fades: bool,
    push: f32,
    /// Of each band: what must come back, what the prediction leaves of the microphone, and of a return that was alone
    /// how much stayed and how much there was.
    faded: Vec<f32>,
    left: Vec<f32>,
    stays: Vec<[f32; 2]>,
    /// What each band heard in this step, and which part of what it and its neighbours heard was its own while the
    /// return was alone, beside the part the table gives it.
    heard: Vec<f32>,
    answers: Vec<[f32; 2]>,
}

impl Network {
    pub fn load(bytes: &[u8]) -> Result<Self, LoadError> {
        let rest = bytes
            .strip_prefix(MAGIC)
            .ok_or_else(|| bad("not a DFNN1 file"))?;
        let (length, rest) = rest
            .split_first_chunk::<4>()
            .ok_or_else(|| bad("the file ends in its head"))?;
        let length = u32::from_le_bytes(*length) as usize;
        let text = rest
            .get(..length)
            .ok_or_else(|| bad("the file ends in its head"))?;
        let head: Head = serde_json::from_slice(text).map_err(|e| bad(e.to_string()))?;
        let (words, left) = rest[length..].as_chunks::<4>();
        if !left.is_empty() {
            return Err(bad("the numbers end in the middle of one"));
        }
        let numbers: Vec<f32> = words.iter().map(|w| f32::from_le_bytes(*w)).collect();
        if numbers.iter().any(|v| !v.is_finite()) {
            return Err(bad("a weight is not a number"));
        }
        let tensor = |name: &str, shape: &[usize]| -> Result<Vec<f32>, LoadError> {
            let entry = head
                .tensors
                .iter()
                .find(|t| t.name == name)
                .ok_or_else(|| bad(format!("`{name}` is missing")))?;
            if entry.shape != shape {
                return Err(bad(format!(
                    "`{name}` has the shape {:?}, not {shape:?}",
                    entry.shape
                )));
            }
            let size: usize = shape.iter().product();
            entry
                .at
                .checked_add(size)
                .and_then(|end| numbers.get(entry.at..end))
                .map(<[f32]>::to_vec)
                .ok_or_else(|| bad(format!("`{name}` ends outside the file")))
        };
        let (n, setup) = (head.hidden, head.setup.clone());
        let (bands, bins) = (setup.bands, setup.window / 2 + 1);
        let edges = head.edges.clone();
        let (wide, given) = (head.inputs * bands, head.inputs.min(2) * bands);
        if n == 0
            || !matches!(head.inputs, 1 | 2 | 4)
            || setup.hop != 64
            || edges.len() != bands + 1
            || edges.first() != Some(&0)
            || edges.last() != Some(&bins)
            || edges.windows(2).any(|w| w[0] >= w[1])
            || setup.voice_bins[0] >= setup.voice_bins[1]
            || setup.voice_bins[1] > bins
        {
            return Err(bad("the bands do not fit the window"));
        }
        if !(1.0..=5.0).contains(&head.push) {
            return Err(bad("`push` is not between 1 and 5"));
        }
        let dense = |name: &str, out: usize, input: usize| -> Result<Dense, LoadError> {
            Ok(Dense {
                w: Matrix::new(
                    &tensor(&format!("{name}.weight"), &[out, input])?,
                    out,
                    input,
                ),
                b: tensor(&format!("{name}.bias"), &[out])?,
            })
        };
        let gru = |name: &str| -> Result<Gru, LoadError> {
            let part = |p: &str, shape: &[usize]| tensor(&format!("{name}.{p}_l0"), shape);
            Ok(Gru {
                input: Matrix::new(&part("weight_ih", &[3 * n, n])?, 3 * n, n),
                state: Matrix::new(&part("weight_hh", &[3 * n, n])?, 3 * n, n),
                input_b: part("bias_ih", &[3 * n])?,
                state_b: part("bias_hh", &[3 * n])?,
                from_input: vec![0.0; 3 * n],
                from_state: vec![0.0; 3 * n],
                h: vec![0.0; n],
            })
        };
        Ok(Self {
            about: head.about.clone(),
            spread: spread(&edges, bins),
            mean: tensor("mean", &[wide])?,
            scale: tensor("scale", &[wide])?,
            into: dense("into", n, wide)?,
            first: gru("first")?,
            second: gru("second")?,
            out: dense("out", given, 2 * n)?,
            level: setup.floor_db,
            seen: vec![0.0; wide],
            x: vec![0.0; n],
            both: vec![0.0; 2 * n],
            bands: vec![0.0; given],
            fading: Fading::new(&edges),
            fades: false,
            push: head.push,
            faded: vec![0.0; bands],
            left: vec![0.0; bands],
            stays: vec![[0.0; 2]; bands],
            heard: vec![0.0; bands],
            answers: vec![[0.0; 2]; bands],
            edges,
            setup,
        })
    }

    /// Where the weights come from: code version, data, score.
    pub fn about(&self) -> &serde_json::Value {
        &self.about
    }

    /// Whether the other one reads the same weights in the same place.
    pub fn shares_weights(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.first.state.weights, &other.first.state.weights)
    }

    /// Whether it also hears the return a canceller expects.
    pub fn hears_return(&self) -> bool {
        self.seen.len() > self.setup.bands
    }

    /// Window and step the network was trained with, at 48 kHz.
    pub fn window(&self) -> (usize, usize) {
        (self.setup.window, self.setup.hop)
    }

    /// The running level of the microphone. Fast up, slow down, and nearly
    /// still in a pause.
    fn follow(&mut self, now: f32) {
        let s = &self.setup;
        self.level = if self.level <= s.floor_db {
            now
        } else {
            let speed = if now > self.level {
                s.rise
            } else if now > self.level - s.pause_db {
                s.fall
            } else {
                s.fall_in_pause
            };
            self.level + speed * (now - self.level)
        }
        .max(s.floor_db);
    }
}

fn spread(edges: &[usize], bins: usize) -> Vec<(usize, f32)> {
    let centre: Vec<f32> = edges
        .windows(2)
        .map(|w| (w[0] + w[1] - 1) as f32 / 2.0)
        .collect();
    let last = centre.len() - 1;
    (0..bins)
        .map(|k| {
            let k = k as f32;
            let b = centre.partition_point(|c| *c <= k).saturating_sub(1);
            if b == last || k <= centre[0] {
                (b, 0.0)
            } else {
                (b, (k - centre[b]) / (centre[b + 1] - centre[b]))
            }
        })
        .collect()
}

/// Mean of the bins of each band.
fn means<'a>(edges: &'a [usize], power: &'a [f32]) -> impl Iterator<Item = f32> + 'a {
    let mean = |w: &[usize]| power[w[0]..w[1]].iter().sum::<f32>() / (w[1] - w[0]) as f32;
    edges.windows(2).map(mean)
}

impl Network {
    /// Levels of the bands against the running level, from place `at` on.
    fn look(&mut self, power: &[f32], at: usize) {
        let [least, most] = self.setup.range_db;
        for (mean, k) in means(&self.edges, power).zip(at..) {
            let level = (10.0 * (mean + 1e-20).log10() - self.level).clamp(least, most);
            self.seen[k] = (level - self.mean[k]) * self.scale[k];
        }
    }

    /// The same for the level that must come back by how the hall fades.
    fn expect(&mut self, at: usize) {
        let [least, most] = self.setup.range_db;
        for (level, k) in self.fading.level.iter().zip(at..) {
            let level = (level - self.level).clamp(least, most);
            self.seen[k] = (level - self.mean[k]) * self.scale[k];
        }
    }

    /// No band lets more through than what is left without the return that must still be in it.
    ///
    /// On a stand most of the return is gone with the prediction, in a lively hand hardly any of it at high tones. How
    /// much of it stays is learned while the return is alone, when the microphone is about as loud as expected. So is
    /// how much louder than its neighbours a band comes back: the table knows only their mean, and what whistles is the
    /// one tone that the hall answers louder.
    fn leave_out_the_return(&mut self, heard: &Heard) {
        let count = self.setup.bands;
        let (gains, shares) = self.bands.split_at_mut(count);
        let mic = means(&self.edges, heard.mic);
        let sizes = (mic.zip(means(&self.edges, heard.back))).zip(means(&self.edges, heard.same));
        for (k, ((mic, back), same)) in sizes.enumerate() {
            let share = shares.get(k).copied().unwrap_or(0.0);
            self.left[k] = (mic - 2.0 * share * same + share * share * back).max(0.0) + NOTHING;
            self.heard[k] = mic;
            self.faded[k] = 10f32.powf(self.fading.level[k] / 10.0);
            let expected = self.faded[k] + NOTHING;
            let [stays, all] = &mut self.stays[k];
            (*stays, *all) = (HOLD * *stays, HOLD * *all);
            if expected > AUDIBLE && ALONE.contains(&(mic / expected)) {
                *stays += self.left[k] / expected;
                *all += mic / expected;
            }
        }
        for k in 0..count {
            let near = k.saturating_sub(NEIGHBOURS)..(k + NEIGHBOURS + 1).min(count);
            let all: f32 = self.heard[near.clone()].iter().sum();
            let expected = self.faded[near.clone()].iter().sum::<f32>() + NOTHING;
            let [own, table] = &mut self.answers[k];
            (*own, *table) = (REMEMBERS * *own, REMEMBERS * *table);
            if expected > AUDIBLE * near.len() as f32 && ALONE.contains(&(all / expected)) {
                *own += self.heard[k] / expected;
                *table += self.faded[k] / expected;
            }
        }
        for (k, gain) in gains.iter_mut().enumerate() {
            let near = &self.stays[k.saturating_sub(BESIDE)..(k + BESIDE + 1).min(count)];
            let [stays, all] = near
                .iter()
                .fold([1.0, 1.0], |[a, b], [s, t]| [a + s, b + t]);
            let [own, table] = self.answers[k];
            let spare = self.fading.spare(k, (own + ALIKE) / (table + ALIKE));
            let expected = (stays / all).min(1.0) * self.faded[k] * spare;
            let rest = (1.0 - expected / self.left[k]).max(0.0);
            *gain = gain.min(rest.powf(GENTLE).max(LEAST));
        }
    }

    /// A network that hears how loud the return must be leaves too much of it. Turned down harder everywhere it would
    /// take a guitar away where nothing comes back at all, so only the bands count that the return is a part of.
    fn turn_down_the_return(&mut self, heard: &Heard) {
        let mic = means(&self.edges, heard.mic);
        for ((gain, level), mic) in self.bands.iter_mut().zip(&self.fading.level).zip(mic) {
            let against = level - 10.0 * (mic + NOTHING).log10();
            let part = ((against - RETURNS[0]) / (RETURNS[1] - RETURNS[0])).clamp(0.0, 1.0);
            *gain = gain.powf(1.0 + (self.push - 1.0) * part);
        }
    }

    /// How well the expected return fits the microphone in each band, from place `at` on: 1 when it is all there is,
    /// about 0 when they have nothing in common.
    fn compare(&mut self, heard: &Heard, at: usize) {
        let sizes = means(&self.edges, heard.mic).zip(means(&self.edges, heard.back));
        for (((m, b), same), k) in sizes.zip(means(&self.edges, heard.same)).zip(at..) {
            let fit = same / ((m + NOTHING).sqrt() * (b + NOTHING).sqrt());
            self.seen[k] = (fit - self.mean[k]) * self.scale[k];
        }
    }

    fn think(&mut self) {
        self.into.run(&self.seen, &mut self.x);
        for x in &mut self.x {
            *x = x.max(0.0);
        }
        self.first.step(&self.x);
        self.second.step(&self.first.h);
        let n = self.first.h.len();
        self.both[..n].copy_from_slice(&self.first.h);
        self.both[n..].copy_from_slice(&self.second.h);
        self.out.run(&self.both, &mut self.bands);
        for b in &mut self.bands {
            *b = sigmoid(*b);
        }
    }

    /// From bands to single frequencies, from place `at` on.
    fn spread_out(&self, at: usize, out: &mut [f32]) {
        let bands = &self.bands[at..at + self.setup.bands];
        for (o, (b, t)) in out.iter_mut().zip(&self.spread) {
            *o = if *t > 0.0 {
                bands[*b] + t * (bands[b + 1] - bands[*b])
            } else {
                bands[*b]
            };
        }
        if out.len() > self.spread.len() {
            out[self.spread.len()..].fill(bands[bands.len() - 1]);
        }
    }

    fn start(&mut self, power: &[f32]) {
        let [low, high] = self.setup.voice_bins;
        let loud: f32 = power[low..high].iter().sum();
        self.follow(10.0 * (loud + 1e-12).log10());
        self.look(power, 0);
    }
}

impl FrameGain for Network {
    /// `power` may have more bins than the network knows (a higher sample rate
    /// with a longer window); those get the gain of the highest band. A network
    /// with more inputs takes this as "nothing is expected to return".
    fn gains(&mut self, power: &[f32], out: &mut [f32]) {
        self.start(power);
        let (bands, least) = (self.setup.bands, self.setup.range_db[0]);
        for k in bands..self.seen.len() {
            let nothing = if k / bands == 2 { 0.0 } else { least };
            self.seen[k] = (nothing - self.mean[k]) * self.scale[k];
        }
        self.think();
        self.spread_out(0, out);
    }

    fn reset(&mut self) {
        self.level = self.setup.floor_db;
        self.first.h.fill(0.0);
        self.second.h.fill(0.0);
        self.stays.fill([0.0; 2]);
        self.answers.fill([0.0; 2]);
        self.fading.reset();
    }
}

impl PairGain for Network {
    fn hears_all(&self) -> bool {
        self.fades || self.seen.len() > 2 * self.setup.bands
    }

    fn hall_fades(&mut self, table: &[f32]) {
        self.fading.learn(table);
        self.fades = true;
    }

    fn slept(&mut self, sent: &[f32]) {
        self.fading.remember(means(&self.edges, sent));
    }

    /// A network with one input trusts no prediction.
    fn gains_and_shares(&mut self, heard: &Heard, gains: &mut [f32], shares: &mut [f32]) {
        if !self.hears_return() {
            shares.fill(0.0);
            return self.gains(heard.mic, gains);
        }
        let bands = self.setup.bands;
        self.start(heard.mic);
        self.look(heard.back, bands);
        if self.hears_all() {
            self.fading.hear(means(&self.edges, heard.sent));
        }
        if self.seen.len() > 2 * bands {
            self.compare(heard, 2 * bands);
            self.expect(3 * bands);
        }
        self.think();
        // A network that hears the level itself has learned what to do with it.
        if self.seen.len() > 2 * bands {
            if self.push > 1.0 {
                self.turn_down_the_return(heard);
            }
        } else if self.fades {
            self.leave_out_the_return(heard);
        }
        self.spread_out(0, gains);
        self.spread_out(bands, shares);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The weights with four inputs, with something more in the head of their file.
    fn with_in_head(more: &str) -> Result<Network, LoadError> {
        let file = include_bytes!("../tests/data/all.dfnn");
        let length = u32::from_le_bytes(file[5..9].try_into().unwrap()) as usize;
        let (head, numbers) = file[9..].split_at(length);
        let head = std::str::from_utf8(head).unwrap();
        let head = format!("{{{more}{}", head.strip_prefix('{').unwrap());
        let length = (head.len() as u32).to_le_bytes();
        Network::load(&[&file[..5], &length, head.as_bytes(), numbers].concat())
    }

    /// Noise goes to the PA, and the hall sends it back as loud as `comes_back` says. The gains of the bands after
    /// 2 s, of weights with that push.
    fn pushed(push: &str, comes_back: f32) -> Vec<f32> {
        let mut net = with_in_head(push).unwrap();
        net.hall_fades(&vec![
            comes_back / crate::DELAYS as f32;
            crate::DELAYS * crate::PLACES
        ]);
        let n = net.setup.window / 2 + 1;
        let (mic, sent) = (vec![1e-3; n], vec![1e-3; n]);
        let (mut gains, mut shares) = (vec![0.0; n], vec![0.0; n]);
        for _ in 0..1_500 {
            let heard = Heard {
                mic: &mic,
                back: &mic,
                same: &mic,
                sent: &sent,
            };
            net.gains_and_shares(&heard, &mut gains, &mut shares);
        }
        net.bands[..net.setup.bands].to_vec()
    }

    #[test]
    fn a_copy_shares_the_weights_and_nothing_else() {
        let mut first = with_in_head("").unwrap();
        let mut copy = first.clone();
        let mut alone = with_in_head("").unwrap();
        assert!(first.shares_weights(&copy) && !first.shares_weights(&alone));
        let [mut a, mut b, mut other] = [(); 3].map(|()| vec![0.0; 513]);
        for step in 0..300 {
            let power = (0..513).map(|bin| 1e-3 * ((step * 7 + bin) % 11) as f32);
            let power: Vec<f32> = power.collect();
            let louder: Vec<f32> = power.iter().map(|p| 30.0 * p).collect();
            first.gains(&power, &mut a);
            copy.gains(&louder, &mut other);
            alone.gains(&power, &mut b);
            assert_eq!(a, b);
        }
        assert_ne!(a, other);
    }

    #[test]
    fn a_band_is_turned_down_harder_only_where_the_return_is_a_part_of_it() {
        // All that is heard must come back; nothing of it; and a tenth of it, 10 dB below, half way between the two.
        for (comes_back, power) in [(1.0, 2.0), (1e-3, 1.0), (0.1, 1.5)] {
            let (as_it_says, harder) = (
                pushed("", comes_back),
                pushed("\"push\": 2.0, ", comes_back),
            );
            for (k, (a, b)) in as_it_says.iter().zip(&harder).enumerate() {
                assert!(
                    (a.powf(power) - b).abs() < 0.01,
                    "band {k}, {comes_back}: {a} became {b}"
                );
            }
        }
    }

    #[test]
    fn a_push_that_makes_no_sense_is_refused() {
        for push in ["0.5", "50", "-2"] {
            assert!(
                with_in_head(&format!("\"push\": {push}, ")).is_err(),
                "{push}"
            );
        }
    }

    /// Noise that goes to the PA and comes back after 32 ms, 6 dB quieter, and one table that says so and one that
    /// knows of nothing. What is let through of the return alone and of a voice 20 dB above it, dB, once with a
    /// prediction that leaves all of the return and once with one that knows it all.
    #[test]
    fn no_more_than_what_is_left_without_the_return_goes_through() {
        let through = |part: f32, exact: bool, louder: f32| {
            let mut net = Network::load(include_bytes!("../tests/data/pair.dfnn")).unwrap();
            let n = net.setup.window / 2 + 1;
            let mut table = vec![0.0; crate::DELAYS * crate::PLACES];
            table[5 * crate::PLACES..6 * crate::PLACES].fill(part);
            net.hall_fades(&table);
            let (mut gains, mut shares) = (vec![0.0; n], vec![0.0; n]);
            let sent = vec![1e-2; n];
            let back = vec![2.5e-3; n];
            let mut mean = 0.0;
            for step in 0..3_000 {
                // First the return is alone for a while.
                let voice = if step < 2_000 { 1.0 } else { louder };
                let mic: Vec<f32> = back.iter().map(|b| b * voice).collect();
                let known = if exact { &back } else { &table[..1].repeat(n) };
                let heard = Heard {
                    mic: &mic,
                    back: known,
                    same: known,
                    sent: &sent,
                };
                // The network of the tests was never trained; all that counts is what the rule makes of a better answer.
                let stays = net.stays.clone();
                net.gains_and_shares(&heard, &mut gains, &mut shares);
                net.stays = stays;
                net.bands.fill(1.0);
                net.leave_out_the_return(&heard);
                mean = net.bands[..net.setup.bands].iter().sum::<f32>() / net.setup.bands as f32;
            }
            20.0 * mean.log10()
        };
        assert!(
            through(0.0, false, 1.0) > -0.1,
            "nothing is known of a hall"
        );
        assert!(through(0.25, false, 1.0) < -25.0, "the return alone");
        assert!(through(0.25, false, 100.0) > -0.2, "a voice far above it");
        // Beside a voice 5 dB above it a part has to go, and nothing when the prediction has taken it already.
        assert!(through(0.25, false, 4.0) < -2.0, "a voice little above it");
        assert!(through(0.25, true, 4.0) > -0.2, "the return is foretold");
    }

    /// The table of a hall knows only the mean of neighbours, and one frequency comes back 10 dB louder than that. What
    /// goes through there when the return is alone, dB, at first and after 10 s, and beside it for a voice far above.
    #[test]
    fn a_tone_that_the_hall_answers_louder_is_learned() {
        let mut net = Network::load(include_bytes!("../tests/data/pair.dfnn")).unwrap();
        let n = net.setup.window / 2 + 1;
        let mut table = vec![0.0; crate::DELAYS * crate::PLACES];
        table[5 * crate::PLACES..6 * crate::PLACES].fill(0.25);
        net.hall_fades(&table);
        let loud = net.edges.partition_point(|e| *e <= 100) - 1;
        let mut back = vec![2.5e-3; n];
        back[net.edges[loud]..net.edges[loud + 1]].fill(2.5e-2);
        let (sent, nothing) = (vec![1e-2; n], vec![0.0; n]);
        let (mut gains, mut shares) = (vec![0.0; n], vec![0.0; n]);
        let mut through = |voice: f32, steps: usize| {
            let mic: Vec<f32> = back.iter().map(|b| b * voice).collect();
            let heard = Heard {
                mic: &mic,
                back: &nothing,
                same: &nothing,
                sent: &sent,
            };
            for _ in 0..steps {
                let stays = net.stays.clone();
                net.gains_and_shares(&heard, &mut gains, &mut shares);
                net.stays = stays;
                net.bands.fill(1.0);
                net.leave_out_the_return(&heard);
            }
            [loud, loud + 2].map(|k| 20.0 * net.bands[k].log10())
        };
        let [first, _] = through(1.0, 40);
        let [then, _] = through(1.0, 7_500);
        assert!(
            then < -20.0,
            "{then} dB of the tone goes through, {first} at first"
        );
        let [_, beside] = through(100.0, 1);
        assert!(beside > -0.5, "{beside} dB of a voice beside it");
    }

    /// After a break in the sound nothing of before it is still on its way.
    #[test]
    fn no_return_is_expected_of_what_was_sent_before_a_break() {
        let mut net = Network::load(include_bytes!("../tests/data/pair.dfnn")).unwrap();
        let n = net.setup.window / 2 + 1;
        net.hall_fades(&vec![0.1; crate::DELAYS * crate::PLACES]);
        let (mut gains, mut shares, nothing) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let mut loudest = |net: &mut Network, sent: &[f32]| {
            for _ in 0..100 {
                let heard = Heard {
                    mic: &nothing,
                    back: &nothing,
                    same: &nothing,
                    sent,
                };
                net.gains_and_shares(&heard, &mut gains, &mut shares);
            }
            net.fading.level.iter().copied().fold(f32::MIN, f32::max)
        };
        assert!(loudest(&mut net, &vec![1e-2; n]) > -40.0, "nothing came");
        net.reset();
        assert!(loudest(&mut net, &nothing) < -150.0);
    }

    /// Rounding a weight moves it by half a step of its column at most, for
    /// any number of inputs and also with a column of zeros.
    #[test]
    fn a_product_is_as_exact_as_its_weights() {
        for (out, input) in [(1, 1), (5, 7), (24, 8), (33, 21), (64, 40)] {
            let rows: Vec<f32> = (0..out * input)
                .map(|k| {
                    if k % input == 3 {
                        0.0
                    } else {
                        (k as f32 * 0.7).sin()
                    }
                })
                .collect();
            let x: Vec<f32> = (0..input).map(|k| (k as f32 * 1.3).cos()).collect();
            let before: Vec<f32> = (0..out).map(|k| k as f32 / 9.0).collect();
            let mut y = before.clone();
            Matrix::new(&rows, out, input).add(&x, &mut y);
            let most: f32 = x.iter().map(|x| x.abs() / 127.0 / 2.0).sum();
            for (o, y) in y.iter().enumerate() {
                let row = &rows[o * input..][..input];
                let wanted: f32 = before[o] + row.iter().zip(&x).map(|(w, x)| w * x).sum::<f32>();
                assert!(
                    (y - wanted).abs() <= most + 1e-4,
                    "output {o} of {out}, {input} inputs: {y} instead of {wanted}"
                );
            }
        }
    }

    /// The multiplication is most of a step, and a host at 96 kHz gives a step 1.33 ms for everything. Turning one
    /// weight after the other into a number took 0.37 ms for a step in the hall, and a third more in a bad minute.
    #[test]
    fn two_weights_are_multiplied_at_once() {
        let (out, input) = (1536, 512);
        let rows: Vec<f32> = (0..out * input).map(|k| (k as f32 * 0.7).sin()).collect();
        let x: Vec<f32> = (0..input).map(|k| (k as f32 * 1.3).cos()).collect();
        let weights: Vec<i8> = rows.iter().map(|w| (w * 127.0) as i8).collect();
        let one_by_one = |y: &mut [f32]| {
            for (columns, x) in weights.chunks_exact(8 * out).zip(x.as_chunks::<8>().0) {
                let column: [&[i8]; 8] = std::array::from_fn(|i| &columns[i * out..][..out]);
                for (o, y) in y.iter_mut().enumerate() {
                    for (w, x) in column.iter().zip(x) {
                        *y = f32::from(w[o]).mul_add(*x, *y);
                    }
                }
            }
        };
        let mut matrix = Matrix::new(&rows, out, input);
        // The least of many, for other programs run as well.
        let least = |run: &mut dyn FnMut(&mut [f32])| {
            let mut y = vec![0.0; out];
            let took = (0..500).map(|_| {
                let start = std::time::Instant::now();
                run(std::hint::black_box(&mut y));
                start.elapsed()
            });
            took.min().unwrap().as_secs_f32()
        };
        let (new, old) = (
            least(&mut |y| matrix.add(&x, y)),
            least(&mut |y| one_by_one(y)),
        );
        assert!(new < 0.7 * old, "{:.2} of the time", new / old);
    }

    /// Whole numbers know no infinity. What has gone wrong before must not look like a sound.
    #[test]
    fn what_is_no_number_stays_none() {
        for broken in [f32::NAN, f32::INFINITY] {
            let mut y = [1.0; 40];
            Matrix::new(&[0.5; 40 * 3], 40, 3).add(&[0.1, broken, 0.2], &mut y);
            assert!(y.iter().all(|y| !y.is_finite()), "{y:?}");
        }
    }

    #[test]
    fn silence_adds_nothing() {
        let mut y = [1.0; 40];
        Matrix::new(&[0.5; 40 * 3], 40, 3).add(&[0.0; 3], &mut y);
        assert_eq!(y, [1.0; 40]);
    }

    /// The largest weights and the loudest inputs, all of one sign: the sum still fits.
    #[test]
    fn the_largest_sum_fits() {
        for input in [2, 512, 1024, 4096] {
            let mut y = [0.0; 1];
            Matrix::new(&vec![-1.0; input], 1, input).add(&vec![1.0; input], &mut y);
            assert!(
                (y[0] / input as f32 + 1.0).abs() < 1e-4,
                "{input}: {}",
                y[0]
            );
        }
    }

    #[test]
    fn the_gates_are_as_exact_as_the_library() {
        for k in -200_000..=200_000 {
            let x = k as f32 * 1e-3;
            assert!((sigmoid(x) - 1.0 / (1.0 + (-x).exp())).abs() < 3e-7, "{x}");
            assert!((tanh(x) - x.tanh()).abs() < 3e-7, "{x}");
        }
        assert!(sigmoid(f32::NAN).is_nan() && tanh(f32::NAN).is_nan());
    }
}
