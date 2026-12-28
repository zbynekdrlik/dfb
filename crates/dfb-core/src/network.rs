//! The network: a gain for each band from the present and the past only.
//! `training/dfbtrain/{features,model}.py` is the same thing for training.

use crate::{FrameGain, Heard, PairGain, fading::Fading};
use serde::Deserialize;
use std::fmt;

const MAGIC: &[u8; 5] = b"DFNN1";
/// Power in a band below which nothing is compared, -120 dB.
const NOTHING: f32 = 1e-12;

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
    setup: Setup,
    edges: Vec<usize>,
    tensors: Vec<Entry>,
}

fn one() -> usize {
    1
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

/// A matrix stored by input: the product is a sum of whole columns, which the
/// compiler turns into vector instructions. A large network spends its time on
/// fetching weights that do not fit the fast memory of the processor, so each
/// is one byte, a share of the largest one in its column. The sound differs
/// by less than -80 dB from that of the whole weights.
struct Matrix {
    out: usize,
    by_input: Vec<i8>,
    /// What one step of a column is worth.
    unit: Vec<f32>,
}

impl Matrix {
    fn new(rows: &[f32], out: usize, input: usize) -> Self {
        let mut unit = vec![0.0f32; input];
        for row in rows.chunks_exact(input) {
            for (u, w) in unit.iter_mut().zip(row) {
                *u = u.max(w.abs() / f32::from(i8::MAX));
            }
        }
        let mut by_input = vec![0; rows.len()];
        for (o, row) in rows.chunks_exact(input).enumerate() {
            for (i, (w, u)) in row.iter().zip(&unit).enumerate() {
                // A column of zeros gives no number here, and that becomes 0.
                by_input[i * out + o] = (w / u).round() as i8;
            }
        }
        Self {
            out,
            by_input,
            unit,
        }
    }

    /// `y += self * x`, eight columns at a time: the running sum stays in the
    /// registers, and only the weights come from the memory.
    fn add(&self, x: &[f32], y: &mut [f32]) {
        const AT_ONCE: usize = 8;
        let n = self.out;
        let y = &mut y[..n];
        let mut blocks = self.by_input.chunks_exact(AT_ONCE * n);
        let (xs, last_x) = x.as_chunks::<AT_ONCE>();
        let (units, last_unit) = self.unit.as_chunks::<AT_ONCE>();
        for ((block, x), unit) in (&mut blocks).zip(xs).zip(units) {
            let column: [&[i8]; AT_ONCE] = std::array::from_fn(|i| &block[i * n..][..n]);
            let x: [f32; AT_ONCE] = std::array::from_fn(|i| x[i] * unit[i]);
            for (o, y) in y.iter_mut().enumerate() {
                let mut sum = *y;
                for i in 0..AT_ONCE {
                    sum = f32::from(column[i][o]).mul_add(x[i], sum);
                }
                *y = sum;
            }
        }
        let last = blocks.remainder().chunks_exact(n);
        for ((column, x), unit) in last.zip(last_x).zip(last_unit) {
            for (y, w) in y.iter_mut().zip(column) {
                *y = f32::from(*w).mul_add(x * unit, *y);
            }
        }
    }
}

struct Dense {
    w: Matrix,
    b: Vec<f32>,
}

impl Dense {
    fn run(&self, x: &[f32], y: &mut [f32]) {
        y.copy_from_slice(&self.b);
        self.w.add(x, y);
    }
}

struct Gru {
    input: Matrix,
    state: Matrix,
    input_b: Vec<f32>,
    state_b: Vec<f32>,
    from_input: Vec<f32>,
    from_state: Vec<f32>,
    h: Vec<f32>,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Gru {
    fn step(&mut self, x: &[f32]) {
        let n = self.h.len();
        self.from_input.copy_from_slice(&self.input_b);
        self.input.add(x, &mut self.from_input);
        self.from_state.copy_from_slice(&self.state_b);
        self.state.add(&self.h, &mut self.from_state);
        for k in 0..n {
            let reset = sigmoid(self.from_input[k] + self.from_state[k]);
            let keep = sigmoid(self.from_input[n + k] + self.from_state[n + k]);
            let new = (self.from_input[2 * n + k] + reset * self.from_state[2 * n + k]).tanh();
            self.h[k] = (1.0 - keep) * new + keep * self.h[k];
        }
    }
}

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
            || edges.len() != bands + 1
            || edges.first() != Some(&0)
            || edges.last() != Some(&bins)
            || edges.windows(2).any(|w| w[0] >= w[1])
            || setup.voice_bins[0] >= setup.voice_bins[1]
            || setup.voice_bins[1] > bins
        {
            return Err(bad("the bands do not fit the window"));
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
            edges,
            setup,
        })
    }

    /// Where the weights come from: code version, data, score.
    pub fn about(&self) -> &serde_json::Value {
        &self.about
    }

    /// Whether it also hears the return a canceller expects.
    pub fn hears_return(&self) -> bool {
        self.seen.len() > self.setup.bands
    }

    /// How the hall fades: the part of the power sent to the PA that comes back, one row of [`crate::PLACES`]
    /// frequencies for each of [`crate::DELAYS`] delays. Until somebody says so nothing is expected by it.
    pub fn hall_fades(&mut self, table: &[f32]) {
        self.fading.learn(table);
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
    fn expect(&mut self, sent: &[f32], at: usize) {
        let [least, most] = self.setup.range_db;
        let faded = self.fading.hear(means(&self.edges, sent));
        for (level, k) in faded.iter().zip(at..) {
            let level = (level - self.level).clamp(least, most);
            self.seen[k] = (level - self.mean[k]) * self.scale[k];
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
    }
}

impl PairGain for Network {
    fn hears_all(&self) -> bool {
        self.seen.len() > 2 * self.setup.bands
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
            self.compare(heard, 2 * bands);
            self.expect(heard.sent, 3 * bands);
        }
        self.think();
        self.spread_out(0, gains);
        self.spread_out(bands, shares);
    }
}

#[cfg(test)]
mod tests {
    use super::Matrix;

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
}
