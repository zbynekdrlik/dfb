//! How loud the return must be, by how the hall fades. `training/dfbtrain/fading.py` is the same thing for training.
//!
//! What was sent to the PA comes back later and quieter, and how much quieter for each delay and frequency is a table
//! of the hall. It says nothing about the phase. So a hand that moves does not harm it, while the canceller loses the
//! way of high tones there and expects too little: 6 to 10 dB in our hall, this within 3 dB.

use crate::{canceller::dot, stft::Ear};

/// The power that was sent is remembered as the mean of so many steps, 5.3 ms.
const BLOCK: usize = 4;
/// Groups of delays: how many, and of how many blocks each. Together 683 ms.
const GROUPS: [(usize, usize); 5] = [(8, 1), (4, 2), (4, 4), (4, 8), (4, 16)];
const BLOCKS: usize = 128;
/// Groups of the table, and its places on the frequency axis: every eighth frequency of a spectrum, 375 Hz apart.
pub const DELAYS: usize = 24;
pub(crate) const EVERY: usize = 8;
pub const PLACES: usize = 65;
/// What is expected where nothing is known, dB.
const NOTHING_DB: f32 = -200.0;

/// How many blocks each group of delays has, the soonest first.
pub(crate) fn groups() -> impl Iterator<Item = usize> {
    GROUPS
        .iter()
        .flat_map(|(count, blocks)| std::iter::repeat_n(*blocks, *count))
}

#[derive(Clone)]
pub(crate) struct Fading {
    bands: usize,
    /// The place of each band in the table, and the share of the next place.
    at: Vec<(usize, f32)>,
    /// The table at each band, one group after the other.
    way: Vec<f32>,
    /// The mean power of each block, a ring, and the block that is not whole yet.
    past: Vec<f32>,
    newest: usize,
    sum: Vec<f32>,
    steps: usize,
    /// Something was remembered since `level` was worked out.
    old: bool,
    /// Of each band, dB.
    pub(crate) level: Vec<f32>,
}

impl Fading {
    /// `edges` are those of the bands, as the network has them.
    pub(crate) fn new(edges: &[usize]) -> Self {
        let bands = edges.len() - 1;
        Self {
            bands,
            at: edges
                .windows(2)
                .map(|w| {
                    let middle = (w[0] + w[1] - 1) as f32 / 2.0 / EVERY as f32;
                    let place = (middle as usize).min(PLACES - 2);
                    (place, middle - place as f32)
                })
                .collect(),
            way: vec![0.0; DELAYS * bands],
            past: vec![0.0; BLOCKS * bands],
            newest: 0,
            sum: vec![0.0; bands],
            steps: 0,
            old: false,
            level: vec![NOTHING_DB; bands],
        }
    }

    /// After a break nothing of what was sent before it is on its way any more. The table stays.
    pub(crate) fn reset(&mut self) {
        self.past.fill(0.0);
        self.sum.fill(0.0);
        self.level.fill(NOTHING_DB);
        self.steps = 0;
        self.old = false;
    }

    /// `table` has one row of `PLACES` for each group of delays.
    pub(crate) fn learn(&mut self, table: &[f32]) {
        assert_eq!(table.len(), DELAYS * PLACES);
        let rows = self.way.chunks_exact_mut(self.bands);
        for (way, row) in rows.zip(table.as_chunks::<PLACES>().0) {
            for (w, (place, share)) in way.iter_mut().zip(&self.at) {
                *w = row[*place] + share * (row[place + 1] - row[*place]);
            }
        }
    }

    /// How many times the expected level to take from a band to be on the safe side. In a hand the return of the high
    /// tones swings around it, and single ones come back `louder` times as loud as their neighbours. The low ones hardly
    /// swing, and there the voice is.
    pub(crate) fn spare(&self, band: usize, louder: f32) -> f32 {
        let (place, share) = self.at[band];
        let high = (place as f32 + share - SWINGS[0]) / (SWINGS[1] - SWINGS[0]);
        let of = |times: f32| 1.0 + (times - 1.0) * high.clamp(0.0, 1.0);
        (of(SPARE) * of(louder)).clamp(1.0, MOST)
    }

    /// Takes the power of each band in the newest step that was sent. After that `level` is what must come back in this
    /// step.
    pub(crate) fn hear(&mut self, sent: impl Iterator<Item = f32>) {
        if std::mem::take(&mut self.old) {
            self.expect();
        }
        if self.steps == BLOCK {
            self.steps = 0;
            self.newest = (self.newest + BLOCKS - 1) % BLOCKS;
            let row = self.newest * self.bands..(self.newest + 1) * self.bands;
            for (p, s) in self.past[row].iter_mut().zip(&mut self.sum) {
                *p = std::mem::take(s) / BLOCK as f32;
            }
            self.expect();
        }
        for (s, p) in self.sum.iter_mut().zip(sent) {
            *s += p;
        }
        self.steps += 1;
    }

    /// One whole block of what was sent, while nobody asks what comes back.
    pub(crate) fn remember(&mut self, sent: impl Iterator<Item = f32>) {
        self.sum.fill(0.0);
        self.steps = 0;
        self.newest = (self.newest + BLOCKS - 1) % BLOCKS;
        let row = self.newest * self.bands..(self.newest + 1) * self.bands;
        for (p, s) in self.past[row].iter_mut().zip(sent) {
            *p = s;
        }
        self.old = true;
    }

    fn expect(&mut self) {
        let (mut block, bands) = (self.newest, self.bands);
        self.level.fill(0.0);
        for (way, blocks) in self.way.chunks_exact(bands).zip(groups()) {
            let share = 1.0 / blocks as f32;
            for _ in 0..blocks {
                let past = &self.past[block * bands..(block + 1) * bands];
                for ((l, w), p) in self.level.iter_mut().zip(way).zip(past) {
                    *l += share * w * p;
                }
                block = (block + 1) % BLOCKS;
            }
        }
        for l in &mut self.level {
            *l = 10.0 * (*l + 1e-20).log10();
        }
    }
}

/// How many times the level that is expected may come back at high tones, how many times at most where the hall answers
/// a tone louder than its neighbours, and from where to where in the places the high ones begin, 1 to 2 kHz.
const SPARE: f32 = 1.9;
const MOST: f32 = 20.0;
const SWINGS: [f32; 2] = [2.7, 5.3];
/// So many blocks are remembered to learn from, 12 s, and one of `SPARSE` is looked at: neighbours hear nearly the same.
const MEMORY: usize = 2_250;
const SPARSE: usize = 2;
/// So many looks must hold a return that is loud enough before anything is learned from them.
const LEAST: usize = 50;
/// So many places are learned in one turn, and every so many turns a place is looked for at all levels, not only near
/// the one it had.
const PLACES_AT_ONCE: usize = 17;
const AGAIN: usize = 16;
/// What is there all the time: 3 of 100 looks are quieter.
const HISS: f32 = 0.03;
/// How often the return is heard alone, how much its power swings then (as the shape of a gamma distribution), and
/// over how much a voice may be louder than it, as a natural logarithm: 40 dB.
const ALONE: f32 = 0.3;
const SHAPE: f32 = 4.0;
const LOUDER: f32 = 9.2;
/// A lower level is as good as a higher one that explains what was heard better only by this (as a logarithm).
const AS_GOOD: f32 = 3.0;
/// How far the level of the straight sound beside the hall's usually is from what the low tones say, dB.
const SPREAD: f32 = 3.0;
/// A voice that stays as loud as it is looks like its own return. So only those looks count in which it is quieter now
/// than this part of what it was when the return set out.
const ENDS: f32 = 0.25;
/// How strongly the table stays as it is.
const STAYS: f32 = 30.0;
/// A hall that nobody has heard yet fades by 60 dB in 0.7 s.
const USUAL: f32 = 0.7;

/// The first so many groups of delays, up to 43 ms, belong to the straight sound of the loudspeakers, the others to the
/// hall that fades.
pub(crate) const STRAIGHT: usize = 8;
const HALL: usize = DELAYS - STRAIGHT;
/// Up to this place, 1.1 kHz, the slow search knows the way in any hand, and with it how loud the straight sound is.
const NEAR: usize = 3;

const HOP: usize = 64;
const N_FFT: usize = 1024;

/// Learns the table beside the sound, from the microphone and what was sent. A voice only ever adds to the return, and
/// between the words the return is alone: the table is the one by which every moment is either just as loud as expected
/// or louder.
///
/// The straight sound is hardly ever heard alone, for the voice still sounds when it comes. Left to itself its part of
/// the table would take the voice for a return. So the slow search says when it comes, and only its level is learned.
pub(crate) struct Listener {
    mic: Ear,
    sent: Ear,
    /// The mean power at each place in each block, the newest last. A microphone that was off is no number.
    heard: Vec<f32>,
    past: Vec<f32>,
    /// Blocks until the silence of a microphone that was off is out of the window.
    off: usize,
    /// The hall and the level of the straight sound at each place.
    hall: Vec<[f32; HALL]>,
    level: [f32; PLACES],
    known: [bool; PLACES],
    /// The power of the straight sound at each delay and place, by the slow search, and the share of each delay in it.
    straight: [[f32; PLACES]; STRAIGHT],
    shares: [f32; STRAIGHT],
    turn: usize,
    looks: Vec<Look>,
}

/// One moment at one place.
struct Look {
    /// What was sent, at the delays of the straight sound and at those of the hall.
    straight: f32,
    hall: [f32; HALL],
    heard: f32,
}

/// The mean power that is due at each place, from that of every frequency, of which `every` go from one place to the
/// next.
pub(crate) fn by_place(power: &[f32], every: usize) -> [f32; PLACES] {
    let (mut sum, mut all) = ([0.0; PLACES], [0.0; PLACES]);
    for (k, p) in power.iter().enumerate() {
        let (place, share) = (k / every, (k % every) as f32 / every as f32);
        for (place, share) in [(place, 1.0 - share), (place + 1, share)] {
            if place < PLACES {
                sum[place] += share * p;
                all[place] += share;
            }
        }
    }
    std::array::from_fn(|k| sum[k] / all[k])
}

/// How likely it is that the return is alone and that a voice is with it, when the microphone hears `ratio` times what
/// is expected.
fn alone_or_not(ratio: f32) -> [f32; 2] {
    let square = ratio * ratio;
    let fourth = square * square;
    // With the shape 4 this is 4^4 / 3!.
    const SCALE: f32 = 256.0 / 6.0;
    [
        ALONE * SCALE * fourth * (-SHAPE * ratio).exp(),
        (1.0 - ALONE) / LOUDER * fourth / (1.0 + fourth),
    ]
}

impl Listener {
    /// For sound at 48 kHz.
    pub(crate) fn new() -> Self {
        let forward = realfft::RealFftPlanner::<f32>::new().plan_fft_forward(N_FFT);
        let mut listener = Self {
            mic: Ear::new(forward.clone(), N_FFT, HOP),
            sent: Ear::new(forward, N_FFT, HOP),
            heard: vec![f32::NAN; PLACES * MEMORY],
            past: vec![0.0; PLACES * (MEMORY + BLOCKS)],
            off: 0,
            hall: vec![[0.0; HALL]; PLACES],
            level: [0.0; PLACES],
            known: [false; PLACES],
            straight: [[0.0; PLACES]; STRAIGHT],
            shares: [0.0; STRAIGHT],
            turn: 0,
            looks: Vec::with_capacity(MEMORY / SPARSE + 1),
        };
        listener.forget();
        listener
    }

    /// Another hall, or a hole in the sound.
    pub(crate) fn forget(&mut self) {
        self.heard.fill(f32::NAN);
        self.past.fill(0.0);
        self.known.fill(false);
        let mut at = 0;
        let usual: Vec<f32> = groups()
            .map(|blocks| {
                let later = (at as f32 + blocks as f32 / 2.0) * (BLOCK * HOP) as f32 / 48_000.0;
                at += blocks;
                blocks as f32 * 10f32.powf(-6.0 * later / USUAL)
            })
            .collect();
        for hall in &mut self.hall {
            hall.copy_from_slice(&usual[STRAIGHT..]);
        }
        // The straight sound is twice as loud as all that comes from the hall in the same time.
        self.level.fill(2.0 * usual[..STRAIGHT].iter().sum::<f32>());
    }

    /// The next piece of sound, of whole blocks. `on` is false when the microphone was off in it.
    pub(crate) fn hear(&mut self, on: bool, mic: &[f32], sent: &[f32]) {
        const LONG: usize = BLOCK * HOP;
        let new = mic.len() / LONG;
        for (all, length) in [(&mut self.heard, MEMORY), (&mut self.past, MEMORY + BLOCKS)] {
            for row in all.chunks_exact_mut(length) {
                row.copy_within(new.., 0);
            }
        }
        let pieces = mic
            .as_chunks::<LONG>()
            .0
            .iter()
            .zip(sent.as_chunks::<LONG>().0);
        for (k, (mic, sent)) in pieces.enumerate() {
            let mean = |ear: &mut Ear, sound: &[f32; LONG]| {
                let mut sum = [0.0; N_FFT / 2 + 1];
                for step in sound.as_chunks::<HOP>().0 {
                    ear.hear(step);
                    sum.iter_mut().zip(&ear.power).for_each(|(s, p)| *s += p);
                }
                by_place(&sum, EVERY).map(|p| p / BLOCK as f32)
            };
            let (heard, past) = (mean(&mut self.mic, mic), mean(&mut self.sent, sent));
            self.off = if on {
                self.off.saturating_sub(1)
            } else {
                N_FFT / LONG
            };
            for (place, (h, p)) in heard.into_iter().zip(past).enumerate() {
                self.heard[(place + 1) * MEMORY - new + k] =
                    if self.off > 0 { f32::NAN } else { h };
                self.past[(place + 1) * (MEMORY + BLOCKS) - new + k] = p;
            }
        }
    }

    /// Learns some of the places anew. `straight` is the power of the beginning of the way, by the slow search.
    pub(crate) fn learn(&mut self, straight: [[f32; PLACES]; STRAIGHT]) {
        self.straight = straight;
        let near = straight.map(|row| row[1..=NEAR].iter().sum::<f32>());
        let all = near.iter().sum::<f32>();
        self.shares = near.map(|n| n / (all + 1e-20));
        let turns = PLACES.div_ceil(PLACES_AT_ONCE);
        let first = self.turn % turns * PLACES_AT_ONCE;
        for place in first..(first + PLACES_AT_ONCE).min(PLACES) {
            let again = (self.turn / turns + place).is_multiple_of(AGAIN);
            self.learn_at(place, again);
        }
        self.turn += 1;
    }

    /// Fills `looks`.
    fn look_at(&mut self, place: usize) {
        let heard = &self.heard[place * MEMORY..(place + 1) * MEMORY];
        let past = &self.past[place * (MEMORY + BLOCKS)..(place + 1) * (MEMORY + BLOCKS)];
        // What was sent up to each block, so that every group is a difference.
        let mut sums = [0.0f64; MEMORY + BLOCKS + 1];
        for (k, p) in past.iter().enumerate() {
            sums[k + 1] = sums[k] + f64::from(*p);
        }
        self.looks.clear();
        for (k, heard) in heard.iter().enumerate().step_by(SPARSE) {
            if heard.is_nan() {
                continue;
            }
            // The newest that can be heard in a block is the one before it.
            let (mut end, mut groups) = (k + BLOCKS, groups());
            let mut next = || {
                let blocks = groups.next().expect("one for each delay");
                let mean = (sums[end] - sums[end - blocks]) / blocks as f64;
                end -= blocks;
                mean as f32
            };
            let mut now = 0.0;
            let straight: f32 = (self.shares.iter().enumerate())
                .map(|(delay, share)| {
                    let sent = next();
                    if delay == 0 {
                        now = sent;
                    }
                    share * sent
                })
                .sum();
            let hall = std::array::from_fn(|_| next());
            if now < ENDS * straight.max(loudness(&hall)) {
                self.looks.push(Look {
                    straight,
                    hall,
                    heard: *heard,
                });
            }
        }
    }

    fn learn_at(&mut self, place: usize, again: bool) {
        self.look_at(place);
        if self.looks.len() < LEAST {
            return;
        }
        let hiss = {
            let all = &self.heard[place * MEMORY..(place + 1) * MEMORY];
            let mut all: Vec<f32> = all.iter().copied().filter(|h| !h.is_nan()).collect();
            let at = (HISS * all.len() as f32) as usize;
            *all.select_nth_unstable_by(at, f32::total_cmp).1 + 1e-14
        };
        // At high tones the straight sound is louder beside the hall than it is lower down: loudspeakers point there.
        let near_hall = self.hall[1..=NEAR].iter().map(loudness).sum::<f32>();
        let near_straight = self
            .straight
            .iter()
            .flat_map(|row| &row[1..=NEAR])
            .sum::<f32>();
        let usual = 2.0 * near_straight / (near_hall + 1e-20);
        let (hall, level) = (&mut self.hall[place], &mut self.level[place]);
        let mut expected: Vec<[f32; 2]> = (self.looks.iter())
            .map(|look| [*level * look.straight, dot(&look.hall, hall)])
            .collect();
        // First both together, then each by itself.
        let near = -3..=3;
        let far = if again || !self.known[place] {
            -20..=15
        } else {
            near.clone()
        };
        let highest = louder(*far.end());
        let audible = (expected.iter()).filter(|[s, h]| (s + h) * highest > 0.3 * hiss);
        if audible.count() < LEAST {
            return;
        }
        let both = best_level(&self.looks, &expected, hiss, far, [true, true], |_| 0.0);
        *level *= both;
        hall.iter_mut().for_each(|w| *w *= both);
        expected.iter_mut().flatten().for_each(|e| *e *= both);
        // How much louder the straight sound is than it would be with the usual share of it, dB.
        for (part, moves) in [[true, false], [false, true]].into_iter().enumerate() {
            let apart = 10.0 * (*level / (usual * loudness(hall) + 1e-20) + 1e-20).log10();
            let sign = if part == 0 { 2.0 } else { -2.0 };
            let unusual = |step: i32| ((apart + sign * step as f32) / SPREAD).powi(2) / 2.0;
            let best = best_level(&self.looks, &expected, hiss, near.clone(), moves, unusual);
            expected.iter_mut().for_each(|e| e[part] *= best);
            if part == 0 {
                *level *= best;
            } else {
                hall.iter_mut().for_each(|w| *w *= best);
            }
        }
        // Then every delay of the hall by itself, by what is left when the return is alone.
        for _ in 0..3 {
            let (mut more, mut there) = ([STAYS; HALL], [STAYS; HALL]);
            for (look, [straight, _]) in self.looks.iter().zip(&expected) {
                let expected = straight + dot(&look.hall, hall) + hiss;
                let ratio = look.heard / expected;
                let [alone, not] = alone_or_not(ratio);
                let counts = alone / (alone + not + 1e-9) / expected;
                let sums = more.iter_mut().zip(&mut there);
                for ((m, t), (s, w)) in sums.zip(look.hall.iter().zip(&*hall)) {
                    let part = counts * s * w;
                    *m += part * ratio;
                    *t += part;
                }
            }
            for (w, (m, t)) in hall.iter_mut().zip(more.iter().zip(&there)) {
                *w *= m / t;
            }
        }
        self.known[place] = level.is_finite() && hall.iter().all(|w| w.is_finite());
        if !self.known[place] {
            *level = 1e-6;
            hall.fill(1e-6);
        }
    }

    /// The table as [`Fading`] takes it. Nothing is expected where nothing is known.
    pub(crate) fn table(&self) -> impl Iterator<Item = f32> {
        let row = |delay: usize, place: usize| {
            if !self.known[place] {
                0.0
            } else if delay >= STRAIGHT {
                self.hall[place][delay - STRAIGHT]
            } else if place <= NEAR {
                self.straight[delay][place]
            } else {
                self.level[place] * self.shares[delay]
            }
        };
        (0..DELAYS).flat_map(move |delay| (0..PLACES).map(move |place| row(delay, place)))
    }
}

/// So many steps of 2 dB.
fn louder(steps: i32) -> f32 {
    10f32.powf(0.2 * steps as f32)
}

/// How loud the hall is alone, from 43 to 85 ms.
fn loudness(hall: &[f32; HALL]) -> f32 {
    hall[..4].iter().sum::<f32>() / 4.0
}

/// By how much the parts of the expected level that may move have to be louder to explain what was heard. `unusual` is
/// what each number of steps costs, as a logarithm. Of levels that are nearly as good the lowest is taken when all parts
/// move: a return that nobody hears below the hiss is not expected.
fn best_level(
    looks: &[Look],
    expected: &[[f32; 2]],
    hiss: f32,
    steps: std::ops::RangeInclusive<i32>,
    moves: [bool; 2],
    unusual: impl Fn(i32) -> f32,
) -> f32 {
    let explains: Vec<(f32, f32)> = steps
        .map(|step| {
            let by = moves.map(|moves| if moves { louder(step) } else { 1.0 });
            let sum: f32 = (looks.iter().zip(expected))
                .map(|(look, e)| {
                    let expected = e[0] * by[0] + e[1] * by[1] + hiss;
                    let [alone, not] = alone_or_not(look.heard / expected);
                    (alone + not + 1e-6).ln()
                })
                .sum();
            (louder(step), sum - unusual(step))
        })
        .collect();
    let best = explains
        .iter()
        .fold(f32::MIN, |most, (_, sum)| sum.max(most));
    let nearly = if moves == [true, true] { AS_GOOD } else { 0.0 };
    let level = explains.iter().find(|(_, sum)| *sum >= best - nearly);
    level.map_or(1.0, |(louder, _)| *louder)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_groups_are_as_long_as_the_memory() {
        assert_eq!(groups().count(), DELAYS);
        assert_eq!(groups().sum::<usize>(), BLOCKS);
    }

    fn noise(len: usize, mut dice: u32) -> Vec<f32> {
        (0..len)
            .map(|_| {
                dice = dice.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                dice as f32 / u32::MAX as f32 - 0.5
            })
            .collect()
    }

    /// The mean of the table over some delays, dB, at one place.
    fn mean_db(table: &[f32], delays: std::ops::Range<usize>, place: usize) -> f32 {
        let count = delays.len() as f32;
        10.0 * (delays.map(|d| table[d * PLACES + place]).sum::<f32>() / count + 1e-20).log10()
    }

    /// Words of noise into a microphone in front of a loudspeaker, with what comes back of them. The return is alone
    /// only now and then, and the voice still sounds whenever the straight sound comes.
    #[test]
    fn a_hall_is_learned_beside_the_words() {
        const LONG: usize = 14 * 48_000 / 256 * 256;
        const FIRST: usize = 900;
        let (hiss, loud) = (noise(LONG, 3), noise(LONG / 1_440 + 1, 7));
        let words: Vec<f32> = (noise(LONG, 1).iter().enumerate())
            .map(|(n, x)| {
                let speaks = [true, true, false, true, false][n / 9_600 % 5];
                // Every 30 ms another sound, over 30 dB.
                x * f32::from(speaks) * 0.1 * 10f32.powf(1.5 * loud[n / 1_440])
            })
            .collect();
        // The straight sound, and a hall that fades by 60 dB in 0.6 s.
        let way: Vec<(usize, f32)> = std::iter::once((FIRST, 0.5))
            .chain((0..150).map(|k| {
                let at = 2_000 + k * 97;
                let sign = if k * k % 7 < 3 { 1.0 } else { -1.0 };
                (at, sign * 0.1 * 10f32.powf(-3.0 * at as f32 / 28_800.0))
            }))
            .collect();
        let back = |n: usize| -> f32 {
            let due = way.iter().filter(|(at, _)| *at <= n);
            due.map(|(at, w)| w * words[n - at]).sum()
        };
        let mic: Vec<f32> = (0..LONG)
            .map(|n| words[n] + back(n) + 1e-4 * hiss[n])
            .collect();
        // The powers the way really has. The first group ends at 448 samples.
        let mut wanted = [0.0f32; DELAYS];
        for (at, w) in &way {
            let mut end = 192;
            let delay = groups().position(|blocks| {
                end += blocks * BLOCK * HOP;
                *at < end
            });
            wanted[delay.expect("a way as long as the table")] += w * w;
        }
        // The slow search has found it 3 dB too quiet, as it does while a hand moves.
        let straight: [_; STRAIGHT] = std::array::from_fn(|delay| [wanted[delay] / 2.0; PLACES]);
        let mut listener = Listener::new();
        assert!(listener.table().all(|part| part == 0.0), "nothing is known");
        let pieces = mic.as_chunks::<6_144>().0.iter();
        for (mic, sent) in pieces.zip(words.as_chunks::<6_144>().0) {
            listener.hear(true, mic, sent);
            listener.learn(straight);
        }
        let table: Vec<f32> = listener.table().collect();
        let wanted: Vec<f32> = wanted.iter().flat_map(|w| [*w; PLACES]).collect();
        for (name, delays) in [("hall", STRAIGHT..20), ("straight", 0..STRAIGHT)] {
            let mut wrong: Vec<f32> = (5..50)
                .map(|place| {
                    let is = |table: &[f32]| mean_db(table, delays.clone(), place);
                    is(&table) - is(&wanted)
                })
                .collect();
            wrong.sort_by(f32::total_cmp);
            let [least, middle, most] = [4, 22, 40].map(|k| wrong[k]);
            println!("{name}: wrong by {middle:.1} dB, {least:.1} to {most:.1} dB");
            assert!(
                middle.abs() < 3.0 && least > -6.0 && most < 6.0,
                "{name}: {wrong:?}"
            );
        }
    }
}
