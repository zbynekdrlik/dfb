//! Short tones beside the words. In the hall every other word whistled for a tenth of a second at 3 to 10 kHz, and
//! neither the mean of [`crate::swell`] nor its whistle of a quarter of a second said so (owner's ear, 28.12.2026).
//!
//! A tone counts when it stands above the sound on both sides of it in every look for 60 ms at one pitch, and the
//! dry voice has nothing as loud there at that moment. So the voice's own overtones and its `s` are none.

use realfft::RealFftPlanner;

const SIZE: usize = 2048;
const STEP: usize = 256;
/// Below it the voice's own overtones lie too close together to be told from a tone.
const FROM_HZ: f32 = 1_200.0;
/// So far above the sound this many bins away on both sides.
const ABOVE_DB: f32 = 10.0;
const ASIDE: usize = 5;
/// So much more than the dry voice has there.
const MORE_DB: f32 = 6.0;
/// Looks that it stands: 60 ms. Each look hears 43 ms, so a click of 10 ms is none and one of 20 ms may be.
const STANDS: usize = 11;
/// Quieter than this against the voice nobody hears it in a hall.
const FLOOR_DB: f32 = -50.0;
/// Somebody speaks where the voice is no quieter than this against its loud moments.
const SPEAKS_DB: f32 = -20.0;

/// One of them: how loud against the loud moments of the voice, and where.
#[derive(Clone, Copy, Debug)]
pub struct ShortTone {
    pub db: f32,
    pub hz: f32,
}

/// All of them, and for how long somebody spoke.
#[derive(Clone, Debug)]
pub struct ShortTones {
    pub tones: Vec<ShortTone>,
    pub spoken_s: f32,
}

impl ShortTones {
    pub fn in_ten_seconds(&self) -> f32 {
        self.tones.len() as f32 * 10.0 / self.spoken_s.max(1.0)
    }
}

/// `got` holds the voice as loud as `voice`, `delay` samples later.
pub fn short_tones(voice: &[f32], got: &[f32], delay: usize) -> ShortTones {
    let len = voice.len().min(got.len().saturating_sub(delay));
    let own = Levels::of(&voice[..len]);
    let all = Levels::of(got.get(delay..delay + len).unwrap_or(&[]));
    let loudness = own.loudness();
    let mut sorted = loudness.clone();
    sorted.sort_by(f32::total_cmp);
    let loud = (sorted.get(sorted.len() * 9 / 10).copied()).unwrap_or(f32::MIN);
    let spoken = loudness.iter().filter(|l| **l > loud + SPEAKS_DB).count();
    let stands = all.stands(loud + FLOOR_DB);
    let more = |t: usize, f: usize| all.0[t][f] > own.most_near(t, f) + MORE_DB;
    let tones = (together(stands).iter())
        .filter(|tone| {
            let long = tone.iter().map(|p| p.0);
            let (first, last) = (long.clone().min(), long.max());
            let long = last.zip(first).map_or(0, |(l, f)| l - f + 1);
            long >= STANDS && 2 * tone.iter().filter(|p| more(p.0, p.1)).count() > tone.len()
        })
        .filter_map(|tone| {
            let loudest = |a: &&(usize, usize), b: &&(usize, usize)| {
                all.0[a.0][a.1].total_cmp(&all.0[b.0][b.1])
            };
            let (t, f) = tone.iter().max_by(loudest)?;
            Some(ShortTone {
                db: all.0[*t][*f] - loud,
                hz: hz(*f),
            })
        })
        .collect();
    ShortTones {
        tones,
        spoken_s: (spoken * STEP) as f32 / crate::RATE,
    }
}

fn hz(bin: usize) -> f32 {
    bin as f32 * crate::RATE / SIZE as f32
}

/// The level of every look and bin, dB. A sine reads its own level.
struct Levels(Vec<Vec<f32>>);

impl Levels {
    fn of(x: &[f32]) -> Self {
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(SIZE);
        let (mut spectrum, mut scratch) = (fft.make_output_vec(), fft.make_scratch_vec());
        let looks = x.windows(SIZE).step_by(STEP).map(|look| {
            let window =
                |n: usize| 0.5 - 0.5 * (std::f32::consts::TAU * n as f32 / SIZE as f32).cos();
            let mut t: Vec<f32> = (look.iter().enumerate())
                .map(|(n, s)| s * window(n))
                .collect();
            fft.process_with_scratch(&mut t, &mut spectrum, &mut scratch)
                .expect("buffer sizes come from the plan");
            let size = 4.0 / SIZE as f32;
            (spectrum.iter())
                .map(|c| crate::db(c.norm() * size))
                .collect()
        });
        Self(looks.collect())
    }

    /// All of a look above 150 Hz.
    fn loudness(&self) -> Vec<f32> {
        let power = |look: &Vec<f32>| -> f32 {
            (look.iter().enumerate())
                .filter(|(f, _)| hz(*f) > 150.0)
                .map(|(_, l)| 10f32.powf(l / 10.0))
                .sum()
        };
        (self.0.iter())
            .map(|look| 10.0 * (power(look) + 1e-20).log10())
            .collect()
    }

    /// The most within two looks and one bin.
    fn most_near(&self, t: usize, f: usize) -> f32 {
        let looks = &self.0[t.saturating_sub(2)..(t + 3).min(self.0.len())];
        (looks.iter())
            .flat_map(|look| &look[f.saturating_sub(1)..(f + 2).min(look.len())])
            .fold(f32::MIN, |a, b| a.max(*b))
    }

    /// Where a tone stands: a peak above both sides, that goes on for [`STANDS`] looks within one bin.
    fn stands(&self, floor: f32) -> Vec<Vec<bool>> {
        let bins = self.0.first().map_or(0, Vec::len);
        let least = |look: &[f32], f: usize| look[f - 1].min(look[f]).min(look[f + 1]);
        let from = (0..bins).find(|f| hz(*f) >= FROM_HZ).unwrap_or(bins);
        let peak = |look: &[f32], f: usize| {
            f >= from
                && f + ASIDE + 1 < bins
                && look[f] > floor
                && look[f] >= look[f - 1].max(look[f + 1])
                && look[f] - least(look, f - ASIDE).max(least(look, f + ASIDE)) > ABOVE_DB
        };
        let peaks: Vec<Vec<bool>> = (self.0.iter())
            .map(|look| (0..bins).map(|f| peak(look, f)).collect())
            .collect();
        let mut stands = vec![vec![false; bins]; peaks.len()];
        for f in from..bins {
            let near = |t: &usize| (f - 1..(f + 2).min(bins)).any(|n| peaks[*t][n]);
            let mut t = 0;
            while t < peaks.len() {
                let end = (t..peaks.len()).find(|t| !near(t)).unwrap_or(peaks.len());
                if end - t >= STANDS {
                    (t..end).for_each(|t| stands[t][f] = peaks[t][f]);
                }
                t = end + 1;
            }
        }
        stands
    }
}

/// The looks and bins of each tone: what lies next to each other, also across a corner.
fn together(mut on: Vec<Vec<bool>>) -> Vec<Vec<(usize, usize)>> {
    let mut found = Vec::new();
    for t in 0..on.len() {
        for f in 0..on[t].len() {
            if !std::mem::take(&mut on[t][f]) {
                continue;
            }
            let (mut one, mut next) = (vec![(t, f)], 0);
            while let Some((t, f)) = one.get(next).copied() {
                next += 1;
                for t in t.saturating_sub(1)..(t + 2).min(on.len()) {
                    for f in f.saturating_sub(1)..(f + 2).min(on[t].len()) {
                        if std::mem::take(&mut on[t][f]) {
                            one.push((t, f));
                        }
                    }
                }
            }
            found.push(one);
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{RATE, from_db, testing::noise};
    use std::f32::consts::TAU;

    /// Seven words, each a vowel with overtones up to 8 kHz and then an `s`, without a pause between the two.
    fn words() -> Vec<f32> {
        let hiss = noise(4 * RATE as usize, 5);
        let mut phase = 0.0f32;
        (hiss.iter().enumerate())
            .map(|(n, hiss)| {
                let t = n as f32 / RATE;
                phase += 140.0 * (1.0 + 0.05 * (3.0 * t).sin()) / RATE;
                match t % 0.6 {
                    0.0..0.3 => (1..57)
                        .map(|h| (TAU * phase * h as f32).sin() / h as f32)
                        .sum(),
                    0.3..0.4 => 0.3 * hiss,
                    _ => 0.0,
                }
            })
            .map(|s: f32| 0.05 * s)
            .collect()
    }

    /// The words with a tone in each of them, `long` seconds from 0.1 s on.
    fn with_tone(voice: &[f32], hz: f32, size: f32, long: f32) -> Vec<f32> {
        (voice.iter().enumerate())
            .map(|(n, v)| {
                let t = n as f32 / RATE;
                let on = (0.1..0.1 + long).contains(&(t % 0.6));
                v + if on { size * (TAU * hz * t).sin() } else { 0.0 }
            })
            .collect()
    }

    #[test]
    fn the_voice_itself_has_none_at_any_loudness() {
        let voice = words();
        for db in [0.0, -6.0, 3.0] {
            let got: Vec<f32> = voice.iter().map(|v| v * from_db(db)).collect();
            let found = short_tones(&voice, &got, 0);
            assert!(found.tones.is_empty(), "{found:?} at {db} dB");
        }
    }

    #[test]
    fn a_whistle_of_a_tenth_of_a_second_in_each_word_counts_once_for_each() {
        let voice = words();
        // Lower down one of the seven may lie beside a loud overtone and not be seen.
        for hz in [3_100.0, 5_200.0, 9_800.0] {
            let found = short_tones(&voice, &with_tone(&voice, hz, 0.02, 0.1), 0);
            assert_eq!(found.tones.len(), 7, "{found:?}");
            assert!(found.tones.iter().all(|t| (t.hz / hz - 1.0).abs() < 0.01));
            // Four seconds, two thirds of them spoken.
            assert!((2.2..3.4).contains(&found.spoken_s), "{found:?}");
            assert!((found.in_ten_seconds() - 70.0 / found.spoken_s).abs() < 0.01);
        }
        let click = short_tones(&voice, &with_tone(&voice, 5_200.0, 0.02, 0.01), 0);
        // An overtone that happens to go on at the pitch of the click may make a tone of one.
        assert!(click.tones.len() < 2, "{click:?}");
    }

    #[test]
    fn a_tone_half_as_loud_reads_six_decibels_less_and_the_delay_is_known() {
        let voice = words();
        let loudest = |size: f32, delay: usize| {
            let mut got = vec![0.0; delay];
            got.extend(with_tone(&voice, 5_200.0, size, 0.2));
            let found = short_tones(&voice, &got, delay).tones;
            assert_eq!(found.len(), 7, "{found:?}");
            found.iter().map(|t| t.db).fold(f32::MIN, f32::max)
        };
        let (loud, half) = (loudest(0.02, 64), loudest(0.01, 0));
        assert!((loud - half - 6.0).abs() < 0.5, "{loud} and {half}");
    }

    /// The hall makes an overtone of the voice louder, which is no tone of its own as long as it is not much louder.
    #[test]
    fn what_the_voice_has_there_itself_is_none() {
        let voice = with_tone(&words(), 3_100.0, 0.01, 0.2);
        let louder = with_tone(&words(), 3_100.0, 0.015, 0.2);
        assert!(short_tones(&voice, &louder, 0).tones.is_empty());
        let much = with_tone(&words(), 3_100.0, 0.04, 0.2);
        assert_eq!(short_tones(&voice, &much, 0).tones.len(), 7);
    }

    #[test]
    fn nothing_is_nothing() {
        assert!(short_tones(&[], &[], 0).tones.is_empty());
        assert!(
            short_tones(&[0.0; 9_000], &[0.0; 9_000], 0)
                .tones
                .is_empty()
        );
        assert_eq!(
            short_tones(&[0.0; 9_000], &[0.0; 9_000], 0).in_ten_seconds(),
            0.0
        );
    }
}
