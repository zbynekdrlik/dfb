//! How much the return of the hall swells beside the voice, dB. A loop far from running away can still whistle
//! with every word; `useful` does not see it (owner's ear, 25.12.2026).
//!
//! In every 10 ms and every band of the ear: how far does what was added to the voice stand above the level under
//! which the voice itself hides it. The masking is the usual simple one: a band hides sound 12 dB below it, less
//! and less in the bands beside it, and still a little after it has ended.
//!
//! When more than the voice is meant to be there, that is no whistling either: see [`Meant`].

use realfft::{RealFftPlanner, num_complex::Complex32};

const SIZE: usize = 2048;
const STEP: usize = 480;
const BANDS: usize = 78;
/// Two bands for each width of the ear's own filters, from 60 Hz to 16 kHz.
const PER_WIDTH: f32 = 2.0;
const HIDES_DB: f32 = -12.0;
/// How fast the hiding falls towards higher and lower bands, dB for each band.
const UP_DB: f32 = 8.0 / PER_WIDTH;
const DOWN_DB: f32 = 22.0 / PER_WIDTH;
/// And with every 10 ms.
const AFTER_DB: f32 = 2.0;
/// Quieter than this against the voice nobody hears it in a hall.
const FLOOR_DB: f32 = -50.0;
/// So many looks before and after one tell how much of the music is left: 0.2 s.
const AROUND: usize = 10;
/// Looks that a tone stands to be a whistle: a quarter of a second.
const STANDS: usize = 25;

/// What the microphone hears besides the voice without this channel, and is meant to. Each as long as the voice,
/// or empty for nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct Meant<'a> {
    /// What the hall brings back of the music that the PA plays. A processing may leave it, take it away like the
    /// return of the voice, or do anything between: the hall hears the music from the PA in any case. What is left
    /// of it is right, and a tone in the place of what was taken away is a whistle.
    pub music: &'a [f32],
    /// What comes straight from the stage, all of it as right as the voice. How much of it is lost is for
    /// [`crate::left::level_in_db`] to say; 3 dB of it lost beside the full return read as 1 to 1.5 dB of swelling
    /// here.
    pub direct: &'a [f32],
}

fn band(hz: f32) -> Option<usize> {
    let ear = |hz: f32| 21.4 * (1.0 + 0.00437 * hz).log10();
    let b = (ear(hz) - ear(60.0)) * PER_WIDTH;
    (b >= 0.0 && (b as usize) < BANDS).then_some(b as usize)
}

/// Where a band begins.
fn hz(band: usize) -> f32 {
    let ear = 21.4 * (1.0 + 0.00437 * 60.0f32).log10() + band as f32 / PER_WIDTH;
    (10f32.powf(ear / 21.4) - 1.0) / 0.00437
}

fn db(power: f32) -> f32 {
    10.0 * (power + 1e-20).log10()
}

/// One tone: how far it stands above what hides it, and about where.
#[derive(Clone, Copy, Debug)]
pub struct Whistle {
    pub db: f32,
    pub hz: f32,
}

/// How far what was added to the voice stands above what hides it, dB: every 10 ms and in every band.
pub struct StandsOut(Vec<[f32; BANDS]>);

impl StandsOut {
    /// The most in any band, for each 10 ms. Below zero the voice, and all else that is meant to be there, hides all
    /// of it.
    pub fn most_db(&self) -> Vec<f32> {
        (self.0.iter())
            .map(|bands| bands.iter().copied().fold(f32::MIN, f32::max))
            .collect()
    }

    /// All of it as one number: the mean over time of what stands out, zero where the voice hides everything.
    pub fn swell_db(&self) -> f32 {
        let most = self.most_db();
        most.iter().map(|d| d.max(0.0)).sum::<f32>() / most.len().max(1) as f32
    }

    /// The loudest tone that stands beside the voice: above what hides it for a quarter of a second in the same
    /// band. This is the single whistle that all turn round for, at whatever frequency; in a mean it is lost.
    pub fn whistle(&self) -> Whistle {
        let mut loudest = Whistle {
            db: f32::MIN,
            hz: 0.0,
        };
        for b in 0..BANDS {
            // It may stand right between two bands.
            let level = |look: &[f32; BANDS]| look[b].max(look[(b + 1).min(BANDS - 1)]);
            for looks in self.0.windows(STANDS) {
                let db = looks.iter().map(level).fold(f32::MAX, f32::min);
                if db > loudest.db {
                    loudest = Whistle { db, hz: hz(b + 1) };
                }
            }
        }
        loudest
    }
}

pub fn stands_out(voice: &[f32], meant: Meant, got: &[f32], delay: usize) -> StandsOut {
    let fft = RealFftPlanner::<f32>::new().plan_fft_forward(SIZE);
    let window: Vec<f32> = (0..SIZE)
        .map(|n| 0.5 - 0.5 * (std::f32::consts::TAU * n as f32 / SIZE as f32).cos())
        .collect();
    let bins: Vec<Option<usize>> = (0..=SIZE / 2)
        .map(|k| band(k as f32 * crate::RATE / SIZE as f32))
        .collect();
    let spectrum = |x: &[f32], at: usize| -> Vec<Complex32> {
        let mut s: Vec<Complex32> = fft.make_output_vec();
        if !x.is_empty() {
            let mut t: Vec<f32> = (x[at..at + SIZE].iter().zip(&window))
                .map(|(a, w)| a * w)
                .collect();
            fft.process(&mut t, &mut s)
                .expect("buffer sizes come from the plan");
        }
        s
    };
    let len = voice.len().min(got.len().saturating_sub(delay));
    let looks: Vec<Look> = (0..len.saturating_sub(SIZE))
        .step_by(STEP)
        .map(|at| Look {
            right: (spectrum(voice, at).iter().zip(&spectrum(meant.direct, at)))
                .map(|(v, d)| v + d)
                .collect(),
            music: spectrum(meant.music, at),
            got: spectrum(got, at + delay),
        })
        .collect();
    let goes: Vec<[(f32, f32); BANDS]> = looks.iter().map(|l| l.goes_with_music(&bins)).collect();
    let frames: Vec<([f32; BANDS], [f32; BANDS])> = (looks.iter().enumerate())
        .map(|(t, look)| {
            let near = &goes[t.saturating_sub(AROUND)..(t + AROUND + 1).min(goes.len())];
            look.own_and_added(&bins, &left_of_music(near))
        })
        .collect();
    let mut loud: Vec<f32> = frames.iter().map(|f| f.0.iter().sum()).collect();
    loud.sort_by(f32::total_cmp);
    let floor = db(loud.get(loud.len() * 9 / 10).copied().unwrap_or(0.0)) + FLOOR_DB;
    let mut hidden = [floor; BANDS];
    let looks = frames
        .iter()
        .map(|(own, added)| {
            for h in &mut hidden {
                *h = (*h - AFTER_DB).max(floor);
            }
            for (from, p) in own.iter().enumerate() {
                let level = db(*p) + HIDES_DB;
                for (to, h) in hidden.iter_mut().enumerate() {
                    let away = to as f32 - from as f32;
                    let falls = if away > 0.0 { UP_DB } else { -DOWN_DB };
                    *h = h.max(level - falls * away);
                }
            }
            std::array::from_fn(|b| db(added[b]) - hidden[b])
        })
        .collect();
    StandsOut(looks)
}

/// The spectra of one moment.
struct Look {
    /// The voice, and what comes straight from the stage.
    right: Vec<Complex32>,
    music: Vec<Complex32>,
    got: Vec<Complex32>,
}

impl Look {
    /// For each band: how what is there beside the right sound goes with the music, and the power of the music.
    fn goes_with_music(&self, bins: &[Option<usize>]) -> [(f32, f32); BANDS] {
        let mut sums = [(0.0, 0.0); BANDS];
        for (((r, m), g), b) in (self.right.iter().zip(&self.music).zip(&self.got)).zip(bins) {
            if let Some(b) = b {
                sums[*b].0 += ((g - r) * m.conj()).re;
                sums[*b].1 += m.norm_sqr();
            }
        }
        sums
    }

    /// For each band the power of all that is meant to be there, and of what was added to it.
    fn own_and_added(
        &self,
        bins: &[Option<usize>],
        left: &[f32; BANDS],
    ) -> ([f32; BANDS], [f32; BANDS]) {
        let (mut own, mut added) = ([0.0; BANDS], [0.0; BANDS]);
        for (((r, m), g), b) in (self.right.iter().zip(&self.music).zip(&self.got)).zip(bins) {
            if let Some(b) = b {
                own[*b] += (r + m).norm().powi(2);
                // What the processing took away is no whistling.
                added[*b] += (g.norm() - (r + m * left[*b]).norm()).max(0.0).powi(2);
            }
        }
        (own, added)
    }
}

/// The share of the music that is there in each band, between nothing and all, over the looks `near` one.
fn left_of_music(near: &[[(f32, f32); BANDS]]) -> [f32; BANDS] {
    std::array::from_fn(|b| {
        let (goes, power) = (near.iter()).fold((0.0, 0.0), |s, n| (s.0 + n[b].0, s.1 + n[b].1));
        if power > 0.0 {
            f32::clamp(goes / power, 0.0, 1.0)
        } else {
            0.0
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        RATE,
        closed_loop::{ClosedLoop, Nothing, rings},
        from_db,
        limit::critical_gain_db,
        rms,
        testing::{noise, test_room},
    };

    /// Half a second of it is a whistle, at any frequency; 0.1 s with every word is none, and neither is less sound.
    #[test]
    fn a_tone_that_stands_is_a_whistle() {
        let voice = words();
        let with_tone = |hz: f32, long: f32| -> Vec<f32> {
            (voice.iter().enumerate())
                .map(|(n, v)| {
                    let t = n as f32 / RATE;
                    let on = (2.0..2.0 + long).contains(&t);
                    v + if on {
                        0.03 * (std::f32::consts::TAU * hz * t).sin()
                    } else {
                        0.0
                    }
                })
                .collect()
        };
        let whistles = |got: &[f32]| stands_out(&voice, Meant::default(), got, 0).whistle();
        for hz in [600.0, 2_500.0, 9_800.0] {
            let (long, short) = (whistles(&with_tone(hz, 0.5)), whistles(&with_tone(hz, 0.1)));
            assert!(
                long.db > 6.0 && short.db < 0.0,
                "{long:?} and {short:?} at {hz} Hz"
            );
            assert!((long.hz / hz - 1.0).abs() < 0.12, "{long:?} at {hz} Hz");
        }
        let quiet: Vec<f32> = voice.iter().map(|v| v * 0.5).collect();
        assert!(whistles(&voice).db < 0.0 && whistles(&quiet).db < 0.0);
    }

    fn swell_db(voice: &[f32], got: &[f32], delay: usize) -> f32 {
        swell_beside_db(voice, Meant::default(), got, delay)
    }

    fn swell_beside_db(voice: &[f32], meant: Meant, got: &[f32], delay: usize) -> f32 {
        stands_out(voice, meant, got, delay).swell_db()
    }

    /// Words of a voice at 140 Hz with all its harmonics: 0.4 s on, 0.2 s off.
    fn words() -> Vec<f32> {
        let mut phase = 0.0f32;
        (0..4 * RATE as usize)
            .map(|n| {
                let t = n as f32 / RATE;
                phase += 140.0 * (1.0 + 0.05 * (3.0 * t).sin()) / RATE;
                let speaks = (t % 0.6) < 0.4;
                let wave: f32 = (1..40)
                    .map(|h| (std::f32::consts::TAU * phase * h as f32).sin() / h as f32)
                    .sum();
                if speaks { 0.05 * wave } else { 0.0 }
            })
            .collect()
    }

    /// A tone of `hz` that swells with every word and dies after it, at its
    /// loudest `db` against the voice.
    fn whistle(voice: &[f32], hz: f32, db: f32) -> Vec<f32> {
        let level = rms(voice) * 2f32.sqrt() * from_db(db);
        let mut size = 0.0f32;
        (voice.iter().enumerate())
            .map(|(n, _)| {
                let t = n as f32 / RATE;
                let goal = if (t % 0.6) < 0.4 { level } else { 0.0 };
                size += (goal - size) / (0.05 * RATE);
                size * (std::f32::consts::TAU * hz * t).sin()
            })
            .collect()
    }

    fn with(voice: &[f32], more: &[f32]) -> f32 {
        let got: Vec<f32> = voice.iter().zip(more).map(|(v, m)| v + m).collect();
        swell_db(voice, &got, 0)
    }

    /// All of these at once, each as loud as its number says.
    fn mix(parts: &[(&[f32], f32)]) -> Vec<f32> {
        let at = |n: usize| parts.iter().map(|(x, size)| size * x[n]).sum();
        (0..parts[0].0.len()).map(at).collect()
    }

    /// Noise so many dB against the voice.
    fn music(voice: &[f32], seed: u64, db: f32) -> Vec<f32> {
        let x = noise(voice.len(), seed);
        let size = rms(voice) * from_db(db) / rms(&x);
        x.iter().map(|x| x * size).collect()
    }

    #[test]
    fn the_voice_alone_does_not_swell() {
        let voice = words();
        assert!(swell_db(&voice, &voice, 0) < 0.01);
        let quieter: Vec<f32> = voice.iter().map(|v| v * 0.5).collect();
        assert!(swell_db(&voice, &quieter, 0) < 0.01, "less is no whistling");
        let later = [vec![0.0; 64], voice.clone()].concat();
        assert!(swell_db(&voice, &later, 64) < 0.01);
    }

    /// What the owner heard: far quieter than the voice and with every word.
    #[test]
    fn a_tone_that_swells_with_every_word_counts_although_nothing_runs_away() {
        let voice = words();
        let quiet = whistle(&voice, 2900.0, -12.0);
        let mic: Vec<f32> = voice.iter().zip(&quiet).map(|(v, q)| v + q).collect();
        assert!(!rings(&voice, &mic), "the old measure is deaf to it");
        let (soft, loud) = (
            with(&voice, &quiet),
            with(&voice, &whistle(&voice, 2900.0, -6.0)),
        );
        assert!(soft > 5.0, "{soft} dB");
        assert!(loud > soft + 3.0, "{loud} after {soft} dB");
    }

    /// The same energy where the voice covers it, spread out as a hall does.
    #[test]
    fn what_the_voice_hides_does_not_count() {
        let voice = words();
        let tone = with(&voice, &whistle(&voice, 2900.0, -25.0));
        let same: Vec<f32> = voice.iter().map(|v| v * from_db(-25.0)).collect();
        let hidden = with(&voice, &same);
        assert!(hidden < 0.1, "{hidden} dB");
        assert!(tone > 1.0, "{tone} dB");
        let inaudible = with(&voice, &whistle(&voice, 2900.0, -70.0));
        assert!(inaudible < 0.1, "{inaudible} dB");
    }

    /// The hall hears the music from the PA in any case, whatever a processing does with its return.
    #[test]
    fn any_share_of_the_music_is_right_and_a_whistle_beside_it_is_not() {
        let voice = words();
        let (music, tone) = (music(&voice, 5, -10.0), whistle(&voice, 2900.0, -6.0));
        let beside = |got: &[f32]| {
            let meant = Meant {
                music: &music,
                direct: &[],
            };
            swell_beside_db(&voice, meant, got, 0)
        };
        for left in [0.0, 0.3, 0.7, 1.0] {
            let right = [(&voice[..], 1.0), (&music[..], left)];
            let (none, some) = (
                beside(&mix(&right)),
                beside(&mix(&[right[0], right[1], (&tone, 1.0)])),
            );
            assert!(none < 1e-3, "{none} dB with {left} of the music");
            assert!(some > 2.0, "{some} dB with {left} of the music");
        }
        let all = mix(&[(&voice, 1.0), (&music, 1.0)]);
        assert!(swell_db(&voice, &all, 0) > 1.0, "nobody said it is meant");
    }

    /// A tone of the music is gone, and a whistle as loud came in its place.
    #[test]
    fn a_whistle_where_the_music_was_taken_away_counts() {
        let voice = words();
        let (music, tone) = (whistle(&voice, 1000.0, -6.0), whistle(&voice, 1012.0, -6.0));
        let meant = Meant {
            music: &music,
            direct: &[],
        };
        let of = |got: &[f32]| swell_beside_db(&voice, meant, got, 0);
        let instead = of(&mix(&[(&voice, 1.0), (&tone, 1.0)]));
        let beside = of(&mix(&[(&voice, 1.0), (&music, 1.0), (&tone, 1.0)]));
        assert!(instead > 0.7 * beside, "{instead}, beside it {beside} dB");
        assert!(beside > 2.0, "{beside} dB");
    }

    #[test]
    fn what_comes_straight_from_the_stage_is_as_right_as_the_voice() {
        let voice = words();
        let (music, direct) = (music(&voice, 5, -10.0), music(&voice, 6, -10.0));
        let tone = whistle(&voice, 2900.0, -6.0);
        let meant = Meant {
            music: &music,
            direct: &direct,
        };
        let of = |got: &[f32]| swell_beside_db(&voice, meant, got, 0);
        let right = [(&voice[..], 1.0), (&direct[..], 1.0), (&music[..], 0.6)];
        assert!(of(&mix(&right)) < 1e-3, "{} dB", of(&mix(&right)));
        let more = mix(&[right[0], right[1], right[2], (&tone, 1.0)]);
        assert!(of(&more) > 2.0, "{} dB", of(&more));
    }

    #[test]
    fn silence_that_is_meant_changes_nothing() {
        let voice = words();
        let got = mix(&[(&voice, 1.0), (&whistle(&voice, 2900.0, -6.0), 1.0)]);
        let silence = vec![0.0; voice.len()];
        let meant = Meant {
            music: &silence,
            direct: &silence,
        };
        assert_eq!(
            stands_out(&voice, meant, &got, 0).most_db(),
            stands_out(&voice, Meant::default(), &got, 0).most_db()
        );
    }

    #[test]
    fn it_grows_long_before_the_loop_rings() {
        let voice = words();
        for seed in 0..4 {
            let room = test_room(seed);
            let limit = critical_gain_db(room.start(), 500);
            let at = |under: f32| {
                let mut closed = ClosedLoop::new(&room, 500, limit - under, false);
                let mic = closed.run(&voice, &mut Nothing).mic;
                assert!(!rings(&voice, &mic), "room {seed}, {under} dB under");
                swell_db(&voice, &mic, 0)
            };
            let (far, near) = (at(12.0), at(2.0));
            assert!(near > far + 2.0, "room {seed}: {far}, then {near} dB");
        }
    }
}
