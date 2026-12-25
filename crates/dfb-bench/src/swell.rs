//! How much the return of the hall swells beside the voice, dB. A loop far from running away can still whistle
//! with every word; `useful` does not see it (owner's ear, 25.12.2026).
//!
//! In every 10 ms and every band of the ear: how far does what was added to the voice stand above the level under
//! which the voice itself hides it. The masking is the usual simple one: a band hides sound 12 dB below it, less
//! and less in the bands beside it, and still a little after it has ended.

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

fn band(hz: f32) -> Option<usize> {
    let ear = |hz: f32| 21.4 * (1.0 + 0.00437 * hz).log10();
    let b = (ear(hz) - ear(60.0)) * PER_WIDTH;
    (b >= 0.0 && (b as usize) < BANDS).then_some(b as usize)
}

fn db(power: f32) -> f32 {
    10.0 * (power + 1e-20).log10()
}

/// For each 10 ms: the most that stands out in any band, dB. Below zero the voice hides all of it.
pub fn stands_out_db(voice: &[f32], got: &[f32], delay: usize) -> Vec<f32> {
    let fft = RealFftPlanner::<f32>::new().plan_fft_forward(SIZE);
    let window: Vec<f32> = (0..SIZE)
        .map(|n| 0.5 - 0.5 * (std::f32::consts::TAU * n as f32 / SIZE as f32).cos())
        .collect();
    let bins: Vec<Option<usize>> = (0..=SIZE / 2)
        .map(|k| band(k as f32 * crate::RATE / SIZE as f32))
        .collect();
    let sizes = |x: &[f32]| -> Vec<f32> {
        let mut t: Vec<f32> = x.iter().zip(&window).map(|(a, w)| a * w).collect();
        let mut s: Vec<Complex32> = fft.make_output_vec();
        fft.process(&mut t, &mut s)
            .expect("buffer sizes come from the plan");
        s.iter().map(|c| c.norm()).collect()
    };
    let len = voice.len().min(got.len().saturating_sub(delay));
    let frames: Vec<([f32; BANDS], [f32; BANDS])> = (0..len.saturating_sub(SIZE))
        .step_by(STEP)
        .map(|at| {
            let (v, g) = (
                sizes(&voice[at..at + SIZE]),
                sizes(&got[at + delay..at + delay + SIZE]),
            );
            let (mut own, mut added) = ([0.0; BANDS], [0.0; BANDS]);
            for ((v, g), b) in v.iter().zip(&g).zip(&bins) {
                if let Some(b) = b {
                    own[*b] += v * v;
                    // What the processing took away is no whistling.
                    added[*b] += (g - v).max(0.0).powi(2);
                }
            }
            (own, added)
        })
        .collect();
    let mut loud: Vec<f32> = frames.iter().map(|f| f.0.iter().sum()).collect();
    loud.sort_by(f32::total_cmp);
    let floor = db(loud.get(loud.len() * 9 / 10).copied().unwrap_or(0.0)) + FLOOR_DB;
    let mut hidden = [floor; BANDS];
    frames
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
            (added.iter().zip(&hidden))
                .map(|(a, h)| db(*a) - h)
                .fold(f32::MIN, f32::max)
        })
        .collect()
}

/// All of it as one number: the mean over time of what stands out, zero where the voice hides everything.
pub fn swell_db(voice: &[f32], got: &[f32], delay: usize) -> f32 {
    let out = stands_out_db(voice, got, delay);
    out.iter().map(|d| d.max(0.0)).sum::<f32>() / out.len().max(1) as f32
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
        testing::test_room,
    };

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
