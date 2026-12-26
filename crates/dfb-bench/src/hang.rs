//! How much hangs on behind the words, dB: the "bathroom" the owner heard in one hall although nothing whistled
//! there (25.12.2026). In that hall 200 to 800 Hz stayed behind the words, more than with today's channel.
//!
//! Not a limit yet, only a number: it rests on three halls and one pair of ears.

use realfft::RealFftPlanner;

/// 40 ms, looked at every 20 ms.
const SIZE: usize = 1920;
const STEP: usize = 960;
const FROM_HZ: f32 = 200.0;
const TO_HZ: f32 = 800.0;
/// A word: within 12 dB of the loud moments. Behind it: 30 dB under them, at most 0.2 s later.
const WORD_DB: f32 = -12.0;
const QUIET_DB: f32 = -30.0;
const BEHIND: usize = 10;

/// Level of `got` between 200 and 800 Hz just behind the words, against the same in the loud moments of the voice.
/// `None` for a voice that never pauses after a word.
pub fn hangs_db(voice: &[f32], got: &[f32], delay: usize) -> Option<f32> {
    let fft = RealFftPlanner::<f32>::new().plan_fft_forward(SIZE);
    let hz = |k: usize| k as f32 * crate::RATE / SIZE as f32;
    // The power of a look: all of it, and that of the band.
    let look = |x: &[f32]| -> (f32, f32) {
        let mut t: Vec<f32> = x
            .iter()
            .enumerate()
            .map(|(n, v)| v * (0.5 - 0.5 * (std::f32::consts::TAU * n as f32 / SIZE as f32).cos()))
            .collect();
        let mut s = fft.make_output_vec();
        fft.process(&mut t, &mut s)
            .expect("buffer sizes come from the plan");
        let band = s
            .iter()
            .enumerate()
            .filter(|(k, _)| (FROM_HZ..TO_HZ).contains(&hz(*k)));
        (
            s.iter().map(|c| c.norm_sqr()).sum(),
            band.map(|(_, c)| c.norm_sqr()).sum(),
        )
    };
    let len = voice.len().min(got.len().saturating_sub(delay));
    let looks: Vec<(f32, f32)> = (0..len.saturating_sub(SIZE))
        .step_by(STEP)
        .map(|at| {
            (
                look(&voice[at..at + SIZE]).0,
                look(&got[at + delay..at + delay + SIZE]).1,
            )
        })
        .collect();
    let mut sorted: Vec<f32> = looks.iter().map(|l| l.0).collect();
    sorted.sort_by(f32::total_cmp);
    let loud = *sorted.get(sorted.len() * 9 / 10)?;
    let above = |k: usize, db: f32| looks[k].0 > loud * 10f32.powf(db / 10.0);
    let mean = |chosen: &dyn Fn(usize) -> bool| {
        let p: Vec<f32> = (0..looks.len())
            .filter(|k| chosen(*k))
            .map(|k| looks[k].1)
            .collect();
        (!p.is_empty()).then(|| p.iter().sum::<f32>() / p.len() as f32)
    };
    let behind = mean(&|k| {
        !above(k, QUIET_DB) && (k.saturating_sub(BEHIND)..k).any(|before| above(before, WORD_DB))
    })?;
    let words = mean(&|k| above(k, WORD_DB))?;
    Some(10.0 * ((behind + 1e-20) / (words + 1e-20)).log10())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{RATE, from_db};

    fn speaks(n: usize) -> bool {
        (n as f32 / RATE) % 0.6 < 0.4
    }

    fn tone(hz: f32, size: f32, when: impl Fn(usize) -> bool) -> Vec<f32> {
        (0..4 * RATE as usize)
            .map(|n| {
                let wave = (std::f32::consts::TAU * hz * n as f32 / RATE).sin();
                if when(n) { size * wave } else { 0.0 }
            })
            .collect()
    }

    fn with(voice: &[f32], more: &[f32]) -> f32 {
        let got: Vec<f32> = voice.iter().zip(more).map(|(v, m)| v + m).collect();
        hangs_db(voice, &got, 0).expect("the voice pauses")
    }

    #[test]
    fn what_stays_behind_the_words_is_measured_against_the_words() {
        let voice = tone(400.0, 0.1, speaks);
        for db in [-30.0, -20.0, -10.0] {
            let hangs = with(&voice, &tone(500.0, 0.1 * from_db(db), |n| !speaks(n)));
            assert!((hangs - db).abs() < 1.5, "{hangs} for {db} dB");
        }
        assert!(hangs_db(&voice, &voice, 0).expect("pauses") < -35.0);
    }

    /// The hiss of an `s` or a whistle is not the bathroom, `swell` hears that.
    #[test]
    fn only_the_band_of_the_bathroom_counts() {
        let voice = tone(400.0, 0.1, speaks);
        let high = with(&voice, &tone(3000.0, 0.05, |n| !speaks(n)));
        assert!(high < -35.0, "{high} dB");
    }

    #[test]
    fn neither_level_nor_delay_change_it() {
        let voice = tone(400.0, 0.1, speaks);
        let tail = tone(500.0, 0.01, |n| !speaks(n));
        let got: Vec<f32> = voice.iter().zip(&tail).map(|(v, t)| v + t).collect();
        let later: Vec<f32> = [vec![0.0; 500], got.iter().map(|g| g * 0.25).collect()].concat();
        let (here, there) = (hangs_db(&voice, &got, 0), hangs_db(&voice, &later, 500));
        assert!((here.expect("pauses") - there.expect("pauses")).abs() < 0.1);
    }

    #[test]
    fn a_voice_without_pauses_says_nothing() {
        let voice = tone(400.0, 0.1, |_| true);
        assert_eq!(hangs_db(&voice, &voice, 0), None);
    }
}
