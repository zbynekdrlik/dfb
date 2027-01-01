//! How often a part of the voice is missing for a moment. A processing that takes a little of everything makes a voice
//! quieter, which a hand on the fader mends, and up to 3 dB of that are no dent. One that takes much of a third octave, now
//! here and now there, makes it a strange one, and neither the mean loudness nor what whistles beside the words says so.

use realfft::RealFftPlanner;

/// 40 ms, looked at every 20 ms.
const SIZE: usize = 1920;
const STEP: usize = 960;
/// The third octaves: the middle of the lowest one, and how many.
const LOWEST_HZ: f32 = 160.0;
const BANDS: usize = 20;
/// Only the moments count in which a third octave is no quieter than this against its loudest ones.
const HEARD_DB: f32 = -20.0;
/// So much quieter it is missing.
const MISSING_DB: f32 = -3.0;

/// The part (0 to 1) of all pieces of the voice, a third octave for 40 ms each, that are missing in `kept`, which comes
/// `delay` samples later. Nothing for a silent voice.
pub fn dented(voice: &[f32], kept: &[f32], delay: usize) -> f32 {
    let fft = RealFftPlanner::<f32>::new().plan_fft_forward(SIZE);
    let bin = |hz: f32| (hz * SIZE as f32 / crate::RATE).ceil() as usize;
    let edge = |k: usize| bin(LOWEST_HZ * ((k as f32 - 0.5) / 3.0).exp2());
    let look = |x: &[f32]| -> [f32; BANDS] {
        let turn = |n: usize| std::f32::consts::TAU * n as f32 / SIZE as f32;
        let mut t: Vec<f32> = (x.iter().enumerate())
            .map(|(n, v)| v * (0.5 - 0.5 * turn(n).cos()))
            .collect();
        let mut s = fft.make_output_vec();
        fft.process(&mut t, &mut s)
            .expect("buffer sizes come from the plan");
        std::array::from_fn(|k| s[edge(k)..edge(k + 1)].iter().map(|c| c.norm_sqr()).sum())
    };
    let kept = kept.get(delay..).unwrap_or(&[]);
    let looks: Vec<[[f32; BANDS]; 2]> = (0..voice.len().min(kept.len()).saturating_sub(SIZE))
        .step_by(STEP)
        .map(|at| [voice, kept].map(|x| look(&x[at..at + SIZE])))
        .collect();
    let (mut all, mut missing) = (0, 0);
    for band in 0..BANDS {
        let loudest = crate::score::quantile(looks.iter().map(|[v, _]| v[band]), 0.99);
        let least = (loudest * 10f32.powf(HEARD_DB / 10.0)).max(1e-12);
        for [voice, kept] in looks.iter().filter(|[v, _]| v[band] > least) {
            all += 1;
            missing += usize::from(kept[band] < voice[band] * 10f32.powf(MISSING_DB / 10.0));
        }
    }
    missing as f32 / all.max(1) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{RATE, testing::noise};

    fn quarter(n: usize) -> bool {
        (n / (RATE as usize / 5)).is_multiple_of(4)
    }

    #[test]
    fn a_voice_that_is_a_little_quieter_as_a_whole_has_no_dents() {
        let voice = noise(4 * RATE as usize, 3);
        let later: Vec<f32> = [&[0.0; 64][..], &voice].concat();
        let quieter: Vec<f32> = later.iter().map(|v| 0.75 * v).collect();
        assert_eq!(dented(&voice, &quieter, 64), 0.0);
        assert_eq!(dented(&[0.0; 9_600], &[0.0; 9_600], 0), 0.0);
    }

    /// Half as loud in one moment of four, and that only below 1 kHz: a tone there is a dent, one above is none.
    #[test]
    fn a_part_that_is_missing_for_a_moment_is_a_dent() {
        let voice = noise(8 * RATE as usize, 3);
        let all: Vec<f32> = (voice.iter().enumerate())
            .map(|(n, v)| if quarter(n) { 0.5 * v } else { *v })
            .collect();
        let part = dented(&voice, &all, 0);
        assert!((0.2..0.3).contains(&part), "{part}");
        let tones = |low: &dyn Fn(usize) -> f32| -> Vec<f32> {
            let wave = |n: usize, hz: f32| (std::f32::consts::TAU * hz * n as f32 / RATE).sin();
            (0..voice.len())
                .map(|n| low(n) * wave(n, 508.0) + wave(n, 5_120.0) + 1e-5 * voice[n])
                .collect()
        };
        let half = dented(
            &tones(&|_| 1.0),
            &tones(&|n| if quarter(n) { 0.5 } else { 1.0 }),
            0,
        );
        assert!(half > 0.0 && half < part, "{half} of {part}");
    }
}
