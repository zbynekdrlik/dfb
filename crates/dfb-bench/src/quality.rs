//! How much a sound still resembles what the microphone would hear with the PA
//! off, dB. The frequency-weighted segmental signal-to-noise ratio (Hu and
//! Loizou 2008): per moment and band, how far the size of the sound is from
//! the wanted one, with more weight on the bands that carry the voice.

use realfft::{RealFftPlanner, num_complex::Complex32};

const SIZE: usize = 1024;
const STEP: usize = 480;
const BANDS: usize = 25;
/// Values outside are limited: worse than -10 dB is all the same to the ear,
/// and so is better than 35 dB.
const RANGE_DB: (f32, f32) = (-10.0, 35.0);

/// First bin of each band and the end, evenly on the ear's scale from 100 Hz
/// to 8 kHz.
fn edges() -> Vec<usize> {
    let ear = |hz: f32| 21.4 * (1.0 + 0.00437 * hz).log10();
    let hz = |e: f32| (10f32.powf(e / 21.4) - 1.0) / 0.00437;
    let (low, high) = (ear(100.0), ear(8000.0));
    let mut e: Vec<usize> = (0..=BANDS)
        .map(|b| {
            let f = hz(low + (high - low) * b as f32 / BANDS as f32);
            (f * SIZE as f32 / crate::RATE).round() as usize
        })
        .collect();
    for b in 1..e.len() {
        e[b] = e[b].max(e[b - 1] + 1);
    }
    e
}

/// `wanted` against `got`, which comes `delay` samples later. The overall
/// level of `got` does not count, only its shape in time and frequency.
pub fn quality_db(wanted: &[f32], got: &[f32], delay: usize) -> f32 {
    let fft = RealFftPlanner::<f32>::new().plan_fft_forward(SIZE);
    let window: Vec<f32> = (0..SIZE)
        .map(|n| 0.5 - 0.5 * (std::f32::consts::TAU * n as f32 / SIZE as f32).cos())
        .collect();
    let edges = edges();
    let sizes = |x: &[f32]| -> [f32; BANDS] {
        let mut t: Vec<f32> = x.iter().zip(&window).map(|(a, w)| a * w).collect();
        let mut s: Vec<Complex32> = fft.make_output_vec();
        fft.process(&mut t, &mut s)
            .expect("buffer sizes come from the plan");
        std::array::from_fn(|b| {
            s[edges[b]..edges[b + 1]]
                .iter()
                .map(|c| c.norm_sqr())
                .sum::<f32>()
                .sqrt()
        })
    };
    let len = wanted.len().min(got.len().saturating_sub(delay));
    let frames: Vec<([f32; BANDS], [f32; BANDS])> = (0..len.saturating_sub(SIZE))
        .step_by(STEP)
        .map(|at| {
            (
                sizes(&wanted[at..at + SIZE]),
                sizes(&got[at + delay..at + delay + SIZE]),
            )
        })
        .collect();
    let energy = |x: &[f32; BANDS]| x.iter().map(|v| v * v).sum::<f32>();
    let loudest = frames.iter().map(|f| energy(&f.0)).fold(0.0, f32::max);
    // Only moments with a voice: within 35 dB of the loudest.
    let voiced: Vec<_> = frames
        .iter()
        .filter(|f| energy(&f.0) > loudest * 3e-4)
        .collect();
    let (mut cross, mut own) = (0.0f32, 1e-20f32);
    for (w, g) in voiced.iter().copied() {
        cross += w.iter().zip(g).map(|(a, b)| a * b).sum::<f32>();
        own += energy(g);
    }
    let level = cross / own;
    let (mut sum, mut weights) = (0.0f32, 1e-20f32);
    for (w, g) in voiced.iter().copied() {
        for (a, b) in w.iter().zip(g) {
            let miss = a - level * b;
            let snr = 10.0 * (a * a / (miss * miss + 1e-20) + 1e-20).log10();
            let weight = a.powf(0.2);
            sum += weight * snr.clamp(RANGE_DB.0, RANGE_DB.1);
            weights += weight;
        }
    }
    sum / weights
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;

    fn voice() -> Vec<f32> {
        noise(96_000, 4)
            .iter()
            .enumerate()
            .map(|(n, x)| {
                if n % 12_000 < 8_000 {
                    x * 0.1
                } else {
                    x * 1e-4
                }
            })
            .collect()
    }

    #[test]
    fn the_same_sound_is_perfect_at_any_level_and_delay() {
        let v = voice();
        let mut late = vec![0.0; 64];
        late.extend(v.iter().map(|x| x * 0.3));
        assert!(quality_db(&v, &late, 64) > 34.0);
    }

    #[test]
    fn more_noise_is_worse() {
        let (v, n) = (voice(), noise(96_000, 5));
        let at = |size: f32| {
            let got: Vec<f32> = v.iter().zip(&n).map(|(a, b)| a + size * b).collect();
            quality_db(&v, &got, 0)
        };
        let (little, some, much) = (at(0.003), at(0.03), at(0.3));
        assert!(
            little > some + 5.0 && some > much + 5.0,
            "{little} {some} {much}"
        );
    }

    #[test]
    fn a_hole_in_the_spectrum_is_heard() {
        let v = voice();
        // A plain average over 8 samples takes the high half away.
        let dull: Vec<f32> = v.windows(8).map(|w| w.iter().sum::<f32>() / 8.0).collect();
        assert!(quality_db(&v, &dull, 0) < 15.0);
    }
}
