//! How much of a sound is left in another one, dB.

use realfft::{RealFftPlanner, num_complex::Complex32};

const SIZE: usize = 1024;
const BANDS: usize = 24;
/// A part of which less than this is its own in a band, and not also in another part, is not looked for there.
const ITS_OWN: f32 = 1e-4;
/// Less than this of a part is only what the arithmetic leaves of a tone in the bands beside it.
const NOTHING: f32 = 1e-6;

/// Bands of equal width on a scale that is fine at low frequencies.
fn band(bin: usize) -> usize {
    let hz = bin as f32 * crate::RATE / SIZE as f32;
    let erb = 21.4 * (1.0 + 0.00437 * hz).log10();
    ((erb / 42.0 * BANDS as f32) as usize).min(BANDS - 1)
}

/// Level of the voice inside `out` against the dry `voice`, dB. Only what
/// still follows the voice counts, so noise or feedback cannot pose as voice.
pub fn voice_level_db(voice: &[f32], out: &[f32], delay: usize) -> f32 {
    level_in_db(&[voice], 0, out, delay)
}

/// The same for `parts[which]`, with all the other parts looked for at the same time: a drum from the stage and
/// what the PA makes of it are the same sound twice, and one must not pose as the other. Not a number when nobody
/// can tell them apart.
pub fn level_in_db(parts: &[&[f32]], which: usize, out: &[f32], delay: usize) -> f32 {
    let fft = RealFftPlanner::<f32>::new().plan_fft_forward(SIZE);
    let window: Vec<f32> = (0..SIZE)
        .map(|n| 0.5 - 0.5 * (std::f32::consts::TAU * n as f32 / SIZE as f32).cos())
        .collect();
    let spectrum = |x: &[f32]| {
        let mut t: Vec<f32> = x.iter().zip(&window).map(|(a, w)| a * w).collect();
        let mut s = fft.make_output_vec();
        fft.process(&mut t, &mut s)
            .expect("buffer sizes come from the plan");
        s
    };
    // For each band and part: how it goes with every part, and at the end with `out`.
    let count = parts.len();
    let mut bands = vec![vec![vec![Complex32::default(); count + 1]; count]; BANDS];
    let len = parts[which].len().min(out.len().saturating_sub(delay));
    for at in (0..len.saturating_sub(SIZE)).step_by(SIZE / 2) {
        let all: Vec<Vec<Complex32>> = (parts.iter().map(|p| &p[at..at + SIZE]))
            .chain([&out[at + delay..at + delay + SIZE]])
            .map(spectrum)
            .collect();
        for k in 1..all[count].len() {
            for (part, row) in all.iter().zip(&mut bands[band(k)]) {
                for (sum, other) in row.iter_mut().zip(&all) {
                    *sum += other[k] * part[k].conj();
                }
            }
        }
    }
    let (mut all, mut kept, mut whole) = (0.0f32, 0.0f32, 0.0f32);
    for mut rows in bands {
        let power = rows[which][which].re;
        all += power;
        for other in (0..count).filter(|o| *o != which) {
            without(&mut rows, other);
        }
        // What of the part is in none of the others, and how that goes with `out`.
        let (own, cross) = (rows[which][which].re, rows[which][count]);
        if own > ITS_OWN * power {
            kept += cross.norm_sqr() / own * (power / own);
            whole += power;
        }
    }
    if whole <= NOTHING * all {
        return if all > 0.0 { f32::NAN } else { 0.0 };
    }
    10.0 * (kept / whole).max(1e-6).log10()
}

/// Takes out of all parts, and of what they have in `out`, what goes with the part `other`.
fn without(rows: &mut [Vec<Complex32>], other: usize) {
    let row = rows[other].clone();
    // It is silent here.
    if row[other].re <= 0.0 {
        return;
    }
    for (_, r) in rows.iter_mut().enumerate().filter(|(i, _)| *i != other) {
        let share = r[other] / row[other].re;
        for (r, o) in r.iter_mut().zip(&row) {
            *r -= share * o;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{from_db, testing::noise};

    /// Drums from the stage and by the PA, under a voice ten times as strong.
    #[test]
    fn direct_sound_is_read_beside_its_own_return() {
        let voice: Vec<f32> = (noise(96_000, 3).iter().enumerate())
            .map(|(n, v)| if n % 12_000 < 7_200 { *v } else { 0.0 })
            .collect();
        let drums = noise(voice.len(), 5);
        let later = |by: usize, n: usize| n.checked_sub(by).map_or(0.0, |n| 0.1 * drums[n]);
        let direct: Vec<f32> = (0..voice.len()).map(|n| later(210, n)).collect();
        let returned: Vec<f32> = (0..voice.len())
            .map(|n| 0.8 * later(900, n) + 0.6 * later(1700, n))
            .collect();
        let left = |part: f32, of_the_pa: f32| {
            let out: Vec<f32> = (0..voice.len())
                .map(|n| voice[n] + part * direct[n] + of_the_pa * returned[n])
                .collect();
            level_in_db(&[&voice, &direct, &returned], 1, &out, 0)
        };
        for of_the_pa in [0.0, 0.7, 1.0] {
            assert!(left(1.0, of_the_pa).abs() < 0.05, "it was not touched");
            assert!((left(0.5, of_the_pa) + 6.02).abs() < 0.05);
            assert!(left(0.0, of_the_pa) < -40.0, "{}", left(0.0, of_the_pa));
        }
    }

    #[test]
    fn nobody_can_say_which_of_two_equal_parts_it_is() {
        let x = noise(48_000, 3);
        let same: Vec<f32> = x.iter().map(|x| x * from_db(-3.0)).collect();
        assert!(level_in_db(&[&x, &same], 0, &x, 0).is_nan());
        assert_eq!(level_in_db(&[&x, &vec![0.0; x.len()]], 0, &x, 0), 0.0);
    }
}
