//! A classic automatic feedback filter, the opponent every network has to beat.

use crate::{RATE, closed_loop::Processor};
use realfft::{RealFftPlanner, RealToComplex, num_complex::Complex32};
use std::sync::Arc;

const SIZE: usize = 4096;
const STEP: usize = 1024;
const NOTCHES: usize = 12;
/// How far a tone must stand above its neighbours, dB.
const STANDS_OUT_DB: f32 = 15.0;
/// Looks in a row (21 ms each) at the same frequency: 150 ms.
const LOOKS: u32 = 7;
/// Looks after which a notch goes away: 10 s.
const LIFE: u32 = 470;

#[derive(Clone, Copy)]
struct Notch {
    bin: usize,
    age: u32,
    /// b0, b1, b2, a1, a2
    c: [f32; 5],
    z: [f32; 2],
}

impl Notch {
    fn new(bin: usize, hz: f32) -> Self {
        let w = std::f32::consts::TAU * hz / RATE;
        let alpha = w.sin() / (2.0 * 30.0);
        let a0 = 1.0 + alpha;
        let c = -2.0 * w.cos() / a0;
        Self {
            bin,
            age: 0,
            c: [1.0 / a0, c, 1.0 / a0, c, (1.0 - alpha) / a0],
            z: [0.0; 2],
        }
    }

    fn step(&mut self, x: f32) -> f32 {
        let [b0, b1, b2, a1, a2] = self.c;
        let y = b0 * x + self.z[0];
        self.z[0] = b1 * x - a1 * y + self.z[1];
        self.z[1] = b2 * x - a2 * y;
        y
    }
}

pub struct NotchBank {
    fft: Arc<dyn RealToComplex<f32>>,
    window: Vec<f32>,
    past: Vec<f32>,
    fresh: usize,
    notches: Vec<Notch>,
    /// Suspects: bin, looks in a row, level at the last look.
    suspects: Vec<(usize, u32, f32)>,
}

impl Default for NotchBank {
    fn default() -> Self {
        Self {
            fft: RealFftPlanner::new().plan_fft_forward(SIZE),
            window: (0..SIZE)
                .map(|n| 0.5 - 0.5 * (std::f32::consts::TAU * n as f32 / SIZE as f32).cos())
                .collect(),
            past: vec![0.0; SIZE],
            fresh: 0,
            notches: Vec::new(),
            suspects: Vec::new(),
        }
    }
}

impl NotchBank {
    pub fn active(&self) -> usize {
        self.notches.len()
    }

    /// Looks at the last 85 ms after the notches, so a notch that is not enough
    /// gets a second one.
    fn look(&mut self) {
        let mut time: Vec<f32> = self
            .past
            .iter()
            .zip(&self.window)
            .map(|(x, w)| x * w)
            .collect();
        let mut spectrum = vec![Complex32::default(); SIZE / 2 + 1];
        self.fft
            .process(&mut time, &mut spectrum)
            .expect("buffer sizes come from the plan");
        let level: Vec<f32> = spectrum
            .iter()
            .map(|c| 10.0 * (c.norm_sqr() + 1e-20).log10())
            .collect();
        let loudest = level.iter().copied().fold(f32::MIN, f32::max);
        let peaks: Vec<usize> = (12..SIZE / 2 - 12)
            .filter(|&k| {
                let around = (4..=12).map(|d| level[k - d] + level[k + d]).sum::<f32>() / 18.0;
                level[k] >= level[k - 1]
                    && level[k] > level[k + 1]
                    && level[k] > around + STANDS_OUT_DB
                    && level[k] > loudest - 10.0
                    && level[k] > 10.0 * (SIZE as f32 * 1e-5).log10()
                    // A voice has strong harmonics, feedback has none.
                    && (2 * k + 2 >= level.len()
                        || level[2 * k - 2..=2 * k + 2].iter().all(|h| *h < level[k] - 25.0))
            })
            .collect();
        let old = std::mem::take(&mut self.suspects);
        for k in peaks {
            let seen = old
                .iter()
                .find(|(bin, _, last)| bin.abs_diff(k) <= 1 && level[k] > last - 1.0);
            let looks = seen.map_or(1, |s| s.1 + 1);
            if looks >= LOOKS {
                let (l, m, r) = (level[k - 1], level[k], level[k + 1]);
                let shift = 0.5 * (l - r) / (l - 2.0 * m + r);
                let hz = (k as f32 + shift) * RATE / SIZE as f32;
                if self.notches.len() == NOTCHES {
                    self.notches.remove(0);
                }
                self.notches.push(Notch::new(k, hz));
            } else {
                self.suspects.push((k, looks, level[k]));
            }
        }
        for n in &mut self.notches {
            n.age += 1;
        }
        self.notches.retain(|n| n.age < LIFE);
    }
}

impl Processor for NotchBank {
    fn process(&mut self, block: &mut [f32]) {
        for s in block.iter_mut() {
            *s = self.notches.iter_mut().fold(*s, |x, n| n.step(x));
        }
        self.past.copy_within(block.len().., 0);
        let at = SIZE - block.len();
        self.past[at..].copy_from_slice(block);
        self.fresh += block.len();
        if self.fresh >= STEP {
            self.fresh = 0;
            self.look();
        }
    }

    fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HOP, db, rms, testing::noise};

    fn through(x: &[f32]) -> (Vec<f32>, usize) {
        let (mut bank, mut y) = (NotchBank::default(), x.to_vec());
        for b in y.chunks_mut(HOP) {
            bank.process(b);
        }
        (y, bank.active())
    }

    #[test]
    fn notch_removes_a_growing_tone() {
        let hiss = noise(96_000, 1);
        let x: Vec<f32> = (0..96_000)
            .map(|n| {
                let size = 1e-3 * 10f32.powf(n as f32 / 48_000.0);
                size * (std::f32::consts::TAU * 1234.0 * n as f32 / RATE).sin() + 1e-4 * hiss[n]
            })
            .collect();
        let (y, active) = through(&x);
        assert!(active >= 1);
        let cut = db(rms(&y[72_000..]) / rms(&x[72_000..]));
        assert!(cut < -20.0, "{cut} dB");
    }

    #[test]
    fn noise_and_a_voice_like_tone_get_no_notch() {
        assert_eq!(through(&noise(96_000, 2)).1, 0);
        let voice: Vec<f32> = (0..96_000)
            .map(|n| {
                (1..12)
                    .map(|h| {
                        0.02 / h as f32
                            * (std::f32::consts::TAU * 220.0 * (h * n) as f32 / RATE).sin()
                    })
                    .sum()
            })
            .collect();
        assert_eq!(through(&voice).1, 0);
    }
}
