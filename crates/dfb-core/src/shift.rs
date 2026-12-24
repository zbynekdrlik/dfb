//! Moves a sound up by a few hertz. What comes back from the PA is then no
//! longer the same tone, and a loop cannot build it up.
//!
//! Two chains of all-pass filters make two versions of the sound that are a
//! quarter of a period apart at every frequency from 50 Hz up (Niemitalo 2001,
//! an elliptic half-band filter in two branches). Turned against each other
//! they give the shifted sound; what is left on the wrong side is 44 dB lower.
//! All tones keep their level. Low ones come later: 0.3 ms at 1 kHz, 0.9 ms at
//! 300 Hz, 2.6 ms at 100 Hz.
//! `training/dfbtrain/shift.py` is the same thing for training.

/// How long one step lasts, seconds: 64 samples at 48 kHz, 128 at 96 kHz.
const STEP_S: f64 = 64.0 / 48_000.0;
/// The chains; the first one gets the sound one sample later.
const CHAINS: [[f64; 4]; 2] = [
    [0.6923878, 0.9360654322959, 0.9882295226860, 0.9987488452737],
    [
        0.4021921162426,
        0.8561710882420,
        0.9722909545651,
        0.9952884791278,
    ],
];
/// Numbers below this are nothing, see `canceller.rs`.
const NOTHING: f64 = 1e-25;

/// `y[n] = a^2 (x[n] + y[n - 2]) - x[n - 2]`
#[derive(Clone, Copy, Default)]
struct AllPass {
    a: f64,
    x: [f64; 2],
    y: [f64; 2],
}

impl AllPass {
    fn step(&mut self, x: f64) -> f64 {
        let mut y = self.a * self.a * (x + self.y[1]) - self.x[1];
        if y.abs() < NOTHING {
            y = 0.0;
        }
        self.x = [x, self.x[0]];
        self.y = [y, self.y[0]];
        y
    }
}

pub struct Shift {
    /// Turns of the phase from one sample to the next, and the samples so far.
    turns: f64,
    count: u64,
    chains: [[AllPass; 4]; 2],
    before: f64,
}

impl Shift {
    /// `hop` is the number of samples of one step.
    pub fn new(hz: f32, hop: usize) -> Self {
        Self {
            turns: f64::from(hz) * STEP_S / hop as f64,
            count: 0,
            chains: CHAINS.map(|c| {
                c.map(|a| AllPass {
                    a,
                    ..AllPass::default()
                })
            }),
            before: 0.0,
        }
    }

    pub fn process(&mut self, block: &mut [f32]) {
        for v in block {
            let x = f64::from(*v);
            let through =
                |chain: &mut [AllPass; 4], x: f64| chain.iter_mut().fold(x, |x, a| a.step(x));
            let early = through(&mut self.chains[0], self.before);
            let late = through(&mut self.chains[1], x);
            self.before = x;
            let angle = std::f64::consts::TAU * (self.turns * self.count as f64).fract();
            self.count += 1;
            *v = (early * angle.cos() + late * angle.sin()) as f32;
        }
    }

    pub fn reset(&mut self) {
        self.count = 0;
        self.before = 0.0;
        for a in self.chains.iter_mut().flatten() {
            (a.x, a.y) = ([0.0; 2], [0.0; 2]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    /// Level of the tone of `hz` in two seconds of `x`.
    fn level(x: &[f32], hz: f64, rate: f64) -> f64 {
        let (mut re, mut im) = (0.0, 0.0);
        for (n, v) in x.iter().enumerate() {
            let (s, c) = (TAU * hz * n as f64 / rate).sin_cos();
            re += f64::from(*v) * c;
            im += f64::from(*v) * s;
        }
        2.0 * re.hypot(im) / x.len() as f64
    }

    #[test]
    fn it_moves_every_tone_and_keeps_its_level() {
        for (step, rate) in [(64, 48_000.0), (128, 96_000.0)] {
            for hz in [80.0, 120.0, 250.0, 1000.0, 8000.0] {
                let mut shift = Shift::new(3.0, step);
                let mut x: Vec<f32> = (0..(rate * 2.5) as usize)
                    .map(|n| (0.1 * (TAU * hz * n as f64 / rate).sin()) as f32)
                    .collect();
                for b in x.chunks_mut(step) {
                    shift.process(b);
                }
                let late = &x[(rate * 0.5) as usize..];
                let moved = level(late, hz + 3.0, rate);
                assert!((moved - 0.1).abs() < 0.001, "{hz} Hz: {moved}");
                for other in [hz, hz - 3.0] {
                    let left = level(late, other, rate);
                    assert!(left < 0.001, "{hz} Hz: {left} at {other} Hz");
                }
                // No swinging: every 50 ms are equally loud.
                for part in late.chunks_exact((rate * 0.05) as usize) {
                    let power = part.iter().map(|v| v * v).sum::<f32>() / part.len() as f32;
                    let db = 10.0 * (power / 0.005).log10();
                    assert!(db.abs() < 0.15, "{hz} Hz: {db} dB");
                }
            }
        }
    }

    #[test]
    fn silence_after_a_sound_ends_in_true_silence() {
        let mut shift = Shift::new(3.0, 64);
        let mut block = [0.5; 64];
        shift.process(&mut block);
        for _ in 0..750 * 5 {
            block.fill(0.0);
            shift.process(&mut block);
        }
        assert_eq!(block, [0.0; 64]);
    }

    #[test]
    fn it_starts_anew_after_a_reset() {
        let mut shift = Shift::new(3.0, 64);
        let sound: Vec<f32> = (0..64).map(|n| (n as f32 * 0.3).sin()).collect();
        let mut first = sound.clone();
        shift.process(&mut first);
        shift.reset();
        let mut again = sound.clone();
        shift.process(&mut again);
        assert_eq!(first, again);
    }
}
