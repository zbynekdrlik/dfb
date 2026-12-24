//! Moves a sound up by a few hertz. What comes back from the PA is then no
//! longer the same tone, and a loop cannot build it up.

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
