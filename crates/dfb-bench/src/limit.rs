//! The gain at which an unprocessed loop starts to ring, by calculation.

use realfft::{RealFftPlanner, num_complex::Complex32};

/// The smallest gain (dB) for which some frequency comes back with the same
/// phase and the same size: `20 log10(1 / |H|)` at the largest `|H|` among the
/// frequencies where the phase of the whole loop is zero.
pub fn critical_gain_db(ir: &[f32], delay: usize) -> f32 {
    let size = ((ir.len() + delay) * 8).next_power_of_two().max(1 << 17);
    let fft = RealFftPlanner::<f32>::new().plan_fft_forward(size);
    let mut time = fft.make_input_vec();
    time[delay..delay + ir.len()].copy_from_slice(ir);
    let mut h = fft.make_output_vec();
    fft.process(&mut time, &mut h)
        .expect("buffer sizes come from the plan");
    let crossing = |a: Complex32, b: Complex32| -> f32 {
        if a.im == 0.0 && a.re > 0.0 {
            return a.re;
        }
        if (a.im < 0.0) == (b.im < 0.0) {
            return 0.0;
        }
        let t = a.im / (a.im - b.im);
        (a.re + t * (b.re - a.re)).max(0.0)
    };
    let largest = h
        .windows(2)
        .map(|w| crossing(w[0], w[1]))
        .fold(0.0f32, f32::max);
    -crate::db(largest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limit_of_single_echo() {
        assert!((critical_gain_db(&[0.5], 480) - 6.02).abs() < 0.05);
    }

    #[test]
    fn a_frequency_that_returns_upside_down_does_not_ring() {
        // -1 at every frequency whose phase is zero without it: with a pure
        // delay some other frequency closes, so the limit is still 0 dB.
        assert!(critical_gain_db(&[-1.0], 480).abs() < 0.05);
        // Without any delay an inverted signal never closes in phase.
        assert!(critical_gain_db(&[-1.0], 0) > 100.0);
    }
}
