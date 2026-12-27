//! Convolution with a long impulse response, block by block, without delay.

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};
use std::sync::Arc;

/// Uniformly partitioned overlap-save convolution.
pub struct PartitionedFir {
    block: usize,
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    /// Spectra of the impulse response, one per block of it.
    parts: Vec<Vec<Complex32>>,
    /// Spectra of the past input, a ring; `newest` is the latest one.
    past: Vec<Vec<Complex32>>,
    newest: usize,
    input: Vec<f32>,
    time: Vec<f32>,
    sum: Vec<Complex32>,
    scratch_f: Vec<Complex32>,
    scratch_i: Vec<Complex32>,
}

/// The spectra of an impulse response, block by block, with the scale of the
/// way there and back in them.
fn split(ir: &[f32], block: usize, forward: &dyn RealToComplex<f32>) -> Vec<Vec<Complex32>> {
    let scale = 1.0 / (2 * block) as f32;
    let mut time = vec![0.0; 2 * block];
    ir.chunks(block)
        .map(|c| {
            time.fill(0.0);
            for (t, s) in time.iter_mut().zip(c) {
                *t = s * scale;
            }
            let mut spectrum = forward.make_output_vec();
            forward
                .process(&mut time, &mut spectrum)
                .expect("buffer sizes come from the plan");
            spectrum
        })
        .collect()
}

impl PartitionedFir {
    pub fn new(ir: &[f32], block: usize) -> Self {
        assert!(block > 0 && !ir.is_empty(), "empty filter or block");
        let mut planner = RealFftPlanner::<f32>::new();
        let forward = planner.plan_fft_forward(2 * block);
        let inverse = planner.plan_fft_inverse(2 * block);
        let parts = split(ir, block, forward.as_ref());
        Self {
            block,
            past: vec![forward.make_output_vec(); parts.len()],
            newest: 0,
            input: vec![0.0; 2 * block],
            time: vec![0.0; 2 * block],
            sum: forward.make_output_vec(),
            scratch_f: forward.make_scratch_vec(),
            scratch_i: inverse.make_scratch_vec(),
            parts,
            forward,
            inverse,
        }
    }

    /// Another impulse response of the same length; the past input stays.
    pub fn replace(&mut self, ir: &[f32]) {
        assert_eq!(ir.len().div_ceil(self.block), self.parts.len());
        self.parts = split(ir, self.block, self.forward.as_ref());
    }

    /// Takes one block of input and gives the filtered block of the same time.
    pub fn push(&mut self, block: &[f32], out: &mut [f32]) {
        self.push_apart(block, |_| 0, &mut [out]);
    }

    /// The same with the parts of the impulse response, each one block long, sorted into several sums: `which` says
    /// for each part where it belongs.
    pub fn push_apart(
        &mut self,
        block: &[f32],
        which: impl Fn(usize) -> usize,
        outs: &mut [&mut [f32]],
    ) {
        let n = self.block;
        self.input.copy_within(n.., 0);
        self.input[n..].copy_from_slice(block);
        self.time.copy_from_slice(&self.input);
        let count = self.parts.len();
        self.newest = (self.newest + count - 1) % count;
        self.forward
            .process_with_scratch(
                &mut self.time,
                &mut self.past[self.newest],
                &mut self.scratch_f,
            )
            .expect("buffer sizes come from the plan");
        for (w, out) in outs.iter_mut().enumerate() {
            self.sum.fill(Complex32::default());
            for (k, part) in self
                .parts
                .iter()
                .enumerate()
                .filter(|(k, _)| which(*k) == w)
            {
                let past = &self.past[(self.newest + k) % count];
                for ((s, a), b) in self.sum.iter_mut().zip(part).zip(past) {
                    *s += a * b;
                }
            }
            // The first and last bin of a real signal carry no imaginary part.
            self.sum[0].im = 0.0;
            self.sum[n].im = 0.0;
            self.inverse
                .process_with_scratch(&mut self.sum, &mut self.time, &mut self.scratch_i)
                .expect("buffer sizes come from the plan");
            out.copy_from_slice(&self.time[n..]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;

    #[test]
    fn fir_equals_direct_convolution() {
        for taps in [1, 63, 64, 65, 1000] {
            let (ir, x) = (noise(taps, 1), noise(64 * 20, 2));
            let mut fir = PartitionedFir::new(&ir, 64);
            let mut got = vec![0.0; x.len()];
            for (i, o) in x.chunks(64).zip(got.chunks_mut(64)) {
                fir.push(i, o);
            }
            for (n, g) in got.iter().enumerate() {
                let want: f32 = (0..taps.min(n + 1)).map(|k| ir[k] * x[n - k]).sum();
                assert!(
                    (g - want).abs() < 1e-4,
                    "taps {taps}, sample {n}: {g} != {want}"
                );
            }
        }
    }
}
