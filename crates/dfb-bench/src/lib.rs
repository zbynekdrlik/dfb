//! The loop microphone -> processing -> loudspeaker -> room -> microphone, and
//! the measurement of how loud it can go before it rings.

pub mod canceller;
pub mod chain;
pub mod closed_loop;
pub mod dents;
pub mod filter;
pub mod fir;
pub mod hand;
pub mod hang;
pub mod left;
pub mod limit;
pub mod notch;
pub mod pipe;
pub mod played;
pub mod quality;
pub mod room;
pub mod score;
pub mod short;
pub mod stage;
pub mod swell;
pub mod voices;

/// Sample rate of every simulation.
pub const RATE: f32 = 48_000.0;
/// One processing step: 64 samples at 48 kHz, the same time as Live's block of
/// 128 samples at 96 kHz.
pub const HOP: usize = 64;

pub fn db(ratio: f32) -> f32 {
    20.0 * ratio.max(1e-12).log10()
}

pub fn from_db(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

/// Sound level of a signal as a plain ratio (root mean square).
pub fn rms(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / x.len() as f64).sqrt() as f32
}

#[cfg(test)]
pub(crate) mod testing {
    use crate::room::Room;

    /// White noise between -1 and 1 (xorshift, the same on every machine).
    pub fn noise(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// A decaying noise tail of 0.25 s with a few strong early echoes.
    pub fn test_room(seed: u64) -> Room {
        let taps = 12_000;
        let place = |seed: u64| {
            let (tail, echo) = (noise(taps, seed), noise(8, seed + 1000));
            let mut ir: Vec<f32> = tail
                .iter()
                .enumerate()
                .map(|(n, x)| 0.05 * x * (-(n as f32) / 2500.0).exp())
                .collect();
            for (k, e) in echo.iter().enumerate() {
                ir[40 + 180 * k] += 0.5 * e;
            }
            ir
        };
        Room {
            places: vec![place(seed + 1), place(seed + 500)],
        }
    }
}
