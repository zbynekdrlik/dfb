//! Today's channel: a gate and a compressor. They change when a loop rings, so
//! "off" in every measurement means these two on their own.

use crate::{RATE, closed_loop::Processor, from_db};

/// One-pole smoothing factor for a time in seconds.
fn smooth(seconds: f32) -> f32 {
    (-1.0 / (seconds * RATE)).exp()
}

pub struct Chain {
    /// Level of the voice this channel is set up for.
    voice: f32,
    envelope: f32,
    gate: f32,
    squeeze: f32,
}

impl Chain {
    /// `voice_db`: level (dBFS) of the voice at the microphone. The gate closes
    /// by 12 dB when the sound falls 15 dB below it; the compressor works 3:1
    /// above it.
    pub fn new(voice_db: f32) -> Self {
        Self {
            voice: from_db(voice_db),
            envelope: 0.0,
            gate: 0.25,
            squeeze: 1.0,
        }
    }
}

impl Processor for Chain {
    fn process(&mut self, block: &mut [f32]) {
        let (hold, open, close) = (smooth(0.02), smooth(0.005), smooth(0.15));
        let (attack, release) = (smooth(0.01), smooth(0.12));
        for s in block {
            self.envelope = s.abs().max(self.envelope * hold);
            // An envelope of peaks reads about 6 dB above the level.
            let level = self.envelope * 0.5 / self.voice;
            let gate = if level > 0.18 { 1.0 } else { 0.25 };
            let k = if gate > self.gate { open } else { close };
            self.gate = gate + k * (self.gate - gate);
            let squeeze = if level > 1.0 {
                level.powf(-2.0 / 3.0)
            } else {
                1.0
            };
            let k = if squeeze < self.squeeze {
                attack
            } else {
                release
            };
            self.squeeze = squeeze + k * (self.squeeze - squeeze);
            *s *= self.gate * self.squeeze;
        }
    }

    fn reset(&mut self) {
        self.envelope = 0.0;
        self.gate = 0.25;
        self.squeeze = 1.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{db, rms};

    fn settled_gain(level_db: f32) -> f32 {
        let mut chain = Chain::new(-40.0);
        let x: Vec<f32> = (0..48_000)
            .map(|n| from_db(level_db) * 2f32.sqrt() * (n as f32 * 0.1).sin())
            .collect();
        let mut y = x.clone();
        for b in y.chunks_mut(64) {
            chain.process(b);
        }
        db(rms(&y[24_000..]) / rms(&x[24_000..]))
    }

    #[test]
    fn gate_closes_below_the_voice_and_compressor_works_above_it() {
        assert!(settled_gain(-44.0).abs() < 0.5);
        assert!((settled_gain(-65.0) + 12.0).abs() < 0.5);
        let louder = settled_gain(-25.0);
        assert!((-10.0..-6.0).contains(&louder), "{louder} dB");
    }
}
