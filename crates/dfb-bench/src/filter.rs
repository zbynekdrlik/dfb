//! The code that will ship, as one processor in the loop.

use crate::{HOP, closed_loop::Processor};
use dfb_core::{LoadError, Network, Stft};

pub struct VoiceFilter(Stft<Network>);

impl VoiceFilter {
    pub fn new(weights: &[u8]) -> Result<Self, LoadError> {
        let net = Network::load(weights)?;
        let (window, hop) = net.window();
        assert_eq!(hop, HOP, "the benchmark works in steps of {HOP}");
        Ok(Self(Stft::new(window, hop, net)))
    }
}

impl Processor for VoiceFilter {
    fn process(&mut self, block: &mut [f32]) {
        self.0.process_hop(block);
    }
    fn process_with(&mut self, block: &mut [f32], back: &[f32]) {
        if self.0.gain().hears_return() {
            self.0.process_hop_with(block, back);
        } else {
            for (b, r) in block.iter_mut().zip(back) {
                *b -= r;
            }
            self.0.process_hop(block);
        }
    }
    fn reset(&mut self) {
        self.0.reset();
    }
}
