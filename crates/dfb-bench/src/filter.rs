//! The code that will ship, as one processor in the loop.

use crate::{HOP, closed_loop::Processor};
use dfb_core::{Canceller, LoadError, Network, Shift, Stft};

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

/// The network with its canceller and the cuts, as it will ship.
pub struct Live {
    canceller: Canceller<Network>,
    shift_hz: f32,
}

impl Live {
    /// Without `cut` a howl that the network leaves alone stays: for comparison.
    pub fn new(weights: &[u8], shift_hz: f32, cut: bool) -> Result<Self, LoadError> {
        let mut canceller = Canceller::load(weights)?;
        canceller.cut_howls(cut);
        canceller.shift(shift_hz);
        Ok(Self {
            canceller,
            shift_hz,
        })
    }
}

impl Processor for Live {
    fn process(&mut self, block: &mut [f32]) {
        self.canceller.process_hop(block);
    }
    fn shift_hz(&self) -> f32 {
        self.shift_hz
    }
    fn reset(&mut self) {
        self.canceller.reset();
    }
}

/// A frequency shift and nothing else, as any workstation has it among its own effects. What the network
/// is worth is what it brings beyond this.
pub struct PlainShift {
    shift: Shift,
    hz: f32,
}

impl PlainShift {
    pub fn new(hz: f32) -> Self {
        let shift = Shift::new(hz, HOP);
        Self { shift, hz }
    }
}

impl Processor for PlainShift {
    fn process(&mut self, block: &mut [f32]) {
        self.shift.process(block);
    }
    fn shift_hz(&self) -> f32 {
        self.hz
    }
    fn reset(&mut self) {
        self.shift.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        canceller::{Canceller as Bench, Settings},
        closed_loop::{ClosedLoop, Nothing},
        db,
        limit::critical_gain_db,
        rms,
        testing::{noise, test_room},
    };

    /// What is said there never comes to an end without it.
    #[test]
    fn a_plain_shift_keeps_a_loop_quiet_a_little_above_its_limit() {
        let room = test_room(3);
        let mut source: Vec<f32> = noise(6 * 48_000, 9).iter().map(|v| v * 0.02).collect();
        source[48_000..].fill(0.0);
        let gain = critical_gain_db(room.start(), 500) + 1.0;
        let left = |p: &mut dyn Processor| {
            let mic = ClosedLoop::new(&room, 500, gain, false).run(&source, p).mic;
            db(rms(&mic[5 * 48_000..]) / rms(&mic[..48_000]))
        };
        let (without, with) = (left(&mut Nothing), left(&mut PlainShift::new(3.0)));
        assert!(without > -10.0 && with < -40.0, "{without} and {with} dB");
    }

    /// It would cancel nothing at all, and nobody would be told.
    #[test]
    fn the_live_version_refuses_a_network_that_does_not_hear_the_return() {
        let weights = include_bytes!("../../dfb-core/tests/data/small.dfnn");
        assert!(VoiceFilter::new(weights).is_ok());
        assert!(Live::new(weights, 0.0, true).is_err());
    }

    /// The one the training is tested against, and the one that will ship, but for the cuts.
    #[test]
    fn the_live_version_equals_the_one_of_the_benchmark() {
        let weights = include_bytes!("../../dfb-core/tests/data/pair.dfnn");
        let room = test_room(3);
        let mut source: Vec<f32> = noise(5 * 48_000, 9).iter().map(|v| v * 0.02).collect();
        source[90_000..120_000].fill(0.0);
        let gain = critical_gain_db(room.start(), 500) + 3.0;
        let run = |p: &mut dyn Processor| ClosedLoop::new(&room, 500, gain, false).run(&source, p);
        let far = |a: &[f32], b: &[f32]| {
            let d = a.iter().zip(b).map(|(a, b)| (a - b).abs());
            d.fold(0.0f32, f32::max)
        };
        for shift in [0.0, 3.0] {
            let net = VoiceFilter::new(weights).unwrap();
            let settings = Settings {
                shift,
                ..Settings::default()
            };
            let bench = run(&mut Bench::guided(net, settings)).mic;
            let mut live = Live::new(weights, shift, false).unwrap();
            let first = run(&mut live).mic;
            assert!(far(&bench, &source) > 0.01, "the loop is not felt");
            assert!(far(&first, &bench) < 1e-4, "{}", far(&first, &bench));
            live.reset();
            assert_eq!(far(&run(&mut live).mic, &first), 0.0);
        }
    }
}
