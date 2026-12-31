//! The code that will ship, as one processor in the loop.

use crate::{HOP, closed_loop::Processor};
use dfb_core::{Canceller, FrameGain, LoadError, Network, Search, Shift, Stft};
use std::sync::{Arc, Mutex};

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
    fn process_with(&mut self, block: &mut [f32], back: &[f32], sent: &[f32]) {
        if self.0.gain().hears_return() {
            self.0.process_hop_with(block, back, sent);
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

/// The gains somebody else gave.
struct Given(Arc<Mutex<Vec<f32>>>);

impl FrameGain for Given {
    fn gains(&mut self, _: &[f32], out: &mut [f32]) {
        out.copy_from_slice(&self.0.lock().expect("nobody panics with it"));
    }
    fn reset(&mut self) {}
}

/// A voice alone that goes through the same gains as all that is heard.
struct Followed {
    /// The steps to come are untouched, those before are what became of them.
    voice: Vec<f32>,
    done: usize,
    gains: Arc<Mutex<Vec<f32>>>,
    stft: Stft<Given>,
}

impl Followed {
    fn new(voice: &[f32], bins: usize) -> Self {
        let gains = Arc::new(Mutex::new(vec![1.0; bins]));
        let stft = Stft::new(2 * (bins - 1), HOP, Given(gains.clone()));
        Self {
            voice: voice.to_vec(),
            done: 0,
            gains,
            stft,
        }
    }

    fn step(&mut self, gains: Option<&[f32]>) {
        let mut now = self.gains.lock().expect("nobody panics with it");
        match gains {
            Some(gains) => now.copy_from_slice(gains),
            None => now.fill(1.0),
        }
        drop(now);
        if let Some(block) = self.voice.get_mut(self.done..self.done + HOP) {
            self.stft.process_hop(block);
            self.done += HOP;
        }
    }
}

/// The network with its canceller and the cuts, as it will ship.
pub struct Live {
    canceller: Canceller<Network>,
    /// Works right after each step. In the plug-in it has a thread of its own, and the canceller waits for its result
    /// as long as a thread may need: so the same comes out here.
    search: Option<Search>,
    shift_hz: f32,
    /// The canceller hears what the PA plays, not its own output.
    feed: bool,
    /// What the PA played one step ago. `None` outside of a loop, where nothing comes back.
    pa: Option<[f32; HOP]>,
    voice: Option<Followed>,
}

impl Live {
    /// Without `cut` a howl that the network leaves alone stays: for comparison.
    pub fn new(weights: &[u8], shift_hz: f32, cut: bool) -> Result<Self, LoadError> {
        let mut canceller = Canceller::load(weights)?;
        canceller.cut_howls(cut);
        canceller.may_sleep(true);
        canceller.shift(shift_hz);
        Ok(Self {
            canceller,
            search: None,
            shift_hz,
            feed: false,
            pa: None,
            voice: None,
        })
    }

    /// Turns everything down where the hall answers louder than this, dB.
    pub fn riding(mut self, limit_db: f32) -> Self {
        self.canceller.ride(Some(limit_db));
        self
    }

    /// With the slow search for the way through the hall beside it.
    pub fn searching(mut self) -> Self {
        self.search = Some(self.canceller.search());
        self
    }
}

impl Processor for Live {
    fn process(&mut self, block: &mut [f32]) {
        let pa = self.pa.take();
        self.canceller
            .process_hop_with(block, pa.as_ref().map(|pa| &pa[..]));
        if let Some(search) = &mut self.search {
            search.work();
        }
        if let Some(voice) = &mut self.voice {
            voice.step((!self.canceller.asleep()).then(|| self.canceller.gains()));
        }
    }
    fn follow(&mut self, voice: &[f32]) {
        self.voice = Some(Followed::new(voice, self.canceller.gains().len()));
    }
    fn followed(&self) -> Option<&[f32]> {
        self.voice.as_ref().map(|v| &v.voice[..v.done])
    }
    fn with_feed(&mut self, after: usize) -> bool {
        self.feed = true;
        self.canceller.heard_after(after);
        true
    }
    fn hear_pa(&mut self, pa: &[f32]) {
        if self.feed {
            self.pa = pa.first_chunk().copied();
        }
    }
    fn shift_hz(&self) -> f32 {
        self.shift_hz
    }
    fn reset(&mut self) {
        self.canceller.reset();
        self.pa = None;
        self.voice = None;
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
        room::first_sound,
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

    /// Where nothing comes back the output is what becomes of the voice, asleep or awake. In a loop it is not: what comes back
    /// is no voice.
    #[test]
    fn what_becomes_of_the_voice_alone_is_known() {
        let weights = include_bytes!("../../dfb-core/tests/data/pair.dfnn");
        let mut voice: Vec<f32> = noise(6 * 48_000, 9).iter().map(|v| v * 0.02).collect();
        voice[48_000..5 * 48_000].fill(0.0);
        let mut live = Live::new(weights, 0.0, false).unwrap();
        let run = |live: &mut Live, gain: f32| {
            live.reset();
            assert!(live.followed().is_none());
            live.follow(&voice);
            let room = test_room(3);
            let gain = critical_gain_db(room.start(), 500) + gain;
            let mut heard = Heard(live, Vec::new());
            ClosedLoop::new(&room, 500, gain, false).run(&voice, &mut heard);
            let out = heard.1;
            let followed = live.followed().unwrap();
            assert_eq!(followed.len(), voice.len());
            let apart: Vec<f32> = followed.iter().zip(&out).map(|(a, b)| a - b).collect();
            db(rms(&apart) / rms(&out))
        };
        let (alone, back) = (run(&mut live, -120.0), run(&mut live, -3.0));
        // The canceller expects a little even where nothing comes back.
        assert!(
            alone < -30.0 && back > alone + 10.0,
            "{alone} and {back} dB"
        );
    }

    /// Keeps what the other one gives out.
    struct Heard<'a>(&'a mut Live, Vec<f32>);

    impl Processor for Heard<'_> {
        fn process(&mut self, block: &mut [f32]) {
            self.0.process(block);
            self.1.extend_from_slice(block);
        }
        fn reset(&mut self) {}
    }

    /// A PA that plays nothing else plays the own output. With music in it the two are not the same.
    #[test]
    fn the_feed_reaches_the_canceller_of_the_live_version() {
        let weights = include_bytes!("../../dfb-core/tests/data/pair.dfnn");
        let room = test_room(3);
        let source: Vec<f32> = noise(2 * 48_000, 9).iter().map(|v| v * 0.02).collect();
        let music: Vec<f32> = noise(source.len(), 10).iter().map(|v| v * 0.05).collect();
        let gain = critical_gain_db(room.start(), 500) - 3.0;
        let run = |feed: Option<usize>, band: &[f32]| {
            let mut live = Live::new(weights, 0.0, true).unwrap();
            if let Some(after) = feed {
                assert!(live.with_feed(after));
            }
            let mut once = || {
                live.reset();
                ClosedLoop::new(&room, 500, gain, false)
                    .with_band(band)
                    .run(&source, &mut live)
                    .mic
            };
            let first = once();
            assert!(first == once(), "something is left of the first run");
            first
        };
        assert!(run(None, &[]) == run(Some(0), &[]));
        assert!(run(None, &music) != run(Some(0), &music));
        let first = 500 + first_sound(room.start());
        assert!(run(Some(0), &music) != run(Some(first), &music));
        // It has nobody who could learn from it.
        let small = include_bytes!("../../dfb-core/tests/data/small.dfnn");
        assert!(!VoiceFilter::new(small).unwrap().with_feed(0));
    }
}
