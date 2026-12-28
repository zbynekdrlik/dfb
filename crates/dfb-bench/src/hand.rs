//! The hand that holds the microphone is never still. A few millimetres are nothing at 500 Hz, and at 10 kHz, where
//! a wave is 3.4 cm long, they turn the phase of all that comes back. Without it the simulated hall was quiet where
//! the real one whistled at 6 to 10 kHz (27.12.2026).
//!
//! Every arrival comes from a direction of its own, and moves by what the hand moves along that.
//!
//! How much: in the recording of a preacher in front of a loudspeaker the PA came nearer or went farther by 0.1 to
//! 0.5 cm in 0.1 s and by 0.2 to 2.8 cm in 0.5 s, where it could be followed at all. A hand of 1 cm here moves by 0.2
//! and 0.7 cm in the middle, one of 3 cm by 0.5 and 2 cm: the calm end and the lively one.
//!
//! Where it could be followed at all: that is a preacher who stands. While he walks and speaks, the way of the high
//! tones is another one after half a second (28.12.2026). A body of 10 to 30 cm on top of the hand does the same here.

use crate::{HOP, RATE, fir::PartitionedFir};
use std::{array, f32::consts::PI, sync::LazyLock};

/// So many directions, the corners of a tetrahedron.
pub(crate) const WAYS: usize = 4;
const CORNERS: [[f32; 3]; WAYS] = [
    [1.0, 1.0, 1.0],
    [1.0, -1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
];
/// Samples for each centimetre that sound flies.
const CENTIMETRE: f32 = RATE / 34_300.0;
/// Every return waits so long for the hand, and the loop as much less.
pub(crate) const WAITS: usize = 128;
/// It never moves farther than this, 80 cm.
const FAR: f32 = (WAITS - 14) as f32;
/// Taps of the filter between two samples, and how fine it divides one.
const TAPS: usize = 24;
const FINE: usize = 1024;

static BETWEEN: LazyLock<Vec<[f32; TAPS]>> = LazyLock::new(|| {
    let tap = |at: f32| {
        if at.abs() < 1e-6 {
            return 1.0;
        }
        let window = 0.5 + 0.5 * (PI * at / (TAPS / 2) as f32).cos();
        window * (PI * at).sin() / (PI * at)
    };
    (0..=FINE)
        .map(|f| array::from_fn(|k| tap(k as f32 - (TAPS / 2 - 1) as f32 - f as f32 / FINE as f32)))
        .collect()
});

/// How far the microphone moves along any line all the time, centimetres (root mean square); 0 is a stand.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Moves {
    /// In the hand: 1 for a calm one, 3 for a lively one.
    pub hand_cm: f32,
    /// With the body, there and back in 5 s: 30 for a preacher who walks around his place.
    pub walk_cm: f32,
}

/// Half cosines from one place to the next, 1 as the root mean square.
struct Sway {
    from: f32,
    to: f32,
    at: usize,
    every: usize,
    random: u64,
}

impl Sway {
    fn new(turns_a_second: f32, seed: u64) -> Self {
        let mut sway = Self {
            from: 0.0,
            to: 0.0,
            at: 0,
            every: (RATE / 2.0 / turns_a_second) as usize,
            random: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
        };
        sway.to = sway.any();
        sway
    }

    fn any(&mut self) -> f32 {
        let r = &mut self.random;
        *r ^= *r << 13;
        *r ^= *r >> 7;
        *r ^= *r << 17;
        // The mean square on the way between two such places is 3/8 + 3/8 of that of a place.
        ((*r >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * 2.0
    }

    fn step(&mut self) -> f32 {
        if self.at == self.every {
            (self.from, self.at) = (self.to, 0);
            self.to = self.any();
        }
        let t = 0.5 - 0.5 * (PI * self.at as f32 / self.every as f32).cos();
        self.at += 1;
        self.from + t * (self.to - self.from)
    }
}

/// One microphone in one hand.
pub(crate) struct Hand {
    /// How far the hand and the body move along any line, samples that sound flies (root mean square).
    size: [f32; 2],
    /// For each axis the hand, slowly and a little faster with the words, and the body.
    sways: [[Sway; 3]; 3],
    past: [[f32; TAPS + 2 * WAITS]; WAYS],
}

impl Hand {
    pub(crate) fn new(moves: Moves, seed: u64) -> Self {
        let Moves { hand_cm, walk_cm } = moves;
        assert!(
            (0.0..=4.0).contains(&hand_cm),
            "a hand that moves by {hand_cm} cm is somebody who walks"
        );
        assert!(
            (0.0..=50.0).contains(&walk_cm),
            "nobody walks {walk_cm} cm there and back in 5 s"
        );
        let sway = |axis: usize, hz, k| Sway::new(hz, seed * 6 + axis as u64 * 2 + k + 1);
        Self {
            size: [hand_cm, walk_cm].map(|cm| cm * CENTIMETRE),
            sways: array::from_fn(|axis| {
                let body = Sway::new(0.2, seed.wrapping_add(0xB0D7) * 6 + axis as u64 + 1);
                [sway(axis, 0.3, 0), sway(axis, 1.5, 1), body]
            }),
            past: [[0.0; TAPS + 2 * WAITS]; WAYS],
        }
    }

    /// All that comes back in this step, from every direction `WAITS` samples later, give or take what the hand does.
    pub(crate) fn hears(&mut self, back: &[[f32; HOP]; WAYS], out: &mut [f32; HOP]) {
        for (n, o) in out.iter_mut().enumerate() {
            let at: [f32; 3] = array::from_fn(|axis| {
                let [slow, words, body] = &mut self.sways[axis];
                let hand = 0.8 * slow.step() + 0.6 * words.step();
                self.size[0] * hand + self.size[1] * body.step()
            });
            *o = 0.0;
            for ((past, back), corner) in self.past.iter_mut().zip(back).zip(CORNERS) {
                past.copy_within(1.., 0);
                past[past.len() - 1] = back[n];
                let along: f32 = at.iter().zip(corner).map(|(a, c)| a * c).sum();
                let away = along / 3f32.sqrt();
                // The sample before the wanted moment, and how far behind it that is.
                let moment = (past.len() - 1 - WAITS) as f32 + away.clamp(-FAR, FAR);
                let whole = moment.floor();
                let taps = &BETWEEN[((moment - whole) * FINE as f32).round() as usize];
                let first = whole as usize + 1 - TAPS / 2;
                *o += (past[first..].iter().zip(taps))
                    .map(|(p, t)| p * t)
                    .sum::<f32>();
            }
        }
    }
}

/// From which direction each piece of 1.3 ms of a way comes.
fn direction(piece: usize) -> usize {
    ((piece as u32).wrapping_mul(2_654_435_761) >> 30) as usize
}

/// The way to one place, with a hand each direction on its own.
pub(crate) struct Place {
    way: PartitionedFir,
    in_hand: bool,
}

impl Place {
    pub(crate) fn new(place: &[f32], in_hand: bool) -> Self {
        Self {
            way: PartitionedFir::new(place, HOP),
            in_hand,
        }
    }

    /// What comes back of the newest step, by direction. Without a hand all of it is in the first.
    pub(crate) fn push(&mut self, heard: &[f32], back: &mut [[f32; HOP]; WAYS]) {
        if self.in_hand {
            let mut back = back.each_mut().map(|b| &mut b[..]);
            self.way.push_apart(heard, direction, &mut back);
        } else {
            self.way.push(heard, &mut back[0]);
        }
    }

    pub(crate) fn replace(&mut self, place: &[f32]) {
        self.way.replace(place);
    }
}
