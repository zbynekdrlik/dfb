//! The weights in `models` are a trained network and do their work: a small check with a made-up voice and
//! hall, because no recording may be in the repository. Such a voice is strange to the network, so the limits
//! here are wide; what it is worth with real voices stands in `models/README.md`.

use dfb_bench::{
    HOP, RATE,
    closed_loop::{ClosedLoop, Nothing, Processor, rings},
    filter::Live,
    limit::critical_gain_db,
    quality::harm,
    room::Room,
};
use std::f32::consts::TAU;

const DELAY: usize = 500;

fn shipped() -> Live {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/voice.dfnn");
    let weights = std::fs::read(path).expect("the weights are in the repository");
    Live::new(&weights, 0.0, true).expect("weights of a network that hears the return")
}

/// White noise between -1 and 1 (xorshift, the same on every machine).
fn noise(len: usize, seed: u64) -> Vec<f32> {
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

/// Six seconds of somebody who talks: the pulses of a throat through the three resonances of a vowel, four
/// syllables a second, a breath after every sixth, and a quiet room.
fn voice() -> Vec<f32> {
    let len = 6 * RATE as usize;
    let vowels = [
        [700.0, 1200.0, 2600.0],
        [350.0, 2000.0, 2700.0],
        [450.0, 900.0, 2500.0],
    ];
    let (breath, room) = (noise(len, 5), noise(len, 6));
    let mut phase = 0.0f32;
    let mut memory = [[0.0f32; 2]; 3];
    (0..len)
        .map(|n| {
            let t = n as f32 / RATE;
            let syllable = (t * 4.0) as usize;
            let within = (t * 4.0).fract();
            let loud = if syllable % 7 == 6 {
                0.0
            } else {
                (within * std::f32::consts::PI).sin().powf(0.7)
            };
            phase += (125.0 + 20.0 * (t * 1.7).sin() - 15.0 * within) / RATE;
            // An opening and a quick closing of the throat, once a period.
            let open = phase.fract();
            let pulse = if open < 0.6 {
                (open / 0.6).powi(2)
            } else {
                0.0
            } - 0.2;
            let x = (pulse + 0.03 * breath[n]) * loud;
            let vowel = &vowels[syllable % 3];
            let mut y = 0.0;
            for ((hz, m), share) in vowel.iter().zip(&mut memory).zip([1.0, 0.5, 0.25]) {
                let r = (-std::f32::consts::PI * 90.0 / RATE).exp();
                let out = (1.0 - r) * x + 2.0 * r * (TAU * hz / RATE).cos() * m[0] - r * r * m[1];
                *m = [out, m[0]];
                y += share * out;
            }
            0.05 * y + 2e-5 * room[n]
        })
        .collect()
}

/// A few strong early echoes and a tail that dies away, through a loudspeaker that gets quieter above 4 kHz.
fn hall(seed: u64) -> Room {
    let place = |seed: u64| {
        let (tail, echo) = (noise(12_000, seed), noise(8, seed + 1000));
        let mut ir: Vec<f32> = tail
            .iter()
            .enumerate()
            .map(|(n, x)| 0.05 * x * (-(n as f32) / 2500.0).exp())
            .collect();
        for (k, e) in echo.iter().enumerate() {
            ir[40 + 180 * k] += 0.5 * e;
        }
        let keep = (-TAU * 4000.0 / RATE).exp();
        for _ in 0..2 {
            let mut last = 0.0;
            for v in &mut ir {
                last = *v + keep * (last - *v);
                *v = last;
            }
        }
        ir
    };
    Room {
        places: vec![place(seed), place(seed + 500)],
    }
}

#[test]
fn the_shipped_network_keeps_a_loop_quiet_that_rings_without_it() {
    let voice = voice();
    for seed in [1, 2, 3] {
        let hall = hall(seed);
        let gain = critical_gain_db(hall.start(), DELAY) + 3.0;
        let ringing = |p: &mut dyn Processor| {
            rings(
                &voice,
                &ClosedLoop::new(&hall, DELAY, gain, false)
                    .run(&voice, p)
                    .mic,
            )
        };
        assert!(ringing(&mut Nothing), "hall {seed} does not ring by itself");
        assert!(!ringing(&mut shipped()), "hall {seed} rings");
    }
}

#[test]
fn the_shipped_network_leaves_a_voice_alone_that_needs_nothing() {
    let voice = voice();
    let mut out = voice.clone();
    let mut live = shipped();
    for block in out.as_chunks_mut::<HOP>().0 {
        live.process(block);
    }
    let h = harm(&voice, &out, HOP);
    assert!(h.voice_db.abs() < 1.5 && h.pauses_db.abs() < 2.0, "{h:?}");
}

/// The repository is public. A training marks weights that learned from our people's voices (`own.MARK`).
#[test]
fn the_shipped_network_has_learned_from_public_recordings_only() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/voice.dfnn");
    let net = dfb_core::Network::load(&std::fs::read(path).unwrap()).unwrap();
    let data = net.about()["data"].as_str().expect("what it learned from");
    assert!(data.contains("CC BY 4.0"), "{data}");
    assert!(!data.contains("NOT TO BE PUBLISHED"), "{data}");
}
