//! What is played besides the voice and is meant to be heard: music, or somebody else who speaks. The PA plays it,
//! and it may also come straight from the stage to the microphone.

use crate::{
    HOP, RATE,
    closed_loop::{ClosedLoop, Nothing},
    from_db, rms,
    score::Case,
};

/// Samples for each metre that sound flies.
const METRE: f32 = RATE / 343.0;

/// Each from the first sample of what was before the voice to the last one of the voice.
#[derive(Clone, Debug)]
pub struct Played {
    /// What the loudspeaker gets of it.
    pub by_pa: Vec<f32>,
    /// What the hall brings back of that to the microphone, without this channel.
    pub returned: Vec<f32>,
    /// What comes straight from the stage; empty for nothing.
    pub direct: Vec<f32>,
}

impl Played {
    /// `sound`, that must not end too soon, begins `before` samples before the voice of the case. What comes back of
    /// it is `db` against the voice at the microphone; and so is what comes straight from the stage, when it is
    /// made so many `metres` away.
    pub fn new(
        case: &Case,
        before: usize,
        sound: impl Iterator<Item = f32>,
        db: f32,
        metres: Option<f32>,
    ) -> Self {
        let still = before / HOP;
        let sound: Vec<f32> = sound.take((still + case.voice.len() / HOP) * HOP).collect();
        let hall = |played: &[f32]| {
            // So quiet that nothing of this channel is in it.
            ClosedLoop::new(case.room, case.delay, -200.0, case.moving)
                .still_for(still)
                .with_band(played)
                .run(&vec![0.0; sound.len()], &mut Nothing)
                .mic
        };
        let wanted = from_db(case.level_db + db);
        // Quiet enough for the limiter of the loudspeaker.
        let quiet = 0.01 / rms(&sound).max(1e-9);
        let quietly = scaled(&sound, quiet);
        let by_pa = scaled(&quietly, wanted / rms(&hall(&quietly)).max(1e-9));
        let mut direct = Vec::new();
        if let Some(metres) = metres {
            direct = from_stage(&sound, metres, case.delay);
            direct = scaled(&direct, wanted / rms(&direct).max(1e-9));
        }
        Self {
            returned: hall(&by_pa),
            by_pa,
            direct,
        }
    }
}

fn scaled(x: &[f32], size: f32) -> Vec<f32> {
    x.iter().map(|v| v * size).collect()
}

/// After its flight, and four times more from floor, walls and desk: 1 to 12 ms later, 8 to 16 dB weaker, other
/// ones for each `stage`.
fn from_stage(sound: &[f32], metres: f32, stage: usize) -> Vec<f32> {
    let first = (metres * METRE).round() as usize;
    let reflections = (0..4).map(|k| {
        let any = ((stage * 4 + k) as f32 * 0.618_034).fract();
        let later = (1.0 + 3.0 * (k as f32 + 0.9 * any)) * 0.001 * RATE;
        let sign = if (stage + k).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        (first + later as usize, sign * from_db(-8.0 - 8.0 * any))
    });
    let mut heard = vec![0.0; sound.len()];
    for (at, size) in std::iter::once((first, 1.0)).chain(reflections) {
        for (h, s) in heard.iter_mut().skip(at).zip(sound) {
            *h += size * s;
        }
    }
    heard
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        db,
        testing::{noise, test_room},
    };

    #[test]
    fn it_reaches_the_microphone_as_loud_as_said_and_after_its_flight() {
        let (room, voice) = (test_room(2), noise(96_100, 1));
        let case = Case {
            room: &room,
            voice: &voice,
            delay: 700,
            level_db: -44.0,
            moving: false,
            band: Vec::new(),
        };
        let begins = 1_000;
        let mut sound = noise(200_000, 2);
        sound[..begins].fill(0.0);
        let of = |metres| Played::new(&case, 48_050, sound.iter().copied(), -10.0, metres);
        let played = of(Some(1.5));
        let len = 750 * HOP + 1_501 * HOP;
        for x in [&played.by_pa, &played.returned, &played.direct] {
            assert_eq!(x.len(), len);
        }
        for x in [&played.returned, &played.direct] {
            assert!((db(rms(x)) + 54.0).abs() < 0.05, "{} dB", db(rms(x)));
        }
        let first = |x: &[f32]| x.iter().position(|v| v.abs() > 1e-6).unwrap();
        assert_eq!(first(&played.direct), begins + 210, "1.5 m");
        assert!(first(&played.returned) >= begins + 700);
        assert!(of(None).direct.is_empty());
    }
}
