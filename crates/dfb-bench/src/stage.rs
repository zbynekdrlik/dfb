//! What is lost of the stage while the PA plays the same sound. [`crate::quality::harm`] has a silent PA and does
//! not see it: the network has one gain for a band, and takes what comes straight from the stage away with what
//! comes back from the hall.

use crate::{
    RATE,
    closed_loop::Processor,
    left::level_in_db,
    played::Played,
    score::{Case, Event, MARGIN_DB, Trial, today_rings_at},
};

/// How much of what comes straight from the stage is gone behind a processing, dB. Without end when nobody can tell
/// it from what comes back.
#[derive(Clone, Copy, Debug)]
pub struct Lost {
    pub under_the_voice_db: f32,
    /// While nobody speaks.
    pub in_the_pause_db: f32,
}

/// So near is the source, and so loud against the voice at the microphone: straight, and what comes back of it.
const METRES: f32 = 1.5;
const LOUD_DB: f32 = -10.0;
/// Nobody speaks for 16 s. The pause that is looked at are the last 10 of them.
const BEFORE: usize = 16 * RATE as usize;
const PAUSE: usize = 10 * RATE as usize;

/// What the module reaches: 4.2 and 6.1 dB, the middle of ten pieces of music, each in four halls with the microphone in
/// front of the loudspeaker (29.12.2026, `models/voice.dfnn` without the feed; single ones lose up to 7 and 12 dB).
/// This is no wish and no limit of the ear: that stays at half a decibel for the voice and one for the pauses, as in
/// [`crate::quality::Harm::is_small`]. Whoever makes it better sets it lower.
pub const REACHED: Lost = Lost {
    under_the_voice_db: 4.3,
    in_the_pause_db: 6.2,
};
/// The same with the feed: 6.0 and 7.8 dB, single ones up to 11 and 14 dB.
pub const REACHED_WITH_FEED: Lost = Lost {
    under_the_voice_db: 6.1,
    in_the_pause_db: 7.9,
};

impl Lost {
    /// No worse than `limit`. Not a number is worse.
    pub fn is_within(&self, limit: &Lost) -> bool {
        self.under_the_voice_db <= limit.under_the_voice_db
            && self.in_the_pause_db <= limit.in_the_pause_db
    }
}

/// What a processing takes of `sound`, played again and again on the stage and by the PA, at today's working gain:
/// first nobody speaks, and then there is the voice of the case.
pub fn lost_from_stage(case: &Case, sound: &[f32], p: &mut dyn Processor, delay: usize) -> Lost {
    let gain = today_rings_at(case) - MARGIN_DB;
    let played = Played::new(
        case,
        BEFORE,
        sound.iter().copied().cycle(),
        LOUD_DB,
        Some(METRES),
    );
    let mut trial = Trial::new(case, p)
        .after(&vec![0.0; BEFORE])
        .with_played(Some(&played));
    let (_, clean, begins) = trial.whole_pass(gain, false, &Event::Nothing);
    let (direct, returned) = (&played.direct, &played.returned);
    let pause = begins - PAUSE..begins;
    let spoken = [&trial.voice[..], &direct[begins..], &returned[begins..]];
    let silent = [&direct[pause.clone()], &returned[pause.clone()]];
    let lost = |left_db: f32| {
        if left_db.is_nan() {
            f32::INFINITY
        } else {
            -left_db
        }
    };
    Lost {
        under_the_voice_db: lost(level_in_db(&spoken, 1, &clean[begins..], delay)),
        in_the_pause_db: lost(level_in_db(&silent, 0, &clean[pause], delay)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        hand::Moves,
        testing::{noise, test_room},
    };

    /// Turns everything down.
    struct Quieter(f32);
    impl Processor for Quieter {
        fn process(&mut self, block: &mut [f32]) {
            block.iter_mut().for_each(|s| *s *= self.0);
        }
        fn reset(&mut self) {}
    }

    fn lost(size: f32) -> Lost {
        let drums: Vec<f32> = (noise(3 * 48_000, 2).iter().enumerate())
            .map(|(n, x)| x * (-((n % 20_000) as f32) / 4_000.0).exp())
            .collect();
        lost_of(&drums, size)
    }

    fn lost_of(sound: &[f32], size: f32) -> Lost {
        let voice: Vec<f32> = (noise(4 * 48_000, 1).iter().enumerate())
            .map(|(n, x)| if n % 12_000 < 7_200 { *x } else { 0.0 })
            .collect();
        let case = Case {
            room: &test_room(1),
            voice: &voice,
            delay: 600,
            level_db: -44.0,
            moving: false,
            moves: Moves::default(),
            band: Vec::new(),
        };
        lost_from_stage(&case, sound, &mut Quieter(size), 0)
    }

    #[test]
    fn what_nobody_touches_is_not_lost_and_half_of_it_is_6_db() {
        let (all, half) = (lost(1.0), lost(0.5));
        for (lost, wanted) in [
            (all.under_the_voice_db, 0.0),
            (all.in_the_pause_db, 0.0),
            (half.under_the_voice_db, 6.02),
            (half.in_the_pause_db, 6.02),
        ] {
            assert!((lost - wanted).abs() < 0.5, "{lost} for {wanted} dB");
        }
        assert!(all.is_within(&REACHED) && !half.is_within(&REACHED));
    }

    /// A held tone from the stage and from the PA is one tone. Sorted by size it must not stand before the best ones.
    #[test]
    fn what_cannot_be_measured_is_the_worst() {
        let tone: Vec<f32> = (0..48_000)
            .map(|n| (std::f32::consts::TAU * 750.0 * n as f32 / RATE).sin())
            .collect();
        let pauses = [lost(1.0), lost_of(&tone, 1.0), lost_of(&tone, 1.0)];
        let middle = crate::score::quantile(pauses.iter().map(|l| l.in_the_pause_db), 0.5);
        assert_eq!(middle, f32::INFINITY);
    }

    #[test]
    fn what_cannot_be_measured_is_not_reached() {
        let good = Lost {
            under_the_voice_db: 0.0,
            in_the_pause_db: 0.0,
        };
        assert!(good.is_within(&REACHED));
        for bad in [f32::NAN, f32::INFINITY] {
            let (mut voice, mut pause) = (good, good);
            voice.under_the_voice_db = bad;
            pause.in_the_pause_db = bad;
            assert!(!voice.is_within(&REACHED) && !pause.is_within(&REACHED));
        }
    }
}
