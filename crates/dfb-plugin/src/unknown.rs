//! Notices when the hall stays unknown although it could be known: the microphone is open and the PA plays. The module
//! then lets everything through, and nothing else tells that from a hall that is quiet.

use crate::watch::{KNOWN, Report};

/// So many looks in a row, a minute of them. In our hall ten seconds of speech are enough.
const LOOKS: usize = 6;
/// And it is said once more after so many, five minutes.
const AGAIN: usize = 30;
/// The PA counts from this level on, against the microphone. Speech at the gain of a service has -15 dB there.
const PLAYS_DB: f32 = -25.0;
/// Who slept through more of a look than this had no open microphone.
const ASLEEP: f32 = 0.5;

#[derive(Default)]
pub struct Unknown {
    looks: usize,
}

impl Unknown {
    /// What there is to say after this look. One in which the hall could not be learned changes nothing.
    pub fn look(&mut self, now: &Report) -> Option<String> {
        if now.believed >= KNOWN {
            self.looks = 0;
            return None;
        }
        if now.slept.is_some_and(|share| share > ASLEEP) {
            return None;
        }
        // There is one several times in a second as long as somebody is heard and its thread lives.
        let runs = now.search.is_some();
        let pa_db = now.pa_db.filter(|db| *db > PLAYS_DB)?;
        self.looks += 1;
        (self.looks >= LOOKS && (self.looks - LOOKS).is_multiple_of(AGAIN)).then(|| {
            format!(
                "THE HALL IS NOT KNOWN after {} looks with an open microphone and a PA that plays, now at {pa_db:.0} dB: \
                 nothing is taken away{}",
                self.looks,
                if runs { "" } else { ", for no search runs" }
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::watch::Watch;
    use std::time::Duration;

    /// Ten seconds with the PA at this level, or silent, and the hall believed so far.
    fn look(pa_db: Option<f32>, believed: f32) -> Report {
        let watch = Watch::default();
        watch.levels(1.0, 0.0, 1.0);
        watch.pa(pa_db.map_or(0.0, |db| 10f32.powf(db / 10.0)), None);
        watch.searched(Duration::from_millis(20));
        watch.followed(0.0, believed);
        watch.read()
    }

    fn said(looks: impl IntoIterator<Item = Report>) -> Vec<usize> {
        let mut unknown = Unknown::default();
        (looks.into_iter().enumerate())
            .filter_map(|(k, now)| unknown.look(&now).map(|_| k))
            .collect()
    }

    #[test]
    fn a_minute_without_a_hall_is_said_and_again_every_five() {
        let all = said((0..70).map(|_| look(Some(-14.0), 0.0)));
        assert_eq!(all, [5, 35, 65]);
        let mut unknown = Unknown::default();
        let last = (0..6)
            .filter_map(|_| unknown.look(&look(Some(-14.0), 0.0)))
            .next();
        assert!(last.unwrap().contains("after 6 looks"));
    }

    #[test]
    fn a_silent_pa_and_a_hall_that_is_known_are_nothing() {
        assert_eq!(said((0..40).map(|_| look(None, 0.0))), [0; 0]);
        assert_eq!(said((0..40).map(|_| look(Some(-40.0), 0.0))), [0; 0]);
        assert_eq!(
            said((0..40).map(|k| look(Some(-14.0), if k % 5 == 4 { 0.9 } else { 0.0 }))),
            [0; 0]
        );
    }

    /// A PA that is silent in between, as between two sentences, does not begin the minute anew.
    #[test]
    fn a_pause_does_not_hide_it() {
        let all = said((0..14).map(|k| look((k % 2 == 0).then_some(-14.0), 0.0)));
        assert_eq!(all, [10]);
    }

    /// A microphone in its stand only hisses, and the PA plays songs: it sleeps, and no search runs while it does. That says
    /// nothing of the hall.
    #[test]
    fn a_microphone_that_sleeps_is_no_open_one() {
        use crate::channel::Channel;
        use dfb_core::Network;
        let watch = std::sync::Arc::new(Watch::default());
        let net = Network::load(include_bytes!("../../../models/voice.dfnn")).unwrap();
        let mut channel = Channel::new(48_000.0, net, watch.clone()).unwrap();
        let mut search = channel.search();
        let mut unknown = Unknown::default();
        for k in 0..8 * 7_500 {
            // -93 dBFS.
            let mut hiss = std::array::from_fn::<f32, 64, _>(|n| [2e-5, -2e-5][n % 2]);
            let song = std::array::from_fn::<f32, 64, _>(|n| 0.05 * ((n % 16) as f32 / 8.0 - 1.0));
            channel.run(&mut hiss, &song);
            if search.work() {
                watch.searched(Duration::from_millis(20));
            }
            if k % 7_500 == 7_499 {
                assert_eq!(unknown.look(&watch.read()), None);
            }
        }
    }

    /// Its thread could not be started, or has ended. Then the hall stays unknown for sure.
    #[test]
    fn a_search_that_does_not_run_is_said_too() {
        let mut unknown = Unknown::default();
        let said = (0..6).find_map(|_| {
            let watch = Watch::default();
            watch.levels(1.0, 0.0, 1.0);
            watch.pa(0.1, None);
            unknown.look(&watch.read())
        });
        assert!(said.unwrap_or_default().contains("no search runs"));
    }
}
