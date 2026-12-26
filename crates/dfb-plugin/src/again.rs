//! Notices when a microphone rings again and again, from what the watch has counted in each look.

use crate::watch::Report;
use std::collections::{BTreeMap, VecDeque};

/// So many looks are kept, five minutes of them, and so many of these must have rung.
const LOOKS: usize = 30;
const RANG: usize = 3;
/// A held note is cut now and then as if it were a howl, a quarter of the looks at a singer. Then the return
/// that is expected stays 19 dB and more below the microphone, while with a real howl it was above -14 dB.
const RETURNS_DB: f32 = -16.0;

struct Look {
    /// None when nothing rang.
    howls: Vec<(usize, u32)>,
    /// How loud the PA was against what goes out here. Beside songs what comes back is mostly the songs, and a note
    /// may pass for a howl.
    pa_db: Option<f32>,
}

#[derive(Default)]
pub struct Again {
    /// The last ones.
    looks: VecDeque<Look>,
    /// Looks until it may be said once more.
    quiet: usize,
}

impl Again {
    /// What there is to say after this look.
    pub fn look(&mut self, now: &Report) -> Option<String> {
        let rang = now.back_db.is_some_and(|db| db > RETURNS_DB);
        let howls = if rang { now.howls.clone() } else { vec![] };
        let pa_db = now.pa_db.zip(now.out_db).map(|(pa, out)| pa - out);
        self.looks.push_back(Look { howls, pa_db });
        if self.looks.len() > LOOKS {
            self.looks.pop_front();
        }
        self.quiet = self.quiet.saturating_sub(1);
        let all = self.looks.iter().filter(|look| !look.howls.is_empty());
        let rang = all.clone().count();
        if rang < RANG || self.quiet > 0 {
            return None;
        }
        self.quiet = LOOKS;
        let mut places = BTreeMap::new();
        for (hz, times) in all.clone().flat_map(|look| &look.howls) {
            *places.entry(*hz).or_insert(0) += times;
        }
        let mut places: Vec<(usize, u32)> = places.into_iter().collect();
        places.sort_by_key(|(_, times)| std::cmp::Reverse(*times));
        let howls: String = (places.iter().take(5))
            .map(|(hz, times)| format!(" {hz} Hz x{times}"))
            .collect();
        let pa = (all.filter_map(|look| look.pa_db)).fold(None, |ends, db| {
            let (least, most) = ends.unwrap_or((db, db));
            Some((db.min(least), db.max(most)))
        });
        let pa = pa.map_or(String::new(), |(least, most)| {
            format!("; the PA was {least:.0} to {most:.0} dB louder than what goes out here")
        });
        Some(format!(
            "RINGS AGAIN AND AGAIN: in {rang} of the last {} looks;{howls}{pa}",
            self.looks.len()
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::watch::Watch;

    /// A look with howls at these frequencies and a return so many decibels below the microphone.
    fn look(howls: &[f32], back_db: f32) -> Report {
        let watch = Watch::default();
        watch.block(64);
        watch.levels(1.0, 10f32.powf(back_db / 10.0), 1.0);
        howls.iter().for_each(|hz| watch.howl(*hz));
        watch.read()
    }

    fn said(looks: impl IntoIterator<Item = Report>) -> Vec<(usize, String)> {
        let mut again = Again::default();
        (looks.into_iter().enumerate())
            .filter_map(|(k, now)| Some((k, again.look(&now)?)))
            .collect()
    }

    #[test]
    fn three_looks_with_a_howl_are_said_once_with_the_loudest_places() {
        let all = said((0..40).map(|k| match k {
            4 => look(&[640.0], -13.0),
            9 | 20 => look(&[2310.0, 2310.0], -9.0),
            _ => look(&[], -12.0),
        }));
        let line = "RINGS AGAIN AND AGAIN: in 3 of the last 21 looks; 2310 Hz x4 640 Hz x1";
        assert_eq!(all, [(20, line.to_string())]);
    }

    #[test]
    fn as_long_as_it_goes_on_it_is_said_every_five_minutes() {
        let all = said((0..70).map(|_| look(&[500.0], -10.0)));
        assert_eq!(all.iter().map(|a| a.0).collect::<Vec<_>>(), [2, 32, 62]);
    }

    #[test]
    fn three_howls_within_an_hour_are_nothing() {
        let rare = |k| if k % 15 == 0 { &[500.0][..] } else { &[] };
        assert_eq!(said((0..360).map(|k| look(rare(k), -10.0))), []);
    }

    /// Nobody can tell a note beside songs from a howl by the levels, so it is said, with what tells songs: how loud
    /// the PA was. A fader that opened within a look, or was raised later, hides nothing.
    #[test]
    fn beside_songs_it_is_said_too_with_how_loud_the_pa_was() {
        let beside = |pa_db: f32, howls: &[f32]| {
            let watch = Watch::default();
            watch.levels(1.0, 0.1, 1.0);
            watch.pa(10f32.powf(pa_db / 10.0), None);
            howls.iter().for_each(|hz| watch.howl(*hz));
            watch.read()
        };
        let opened = beside(-45.0, &[]);
        let all = said([opened].into_iter().chain((0..360).map(|k| {
            let pa_db = if k % 2 == 0 { -12.0 } else { 6.0 };
            beside(pa_db, &[340.0])
        })));
        assert_eq!(all.len(), 12, "{all:?}");
        let line = "RINGS AGAIN AND AGAIN: in 3 of the last 4 looks; 340 Hz x3; \
                    the PA was -12 to 6 dB louder than what goes out here";
        assert_eq!(all[0], (3, line.to_string()));
    }

    /// Nothing comes back from the hall, so what was cut is a note.
    #[test]
    fn a_singer_does_not_ring() {
        assert_eq!(said((0..60).map(|_| look(&[340.0, 750.0], -20.0))), []);
    }
}
