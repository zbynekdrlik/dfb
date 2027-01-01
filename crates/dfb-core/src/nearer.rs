//! How much louder the hall answers now than its table says.
//!
//! The table of how the hall fades is learned from the last 12 s. Somebody who walks up to a loudspeaker is there long
//! before it says so, and in the meantime the network is told 4 to 9 dB too little, just where the loop is loudest.
//! What the network takes away against what is due by the table says it within half a second.
//!
//! A part of the voice is always taken with the return, below 1.5 kHz most of all. So only the higher tones are asked,
//! in three regions, and the one that says the least decides: in front of a loudspeaker all of them come back louder.
//! Once the table has learned the new place, what is due is as loud as what is taken, and nothing is added any more.
//!
//! It asks the table as it was learned. How far the hall is believed changes what the network is told and not how loud
//! the hall is, so that comes in only when the table is told: a hall that nobody believes stays as quiet as it was.

use crate::fading::{DELAYS, EVERY, Fading, PLACES, by_place};

/// Steps of 1.33 ms in a second.
const STEPS: f32 = 750.0;
/// What is taken and what is due are smoothed over so many seconds.
const OVER: f32 = 0.4;
/// 1.5 to 3, 3 to 6.4 and 6.4 to 12.4 kHz, in places of the table.
const REGIONS: [std::ops::Range<usize>; 3] = [4..8, 8..17, 17..33];
const FIRST: usize = REGIONS[0].start;
const END: usize = REGIONS[2].end;
/// Up to the first of these nothing is added, from the second on all of it, and never more than the third one, dB.
const FROM_DB: f32 = 1.0;
const ALL_DB: f32 = 3.0;
const MOST_DB: f32 = 8.0;
/// Where less than this is due nothing can be said.
const AUDIBLE: f32 = 1e-10;
/// The network is told again when it changes by so much, dB, or when nothing is added any more.
const CHANGED_DB: f32 = 0.25;
/// Numbers below this are nothing, see `canceller.rs`.
const NOTHING: f32 = 1e-25;

pub(crate) struct Nearer {
    /// What is due by the table, at the places of the regions.
    due_now: Fading,
    /// The table as it was learned, how far it is believed, 0 to 1, and as it is told.
    learned: Vec<f32>,
    believed: f32,
    told: Vec<f32>,
    taken: [f32; REGIONS.len()],
    due: [f32; REGIONS.len()],
    /// Steps since the two began to be smoothed. Before `OVER` is full they say nothing.
    steps: usize,
    /// How much is added to the table that was told last, dB.
    added: f32,
}

impl Nearer {
    pub(crate) fn new() -> Self {
        // Around each place.
        let edges: Vec<usize> = (FIRST..=END).map(|p| p * EVERY - EVERY / 2).collect();
        Self {
            due_now: Fading::new(&edges),
            learned: vec![0.0; DELAYS * PLACES],
            believed: 0.0,
            told: vec![0.0; DELAYS * PLACES],
            taken: [0.0; REGIONS.len()],
            due: [0.0; REGIONS.len()],
            steps: 0,
            added: 0.0,
        }
    }

    /// How much is added now, dB.
    pub(crate) fn added_db(&self) -> f32 {
        self.added
    }

    /// The newest table of how the hall fades, as it was learned, and how far it is believed, 0 to 1. Gives what is to
    /// be told.
    pub(crate) fn learn(&mut self, table: &[f32], believed: f32) -> &[f32] {
        // What was due until now would have been so much louder by the new table. Otherwise what it has learned
        // meanwhile would be added once more until the smoothing has caught up.
        for (k, places) in REGIONS.into_iter().enumerate() {
            let all = |table: &[f32]| -> f32 {
                let rows = table.as_chunks::<PLACES>().0.iter();
                rows.map(|row| row[places.clone()].iter().sum::<f32>())
                    .sum()
            };
            let (before, now) = (all(&self.learned), all(table));
            if before > 0.0 {
                self.due[k] *= now / before;
            } else if now > 0.0 {
                self.begin();
            }
        }
        self.learned.copy_from_slice(table);
        self.believed = believed;
        self.due_now.learn(table);
        self.added = self.louder_db();
        self.tell()
    }

    fn tell(&mut self) -> &[f32] {
        let louder = self.believed * 10f32.powf(self.added / 10.0);
        for (t, l) in self.told.iter_mut().zip(&self.learned) {
            *t = louder * l;
        }
        &self.told
    }

    /// The power of each frequency in the newest step, what was taken away and what was sent. Gives the table when it is
    /// to be told anew.
    pub(crate) fn hear(&mut self, taken: &[f32], sent: &[f32]) -> Option<&[f32]> {
        let sent = by_place(sent, EVERY);
        self.due_now.hear(sent[FIRST..END].iter().copied());
        let taken = by_place(taken, EVERY);
        for (k, places) in REGIONS.into_iter().enumerate() {
            let due = &self.due_now.level[places.start - FIRST..places.end - FIRST];
            let due = due.iter().map(|db| 10f32.powf(db / 10.0)).sum::<f32>();
            let taken = taken[places].iter().sum::<f32>();
            for (all, new) in [(&mut self.taken[k], taken), (&mut self.due[k], due)] {
                *all += (new - *all) / (OVER * STEPS) + NOTHING;
            }
        }
        if !(self.taken.iter().chain(&self.due).sum::<f32>()).is_finite() {
            self.lose();
        }
        self.steps += 1;
        let added = self.louder_db();
        let little = added > 0.0 && (added - self.added).abs() < CHANGED_DB;
        if little || added == self.added {
            return None;
        }
        self.added = added;
        Some(self.tell())
    }

    fn louder_db(&self) -> f32 {
        if self.believed == 0.0 || (self.steps as f32) < OVER * STEPS {
            return 0.0;
        }
        let of = |(taken, due): (&f32, &f32)| {
            if *due < AUDIBLE {
                0.0
            } else {
                10.0 * (taken / due + 1e-9).log10()
            }
        };
        let least = (self.taken.iter().zip(&self.due).map(of)).fold(MOST_DB, f32::min);
        least.max(0.0) * ((least - FROM_DB) / (ALL_DB - FROM_DB)).clamp(0.0, 1.0)
    }

    /// After a break in the sound. Gives the table when it is to be told anew.
    pub(crate) fn pause(&mut self) -> Option<&[f32]> {
        self.lose();
        let louder = self.added > 0.0;
        self.added = 0.0;
        louder.then(|| self.tell())
    }

    fn lose(&mut self) {
        self.due_now.reset();
        self.begin();
    }

    fn begin(&mut self) {
        self.taken.fill(0.0);
        self.due.fill(0.0);
        self.steps = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BINS: usize = 513;
    /// The hall answers 20 dB below what is sent, at once and at all tones.
    const ANSWER: f32 = 0.01;

    /// It knows the hall as far as it is `believed`, and was told of it.
    fn knows(believed: f32) -> Nearer {
        let mut nearer = Nearer::new();
        believes(&mut nearer, believed);
        nearer
    }

    fn believes(nearer: &mut Nearer, believed: f32) {
        let table: Vec<f32> = (0..DELAYS * PLACES)
            .map(|k| f32::from(k < PLACES) * ANSWER)
            .collect();
        nearer.learn(&table, believed);
    }

    /// What is added after some seconds in which the hall answers so much louder (dB) at each frequency (Hz) than it did
    /// when it was learned.
    fn after(nearer: &mut Nearer, seconds: f32, louder: fn(f32) -> f32) -> f32 {
        let taken: Vec<f32> = (0..BINS)
            .map(|k| ANSWER * 10f32.powf(louder(k as f32 * 46.875) / 10.0))
            .collect();
        for _ in 0..(seconds * STEPS) as usize {
            nearer.hear(&taken, &[1.0; BINS]);
        }
        nearer.added_db()
    }

    #[test]
    fn a_louder_answer_is_told_within_a_second_and_taken_back() {
        let mut nearer = knows(1.0);
        assert_eq!(after(&mut nearer, 2.0, |_| 0.0), 0.0);
        let added = after(&mut nearer, 1.0, |_| 6.0);
        assert!((5.0..6.3).contains(&added), "{added} dB");
        let told = nearer.told[10] / nearer.learned[10];
        assert!(
            (10.0 * told.log10() - added).abs() < 0.01,
            "told {told} times"
        );
        // The table has learned the new place.
        let louder: Vec<f32> = nearer.learned.iter().map(|l| 4.0 * l).collect();
        nearer.learn(&louder, 1.0);
        let left = after(&mut nearer, 2.0, |_| 6.0);
        assert_eq!(left, 0.0);
    }

    #[test]
    fn it_never_adds_more_than_eight_db() {
        assert_eq!(after(&mut knows(1.0), 3.0, |_| 20.0), MOST_DB);
    }

    /// A part of the voice that was taken with the return, or a howl.
    #[test]
    fn what_is_louder_at_some_tones_only_is_no_loudspeaker() {
        for louder in [
            |hz| if hz < 6_000.0 { 10.0 } else { 0.0 },
            |hz| if hz > 3_500.0 { 10.0 } else { 0.0 },
        ] {
            assert_eq!(after(&mut knows(1.0), 2.0, louder), 0.0);
        }
    }

    /// Of a hall that is hardly believed only that part is due. What is taken beyond that says nothing.
    #[test]
    fn a_hall_that_nobody_believes_is_not_made_louder() {
        assert_eq!(after(&mut knows(0.1), 2.0, |_| 0.0), 0.0);
        assert_eq!(after(&mut knows(0.0), 2.0, |_| 20.0), 0.0);
    }

    /// The most that is added within a second in which the hall answers as it was learned.
    fn most_within_a_second(nearer: &mut Nearer) -> f32 {
        (0..STEPS as usize).fold(0.0, |most: f32, _| {
            nearer.hear(&[ANSWER; BINS], &[1.0; BINS]);
            most.max(nearer.added_db())
        })
    }

    #[test]
    fn a_hall_that_is_believed_more_than_before_does_not_answer_louder() {
        for (before, now) in [(0.0, 1.0), (0.3, 1.0), (0.0, 0.1)] {
            let mut nearer = knows(before);
            after(&mut nearer, 2.0, |_| 0.0);
            believes(&mut nearer, now);
            let most = most_within_a_second(&mut nearer);
            assert!(
                most < 0.5,
                "believed {before}, then {now}: {most} dB are added"
            );
        }
    }

    #[test]
    fn what_the_table_has_learned_meanwhile_is_not_added_once_more() {
        let mut nearer = knows(1.0);
        after(&mut nearer, 2.0, |_| 6.0);
        let louder: Vec<f32> = nearer.learned.iter().map(|l| 4.0 * l).collect();
        nearer.learn(&louder, 1.0);
        let told = 10.0 * (nearer.told[10] / louder[10]).log10();
        assert!(told < 1.0, "told {told} dB more than there is");
    }

    /// What was sent before the break still comes back after it.
    #[test]
    fn a_broken_number_does_not_make_the_hall_louder() {
        let mut nearer = knows(1.0);
        after(&mut nearer, 2.0, |_| 0.0);
        nearer.hear(&[f32::NAN; BINS], &[1.0; BINS]);
        let most = most_within_a_second(&mut nearer);
        assert!(most < 0.5, "{most} dB are added");
    }

    #[test]
    fn a_break_or_a_broken_number_leaves_nothing_behind() {
        let mut nearer = knows(1.0);
        after(&mut nearer, 1.0, |_| 6.0);
        nearer.pause();
        assert_eq!(after(&mut nearer, 0.1, |_| 0.0), 0.0);
        nearer.hear(&[f32::NAN; BINS], &[1.0; BINS]);
        let added = after(&mut nearer, 1.0, |_| 6.0);
        assert!((5.0..6.3).contains(&added), "{added} dB");
    }
}
