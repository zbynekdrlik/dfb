//! Turns everything down where the hall answers too loud, as in front of a loudspeaker.
//!
//! What a loop does is decided by how loud the hall answers what is sent. In front of a loudspeaker that is 4 to 9 dB
//! more than elsewhere, and no processing holds a loop so far beyond the point where it rings. Somebody at the desk
//! would pull the fader down there, if they were quick enough. This does it, by as much as the answer is over the limit
//! and no more. Everywhere else it does nothing.
//!
//! How loud the answer is it sees in what the network takes away, against what was sent, both over the last moments.
//! What was sent is taken behind this gain, so the answer does not change with it.

use crate::fading::{EVERY, PLACES, by_place};

/// Steps of 1.33 ms in a second.
const STEPS: f32 = 750.0;
/// Both powers are smoothed over so many seconds.
const OVER: f32 = 0.7;
/// It turns down by so much at most.
const MOST_DB: f32 = 12.0;
/// dB in a second, down and up again.
const DOWN: f32 = 12.0;
const UP: f32 = 2.0;
/// The mean of so many of the loudest places counts, of those from 375 Hz to 12 kHz.
const LOUDEST: usize = 3;
const COUNT: std::ops::Range<usize> = 1..33;
/// A place says something only while what is sent there is within 30 dB of the loudest one, and no hiss.
const BESIDE: f32 = 1e-3;
const HISS: f32 = 1e-10;
/// How much louder the PA plays the own output is seen in what rises and falls with it, for other sound does not. Both
/// are smoothed over the first time (s), so that a way of some milliseconds through the desk does no harm, and
/// compared over the second one, so many places to each side together.
const SYLLABLE: f32 = 0.1;
const COMPARED: f32 = 10.0;
const NEAR: usize = 2;
/// In less than so many seconds the band and the first word rise together by chance.
const SOONEST: f32 = 1.0;
/// In the own output there is always a rest of the band too, and that would look as if the desk made it far louder. So only
/// moments count in which the network took at most so many times what it left, and of the last blocks of so many seconds
/// of such moments also how loud the PA was at least against the own output: then the voice was louder than the band.
const LEFT: f32 = 4.0;
const BLOCKS: usize = 3;
const BLOCK: f32 = 10.0;
/// The PA's sound may come so many steps later than the own output, 32 ms. At the beginning of a word the desk would
/// look far too quiet otherwise.
const LATE: usize = 24;
/// Numbers below this are nothing, see `canceller.rs`.
const NOTHING: f32 = 1e-25;

/// The own output and what the PA plays, at one place.
#[derive(Clone, Copy, Default)]
struct Desk {
    now: [f32; 2],
    mean: [f32; 2],
    steps: f32,
    /// How much the own output varies, and how much the PA's sound with it.
    varies: f32,
    along: f32,
}

impl Desk {
    fn hear(&mut self, now: [f32; 2]) {
        for (n, new) in self.now.iter_mut().zip(now) {
            *n += (new - *n) / (SYLLABLE * STEPS) + NOTHING;
        }
        // At first all that was heard counts alike.
        self.steps = (self.steps + 1.0).min(COMPARED * STEPS);
        let by = 1.0 / self.steps;
        let off: [f32; 2] = std::array::from_fn(|k| self.now[k] - self.mean[k]);
        for (m, off) in self.mean.iter_mut().zip(off) {
            *m += by * off;
        }
        self.varies += by * (off[0] * off[0] - self.varies);
        self.along += by * (off[0] * off[1] - self.along);
    }
}

pub(crate) struct Ride {
    /// The answer of the hall at its loudest places from which on it is turned down, dB. `None` for never.
    pub(crate) limit: Option<f32>,
    taken: [f32; PLACES],
    sent: [f32; PLACES],
    /// The own output, when what was sent is all that the PA plays.
    own: [f32; PLACES],
    /// The same in the last steps, the oldest one at `oldest`.
    own_before: [[f32; PLACES]; LATE],
    oldest: usize,
    desk: [Desk; PLACES],
    /// The newest block first, and the steps in it.
    least: [[f32; PLACES]; BLOCKS],
    steps: usize,
    /// Now, dB.
    down: f32,
    gain: f32,
}

impl Ride {
    pub(crate) fn new() -> Self {
        Self {
            limit: None,
            taken: [0.0; PLACES],
            sent: [0.0; PLACES],
            own: [0.0; PLACES],
            own_before: [[0.0; PLACES]; LATE],
            oldest: 0,
            desk: [Desk::default(); PLACES],
            least: [[f32::INFINITY; PLACES]; BLOCKS],
            steps: 0,
            down: 0.0,
            gain: 1.0,
        }
    }

    /// How far everything is turned down now, dB, never above 0.
    pub(crate) fn down_db(&self) -> f32 {
        self.down
    }

    /// The power of each frequency in the newest step: what was taken away, what was sent, and the own output when
    /// that is not the same.
    pub(crate) fn hear(&mut self, taken: &[f32], sent: &[f32], own: Option<&[f32]>) {
        let smooth = |all: &mut [f32; PLACES], power: &[f32]| {
            for (a, p) in all.iter_mut().zip(by_place(power, EVERY)) {
                *a += (p - *a) / (OVER * STEPS) + NOTHING;
            }
        };
        smooth(&mut self.taken, taken);
        smooth(&mut self.sent, sent);
        if let Some(own) = own {
            smooth(&mut self.own, own);
            let before = std::mem::replace(&mut self.own_before[self.oldest], self.own);
            self.oldest = (self.oldest + 1) % LATE;
            let now = by_place(own, EVERY).into_iter().zip(by_place(sent, EVERY));
            let mut counts = false;
            let speaks = heard(&before);
            let most = LEFT / (self.gain * self.gain);
            for (place, (desk, (own, sent))) in self.desk.iter_mut().zip(now).enumerate() {
                if speaks(place) && self.taken[place] < most * before[place] {
                    counts = true;
                    desk.hear([own, sent]);
                    let louder = self.sent[place] / before[place];
                    self.least[0][place] = self.least[0][place].min(louder);
                }
            }
            self.steps += usize::from(counts);
            if self.steps == (BLOCK * STEPS) as usize {
                self.steps = 0;
                self.least.rotate_right(1);
                self.least[0].fill(f32::INFINITY);
            }
        }
        let sums = self.taken.iter().chain(&self.sent).chain(&self.own);
        let desks = self.desk.iter().map(|d| d.varies + d.along);
        if !(sums.sum::<f32>() + desks.sum::<f32>()).is_finite() {
            self.pause();
            self.forget_the_desk();
        }
        // While nobody speaks it stays as it is: the next word comes from the same place.
        let wanted = match self.limit {
            Some(limit) => {
                (self.answer_db(own.is_some())).map(|a| (limit - a).clamp(-MOST_DB, 0.0))
            }
            None => Some(0.0),
        };
        if let Some(wanted) = wanted {
            self.down += (wanted - self.down).clamp(-DOWN / STEPS, UP / STEPS);
        }
    }

    /// How much louder the PA plays the own output at this place, 0 while that is not known.
    fn through_the_desk(&self, place: usize) -> f32 {
        if self.desk[place].steps < SOONEST * STEPS {
            return 0.0;
        }
        let near = &self.desk[place.saturating_sub(NEAR)..(place + NEAR + 1).min(PLACES)];
        let sum = |of: fn(&Desk) -> f32| near.iter().map(of).sum::<f32>();
        let along = (sum(|d| d.along) / (sum(|d| d.varies) + HISS * HISS)).max(0.0);
        self.least
            .iter()
            .fold(along, |l, block| l.min(block[place]))
    }

    fn forget_the_desk(&mut self) {
        self.desk.fill(Desk::default());
        self.least = [[f32::INFINITY; PLACES]; BLOCKS];
    }

    /// How loud the own output comes back at the loudest places, dB. Nothing while there is nothing to hear.
    fn answer_db(&self, from_pa: bool) -> Option<f32> {
        let sent = heard(&self.sent);
        // Where the own output says nothing, nothing is known of its way through the desk either.
        let own = heard(&self.own);
        let heard = |place: usize| sent(place) && (!from_pa || own(place));
        let mut loudest = [0.0f32; LOUDEST];
        let mut count = 0;
        for place in COUNT.filter(|place| heard(*place)) {
            let desk = if from_pa {
                self.through_the_desk(place)
            } else {
                1.0
            };
            count += 1;
            let mut answer = desk * self.taken[place] / self.sent[place];
            for l in &mut loudest {
                if answer > *l {
                    std::mem::swap(&mut answer, l);
                }
            }
        }
        let mean = loudest.iter().sum::<f32>() / LOUDEST as f32;
        (count >= LOUDEST).then(|| 10.0 * (mean + 1e-10).log10())
    }

    pub(crate) fn process(&mut self, block: &mut [f32]) {
        let from = self.gain;
        self.gain = 10f32.powf(self.down / 20.0);
        if from == 1.0 && self.gain == 1.0 {
            return;
        }
        let step = (self.gain - from) / block.len() as f32;
        for (k, b) in block.iter_mut().enumerate() {
            *b *= from + step * (k + 1) as f32;
        }
    }

    /// After a break in the sound. It goes on from where it was.
    pub(crate) fn pause(&mut self) {
        self.taken.fill(0.0);
        self.sent.fill(0.0);
        self.own.fill(0.0);
        self.own_before.fill([0.0; PLACES]);
    }

    /// Another way through the desk. How far it is turned down stays for now, for a voice that jumps up is what nobody
    /// wants in front of a loudspeaker. With a PA that plays it goes up slowly until enough speech was heard again.
    pub(crate) fn forget(&mut self) {
        self.pause();
        self.forget_the_desk();
    }

    /// Another microphone.
    pub(crate) fn reset(&mut self) {
        self.forget();
        (self.down, self.gain) = (0.0, 1.0);
    }
}

/// Whether a place of these powers says something.
fn heard(power: &[f32; PLACES]) -> impl Fn(usize) -> bool + use<> {
    let most = power[COUNT].iter().fold(0.0f32, |m, p| m.max(*p));
    let power = *power;
    move |place| power[place] > HISS && power[place] > BESIDE * most
}

#[cfg(test)]
mod tests {
    use super::*;

    const BINS: usize = 513;
    const LIMIT_DB: f32 = -1.0;

    fn riding() -> Ride {
        let mut ride = Ride::new();
        ride.limit = Some(LIMIT_DB);
        ride
    }

    /// After so many seconds in which the hall answers with `answer_db`.
    fn after(ride: &mut Ride, seconds: f32, answer_db: f32) -> f32 {
        let (sent, taken) = ([1e-4; BINS], [1e-4 * 10f32.powf(answer_db / 10.0); BINS]);
        for _ in 0..(seconds * STEPS) as usize {
            ride.hear(&taken, &sent, None);
        }
        ride.down_db()
    }

    #[test]
    fn a_hall_that_answers_as_usual_changes_nothing() {
        let mut ride = riding();
        assert_eq!(after(&mut ride, 5.0, LIMIT_DB - 0.5), 0.0);
        let mut block = [0.3; 64];
        ride.process(&mut block);
        assert_eq!(block, [0.3; 64]);
    }

    #[test]
    fn it_turns_down_by_what_is_too_loud_and_back_up_slowly() {
        let mut ride = riding();
        assert!((after(&mut ride, 5.0, LIMIT_DB + 5.0) + 5.0).abs() < 0.1);
        let mut block = [1.0; 64];
        ride.process(&mut block);
        assert!(block.windows(2).all(|w| w[1] < w[0]), "no jump");
        ride.process(&mut block);
        // No hall is so loud that nothing of the voice is left.
        assert!((after(&mut ride, 5.0, 15.0) + MOST_DB).abs() < 0.01);
        // The loud answer is forgotten first.
        let before = after(&mut ride, 4.0, -10.0);
        let back = after(&mut ride, 1.0, -10.0) - before;
        assert!(before < -UP && (back - UP).abs() < 0.1, "{before} {back}");
        assert_eq!(after(&mut ride, 10.0, -10.0), 0.0);
    }

    #[test]
    fn switched_off_it_comes_back_and_stays_there() {
        let mut ride = riding();
        after(&mut ride, 5.0, LIMIT_DB + 5.0);
        ride.limit = None;
        assert!(after(&mut ride, 1.0, 5.0) < -2.0, "no jump");
        assert_eq!(after(&mut ride, 3.0, 5.0), 0.0);
    }

    #[test]
    fn somebody_who_steps_in_front_of_a_loudspeaker_is_turned_down_within_a_second() {
        let mut ride = riding();
        after(&mut ride, 5.0, LIMIT_DB - 6.0);
        let soon = after(&mut ride, 1.0, LIMIT_DB + 6.0);
        assert!(soon < -3.0, "{soon} dB");
    }

    /// One loud whistle that is no return, or a place at which hardly anything is sent.
    #[test]
    fn a_single_place_does_not_decide() {
        let mut ride = riding();
        let mut sent = [1e-4; BINS];
        let mut taken = [1e-6; BINS];
        taken[10 * EVERY] = 1e-4;
        sent[100..200].fill(1e-8);
        taken[100..200].fill(1e-6);
        for _ in 0..3_000 {
            ride.hear(&taken, &sent, None);
        }
        assert_eq!(ride.down_db(), 0.0);
    }

    #[test]
    fn silence_and_what_is_no_number_are_no_answer() {
        let mut ride = riding();
        for _ in 0..3_000 {
            ride.hear(&[1e-3; BINS], &[0.0; BINS], None);
        }
        assert_eq!(ride.down_db(), 0.0);
        ride.hear(&[f32::NAN; BINS], &[1e-3; BINS], None);
        let down = after(&mut ride, 5.0, LIMIT_DB + 5.0);
        assert!((down + 5.0).abs() < 0.1, "{down} dB");
        // Nobody speaks for a while, in front of the loudspeaker.
        for _ in 0..15_000 {
            ride.hear(&[0.0; BINS], &[0.0; BINS], None);
        }
        assert!((ride.down_db() - down).abs() < 0.1, "{}", ride.down_db());
    }

    /// Syllables, and beats at another pace.
    fn swings(k: usize, hz: f32) -> f32 {
        1.0 + (std::f32::consts::TAU * hz * k as f32 / STEPS).sin() * 0.95
    }

    /// The desk makes the voice 6 dB louder, and the hall answers all that the PA plays. The band in it is not ours.
    #[test]
    fn with_the_sound_of_the_pa_only_the_own_part_counts() {
        let run = |answer_db: f32, music: f32| {
            let mut ride = riding();
            for k in 0..15_000 {
                let own = 1e-4 * swings(k, 3.1);
                // It comes 8 ms later.
                let pa = 4e-4 * swings(k.saturating_sub(6), 3.1) + music * swings(k, 2.0);
                let taken = pa * 10f32.powf(answer_db / 10.0);
                ride.hear(&[taken; BINS], &[pa; BINS], Some(&[own; BINS]));
            }
            ride.down_db()
        };
        let desk = 10.0 * 4f32.log10();
        // None, as loud as the voice, and 6 dB louder.
        for music in [0.0, 4e-4, 16e-4] {
            let less = run(LIMIT_DB - desk - 2.0, music);
            assert!(less > -0.5, "music {music}: {less} dB");
        }
        for music in [0.0, 4e-4] {
            let down = run(LIMIT_DB - desk + 4.0, music);
            assert!((-6.0..-2.5).contains(&down), "music {music}: {down} dB");
        }
        // Where the band drowns the voice at the microphone, nothing is known.
        assert_eq!(run(LIMIT_DB - desk + 4.0, 16e-4), 0.0);
    }

    /// The desk makes the voice 6 dB louder and needs a while for it. At the beginning of a word only the own output is
    /// loud already, and that is no quiet desk.
    #[test]
    fn a_sound_of_the_pa_that_comes_later_is_no_quieter_one() {
        let desk = 10.0 * 4f32.log10();
        for late in [0, 1, 6, 20] {
            for pause in [1, 6] {
                let mut ride = riding();
                let every = (2 + pause) * STEPS as usize;
                let own = |k: Option<usize>| match k {
                    Some(k) if k % every < 2 * STEPS as usize => 1e-4 * swings(k, 3.1),
                    _ => 0.0,
                };
                let mut down = Vec::new();
                for k in 0..60 * STEPS as usize {
                    let pa = 4.0 * own(k.checked_sub(late));
                    let taken = pa * 10f32.powf((LIMIT_DB - desk + 5.0) / 10.0);
                    ride.hear(&[taken; BINS], &[pa; BINS], Some(&[own(Some(k)); BINS]));
                    // While a word is said, from 10 s on.
                    if k > 10 * STEPS as usize && k % every == 2 * STEPS as usize - 1 {
                        down.push(ride.down_db());
                    }
                }
                let least = down.iter().copied().fold(-MOST_DB, f32::max);
                assert!(
                    least < -3.5 && down.iter().all(|d| *d > -6.0),
                    "{late} steps late, pauses of {pause} s: {down:?}"
                );
            }
        }
    }

    /// The band plays before the first word and between the songs, and a rest of it goes out here too. The first word
    /// afterwards must not be quieter for that.
    #[test]
    fn the_band_alone_turns_nothing_down() {
        for rest in [0.0, 0.05] {
            let mut ride = riding();
            let mut least = 0.0f32;
            // The hall answers 10 dB below the PA, and that is 4 dB below the own output.
            for k in 0..120 * STEPS as usize {
                let speaks = (30_000..45_000).contains(&k) || k > 80_000;
                let voice = if speaks { 1e-4 * swings(k, 3.1) } else { 0.0 };
                let music = 4e-4 * swings(k, 2.0);
                let back = 0.1 * music;
                let pa = 4.0 * voice + music;
                let own = voice + rest * back;
                ride.hear(&[0.1 * pa; BINS], &[pa; BINS], Some(&[own; BINS]));
                least = least.min(ride.down_db());
            }
            assert!(least > -1.0, "a rest of {rest}: {least} dB");
        }
    }
}
