//! Finds the way from the PA to the microphone slowly, from the last seconds of the whole microphone, beside the live
//! sound. The canceller learns from what the network took away, 5 ms at a time, and a part of the voice is always in
//! that. Here every small piece of time and frequency counts the less the louder the voice is in it, and between the
//! tones of a voice there is room in which the return stands alone.
//!
//! A held note can be foretold from its own beginning, by a way through a hall that does not exist. So the network has a
//! say twice: a part of what it kept is taken out before the search, and what the search expects counts only where the
//! network takes a good part of it for a return as well.
//!
//! It is a weighted least squares problem with as many unknowns as the way has samples. It is never written down: a
//! few steps of conjugate gradients, each with four Fourier transforms, go on from the solution before. Low tones
//! change slowly and need more time to be told from a voice, so they have a search of their own at a low rate.
//!
//! This is far too much work for the audio thread. [`Search`] does it wherever somebody calls [`Search::work`]; the
//! canceller has the other end, [`Found`]. Between them there is no lock, and neither ever waits for the other.

use crate::canceller::{Fourier, PARTS, STEPS, dot, push};
use crate::fading::{DELAYS, Listener, PLACES, STRAIGHT, by_place};
use realfft::num_complex::Complex32;
use std::sync::{
    Arc,
    atomic::{
        AtomicU32, AtomicUsize,
        Ordering::{Acquire, Relaxed, Release},
        fence,
    },
};

/// Samples of the way at 48 kHz, 256 ms.
const TAPS: usize = 12_288;
/// Samples at 48 kHz between two solutions, 128 ms.
const EVERY: usize = 6_144;
/// So many of these fit into the ring. Whoever is farther behind starts again.
const RING: usize = 8;
/// The low search runs at this part of 48 kHz, and its result holds below `CROSS` hertz, in between over `SOFT`.
const LOW: usize = 16;
const CROSS: f32 = 1_200.0;
const SOFT: f32 = 200.0;
/// The other one runs at this part of 48 kHz. Nothing is searched for above `TOP`: no wave of so high a tone can be foretold
/// from a hand, and the work is half as much.
const HIGH: usize = 2;
const TOP: f32 = 11_000.0;
/// A hall fades: a sample of the way is expected to be quieter by this rate (1/s) the later it comes.
const FADES: f32 = 12.0;
/// How strongly that is expected, against all that was heard.
const EXPECTED: f64 = 1e-3;
/// The power of a PA that is as good as silent, -80 dBFS. It is held against a way as if so much were always sent: the
/// first samples of a PA that is just opened explain nothing of the voice before them, however loud a way is made.
const SILENT_PA: f64 = 1e-8;
/// A way before that leaves so many times the power that was heard is none. The next one begins from nothing.
const ABSURD: f64 = 10.0;
/// This part of what the network kept is taken out of the microphone first. All of it would be right if the network
/// never kept a return; with real speech in our hall a half is already worse than a quarter.
const VOICE: f32 = 0.25;
/// Where the voice is quieter than usual by more than this (-30 dB), a piece counts no more for it. Without an end to
/// that, the few steps of a search get nowhere.
const QUIET: f32 = 1e-3;
/// How much of the way to a new solution is gone at each look of the canceller, every 5.3 ms.
const GLIDE: f32 = 0.1;
/// Which way explains the microphone better is remembered from look to look with this share, about 1 s.
const HOLD: f32 = 0.995;
/// And judged over so many neighbours to each side together.
const WIDE: usize = 6;
/// The network has to take the first part of what the slow way expects before it is used at all, and the second one
/// before it is used fully.
const AGREES: [f32; 2] = [0.1, 0.5];
/// The same for the table of how the hall fades, which nothing else holds back.
const HALL_THERE: [f32; 2] = [0.25, 0.45];
/// Less is enough when the canceller hears what the PA plays. In front of a loudspeaker a network takes little of a return
/// that is quiet, for it comes soon and sounds like the voice. Against the own output as much is also taken of our own
/// recordings, which know no PA.
const HALL_HEARD: [f32; 2] = [0.08, 0.25];
/// Without the PA's sound the room around whoever speaks looks like a hall as well. In our own recordings it answers 16 to
/// 22 dB below the voice between 750 and 1125 Hz, a PA that comes near to ringing 14 dB below it and louder. Below the
/// first number nothing of it is believed, from the second one on all.
const ROOM_DB: [f32; 2] = [-19.0, -16.0];
/// The places of the table that make these frequencies.
const ROOM_AT: std::ops::Range<usize> = 2..4;
/// What it said last falls with this share after each search in which nobody is heard, about 1 s: the end of a held note may
/// be wrong.
const FALLS: f32 = 0.9;
/// Once that was so for 4 s there is a hall, and it stays there: of the trust in it, half is left after two minutes in
/// which nothing confirms it. How much each search adds, and how much of it remains until the next.
const CONFIRMS: f32 = 0.032;
const REMAINS: f32 = 0.9993;
/// Between these frequencies of a look, 0.4 to 1.1 kHz, the network says whether there is a hall to fade at all.
pub(crate) const TRUSTED: std::ops::RangeInclusive<usize> = 4..=12;
/// But only while the microphone hears so many times (10 dB) more there than when it was quietest lately. The noise of
/// a room can be foretold from its own beginning, and a network takes some of every noise.
const SOUNDS: f32 = 10.0;
/// And never when it is quieter there than -70 dBFS: steps and doors in a quiet room stand out of it as well.
const NOBODY: f32 = 1e-7;
/// Lately are the last one or two times so many looks, 2 to 4 s, in which every speaker is quiet for a moment.
const LATELY: usize = 375;
/// How loud it is now follows with this share, about 50 ms.
const LEVEL: f32 = 0.1;
/// A song of the PA says so as well. The own output comes out of the PA within so many samples at the low rate, 40 ms;
/// what is remembered of both counts with this share after each search, about 2 s; and it is a song when more than the
/// first part of the PA's sound is not the own output, surely from the second part on.
const LATER: usize = 120;
const LASTS: f32 = 0.94;
const NOT_OWN: [f32; 2] = [0.4, 0.6];
/// And how much of the microphone has to follow the way that was found before, the least and enough.
const FOLLOWS: [f32; 2] = [0.1, 0.2];
/// Below this (Hz) the slow way is not used, from 200 Hz above it on fully.
const FROM: f32 = 150.0;

/// What the two ends share.
struct Link {
    /// Microphone, PA and what the network kept in turn, a ring, and how many samples of each were written since the
    /// beginning. A microphone that is switched off is no number.
    sound: Vec<AtomicU32>,
    written: AtomicUsize,
    /// Two places for a result. `made` says which piece of sound the newest one was made after, times two, plus the
    /// place where it is.
    ways: [Vec<AtomicU32>; 2],
    /// And two for how the hall fades, made together with the way.
    fades: [Vec<AtomicU32>; 2],
    /// And how surely the microphone hears a song of the PA by that way, 0 to 1.
    songs: [AtomicU32; 2],
    made: AtomicUsize,
    /// So many samples at the beginning of the way stay empty.
    empty: AtomicUsize,
    /// The first piece of sound that counts. What was before it belongs to another hall.
    begins: AtomicUsize,
}

fn silence(n: usize) -> Vec<AtomicU32> {
    (0..n).map(|_| AtomicU32::new(0)).collect()
}

/// The two ends of a new link, for steps of `hop` samples: 64 at 48 kHz, 128 at 96.
pub(crate) fn pair(hop: usize) -> (Found, Search) {
    let (times, block) = (hop / 64, STEPS * hop);
    let numbers = 2 * PARTS * (block + 1);
    let link = Arc::new(Link {
        sound: silence(3 * RING * EVERY * times),
        written: AtomicUsize::new(0),
        ways: [silence(numbers), silence(numbers)],
        fades: [silence(DELAYS * PLACES), silence(DELAYS * PLACES)],
        songs: [AtomicU32::new(0), AtomicU32::new(0)],
        made: AtomicUsize::new(0),
        empty: AtomicUsize::new(0),
        begins: AtomicUsize::new(0),
    });
    (Found::new(link.clone(), hop), Search::new(link, hop))
}

/// How far to believe in a return of which the network took so much, 0 to 1.
fn agrees(taken: f32, expected: f32, [least, enough]: [f32; 2]) -> f32 {
    ((taken / (expected + 1e-3) - least) / (enough - least)).clamp(0.0, 1.0)
}

/// Whether a hall that fades like this answers louder than the room around a voice does, 0 to 1.
fn louder_than_a_room(fades: &[f32]) -> f32 {
    let places = fades
        .as_chunks::<PLACES>()
        .0
        .iter()
        .flat_map(|at| &at[ROOM_AT]);
    let db = 10.0 * (places.sum::<f32>() / ROOM_AT.len() as f32 + 1e-9).log10();
    let [least, enough] = ROOM_DB;
    ((db - least) / (enough - least)).clamp(0.0, 1.0)
}

/// Of the microphone, of what the network took, and of what the quick and the slow way expect.
pub(crate) type Spectra = [Vec<Complex32>; 4];

/// Whether the network takes for a return what the slow way expects, between the frequencies in [`TRUSTED`] and while
/// somebody is heard.
struct Evidence {
    agreed: f32,
    expected: f32,
    /// How loud the microphone is, and how quiet it was in the looks before the last ones and in the last ones.
    level: f32,
    quietest: [f32; 2],
    looks: usize,
    /// Whether anything counted since the last answer, and that answer.
    new: bool,
    now: f32,
}

impl Evidence {
    const NONE: Self = Self {
        agreed: 0.0,
        expected: 0.0,
        level: 0.0,
        quietest: [f32::INFINITY; 2],
        looks: 0,
        new: false,
        now: 0.0,
    };

    /// One look: the mean power of the microphone, how much of what is expected the network took, and all of that.
    fn look(&mut self, mic: f32, agreed: f32, expected: f32) {
        if mic <= 0.0 {
            // It is off.
            return;
        }
        let share = if self.level > 0.0 { LEVEL } else { 1.0 };
        self.level += share * (mic - self.level);
        self.looks += 1;
        if self.looks == LATELY {
            self.looks = 0;
            self.quietest = [self.quietest[1], f32::INFINITY];
        }
        let [before, last] = &mut self.quietest;
        *last = last.min(self.level);
        if self.level > (SOUNDS * before.min(*last)).max(NOBODY) {
            self.agreed = HOLD * self.agreed + agreed;
            self.expected = HOLD * self.expected + expected;
            self.new = true;
        }
    }

    /// How far that speaks for a hall, 0 to 1, and how far it was confirmed since the last time.
    fn answer(&mut self, from_pa: bool) -> [f32; 2] {
        if std::mem::take(&mut self.new) {
            let there = if from_pa { HALL_HEARD } else { HALL_THERE };
            self.now = agrees(self.agreed, self.expected, there);
            [self.now; 2]
        } else {
            self.now *= FALLS;
            [self.now, 0.0]
        }
    }
}

/// The canceller's end: takes the sound, gives the way, and knows how far to trust it.
pub(crate) struct Found {
    link: Arc<Link>,
    /// Samples between two solutions, and how many were handed over since the beginning.
    every: usize,
    pushed: usize,
    /// Samples since the microphone was switched off. Longer than the way nothing of that is handed over: it would
    /// push out what was learned.
    off: usize,
    /// The piece of sound after which the way in use was made.
    taken: usize,
    /// Whether there is a way at all.
    pub(crate) known: bool,
    /// Spectra of the way's parts: the newest, and the one on its way there.
    goal: Vec<Complex32>,
    pub(crate) way: Vec<Complex32>,
    /// What the quick way leaves of the microphone, smoothed; how much of that the slow one would explain, how much
    /// they differ, and the share of the slow one that follows, at each frequency.
    rest: Vec<f32>,
    better: Vec<f32>,
    apart: Vec<f32>,
    /// How much of what the slow way expects the network took, against all of that.
    agreed: Vec<f32>,
    expected: Vec<f32>,
    pub(crate) share: Vec<f32>,
    /// Whether it is followed at any frequency.
    pub(crate) used: bool,
    /// How far it may be used at each frequency.
    most: Vec<f32>,
    /// How the hall fades, whether that is new, and how far it is believed, 0 to 1.
    fades: Vec<f32>,
    songs: f32,
    new: bool,
    evidence: Evidence,
    pub(crate) believed: f32,
    /// What of that remains when nothing confirms it any more.
    confirmed: f32,
}

impl Found {
    fn new(link: Arc<Link>, hop: usize) -> Self {
        let bins = STEPS * hop + 1;
        let most = |k: usize| {
            let hz = 24_000.0 / 64.0 * (k as f32 / STEPS as f32);
            ((hz - FROM) / 200.0).clamp(0.0, 1.0) * ((TOP - hz) / 500.0).clamp(0.0, 1.0)
        };
        Self {
            link,
            every: EVERY * hop / 64,
            pushed: 0,
            off: 0,
            taken: 0,
            known: false,
            goal: vec![Complex32::default(); PARTS * bins],
            way: vec![Complex32::default(); PARTS * bins],
            rest: vec![0.0; bins],
            better: vec![0.0; bins],
            apart: vec![0.0; bins],
            agreed: vec![0.0; bins],
            expected: vec![0.0; bins],
            share: vec![0.0; bins],
            used: false,
            most: (0..bins).map(most).collect(),
            fades: vec![0.0; DELAYS * PLACES],
            songs: 0.0,
            new: false,
            evidence: Evidence::NONE,
            believed: 0.0,
            confirmed: 0.0,
        }
    }

    /// One step of what the microphone heard, with what the network kept of it, or nothing when it is switched off.
    /// `sent` ends with the newest that can have been heard in it.
    pub(crate) fn hear(&mut self, heard: Option<[&[f32]; 2]>, sent: &[f32], hop: usize) {
        let way = TAPS * self.every / EVERY;
        let (before, sent) = sent.split_at(sent.len() - hop);
        if let Some([mic, kept]) = heard {
            if self.off > way {
                // What was sent meanwhile is still on its way. Step by step: a reader trusts that no more than one is
                // written at a time.
                for sent in before[before.len() - way..].chunks_exact(hop) {
                    self.write(None, sent);
                }
            }
            self.off = 0;
            self.write(Some([mic, kept]), sent);
        } else {
            self.off += hop;
            if self.off <= way {
                self.write(None, sent);
            }
        }
    }

    fn write(&mut self, heard: Option<[&[f32]; 2]>, sent: &[f32]) {
        let places = self.link.sound.len() / 3;
        // Whoever reads a sample of now also learns how much was written before it.
        fence(Release);
        for (k, s) in sent.iter().enumerate() {
            let [mic, kept] = heard.map_or([f32::NAN, 0.0], |[mic, kept]| [mic[k], kept[k]]);
            let at = 3 * ((self.pushed + k) % places);
            for (place, v) in self.link.sound[at..at + 3].iter().zip([mic, *s, kept]) {
                place.store(v.to_bits(), Relaxed);
            }
        }
        self.pushed += sent.len();
        // The one that is due was made after the piece before the last one. So a thread has a whole piece of time
        // for it, and whoever is quicker does not change the sound.
        if self.taken + 1 < self.pushed / self.every {
            self.take();
        }
        self.link.written.store(self.pushed, Release);
    }

    fn take(&mut self) {
        let made = self.link.made.load(Acquire);
        if made / 2 <= self.taken {
            return;
        }
        let numbers = self.link.ways[made % 2].as_chunks::<2>().0;
        for (g, n) in self.goal.iter_mut().zip(numbers) {
            let [re, im] = n.each_ref().map(|n| f32::from_bits(n.load(Relaxed)));
            *g = Complex32::new(re, im);
        }
        for (f, n) in self.fades.iter_mut().zip(&self.link.fades[made % 2]) {
            *f = f32::from_bits(n.load(Relaxed));
        }
        self.songs = f32::from_bits(self.link.songs[made % 2].load(Relaxed));
        // A place is written again only after the other one was made known. If that happened while this was read, it
        // may be two results in one, and the next one will do.
        fence(Acquire);
        if self.link.made.load(Relaxed) == made {
            (self.taken, self.known, self.new) = (made / 2, true, true);
        } else {
            self.goal.copy_from_slice(&self.way);
        }
    }

    /// How the hall fades by the newest search, once after each, and how far that is believed, 0 to 1. A held note
    /// without any return looks like a hall as well, so it counts only as far as the network takes what the slow way
    /// expects for a return.
    ///
    /// Or a song of the PA was heard by that way, for that is no note of our own. Without this a network that does not
    /// know the hall yet, and so keeps the songs, would never be told of it. That can only be when the PA's sound is there,
    /// `from_pa`, and what goes out is what the network kept, not `moved`.
    ///
    /// Without the PA's sound the answer must be louder than that of a room in which somebody speaks, [`ROOM_DB`].
    ///
    /// Only while the microphone stands still, though. When somebody walks with it no wave fits any more, and the hall
    /// answers as loud as before. Then what was confirmed stays, and a table that is too loud mends itself.
    pub(crate) fn fades(&mut self, from_pa: bool, moved: bool) -> Option<(&[f32], f32)> {
        if !std::mem::take(&mut self.new) {
            return None;
        }
        let songs = if from_pa && !moved { self.songs } else { 0.0 };
        let loud = if from_pa {
            1.0
        } else {
            louder_than_a_room(&self.fades)
        };
        let answer = self.evidence.answer(from_pa);
        let [now, confirmed] = answer.map(|e| (loud * e).max(songs));
        self.confirmed = (REMAINS * self.confirmed + CONFIRMS * confirmed).min(1.0);
        self.believed = now.max(self.confirmed);
        Some((&self.fades, self.believed))
    }

    pub(crate) fn begin_at(&self, empty: usize) {
        self.link.empty.store(empty, Relaxed);
    }

    /// Which of the two ways to follow, by one look at all of them: the microphone and what the network took of it, and
    /// what the quick and the slow way expect there. `power` is that of the microphone as it is, between the
    /// frequencies in [`TRUSTED`]: what is left of a vowel when all that can be foretold is gone is hardly louder than
    /// the hiss of a room.
    pub(crate) fn judge(&mut self, spectra: &Spectra, power: f32) {
        let bins = self.share.len();
        let mut heard = [0.0; 2];
        for k in 0..bins {
            let [mic, taken, quick, slow] = spectra.each_ref().map(|s| s[k]);
            let (left, apart) = (mic - quick, slow - quick);
            let now = left.norm_sqr();
            self.rest[k] += 0.3 * (now - self.rest[k]);
            let loud = 1.0 / (self.rest[k] + now + 1e-9);
            for (sum, part) in [
                (&mut self.better[k], (left * apart.conj()).re),
                (&mut self.apart[k], apart.norm_sqr()),
                (&mut self.agreed[k], (taken * slow.conj()).re),
                (&mut self.expected[k], slow.norm_sqr()),
            ] {
                *sum = HOLD * *sum + part * loud;
            }
            if TRUSTED.contains(&k) {
                heard[0] += (taken * slow.conj()).re * loud;
                heard[1] += slow.norm_sqr() * loud;
            }
        }
        let [agreed, expected] = heard;
        self.evidence.look(power, agreed, expected);
        for k in 0..bins {
            let near = k.saturating_sub(WIDE)..=(k + WIDE).min(bins - 1);
            let sum = |of: &[f32]| of[near.clone()].iter().sum::<f32>();
            let better = sum(&self.better) / (sum(&self.apart) + 1.0);
            let may = agrees(sum(&self.agreed), sum(&self.expected), AGREES);
            self.share[k] = self.most[k] * may * better.clamp(0.0, 1.0);
        }
        self.used = self.share.iter().any(|s| *s > 0.0);
        if self.share.iter().any(|s| !s.is_finite()) {
            // It would stay in the sums, and maybe the way itself is broken.
            self.forget();
        }
    }

    #[cfg(test)]
    pub(crate) fn break_a_number(&mut self) {
        self.agreed[*TRUSTED.start()] = f32::NAN;
    }

    pub(crate) fn glide(&mut self) {
        for (w, g) in self.way.iter_mut().zip(&self.goal) {
            *w += (g - *w) * GLIDE;
        }
    }

    /// Another hall. What the search makes of sound from before is not taken any more, and a table that expects nothing
    /// is there to be handed on.
    pub(crate) fn forget(&mut self) {
        for all in [
            &mut self.rest,
            &mut self.better,
            &mut self.apart,
            &mut self.agreed,
            &mut self.expected,
            &mut self.share,
        ] {
            all.fill(0.0);
        }
        self.used = false;
        self.goal.fill(Complex32::default());
        self.way.fill(Complex32::default());
        self.fades.fill(0.0);
        self.songs = 0.0;
        (self.known, self.new) = (false, true);
        self.evidence = Evidence::NONE;
        (self.believed, self.confirmed) = (0.0, 0.0);
        self.taken = self.pushed / self.every + 1;
        self.link.begins.store(self.taken, Release);
    }
}

/// From a high rate to one that is `step` times lower.
struct Lower {
    step: usize,
    filter: Vec<f32>,
    past: Vec<f32>,
}

impl Lower {
    fn new(step: usize, length: usize) -> Self {
        let middle = (length / 2) as f32;
        let filter = (0..length).map(|n| {
            let t = std::f32::consts::PI * (n as f32 - middle) / step as f32 * 0.95;
            let wave = if t == 0.0 { 1.0 } else { t.sin() / t };
            let turn = std::f32::consts::TAU * (n as f32 + 0.5) / length as f32;
            wave * (0.5 - 0.5 * turn.cos())
        });
        let mut filter: Vec<f32> = filter.collect();
        let sum: f32 = filter.iter().sum();
        filter.iter_mut().for_each(|f| *f /= sum);
        Self {
            step,
            past: vec![0.0; length - 1],
            filter,
        }
    }

    /// Lets the tones around the middle of `TRUSTED` through, at the low rate, and leaves the rate as it is.
    fn trusted() -> Self {
        let mut band = Self::new(4, 81);
        band.step = 1;
        for (n, f) in band.filter.iter_mut().enumerate() {
            let turn = std::f32::consts::TAU * 750.0 * LOW as f32 / 48_000.0;
            *f *= 2.0 * (turn * (n as f32 - 40.0)).cos();
        }
        band
    }

    fn run(&mut self, sound: &[f32]) -> Vec<f32> {
        let before = self.past.len();
        self.past.extend_from_slice(sound);
        let out = (0..sound.len() / self.step)
            .map(|k| dot(&self.past[k * self.step..][..=before], &self.filter));
        let out = out.collect();
        self.past.drain(..sound.len());
        out
    }
}

/// Whether the microphone hears what the PA plays beside the own output.
struct Songs {
    /// Microphone, PA, own output.
    bands: [Lower; 3],
    /// The own output and what was before it, and the same of what the PA plays beside it.
    own: Vec<f32>,
    other: Vec<f32>,
    /// How the PA goes along with the own output of so many samples before.
    along: Vec<f32>,
    /// The power of the PA and of the own output, and how loud the PA usually is.
    sent: f32,
    kept: f32,
    usual: f32,
    /// The power of the microphone and of what is foretold of it, and how they go along with each other.
    heard: f32,
    foretold: f32,
    follows: f32,
}

impl Songs {
    fn new() -> Self {
        Self {
            bands: [(); 3].map(|()| Lower::trusted()),
            own: vec![0.0; LATER + EVERY / LOW],
            other: vec![0.0; (TAPS + EVERY) / LOW],
            along: vec![0.0; LATER],
            sent: 0.0,
            kept: 0.0,
            usual: 0.0,
            heard: 0.0,
            foretold: 0.0,
            follows: 0.0,
        }
    }

    /// The next piece at the low rate, and the way that was found before it. How surely the microphone hears by that
    /// way what the PA plays beside the own output, 0 to 1.
    fn hear(&mut self, [mic, sent, own]: &[Vec<f32>; 3], way: &[f32]) -> f32 {
        let [mics, pa, output] = &mut self.bands;
        let (mic, sent, own) = (mics.run(mic), pa.run(sent), output.run(own));
        push(&mut self.own, &own);
        let power = dot(&sent, &sent);
        // Loud pieces count no more than quiet ones.
        let loud = 1.0 / (self.usual + power + 1e-12);
        self.usual += 0.1 * (power - self.usual);
        let keep = |sum: &mut f32, new: f32| *sum = LASTS * *sum + loud * new;
        let before = |later: usize| LATER - later..LATER - later + sent.len();
        for (later, along) in self.along.iter_mut().enumerate() {
            keep(along, dot(&sent, &self.own[before(later)]));
        }
        keep(&mut self.sent, power);
        keep(&mut self.kept, dot(&own, &own));
        // The own output is taken out of the PA first. A held note foretells itself, also beside a song.
        let (later, along) = (self.along.iter().enumerate())
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .expect("there are some");
        let gain = along / (self.kept + 1e-12);
        let own = &self.own[before(later)];
        let other: Vec<f32> = sent.iter().zip(own).map(|(s, o)| s - gain * o).collect();
        push(&mut self.other, &other);
        let foretold: Vec<f32> = (0..mic.len())
            .map(|n| {
                let past = &self.other[n + 1 + TAPS / LOW - way.len()..][..way.len()];
                past.iter().rev().zip(way).map(|(p, w)| p * w).sum()
            })
            .collect();
        keep(&mut self.heard, dot(&mic, &mic));
        keep(&mut self.foretold, dot(&foretold, &foretold));
        keep(&mut self.follows, dot(&mic, &foretold));
        let other = 1.0 - gain * along / (self.sent + 1e-12);
        let follows = self.follows / (self.heard * self.foretold + 1e-12).sqrt();
        let [other, follows] = [(other, NOT_OWN), (follows, FOLLOWS)]
            .map(|(is, [least, enough])| ((is - least) / (enough - least)).clamp(0.0, 1.0));
        other * follows
    }
}

/// The end that does the work.
pub struct Search {
    link: Arc<Link>,
    times: usize,
    /// The next piece of sound, and the first one that counts.
    piece: usize,
    begins: usize,
    /// From 96 kHz to 48, and from there to the rates of the two searches, each of the three sounds.
    half: Option<[Lower; 3]>,
    to_high: [Lower; 3],
    to_low: [Lower; 3],
    high: Solver,
    low: Solver,
    songs: Songs,
    listener: Listener,
    /// The whole way at 48 kHz and at the rate of the sound, and a part of it.
    whole: Fourier,
    full: Fourier,
    part: Fourier,
    spectra: [Vec<Complex32>; 2],
}

impl Search {
    fn new(link: Arc<Link>, hop: usize) -> Self {
        let times = hop / 64;
        // Longer than the way, so that nothing comes round from its end to its beginning.
        let size = 2 * TAPS.next_power_of_two();
        let whole = Fourier::new(size);
        let spectra = [whole.spectrum.clone(), whole.spectrum.clone()];
        Self {
            link,
            times,
            piece: 0,
            begins: 0,
            half: (times > 1).then(|| [(); 3].map(|()| Lower::new(times, 80 * times + 1))),
            to_high: [(); 3].map(|()| Lower::new(HIGH, 80 * HIGH + 1)),
            to_low: [(); 3].map(|()| Lower::new(LOW, 20 * LOW + 1)),
            // High tones change with every movement: 4 s, and from 1 kHz on the shorter the higher they are.
            high: Solver::new(
                48_000.0 / HIGH as f32,
                TAPS / HIGH,
                2_048 / HIGH,
                461,
                4,
                |hz| 4.0 * (1_000.0 / hz).min(1.0),
            ),
            low: Solver::new(48_000.0 / LOW as f32, TAPS / LOW, 256, 745, 6, |_| 30.0),
            songs: Songs::new(),
            listener: Listener::new(),
            whole,
            full: Fourier::new(size * times),
            part: Fourier::new(2 * STEPS * hop),
            spectra,
        }
    }

    /// Makes a new way, once every 128 ms of sound. False when there is nothing to do yet.
    pub fn work(&mut self) -> bool {
        let every = EVERY * self.times;
        let begins = self.link.begins.load(Acquire);
        if begins != self.begins {
            self.begins = begins;
            self.start_at(begins);
        }
        let there = self.link.written.load(Acquire) / every;
        if there <= self.piece {
            return false;
        }
        if there - self.piece >= RING {
            // It is written over already.
            self.start_at(there - 1);
        }
        let places = self.link.sound.len() / 3;
        let mut sound = [0, 1, 2].map(|side| -> Vec<f32> {
            let one = |k: usize| {
                self.link.sound[3 * ((self.piece * every + k) % places) + side].load(Relaxed)
            };
            (0..every).map(|k| f32::from_bits(one(k))).collect()
        });
        fence(Acquire);
        self.piece += 1;
        if self.link.written.load(Relaxed) / every - self.piece >= RING - 1 {
            // It was written over while it was read.
            self.start_at(self.piece);
            return true;
        }
        // A microphone that is off says nothing about the hall, but what was sent meanwhile is still heard after.
        let on = !sound[0].iter().any(|m| m.is_nan());
        for m in sound[0].iter_mut().filter(|m| m.is_nan()) {
            *m = 0.0;
        }
        if let Some(half) = &mut self.half {
            for (s, half) in sound.iter_mut().zip(half) {
                *s = half.run(s);
            }
        }
        let empty = self.link.empty.load(Relaxed);
        let high = [0, 1, 2].map(|k| self.to_high[k].run(&sound[k]));
        self.high.hear(on, &high);
        self.high.solve((empty / self.times).div_ceil(HIGH));
        let low = [0, 1, 2].map(|k| self.to_low[k].run(&sound[k]));
        // A microphone that is off follows nothing.
        let songs = if on {
            self.songs.hear(&low, &self.low.way)
        } else {
            0.0
        };
        self.low.hear(on, &low);
        self.low.solve((empty / self.times).div_ceil(LOW));
        self.join();
        self.listener.hear(on, &sound[0], &sound[1]);
        self.hand_over(empty, songs);
        true
    }

    /// Knows nothing any more: what is left of a hole in the sound would be taken for a hall.
    fn start_at(&mut self, piece: usize) {
        self.high.forget();
        self.low.forget();
        self.songs = Songs::new();
        self.listener.forget();
        self.piece = piece;
    }

    /// The whole way at the rate of the sound, in `full.time`: below the crossing from the low search, above it from
    /// the other.
    fn join(&mut self) {
        for (solver, (step, out)) in [&self.high, &self.low]
            .into_iter()
            .zip([HIGH, LOW].into_iter().zip(&mut self.spectra))
        {
            self.whole.time.fill(0.0);
            for (k, w) in solver.way.iter().enumerate() {
                self.whole.time[k * step] = *w;
            }
            self.whole.there(out);
        }
        let size = self.whole.time.len() as f32;
        let scale = 1.0 / self.full.time.len() as f32;
        self.full.spectrum.fill(Complex32::default());
        let [high, low] = &self.spectra;
        for (k, (out, (h, l))) in self
            .full
            .spectrum
            .iter_mut()
            .zip(high.iter().zip(low))
            .enumerate()
        {
            let hz = k as f32 * 48_000.0 / size;
            let above = ((hz - CROSS) / SOFT + 0.5).clamp(0.0, 1.0);
            let top = ((TOP + 1_000.0 - hz) / 500.0).clamp(0.0, 1.0);
            *out = (h * above + l * (1.0 - above)) * (top * scale);
        }
        self.full.back();
    }

    /// Cuts the way into the canceller's parts and puts their spectra where it finds them.
    fn hand_over(&mut self, empty: usize, songs: f32) {
        let way = &mut self.full.time[..TAPS * self.times];
        way[..empty.min(TAPS * self.times)].fill(0.0);
        let block = self.part.time.len() / 2;
        let place = 1 - self.link.made.load(Relaxed) % 2;
        fence(Release);
        let out = self.link.ways[place].chunks_exact(2 * (block + 1));
        for (taps, out) in way.chunks_exact(block).zip(out) {
            self.part.time[..block].copy_from_slice(taps);
            self.part.time[block..].fill(0.0);
            let spectrum = &mut self.spectra[0][..=block];
            self.part.there(spectrum);
            for (o, s) in out.as_chunks::<2>().0.iter().zip(spectrum) {
                o[0].store(s.re.to_bits(), Relaxed);
                o[1].store(s.im.to_bits(), Relaxed);
            }
        }
        let straight = self.straight();
        self.listener.learn(straight);
        for (o, f) in self.link.fades[place].iter().zip(self.listener.table()) {
            o.store(f.to_bits(), Relaxed);
        }
        self.link.songs[place].store(songs.to_bits(), Relaxed);
        self.link.made.store(2 * self.piece + place, Release);
    }

    /// The power of the beginning of the way at each delay and place of a table of [`Listener`].
    fn straight(&mut self) -> [[f32; PLACES]; STRAIGHT] {
        let block = self.part.time.len() / 2;
        std::array::from_fn(|delay| {
            // The way begins one step late, and a block of the table is on average two steps older than its end says.
            let end = delay * block + block * 6 / 4;
            let from = if delay == 0 { 0 } else { end - block };
            self.part.time.fill(0.0);
            self.part.time[..end - from].copy_from_slice(&self.full.time[from..end]);
            let spectrum = &mut self.spectra[0][..=block];
            self.part.there(spectrum);
            let power: Vec<f32> = spectrum[..=256].iter().map(|s| s.norm_sqr()).collect();
            by_place(&power, 4)
        })
    }
}

/// The way that explains what the microphone heard lately with the least that is left over, weighted.
struct Solver {
    /// The way, and the end of the search before.
    way: Vec<f32>,
    /// What was sent, as long as the way more, what the microphone heard, and what the network kept of that. The
    /// newest is last.
    sent: Vec<f32>,
    heard: Vec<f32>,
    kept: Vec<f32>,
    /// For each `hop` of that whether the microphone was on, 1 or 0.
    on: Vec<f32>,
    rate: f32,
    steps: usize,
    /// Window and step of the pieces of time, half overlapping sine windows twice over.
    window: Vec<f32>,
    hop: usize,
    /// How much a piece of time and frequency counts by its age, and by that and the voice in it.
    ages: Vec<f32>,
    weights: Vec<f32>,
    tools: Tools,
}

/// Transforms, and what they need of the solver's sound.
struct Tools {
    big: Fourier,
    small: Fourier,
    /// Spectrum of what was sent, and one for the work.
    sent: Vec<Complex32>,
    spectrum: Vec<Complex32>,
    piece: Vec<Complex32>,
}

impl Solver {
    /// For `taps` samples at `rate`, from `pieces` windows of `n` samples. `keeps` says for how many seconds a
    /// frequency (Hz) is remembered.
    fn new(
        rate: f32,
        taps: usize,
        n: usize,
        pieces: usize,
        steps: usize,
        keeps: impl Fn(f32) -> f32,
    ) -> Self {
        let (hop, bins) = (n / 4, n / 2 + 1);
        let length = (pieces + 3) * hop;
        let big = Fourier::new((length + 2 * taps).next_power_of_two());
        let small = Fourier::new(n);
        let keeps: Vec<f32> = (0..bins)
            .map(|b| keeps((b as f32 * rate / n as f32).max(200.0)).max(0.15))
            .collect();
        let age = |piece: usize| ((pieces - 1 - piece) * hop) as f32 / rate;
        Self {
            way: vec![0.0; taps],
            sent: vec![0.0; taps + length],
            heard: vec![0.0; length],
            kept: vec![0.0; length],
            on: vec![0.0; length / hop],
            rate,
            steps,
            window: (0..n)
                .map(|k| (std::f32::consts::PI * k as f32 / n as f32).sin())
                .collect(),
            hop,
            ages: (0..pieces)
                .flat_map(|p| keeps.iter().map(move |k| (-age(p) / k).exp()))
                .collect(),
            weights: vec![0.0; pieces * bins],
            tools: Tools {
                sent: big.spectrum.clone(),
                spectrum: big.spectrum.clone(),
                piece: small.spectrum.clone(),
                big,
                small,
            },
        }
    }

    fn forget(&mut self) {
        for all in [
            &mut self.way,
            &mut self.sent,
            &mut self.heard,
            &mut self.kept,
            &mut self.on,
        ] {
            all.fill(0.0);
        }
    }

    /// Microphone, PA and what the network kept.
    fn hear(&mut self, on: bool, [mic, sent, kept]: &[Vec<f32>; 3]) {
        push(&mut self.heard, mic);
        push(&mut self.sent, sent);
        push(&mut self.kept, kept);
        let newest = mic.len() / self.hop;
        self.on.copy_within(newest.., 0);
        let old = self.on.len() - newest;
        self.on[old..].fill(f32::from(on));
    }

    /// `out` is what arrives of what was sent, by this `way`.
    fn arrives(&mut self, way: &[f32], out: &mut [f32]) {
        let t = &mut self.tools;
        t.big.time[..way.len()].copy_from_slice(way);
        t.big.time[way.len()..].fill(0.0);
        t.big.there(&mut t.spectrum);
        for ((o, w), s) in t.big.spectrum.iter_mut().zip(&t.spectrum).zip(&t.sent) {
            *o = w * s;
        }
        t.big.back();
        let scale = 1.0 / t.big.time.len() as f32;
        for (o, v) in out.iter_mut().zip(&t.big.time[way.len()..]) {
            *o = v * scale;
        }
    }

    /// The other way round: how much each sample of a way would explain of `sound`.
    fn explains(&mut self, sound: &[f32], out: &mut [f32]) {
        let (t, taps) = (&mut self.tools, out.len());
        t.big.time.fill(0.0);
        t.big.time[taps..taps + sound.len()].copy_from_slice(sound);
        t.big.there(&mut t.spectrum);
        for ((o, w), s) in t.big.spectrum.iter_mut().zip(&t.spectrum).zip(&t.sent) {
            *o = w * s.conj();
        }
        t.big.back();
        let scale = 1.0 / t.big.time.len() as f32;
        for (o, v) in out.iter_mut().zip(&t.big.time) {
            *o = v * scale;
        }
    }

    /// The spectrum of piece `p` of `sound`, in `tools.piece`.
    fn piece_of(&mut self, sound: &[f32], p: usize) {
        let t = &mut self.tools;
        for ((o, s), w) in (t.small.time.iter_mut())
            .zip(&sound[p * self.hop..])
            .zip(&self.window)
        {
            *o = s * w;
        }
        t.small.there(&mut t.piece);
    }

    /// `out` is `sound` with each of its pieces as loud as it counts.
    fn weigh(&mut self, sound: &[f32], out: &mut [f32]) {
        let (n, bins) = (self.window.len(), self.window.len() / 2 + 1);
        out.fill(0.0);
        // Four windows overlap, and their squares add up to two.
        let scale = 0.5 / n as f32;
        for p in 0..self.weights.len() / bins {
            self.piece_of(sound, p);
            let t = &mut self.tools;
            for ((o, s), w) in (t.small.spectrum.iter_mut())
                .zip(&t.piece)
                .zip(&self.weights[p * bins..])
            {
                *o = s * w;
            }
            t.small.back();
            for ((o, v), w) in out[p * self.hop..]
                .iter_mut()
                .zip(&t.small.time)
                .zip(&self.window)
            {
                *o += v * w * scale;
            }
        }
    }

    /// How much each piece of time and frequency counts: the less the louder it is what the way before leaves there,
    /// which is the voice, and the less the older it is.
    fn find_weights(&mut self, left: &[f32]) {
        let bins = self.window.len() / 2 + 1;
        let pieces = self.weights.len() / bins;
        let mut loud = vec![0.0f32; self.weights.len()];
        for (p, out) in loud.chunks_exact_mut(bins).enumerate() {
            self.piece_of(left, p);
            let at = |k: usize| self.tools.piece[k].norm_sqr();
            for (k, o) in out.iter_mut().enumerate() {
                let (below, above) = (k.saturating_sub(1), (k + 1).min(bins - 1));
                *o = (at(below) + 2.0 * at(k) + at(above)) / 4.0;
            }
        }
        // A window goes over four steps, and the microphone has to be on in all of them.
        let on = |p: usize| {
            self.on[p..p + 4]
                .iter()
                .fold(1.0f32, |all, on| all.min(*on))
        };
        // How loud it usually is at each frequency.
        let (mut usual, mut all) = (vec![0.0f32; bins], vec![1e-20f32; bins]);
        for p in 0..pieces {
            for k in 0..bins {
                let counts = on(p) * self.ages[p * bins + k];
                usual[k] += counts * loud[p * bins + k];
                all[k] += counts;
            }
        }
        // -90 dB against a full window: silence does not count without end either.
        let least: Vec<f32> = (usual.iter().zip(&all))
            .map(|(u, a)| QUIET * u / a + 1e-9 * self.window.len() as f32)
            .collect();
        for p in 0..pieces {
            let near = [p.saturating_sub(1), p, (p + 1).min(pieces - 1)];
            let on = on(p);
            for k in 0..bins {
                let mean = near.iter().map(|p| loud[p * bins + k]).sum::<f32>() / 3.0;
                self.weights[p * bins + k] = on * self.ages[p * bins + k] / (mean + least[k]);
            }
        }
    }

    /// Goes on from the way before. Its first `empty` samples stay empty.
    fn solve(&mut self, empty: usize) {
        let taps = self.way.len();
        let t = &mut self.tools;
        t.big.time[..self.sent.len()].copy_from_slice(&self.sent);
        t.big.time[self.sent.len()..].fill(0.0);
        t.big.there(&mut t.sent);

        let mut way = std::mem::take(&mut self.way);
        way[..empty.min(taps)].fill(0.0);
        let heard = std::mem::take(&mut self.heard);
        let (mut one, mut other) = (vec![0.0; heard.len()], vec![0.0; heard.len()]);
        self.arrives(&way, &mut one);
        for (o, h) in one.iter_mut().zip(&heard) {
            *o = h - *o;
        }
        // While the microphone was off, what arrives is left as a whole, by the right way too.
        let power = |sound: &[f32]| -> f64 {
            (sound.chunks_exact(self.hop).zip(&self.on))
                .filter(|(_, on)| **on > 0.0)
                .map(|(s, _)| exactly(s, s))
                .sum()
        };
        // No number is not below it either.
        let bearable = power(&one) <= ABSURD * power(&heard);
        if !bearable {
            way.fill(0.0);
            one.copy_from_slice(&heard);
        }
        self.find_weights(&one);
        // From here on the voice is not to be explained any more, as far as the network knows it.
        for (o, v) in one.iter_mut().zip(&self.kept) {
            *o -= VOICE * v;
        }
        // What each sample of the way is expected to be at most, by its age, and how much that counts.
        let may: Vec<f32> = (0..taps)
            .map(|k| {
                let age = k as f32 / self.rate;
                if k < empty {
                    0.0
                } else {
                    (-2.0 * FADES * age).exp()
                }
            })
            .collect();
        let sent = self.sent[taps..].to_vec();
        self.weigh(&sent, &mut other);
        // Four windows overlap, their squares add up to two, and half of the frequencies stand for all.
        let silent = SILENT_PA * self.weights.iter().map(|w| f64::from(*w)).sum::<f64>() / 2.0;
        let counts = (EXPECTED * (exactly(&other, &sent) + silent)) as f32;

        // Conjugate gradients on (what was sent, weighted, against itself + what is expected) * way = what was sent
        // against what was heard. The gradient at the way before is what it leaves, minus what is expected.
        self.weigh(&one, &mut other);
        let mut left = vec![0.0; taps];
        self.explains(&other, &mut left);
        for ((l, w), m) in left.iter_mut().zip(&way).zip(&may) {
            *l -= if *m > 0.0 { counts * w / m } else { 0.0 };
        }
        let toward =
            |left: &[f32]| -> Vec<f32> { left.iter().zip(&may).map(|(l, m)| l * m).collect() };
        let mut next = toward(&left);
        let mut size = exactly(&left, &next);
        let mut turn = vec![0.0; taps];
        let before = way.clone();
        for _ in 0..self.steps {
            self.arrives(&next, &mut one);
            self.weigh(&one, &mut other);
            self.explains(&other, &mut turn);
            for ((t, n), m) in turn.iter_mut().zip(&next).zip(&may) {
                *t += if *m > 0.0 { counts * n / m } else { 0.0 };
            }
            let far = (size / exactly(&next, &turn)) as f32;
            if !far.is_finite() {
                // Nothing was sent, or it is as good as it gets.
                break;
            }
            for ((w, l), (n, t)) in way.iter_mut().zip(&mut left).zip(next.iter().zip(&turn)) {
                *w += far * n;
                *l -= far * t;
            }
            let goal = toward(&left);
            let now = exactly(&left, &goal);
            let again = (now / size) as f32;
            for (n, g) in next.iter_mut().zip(&goal) {
                *n = g + again * *n;
            }
            size = now;
        }
        let good = way.iter().all(|w| w.is_finite());
        (self.way, self.heard) = (if good { way } else { before }, heard);
    }
}

fn exactly(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(len: usize) -> Vec<f32> {
        let mut dice = 1u32;
        (0..len)
            .map(|_| {
                dice = dice.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                dice as f32 / u32::MAX as f32 - 0.5
            })
            .collect()
    }

    /// The way that was found, as the canceller gets it, at the rate of the sound.
    fn found(found: &Found, hop: usize) -> Vec<f32> {
        let block = STEPS * hop;
        let mut part = Fourier::new(2 * block);
        let mut way = Vec::new();
        for spectrum in found.goal.chunks_exact(block + 1) {
            part.spectrum.copy_from_slice(spectrum);
            part.back();
            way.extend(part.time[..block].iter().map(|v| v / (2 * block) as f32));
        }
        way
    }

    /// How much comes back at one moment of the way. A single sample holds all tones, and only those below the top are
    /// searched for, so it is found wider and lower.
    fn comes_back(way: &[f32], at: usize, hop: usize) -> f32 {
        way[at] * (24_000.0 * hop as f32 / 64.0) / (TOP + 750.0)
    }

    /// Stage sound that also goes to the PA is in the microphone sooner than any loudspeaker can be. It is not taken for
    /// a hall, and what comes later is found all the same.
    #[test]
    fn what_comes_before_any_loudspeaker_is_left_out() {
        for hop in [64, 128] {
            let at = [100, 900].map(|k| k * hop / 64);
            let sent = noise(5 * EVERY * hop / 64);
            let (mut canceller, mut search) = pair(hop);
            canceller.begin_at(at[1] / 2);
            let mut history = vec![0.0; TAPS * hop / 64 + 2 * hop];
            for k in 0..sent.len() / hop {
                let now = k * hop..(k + 1) * hop;
                let heard = |n: usize, at: usize| if n < at { 0.0 } else { 0.3 * sent[n - at] };
                let mic: Vec<f32> = (now.clone())
                    .map(|n| heard(n, at[0]) + heard(n, at[1]))
                    .collect();
                push(&mut history, &sent[now]);
                canceller.hear(Some([&mic, &vec![0.0; hop]]), &history, hop);
                search.work();
            }
            assert!(canceller.known);
            let way = found(&canceller, hop);
            assert!(way[..at[1] / 2].iter().all(|w| w.abs() < 1e-6));
            let loudest = (0..way.len()).max_by(|a, b| way[*a].abs().total_cmp(&way[*b].abs()));
            assert_eq!(loudest, Some(at[1]), "in steps of {hop}");
            let size = comes_back(&way, at[1], hop);
            assert!((size - 0.3).abs() < 0.1, "{size} in steps of {hop}");
        }
    }

    /// Every service begins like this: somebody speaks into the open microphone while the PA is still closed, and then
    /// it is opened, at any moment. The first few samples of it explain nothing of what was heard before, and a way that
    /// is made of them nevertheless is louder than anything, and nothing leads back from there.
    #[test]
    fn a_pa_that_is_opened_while_somebody_speaks_is_found() {
        let (hop, at) = (64, 900);
        let voice = noise(16 * EVERY);
        let pa: Vec<f32> = noise(voice.len() + 77)[77..].to_vec();
        for opened in [8 * EVERY - 6_000, 8 * EVERY - 700, 8 * EVERY - 40] {
            let (mut canceller, mut search) = pair(hop);
            canceller.begin_at(at / 2);
            let sent = |n: usize| {
                let open = n.saturating_sub(opened) as f32 / 480.0;
                0.1 * pa[n] * open.min(1.0)
            };
            let mut history = vec![0.0; TAPS + 2 * hop];
            for k in 0..voice.len() / hop {
                let now = k * hop..(k + 1) * hop;
                let heard = |n: usize| 0.3 * n.checked_sub(at).map_or(0.0, sent);
                let kept: Vec<f32> = now.clone().map(|n| 0.05 * voice[n]).collect();
                let mic: Vec<f32> = now.clone().zip(&kept).map(|(n, v)| v + heard(n)).collect();
                push(&mut history, &now.map(sent).collect::<Vec<f32>>());
                canceller.hear(Some([&mic, &kept]), &history, hop);
                search.work();
                let way = found(&canceller, hop);
                let loud = way.iter().map(|w| w * w).sum::<f32>();
                assert!(
                    loud < 100.0,
                    "a way of {loud:e} in step {k}, opened at {opened}"
                );
            }
            let size = comes_back(&found(&canceller, hop), at, hop);
            assert!((size - 0.3).abs() < 0.1, "{size}, opened at {opened}");
        }
    }

    /// The PA goes on while the microphone is off, for longer than the search looks back. What arrives then is no sign
    /// of a wrong way.
    #[test]
    fn the_way_stays_while_the_microphone_is_off() {
        let (taps, at) = (256, 40);
        let mut solver = Solver::new(3_000.0, taps, 256, 20, 6, |_| 30.0);
        let sent: Vec<f32> = noise(80 * 384).iter().map(|x| 0.1 * x).collect();
        let mut before = 0.0;
        for (k, piece) in sent.as_chunks::<384>().0.iter().enumerate() {
            let on = k < 40;
            let heard = |n: usize| 0.3 * n.checked_sub(at).map_or(0.0, |n| sent[n]);
            let mic = (k * 384..(k + 1) * 384).map(|n| if on { heard(n) } else { 0.0 });
            solver.hear(on, &[mic.collect(), piece.to_vec(), vec![0.0; 384]]);
            solver.solve(at / 2);
            if k == 39 {
                before = solver.way[at];
            }
        }
        assert!(before > 0.2, "{before}");
        assert!(solver.way[at] > 0.2, "{} of {before}", solver.way[at]);
    }

    /// Speech at -60 dBFS is what a PA has in the feed of our hall, and in a pause the little that is left counts a thousand
    /// times as much as a word. The way must not become quieter for that.
    #[test]
    fn a_quiet_pa_teaches_as_much_as_a_loud_one() {
        let (taps, at) = (256, 150);
        let words = |k: usize| k % 8 < 5;
        let learned = |level: f32| {
            let mut solver = Solver::new(3_000.0, taps, 256, 20, 6, |_| 30.0);
            let sent: Vec<f32> = (noise(80 * 384).iter().enumerate())
                .map(|(n, x)| if words(n / 384) { level * x } else { 0.0 })
                .collect();
            let voice = noise(81 * 384 + 77)[77..].to_vec();
            for k in 0..80 {
                let own = if words(k) { level } else { 1e-3 * level };
                let mic = (k * 384..(k + 1) * 384)
                    .map(|n| own * voice[n] + 0.1 * n.checked_sub(at).map_or(0.0, |n| sent[n]));
                let sent = sent[k * 384..(k + 1) * 384].to_vec();
                solver.hear(true, &[mic.collect(), sent, vec![0.0; 384]]);
                solver.solve(20);
            }
            solver.way[at]
        };
        let [loud, quiet] = [0.05, 1e-3].map(learned);
        println!("the way is {loud} from a loud PA and {quiet} from a quiet one");
        assert!(quiet > 0.9 * loud, "{loud} and {quiet}");
    }

    /// The end of a held note may look like a hall for a moment. When nobody is heard after it, that is not believed for
    /// minutes: only what was confirmed for some time remains.
    #[test]
    fn a_wrong_moment_before_a_pause_is_soon_forgotten() {
        let mut evidence = Evidence::NONE;
        (0..400).for_each(|_| evidence.look(1e-6, 0.0, 0.0));
        (0..24).for_each(|_| evidence.look(1e-2, 1.0, 1.0));
        assert!(evidence.answer(false)[0] > 0.9);
        let mut last = [1.0; 2];
        for _ in 0..2_000 / 128 {
            (0..24).for_each(|_| evidence.look(1e-6, 0.0, 0.0));
            last = evidence.answer(false);
        }
        assert!(
            last[0] < 0.4 && last[1] == 0.0,
            "after 2 s of silence {last:?}"
        );
    }

    /// Whoever was away for longer than the ring goes on with what is there, and does not put a hole into the hall.
    #[test]
    fn a_search_that_was_away_starts_again() {
        let (mut canceller, mut search) = pair(64);
        let sent = noise((RING + 3) * EVERY);
        let mut history = vec![0.0; TAPS + 128];
        for sent in sent.as_chunks::<64>().0 {
            push(&mut history, sent);
            canceller.hear(Some([sent, &[0.0; 64]]), &history, 64);
        }
        assert!(search.work());
        assert!(!search.work(), "only the newest is whole");
        assert_eq!(search.high.on.iter().sum::<f32>(), (EVERY / 512) as f32);
    }
}
