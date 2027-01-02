//! What the plug-in counts while it runs: the blocks it is given, how long each step takes, how much comes back
//! from the hall and what rings. The audio thread writes without a lock, anybody may read.

use std::{
    fmt,
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed},
    },
    time::Duration,
};

/// Width of one class of times.
const CLASS_US: usize = 5;
/// Up to 4 ms, three times what a step lasts. The last class holds everything longer.
const CLASSES: usize = 800;
/// Half of what one step lasts, at 48 and at 96 kHz. A host with blocks of one step has to work out everything else in the
/// other half, so with longer steps it comes too late.
const LIMIT: Duration = Duration::from_nanos(64 * 1_000_000_000 / 48_000 / 2);
/// How often the slow search has a new result to find. One that takes longer comes too late.
const SEARCH_LIMIT: Duration = Duration::from_millis(128);
/// Sizes of blocks that are told apart. The last place holds everything larger.
const SIZES: usize = 4097;

/// The hall is known when it is believed so far.
pub const KNOWN: f32 = 0.5;

/// Howls within so many hertz are told apart no more, up to the highest frequency there is.
const HERTZ: usize = 10;
const HIGHEST: usize = 24_000;
/// Energy is counted in whole parts of this size. One step counts at most as if it were 20 dB over full level:
/// ten seconds of that still fit.
const UNIT: f32 = 1.0 / (1u64 << 36) as f32;
const MOST: f32 = 1e4;

pub struct Watch {
    times: Vec<AtomicU32>,
    longest_ns: AtomicU64,
    over: AtomicU32,
    /// Steps without anything to do, which cost nothing.
    slept: AtomicU32,
    sizes: Vec<AtomicU32>,
    faults: AtomicU32,
    /// Energy of the microphone, of what is expected to come back, and of what goes out.
    levels: [AtomicU64; 3],
    /// Energy of all that the PA plays, and the time (µs) after which it is heard; 0 for not known.
    pa: AtomicU64,
    pa_steps: AtomicU32,
    first_us: AtomicU32,
    /// Slow searches for the way through the hall, those that came too late, the longest one, and how far its result
    /// is followed and how far the hall that it learned is believed, in thousandths.
    searches: AtomicU32,
    searches_late: AtomicU32,
    search_longest_us: AtomicU32,
    followed: AtomicU32,
    believed: AtomicU32,
    /// How far everything was turned down at most, in thousandths of a dB.
    down: AtomicU32,
    /// How much louder than it was learned the hall answered at most, in thousandths of a dB.
    louder: AtomicU32,
    howls: Vec<AtomicU32>,
    /// For whoever asks what is going on just now: energy of the microphone, of what goes out and of the PA, and how
    /// many steps, howls and faults there were since the last time.
    moment: [AtomicU64; 3],
    moment_times: [AtomicU32; 3],
    moment_samples: AtomicU32,
    /// Whether it is switched off just now.
    off: AtomicBool,
    /// Whether the mixer has muted it just now.
    muted: AtomicBool,
    /// Which microphone it is, 0 when nobody said.
    microphone: AtomicU32,
    /// What went wrong beside the sound and was not said yet. Never touched by the sound's own thread.
    trouble: Mutex<Option<String>>,
}

impl Default for Watch {
    fn default() -> Self {
        let zeros = |n| (0..n).map(|_| AtomicU32::new(0)).collect();
        Self {
            times: zeros(CLASSES),
            longest_ns: AtomicU64::new(0),
            over: AtomicU32::new(0),
            slept: AtomicU32::new(0),
            sizes: zeros(SIZES),
            faults: AtomicU32::new(0),
            levels: Default::default(),
            pa: AtomicU64::new(0),
            pa_steps: AtomicU32::new(0),
            first_us: AtomicU32::new(0),
            searches: AtomicU32::new(0),
            searches_late: AtomicU32::new(0),
            search_longest_us: AtomicU32::new(0),
            followed: AtomicU32::new(0),
            believed: AtomicU32::new(0),
            down: AtomicU32::new(0),
            louder: AtomicU32::new(0),
            howls: zeros(HIGHEST / HERTZ + 1),
            moment: Default::default(),
            moment_times: Default::default(),
            moment_samples: AtomicU32::new(0),
            off: AtomicBool::new(false),
            muted: AtomicBool::new(false),
            microphone: AtomicU32::new(0),
            trouble: Mutex::new(None),
        }
    }
}

impl Watch {
    pub fn block(&self, samples: usize) {
        self.sizes[samples.min(SIZES - 1)].fetch_add(1, Relaxed);
        self.moment_samples.fetch_add(samples as u32, Relaxed);
    }

    /// Whether the microphone goes through as it is, or only lower.
    pub fn off(&self, off: bool) {
        self.off.store(off, Relaxed);
    }

    /// Whether nobody is to hear the microphone, whatever else is set.
    pub fn muted(&self, on: bool) {
        self.muted.store(on, Relaxed);
    }

    /// Which microphone goes through here, 0 when nobody said.
    pub fn microphone(&self, number: u32) {
        self.microphone.store(number, Relaxed);
    }

    /// Something for the log, from a thread beside the sound.
    pub fn trouble(&self, what: String) {
        *self.trouble.lock().unwrap_or_else(PoisonError::into_inner) = Some(what);
    }

    /// What there is to say, once.
    pub fn take_trouble(&self) -> Option<String> {
        (self.trouble.lock().unwrap_or_else(PoisonError::into_inner)).take()
    }

    pub fn step(&self, took: Duration) {
        let class = took.as_micros() as usize / CLASS_US;
        self.times[class.min(CLASSES - 1)].fetch_add(1, Relaxed);
        self.longest_ns.fetch_max(took.as_nanos() as u64, Relaxed);
        self.over.fetch_add(u32::from(took > LIMIT), Relaxed);
        self.moment_times[0].fetch_add(1, Relaxed);
    }

    /// The last step was slept through.
    pub fn slept(&self) {
        self.slept.fetch_add(1, Relaxed);
    }

    pub fn fault(&self) {
        self.faults.fetch_add(1, Relaxed);
        self.moment_times[2].fetch_add(1, Relaxed);
    }

    /// The energy of one step: at the microphone, expected to come back from the hall, going out.
    pub fn levels(&self, mic: f32, back: f32, out: f32) {
        for (sum, energy) in
            (self.levels.iter().chain(&self.moment[..2])).zip([mic, back, out, mic, out])
        {
            if energy.is_finite() {
                sum.fetch_add((energy.min(MOST) / UNIT) as u64, Relaxed);
            }
        }
    }

    /// The energy of one step of all that the PA plays, and after how many milliseconds the microphone hears it.
    pub fn pa(&self, energy: f32, first_ms: Option<f32>) {
        if energy.is_finite() {
            let parts = (energy.min(MOST) / UNIT) as u64;
            self.pa.fetch_add(parts, Relaxed);
            self.moment[2].fetch_add(parts, Relaxed);
        }
        self.pa_steps.fetch_add(1, Relaxed);
        let first = first_ms.map_or(0, |ms| (ms * 1000.0) as u32);
        self.first_us.store(first, Relaxed);
    }

    /// One slow search for the way through the hall.
    pub fn searched(&self, took: Duration) {
        self.searches.fetch_add(1, Relaxed);
        self.searches_late
            .fetch_add(u32::from(took > SEARCH_LIMIT), Relaxed);
        self.search_longest_us
            .fetch_max(took.as_micros() as u32, Relaxed);
    }

    /// How far the way that was found slowly is followed now, and how far the hall is believed, both from 0 to 1.
    pub fn followed(&self, share: f32, hall: f32) {
        self.followed.store((share * 1000.0) as u32, Relaxed);
        self.believed.store((hall * 1000.0) as u32, Relaxed);
    }

    /// How far everything is turned down now because the hall answers too loud, dB, never above 0.
    pub fn down(&self, db: f32) {
        self.down.fetch_max((-1000.0 * db) as u32, Relaxed);
    }

    /// How much louder the hall answers now than was learned of it, dB, never below 0.
    pub fn louder(&self, db: f32) {
        self.louder.fetch_max((1000.0 * db) as u32, Relaxed);
    }

    pub fn howl(&self, hz: f32) {
        let class = (hz / HERTZ as f32).round() as usize;
        self.howls[class.min(HIGHEST / HERTZ)].fetch_add(1, Relaxed);
        self.moment_times[1].fetch_add(1, Relaxed);
    }

    /// What went on since the last time this was asked for. It takes nothing from [`Watch::read`].
    pub fn moment(&self) -> Moment {
        let samples = self.moment_samples.swap(0, Relaxed).max(1) as f32;
        let [mic, out, pa] =
            (self.moment.each_ref()).map(|sum| sum.swap(0, Relaxed) as f32 * UNIT / samples);
        let [steps, howls, faults] = self.moment_times.each_ref().map(|n| n.swap(0, Relaxed));
        Moment {
            steps,
            mic,
            out,
            pa,
            believed: self.believed.load(Relaxed) as f32 / 1000.0,
            howls,
            faults,
            off: self.off.load(Relaxed),
            muted: self.muted.load(Relaxed),
            microphone: self.microphone.load(Relaxed),
        }
    }

    /// What has been counted since the last time this was asked for. Counted from the start, a dropout in the
    /// second hour would drown in the steps of the first one.
    pub fn read(&self) -> Report {
        let times: Vec<u32> = self.times.iter().map(|c| c.swap(0, Relaxed)).collect();
        let steps = times.iter().map(|c| u64::from(*c)).sum();
        // The upper end of the class in which this share of all steps is reached.
        let under = |share: f64| {
            let wanted = (steps as f64 * share).ceil() as u64;
            let mut seen = 0;
            let class = times.iter().position(|c| {
                seen += u64::from(*c);
                seen >= wanted && seen > 0
            });
            class.map_or(0.0, |k| ((k + 1) * CLASS_US) as f32 / 1000.0)
        };
        let [mic, back, out] = (self.levels.each_ref()).map(|sum| sum.swap(0, Relaxed) as f32);
        let pa = self.pa.swap(0, Relaxed) as f32;
        let against = |part: f32| (mic > 0.0 && part > 0.0).then(|| 10.0 * (part / mic).log10());
        Report {
            microphone: Some(self.microphone.load(Relaxed)).filter(|n| *n > 0),
            muted: self.muted.load(Relaxed),
            off: self.off.load(Relaxed),
            steps,
            median_ms: under(0.5),
            most_ms: under(0.999),
            longest_ms: self.longest_ns.swap(0, Relaxed) as f32 / 1e6,
            over: self.over.swap(0, Relaxed),
            slept: Some(self.slept.swap(0, Relaxed) as f32 / steps.max(1) as f32)
                .filter(|share| *share > 0.0),
            sizes: (self.sizes.iter().enumerate())
                .map(|(size, c)| (size, c.swap(0, Relaxed)))
                .filter(|(_, c)| *c > 0)
                .collect(),
            faults: self.faults.swap(0, Relaxed),
            back_db: against(back),
            out_db: against(out),
            pa: (self.pa_steps.swap(0, Relaxed) > 0).then_some(pa > 0.0),
            pa_db: against(pa),
            first_ms: Some(self.first_us.swap(0, Relaxed) as f32 / 1000.0).filter(|ms| *ms > 0.0),
            search: Some(self.searches.swap(0, Relaxed))
                .filter(|n| *n > 0)
                .map(|count| Searches {
                    count,
                    late: self.searches_late.swap(0, Relaxed),
                    longest_ms: self.search_longest_us.swap(0, Relaxed) as f32 / 1000.0,
                    followed: self.followed.load(Relaxed) as f32 / 1000.0,
                }),
            believed: self.believed.load(Relaxed) as f32 / 1000.0,
            down_db: Some(self.down.swap(0, Relaxed) as f32 / 1000.0).filter(|db| *db >= 0.1),
            louder_db: Some(self.louder.swap(0, Relaxed) as f32 / 1000.0).filter(|db| *db >= 0.1),
            howls: (self.howls.iter().enumerate())
                .map(|(class, c)| (class * HERTZ, c.swap(0, Relaxed)))
                .filter(|(_, c)| *c > 0)
                .collect(),
        }
    }
}

/// The mean power of the microphone, of what goes out and of the PA, and how far the hall is believed, 0 to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moment {
    pub steps: u32,
    pub mic: f32,
    pub out: f32,
    pub pa: f32,
    pub believed: f32,
    pub howls: u32,
    pub faults: u32,
    pub off: bool,
    pub muted: bool,
    pub microphone: u32,
}

/// Times in milliseconds; half of the steps are under the median, 99.9 % under `most_ms`.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    /// Which one it is, when somebody said.
    pub microphone: Option<u32>,
    /// Whether the mixer has muted it, and whether it is switched off.
    pub muted: bool,
    pub off: bool,
    pub steps: u64,
    pub median_ms: f32,
    pub most_ms: f32,
    pub longest_ms: f32,
    /// Steps that took longer than half of what a step lasts.
    pub over: u32,
    /// The share of the steps that were slept through because nobody was heard or it was switched off.
    pub slept: Option<f32>,
    /// Size of a block and how often it came.
    pub sizes: Vec<(usize, u32)>,
    pub faults: u32,
    /// What is expected to come back from the hall, and what goes out, against the microphone. The nearer the
    /// first comes to 0, the nearer the loop is to ringing, as long as the PA plays nothing else.
    pub back_db: Option<f32>,
    pub out_db: Option<f32>,
    /// Whether the PA plays, `None` as long as nothing of it was handed over; how loud that is against the microphone,
    /// and after how long it is heard there.
    pub pa: Option<bool>,
    pub pa_db: Option<f32>,
    pub first_ms: Option<f32>,
    pub search: Option<Searches>,
    /// How far what the search learned of how the hall fades is believed, 0 to 1. It stays while nothing is searched for.
    pub believed: f32,
    /// How far everything was turned down at most, because the hall answered too loud.
    pub down_db: Option<f32>,
    /// How much louder the hall answered at most than it had been learned: somebody walked up to a loudspeaker.
    pub louder_db: Option<f32>,
    /// Frequency of a howl and how often it was cut.
    pub howls: Vec<(usize, u32)>,
}

/// The slow searches for the way through the hall.
#[derive(Clone, Debug, PartialEq)]
pub struct Searches {
    pub count: u32,
    /// So many took longer than the next one waits for.
    pub late: u32,
    pub longest_ms: f32,
    /// The share of the last result that the canceller follows.
    pub followed: f32,
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if let Some(number) = self.microphone {
            write!(f, "microphone {number}: ")?;
        }
        write!(
            f,
            "{} steps: median {:.3} ms, 99.9 % under {:.3} ms, longest {:.3} ms, {} over the limit; faults {}; ",
            self.steps, self.median_ms, self.most_ms, self.longest_ms, self.over, self.faults
        )?;
        let level = |name, db: Option<f32>| db.map(|db| format!("{name} {db:.1} dB"));
        let rang = (self.howls.iter()).fold(String::new(), |all, (hz, n)| {
            all + &format!(" {hz} Hz x{n}")
        });
        let sound: Vec<String> = [
            level("back", self.back_db),
            level("out", self.out_db),
            level("PA", self.pa_db),
            (self.pa.filter(|_| self.pa_db.is_none()))
                .map(|plays| if plays { "PA plays" } else { "PA silent" }.to_string()),
            (self.first_ms).map(|ms| format!("PA heard after {ms:.1} ms")),
            (self.search.as_ref()).map(|s| {
                format!(
                    "{} searches up to {:.0} ms, {} too late, followed {:.0} %, hall believed {:.0} %",
                    s.count,
                    s.longest_ms,
                    s.late,
                    100.0 * s.followed,
                    100.0 * self.believed
                )
            }),
            self.muted.then(|| "muted".to_string()),
            self.off.then(|| "off".to_string()),
            (self.slept).map(|share| format!("asleep {:.0} %", 100.0 * share)),
            (self.louder_db).map(|db| format!("hall up to {db:.1} dB louder than learned")),
            (self.down_db).map(|db| format!("turned down up to {db:.1} dB")),
            (!rang.is_empty()).then(|| format!("howls{rang}")),
        ]
        .into_iter()
        .flatten()
        .collect();
        if !sound.is_empty() {
            write!(f, "{}; ", sound.join(", "))?;
        }
        write!(f, "blocks")?;
        for (size, times) in &self.sizes {
            write!(f, " {size}x{times}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One is asked every second and the other every ten, and both hear of everything.
    #[test]
    fn a_moment_takes_nothing_from_the_log() {
        let watch = Watch::default();
        for _ in 0..3 {
            watch.levels(2.0, 0.5, 1.0);
            watch.pa(4.0, None);
            watch.howl(1000.0);
            watch.step(Duration::from_micros(200));
        }
        watch.fault();
        watch.followed(0.1, 0.7);
        let now = watch.moment();
        assert_eq!((now.steps, now.howls, now.faults), (3, 3, 1));
        assert_eq!((now.mic / now.out, now.pa / now.out), (2.0, 4.0));
        assert_eq!(now.believed, 0.7);
        assert_eq!(watch.moment().steps, 0);
        let report = watch.read();
        assert_eq!((report.steps, report.faults), (3, 1));
        assert_eq!(report.howls, [(1000, 3)]);
        assert!((report.out_db.unwrap() + 3.01).abs() < 0.01);
    }

    #[test]
    fn it_tells_the_usual_time_from_the_rare_long_one() {
        let watch = Watch::default();
        for _ in 0..9_980 {
            watch.step(Duration::from_micros(202));
        }
        for _ in 0..20 {
            watch.step(Duration::from_micros(911));
        }
        watch.step(Duration::from_millis(30));
        let r = watch.read();
        assert_eq!((r.steps, r.median_ms, r.most_ms), (10_001, 0.205, 0.915));
        assert_eq!(r.longest_ms, 30.0);
    }

    #[test]
    fn it_counts_the_sizes_of_blocks_and_the_faults() {
        let watch = Watch::default();
        for size in [128, 128, 48, 80, 100_000] {
            watch.block(size);
        }
        watch.fault();
        let r = watch.read();
        assert_eq!(r.sizes, [(48, 1), (80, 1), (128, 2), (4096, 1)]);
        assert_eq!(r.faults, 1);
        assert!(
            r.to_string()
                .ends_with("faults 1; blocks 48x1 80x1 128x2 4096x1")
        );
    }

    /// On 28.12.2026 steps of up to 1.28 ms made the host too late 22 times in 40 s, and the log said that none was
    /// over the limit.
    #[test]
    fn a_step_leaves_the_host_half_of_its_time() {
        let watch = Watch::default();
        for us in [300, 660, 700, 1_280] {
            watch.step(Duration::from_micros(us));
        }
        let r = watch.read().to_string();
        assert!(r.contains("2 over the limit"), "{r}");
    }

    /// A dropout in the second hour must not drown in the steps of the first one.
    #[test]
    fn every_report_is_about_the_time_since_the_one_before() {
        let watch = Watch::default();
        watch.step(Duration::from_millis(2));
        for _ in 0..100_000 {
            watch.step(Duration::from_micros(302));
        }
        assert_eq!(watch.read().longest_ms, 2.0);
        for _ in 0..1_000 {
            watch.step(Duration::from_micros(1_902));
        }
        watch.block(64);
        let r = watch.read();
        assert_eq!((r.steps, r.longest_ms, r.median_ms), (1_000, 1.902, 1.905));
        assert!(r.to_string().contains("1000 over the limit"), "{r}");
        assert_eq!(r.sizes, [(64, 1)]);
        assert_eq!(watch.read().steps, 0);
    }

    /// Against what the microphone hears: what comes back from the hall, and what is left of it all.
    #[test]
    fn it_says_how_much_comes_back_how_much_goes_out_and_what_rang() {
        let watch = Watch::default();
        for _ in 0..7_500 {
            watch.levels(1.0, 0.1, 0.5);
        }
        for hz in [2_930.0, 1_000.4, 2_930.2] {
            watch.howl(hz);
        }
        let r = watch.read();
        assert!((r.back_db.unwrap() + 10.0).abs() < 0.01, "{r:?}");
        assert!((r.out_db.unwrap() + 3.01).abs() < 0.01, "{r:?}");
        assert_eq!(r.howls, [(1_000, 1), (2_930, 2)]);
        let text = r.to_string();
        assert!(
            text.contains("; back -10.0 dB, out -3.0 dB, howls 1000 Hz x1 2930 Hz x2;"),
            "{text}"
        );
        let next = watch.read();
        assert_eq!((next.back_db, next.howls.len()), (None, 0));
        assert!(!next.to_string().contains("back"), "{next}");
    }

    /// Whether the computer keeps up with the slow search, and whether that is of any use.
    #[test]
    fn it_says_how_the_slow_search_does() {
        let watch = Watch::default();
        assert_eq!(watch.read().search, None);
        for ms in [40, 130, 61] {
            watch.searched(Duration::from_millis(ms));
        }
        watch.followed(0.625, 0.9);
        let text = watch.read().to_string();
        let wanted = "; 3 searches up to 130 ms, 1 too late, followed 62 %, hall believed 90 %;";
        assert!(text.contains(wanted), "{text}");
        assert!(!watch.read().to_string().contains("search"));
    }

    /// In front of a loudspeaker. The most of ten seconds, for it comes back up between the words.
    #[test]
    fn it_says_how_far_it_was_turned_down() {
        let watch = Watch::default();
        for db in [0.0, -3.25, -1.0] {
            watch.down(db);
        }
        let text = watch.read().to_string();
        assert!(text.contains("; turned down up to 3.2 dB;"), "{text}");
        watch.down(-0.05);
        assert!(!watch.read().to_string().contains("turned"));
    }

    /// Somebody walked up to a loudspeaker.
    #[test]
    fn it_says_how_much_louder_the_hall_answered_than_it_was_learned() {
        let watch = Watch::default();
        for db in [0.0, 4.31, 2.0] {
            watch.louder(db);
        }
        let text = watch.read().to_string();
        let wanted = "; hall up to 4.3 dB louder than learned;";
        assert!(text.contains(wanted), "{text}");
        assert!(!watch.read().to_string().contains("louder"));
    }

    /// Songs while the microphone is off: against nothing no level can be said, but silent the PA is not.
    #[test]
    fn a_pa_that_plays_to_a_silent_microphone_is_not_silent() {
        let told = |mic: f32, pa: f32| {
            let watch = Watch::default();
            watch.levels(mic, 0.0, 0.0);
            watch.pa(pa, None);
            watch.read().to_string()
        };
        assert!(told(0.0, 1.0).contains("; PA plays;"), "{}", told(0.0, 1.0));
        assert!(told(1.0, 1.0).contains("; PA 0.0 dB;"));
        for mic in [0.0, 1.0] {
            assert!(told(mic, 0.0).contains("; PA silent;"));
        }
    }

    /// The quietest pause and the loudest howl count, a broken number does not.
    #[test]
    fn levels_of_any_size_are_counted() {
        for size in [1e-6, 128.0] {
            let watch = Watch::default();
            watch.levels(f32::NAN, f32::INFINITY, -1.0);
            for _ in 0..7_500 {
                watch.levels(size, 0.01 * size, size);
            }
            let r = watch.read();
            assert!((r.back_db.unwrap() + 20.0).abs() < 0.1, "{size}: {r:?}");
            assert!(r.out_db.unwrap().abs() < 0.1, "{size}: {r:?}");
        }
    }

    #[test]
    fn nothing_counted_is_no_time_at_all() {
        let r = Watch::default().read();
        assert_eq!((r.steps, r.median_ms, r.longest_ms), (0, 0.0, 0.0));
    }
}
