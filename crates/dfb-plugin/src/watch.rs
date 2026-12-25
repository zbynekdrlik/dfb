//! What the plug-in counts while it runs: the blocks it is given and how long each step takes. The audio thread
//! writes without a lock, anybody may read.

use std::{
    fmt,
    sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed},
    time::Duration,
};

/// Width of one class of times.
const CLASS_US: usize = 5;
/// Up to 4 ms, three times what a step lasts. The last class holds everything longer.
const CLASSES: usize = 800;
/// What one step lasts, at 48 and at 96 kHz. A step that takes longer is a dropout.
const LIMIT: Duration = Duration::from_nanos(64 * 1_000_000_000 / 48_000);
/// Sizes of blocks that are told apart. The last place holds everything larger.
const SIZES: usize = 4097;

pub struct Watch {
    times: Vec<AtomicU32>,
    longest_ns: AtomicU64,
    over: AtomicU32,
    sizes: Vec<AtomicU32>,
    faults: AtomicU32,
}

impl Default for Watch {
    fn default() -> Self {
        let zeros = |n| (0..n).map(|_| AtomicU32::new(0)).collect();
        Self {
            times: zeros(CLASSES),
            longest_ns: AtomicU64::new(0),
            over: AtomicU32::new(0),
            sizes: zeros(SIZES),
            faults: AtomicU32::new(0),
        }
    }
}

impl Watch {
    pub fn block(&self, samples: usize) {
        self.sizes[samples.min(SIZES - 1)].fetch_add(1, Relaxed);
    }

    pub fn step(&self, took: Duration) {
        let class = took.as_micros() as usize / CLASS_US;
        self.times[class.min(CLASSES - 1)].fetch_add(1, Relaxed);
        self.longest_ns.fetch_max(took.as_nanos() as u64, Relaxed);
        self.over.fetch_add(u32::from(took > LIMIT), Relaxed);
    }

    pub fn fault(&self) {
        self.faults.fetch_add(1, Relaxed);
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
        Report {
            steps,
            median_ms: under(0.5),
            most_ms: under(0.999),
            longest_ms: self.longest_ns.swap(0, Relaxed) as f32 / 1e6,
            over: self.over.swap(0, Relaxed),
            sizes: (self.sizes.iter().enumerate())
                .map(|(size, c)| (size, c.swap(0, Relaxed)))
                .filter(|(_, c)| *c > 0)
                .collect(),
            faults: self.faults.swap(0, Relaxed),
        }
    }
}

/// Times in milliseconds; half of the steps are under the median, 99.9 % under `most_ms`.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    pub steps: u64,
    pub median_ms: f32,
    pub most_ms: f32,
    pub longest_ms: f32,
    /// Steps that took longer than a step lasts.
    pub over: u32,
    /// Size of a block and how often it came.
    pub sizes: Vec<(usize, u32)>,
    pub faults: u32,
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "{} steps: median {:.3} ms, 99.9 % under {:.3} ms, longest {:.3} ms, {} over the limit; faults {}; blocks",
            self.steps, self.median_ms, self.most_ms, self.longest_ms, self.over, self.faults
        )?;
        for (size, times) in &self.sizes {
            write!(f, " {size}x{times}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn nothing_counted_is_no_time_at_all() {
        let r = Watch::default().read();
        assert_eq!((r.steps, r.median_ms, r.longest_ms), (0, 0.0, 0.0));
    }
}
