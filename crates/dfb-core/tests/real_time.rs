//! The audio thread: no allocation, and silence is not slower than sound.

use dfb_core::{Canceller, Fault, FrameGain, Heard, HowlFilter, Network, PairGain, Stft};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
    },
    time::Duration,
};

thread_local! {
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

// SAFETY: every call goes to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        CALLS.with(|c| c.set(c.get() + 1));
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// A gain with a memory that dies away. It ends at zero as all memories of the crate do: what is measured is the
/// crate, not this one. An Intel processor needs three times as long for the smallest numbers.
struct Leaky(Vec<f32>);

impl FrameGain for Leaky {
    fn gains(&mut self, power: &[f32], out: &mut [f32]) {
        for ((s, p), o) in self.0.iter_mut().zip(power).zip(out) {
            *s = 0.9 * *s + 0.1 * p;
            if *s < 1e-25 {
                *s = 0.0;
            }
            *o = *s / (*s + 1e-9);
        }
    }
    fn reset(&mut self) {
        self.0.fill(0.0);
    }
}

impl PairGain for Leaky {
    fn gains_and_shares(&mut self, heard: &Heard, g: &mut [f32], s: &mut [f32]) {
        self.gains(heard.mic, g);
        s.fill(0.7);
    }
}

fn canceller() -> Canceller<Leaky> {
    Canceller::new(1024, 64, Leaky(vec![0.0; 513]))
}

/// All that will ship: a small network, its canceller, the cuts and the shift.
fn whole() -> Canceller<Network> {
    let mut c = Canceller::load(include_bytes!("data/pair.dfnn")).unwrap();
    c.cut_howls(true);
    c.shift(3.0);
    c
}

trait Step {
    fn step(&mut self, block: &mut [f32], pa: &[f32]);
}

impl<P: PairGain> Step for Canceller<P> {
    fn step(&mut self, block: &mut [f32], pa: &[f32]) {
        self.process_hop_with(block, Some(pa));
    }
}

/// A loop: what goes out comes back 500 samples later, half as loud.
struct Echo(Vec<f32>);

impl Echo {
    fn new() -> Self {
        Self(vec![0.0; 500])
    }
    fn step(&mut self, c: &mut Canceller<Leaky>, voice: impl Fn(usize) -> f32) -> [f32; 64] {
        let mut block: [f32; 64] = std::array::from_fn(|n| voice(n) + self.0[n] * 0.5);
        assert_eq!(c.process_hop(&mut block), Fault::None);
        self.0.drain(..64);
        self.0.extend_from_slice(&block);
        block
    }
}

fn filter() -> Stft<Leaky> {
    Stft::new(1024, 64, Leaky(vec![0.0; 513]))
}

#[test]
fn no_allocation_while_processing() {
    let mut stft = filter();
    let mut block = [0.1f32; 64];
    let before = CALLS.with(Cell::get);
    for _ in 0..100 {
        stft.process_hop(&mut block);
    }
    assert_eq!(CALLS.with(Cell::get), before);

    let (mut c, mut all) = (canceller(), whole());
    let before = CALLS.with(Cell::get);
    for k in 0..400 {
        // The jump makes it start again once, on that path too.
        block.fill(if k == 200 { 0.9 } else { 0.01 });
        c.process_hop(&mut block);
        block.fill(if k == 200 { f32::NAN } else { 0.01 });
        all.process_hop(&mut block);
    }
    // With the sound of the PA, and back to the own output, which makes it start again too.
    for k in 0..400 {
        block.fill(0.01);
        let pa = [if k == 100 { f32::NAN } else { 0.02 }; 64];
        c.heard_after(k);
        c.process_hop_with(&mut block, (k < 300).then_some(&pa));
    }
    assert_eq!(CALLS.with(Cell::get), before);
}

/// Nor while it falls asleep, sleeps and wakes.
#[test]
fn no_allocation_while_asleep() {
    let mut c = whole();
    c.shift(0.0);
    c.may_sleep(true);
    let mut block = [0.0; 64];
    let before = CALLS.with(Cell::get);
    let mut slept = 0;
    for k in 0..2_400 {
        let heard = !(100..2_300).contains(&k);
        block.fill(if heard { 0.01 } else { 0.0 });
        c.process_hop_with(&mut block, Some(&[0.02; 64]));
        slept += usize::from(c.asleep());
        assert!(!(heard && c.asleep()), "step {k}");
    }
    assert_eq!(CALLS.with(Cell::get), before);
    assert!(slept > 600, "{slept}");
}

/// Takes nearly all of the microphone for a return.
struct Strict;

impl FrameGain for Strict {
    fn gains(&mut self, _: &[f32], out: &mut [f32]) {
        out.fill(0.1);
    }
    fn reset(&mut self) {}
}

impl PairGain for Strict {
    fn gains_and_shares(&mut self, heard: &Heard, g: &mut [f32], s: &mut [f32]) {
        self.gains(heard.mic, g);
        s.fill(0.0);
    }
}

/// The slow search allocates as it likes, in a thread of its own. Here nothing is counted of that. Nobody speaks, the PA
/// plays and is heard 19 ms later, so one of the two cancellers really follows what is found.
#[test]
fn no_allocation_beside_a_slow_search() {
    const LATER: usize = 14;
    let (mut c, mut all) = (Canceller::new(1024, 64, Strict), whole());
    let end = Arc::new(AtomicBool::new(false));
    let found = Arc::new([const { AtomicUsize::new(0) }; 2]);
    let mut searches = [c.search(), all.search()].into_iter().enumerate();
    let threads = [(); 2].map(|()| {
        let (which, mut search) = searches.next().unwrap();
        let (end, found) = (end.clone(), found.clone());
        std::thread::spawn(move || {
            while !end.load(Relaxed) {
                found[which].fetch_add(usize::from(search.work()), Relaxed);
                std::thread::yield_now();
            }
        })
    });
    let mut dice = 1u32;
    let mut played = [[0.0f32; 64]; LATER];
    let before = CALLS.with(Cell::get);
    for k in 0..3_000 {
        let pa = [(); 64].map(|()| {
            dice = dice.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            0.2 * (dice as f32 / u32::MAX as f32 - 0.5)
        });
        let heard = std::mem::replace(&mut played[k % LATER], pa);
        for c in [&mut c as &mut dyn Step, &mut all] {
            let mut block = heard.map(|p| 0.5 * p);
            if k == 1_500 {
                block[7] = f32::NAN;
            }
            c.step(&mut block, &pa);
        }
        // The sound does not run away from the search, which has a piece of 96 steps to work on.
        while found.iter().any(|found| found.load(Relaxed) + 1 < k / 96) {
            let gone = threads.iter().any(|thread| thread.is_finished());
            assert!(!gone, "a search has ended");
            std::thread::yield_now();
        }
    }
    let calls = CALLS.with(Cell::get) - before;
    end.store(true, Relaxed);
    for thread in threads {
        thread.join().unwrap();
    }
    assert!(c.follows_search() > 0.5, "{}", c.follows_search());
    assert_eq!(calls, 0);
}

#[test]
fn no_allocation_with_a_network_that_hears_all() {
    let mut c = Canceller::load(include_bytes!("data/all.dfnn")).unwrap();
    let before = CALLS.with(Cell::get);
    for k in 0..200 {
        c.ride((k % 50 > 20).then_some(-20.0));
        let mut block = [if k == 100 { f32::NAN } else { 0.01 }; 64];
        c.process_hop_with(&mut block, (k < 150).then_some(&[0.02; 64]));
        assert!(block.iter().all(|v| v.is_finite()));
    }
    assert_eq!(CALLS.with(Cell::get), before);
}

#[test]
fn no_allocation_while_a_howl_is_cut() {
    let mut filter = HowlFilter::new(64);
    let (mut most, before) = (0, CALLS.with(Cell::get));
    for k in 0..4_000 {
        // Tones enough to fill every list, one after the other and all at once.
        let block: [f32; 64] = std::array::from_fn(|n| {
            let t = (k * 64 + n) as f32 / 48_000.0;
            (1..40)
                .filter(|h| k > 2_000 || k / 50 == *h)
                .map(|h| 0.01 * (std::f32::consts::TAU * (523.0 * h as f32 * t).fract()).sin())
                .sum()
        });
        filter.process(&block, &mut block.clone());
        most = most.max(filter.active());
    }
    assert_eq!(CALLS.with(Cell::get), before);
    assert!(most > 0, "nothing was cut");
}

#[test]
fn a_bad_sample_is_not_learned() {
    let mut c = canceller();
    let mut echo = Echo::new();
    let voice = |k: usize| move |n: usize| ((k * 64 + n) as f32 * 0.05).sin() * 0.1;
    for k in 0..300 {
        echo.step(&mut c, voice(k));
    }
    let mut bad = [0.1f32; 64];
    bad[9] = f32::NAN;
    assert_eq!(c.process_hop(&mut bad), Fault::Input);
    assert_eq!(bad, [0.0; 64]);
    for k in 301..900 {
        let out = echo.step(&mut c, voice(k));
        assert!(
            out.iter().all(|v| v.is_finite() && v.abs() < 1.0),
            "step {k}"
        );
    }
}

/// Processor time of this thread. The clock on the wall also counts the time
/// that other programs take on a busy machine.
fn own_time() -> Duration {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `t` is a valid place for the result.
    let code = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
    assert_eq!(code, 0);
    Duration::new(t.tv_sec as u64, t.tv_nsec as u32)
}

#[test]
fn silence_stays_fast() {
    let (mut a, mut b) = (filter(), filter());
    warm_up(|x| b.process_hop(x));
    compare("filter", |x| a.process_hop(x), |x| b.process_hop(x));
    let (mut a, mut b) = (canceller(), canceller());
    warm_up(|x| b.process_hop(x));
    compare("canceller", |x| a.process_hop(x), |x| b.process_hop(x));
    let (mut a, mut b) = (whole(), whole());
    warm_up(|x| b.process_hop(x));
    compare("all of it", |x| a.process_hop(x), |x| b.process_hop(x));
}

/// Sound before the silence, so that there is something that can die away.
fn warm_up(mut step: impl FnMut(&mut [f32]) -> Fault) {
    for k in 0..2000 {
        step(&mut [0.1 * (k as f32).sin(); 64]);
    }
}

fn compare(
    what: &str,
    mut loud: impl FnMut(&mut [f32]) -> Fault,
    mut quiet: impl FnMut(&mut [f32]) -> Fault,
) {
    fn run(step: &mut impl FnMut(&mut [f32]) -> Fault, sample: fn(usize) -> f32) -> Duration {
        let start = own_time();
        for _ in 0..500 {
            let mut block: [f32; 64] = std::array::from_fn(sample);
            step(&mut block);
        }
        own_time() - start
    }
    // A minute of silence: a memory that dies away would have reached the
    // smallest numbers a processor knows, which are slow to work with.
    for _ in 0..90 {
        run(&mut quiet, |_| 0.0);
    }
    // In turns, so that both meet the same machine; the best of twenty counts.
    let (mut sound, mut silence) = (Duration::MAX, Duration::MAX);
    for _ in 0..20 {
        sound = sound.min(run(&mut loud, |n| (n as f32 * 0.3).sin() * 0.1));
        silence = silence.min(run(&mut quiet, |_| 0.0));
    }
    println!("{what}, 500 steps: sound {sound:?}, silence {silence:?}");
    assert!(
        silence < sound * 2,
        "{what}: silence {silence:?}, sound {sound:?}"
    );
}
