//! The audio thread: no allocation, and silence is not slower than sound.

use dfb_core::{FrameGain, Stft};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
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

/// A gain with a memory that dies away, as the state of a network does.
struct Leaky(Vec<f32>);

impl FrameGain for Leaky {
    fn gains(&mut self, power: &[f32], out: &mut [f32]) {
        for ((s, p), o) in self.0.iter_mut().zip(power).zip(out) {
            *s = 0.9 * *s + 0.1 * p;
            *o = *s / (*s + 1e-9);
        }
    }
    fn reset(&mut self) {
        self.0.fill(0.0);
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
    fn run(stft: &mut Stft<Leaky>, sample: fn(usize) -> f32) -> Duration {
        let start = own_time();
        for _ in 0..500 {
            let mut block: [f32; 64] = std::array::from_fn(sample);
            stft.process_hop(&mut block);
        }
        own_time() - start
    }
    let (mut loud, mut quiet) = (filter(), filter());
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
    println!("500 steps: sound {sound:?}, silence {silence:?}");
    assert!(silence < sound * 2, "silence {silence:?}, sound {sound:?}");
}
