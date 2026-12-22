//! The audio thread: no allocation, and silence is not slower than sound.

use dfb_core::{FrameGain, Stft};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    time::{Duration, Instant},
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

#[test]
fn silence_stays_fast() {
    let mut stft = filter();
    // The best of the last ten rounds: what counts is the state after a while.
    let mut settled = |fill: fn(usize) -> f32, rounds: usize| {
        let mut best = Duration::MAX;
        for round in 0..rounds {
            let start = Instant::now();
            for _ in 0..500 {
                let mut block: [f32; 64] = std::array::from_fn(fill);
                stft.process_hop(&mut block);
            }
            if round + 10 >= rounds {
                best = best.min(start.elapsed());
            }
        }
        best
    };
    let sound = settled(|n| (n as f32 * 0.3).sin() * 0.1, 20);
    let silence = settled(|_| 0.0, 90);
    println!("500 steps: sound {sound:?}, silence {silence:?}");
    assert!(silence < sound * 2, "silence {silence:?}, sound {sound:?}");
}
