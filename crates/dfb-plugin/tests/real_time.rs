//! The audio thread never asks for memory, whatever the host hands over and whatever is being set.

use dfb_core::Network;
use dfb_plugin::{channel::Channel, watch::Watch};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::Arc,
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

#[test]
fn a_channel_never_allocates() {
    let weights = include_bytes!("../../dfb-core/tests/data/pair.dfnn");
    let watch = Arc::new(Watch::default());
    let net = Network::load(weights).unwrap();
    let mut channel = Channel::new(96_000.0, net, watch.clone()).unwrap();
    let (mut sound, pa) = (vec![0.0f32; 5_000], vec![0.01; 5_000]);
    let before = CALLS.with(Cell::get);
    for k in 0..400usize {
        for (n, s) in sound.iter_mut().enumerate() {
            *s = 0.1 * (0.03 * (k * 5_000 + n) as f32).sin();
        }
        if k == 300 {
            sound[7] = f32::NAN;
        }
        if k == 350 {
            channel.reset();
        }
        channel.quieter_there(k % 30 > 10);
        channel.set(0.5, k % 50 > 40, 12.0);
        let size = [128, 256, 0, 37, 5_000][k / 80];
        channel.run(&mut sound[..size], &pa[..size]);
    }
    assert_eq!(CALLS.with(Cell::get), before);
    let r = watch.read();
    assert!(r.steps > 3_000 && r.faults == 1, "{r}");
}
