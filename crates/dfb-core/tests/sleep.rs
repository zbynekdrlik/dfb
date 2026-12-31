//! A microphone that nobody speaks into costs next to nothing, and nobody hears that it slept.

use dfb_core::{Canceller, DELAYS, Fault, Network, PLACES, PairGain, Search};
use std::time::Duration;

const HOP: usize = 64;
/// Steps in a second.
const SECOND: usize = 750;

/// The network with all four inputs, with a hall around it, as it ships.
fn canceller(sleeps: bool) -> (Canceller<Network>, Search) {
    let mut net = Network::load(include_bytes!("data/all.dfnn")).unwrap();
    net.hall_fades(&vec![0.01; DELAYS * PLACES]);
    let mut c = Canceller::new(1024, HOP, net);
    c.cut_howls(true);
    c.may_sleep(sleeps);
    let search = c.search();
    (c, search)
}

/// Tones that change four times a second, each with a soft beginning.
fn tones(n: usize, notes: [f32; 5]) -> f32 {
    let long = 12_000;
    let hz = notes[n / long % 5];
    let at = (n % long) as f32 / long as f32;
    let wave = |k: f32| (std::f32::consts::TAU * k * hz * n as f32 / 48_000.0).sin() / k;
    (std::f32::consts::PI * at).sin() * (wave(1.0) + wave(2.0) + wave(5.0))
}

fn music(n: usize) -> f32 {
    0.1 * tones(n, [220.0, 262.0, 330.0, 294.0, 440.0])
}

/// What a microphone hears in step `k`: a voice, and the music of the PA 20 ms later. Nothing at all while it is `off`.
fn heard(k: usize, off: bool) -> [f32; HOP] {
    std::array::from_fn(|n| {
        let n = k * HOP + n;
        let voice = 0.05 * tones(n, [130.0, 155.0, 146.0, 196.0, 174.0]);
        if off {
            0.0
        } else {
            voice + 0.3 * music(n.saturating_sub(960))
        }
    })
}

fn played(k: usize) -> [f32; HOP] {
    std::array::from_fn(|n| music(k * HOP + n))
}

/// 10 s with somebody, 7.3 s without, 4 s with somebody again, beside a PA that plays all the time.
#[test]
fn nobody_hears_that_it_slept() {
    let (from, to, end) = (10 * SECOND, 17 * SECOND + 225, 21 * SECOND + 225);
    let [mut sleeper, mut other] = [true, false].map(canceller);
    let (mut slept, mut apart, mut all) = (0, 0.0f32, 0.0f32);
    for k in 0..end {
        let off = (from..to).contains(&k);
        let [mut out, mut wanted] = [heard(k, off); 2];
        for ((c, search), block) in [(&mut sleeper, &mut out), (&mut other, &mut wanted)] {
            assert_eq!(c.process_hop_with(block, Some(&played(k))), Fault::None);
            search.work();
        }
        assert!(!other.0.asleep());
        if off {
            slept += usize::from(sleeper.0.asleep());
        } else {
            assert!(!sleeper.0.asleep(), "step {k} has a voice in it");
        }
        if k >= to {
            apart += out
                .iter()
                .zip(&wanted)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>();
            all += wanted.iter().map(|w| w * w).sum::<f32>();
        } else if k < from {
            assert_eq!(out, wanted, "step {k}, before it ever slept");
        }
    }
    // 2 s until it falls asleep.
    let share = slept as f32 / (to - from - 2 * SECOND) as f32;
    let db = 10.0 * (apart / all).log10();
    println!(
        "slept through {:.1} % of the silence, afterwards {db:.1} dB apart",
        100.0 * share
    );
    assert!(share > 0.98, "{share}");
    assert!(db < -30.0, "{db} dB apart after it slept");
}

/// What it knows of the hall is neither lost nor changed by an hour without anybody.
#[test]
fn it_costs_next_to_nothing_and_forgets_nothing() {
    let (mut c, mut search) = canceller(true);
    let mut run = |steps: std::ops::Range<usize>, off: bool| {
        let start = own_time();
        for k in steps {
            c.process_hop_with(
                &mut heard(k % (8 * SECOND), off),
                Some(&played(k % (8 * SECOND))),
            );
            search.work();
        }
        (own_time() - start, c.believes_hall(), c.first_heard())
    };
    run(0..10 * SECOND, false);
    let (awake, ..) = run(10 * SECOND..14 * SECOND, false);
    let (_, believed, first) = run(14 * SECOND..17 * SECOND, true);
    let (asleep, still, first_still) = run(17 * SECOND..21 * SECOND, true);
    println!("4 s awake {awake:?}, asleep {asleep:?}");
    assert_eq!((believed, first), (still, first_still));
    // The sounds of this test are in both, so it is less than it looks.
    assert!(asleep < awake / 5, "awake {awake:?}, asleep {asleep:?}");
}

/// A voice with nothing around it is not slept through, however quiet it is, and neither is a bad sample.
#[test]
fn it_wakes_for_whatever_comes() {
    let (mut c, _search) = canceller(true);
    let silence = |c: &mut Canceller<Network>| {
        for _ in 0..3 * SECOND {
            c.process_hop_with(&mut [0.0; HOP], Some(&[0.0; HOP]));
        }
        assert!(c.asleep());
    };
    silence(&mut c);
    // -77 dBFS.
    c.process_hop_with(&mut [1.4e-4; HOP], Some(&[0.0; HOP]));
    assert!(!c.asleep());
    silence(&mut c);
    let mut bad = [0.0; HOP];
    bad[7] = f32::NAN;
    assert_eq!(
        c.process_hop_with(&mut bad, Some(&[0.0; HOP])),
        Fault::Input
    );
    assert!(!c.asleep() && bad == [0.0; HOP]);
    silence(&mut c);
    c.pause();
    c.process_hop_with(&mut [0.0; HOP], Some(&[0.0; HOP]));
    assert!(!c.asleep(), "after a break it begins anew");
}

/// Processor time of this thread, so that other programs count for nothing.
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
