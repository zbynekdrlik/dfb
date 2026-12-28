//! The slow search for the way through the hall in a thread of its own, beside the sound. The audio thread never waits
//! for it: when it is late, the canceller goes on with what it has.

use crate::watch::Watch;
use dfb_core::Search;
use std::{
    io,
    sync::{
        Arc,
        mpsc::{self, RecvTimeoutError, Sender},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

/// There is something to do every 128 ms. So long may it lie there first.
const LOOKS: Duration = Duration::from_millis(10);

/// Ends the thread when it is dropped, and waits for that: the host may take the code of the plug-in out of its memory
/// right after.
pub struct Beside {
    end: Option<Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl Beside {
    pub fn start(mut search: Search, watch: Arc<Watch>) -> io::Result<Self> {
        let (end, ended) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("dfb search".into())
            .spawn(move || {
                let mut wait = LOOKS;
                while ended.recv_timeout(wait) == Err(RecvTimeoutError::Timeout) {
                    let start = Instant::now();
                    wait = LOOKS;
                    if search.work() {
                        watch.searched(start.elapsed());
                        // When it is behind, the next piece is there already.
                        wait = Duration::ZERO;
                    }
                }
            })?;
        Ok(Self {
            end: Some(end),
            thread: Some(thread),
        })
    }
}

impl Drop for Beside {
    fn drop(&mut self) {
        drop(self.end.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dfb_core::{Canceller, FrameGain, Heard, PairGain};

    /// Lets everything through. With a real network and every line counted, this would take minutes.
    struct Open;

    impl FrameGain for Open {
        fn gains(&mut self, _: &[f32], out: &mut [f32]) {
            out.fill(1.0);
        }
        fn reset(&mut self) {}
    }

    impl PairGain for Open {
        fn gains_and_shares(&mut self, _: &Heard, gains: &mut [f32], shares: &mut [f32]) {
            gains.fill(1.0);
            shares.fill(0.0);
        }
    }

    /// The search runs beside the sound as long as somebody holds it, and the log says so.
    #[test]
    fn a_thread_searches_for_the_way_through_the_hall() {
        let mut canceller = Canceller::new(1024, 64, Open);
        let watch = Arc::new(Watch::default());
        let beside = Beside::start(canceller.search(), watch.clone()).unwrap();
        let mut some = |ms: u64| {
            // About as fast as it is heard.
            for _ in 0..ms * 3 / 4 {
                canceller.process_hop(&mut [0.01; 64]);
            }
            std::thread::sleep(Duration::from_millis(ms));
            watch.read()
        };
        let began = Instant::now();
        while some(16).search.is_none() {
            assert!(began.elapsed().as_secs() < 60, "nothing was searched for");
        }
        drop(beside);
        some(0);
        assert_eq!(some(200).search, None);
    }
}
