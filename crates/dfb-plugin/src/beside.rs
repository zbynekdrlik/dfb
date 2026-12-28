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
                while ended.recv_timeout(LOOKS) == Err(RecvTimeoutError::Timeout) {
                    let start = Instant::now();
                    if search.work() {
                        watch.searched(start.elapsed());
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
