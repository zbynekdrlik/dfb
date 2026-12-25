//! Writes what the watch has counted into a file, from a thread of its own.

use crate::watch::Watch;
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        mpsc::{self, RecvTimeoutError, Sender},
    },
    thread::JoinHandle,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const EVERY: Duration = Duration::from_secs(10);

/// Ends the thread when it is dropped, after a last line.
pub struct Log {
    end: Option<Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

/// Where the files go: `DFB_LOG_DIR`, or the place for such files of the user who runs the host.
pub fn folder() -> Option<PathBuf> {
    let of = |name: &str| std::env::var_os(name).map(PathBuf::from);
    of("DFB_LOG_DIR")
        .or_else(|| of("LOCALAPPDATA").map(|p| p.join("dfb")))
        .or_else(|| of("HOME").map(|p| p.join(".local/state/dfb")))
}

impl Log {
    /// One file for each microphone, named by the time it was switched on.
    pub fn start(folder: &Path, about: &str, watch: Arc<Watch>) -> io::Result<Self> {
        Self::every(EVERY, folder, about, watch)
    }

    fn every(time: Duration, folder: &Path, about: &str, watch: Arc<Watch>) -> io::Result<Self> {
        fs::create_dir_all(folder)?;
        let mut file = new_file(folder)?;
        line(&mut file, about)?;
        let (end, ended) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("dfb log".into())
            .spawn(move || {
                let mut last = None;
                loop {
                    let ending = ended.recv_timeout(time) != Err(RecvTimeoutError::Timeout);
                    let now = watch.read();
                    if last.as_ref() != Some(&now) {
                        // A full disk must not end the sound; the next line tries again.
                        let _ = line(&mut file, &now.to_string());
                        last = Some(now);
                    }
                    if ending {
                        return;
                    }
                }
            })?;
        Ok(Self {
            end: Some(end),
            thread: Some(thread),
        })
    }
}

impl Drop for Log {
    fn drop(&mut self) {
        drop(self.end.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn seconds() -> f64 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH);
    since.unwrap_or_default().as_secs_f64()
}

fn line(file: &mut File, text: &str) -> io::Result<()> {
    file.write_all(format!("{:.3} {text}\n", seconds()).as_bytes())
}

/// Several microphones may be switched on in the same moment.
fn new_file(folder: &Path) -> io::Result<File> {
    let now = seconds() as u64;
    let mut k = 0;
    loop {
        let path = folder.join(format!("{now}-{k}.log"));
        match OpenOptions::new().write(true).create_new(true).open(path) {
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => k += 1,
            other => return other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_writes_what_was_counted_and_a_last_line_at_the_end() {
        let folder = std::env::temp_dir().join(format!("dfb-log-{}", std::process::id()));
        let watch = Arc::new(Watch::default());
        let start = |about| {
            let time = Duration::from_millis(5);
            Log::every(time, &folder, about, watch.clone()).unwrap()
        };
        let (one, two) = (start("first"), start("second"));
        watch.block(128);
        std::thread::sleep(Duration::from_millis(50));
        watch.block(64);
        drop((one, two));
        let mut texts: Vec<String> = fs::read_dir(&folder)
            .unwrap()
            .map(|f| fs::read_to_string(f.unwrap().path()).unwrap())
            .collect();
        fs::remove_dir_all(&folder).unwrap();
        texts.sort_by_key(|t| t.contains("second"));
        assert_eq!(texts.len(), 2, "each has its own file");
        for (text, about) in texts.iter().zip(["first", "second"]) {
            let lines: Vec<&str> = text.lines().collect();
            assert!(lines[0].ends_with(about), "{text}");
            assert!(
                lines.last().unwrap().ends_with("blocks 64x1 128x1"),
                "{text}"
            );
            // Nothing new is not written again and again.
            assert!(lines.len() <= 4, "{text}");
        }
    }
}
