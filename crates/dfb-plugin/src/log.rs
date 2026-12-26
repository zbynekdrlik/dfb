//! Writes what the watch has counted into a file, from a thread of its own.

use crate::{again::Again, watch::Watch};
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
        let mut again = Again::default();
        let thread = std::thread::Builder::new()
            .name("dfb log".into())
            .spawn(move || {
                loop {
                    let ending = ended.recv_timeout(time) != Err(RecvTimeoutError::Timeout);
                    let now = watch.read();
                    if !now.sizes.is_empty() {
                        // A full disk must not end the sound; the next line tries again.
                        let _ = line(&mut file, &now.to_string());
                        if let Some(warning) = again.look(&now) {
                            let _ = line(&mut file, &warning);
                        }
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

    /// The warning stands right behind the look that made it necessary.
    #[test]
    fn it_warns_of_a_microphone_that_rings_again_and_again() {
        let folder = std::env::temp_dir().join(format!("dfb-again-{}", std::process::id()));
        let watch = Arc::new(Watch::default());
        let time = Duration::from_millis(5);
        let log = Log::every(time, &folder, "about", watch.clone()).unwrap();
        let read = || {
            let file = fs::read_dir(&folder).unwrap().next().unwrap().unwrap();
            fs::read_to_string(file.path()).unwrap()
        };
        let began = std::time::Instant::now();
        while !read().contains("RINGS AGAIN AND AGAIN") {
            assert!(began.elapsed() < Duration::from_secs(20), "{}", read());
            watch.howl(1000.0);
            watch.levels(1.0, 0.1, 1.0);
            watch.block(64);
            std::thread::sleep(time);
        }
        drop(log);
        let text = read();
        fs::remove_dir_all(&folder).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        let at = lines.iter().position(|l| l.contains("RINGS")).unwrap();
        assert!(lines[at].contains("looks; 1000 Hz x"), "{text}");
        assert!(lines[at - 1].contains("howls 1000 Hz"), "{text}");
    }

    /// The lines in between are all that is left when the host has crashed.
    #[test]
    fn it_writes_while_it_runs_and_a_last_line_at_the_end() {
        let folder = std::env::temp_dir().join(format!("dfb-log-{}", std::process::id()));
        let watches = [(); 2].map(|_| Arc::new(Watch::default()));
        let time = Duration::from_millis(5);
        let start =
            |about, watch: &Arc<Watch>| Log::every(time, &folder, about, watch.clone()).unwrap();
        let logs = (start("first", &watches[0]), start("second", &watches[1]));
        let read = || -> Vec<String> {
            let files = fs::read_dir(&folder).unwrap();
            let mut texts: Vec<String> = files
                .map(|f| fs::read_to_string(f.unwrap().path()).unwrap())
                .collect();
            texts.sort_by_key(|t| t.contains("second"));
            texts
        };
        watches.iter().for_each(|w| w.block(128));
        let began = std::time::Instant::now();
        while !read().iter().all(|t| t.contains("blocks 128x1")) {
            assert!(began.elapsed() < Duration::from_secs(20), "{:?}", read());
            std::thread::sleep(time);
        }
        watches.iter().for_each(|w| w.block(64));
        drop(logs);
        let texts = read();
        fs::remove_dir_all(&folder).unwrap();
        assert_eq!(texts.len(), 2, "each has its own file");
        for (text, about) in texts.iter().zip(["first", "second"]) {
            let lines: Vec<&str> = text.lines().collect();
            // Nothing new is not written again and again.
            assert_eq!(lines.len(), 3, "{text}");
            assert!(lines[0].ends_with(about), "{text}");
            assert!(lines[1].ends_with("blocks 128x1"), "{text}");
            assert!(lines[2].ends_with("blocks 64x1"), "{text}");
        }
    }
}
