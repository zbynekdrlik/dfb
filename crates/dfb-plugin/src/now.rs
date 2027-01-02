//! Says once a second in one small file what the module does just now, for a program that shows it to the engineer. A
//! module that is switched on and does nothing looks like one that works.

use crate::{
    beat::Beat,
    channel::SOUND,
    log::seconds,
    watch::{KNOWN, Moment, Watch},
};
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

const EVERY: Duration = Duration::from_secs(1);
/// So many times in a row it could not be written. Once alone somebody may just be reading it.
const FAILS: u32 = 10;

/// Where the file goes: `DFB_LOG_DIR`, or the place that every user of the computer can read, or beside the log.
pub fn folder() -> Option<PathBuf> {
    let of = |name: &str| std::env::var_os(name).map(PathBuf::from);
    of("DFB_LOG_DIR")
        .or_else(|| of("ProgramData").map(|p| p.join("dfb")))
        .or_else(crate::log::folder)
}

/// One file for each microphone, or they would write over each other: `now-2.json` for the second one, `now.json` as
/// long as nobody said which one it is.
fn file(microphone: u32) -> String {
    match microphone {
        0 => "now.json".to_string(),
        number => format!("now-{number}.json"),
    }
}

/// Ends with the module. The file stays, and whoever reads it sees by its time that nothing runs.
pub struct Now {
    _beat: Beat,
}

impl Now {
    pub fn start(folder: &Path, watch: Arc<Watch>) -> io::Result<Self> {
        Self::every(EVERY, folder, watch)
    }

    pub(crate) fn every(time: Duration, folder: &Path, watch: Arc<Watch>) -> io::Result<Self> {
        fs::create_dir_all(folder)?;
        let folder = folder.to_path_buf();
        let mut failed = 0;
        let beat = Beat::start("dfb now", time, move || {
            let moment = watch.moment();
            if moment.steps > 0 {
                let name = file(moment.microphone);
                let (new, path) = (folder.join(format!("{name}.new")), folder.join(name));
                // Under another name first, so that nobody reads half of it. When it fails the next one will do.
                let written = fs::write(&new, says(&moment, seconds()))
                    .and_then(|()| fs::rename(&new, &path));
                failed = if written.is_ok() { 0 } else { failed + 1 };
                if let (FAILS, Err(e)) = (failed, written) {
                    watch.trouble(not_shown(&path, &e));
                }
            }
        })?;
        Ok(Self { _beat: beat })
    }
}

/// For the log. On Windows it is most often a file that another account made, which this one may not replace.
pub fn not_shown(path: &Path, why: &io::Error) -> String {
    format!(
        "THE STATE IS NOT SHOWN, {} cannot be written: {why}",
        path.display()
    )
}

/// `off`: it is switched off. `waits`: the PA is silent, or the microphone is and the hall is not known yet. `looks`: both are heard and the hall is
/// not known yet. `knows`: it is, and what comes back from it is taken away.
fn says(now: &Moment, at: f64) -> String {
    let state = if now.off {
        "off"
    } else if now.pa <= SOUND {
        "waits"
    } else if now.believed >= KNOWN {
        "knows"
    } else if now.mic > SOUND {
        "looks"
    } else {
        "waits"
    };
    // Switched off it goes out lower, and that is nothing that was taken away.
    let takes = if !now.off && now.mic > SOUND && now.out > 0.0 {
        (10.0 * (now.mic / now.out).log10()).max(0.0)
    } else {
        0.0
    };
    format!(
        "{{\"at\": {at:.1}, \"state\": \"{state}\", \"takes_db\": {takes:.1}, \"howls\": {}, \"fault\": {}, \"muted\": {}}}\n",
        now.howls,
        now.faults > 0,
        now.muted
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::channel::Channel;
    use dfb_core::Network;

    const MOMENT: Moment = Moment {
        steps: 750,
        mic: 2.0,
        out: 1.0,
        pa: 1.0,
        believed: 1.0,
        howls: 0,
        faults: 0,
        off: false,
        muted: false,
        microphone: 0,
    };

    fn state(now: Moment) -> String {
        let text = says(&now, 0.0);
        text.split('"').nth(5).unwrap().to_string()
    }

    #[test]
    fn it_tells_waiting_and_looking_from_working() {
        assert_eq!(state(MOMENT), "knows");
        assert_eq!(
            state(Moment {
                believed: 0.2,
                ..MOMENT
            }),
            "looks"
        );
        let silent = Moment { pa: 0.0, ..MOMENT };
        assert_eq!(state(silent), "waits", "whatever it made of its own output");
        let off = Moment {
            mic: 0.0,
            out: 0.0,
            ..MOMENT
        };
        assert_eq!(
            state(off),
            "knows",
            "the hall is not forgotten when a microphone is muted"
        );
        assert_eq!(
            state(Moment {
                believed: 0.0,
                ..off
            }),
            "waits"
        );
    }

    #[test]
    fn the_whole_line() {
        let now = Moment {
            howls: 2,
            faults: 1,
            ..MOMENT
        };
        let line = r#"{"at": 1798711200.1, "state": "knows", "takes_db": 3.0, "howls": 2, "fault": true, "muted": false}"#;
        assert_eq!(says(&now, 1_798_711_200.12), format!("{line}\n"));
        let louder = Moment { out: 4.0, ..MOMENT };
        assert!(says(&louder, 0.0).contains("\"takes_db\": 0.0,"));
        let muted = Moment {
            muted: true,
            ..MOMENT
        };
        assert!(says(&muted, 0.0).contains("\"muted\": true"));
    }

    /// The hiss of a converter is no PA that plays, and none of a microphone that is open.
    #[test]
    fn a_hiss_is_nothing_that_is_heard() {
        let watch = Watch::default();
        let hiss = 1e-10 * 48_000.0;
        let now = |mic: f32, pa: f32| {
            watch.block(48_000);
            watch.levels(mic, 0.0, mic);
            watch.pa(pa, None);
            watch.step(Duration::from_micros(200));
            state(watch.moment())
        };
        assert_eq!(now(10.0, 10.0), "looks");
        assert_eq!(now(10.0, hiss), "waits", "the PA is muted");
        assert_eq!(now(hiss, 10.0), "waits", "the microphone is off");
    }

    /// Switched off the microphone goes out lower. That is nothing that the module takes away.
    #[test]
    fn switched_off_it_says_so() {
        let net = Network::load(include_bytes!("../../../models/voice.dfnn")).unwrap();
        let watch = Arc::new(Watch::default());
        let mut channel = Channel::new(48_000.0, net, watch.clone()).unwrap();
        let mut now = |amount: f32, off: bool| {
            channel.set(amount, off, 12.0);
            for k in 0..200 {
                let mut sound: Vec<f32> = (0..64)
                    .map(|n| 0.1 * (0.07 * (64 * k + n) as f32).sin())
                    .collect();
                let pa = sound.clone();
                channel.run(&mut sound, &pa);
            }
            says(&watch.moment(), 0.0)
        };
        assert!(!now(1.0, false).contains("\"off\""));
        for (amount, off) in [(1.0, true), (0.0, false)] {
            now(amount, off);
            let text = now(amount, off);
            assert!(
                text.contains("\"state\": \"off\", \"takes_db\": 0.0"),
                "{text}"
            );
        }
        assert!(!now(1.0, false).contains("\"off\""));
    }

    #[test]
    fn the_file_follows_the_sound_and_stays_as_it_is_without_any() {
        let folder = std::env::temp_dir().join(format!("dfb-now-{}", std::process::id()));
        let watch = Arc::new(Watch::default());
        let now = Now::every(Duration::from_millis(5), &folder, watch.clone()).unwrap();
        let read = || fs::read_to_string(folder.join("now.json")).unwrap_or_default();
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(read(), "", "nothing was heard yet");
        let began = std::time::Instant::now();
        while !read().contains("\"looks\"") {
            assert!(began.elapsed() < Duration::from_secs(20), "{}", read());
            watch.levels(1.0, 0.0, 1.0);
            watch.pa(1.0, None);
            watch.step(Duration::from_micros(200));
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(now);
        assert!(read().ends_with("}\n"));
        assert!(!folder.join("now.json.new").exists());
        fs::remove_dir_all(&folder).unwrap();
    }

    /// Four microphones in one hall, and the mixer shows each by itself.
    #[test]
    fn every_microphone_has_a_file_of_its_own() {
        let folder = std::env::temp_dir().join(format!("dfb-now-four-{}", std::process::id()));
        let watches = [(); 4].map(|_| Arc::new(Watch::default()));
        let every = Duration::from_millis(5);
        let all: Vec<Now> = (watches.iter())
            .map(|w| Now::every(every, &folder, w.clone()).unwrap())
            .collect();
        let read = |n: usize| fs::read_to_string(folder.join(file(n as u32))).unwrap_or_default();
        let began = std::time::Instant::now();
        // The second one is switched off, the third one waits for the PA.
        let wanted = ["looks", "off", "waits", "looks"];
        while (1..=4).any(|n| !read(n).contains(&format!("\"{}\"", wanted[n - 1]))) {
            assert!(began.elapsed() < Duration::from_secs(20));
            for (n, watch) in (1..).zip(&watches) {
                watch.microphone(n);
                watch.off(n == 2);
                watch.levels(1.0, 0.0, 1.0);
                watch.pa(if n == 3 { 0.0 } else { 1.0 }, None);
                watch.step(Duration::from_micros(200));
            }
            std::thread::sleep(every);
        }
        drop(all);
        assert!(!folder.join("now.json").exists());
        fs::remove_dir_all(&folder).unwrap();
    }
}
