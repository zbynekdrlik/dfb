use clap::{Parser, Subcommand};
use dfb_bench::{
    HOP, RATE,
    canceller::{Canceller, Settings},
    closed_loop::{ClosedLoop, Nothing, Processor},
    filter::{Live, PlainShift, VoiceFilter},
    from_db,
    hand::Moves,
    notch::NotchBank,
    pipe::Pipe,
    played::Played,
    quality::harm,
    rms,
    room::{Room, read_bank},
    score::{
        BEARABLE_DB, Beside, Case, Clean, LOUDER_DB, Report, band_for, clean_beside, hall_hears,
        quantile, report, today_rings_at,
    },
    short::ShortTones,
    stage::{Lost, REACHED, REACHED_WITH_FEED, lost_from_stage},
    voices::{read_clips, read_wav, wav_files, write_wav},
};
use dfb_core::{LoadError, Network, Stft};
use rayon::prelude::*;
use std::{
    error::Error,
    path::{Path, PathBuf},
    time::Instant,
};

/// How many dB louder a microphone can go before it rings.
#[derive(Parser)]
#[command(version)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Scores a processing on a bank of rooms and a folder of voices.
    Score {
        #[arg(long)]
        rooms: PathBuf,
        #[arg(long)]
        voices: PathBuf,
        /// `none`, `notch` or `net:<weights>`; `cancel+` in front adds the
        /// canceller. `live:<weights>` is what will ship, `live=3:<weights>`
        /// moves its output by 3 Hz, `quick:<weights>` is without the slow search for the way through the hall.
        #[arg(long)]
        processor: String,
        /// The microphone walks to its second place during each run.
        #[arg(long)]
        moving: bool,
        /// A folder of music that the loudspeaker plays as well.
        #[arg(long)]
        band: Option<PathBuf>,
        /// How loud the music is against the voice in the hall, dB.
        #[arg(long, default_value_t = 3.0, allow_hyphen_values = true)]
        band_db: f32,
        /// Only the first cases.
        #[arg(long)]
        limit: Option<usize>,
        /// Where every single score goes.
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// Only how much louder it gets without more whistling beside the words than
    /// today: the number that counts, in a quarter of the time of `score`.
    Clean {
        #[arg(long)]
        rooms: PathBuf,
        #[arg(long)]
        voices: PathBuf,
        #[arg(long)]
        processor: String,
        #[arg(long)]
        limit: Option<usize>,
        /// So many of the next clips of the folder are spoken or sung in the
        /// same loop first, as in a service. With none it was switched on just now.
        #[arg(long, default_value_t = 0)]
        known: usize,
        /// Another folder for those clips: a singer in a hall known from speech.
        #[arg(long, requires = "known")]
        before: Option<PathBuf>,
        /// The microphone walks to its second place while it is measured.
        #[arg(long)]
        moving: bool,
        /// The hand moves the microphone by so many centimetres all the time: 1 for a calm one, 3 for a lively
        /// one. With 0 it is on a stand, where nothing whistles at 6 to 10 kHz.
        #[arg(long, default_value_t = 0.0)]
        hand: f32,
        /// The body moves it as well, by so many centimetres there and back in 5 s: 30 for a preacher who walks
        /// around his place while he speaks. The case that counts, for there no canceller knows the high tones.
        #[arg(long, default_value_t = 0.0)]
        walk: f32,
        /// A folder of music that the PA plays as well, all clips equally loud. It is meant to be heard: only
        /// what swells beside the voice and the music counts.
        #[arg(long)]
        band: Option<PathBuf>,
        /// How far the music that comes back is below the voice at the microphone, dB.
        #[arg(
            long,
            requires = "band",
            default_value_t = 10.0,
            allow_hyphen_values = true
        )]
        music: f32,
        /// Nobody speaks before: for as long as the `known` clips take there is only the music.
        #[arg(long, requires_all = ["band", "known"], conflicts_with = "before")]
        before_music: bool,
        /// The music also comes straight from the stage, as loud, from so many metres away.
        #[arg(long, requires = "band")]
        stage: Option<f32>,
        /// The canceller gets all that the PA plays, not only its own output, and expects nothing sooner than
        /// 10 ms before the first sound of the PA. For `live`, `quick` and `bare`.
        #[arg(long)]
        feed: bool,
    },
    /// Writes what the hall hears without and with a processing: at today's
    /// working gain, and some decibels above the point where it rings today.
    Listen {
        #[arg(long)]
        rooms: PathBuf,
        #[arg(long)]
        voices: PathBuf,
        #[arg(long)]
        processor: String,
        /// Numbers of the cases, as in the score.
        #[arg(long, value_delimiter = ',')]
        cases: Vec<usize>,
        /// Decibels above today's ringing point.
        #[arg(long, default_value_t = 3.0)]
        louder: f32,
        /// As in `clean`.
        #[arg(long, default_value_t = 0)]
        known: usize,
        /// As in `clean`.
        #[arg(long, requires = "known")]
        before: Option<PathBuf>,
        out: PathBuf,
    },
    /// Time of one step of 1.33 ms, for the 48 kHz and the 96 kHz version.
    Cpu {
        /// `net:<weights>` and `live:<weights>` are also timed at 96 kHz, the slow search of `live` by itself.
        #[arg(long)]
        processor: String,
        /// Seconds of sound for each version.
        #[arg(long, default_value_t = 60)]
        seconds: usize,
    },
    /// Sends a recording through a processing, without any loop.
    Process {
        #[arg(long)]
        processor: String,
        source: PathBuf,
        out: PathBuf,
    },
    /// What a processing does to recordings that need none. Fails when one of
    /// them is changed by more than the ear lets pass.
    ///
    /// With a hall: how much it takes of sound that comes from the stage and that the PA plays too. Fails when
    /// that is more than the module took when this was first measured.
    Harm {
        #[arg(long)]
        processor: String,
        /// Halls and voices as in `clean`. Each recording is then played on the stage and by the PA.
        #[arg(long, requires = "voices")]
        rooms: Option<PathBuf>,
        #[arg(long, requires = "rooms")]
        voices: Option<PathBuf>,
        /// As in `clean`.
        #[arg(long, requires = "rooms")]
        feed: bool,
        folder: PathBuf,
    },
    /// Runs one loop and writes what the microphone hears.
    Loop {
        #[arg(long)]
        rooms: PathBuf,
        #[arg(long, default_value_t = 0)]
        room: usize,
        #[arg(long)]
        delay: usize,
        #[arg(long, allow_hyphen_values = true)]
        gain: f32,
        #[arg(long)]
        moving: bool,
        /// What the PA plays beside the microphone, as loud as it is.
        #[arg(long)]
        music: Option<PathBuf>,
        /// The canceller hears all that the PA plays, and no loudspeaker sooner than so many samples later.
        #[arg(long)]
        feed: Option<usize>,
        /// What to put into the channel, as in the score.
        #[arg(long, default_value = "none")]
        processor: String,
        source: PathBuf,
        out: PathBuf,
    },
}

type Make = Box<dyn Fn() -> Box<dyn Processor> + Sync>;

/// What belongs to the module around the network.
#[derive(Clone, Copy)]
struct Parts {
    shift_hz: f32,
    /// Howls are cut out.
    cut: bool,
    /// The slow search for the way through the hall runs beside it.
    search: bool,
    /// Everything is turned down where the hall answers louder than this, dB.
    ride_db: Option<f32>,
}

/// `live` is all of it, `quick` is without the slow search, and `bare` without the cuts as well, as the training sees
/// it. `=<hertz>` behind the name moves the output. `ride=<dB>` is `live` that turns everything down where the hall
/// answers louder than that. `None` for anything else.
fn live_kind(kind: &str) -> Option<Parts> {
    if let Some(limit) = kind.strip_prefix("ride=") {
        return Some(Parts {
            ride_db: Some(limit.parse().ok()?),
            ..live_kind("live")?
        });
    }
    let (name, shift) = kind.split_once('=').unwrap_or((kind, "0"));
    let (cut, search) = match name {
        "live" => (true, true),
        "quick" => (true, false),
        "bare" => (false, false),
        _ => return None,
    };
    Some(Parts {
        shift_hz: shift.parse().ok()?,
        cut,
        search,
        ride_db: None,
    })
}

fn live(weights: &[u8], parts: Parts) -> Result<Live, LoadError> {
    let live = Live::new(weights, parts.shift_hz, parts.cut)?;
    let live = match parts.ride_db {
        Some(limit) => live.riding(limit),
        None => live,
    };
    Ok(if parts.search { live.searching() } else { live })
}

/// A maker of processors and the delay they add, in samples.
fn processor(name: &str) -> Result<(Make, usize), Box<dyn Error>> {
    // What stands behind the colon is a path or a program, whatever is in it.
    if let Some((front, inner)) = name.split_once('+')
        && !front.contains(':')
    {
        // The kind of canceller, with `=<taps>,<stays>,<shift>` for experiments.
        let (kind, values) = front.split_once('=').unwrap_or((front, ""));
        let build: fn(&Make, Settings) -> Canceller<Box<dyn Processor>> = match kind {
            "cancel" => |make, s| Canceller::new(make(), s),
            "guided" => |make, s| Canceller::guided(make(), s),
            _ => return Err(format!("unknown processor `{name}`").into()),
        };
        let mut s = Settings::default();
        if !values.is_empty() {
            let [taps, stays, shift] = values.split(',').collect::<Vec<_>>()[..] else {
                return Err(format!("three values belong into `{front}`").into());
            };
            (s.taps, s.stays, s.shift) = (taps.parse()?, stays.parse()?, shift.parse()?);
        }
        let (make, delay) = processor(inner)?;
        return Ok((Box::new(move || Box::new(build(&make, s))), delay));
    }
    match name.split_once(':') {
        None if name == "none" => Ok((Box::new(|| Box::new(Nothing)), 0)),
        None if name == "notch" => Ok((Box::new(|| Box::<NotchBank>::default()), 0)),
        // The opponent every workstation has among its own effects.
        None if name.starts_with("shift=") => {
            let hz = name["shift=".len()..].parse()?;
            Ok((Box::new(move || Box::new(PlainShift::new(hz))), 0))
        }
        // An opponent in a program of its own, `pipe=<samples>:` when its answer comes so much later.
        Some((kind, line)) if kind == "pipe" || kind.starts_with("pipe=") => {
            let delay = match kind.split_once('=') {
                Some((_, samples)) => samples.parse()?,
                None => 0,
            };
            let line: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
            Pipe::new(line.clone()).ok_or("`pipe:` needs a program")?;
            let make = move || -> Box<dyn Processor> {
                Box::new(Pipe::new(line.clone()).expect("looked at above"))
            };
            Ok((Box::new(make), delay))
        }
        Some(("net", path)) => {
            let weights = std::fs::read(path)?;
            VoiceFilter::new(&weights)?;
            let make = move || -> Box<dyn Processor> {
                Box::new(VoiceFilter::new(&weights).expect("the same weights loaded before"))
            };
            Ok((Box::new(make), HOP))
        }
        // The canceller and a network that hears the return, as they will ship.
        Some((kind, path)) if let Some(parts) = live_kind(kind) => {
            let weights = std::fs::read(path)?;
            live(&weights, parts)?;
            let make = move || -> Box<dyn Processor> {
                Box::new(live(&weights, parts).expect("the same weights loaded before"))
            };
            Ok((Box::new(make), HOP))
        }
        _ => Err(format!("unknown processor `{name}`").into()),
    }
}

/// Values at each of [`LOUDER_DB`].
fn curve(values: &[f32]) -> String {
    let at = |(l, v): (&f32, &f32)| format!("{l:+.0}: {v:.1}");
    let all: Vec<String> = LOUDER_DB.iter().zip(values).map(at).collect();
    all.join(", ")
}

fn print(name: &str, r: &Report) {
    println!(
        "{name}: {} cases | clean {:+.1} dB (worst tenth {:+.1}) | useful {:+.1} dB (worst tenth {:+.1}) | ringing point {:+.1} dB | \
         voice lost there {:.1}, at normal gain {:.1}, 6 dB louder {:.1} dB | \
         a running howl ends after {:.1} s, {} stay, one after a jump to a louder place after {:.1} s, {} stay",
        r.cases,
        r.clean_db,
        r.clean_db_worst_tenth,
        r.useful_db,
        r.useful_db_worst_tenth,
        r.gain_db,
        r.voice_lost_db,
        r.voice_lost_normal_db,
        r.voice_lost_louder_db,
        r.stop_howl_s,
        r.howls_that_stay,
        r.stop_jump_s,
        r.jump_howls_that_stay
    );
    println!(
        "  swells beside the voice today {:.1}, with it at {}",
        r.swell_today_db,
        curve(&r.swell_db)
    );
    println!(
        "  quality today {:.1}, with it at {}",
        r.quality_today_db,
        curve(&r.quality_db)
    );
    println!(
        "  left in the pauses today {:.1} dB, with it at {} (worst tenth {})",
        r.pauses_today_db,
        curve(&r.pauses_db),
        curve(&r.pauses_db_worst_tenth)
    );
}

/// Room k with voice k. Delays of 4 to 25 ms and three voice levels, mixed so
/// that no two properties go together.
fn cases<'a>(bank: &'a [Room], clips: &'a [Vec<f32>], moving: bool) -> Vec<Case<'a>> {
    bank.iter()
        .zip(clips)
        .enumerate()
        .map(|(k, (room, voice))| Case {
            room,
            voice,
            delay: 192 + (k * 389) % 1009,
            level_db: [-50.0, -44.0, -38.0][(k * 7 + k / 3) % 3],
            moving,
            moves: Moves::default(),
            band: Vec::new(),
        })
        .collect()
}

/// Milliseconds of each step on noise bursts, as in a real pause and song. What is done `between` them does not
/// count.
fn step_times(
    hop: usize,
    seconds: usize,
    mut step: impl FnMut(&mut [f32]),
    mut between: impl FnMut(),
) -> Vec<f32> {
    let mut state = 1u32;
    let mut block = vec![0.0f32; hop];
    let steps = seconds * 750;
    let mut times = Vec::with_capacity(steps);
    for k in 0..steps {
        let size = if (k / 400).is_multiple_of(2) {
            0.05
        } else {
            1e-6
        };
        for s in &mut block {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *s = ((state >> 8) as f32 / (1 << 23) as f32 - 1.0) * size;
        }
        let start = Instant::now();
        step(&mut block);
        times.push(milliseconds(start));
        between();
    }
    times
}

fn milliseconds(since: Instant) -> f32 {
    since.elapsed().as_secs_f32() * 1000.0
}

fn recording(path: &Path) -> Result<Vec<f32>, Box<dyn Error>> {
    let (x, rate) = read_wav(path)?;
    if rate != RATE as u32 {
        return Err(format!("{} has the rate {rate}", path.display()).into());
    }
    Ok(x)
}

/// A recording through a processing without any loop, in line with the source.
fn through(p: &mut dyn Processor, x: &[f32], delay: usize) -> Vec<f32> {
    let mut y = x.to_vec();
    y.resize((x.len() + delay).next_multiple_of(HOP), 0.0);
    for block in y.as_chunks_mut::<HOP>().0 {
        p.process(block);
    }
    y[delay..delay + x.len()].to_vec()
}

/// The clips of the folder after clip `k`, again and again.
fn clips_after(clips: &[Vec<f32>], k: usize) -> impl Iterator<Item = &Vec<f32>> {
    clips.iter().cycle().skip(k + 1)
}

/// The next `count` clips of the folder after clip `k`, one after the other.
fn heard_before(clips: &[Vec<f32>], k: usize, count: usize) -> Vec<f32> {
    let next = clips_after(clips, k).take(count);
    next.flatten().copied().collect()
}

/// A maker of processors for a case. With `feed` they get what the PA plays there. Beside `music` none may shift: what
/// is left of the music is found by its phases.
fn for_case(
    make: Make,
    music: bool,
    feed: bool,
    name: &str,
) -> Result<impl Fn(&Case) -> Box<dyn Processor> + Sync, String> {
    if music && make().shift_hz() != 0.0 {
        return Err(format!(
            "`{name}` shifts, and beside music that cannot be measured"
        ));
    }
    if feed && !make().with_feed(0) {
        return Err(format!("`{name}` has no canceller that could use the feed"));
    }
    Ok(move |case: &Case| {
        let mut p = make();
        if feed {
            p.with_feed(case.pa_heard_after());
        }
        p
    })
}

/// Each recording is played in so many halls, counted from its own number. Some halls take more of everything, and with
/// one hall for each the middle of ten was 0.5 dB or 4.6, by who met whom. Never 0: the folder of the voices may be the
/// one of the recordings.
const HALLS_FURTHER: [usize; 4] = [1, 2, 4, 6];

/// Prints what each recording loses that comes from the stage and by the PA, the middle of all and the most.
fn harm_beside_the_pa(
    cases: &[Case],
    folder: &Path,
    make: impl Fn(&Case) -> Box<dyn Processor> + Sync,
    delay: usize,
    limit: &Lost,
) -> Result<(), Box<dyn Error>> {
    if cases.is_empty() {
        return Err("no rooms or no voices".into());
    }
    let recordings = read_clips(folder)?;
    let pairs: Vec<(usize, usize)> = (0..recordings.len())
        .flat_map(|k| HALLS_FURTHER.map(|further| (k, (k + further) % cases.len())))
        .collect();
    let all: Vec<Lost> = (pairs.par_iter())
        .map(|&(k, hall)| {
            let case = &cases[hall];
            lost_from_stage(case, &recordings[k], make(case).as_mut(), delay)
        })
        .collect();
    let line = |l: &Lost| {
        format!(
            "{:.1} dB lost under the voice, {:.1} dB in the pause",
            l.under_the_voice_db, l.in_the_pause_db
        )
    };
    let files = wav_files(folder)?;
    for ((k, hall), lost) in pairs.iter().zip(&all) {
        println!(
            "{} in hall {hall}: {}",
            files[*k].file_stem().unwrap_or_default().display(),
            line(lost)
        );
    }
    let at = |part| Lost {
        under_the_voice_db: quantile(all.iter().map(|l| l.under_the_voice_db), part),
        in_the_pause_db: quantile(all.iter().map(|l| l.in_the_pause_db), part),
    };
    let middle = at(0.5);
    // Eight pieces that lose nothing hide two that are gone.
    println!(
        "from the stage while the PA plays it too: {}; the most: {}",
        line(&middle),
        line(&at(1.0))
    );
    if !middle.is_within(limit) {
        return Err(format!(
            "that is more than the module has lost before: {}",
            line(limit)
        )
        .into());
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    match Args::parse().command {
        Command::Score {
            rooms,
            voices,
            processor: name,
            moving,
            band,
            band_db,
            limit,
            json,
        } => {
            let (bank, clips) = (read_bank(&rooms)?, read_clips(&voices)?);
            let mut cases = cases(&bank, &clips, moving);
            cases.truncate(limit.unwrap_or(usize::MAX));
            if let Some(folder) = band {
                let music = read_clips(&folder)?;
                for (case, music) in cases.iter_mut().zip(music.iter().cycle()) {
                    case.band = band_for(case.room, case.delay, case.level_db, music, band_db);
                }
            }
            if cases.is_empty() {
                return Err("no rooms or no voices".into());
            }
            let (make, delay) = processor(&name)?;
            let result = report(&cases, make, delay);
            print(&name, &result);
            if let Some(path) = json {
                std::fs::write(path, serde_json::to_string_pretty(&result)?)?;
            }
        }
        Command::Clean {
            rooms,
            voices,
            processor: name,
            limit,
            known,
            before,
            moving,
            hand,
            walk,
            band,
            music,
            before_music,
            stage,
            feed,
        } => {
            let (bank, clips) = (read_bank(&rooms)?, read_clips(&voices)?);
            let earlier = before.map(|folder| read_clips(&folder)).transpose()?;
            let earlier = earlier.as_ref().unwrap_or(&clips);
            let mut band = band.map(|folder| read_clips(&folder)).transpose()?;
            for clip in band.iter_mut().flatten() {
                let loud = rms(clip).max(1e-9);
                clip.iter_mut().for_each(|s| *s /= loud);
            }
            let mut cases = cases(&bank, &clips, moving);
            cases.truncate(limit.unwrap_or(usize::MAX));
            let moves = Moves {
                hand_cm: hand,
                walk_cm: walk,
            };
            cases.iter_mut().for_each(|c| c.moves = moves);
            let (make, delay) = processor(&name)?;
            let make = for_case(make, band.is_some(), feed, &name)?;
            let all: Vec<_> = cases
                .par_iter()
                .enumerate()
                .map(|(k, c)| {
                    let mut before = heard_before(earlier, k, known);
                    if before_music {
                        before.fill(0.0);
                    }
                    let played = band.as_ref().map(|band| {
                        // None of the clips that are spoken, in case both folders are the same.
                        let sound = clips_after(band, k + known).flatten().copied();
                        Played::new(c, before.len(), sound, -music, stage)
                    });
                    clean_beside(c, &before, played.as_ref(), make(c).as_mut(), delay)
                })
                .collect();
            let hangs = |b: &Beside| b.hangs_db.unwrap_or(f32::NAN);
            for (k, c) in all.iter().enumerate() {
                let swells: Vec<f32> = c.with.iter().map(|b| b.swell_db).collect();
                println!(
                    "{k:3} {:+6.1} dB, swells {:.1} today, with it at {}",
                    c.louder_db,
                    c.today.swell_db,
                    curve(&swells)
                );
            }
            let louder = |c: &Clean, b: &Beside| b.hall_db - c.today.hall_db;
            for (k, c) in all.iter().enumerate() {
                let with: Vec<f32> = c.with.iter().map(|b| louder(c, b)).collect();
                println!(
                    "{k:3} voice in the hall against today, with it at {}",
                    curve(&with)
                );
            }
            for (k, c) in all.iter().enumerate() {
                let of = |b: &Beside| format!("{:.0} dB at {:.0} Hz", b.whistle.db, b.whistle.hz);
                let with: Vec<String> = c.with.iter().map(of).collect();
                println!(
                    "{k:3} loudest tone {} today, with it {}",
                    of(&c.today),
                    with.join(", ")
                );
            }
            // With music nobody can say what hangs behind the words.
            for (k, c) in all.iter().enumerate().filter(|_| band.is_none()) {
                let behind: Vec<f32> = c.with.iter().map(hangs).collect();
                println!(
                    "{k:3} hangs {:.1} today, with it at {}",
                    hangs(&c.today),
                    curve(&behind)
                );
            }
            let short =
                |b: &Beside| (b.short.as_ref()).map_or(f32::NAN, ShortTones::in_ten_seconds);
            for (k, c) in all.iter().enumerate().filter(|_| band.is_none()) {
                let with: Vec<f32> = c.with.iter().map(short).collect();
                println!(
                    "{k:3} short tones in 10 s {:.1} today, with it at {}",
                    short(&c.today),
                    curve(&with)
                );
            }
            let middle = |of: &dyn Fn(&Clean) -> f32| {
                quantile(all.iter().map(of).filter(|v| v.is_finite()), 0.5)
            };
            let curves = |of: &dyn Fn(&Beside) -> f32| -> Vec<f32> {
                (0..LOUDER_DB.len())
                    .map(|k| middle(&|c| of(&c.with[k])))
                    .collect()
            };
            if band.is_none() {
                println!(
                    "behind the words 200 to 800 Hz against the words: {:.1} dB today, with it at {}",
                    middle(&|c| hangs(&c.today)),
                    curve(&curves(&hangs))
                );
                // Most cases have none, so the mean and not the middle one.
                let mean = |of: &dyn Fn(&Clean) -> f32| {
                    all.iter().map(of).sum::<f32>() / all.len().max(1) as f32
                };
                let with: Vec<f32> = (0..LOUDER_DB.len())
                    .map(|k| mean(&|c| short(&c.with[k])))
                    .collect();
                println!(
                    "short tones above 1.2 kHz that the voice does not have, in 10 s of speech: {:.1} today, with it at {}",
                    mean(&|c| short(&c.today)),
                    curve(&with)
                );
            }
            let loudest = |of: &dyn Fn(&Clean) -> f32| quantile(all.iter().map(of), 0.9);
            let with: Vec<f32> = (0..LOUDER_DB.len())
                .map(|k| middle(&|c| louder(c, &c.with[k])))
                .collect();
            let missing = |b: &Beside| b.dented.map_or(f32::NAN, |d| 100.0 * d);
            println!(
                "parts of the voice more than 3 dB quieter for a moment, %: with it at {}",
                curve(&curves(&missing))
            );
            println!(
                "voice in the hall against today: with it at {}",
                curve(&with)
            );
            println!(
                "a tone that stands for 0.25 s, against what hides it, worst tenth: {:.1} dB today, with it at {}",
                loudest(&|c| c.today.whistle.db),
                curve(
                    &(0..LOUDER_DB.len())
                        .map(|k| loudest(&|c| c.with[k].whistle.db))
                        .collect::<Vec<_>>()
                )
            );
            println!(
                "up to {BEARABLE_DB:.1} dB beside the words: {:+.1} dB (worst tenth {:+.1}, worst {:+.1})",
                middle(&|c| c.bearable_db),
                quantile(all.iter().map(|c| c.bearable_db), 0.1),
                quantile(all.iter().map(|c| c.bearable_db), 0.0),
            );
            println!(
                "{name}: {} cases | clean {:+.1} dB (worst tenth {:+.1}) | swells {:.1} today, with it at {}",
                all.len(),
                quantile(all.iter().map(|c| c.louder_db), 0.5),
                quantile(all.iter().map(|c| c.louder_db), 0.1),
                middle(&|c| c.today.swell_db),
                curve(&curves(&|b| b.swell_db))
            );
        }
        Command::Listen {
            rooms,
            voices,
            processor: name,
            cases: chosen,
            louder,
            known,
            before,
            out,
        } => {
            let (bank, clips) = (read_bank(&rooms)?, read_clips(&voices)?);
            let earlier = before.map(|folder| read_clips(&folder)).transpose()?;
            let earlier = earlier.as_ref().unwrap_or(&clips);
            let cases = cases(&bank, &clips, false);
            let make = processor(&name)?.0;
            std::fs::create_dir_all(&out)?;
            for k in chosen {
                let case = cases.get(k).ok_or("no such case")?;
                let today = today_rings_at(case);
                let before = heard_before(earlier, k, known);
                // Every file at the same loudness and never limited: the point
                // is how the voice sounds. The names say how loud it was.
                let write = |what: &str, x: Vec<f32>| {
                    let factor = from_db(-26.0) / rms(&x).max(1e-9);
                    let x: Vec<f32> = x.iter().map(|s| s * factor).collect();
                    write_wav(&out.join(format!("{k:03}-{what}.wav")), &x, RATE as u32)
                };
                let normal = hall_hears(case, &[], today - 6.0, &mut Nothing);
                write("1-normal-today", normal)?;
                write(
                    "2-normal-dfb",
                    hall_hears(case, &before, today - 6.0, make().as_mut()),
                )?;
                write(
                    "3-louder-today",
                    hall_hears(case, &[], today + louder, &mut Nothing),
                )?;
                write(
                    "4-louder-dfb",
                    hall_hears(case, &before, today + louder, make().as_mut()),
                )?;
            }
        }
        Command::Cpu {
            processor: name,
            seconds,
        } => {
            let print = |rate: usize, times: &[f32]| {
                let at = |share| quantile(times.iter().copied(), share);
                println!(
                    "{rate} kHz: mean {:.3} ms, median {:.3} ms, 99 % under {:.3} ms, 99.9 % under {:.3} ms, longest {:.3} ms of 1.333 ms",
                    times.iter().sum::<f32>() / times.len() as f32,
                    at(0.5),
                    at(0.99),
                    at(0.999),
                    at(1.0)
                );
            };
            let (kind, weights) = name.split_once(':').unwrap_or_default();
            if let Some(parts) = live_kind(kind) {
                let weights = std::fs::read(weights)?;
                for times in [1, 2] {
                    let hop = times * HOP;
                    let net = Network::load(&weights)?;
                    let mut live = dfb_core::Canceller::new(16 * hop, hop, net);
                    live.shift(parts.shift_hz);
                    live.cut_howls(parts.cut);
                    let mut search = parts.search.then(|| live.search());
                    let mut searches = Vec::new();
                    let step = |b: &mut [f32]| {
                        let _ = live.process_hop(b);
                    };
                    let took = step_times(hop, seconds, step, || {
                        let start = Instant::now();
                        if search.as_mut().is_some_and(|search| search.work()) {
                            searches.push(milliseconds(start));
                        }
                    });
                    print(48 * times, &took);
                    if parts.search {
                        let at = |share| quantile(searches.iter().copied(), share);
                        println!(
                            "  beside it, once every 128 ms: median {:.1} ms, longest {:.1} ms",
                            at(0.5),
                            at(1.0)
                        );
                    }
                }
                return Ok(());
            }
            let mut p = processor(&name)?.0();
            print(48, &step_times(HOP, seconds, |b| p.process(b), || ()));
            if kind == "net" {
                let net = Network::load(&std::fs::read(weights)?)?;
                let mut stft = Stft::new(2048, 2 * HOP, net);
                let step = |b: &mut [f32]| {
                    let _ = stft.process_hop(b);
                };
                print(96, &step_times(2 * HOP, seconds, step, || ()));
            }
        }
        Command::Process {
            processor: name,
            source,
            out,
        } => {
            let x = recording(&source)?;
            let (make, delay) = processor(&name)?;
            write_wav(&out, &through(make().as_mut(), &x, delay), RATE as u32)?;
        }
        Command::Harm {
            processor: name,
            rooms,
            voices,
            feed,
            folder,
        } => {
            let (make, delay) = processor(&name)?;
            if let (Some(rooms), Some(voices)) = (rooms, voices) {
                let (bank, clips) = (read_bank(&rooms)?, read_clips(&voices)?);
                let make = for_case(make, true, feed, &name)?;
                let limit = if feed { &REACHED_WITH_FEED } else { &REACHED };
                let cases = cases(&bank, &clips, false);
                return harm_beside_the_pa(&cases, &folder, make, delay, limit);
            }
            let mut too_much = 0;
            for file in wav_files(&folder)? {
                let x = recording(&file)?;
                let h = harm(&x, &through(make().as_mut(), &x, delay), 0);
                too_much += usize::from(!h.is_small());
                println!(
                    "{}: voice {:+.1} dB, pauses {:+.1} dB, quality {:.1}{}",
                    file.file_stem().unwrap_or_default().display(),
                    h.voice_db,
                    h.pauses_db,
                    h.quality_db,
                    if h.is_small() { "" } else { "  <- too much" }
                );
            }
            if too_much > 0 {
                return Err(format!("{too_much} recordings are changed too much").into());
            }
        }
        Command::Loop {
            rooms,
            room,
            delay,
            gain,
            moving,
            music,
            feed,
            processor: name,
            source,
            out,
        } => {
            let bank = read_bank(&rooms)?;
            let room = bank.get(room).ok_or("no such room")?;
            let (x, rate) = read_wav(&source)?;
            let music = music.map(|m| read_wav(&m)).transpose()?;
            let music = music.map_or(Vec::new(), |(m, _)| m);
            let mut p = processor(&name)?.0();
            if let Some(after) = feed
                && !p.with_feed(after)
            {
                return Err(format!("`{name}` has no canceller that could use the feed").into());
            }
            let run = ClosedLoop::new(room, delay, gain, moving)
                .with_band(&music)
                .run(&x, p.as_mut());
            write_wav(&out, &run.mic, rate)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_was_heard_before_is_never_the_clip_itself_and_may_come_from_another_folder() {
        let clips = [vec![0.0], vec![1.0], vec![2.0]];
        assert_eq!(heard_before(&clips, 1, 2), [2.0, 0.0]);
        // More cases than the other folder has clips.
        assert_eq!(heard_before(&clips[..2], 5, 2), [0.0, 1.0]);

        let line = "bench clean --rooms r --voices sung --processor none";
        let parsed = |more: &str| Args::try_parse_from(format!("{line}{more}").split(' '));
        let Command::Clean { known, before, .. } =
            parsed(" --known 2 --before said").unwrap().command
        else {
            panic!("not `clean`");
        };
        assert_eq!((known, before), (2, Some(PathBuf::from("said"))));
        // Alone it would measure a hall nobody has heard.
        assert!(parsed(" --before said").is_err());
    }

    #[test]
    fn what_belongs_to_the_music_is_refused_without_it() {
        let parsed = |line: &str| Args::try_parse_from(format!("bench {line}").split(' '));
        let clean = |more: &str| {
            let line = "clean --rooms r --voices v --processor none";
            parsed(&format!("{line}{more}"))
        };
        for more in [" --music 10", " --stage 1.5", " --known 2 --before-music"] {
            assert!(clean(more).is_err(), "{more}");
            assert!(clean(&format!("{more} --band m")).is_ok(), "{more}");
        }
        assert!(clean(" --band m --before-music").is_err(), "for how long?");
        assert!(clean(" --band m --known 2 --before-music --before b").is_err());
        assert!(parsed("harm --processor none --rooms r --voices v --feed f").is_ok());
        assert!(parsed("harm --processor none --rooms r f").is_err());
        assert!(parsed("harm --processor none --feed f").is_err());
    }

    #[test]
    fn a_processing_without_a_canceller_gets_no_feed() {
        let make = |feed| for_case(processor("none").unwrap().0, true, feed, "none");
        assert!(make(false).is_ok());
        assert!(make(true).is_err());
    }

    #[test]
    fn another_program_is_told_how_late_it_is() {
        let delay = |name: &str| processor(name).map(|(_, delay)| delay).ok();
        assert_eq!(delay("pipe:cat"), Some(0));
        assert_eq!(delay("pipe=480:cat"), Some(480));
        assert_eq!(delay("pipe=480:c++/cat -u"), Some(480));
        assert_eq!(delay("pipe=x:cat"), None);
    }

    #[test]
    fn what_turns_down_is_all_that_ships_and_that() {
        let ride = live_kind("ride=-2.5").unwrap();
        assert!(ride.cut && ride.search);
        assert_eq!((ride.ride_db, ride.shift_hz), (Some(-2.5), 0.0));
        assert_eq!(live_kind("live").unwrap().ride_db, None);
        assert!(live_kind("ride").is_none() && live_kind("ride=x").is_none());
    }

    #[test]
    fn a_shift_is_not_measured_beside_music() {
        let make = |music| for_case(processor("shift=3").unwrap().0, music, false, "shift=3");
        assert!(make(false).is_ok());
        assert!(make(true).is_err());
    }
}
