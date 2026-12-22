use clap::{Parser, Subcommand};
use dfb_bench::{
    HOP,
    closed_loop::{ClosedLoop, Nothing, Processor},
    filter::VoiceFilter,
    notch::NotchBank,
    room::read_bank,
    score::{Case, Report, report},
    voices::{read_wav, wav_files, write_wav},
};
use std::{error::Error, path::PathBuf};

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
        /// `none`, `notch` or `net:<weights>`.
        #[arg(long)]
        processor: String,
        /// The microphone walks to its second place during each run.
        #[arg(long)]
        moving: bool,
        /// Only the first cases.
        #[arg(long)]
        limit: Option<usize>,
        /// Where every single score goes.
        #[arg(long)]
        json: Option<PathBuf>,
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
        /// Weights of a network to put into the loop.
        #[arg(long)]
        net: Option<PathBuf>,
        source: PathBuf,
        out: PathBuf,
    },
}

type Make = Box<dyn Fn() -> Box<dyn Processor> + Sync>;

/// A maker of processors and the delay they add, in samples.
fn processor(name: &str) -> Result<(Make, usize), Box<dyn Error>> {
    match name.split_once(':') {
        None if name == "none" => Ok((Box::new(|| Box::new(Nothing)), 0)),
        None if name == "notch" => Ok((Box::new(|| Box::<NotchBank>::default()), 0)),
        Some(("net", path)) => {
            let weights = std::fs::read(path)?;
            VoiceFilter::new(&weights)?;
            let make = move || -> Box<dyn Processor> {
                Box::new(VoiceFilter::new(&weights).expect("the same weights loaded before"))
            };
            Ok((Box::new(make), HOP))
        }
        _ => Err(format!("unknown processor `{name}`").into()),
    }
}

fn print(name: &str, r: &Report) {
    println!(
        "{name}: {} cases | useful {:+.1} dB (worst tenth {:+.1}) | ringing point {:+.1} dB | \
         voice lost there {:.1}, at normal gain {:.1}, 6 dB louder {:.1} dB",
        r.cases,
        r.useful_db,
        r.useful_db_worst_tenth,
        r.gain_db,
        r.voice_lost_db,
        r.voice_lost_normal_db,
        r.voice_lost_louder_db
    );
}

fn main() -> Result<(), Box<dyn Error>> {
    match Args::parse().command {
        Command::Score {
            rooms,
            voices,
            processor: name,
            moving,
            limit,
            json,
        } => {
            let bank = read_bank(&rooms)?;
            let mut clips = Vec::new();
            for f in wav_files(&voices)? {
                let (x, rate) = read_wav(&f)?;
                if rate != dfb_bench::RATE as u32 {
                    return Err(format!("{} has the rate {rate}", f.display()).into());
                }
                clips.push(x);
            }
            let count = bank.len().min(clips.len()).min(limit.unwrap_or(usize::MAX));
            if count == 0 {
                return Err("no rooms or no voices".into());
            }
            // Delays of 4 to 25 ms and three voice levels, mixed so that no two
            // properties go together.
            let cases: Vec<Case> = (0..count)
                .map(|k| Case {
                    room: &bank[k],
                    voice: &clips[k],
                    delay: 192 + (k * 389) % 1009,
                    level_db: [-50.0, -44.0, -38.0][(k * 7 + k / 3) % 3],
                    moving,
                })
                .collect();
            let (make, delay) = processor(&name)?;
            let result = report(&cases, make, delay);
            print(&name, &result);
            if let Some(path) = json {
                std::fs::write(path, serde_json::to_string_pretty(&result)?)?;
            }
        }
        Command::Loop {
            rooms,
            room,
            delay,
            gain,
            moving,
            net,
            source,
            out,
        } => {
            let bank = read_bank(&rooms)?;
            let room = bank.get(room).ok_or("no such room")?;
            let (x, rate) = read_wav(&source)?;
            let mut p: Box<dyn Processor> = match net {
                Some(path) => Box::new(VoiceFilter::new(&std::fs::read(path)?)?),
                None => Box::new(Nothing),
            };
            let run = ClosedLoop::new(room, delay, gain, moving).run(&x, p.as_mut());
            write_wav(&out, &run.mic, rate)?;
        }
    }
    Ok(())
}
