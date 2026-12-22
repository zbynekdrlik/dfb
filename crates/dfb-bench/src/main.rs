use clap::{Parser, Subcommand};
use dfb_bench::{
    HOP,
    closed_loop::{ClosedLoop, Nothing, Processor},
    filter::VoiceFilter,
    notch::NotchBank,
    room::read_bank,
    score::{Case, Report, quantile, report},
    voices::{read_wav, wav_files, write_wav},
};
use dfb_core::{Network, Stft};
use std::{error::Error, path::PathBuf, time::Instant};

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
    /// Time of one step of 1.33 ms, for the 48 kHz and the 96 kHz version.
    Cpu {
        #[arg(long)]
        net: PathBuf,
        /// Seconds of sound for each version.
        #[arg(long, default_value_t = 60)]
        seconds: usize,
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
         voice lost there {:.1}, at normal gain {:.1}, 6 dB louder {:.1} dB | \
         a running howl ends after {:.1} s, {} stay",
        r.cases,
        r.useful_db,
        r.useful_db_worst_tenth,
        r.gain_db,
        r.voice_lost_db,
        r.voice_lost_normal_db,
        r.voice_lost_louder_db,
        r.stop_howl_s,
        r.howls_that_stay
    );
}

/// Milliseconds of each step on noise bursts, as in a real pause and song.
fn step_times(
    weights: &[u8],
    window: usize,
    hop: usize,
    seconds: usize,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let mut stft = Stft::new(window, hop, Network::load(weights)?);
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
        stft.process_hop(&mut block);
        times.push(start.elapsed().as_secs_f32() * 1000.0);
    }
    Ok(times)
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
        Command::Cpu { net, seconds } => {
            let weights = std::fs::read(net)?;
            for (rate, window, hop) in [(48, 1024, 64), (96, 2048, 128)] {
                let times = step_times(&weights, window, hop, seconds)?;
                let at = |share| quantile(times.iter().copied(), share);
                println!(
                    "{rate} kHz: median {:.3} ms, 99.9 % under {:.3} ms, longest {:.3} ms of 1.333 ms",
                    at(0.5),
                    at(0.999),
                    at(1.0)
                );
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
