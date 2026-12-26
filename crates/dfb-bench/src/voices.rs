//! Reading and writing sound files.

use std::path::{Path, PathBuf};

/// Mono samples between -1 and 1 and the sample rate.
pub fn read_wav(path: &Path) -> Result<(Vec<f32>, u32), hound::Error> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    let all: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let full = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / full))
                .collect::<Result<_, _>>()?
        }
    };
    let channels = usize::from(spec.channels);
    let mono = all
        .chunks_exact(channels)
        .map(|c| c.iter().sum::<f32>() / channels as f32)
        .collect();
    Ok((mono, spec.sample_rate))
}

pub fn write_wav(path: &Path, samples: &[f32], rate: u32) -> Result<(), hound::Error> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for s in samples {
        writer.write_sample(*s)?;
    }
    writer.finalize()
}

/// All WAV files of a folder, by name.
pub fn wav_files(folder: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(folder)?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<_, _>>()?;
    files.retain(|p| p.extension().is_some_and(|e| e == "wav"));
    files.sort();
    if files.is_empty() {
        let what = format!("no recordings in {}", folder.display());
        return Err(std::io::Error::new(std::io::ErrorKind::NotFound, what));
    }
    Ok(files)
}

/// The score switches the processing on two seconds into a voice and needs some
/// of it after that.
const SHORTEST_S: f32 = 3.0;

/// All recordings of a folder at the rate of the simulation.
pub fn read_clips(folder: &Path) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
    wav_files(folder)?
        .iter()
        .map(|f| {
            let (x, rate) = read_wav(f)?;
            if rate != crate::RATE as u32 {
                return Err(format!("{} has the rate {rate}", f.display()).into());
            }
            if (x.len() as f32) < SHORTEST_S * crate::RATE {
                let what = format!("{} is shorter than {SHORTEST_S} s", f.display());
                return Err(what.into());
            }
            Ok(x)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The score switches the processing on two seconds into a voice.
    #[test]
    fn a_clip_that_is_too_short_to_judge_is_an_error() {
        let folder = std::env::temp_dir().join(format!("dfb-short-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        write_wav(&folder.join("a.wav"), &[0.1; 5 * 48_000], 48_000).unwrap();
        let good = read_clips(&folder).map(|c| c.len());
        write_wav(&folder.join("b.wav"), &[0.1; 72_000], 48_000).unwrap();
        let bad = read_clips(&folder).map_err(|e| e.to_string());
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(good.unwrap(), 1);
        assert!(bad.unwrap_err().contains("b.wav"));
    }

    #[test]
    fn a_folder_without_recordings_is_an_error() {
        let folder = std::env::temp_dir().join(format!("dfb-empty-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let found = wav_files(&folder);
        std::fs::remove_dir(&folder).unwrap();
        assert!(found.is_err(), "nothing measured would count as passed");
    }

    #[test]
    fn wav_round_trip() {
        let folder = std::env::temp_dir().join(format!("dfb-wav-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let x: Vec<f32> = (0..100).map(|n| n as f32 / 100.0 - 0.5).collect();
        write_wav(&folder.join("b.wav"), &x, 48_000).unwrap();
        std::fs::write(folder.join("a.txt"), "no sound").unwrap();
        let files = wav_files(&folder).unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(read_wav(&files[0]).unwrap(), (x, 48_000));
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
