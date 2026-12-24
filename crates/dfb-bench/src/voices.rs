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

#[cfg(test)]
mod tests {
    use super::*;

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
