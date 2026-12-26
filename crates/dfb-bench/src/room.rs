//! The room bank: impulse responses loudspeaker -> microphone, made by
//! `training/dfbtrain/rooms.py`.

use std::{fmt, fs, io, path::Path};

const MAGIC: &[u8; 5] = b"DFIR1";
const HEADER: usize = 5 + 4 * 4;

/// One room with at least two microphone places, in the order a performer
/// would walk them.
#[derive(Clone, Debug, PartialEq)]
pub struct Room {
    pub places: Vec<Vec<f32>>,
}

impl Room {
    /// Where the microphone starts, or stays.
    pub fn start(&self) -> &[f32] {
        &self.places[0]
    }
}

/// When a loudspeaker is first heard at a place: the first sample within 30 dB of the loudest one.
pub fn first_sound(place: &[f32]) -> usize {
    let loudest = place.iter().fold(0.0, |a: f32, h| a.max(h.abs()));
    let heard = |h: &f32| h.abs() > 0.03 * loudest;
    place.iter().position(heard).unwrap_or(place.len())
}

#[derive(Debug)]
pub enum BankError {
    Io(io::Error),
    Format(String),
}

impl fmt::Display for BankError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "room bank: {e}"),
            Self::Format(m) => write!(f, "room bank: {m}"),
        }
    }
}

impl std::error::Error for BankError {}

pub fn read_bank(path: &Path) -> Result<Vec<Room>, BankError> {
    parse_bank(&fs::read(path).map_err(BankError::Io)?)
}

pub fn parse_bank(bytes: &[u8]) -> Result<Vec<Room>, BankError> {
    if bytes.len() < HEADER || &bytes[..5] != MAGIC {
        return Err(BankError::Format("not a DFIR1 file".into()));
    }
    let field = |i: usize| {
        let at = 5 + 4 * i;
        u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as usize
    };
    let (rate, count, taps, places) = (field(0), field(1), field(2), field(3));
    if rate != crate::RATE as usize || places < 2 {
        return Err(BankError::Format(format!("rate {rate}, {places} places")));
    }
    let wanted = count
        .checked_mul(taps)
        .and_then(|n| n.checked_mul(places * 4))
        .and_then(|n| n.checked_add(HEADER));
    if wanted != Some(bytes.len()) || taps == 0 {
        return Err(BankError::Format(format!(
            "{} bytes do not hold {count} rooms of {taps} samples",
            bytes.len()
        )));
    }
    let (words, _) = bytes[HEADER..].as_chunks::<4>();
    let samples: Vec<f32> = words.iter().map(|c| f32::from_le_bytes(*c)).collect();
    Ok(samples
        .chunks_exact(taps * places)
        .map(|r| Room {
            places: r.chunks_exact(taps).map(<[f32]>::to_vec).collect(),
        })
        .collect())
}

pub fn bank_bytes(rooms: &[Room]) -> Vec<u8> {
    let (places, taps) = rooms
        .first()
        .map_or((2, 0), |r| (r.places.len(), r.start().len()));
    let mut out = MAGIC.to_vec();
    for v in [crate::RATE as usize, rooms.len(), taps, places].map(|v| v as u32) {
        out.extend(v.to_le_bytes());
    }
    for s in rooms.iter().flat_map(|r| &r.places).flatten() {
        out.extend(s.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rooms() -> Vec<Room> {
        vec![
            Room {
                places: vec![vec![0.5, -0.25, 0.0], vec![1.0, 2.0, 3.0], vec![0.0; 3]],
            };
            2
        ]
    }

    #[test]
    fn bank_round_trip() {
        assert_eq!(parse_bank(&bank_bytes(&rooms())).unwrap(), rooms());
    }

    #[test]
    fn the_first_sound_is_not_the_noise_before_it() {
        assert_eq!(first_sound(&[0.0, 0.01, -0.02, -0.1, 1.0, 0.3]), 3);
        assert_eq!(first_sound(&[0.0; 5]), 5, "never");
    }

    #[test]
    fn a_damaged_bank_is_refused() {
        let good = bank_bytes(&rooms());
        assert!(parse_bank(&good[..good.len() - 1]).is_err());
        assert!(parse_bank(b"RIFF").is_err());
        let mut other_rate = good.clone();
        other_rate[5..9].copy_from_slice(&44_100u32.to_le_bytes());
        assert!(parse_bank(&other_rate).is_err());
    }
}
