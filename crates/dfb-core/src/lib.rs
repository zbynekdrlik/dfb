//! Lets only the voice through a microphone channel.

mod stft;

pub use stft::{Fault, FrameGain, Stft, analysis_window, synthesis_window};
