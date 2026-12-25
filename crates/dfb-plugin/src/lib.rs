//! The voice filter as a VST3 plug-in for one microphone. This file is all that knows the framework; what it
//! does with the sound stands in the modules.

pub mod channel;
pub mod log;
pub mod steps;
pub mod watch;

use channel::Channel;
use log::Log;
use nice_plug::prelude::*;
use std::sync::Arc;
use watch::Watch;

/// Trained on public voices only, see `models/README.md`.
const WEIGHTS: &[u8] = include_bytes!("../../../models/voice.dfnn");

#[derive(Default)]
pub struct Dfb {
    settings: Arc<Settings>,
    channel: Option<Channel>,
    /// Both channels of a track as one.
    mono: Vec<f32>,
    log: Option<Log>,
}

#[derive(Params)]
struct Settings {
    #[id = "amount"]
    amount: FloatParam,
    #[id = "off"]
    off: BoolParam,
    #[id = "drop"]
    drop: FloatParam,
}

impl Default for Settings {
    fn default() -> Self {
        let all = FloatRange::Linear { min: 0.0, max: 1.0 };
        let drops = FloatRange::Linear {
            min: 0.0,
            max: 24.0,
        };
        Self {
            amount: FloatParam::new("Amount", 1.0, all)
                .with_unit(" %")
                .with_value_to_string(formatters::v2s_f32_percentage(0))
                .with_string_to_value(formatters::s2v_f32_percentage()),
            off: BoolParam::new("Bypass", false).make_bypass(),
            drop: FloatParam::new("Safety drop", 12.0, drops)
                .with_unit(" dB")
                .with_step_size(0.5),
        }
    }
}

const fn layout(channels: u32) -> AudioIOLayout {
    AudioIOLayout {
        main_input_channels: NonZeroU32::new(channels),
        main_output_channels: NonZeroU32::new(channels),
        ..AudioIOLayout::const_default()
    }
}

impl Plugin for Dfb {
    const NAME: &'static str = "dfb";
    const VENDOR: &'static str = "zbynekdrlik";
    const URL: &'static str = "https://github.com/zbynekdrlik/dfb";
    const EMAIL: &'static str = "";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");
    /// The tracks of Live have two channels, also with one microphone.
    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[layout(2), layout(1)];

    type Editor = ();
    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.settings.clone()
    }

    fn activate(
        &mut self,
        _: &AudioIOLayout,
        config: &BufferConfig,
        _: &mut impl ActivateContext<Self>,
    ) -> bool {
        // It does not tell the host its delay: the host would hold back all the other tracks.
        let watch = Arc::new(Watch::default());
        self.log = None;
        self.channel = match Channel::new(config.sample_rate, WEIGHTS, watch.clone()) {
            Ok(channel) => Some(channel),
            Err(e) => {
                nice_error!("dfb: {e}");
                return false;
            }
        };
        self.mono = vec![0.0; config.max_buffer_size as usize];
        let about = format!(
            "dfb {} at {} Hz, blocks up to {}",
            Self::VERSION,
            config.sample_rate,
            config.max_buffer_size
        );
        self.log = log::folder().and_then(|folder| {
            Log::start(&folder, &about, watch)
                .map_err(|e| nice_error!("dfb: no log in {}: {e}", folder.display()))
                .ok()
        });
        true
    }

    fn deactivate(&mut self) {
        self.log = None;
    }

    fn reset(&mut self) {
        if let Some(channel) = &mut self.channel {
            channel.reset();
        }
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _: &mut AuxiliaryBuffers,
        _: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let Some(channel) = &mut self.channel else {
            return ProcessStatus::Error("not switched on");
        };
        let s = &self.settings;
        channel.set(s.amount.value(), s.off.value(), s.drop.value());
        let share = 1.0 / buffer.channels().max(1) as f32;
        let sides = buffer.as_slice();
        // A host that hands over more than it said still gets all of it back.
        for from in (0..sides.first().map_or(0, |s| s.len())).step_by(self.mono.len().max(1)) {
            let n = (sides[0].len() - from).min(self.mono.len());
            let mono = &mut self.mono[..n];
            mono.fill(0.0);
            for side in sides.iter() {
                for (m, s) in mono.iter_mut().zip(&side[from..]) {
                    *m += share * s;
                }
            }
            channel.run(mono);
            for side in sides.iter_mut() {
                side[from..from + n].copy_from_slice(mono);
            }
        }
        // It keeps working in silence: Windows would move its memory out to the disk.
        ProcessStatus::KeepAlive
    }
}

impl Vst3Plugin for Dfb {
    const VST3_CLASS_ID: [u8; 16] = *b"dfb.voice.filter";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] =
        &[Vst3SubCategory::Fx, Vst3SubCategory::Restoration];
}

nice_export_vst3!(Dfb);
