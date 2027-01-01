//! The voice filter as a VST3 plug-in for one microphone. This file is all that knows the framework; what it
//! does with the sound stands in the modules.

pub mod again;
pub mod beat;
pub mod beside;
pub mod channel;
pub mod log;
pub mod now;
pub mod steps;
pub mod unknown;
pub mod watch;
pub mod weights;

use beside::Beside;
use channel::{Channel, lower};
use dfb_core::Search;
use log::Log;
use nice_plug::prelude::*;
use now::Now;
use std::{path::Path, sync::Arc};
use watch::Watch;

#[derive(Default)]
pub struct Dfb {
    settings: Arc<Settings>,
    channel: Option<Channel>,
    watch: Arc<Watch>,
    /// Both channels of a track as one, and both of what the PA plays.
    mono: Vec<f32>,
    pa: Vec<f32>,
    log: Option<Log>,
    /// What it does just now, for others to show. Only in the host, not in every test.
    now: Option<Now>,
    search: Option<Slow>,
}

/// Where the slow search for the way through the hall runs.
enum Slow {
    /// In a thread of its own, held only to end it.
    Beside { _thread: Beside },
    /// After every block. The host writes a file, and sound that comes faster than it is heard leaves a thread behind.
    Here(Box<Search>),
}

#[derive(Params)]
struct Settings {
    #[id = "amount"]
    amount: FloatParam,
    #[id = "off"]
    off: BoolParam,
    #[id = "drop"]
    drop: FloatParam,
    /// How soon the loudspeakers can be heard at the microphone at all, counted from what goes out here.
    #[id = "after"]
    after: FloatParam,
    /// Whether the microphone is turned down in front of a loudspeaker.
    #[id = "near"]
    near: BoolParam,
    /// The mixer says so when it mutes the channel behind the module.
    #[id = "muted"]
    muted: BoolParam,
    /// Which microphone it is, for the log and for whoever shows what it does. The sound knows nothing of it.
    #[id = "mic"]
    microphone: IntParam,
}

impl Default for Settings {
    fn default() -> Self {
        let all = FloatRange::Linear { min: 0.0, max: 1.0 };
        let drops = FloatRange::Linear {
            min: 0.0,
            max: 24.0,
        };
        let times = FloatRange::Linear {
            min: 0.0,
            max: 40.0,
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
            // The converters both ways and two metres of air take longer in any hall.
            after: FloatParam::new("PA heard after", 5.0, times)
                .with_unit(" ms")
                .with_step_size(0.5),
            near: BoolParam::new("Quieter near the PA", false),
            muted: BoolParam::new("Muted", false),
            microphone: IntParam::new("Microphone", 0, IntRange::Linear { min: 0, max: 16 }),
        }
    }
}

/// The loudspeakers play both sides, and the hall mixes them.
const PA: &[NonZeroU32] = &[new_nonzero_u32(2)];

const fn layout(channels: u32) -> AudioIOLayout {
    AudioIOLayout {
        main_input_channels: NonZeroU32::new(channels),
        main_output_channels: NonZeroU32::new(channels),
        aux_input_ports: PA,
        names: PortNames {
            aux_inputs: &["PA"],
            ..PortNames::const_default()
        },
        ..AudioIOLayout::const_default()
    }
}

/// Of all sides from sample `from` on; silence when there is none, or no more of them.
fn mean(sides: &[&mut [f32]], from: usize, out: &mut [f32]) {
    out.fill(0.0);
    let share = 1.0 / sides.len().max(1) as f32;
    for side in sides {
        for (o, s) in out.iter_mut().zip(side.get(from..).unwrap_or_default()) {
            *o += share * s;
        }
    }
}

impl Dfb {
    /// Ready for a rate and for blocks of up to `most` samples. It never says no: the host asks for sound
    /// all the same, and nice-plug would end the whole host. Where it cannot work, the microphone goes
    /// through lower.
    fn prepare(&mut self, rate: f32, most: usize, folder: Option<&Path>) {
        let watch = Arc::new(Watch::default());
        // First of all the old ones: a channel for another rate must not go on.
        (self.log, self.now, self.search, self.channel) = (None, None, None, None);
        (self.mono, self.pa) = (vec![0.0; most], vec![0.0; most]);
        let version = Self::VERSION;
        let (net, which) = weights::network(folder);
        let mut about = format!("dfb {version} at {rate} Hz, blocks up to {most}, {which}");
        match Channel::new(rate, net, watch.clone()) {
            Ok(channel) => self.channel = Some(channel),
            Err(e) => {
                about += &format!("; NOTHING IS FILTERED, the microphone goes through lower: {e}")
            }
        }
        self.watch = watch.clone();
        self.log = folder.and_then(|folder| {
            Log::start(folder, &about, watch)
                .map_err(|e| nice_error!("dfb: no log in {}: {e}", folder.display()))
                .ok()
        });
    }

    /// From now on the way through the hall is searched for as well.
    fn search(&mut self, mode: ProcessMode) {
        self.search = self.channel.as_mut().and_then(|channel| {
            if mode == ProcessMode::Offline {
                return Some(Slow::Here(Box::new(channel.search())));
            }
            (channel.beside())
                .map(|thread| Slow::Beside { _thread: thread })
                .map_err(|e| nice_error!("dfb: the hall is learned without the slow search: {e}"))
                .ok()
        });
    }

    /// The sides of a track in place, all with the same sound afterwards. `pa` are the sides of what the
    /// loudspeakers play, none when the host does not hand it over.
    fn run(&mut self, sides: &mut [&mut [f32]], pa: &[&mut [f32]]) {
        let s = &self.settings;
        self.watch.microphone(s.microphone.value() as u32);
        let Some(channel) = &mut self.channel else {
            let level = lower(s.drop.value());
            sides
                .iter_mut()
                .flat_map(|side| side.iter_mut())
                .for_each(|v| *v *= level);
            return;
        };
        channel.set(s.amount.value(), s.off.value(), s.drop.value());
        channel.heard_after(s.after.value());
        channel.quieter_there(s.near.value());
        channel.mute(s.muted.value());
        // A host that hands over more than it said still gets all of it back.
        for from in (0..sides.first().map_or(0, |s| s.len())).step_by(self.mono.len().max(1)) {
            let n = (sides[0].len() - from).min(self.mono.len());
            let (mono, feed) = (&mut self.mono[..n], &mut self.pa[..n]);
            mean(sides, from, mono);
            mean(pa, from, feed);
            channel.run(mono, feed);
            for side in sides.iter_mut() {
                side[from..from + n].copy_from_slice(mono);
            }
        }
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
        let most = config.max_buffer_size as usize;
        self.prepare(config.sample_rate, most, log::folder().as_deref());
        self.search(config.process_mode);
        // A host that writes a file has nobody who looks at it.
        let live = config.process_mode != ProcessMode::Offline && self.channel.is_some();
        self.now = (live.then(now::folder).flatten()).and_then(|folder| {
            Now::start(&folder, self.watch.clone())
                .map_err(|e| nice_error!("dfb: nothing to show in {}: {e}", folder.display()))
                .ok()
        });
        true
    }

    fn deactivate(&mut self) {
        (self.log, self.now, self.search) = (None, None, None);
    }

    fn reset(&mut self) {
        if let Some(channel) = &mut self.channel {
            channel.reset();
        }
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        beside: &mut AuxiliaryBuffers,
        _: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let pa = beside.inputs.first_mut().map(|pa| &*pa.as_slice());
        self.run(buffer.as_slice(), pa.unwrap_or_default());
        if let Some(Slow::Here(search)) = &mut self.search {
            while search.work() {}
        }
        // The host must go on calling it in silence: it sleeps by itself, remembers what the PA plays, and uses its memory now
        // and then. Windows would move that out to the disk.
        ProcessStatus::KeepAlive
    }
}

impl Vst3Plugin for Dfb {
    const VST3_CLASS_ID: [u8; 16] = *b"dfb.voice.filter";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] =
        &[Vst3SubCategory::Fx, Vst3SubCategory::Restoration];
}

nice_export_vst3!(Dfb);

#[cfg(test)]
mod tests {
    use super::*;

    fn sound(samples: usize, hz: f32) -> Vec<f32> {
        let turn = std::f32::consts::TAU * hz / 48_000.0;
        (0..samples)
            .map(|n| 0.1 * (turn * n as f32).sin() * (0.0004 * n as f32).sin())
            .collect()
    }

    /// Both sides, or the one, through the plug-in in blocks of 256.
    fn through(dfb: &mut Dfb, sides: &mut [Vec<f32>]) {
        let blocks = sides[0].len() / 256;
        for k in 0..blocks {
            let part = k * 256..(k + 1) * 256;
            let mut now: Vec<&mut [f32]> = sides.iter_mut().map(|s| &mut s[part.clone()]).collect();
            dfb.run(&mut now, &[]);
        }
    }

    fn silent_folder(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("dfb-lib-{name}-{}", std::process::id()))
    }

    #[test]
    fn both_sides_of_a_track_get_what_the_channel_makes_of_their_mean() {
        let (left, right) = (sound(48_128, 180.0), sound(48_128, 410.0));
        let mut mean: Vec<f32> = left
            .iter()
            .zip(&right)
            .map(|(l, r)| 0.5 * (l + r))
            .collect();
        let mut alone = vec![mean.clone()];
        let net = weights::network(None).0;
        let mut channel = Channel::new(48_000.0, net, Arc::default()).unwrap();
        channel.heard_after(5.0);
        (mean.chunks_mut(256)).for_each(|b| channel.run(b, &[0.0; 256][..b.len()]));
        let mut track = vec![left, right];
        for sides in [&mut track, &mut alone] {
            let mut dfb = Dfb::default();
            dfb.prepare(48_000.0, 512, None);
            through(&mut dfb, sides);
            assert!(sides.iter().all(|s| *s == mean), "{} sides", sides.len());
        }
        assert!(mean.iter().any(|s| s.abs() > 0.01), "nothing came out");
    }

    /// The mixer mutes the channel behind it. Then nothing goes out here either, whatever else is set.
    #[test]
    fn the_setting_mutes_it() {
        let settings = Settings {
            muted: BoolParam::new("Muted", true),
            off: BoolParam::new("Bypass", true),
            ..Settings::default()
        };
        let mut dfb = Dfb {
            settings: Arc::new(settings),
            ..Dfb::default()
        };
        dfb.prepare(48_000.0, 512, None);
        let mut sides = [sound(24_064, 300.0)];
        through(&mut dfb, &mut sides);
        assert!(sides[0][4_800..].iter().all(|s| *s == 0.0));
        assert!(dfb.watch.moment().muted);
    }

    /// Both sides of the PA reach the canceller as one, and what they are is in the log.
    #[test]
    fn the_second_input_is_the_sound_of_the_pa() {
        let folder = silent_folder("pa");
        let mut dfb = Dfb::default();
        dfb.prepare(48_000.0, 512, Some(&folder));
        let (left, right) = (sound(48_128, 180.0), sound(48_128, 410.0));
        let mean: Vec<f32> = (left.iter().zip(&right))
            .map(|(l, r)| 0.5 * (l + r))
            .collect();
        let mut channel = Channel::new(48_000.0, weights::network(None).0, Arc::default()).unwrap();
        channel.heard_after(5.0);
        let mut microphone = sound(48_128, 300.0);
        let mut wanted = microphone.clone();
        for (w, pa) in wanted.chunks_mut(256).zip(mean.chunks(256)) {
            channel.run(w, pa);
        }
        let mut sides = [left, right];
        for (k, m) in microphone.chunks_mut(256).enumerate() {
            let part = k * 256..k * 256 + m.len();
            let [l, r] = sides.each_mut().map(|s| &mut s[part.clone()]);
            dfb.run(&mut [m], &[l, r]);
        }
        assert!(microphone == wanted);
        let mut alone = vec![sound(48_128, 300.0)];
        let mut deaf = Dfb::default();
        deaf.prepare(48_000.0, 512, None);
        through(&mut deaf, &mut alone);
        assert!(alone[0] != wanted, "the PA makes no difference");
        // Its last line is written at the end.
        dfb.log = None;
        let log = std::fs::read_dir(&folder).unwrap().next().unwrap().unwrap();
        let told = std::fs::read_to_string(log.path()).unwrap();
        assert!(told.contains(" dB, PA "), "{told}");
        std::fs::remove_dir_all(&folder).unwrap();
    }

    /// Four logs lie beside each other, and the lines of each say whose it is.
    #[test]
    fn the_log_says_which_microphone_it_is() {
        for rate in [48_000.0, 44_100.0] {
            let folder = silent_folder(&format!("mic-{rate}"));
            let settings = Settings {
                microphone: IntParam::new("Microphone", 3, IntRange::Linear { min: 0, max: 16 }),
                ..Settings::default()
            };
            let mut dfb = Dfb {
                settings: Arc::new(settings),
                ..Dfb::default()
            };
            dfb.prepare(rate, 512, Some(&folder));
            through(&mut dfb, &mut [sound(4_096, 300.0)]);
            assert_eq!(dfb.watch.moment().microphone, 3, "{rate} Hz");
            dfb.log = None;
            let log = std::fs::read_dir(&folder).unwrap().next().unwrap().unwrap();
            let told = std::fs::read_to_string(log.path()).unwrap();
            std::fs::remove_dir_all(&folder).unwrap();
            // Where nothing is filtered there are no blocks to tell of, only the first line.
            assert_eq!(told.contains(" microphone 3: "), rate == 48_000.0, "{told}");
        }
    }

    /// The host asks for sound also after a plug-in has said no, and nice-plug then ends the whole host.
    #[test]
    fn at_a_rate_it_does_not_know_the_microphone_goes_through_lower() {
        let folder = silent_folder("rate");
        let mut dfb = Dfb::default();
        // It has worked before, at a rate it knows.
        dfb.prepare(96_000.0, 512, None);
        for rate in [44_100.0, 192_000.0] {
            dfb.prepare(rate, 512, Some(&folder));
            let microphone = sound(4_096, 300.0);
            let mut sides = vec![microphone.clone(), microphone.clone()];
            through(&mut dfb, &mut sides);
            for (o, m) in sides.iter().flat_map(|s| s.iter().zip(&microphone)) {
                assert!((o - 10f32.powf(-12.0 / 20.0) * m).abs() < 1e-6, "{rate} Hz");
            }
        }
        dfb.log = None;
        let texts: Vec<String> = std::fs::read_dir(&folder)
            .expect("somebody has to learn why nothing is filtered")
            .map(|f| std::fs::read_to_string(f.unwrap().path()).unwrap())
            .collect();
        std::fs::remove_dir_all(&folder).unwrap();
        assert!(
            texts.iter().any(|t| t.contains("not at 44100 Hz")),
            "{texts:?}"
        );
    }
}
