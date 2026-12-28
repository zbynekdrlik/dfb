//! What a host may hand over at the two inputs, seen from its side of VST3: too few of them, an inactive one, none
//! at all. Then the PA is silent, and nothing that stands in the memory beside them is taken for its sound.

use dfb_plugin::Dfb;
use nice_plug::wrapper::vst3::{
    Wrapper,
    vst3::{
        ComPtr, ComWrapper,
        Steinberg::{
            Vst::{
                AudioBusBuffers, AudioBusBuffers__type0,
                BusDirections_::{kInput, kOutput},
                IAudioProcessor, IAudioProcessorTrait, IComponent, IComponentTrait, ProcessData,
                ProcessModes_::{kOffline, kRealtime},
                ProcessSetup, SpeakerArr,
                SymbolicSampleSizes_::kSample32,
            },
            kResultFalse, kResultOk,
        },
    },
};
use std::{
    path::Path,
    ptr,
    sync::Once,
    time::{Duration, Instant},
};

const BLOCK: usize = 256;
const BLOCKS: usize = 200;
const MONO: u64 = SpeakerArr::kMono;
const STEREO: u64 = SpeakerArr::kStereo;

/// The plug-in as a host holds it.
struct Host {
    component: ComPtr<IComponent>,
    processor: ComPtr<IAudioProcessor>,
}

/// What the host says about the inputs. `buses` of the two in memory are its own, the rest is not to be touched.
#[derive(Clone, Copy)]
struct Inputs {
    buses: i32,
    /// Every sample of the second bus.
    pa: f32,
    /// The second bus is not active: it has its channels, but no sound behind them.
    inactive: bool,
}

const SILENT: Inputs = Inputs {
    buses: 2,
    pa: 0.0,
    inactive: false,
};

impl Host {
    fn new() -> Self {
        static LOGS: Once = Once::new();
        LOGS.call_once(|| {
            let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("buses");
            // SAFETY: nobody in this process reads or writes the environment but by `std`, which has a lock for it.
            unsafe { std::env::set_var("DFB_LOG_DIR", folder) };
        });
        let plugin = ComWrapper::new(Wrapper::<Dfb>::new());
        Self {
            component: plugin.to_com_ptr().expect("a component"),
            processor: plugin.to_com_ptr().expect("an audio processor"),
        }
    }

    /// Whether these layouts are taken.
    fn arrange(&self, inputs: &[u64], mut output: u64) -> bool {
        let mut inputs = inputs.to_vec();
        let (first, count) = (inputs.as_mut_ptr(), inputs.len() as i32);
        // SAFETY: as many layouts as are announced.
        let answer = unsafe { (self.processor).setBusArrangements(first, count, &mut output, 1) };
        assert!([kResultOk, kResultFalse].contains(&answer), "{answer}");
        answer == kResultOk
    }

    /// Of the microphone, of the PA and of what goes out.
    fn channels(&self) -> [u32; 3] {
        [(kInput, 0), (kInput, 1), (kOutput, 0)].map(|(way, index)| {
            let (way, mut layout) = (way as i32, 0);
            // SAFETY: a place for one layout.
            let known = unsafe { (self.processor).getBusArrangement(way, index, &mut layout) };
            assert_eq!(known, kResultOk);
            layout.count_ones()
        })
    }

    /// Ready for live sound or for a file.
    fn activate(&self, mode: i32) {
        let mut setup = ProcessSetup {
            processMode: mode,
            symbolicSampleSize: kSample32 as i32,
            maxSamplesPerBlock: BLOCK as i32,
            sampleRate: 48_000.0,
        };
        // SAFETY: the calls come in the order the interface asks for.
        unsafe {
            assert_eq!(self.processor.setupProcessing(&mut setup), kResultOk);
            assert_eq!(self.component.setActive(1), kResultOk);
        }
    }

    /// What goes out for a microphone on `sides` channels, worked on in place, as Live does it when it writes a file.
    /// Then the slow search for the way through the hall runs after each block, and the same sound comes out each time.
    fn play(&self, sides: usize, inputs: Inputs) -> Vec<Vec<f32>> {
        self.activate(kOffline as i32);
        // SAFETY: the calls come in the order the interface asks for.
        unsafe { self.processor.setProcessing(1) };
        let voice = (0..BLOCKS * BLOCK).map(|n| {
            let t = n as f32 / 48_000.0;
            0.1 * (1_130.0 * t).sin() * (19.0 * t).sin()
        });
        let mut sound = vec![voice.collect::<Vec<f32>>(); sides];
        for k in 0..BLOCKS {
            let mut microphone: Vec<*mut f32> = (sound.iter_mut())
                .map(|side| side[k * BLOCK..][..BLOCK].as_mut_ptr())
                .collect();
            let mut pa = [[inputs.pa; BLOCK]; 2];
            let mut pa = pa.each_mut().map(|side| {
                if inputs.inactive {
                    ptr::null_mut()
                } else {
                    side.as_mut_ptr()
                }
            });
            let bus = |channels: &mut [*mut f32]| AudioBusBuffers {
                numChannels: channels.len() as i32,
                silenceFlags: 0,
                __field0: AudioBusBuffers__type0 {
                    channelBuffers32: channels.as_mut_ptr(),
                },
            };
            let (mut ins, mut out) = ([bus(&mut microphone), bus(&mut pa)], bus(&mut microphone));
            let mut data = ProcessData {
                processMode: kOffline as i32,
                symbolicSampleSize: kSample32 as i32,
                numSamples: BLOCK as i32,
                numInputs: inputs.buses,
                numOutputs: 1,
                inputs: ins.as_mut_ptr(),
                outputs: &mut out,
                inputParameterChanges: ptr::null_mut(),
                outputParameterChanges: ptr::null_mut(),
                inputEvents: ptr::null_mut(),
                outputEvents: ptr::null_mut(),
                processContext: ptr::null_mut(),
            };
            // SAFETY: all of it lives until the call is over. What is not announced is there all the same, so a
            // plug-in that reads too far is found out and not killed.
            assert_eq!(unsafe { self.processor.process(&mut data) }, kResultOk);
        }
        // SAFETY: as above.
        unsafe {
            self.processor.setProcessing(0);
            self.component.setActive(0);
        }
        sound
    }
}

/// Both sides of a track through a new plug-in.
fn track(inputs: Inputs) -> Vec<Vec<f32>> {
    Host::new().play(2, inputs)
}

/// How many threads of this process search for the way through the hall.
fn searches() -> usize {
    let threads = std::fs::read_dir("/proc/self/task").unwrap();
    let name = |thread: std::fs::DirEntry| std::fs::read_to_string(thread.path().join("comm"));
    // A thread of another test may have ended since the folder was read.
    let names = threads.filter_map(|thread| name(thread.unwrap()).ok());
    names.filter(|name| name.trim() == "dfb search").count()
}

/// The same once it is `wanted`, or after 10 s. A thread gets its name only when it runs, and one that was waited for is
/// still in that folder for a moment.
fn searches_by_and_by(wanted: usize) -> usize {
    let began = Instant::now();
    while searches() != wanted && began.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(5));
    }
    searches()
}

/// Beside live sound the hall is searched for in a thread of its own, beside a file in none. What the host says counts
/// at once, not from the next time on.
#[test]
fn a_thread_searches_beside_live_sound_only() {
    let host = Host::new();
    let seen = [(kRealtime, 1), (kOffline, 0), (kRealtime, 1)].map(|(mode, wanted)| {
        host.activate(mode as i32);
        let seen = searches_by_and_by(wanted);
        // SAFETY: it is active.
        assert_eq!(unsafe { host.component.setActive(0) }, kResultOk);
        seen
    });
    assert_eq!((seen, searches_by_and_by(0)), ([1, 0, 1], 0));
}

/// Without this the other tests could not fail.
#[test]
fn a_pa_that_plays_is_heard() {
    let loud = Inputs { pa: 0.3, ..SILENT };
    assert!(track(loud) != track(SILENT));
}

#[test]
fn a_bus_that_was_not_handed_over_is_not_read() {
    let silent = track(SILENT);
    assert!(silent[0].iter().any(|v| v.abs() > 0.01), "nothing came out");
    let read: Vec<i32> = [1, 0]
        .into_iter()
        .filter(|buses| {
            let behind = Inputs {
                buses: *buses,
                pa: 0.3,
                ..SILENT
            };
            track(behind) != silent
        })
        .collect();
    assert!(read.is_empty(), "one more was read than these: {read:?}");
}

/// The interface allows it: "if an audio bus is currently inactive, the actual sample buffer addresses are safe to
/// be null" (`ivstaudioprocessor.h`).
#[test]
fn an_inactive_bus_has_no_sound() {
    let inactive = Inputs {
        inactive: true,
        ..SILENT
    };
    assert!(track(inactive) == track(SILENT));
}

/// The microphone has one channel or two, the PA always two.
#[test]
fn the_layouts_it_has_are_taken_and_no_others() {
    let host = Host::new();
    let answers = [
        (&[STEREO, MONO][..], STEREO),
        (&[MONO, MONO], MONO),
        (&[MONO, STEREO], STEREO),
        (&[STEREO], STEREO),
        (&[STEREO, STEREO], STEREO),
        (&[MONO, STEREO], MONO),
    ]
    .map(|(inputs, output)| (host.arrange(inputs, output), host.channels()));
    let (refused, stereo, mono) = ((false, [2, 2, 2]), (true, [2, 2, 2]), (true, [1, 2, 1]));
    assert_eq!(answers, [refused, refused, refused, refused, stereo, mono]);
    // Both sides of a track are the same microphone here, so their mean is what the one side is.
    let one = host.play(1, SILENT);
    assert!(track(SILENT) == [one.clone(), one].concat());
}
