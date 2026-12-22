//! The network in Rust does what the one in Python was trained to do.
//! The files in `data` come from `python -m dfbtrain.export <folder>`.

use dfb_core::{Fault, FrameGain, Network, Stft};

const WEIGHTS: &[u8] = include_bytes!("data/small.dfnn");

fn numbers(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// Remembers the gains of every step.
struct Spy(Network, Vec<Vec<f32>>);

impl FrameGain for Spy {
    fn gains(&mut self, power: &[f32], out: &mut [f32]) {
        self.0.gains(power, out);
        self.1.push(out.to_vec());
    }
    fn reset(&mut self) {
        self.0.reset();
    }
}

#[test]
fn rust_equals_python() {
    let sound = numbers(include_bytes!("data/sound.f32"));
    let wanted = numbers(include_bytes!("data/gains.f32"));
    let mut stft = Stft::new(1024, 64, Spy(Network::load(WEIGHTS).unwrap(), Vec::new()));
    for block in sound.as_chunks::<64>().0 {
        assert_eq!(stft.process_hop(&mut block.clone()), Fault::None);
    }
    let got = &stft.gain().1;
    assert_eq!(got.len(), 300);
    let mut spread = (f32::MAX, f32::MIN);
    for (k, want) in wanted.as_chunks::<513>().0.iter().enumerate() {
        for (g, w) in got[k * 10].iter().zip(want) {
            assert!((g - w).abs() < 1e-3, "step {}: {g} instead of {w}", k * 10);
            spread = (spread.0.min(*w), spread.1.max(*w));
        }
    }
    assert!(
        spread.1 - spread.0 > 0.1,
        "the gains hardly move: {spread:?}"
    );
}

#[test]
fn twice_the_rate_gives_the_same_gains() {
    let tone = |n_fft: usize, hop: usize, rate: f32| {
        let mut stft = Stft::new(n_fft, hop, Spy(Network::load(WEIGHTS).unwrap(), Vec::new()));
        for k in 0..200 {
            let mut block: Vec<f32> = (0..hop)
                .map(|n| 0.05 * (std::f32::consts::TAU * 700.0 * (k * hop + n) as f32 / rate).sin())
                .collect();
            stft.process_hop(&mut block);
        }
        stft.gain().1.last().unwrap().clone()
    };
    let (low, high) = (tone(1024, 64, 48_000.0), tone(2048, 128, 96_000.0));
    assert_eq!(high.len(), 1025);
    for (a, b) in low.iter().zip(&high) {
        assert!((a - b).abs() < 0.05, "{a} and {b}");
    }
    assert!(high[513..].iter().all(|g| *g == high[512]));
}

#[test]
fn a_reset_network_starts_again() {
    let power: Vec<f32> = (0..513).map(|k| 1e-4 / (1.0 + k as f32)).collect();
    let mut net = Network::load(WEIGHTS).unwrap();
    let (mut first, mut later, mut again) = (vec![0.0; 513], vec![0.0; 513], vec![0.0; 513]);
    net.gains(&power, &mut first);
    net.gains(&power, &mut later);
    net.reset();
    net.gains(&power, &mut again);
    assert_eq!(first, again);
    assert_ne!(first, later);
}

#[test]
fn damaged_file_is_refused() {
    assert!(Network::load(b"RIFF").is_err());
    for cut in [3, 7, 40, WEIGHTS.len() - 4, WEIGHTS.len() - 1] {
        assert!(Network::load(&WEIGHTS[..cut]).is_err(), "cut at {cut}");
    }
    let mut broken = WEIGHTS.to_vec();
    let end = broken.len();
    broken[end - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
    let error = Network::load(&broken).err().unwrap();
    assert_eq!(error.to_string(), "weights: a weight is not a number");
}
