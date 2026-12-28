//! The network in Rust does what the one in Python was trained to do.
//! The files in `data` come from `python -m dfbtrain.export <folder>`.

use dfb_core::{DELAYS, Fault, FrameGain, Heard, Network, PLACES, PairGain, Stft};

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

/// Remembers gains and shares.
struct PairSpy(Network, Vec<(Vec<f32>, Vec<f32>)>);

impl FrameGain for PairSpy {
    fn gains(&mut self, power: &[f32], out: &mut [f32]) {
        self.0.gains(power, out);
    }
    fn reset(&mut self) {
        self.0.reset();
    }
}

impl PairGain for PairSpy {
    fn hears_all(&self) -> bool {
        self.0.hears_all()
    }
    fn gains_and_shares(&mut self, heard: &Heard, g: &mut [f32], s: &mut [f32]) {
        self.0.gains_and_shares(heard, g, s);
        self.1.push((g.to_vec(), s.to_vec()));
    }
}

#[test]
fn rust_equals_python_with_the_expected_return() {
    let gains = numbers(include_bytes!("data/pair-gains.f32"));
    let shares = numbers(include_bytes!("data/pair-shares.f32"));
    let net = Network::load(include_bytes!("data/pair.dfnn")).unwrap();
    assert!(net.hears_return() && !net.hears_all());
    same_as_python(net, &gains, &shares, 1e-3);
}

#[test]
fn rust_equals_python_with_the_fit_and_a_hall_that_fades() {
    let gains = numbers(include_bytes!("data/all-gains.f32"));
    let shares = numbers(include_bytes!("data/all-shares.f32"));
    let table = numbers(include_bytes!("data/fading.f32"));
    assert_eq!(table.len(), DELAYS * PLACES);
    let mut net = Network::load(include_bytes!("data/all.dfnn")).unwrap();
    assert!(net.hears_return() && net.hears_all());
    net.hall_fades(&table);
    // Twice as many weights, each rounded to a byte.
    same_as_python(net, &gains, &shares, 2e-3);
}

/// `gains` and `shares` are those of every tenth step, `apart` how far one may be from ours.
fn same_as_python(net: Network, gains: &[f32], shares: &[f32], apart: f32) {
    let sound = numbers(include_bytes!("data/sound.f32"));
    let back = numbers(include_bytes!("data/back.f32"));
    let mut stft = Stft::new(1024, 64, PairSpy(net, Vec::new()));
    let backs = back.as_chunks::<64>().0;
    for (block, back) in sound.as_chunks::<64>().0.iter().zip(backs) {
        // Four times as loud goes to the PA.
        let sent = block.map(|v| 4.0 * v);
        let fault = stft.process_hop_with(&mut block.clone(), back, &sent);
        assert_eq!(fault, Fault::None);
    }
    let wanted = gains
        .as_chunks::<513>()
        .0
        .iter()
        .zip(shares.as_chunks::<513>().0);
    for (k, (want_g, want_s)) in wanted.enumerate() {
        let (g, s) = &stft.gain().1[k * 10];
        for (got, want) in g.iter().zip(want_g).chain(s.iter().zip(want_s)) {
            assert!(
                (got - want).abs() < apart,
                "step {}: {got} instead of {want}",
                k * 10
            );
        }
    }
    assert_ne!(gains, shares);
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
    // The slow search has steps of 64, or a whole number of them at a higher rate. Another one would end the host.
    let at = (WEIGHTS.windows(9))
        .position(|w| w == b"\"hop\": 64")
        .unwrap();
    for step in [b"32", b"00", b"96"] {
        let mut other = WEIGHTS.to_vec();
        other[at + 7..at + 9].copy_from_slice(step);
        assert!(Network::load(&other).is_err(), "steps of {step:?}");
    }
}
