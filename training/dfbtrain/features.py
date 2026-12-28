"""What the network sees: band levels against the running level of the microphone.

`crates/dfb-core/src/{stft,network}.rs` does the same step by step; `tests/test_model.py` and
`crates/dfb-core/tests/parity.rs` keep the two equal.
"""

import itertools

import numpy as np
import torch

RATE = 48_000
N_FFT = 1024
HOP = 64
BINS = N_FFT // 2 + 1
BANDS = 192
SINGLE = 128

#: Below this the microphone counts as silent (dB, sum of the bands that carry a voice).
FLOOR_DB = -85.0
STEP_S = HOP / RATE
RISE = float(1 - np.exp(-STEP_S / 0.05))
FALL = float(1 - np.exp(-STEP_S / 5.0))
FALL_IN_PAUSE = float(1 - np.exp(-STEP_S / 60.0))
PAUSE_DB = 25.0
#: Bins 2 to 170: about 100 Hz to 8 kHz.
VOICE_BINS = (2, 171)
RANGE_DB = (-80.0, 30.0)
#: Power in a band below which nothing is compared, -120 dB.
NOTHING = 1e-12


def band_edges():
    """First bin of each band, and the end: 128 single bins, then 64 that grow wider."""
    wide = SINGLE * (BINS / SINGLE) ** (np.arange(BANDS - SINGLE + 1) / (BANDS - SINGLE))
    edges = np.concatenate([np.arange(SINGLE), np.round(wide)]).astype(int)
    assert (np.diff(edges) > 0).all() and edges[-1] == BINS
    return edges


def windows():
    """Analysis window (N_FFT) and output window (2 * HOP)."""

    def half_cosine(x):
        return np.sqrt(0.5 - 0.5 * np.cos(np.pi * x))

    rise = N_FFT - HOP
    a = np.concatenate(
        [half_cosine((np.arange(rise) + 0.5) / rise), half_cosine(1 - (np.arange(HOP) + 0.5) / HOP)]
    )
    hann = 0.5 - 0.5 * np.cos(np.pi * (np.arange(2 * HOP) + 0.5) / HOP)
    return a, hann / a[-2 * HOP :]


class Bands(torch.nn.Module):
    """Between 513 bins and 192 bands."""

    def __init__(self):
        super().__init__()
        edges = band_edges()
        down = np.zeros((BINS, BANDS))
        for b, (low, high) in enumerate(itertools.pairwise(edges)):
            down[low:high, b] = 1 / (high - low)
        centre = (edges[:-1] + edges[1:] - 1) / 2
        up = np.zeros((BANDS, BINS))
        for k in range(BINS):
            b = int(np.clip(np.searchsorted(centre, k, side="right") - 1, 0, BANDS - 1))
            if b == BANDS - 1 or k <= centre[0]:
                up[b, k] = 1
            else:
                t = (k - centre[b]) / (centre[b + 1] - centre[b])
                up[b, k], up[b + 1, k] = 1 - t, t
        self.register_buffer("down", torch.tensor(down, dtype=torch.float32), persistent=False)
        self.register_buffer("up", torch.tensor(up, dtype=torch.float32), persistent=False)

    def levels(self, power):
        return 10 * torch.log10(power @ self.down + 1e-20)

    def gains(self, bands):
        return bands @ self.up


def loudness(power):
    """Level of the part of the spectrum that carries a voice, dB."""
    return 10 * torch.log10(power[..., VOICE_BINS[0] : VOICE_BINS[1]].sum(-1) + 1e-12)


def next_level(level, now):
    """The running level after one step. Both are tensors of the same shape."""
    speed = torch.where(now > level, RISE, torch.where(now > level - PAUSE_DB, FALL, FALL_IN_PAUSE))
    return torch.where(level <= FLOOR_DB, now, level + speed * (now - level)).clamp(min=FLOOR_DB)


def running_level(now):
    """The running level of each step, shape (batch, steps). One step needs the one before, so this
    is a plain loop on the CPU."""
    n = now.detach().float().cpu().numpy()
    out = np.empty_like(n)
    level = np.full(n.shape[0], FLOOR_DB, np.float32)
    for t in range(n.shape[1]):
        x = n[:, t]
        speed = np.where(x > level, RISE, np.where(x > level - PAUSE_DB, FALL, FALL_IN_PAUSE))
        level = np.where(level <= FLOOR_DB, x, level + speed * (x - level)).astype(np.float32)
        np.maximum(level, FLOOR_DB, out=level)
        out[:, t] = level
    return torch.from_numpy(out).to(now.device)


def spectra(x, window):
    """Spectrum of every step, shape (batch, steps, bins). Step k ends at sample (k + 1) * HOP."""
    x = torch.nn.functional.pad(x, (N_FFT - HOP, 0))
    return torch.fft.rfft(x.unfold(-1, N_FFT, HOP) * window)


def power_of(spectrum, window):
    """A full-scale tone has the power 1 in its bin."""
    return (spectrum.real**2 + spectrum.imag**2) * (2 / window.sum()) ** 2


def looks(window, mic, back, faded=None):
    """What a network with more than one input takes, from the spectra of the microphone and the expected return: the
    power of each. For one that hears `faded`, the level that must come back by `fading` (dB, by band), also how much of
    the first two is the same sound, as a power too, and that level."""
    out = [power_of(mic, window), power_of(back, window)]
    if faded is None:
        return out
    same = (mic.real * back.real + mic.imag * back.imag) * (2 / window.sum()) ** 2
    return [*out, same, faded]


def fit(bands, same, power, back):
    """How well the expected return fits the microphone in each band: 1 when it is all there is, about 0 when they
    have nothing in common, -1 when it stands on its head. Of what is quieter than NOTHING nobody can tell."""
    sizes = [(p @ bands.down + NOTHING).sqrt() for p in (power, back)]
    return (same @ bands.down) / (sizes[0] * sizes[1])


def network_input(levels, level):
    """Band levels against the running level, limited to a sane range."""
    return (levels - level[..., None]).clamp(*RANGE_DB)
