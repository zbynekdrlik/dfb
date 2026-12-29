"""Rooms: impulse responses from the loudspeakers to a microphone on the stage.

A box-shaped hall. Early reflections come from the image method, the late part is a noise tail
that dies away faster at high frequencies. The microphone never stands in front of the PA, so the
direct sound arrives with its highs turned down. Every room has two microphone places, `a` and a
step away `b`, and is scaled so that the loudest frequency of place `a` has the size 1: a loop gain
of 0 dB is then close to the point where it rings.
"""

import argparse
import struct
from pathlib import Path

import numpy as np
from scipy import signal

RATE = 48_000
TAPS = 24_000
MAGIC = b"DFIR1"
SPEED = 343.0
ORDER = 6


def _images(size, source, places, walls):
    """Delay (samples) and size of each reflection, for each place: arrays (places, images)."""
    n = np.arange(-ORDER, ORDER + 1)
    grid = np.stack(np.meshgrid(n, n, n, indexing="ij"), -1).reshape(-1, 3)
    delays, sizes = [], []
    for flip in np.stack(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij"), -1).reshape(-1, 3):
        image = (1 - 2 * flip) * source + 2 * grid * size
        bounces = np.abs(grid - flip) @ walls[:, 0] + np.abs(grid) @ walls[:, 1]
        keep = np.abs(2 * grid - flip).sum(1) <= ORDER
        distance = np.linalg.norm(image[None, keep] - places[:, None], axis=-1)
        delays.append(distance / SPEED * RATE)
        sizes.append(10 ** (bounces[keep] / 20)[None] / np.maximum(distance, 0.5))
    return np.concatenate(delays, 1), np.concatenate(sizes, 1)


def _tail(rng, rt60):
    """Noise whose octave bands die away with their own reverberation time."""
    t = np.arange(TAPS) / RATE
    noise = rng.standard_normal(TAPS)
    out = np.zeros(TAPS)
    edges = [60, 250, 1000, 4000, 16_000]
    for low, high, share in zip(edges, edges[1:], (1.1, 1.0, 0.8, 0.45)):
        sos = signal.butter(2, [low, high], "band", fs=RATE, output="sos")
        out += signal.sosfilt(sos, noise) * np.exp(-6.91 * t / (rt60 * share))
    return out


def _peaks(rng, count, lowest, highest):
    """Broad peaks and dips of so many dB."""
    sos = []
    for _ in range(count):
        w = 2 * np.pi * np.exp(rng.uniform(np.log(120), np.log(8000))) / RATE
        a = 10 ** (rng.uniform(lowest, highest) / 40)
        alpha = np.sin(w) / (2 * rng.uniform(0.7, 4))
        c = -2 * np.cos(w)
        sos.append(np.array([[1 + alpha * a, c, 1 - alpha * a, 1 + alpha / a, c, 1 - alpha / a]]))
        sos[-1] /= sos[-1][0, 3]
    return sos


def pa_colour(rng):
    """The colour of the PA: its band limits and a few broad peaks and dips."""
    limits = [
        signal.butter(4, rng.uniform(60, 120), "high", fs=RATE, output="sos"),
        signal.butter(2, rng.uniform(10_000, 18_000), "low", fs=RATE, output="sos"),
    ]
    return np.concatenate(limits + _peaks(rng, rng.integers(3, 7), -8, 6))


def _shelf(hz, db):
    """All above `hz` louder by so many dB."""
    w, a = 2 * np.pi * hz / RATE, 10 ** (db / 40)
    c, s = np.cos(w), np.sin(w) * np.sqrt(2 * a)
    up = [a * (a + 1 + (a - 1) * c + s), -2 * a * (a - 1 + (a + 1) * c), a * (a + 1 + (a - 1) * c - s)]
    down = [a + 1 - (a - 1) * c + s, 2 * (a - 1 - (a + 1) * c), a + 1 - (a - 1) * c - s]
    return np.array([up + down]) / down[0]


def slight_colour(rng):
    """What another day, another hand and another place change in a PA and a channel that are known: a few broad
    peaks and dips of up to 3 dB, and the high tones as a whole, for they come and go with the way the microphone
    looks. Up to 6 dB more of them: a hall that whistles there has to be heard often enough."""
    high = _shelf(np.exp(rng.uniform(np.log(3000), np.log(6000))), rng.uniform(-3, 6))
    return np.concatenate([high, *_peaks(rng, 3, -3, 3)])


def make_room(rng):
    """Two impulse responses, shape (2, TAPS)."""
    size = rng.uniform([10, 8, 4], [30, 20, 10])
    rt60 = rng.uniform(0.6, 2.0)
    speaker = np.array([rng.uniform(1, 4), rng.uniform(1, size[1] - 1), rng.uniform(2.5, size[2] - 0.5)])
    a = np.array([rng.uniform(1, 6), rng.uniform(1.5, size[1] - 1.5), rng.uniform(1.2, 1.8)])
    angle, step = rng.uniform(0, 2 * np.pi), rng.uniform(0.3, 1.5)
    b = a + step * np.array([np.cos(angle), np.sin(angle), 0])
    b[:2] = np.clip(b[:2], 0.5, size[:2] - 0.5)
    walls = -rng.uniform(0.7, 3.5, (3, 2))
    delays, sizes = _images(size, speaker, np.stack([a, b]), walls)

    dull = signal.butter(1, 1000, "low", fs=RATE, output="sos")
    behind = 10 ** (-rng.uniform(6, 20) / 20)
    tail, level = _tail(rng, rt60), rng.uniform(0.25, 1.0)
    colour = pa_colour(rng)
    irs = np.zeros((2, TAPS))
    for k in range(2):
        whole = np.floor(delays[k]).astype(int)
        part = delays[k] - whole
        first = np.argmin(delays[k])
        early = np.zeros(TAPS + 1)
        inside = whole < TAPS
        inside[first] = False
        np.add.at(early, whole[inside], sizes[k, inside] * (1 - part[inside]))
        np.add.at(early, whole[inside] + 1, sizes[k, inside] * part[inside])
        # The direct sound: full below 1 kHz, `behind` above it.
        direct = np.zeros(TAPS)
        direct[whole[first]] = sizes[k, first]
        direct = behind * direct + (1 - behind) * signal.sosfilt(dull, direct)
        ir = early[:TAPS] + direct
        start = min(whole[first] + int(0.02 * RATE), TAPS - 1)
        # The late sound is as strong as the last early reflections before it.
        near = np.sqrt(np.mean(ir[max(0, start - 960) : start] ** 2)) + 1e-9
        late = np.roll(tail, start) * (np.arange(TAPS) >= start)
        ir += late * level * near / (np.std(tail[:960]) + 1e-9)
        irs[k] = signal.sosfilt(colour, ir)
    return finish(irs)


def finish(irs):
    """Fades out at the end and scales the loudest frequency of the first place to 1."""
    fade = np.ones(TAPS)
    fade[-2400:] = np.linspace(1, 0, 2400)
    irs = irs * fade
    return irs / np.abs(np.fft.rfft(irs[0], 1 << 17)).max()


def make_bank(path, count, seed):
    """Writes `count` rooms in the DFIR1 format that `dfb-bench` reads."""
    rng = np.random.default_rng(seed)
    write_bank(path, (make_room(rng) for _ in range(count)), count)


def write_bank(path, made, count):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A training that is running reads from the old file until it ends.
    new = path.with_suffix(".new")
    with new.open("wb") as f:
        for k, room in enumerate(made):
            if k == 0:
                f.write(MAGIC + struct.pack("<4I", RATE, count, TAPS, len(room)))
            f.write(room.astype("<f4").tobytes())
    new.replace(path)


def read_bank(path):
    """All rooms of a bank, shape (count, 2, taps)."""
    with open(path, "rb") as f:
        head = f.read(21)
    if head[:5] != MAGIC:
        raise ValueError(f"{path} is not a room bank")
    rate, count, taps, places = struct.unpack("<4I", head[5:])
    if rate != RATE:
        raise ValueError(f"{path} has the rate {rate}")
    # Only what is used comes into the memory, which others need as well.
    return np.memmap(path, "<f4", "r", 21, (count, places, taps))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path")
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    make_bank(args.path, args.count, args.seed)
