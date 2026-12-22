"""Training examples: a dry voice, everything else a microphone hears, and the loop around it."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from dfbtrain import features as F
from dfbtrain import loop, rooms

SECONDS = 4
SAMPLES = SECONDS * F.RATE // F.HOP * F.HOP
#: Share of examples without any voice, and with a steady sung note instead of a recorded one.
SILENT, STEADY = 0.05, 0.06
#: How often a recorded voice comes from each collection; those that are missing are left out.
SHARES = {"vctk": 0.5, "vocalset": 0.18, "lmssd": 0.12, "jingju": 0.08, "vocadito": 0.06, "emvd": 0.06}


def steady_note(rng, samples):
    """A sung vowel held without vibrato. Feedback is one tone; a voice has all its harmonics."""
    x = np.zeros(samples)
    vowels = [(730, 1090, 2440), (270, 2290, 3010), (530, 1840, 2480), (570, 840, 2410), (300, 870, 2240)]
    at = 0
    while at < samples:
        n = min(int(rng.uniform(1.0, 3.0) * F.RATE), samples - at)
        t = np.arange(n) / F.RATE
        pitch = np.exp(rng.uniform(np.log(90), np.log(700)))
        phase = 2 * np.pi * np.cumsum(pitch * (1 + 1e-4 * np.cumsum(rng.standard_normal(n)) / 100)) / F.RATE
        formants = vowels[rng.integers(len(vowels))]
        for h in range(1, int(9000 / pitch)):
            f = h * pitch
            size = sum(s / (1 + ((f - c) / (0.12 * c)) ** 2) for c, s in zip(formants, (1, 0.6, 0.3)))
            x[at : at + n] += (size + 0.02) / h**0.5 * np.sin(h * phase)
        edge = np.minimum(1, np.minimum(t / 0.05, (n / F.RATE - t) / 0.1))
        x[at : at + n] *= edge
        at += n + int(rng.uniform(0.05, 0.4) * F.RATE)
    return x


@dataclass
class Batch:
    target: torch.Tensor  # what the microphone would hear with the PA off
    voice: torch.Tensor  # the dry voice alone
    source: torch.Tensor  # the voice in its room, and noise
    setting: loop.Setting


class Material:
    def __init__(self, voices, bank, device, seed):
        self.rng = np.random.default_rng(seed)
        self.random = torch.Generator(device).manual_seed(seed)
        self.device = device
        self.people = {
            kind: [np.load(p, mmap_mode="r") for p in sorted(Path(voices).glob(f"{kind}_*.npy"))]
            for kind in SHARES
        }
        if not self.people["vctk"] or not self.people["vocalset"]:
            raise FileNotFoundError(f"no speech or no singing in {voices}")
        self.kinds = [k for k in SHARES if self.people[k]]
        share = np.array([SHARES[k] for k in self.kinds])
        self.share = share / share.sum()
        banks = [bank] if isinstance(bank, str | Path) else bank
        self.rooms = np.concatenate([rooms.read_bank(b) for b in banks])

    def _voice(self):
        rng = self.rng
        kind = rng.random()
        if kind < SILENT:
            return np.zeros(SAMPLES, np.float32)
        if kind < SILENT + STEADY:
            return steady_note(rng, SAMPLES).astype(np.float32)
        people = self.people[self.kinds[rng.choice(len(self.kinds), p=self.share)]]
        x = people[rng.integers(len(people))]
        at = rng.integers(0, len(x) - SAMPLES)
        return np.asarray(x[at : at + SAMPLES], np.float32) / 32767

    def _uniform(self, n, low, high):
        return low + (high - low) * torch.rand(n, device=self.device, generator=self.random)

    def _noise(self, n):
        """Coloured noise, hum and steady tones, each at level 1, and which of them are tones."""
        t = torch.arange(SAMPLES, device=self.device) / F.RATE
        white = torch.randn(n, SAMPLES, device=self.device, generator=self.random)
        f = torch.fft.rfftfreq(SAMPLES, 1 / F.RATE).to(self.device).clamp(min=30)
        slope = self._uniform(n, -1.2, 0.0)[:, None]
        shape = (f / 1000) ** slope
        for _ in range(3):
            centre = torch.exp(self._uniform(n, np.log(100), np.log(10_000)))[:, None]
            bump = self._uniform(n, -1.5, 1.5)[:, None]
            shape = shape * torch.exp(bump * torch.exp(-((torch.log(f / centre) / 0.4) ** 2)))
        hiss = torch.fft.irfft(torch.fft.rfft(white) * shape, SAMPLES)

        hum = torch.zeros(n, SAMPLES, device=self.device)
        for h in range(1, 10):
            size = self._uniform(n, 0.1, 1)[:, None] / h
            hum += size * torch.sin(2 * np.pi * 50 * h * t + self._uniform(n, 0, 6.28)[:, None])
        tones = torch.zeros(n, SAMPLES, device=self.device)
        for _ in range(3):
            pitch = torch.exp(self._uniform(n, np.log(120), np.log(10_000)))[:, None]
            there = (self._uniform(n, 0, 1) < 0.6)[:, None]
            tones += there * torch.sin(2 * np.pi * pitch * t + self._uniform(n, 0, 6.28)[:, None])
        kinds = torch.stack([hiss, hum + 0.05 * hiss, tones + 0.02 * hiss])
        kinds = kinds / kinds.std(-1, keepdim=True).clamp(min=1e-6)
        pick = torch.multinomial(torch.tensor([0.7, 0.12, 0.18]), n, replacement=True).to(self.device)
        return kinds[pick, torch.arange(n, device=self.device)], pick == 2

    def _own_room(self, voice):
        """The voice's own room: a noise tail 6 to 22 dB below it."""
        n = len(voice)
        size = 1 << 19
        t = torch.arange(F.RATE, device=self.device) / F.RATE
        tail = torch.randn(n, F.RATE, device=self.device, generator=self.random)
        tail = tail * torch.exp(-6.91 * t / self._uniform(n, 0.3, 1.5)[:, None]) * (t > 0.004)
        tail = tail / tail.norm(dim=1, keepdim=True)
        dull = 1 / (1 + (torch.fft.rfftfreq(size, 1 / F.RATE).to(self.device) / 5000) ** 2)
        wet = torch.fft.irfft(torch.fft.rfft(voice, size) * torch.fft.rfft(tail, size) * dull, size)
        return wet[:, : voice.shape[1]] * 10 ** (self._uniform(n, -22, -6)[:, None] / 20)

    def batch(self, n, gain_db):
        """`n` examples whose loop gain ends between the two values of `gain_db`."""
        voice = torch.tensor(np.stack([self._voice() for _ in range(n)]), device=self.device)
        loud = (voice**2).mean(1).sqrt()
        level = self._uniform(n, -55, -20)
        voice = voice / loud.clamp(min=1e-6)[:, None] * 10 ** (level / 20)[:, None]
        noise, tones = self._noise(n)
        noise = noise * 10 ** ((level - self._uniform(n, 5, 40)) / 20)[:, None]
        room = (self._uniform(n, 0, 1) < 0.6)[:, None]
        natural = voice + room * self._own_room(voice)
        source = natural + noise

        end = self._uniform(n, *gain_db)
        rise = (self._uniform(n, 0, 1) < 0.5) * self._uniform(n, 3, 10)
        channel = torch.where(self._uniform(n, 0, 1) < 0.5, level, float("nan"))
        walk = (self._uniform(n, 0, 1) < 0.3) * self._uniform(n, 0.2, 1)
        chosen = self.rng.integers(0, len(self.rooms), n)
        return Batch(
            # The stage and the room belong to the sound; taking them away in the pauses only would
            # sound like a gate. A steady tone is the exception: that is how feedback begins.
            target=torch.where(tones[:, None], natural, source),
            voice=voice,
            source=source,
            setting=loop.Setting(
                rooms=torch.tensor(self.rooms[chosen], device=self.device),
                delay=self._uniform(n, 192, 1200).long(),
                gain_db=torch.stack([end - rise, end], 1),
                walk=walk,
                channel_db=channel,
            ),
        )
