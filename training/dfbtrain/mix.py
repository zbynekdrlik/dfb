"""Training examples: a dry voice, everything else a microphone hears, and the loop around it."""

from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path

import numpy as np
import torch

from dfbtrain import features as F
from dfbtrain import loop, rooms

SECONDS = 4
SAMPLES = SECONDS * F.RATE // F.HOP * F.HOP
#: Share of examples without any voice, and with a steady sung note instead of a recorded one.
SILENT, STEADY = 0.05, 0.06
#: Share of examples whose voice ends early. The prepared voices have no long pauses, and a howl that
#: rings on in silence would be a sound the network never met.
ENDS = 0.25
#: How often a recorded voice comes from each collection; those that are missing are left out.
SHARES = {"vctk": 0.5, "vocalset": 0.18, "lmssd": 0.12, "jingju": 0.08, "vocadito": 0.06, "emvd": 0.06}
#: The same for our own voice, when the training is given one.
OWN = 0.15
#: The collections that are speech and not singing.
SPOKEN = ("vctk", "own")
#: What stands behind the voice, and how often. `played` are recorded instruments.
BEHIND = {"hiss": 0.4, "hum": 0.08, "tones": 0.12, "chords": 0.15, "played": 0.25}
INSTRUMENTS = ("guitar", "drums")
#: How often what stands behind the voice comes from the loudspeakers and through the hall, as the music the
#: PA plays does, and not from close by.
THROUGH_HALL = 0.5
#: How far the sound goes out moved, hertz, and the share of loops where it does. It is off unless a
#: microphone has it switched on, so most loops are without it.
SHIFTS, SHIFTED = (1.0, 5.0), 0.3
#: Chords in half tones above the lowest note.
CHORDS = ((0, 4, 7, 12), (0, 3, 7, 12), (0, 5, 7, 12), (0, 7, 12, 19), (0, 4, 7, 11))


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
        # Every harmonic is the one before turned by the phase: much quicker than a sine for each.
        turn = np.exp(1j * phase)
        wave = turn.copy()
        for h in range(1, int(9000 / pitch)):
            f = h * pitch
            size = sum(s / (1 + ((f - c) / (0.12 * c)) ** 2) for c, s in zip(formants, (1, 0.6, 0.3)))
            x[at : at + n] += (size + 0.02) / h**0.5 * wave.imag
            wave *= turn
        edge = np.minimum(1, np.minimum(t / 0.05, (n / F.RATE - t) / 0.1))
        x[at : at + n] *= edge
        at += n + int(rng.uniform(0.05, 0.4) * F.RATE)
    return x


@dataclass
class Batch:
    source: torch.Tensor  # what the microphone would hear with the PA off; also what is wanted
    voice: torch.Tensor  # the dry voice alone
    setting: loop.Setting
    played: torch.Tensor  # what the loudspeakers play beside the voice, before it went through the hall

    def moved(self, setting):
        """The same sounds in the loops of `setting`: what the loudspeakers play comes through its halls."""
        there, here = (through(self.played, s.rooms[:, 0]) for s in (setting, self.setting))
        return replace(self, setting=setting, source=self.source + there - here)


def rolled(batch):
    """Every example in the place of the one before it, with all that belongs to it."""
    if is_dataclass(batch):
        return replace(batch, **{f.name: rolled(getattr(batch, f.name)) for f in fields(batch)})
    return batch.roll(1, 0)


def join(batches, order):
    """One batch of several, its examples in this order."""

    def rows(parts):
        if is_dataclass(kind := type(parts[0])):
            return kind(**{f.name: rows([getattr(p, f.name) for p in parts]) for f in fields(kind)})
        return torch.cat(parts)[order]

    return rows(batches)


class Behind:
    """What stands behind a voice: hiss, hum, tones, held chords and recorded instruments."""

    def __init__(self, stage, device, seed):
        self.rng = np.random.default_rng(seed)
        self.random = torch.Generator(device).manual_seed(seed)
        self.dice = torch.Generator().manual_seed(seed)
        self.device = device
        self.players = [
            [np.load(p, mmap_mode="r") for p in sorted(Path(stage).glob(f"{kind}_*.npy"))]
            for kind in INSTRUMENTS
        ]
        if not all(self.players):
            raise FileNotFoundError(f"an instrument is missing in {stage}")

    def uniform(self, n, low, high):
        return low + (high - low) * torch.rand(n, device=self.device, generator=self.random)

    def draw(self, n):
        """What stands behind the voice, each at level 1."""
        kinds = torch.tensor(list(BEHIND.values()))
        pick = torch.multinomial(kinds, n, replacement=True, generator=self.dice).to(self.device)
        out = torch.zeros(n, SAMPLES, device=self.device)
        for k, name in enumerate(BEHIND):
            chosen = pick == k
            if count := int(chosen.sum()):
                out[chosen] = getattr(self, name)(count)
        return out / out.std(-1, keepdim=True).clamp(min=1e-6)

    def hiss(self, n):
        """Coloured noise at level 1."""
        white = torch.randn(n, SAMPLES, device=self.device, generator=self.random)
        f = torch.fft.rfftfreq(SAMPLES, 1 / F.RATE).to(self.device).clamp(min=30)
        slope = self.uniform(n, -1.2, 0.0)[:, None]
        shape = (f / 1000) ** slope
        for _ in range(3):
            centre = torch.exp(self.uniform(n, np.log(100), np.log(10_000)))[:, None]
            bump = self.uniform(n, -1.5, 1.5)[:, None]
            shape = shape * torch.exp(bump * torch.exp(-((torch.log(f / centre) / 0.4) ** 2)))
        x = torch.fft.irfft(torch.fft.rfft(white) * shape, SAMPLES)
        return x / x.std(-1, keepdim=True)

    def _time(self):
        return torch.arange(SAMPLES, device=self.device) / F.RATE

    def hum(self, n):
        x = 0.05 * self.hiss(n)
        for h in range(1, 10):
            size = self.uniform(n, 0.1, 1)[:, None] / h
            x += size * torch.sin(2 * np.pi * 50 * h * self._time() + self.uniform(n, 0, 6.28)[:, None])
        return x

    def tones(self, n):
        x = 0.02 * self.hiss(n)
        for _ in range(3):
            pitch = torch.exp(self.uniform(n, np.log(120), np.log(10_000)))[:, None]
            there = (self.uniform(n, 0, 1) < 0.6)[:, None]
            x += there * torch.sin(2 * np.pi * pitch * self._time() + self.uniform(n, 0, 6.28)[:, None])
        return x

    def chords(self, n):
        """Held chords as of an organ, strings or a flute, most with a change to another one."""
        t = self._time()
        change, soft = self.uniform(n, 0.5, 5)[:, None], self.uniform(n, 0.02, 0.4)[:, None]
        fall = ((self.uniform(n, 0, 1) < 0.5) * self.uniform(n, 0, 1.5))[:, None]
        steep = self.uniform(n, 0.7, 3)[:, None]
        shake = ((self.uniform(n, 0, 1) < 0.5) * self.uniform(n, 0, 0.006))[:, None]
        quick = 2 * np.pi * self.uniform(n, 4, 6.5)[:, None]
        bent = 2 * np.pi * (t + shake * torch.sin(quick * t) / quick)
        x = 0.01 * self.hiss(n)
        for since, there in ((t + 0.5, change - t), (t - change, t - change)):
            size = (there / soft).clamp(0, 1) * torch.exp(-fall * since.clamp(min=0))
            lowest = torch.exp(self.uniform(n, np.log(55), np.log(440)))
            chord = torch.tensor(CHORDS)[torch.randint(len(CHORDS), (n,), generator=self.dice)]
            for step in chord.to(self.device).T:
                pitch = (lowest * 2 ** (step / 12))[:, None]
                for h in range(1, 9):
                    phase = self.uniform(n, 0, 6.28)[:, None]
                    x += size * h**-steep * (h * pitch < 12_000) * torch.sin(h * pitch * bent + phase)
        return x + self.own_room(x)

    def played(self, n):
        """Recorded instruments, each kind as often as the others."""
        pieces = []
        for _ in range(n):
            players = self.players[self.rng.integers(len(self.players))]
            x = players[self.rng.integers(len(players))]
            at = self.rng.integers(0, len(x) - SAMPLES)
            pieces.append(np.asarray(x[at : at + SAMPLES], np.float32) / 32767)
        x = torch.tensor(np.stack(pieces), device=self.device)
        return x + self.own_room(x)

    def own_room(self, voice):
        """The own room of a voice or an instrument: a noise tail 6 to 22 dB below it."""
        n = len(voice)
        size = 1 << 19
        t = torch.arange(F.RATE, device=self.device) / F.RATE
        tail = torch.randn(n, F.RATE, device=self.device, generator=self.random)
        tail = tail * torch.exp(-6.91 * t / self.uniform(n, 0.3, 1.5)[:, None]) * (t > 0.004)
        tail = tail / tail.norm(dim=1, keepdim=True)
        dull = 1 / (1 + (torch.fft.rfftfreq(size, 1 / F.RATE).to(self.device) / 5000) ** 2)
        wet = torch.fft.irfft(torch.fft.rfft(voice, size) * torch.fft.rfft(tail, size) * dull, size)
        return wet[:, : voice.shape[1]] * 10 ** (self.uniform(n, -22, -6)[:, None] / 20)


def through(x, halls):
    """Each sound as it is heard through its hall, as loud as before. A few at a time, and no silence: beside
    a training there is little room on a card."""
    size, out = x.shape[1] + halls.shape[1], torch.zeros_like(x)
    for rows in x.any(1).nonzero()[:, 0].split(32):
        wet = torch.fft.rfft(x[rows], size) * torch.fft.rfft(halls[rows], size)
        wet = torch.fft.irfft(wet, size)[:, : x.shape[1]]
        out[rows] = wet * x[rows].std(1, keepdim=True) / wet.std(1, keepdim=True).clamp(min=1e-9)
    return out


class Material:
    def __init__(self, voices, bank, stage, device, seed, own=None):
        """`own`: a folder from `dfbtrain.own`, whose rooms come as often as their number says."""
        self.rng = np.random.default_rng(seed)
        self.behind = Behind(stage, device, seed)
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
        if own is not None:
            self.people["own"] = [np.load(p, mmap_mode="r") for p in sorted(Path(own).glob("voice_*.npy"))]
            self.kinds.append("own")
            self.share = np.append(self.share * (1 - OWN), OWN)
            banks = [*banks, Path(own) / "rooms.dfir"]
        self.rooms = [room for b in banks for room in rooms.read_bank(b)]

    def _voice(self, sung=None):
        """`sung`: the share of singing among the recorded voices, else as in `SHARES`."""
        rng, share = self.rng, self.share
        if sung is not None:
            spoken = np.array([k in SPOKEN for k in self.kinds])
            alone = share / np.where(spoken, share[spoken].sum(), share[~spoken].sum())
            share = np.where(spoken, 1 - sung, sung) * alone
        kind = rng.random()
        if kind < SILENT:
            return np.zeros(SAMPLES, np.float32)
        if kind < SILENT + STEADY:
            return steady_note(rng, SAMPLES).astype(np.float32)
        people = self.people[self.kinds[rng.choice(len(self.kinds), p=share)]]
        x = people[rng.integers(len(people))]
        at = rng.integers(0, len(x) - SAMPLES)
        return np.asarray(x[at : at + SAMPLES], np.float32) / 32767

    def shift(self, n):
        there = self.behind.uniform(n, 0, 1) < SHIFTED
        return there * self.behind.uniform(n, *SHIFTS)

    def until(self, n):
        """One while the voice is there, zero after it, with a fade of 20 ms."""
        end = self.behind.uniform(n, 0.3, 0.75) * SAMPLES
        end = torch.where(self.behind.uniform(n, 0, 1) < ENDS, end, float("inf"))[:, None]
        return ((end - torch.arange(SAMPLES, device=self.device)) / (0.02 * F.RATE)).clamp(0, 1)

    def batch(self, n, gain_db, sung=None):
        """`n` examples whose loop gain ends between the two values of `gain_db`."""
        voice = torch.tensor(np.stack([self._voice(sung) for _ in range(n)]), device=self.device)
        loud = (voice**2).mean(1).sqrt()
        level = self.behind.uniform(n, -55, -20)
        voice = voice / loud.clamp(min=1e-6)[:, None] * 10 ** (level / 20)[:, None]
        chosen = self.rng.integers(0, len(self.rooms), n)
        halls = torch.tensor(np.stack([self.rooms[k] for k in chosen]), device=self.device)
        behind = self.behind.draw(n)
        there = (self.behind.uniform(n, 0, 1) < THROUGH_HALL)[:, None]
        behind = behind * 10 ** ((level - self.behind.uniform(n, 5, 40)) / 20)[:, None]
        played = there * behind
        behind = torch.where(there, through(played, halls[:, 0]), behind)
        voice = voice * self.until(n)
        room = (self.behind.uniform(n, 0, 1) < 0.6)[:, None]
        source = voice + room * self.behind.own_room(voice) + behind

        end = self.behind.uniform(n, *gain_db)
        rise = (self.behind.uniform(n, 0, 1) < 0.5) * self.behind.uniform(n, 3, 10)
        channel = torch.where(self.behind.uniform(n, 0, 1) < 0.5, level, float("nan"))
        walk = (self.behind.uniform(n, 0, 1) < 0.3) * self.behind.uniform(n, 0.2, 1)
        return Batch(
            # The stage and the room belong to the sound; taking them away in the pauses only would
            # sound like a gate. Tones too: whether one is feedback, only the expected return tells.
            source=source,
            voice=voice,
            played=played,
            setting=loop.Setting(
                rooms=halls,
                delay=self.behind.uniform(n, 192, 1200).long(),
                gain_db=torch.stack([end - rise, end], 1),
                walk=walk,
                channel_db=channel,
                shift=self.shift(n),
            ),
        )
