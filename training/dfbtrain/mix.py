"""Training examples: a dry voice, everything else a microphone hears, and the loop around it."""

from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path

import numpy as np
import torch

from dfbtrain import features as F
from dfbtrain import hand, loop, rooms

SECONDS = 4
SAMPLES = SECONDS * F.RATE // F.HOP * F.HOP
#: Share of examples without any voice, and with a steady sung note instead of a recorded one.
SILENT, STEADY = 0.05, 0.06
#: Share of examples whose voice ends early, and where, of the whole length. The prepared voices have no long pauses,
#: and a howl that rings on in silence would be a sound the network never met. Nor would it know a pause of 4 s with
#: quiet notes in it, which are no howl: with ends from 0.3 on it took them away, from the third second on.
ENDS, ENDS_AT = 0.3, (0.05, 0.75)
#: How often a recorded voice comes from each collection; those that are missing are left out.
SHARES = {"vctk": 0.5, "vocalset": 0.18, "lmssd": 0.12, "jingju": 0.08, "vocadito": 0.06, "emvd": 0.06}
#: The same for our own voices, when the training is given some. It was half of that while there were only 7 minutes of
#: them; with an hour each of them is still heard less often.
OWN = 0.3
#: And for our own singers, where the folder holds some.
OWN_SUNG = 0.05
#: Of all loops, where the canceller hears the PA in some: how many have one of our singers beside the instruments that
#: the PA plays. In the hall a singer is never without them; left to chance that was one loop in a hundred.
WITH_BAND = 0.08
#: The collections that are speech and not singing.
SPOKEN = ("vctk", "own")
#: What stands behind the voice, and how often. `played` are recorded instruments.
BEHIND = {"hiss": 0.4, "hum": 0.08, "tones": 0.12, "chords": 0.15, "played": 0.25}
INSTRUMENTS = ("guitar", "drums")
#: How often what stands behind the voice comes from the loudspeakers and through the hall, as the music the
#: PA plays does, and not from close by.
THROUGH_HALL = 0.5
#: With the sound of the PA: how loud a canceller gets it, dB, and how long before the first sound of the PA in the
#: microphone its way may begin, seconds.
FEED_DB, SOONER = (-15.0, 15.0), (0.001, 0.01)
#: Of the loops with that sound and with music in the PA, how many play somebody else's voice instead, how many a
#: second instrument, and how many have the same sound on the stage as well; how loud that is against the PA, dB.
OTHERS, SECOND, STRAIGHT, STRAIGHT_DB = 0.2, 0.5, 0.5, (-12.0, 6.0)
#: How far the sound goes out moved, hertz, and the share of loops where it does. It is off unless a
#: microphone has it switched on, so most loops are without it.
SHIFTS, SHIFTED = (1.0, 5.0), 0.3
#: How far the hand moves that holds the microphone, centimetres, and how many hold one. A preacher's, on 27.12.2026,
#: was between 1 and 3.
HAND_CM, IN_HAND = (0.3, 4.0), 0.85
#: How far the body moves it as well, and how many of those in a hand walk. On 28.12.2026 no way of a high tone lasted
#: for half a second while the preacher walked, as with a body of 10 to 30 cm.
WALK_CM, WALKS = (5.0, 50.0), 0.65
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
    source: (
        torch.Tensor
    )  # what is wanted: the voice, its room and the stage. What the PA plays besides belongs to
    # it as well, unless the canceller hears that: then it is a return like any other
    voice: torch.Tensor  # the dry voice alone
    setting: loop.Setting
    played: torch.Tensor  # what the PA plays beside the voice, as loud as it is in the microphone
    straight: (
        torch.Tensor
    )  # how loud the same sound comes from the stage as well, where the canceller hears the PA
    near: torch.Tensor  # and from where, 0 to 1

    def beside(self, setting):
        """What stays of the sound that the PA plays, in the loops of `setting`. Where the canceller does not hear
        the PA, it is all of it, as it is heard in the hall. Elsewhere it is what comes straight from the stage, from
        1.5 m or farther, but never later than the way of the canceller begins: what comes after that nobody can
        tell from the PA."""
        fed = setting.feed > 0
        first = setting.after.clamp(max=210)
        late = (first + self.near * (setting.after - first)).long()
        out = through(self.played * ~fed[:, None], setting.rooms[:, 0])
        # A few at a time: the places of all samples need more of the card than the samples.
        for rows in (fed & (self.straight > 0)).nonzero()[:, 0].split(32):
            at = torch.arange(out.shape[1], device=out.device)[None] - late[rows, None]
            out[rows] = self.played[rows].gather(1, at.clamp(min=0)) * (at >= 0) * self.straight[rows, None]
        return out

    def moved(self, setting):
        """The same sounds in the loops of `setting`: what the loudspeakers play comes through its halls."""
        source = self.source + self.beside(setting) - self.beside(self.setting)
        return replace(self, setting=setting, source=source)

    def loud(self):
        """How much louder than `played` the PA plays it in each loop where the canceller hears it, else nothing.
        Halfway of its walk the microphone hears it as loud as `played`."""
        here, there = self.setting.rooms.unbind(1)
        halfway = here + 0.5 * self.setting.walk[:, None] * (there - here)
        return loudness(self.played * (self.setting.feed > 0)[:, None], halfway)

    def music(self):
        """How loud the PA's music is in the microphone where the canceller hears it, as a power: the mean of the
        way it walks."""
        walk, out = self.setting.walk, torch.zeros_like(self.near)
        played = self.played * self.loud()[:, None]
        for rows in played.any(1).nonzero()[:, 0].split(32):
            here, there = (heard_in(played[rows], self.setting.rooms[rows, k]) for k in (0, 1))
            goes = there - here
            # From the one place to the other: here + s * goes, s from nothing to `walk`.
            parts = [(a * b).mean(1) for a, b in ((here, here), (here, goes), (goes, goes))]
            out[rows] = parts[0] + walk[rows] * parts[1] + walk[rows] ** 2 / 3 * parts[2]
        return out * 10 ** (self.setting.reach_db() / 10)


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


def heard_in(x, halls):
    size = x.shape[1] + halls.shape[1]
    wet = torch.fft.rfft(x, size) * torch.fft.rfft(halls, size)
    return torch.fft.irfft(wet, size)[:, : x.shape[1]]


def _in_halls(x, halls):
    """Each sound through its hall, and how much louder it has to be to come out as loud as before. A few at a
    time, and no silence: beside a training there is little room on a card."""
    for rows in x.any(1).nonzero()[:, 0].split(32) if x.any() else ():
        wet = heard_in(x[rows], halls[rows])
        yield rows, wet, x[rows].std(1) / wet.std(1).clamp(min=1e-9)


def through(x, halls):
    """Each sound as it is heard through its hall, as loud as before."""
    out = torch.zeros_like(x)
    for rows, wet, loud in _in_halls(x, halls):
        out[rows] = wet * loud[:, None]
    return out


def loudness(x, halls):
    """How much louder each sound has to be played to be heard as loud as it is; 0 for silence."""
    out = torch.zeros(len(x), device=x.device)
    for rows, _, loud in _in_halls(x, halls):
        out[rows] = loud
    return out


def first_sound(halls):
    """Samples until the first sound of each hall, (batch, places, taps): no more than 14 dB below the loudest."""
    size = halls.abs()
    return (size > 0.2 * size.amax(-1, keepdim=True)).int().argmax(-1).amin(1)


class Material:
    def __init__(self, voices, bank, stage, device, seed, own=None):
        """`own`: a folder from `dfbtrain.own`, whose rooms come as often as their number says."""
        self.rng = np.random.default_rng(seed)
        self.behind = Behind(stage, device, seed)
        # Not the dice of `behind`, else everything there hangs on how far the hand moves.
        self.sways = torch.Generator(device).manual_seed(seed + 1_000_003)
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
            for kind, files, part in (("own", "voice_*.npy", OWN), ("own sung", "sung_*.npy", OWN_SUNG)):
                if takes := [np.load(p, mmap_mode="r") for p in sorted(Path(own).glob(files))]:
                    self.people[kind] = takes
                    self.kinds.append(kind)
                    self.share = np.append(self.share * (1 - part), part)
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
        return self._take(self.kinds[rng.choice(len(self.kinds), p=share)])

    def _take(self, kind):
        """A piece of somebody of this kind."""
        people = self.people[kind]
        x = people[self.rng.integers(len(people))]
        at = self.rng.integers(0, len(x) - SAMPLES)
        return np.asarray(x[at : at + SAMPLES], np.float32) / 32767

    def shift(self, n):
        there = self.behind.uniform(n, 0, 1) < SHIFTED
        return there * self.behind.uniform(n, *SHIFTS)

    def hand(self, n):
        """Some microphones are on a stand, and most of the others are with somebody who walks."""
        dice = torch.rand(4, n, device=self.device, generator=self.sways)

        def far(between, dice):
            low, high = np.log(between)
            return torch.exp(low + (high - low) * dice)

        held = dice[1] < IN_HAND
        walk = far(WALK_CM, dice[2]) * (held & (dice[3] < WALKS))
        return hand.path(far(HAND_CM, dice[0]) * held, SAMPLES // F.HOP, self.sways, walk)

    def until(self, n):
        """One while the voice is there, zero after it, with a fade of 20 ms."""
        end = self.behind.uniform(n, *ENDS_AT) * SAMPLES
        end = torch.where(self.behind.uniform(n, 0, 1) < ENDS, end, float("inf"))[:, None]
        return ((end - torch.arange(SAMPLES, device=self.device)) / (0.02 * F.RATE)).clamp(0, 1)

    def _band(self, played, sung):
        """What a PA plays in a service, instead of one instrument: somebody else's voice, or two instruments. Each
        at level 1."""
        dice = self.behind.uniform(len(played), 0, 1)
        others, two = dice < OTHERS, dice > 1 - SECOND
        out = played.clone()
        for k in others.nonzero()[:, 0].tolist():
            out[k] = torch.tensor(self._voice(sung), device=self.device)
        if count := int(two.sum()):
            out[two] += self.behind.draw(count)
        return out / out.std(-1, keepdim=True).clamp(min=1e-6)

    def batch(self, n, gain_db, sung=None, fed=0.0, feed=None):
        """`n` examples whose loop gain ends between the two values of `gain_db`. In a share `fed` of them the
        canceller hears all that the PA plays. `feed` (n): how loud, for those that will go on in a loop where that
        is known already, else NaN."""
        voice = torch.tensor(np.stack([self._voice(sung) for _ in range(n)]), device=self.device)
        singers = torch.zeros(n, dtype=torch.bool, device=self.device)
        if fed and "own sung" in self.people:
            singers = self.behind.uniform(n, 0, 1) < WITH_BAND
            for k in singers.nonzero()[:, 0].tolist():
                voice[k] = torch.tensor(self._take("own sung"), device=self.device)
        loud = (voice**2).mean(1).sqrt()
        level = self.behind.uniform(n, -55, -20)
        # A take in which somebody only breathes once is none.
        voice = voice * (loud > 1e-4)[:, None] / loud.clamp(min=1e-4)[:, None] * 10 ** (level / 20)[:, None]
        chosen = self.rng.integers(0, len(self.rooms), n)
        halls = torch.tensor(np.stack([self.rooms[k] for k in chosen]), device=self.device)
        delay = self.behind.uniform(n, 192, 1200).long()
        own = 10 ** (self.behind.uniform(n, *FEED_DB) / 20) * ((self.behind.uniform(n, 0, 1) < fed) | singers)
        feed = own if feed is None else torch.where(feed.isnan(), own, feed)
        sooner = self.behind.uniform(n, *SOONER) * F.RATE
        after = (delay + first_sound(halls) - sooner).clamp(min=0)
        behind = self.behind.draw(n)
        # A loop that goes on without the sound of the PA has none for a singer either.
        singers &= feed > 0
        if singers.any():
            behind[singers] = self.behind.played(int(singers.sum()))
        there = ((self.behind.uniform(n, 0, 1) < THROUGH_HALL) | singers)[:, None]
        rows = there[:, 0] & (feed > 0)
        if rows.any():
            behind[rows] = self._band(behind[rows], sung)
        behind = behind * 10 ** ((level - self.behind.uniform(n, 5, 40)) / 20)[:, None]
        played = there * behind
        straight = 10 ** (self.behind.uniform(n, *STRAIGHT_DB) / 20)
        # Beside silence no return is small enough, so without a voice there is always something that stays.
        straight = straight * (~voice.any(1) | (self.behind.uniform(n, 0, 1) < STRAIGHT))
        voice = voice * self.until(n)
        room = (self.behind.uniform(n, 0, 1) < 0.6)[:, None]
        source = voice + room * self.behind.own_room(voice) + ~there * behind

        end = self.behind.uniform(n, *gain_db)
        rise = (self.behind.uniform(n, 0, 1) < 0.5) * self.behind.uniform(n, 3, 10)
        channel = torch.where(self.behind.uniform(n, 0, 1) < 0.5, level, float("nan"))
        walk = (self.behind.uniform(n, 0, 1) < 0.3) * self.behind.uniform(n, 0.2, 1)
        batch = Batch(
            # The stage and the room belong to the sound; taking them away in the pauses only would
            # sound like a gate. Tones too: whether one is feedback, only the expected return tells.
            source=source,
            voice=voice,
            played=played,
            straight=straight,
            near=self.behind.uniform(n, 0, 1),
            setting=loop.Setting(
                rooms=halls,
                delay=delay,
                gain_db=torch.stack([end - rise, end], 1),
                walk=walk,
                channel_db=channel,
                shift=self.shift(n),
                feed=feed,
                after=after,
                hand=self.hand(n),
            ),
        )
        batch.source += batch.beside(batch.setting)
        return batch
