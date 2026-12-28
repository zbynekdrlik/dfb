"""How loud the return must be, by how the hall fades, as `crates/dfb-core/src/fading.rs` has it.

What was sent to the PA comes back later and quieter, and how much quieter for each delay and frequency is a table of the
hall. It says nothing about the phase. So a hand that moves does not harm it, while a canceller loses the way of high
tones there and expects too little: 6 to 10 dB in our hall, this within 3 dB.
"""

import torch

from dfbtrain import features as F

#: The power that was sent is remembered as the mean of so many steps, 5.3 ms.
BLOCK = 4
#: Groups of delays: so many of so many blocks each. 24 groups, 683 ms.
GROUPS = [1] * 8 + [2] * 4 + [4] * 4 + [8] * 4 + [16] * 4
BLOCKS = sum(GROUPS)
#: The table has a place at every eighth frequency of a spectrum, 375 Hz apart, and is even between them.
EVERY = 8
PLACES = F.BINS // EVERY + 1
#: What is expected where nothing is known, dB.
NOTHING_DB = -200.0


def _hats(bins, per_place):
    """How much each of `bins` frequencies counts at each place, (bins, PLACES)."""
    at = torch.arange(bins) / per_place
    return (1 - (at[:, None] - torch.arange(PLACES)).abs()).clamp(min=0)


def table(ways, delay):
    """The table of each hall, (batch, groups, PLACES), from its ways (batch, taps) and what passes before (samples)."""
    size, device = 4096, ways.device
    # A step hears what was played up to the step before, and a block is on average two steps older when it is in use.
    ends = torch.tensor([0, *GROUPS]).cumsum(0) * BLOCK * F.HOP + 3 * F.HOP
    ends[0] = 0
    hats = _hats(size // 2 + 1, EVERY * size // F.N_FFT).to(device)
    hats = hats / hats.sum(0)
    out = torch.zeros(len(ways), len(GROUPS), PLACES, device=device)
    taps = torch.arange(ways.shape[1], device=device)
    whole = torch.zeros(len(ways), size, device=device)
    at = taps[None] + delay[:, None]
    for g, (first, end) in enumerate(zip(ends[:-1].tolist(), ends[1:].tolist())):
        # Longer than a transform: folded onto itself, which keeps the power of a sound without order.
        whole.zero_()
        whole.scatter_add_(1, at % size, ways * ((at >= first) & (at < end)))
        s = torch.fft.rfft(whole)
        out[:, g] = (s.real**2 + s.imag**2) @ hats
    return out


def without_straight(tables):
    """The tables without what comes straight from the loudspeaker: only the hall, which is alone from 43 ms on."""
    return tables.minimum(2 * tables[:, 8:12].mean(1, keepdim=True))


def beside(tables, random=None):
    """The tables as somebody knows them who has listened for a while: some dB beside the truth."""
    n, groups, places = tables.shape
    dice = {"generator": random, "device": tables.device}
    # Learned beside our own voices, in a hand, it was 1 to 2 dB beside the truth, here and there 3 (28.12.2026).
    coarse = 2.5 * torch.randn(n, 1, 6, 9, **dice)
    wrong = torch.nn.functional.interpolate(coarse, (groups, places), mode="bilinear")[:, 0]
    return tables * 10 ** ((wrong + 2.0 * torch.randn(n, 1, 1, **dice)) / 10)


def learned(tables, random=None):
    """The tables as they are known in a service: most of them some dB `beside` the truth, one of ten far too quiet
    because the listening has just begun, one of ten not at all, and one of twenty is that of another hall. What comes
    straight from the loudspeaker is missing in one of ten: the slow search has to say when it comes, for the voice still
    sounds then, and hardly ever is it heard alone, as the hall is that fades after a word."""
    n = len(tables)
    dice = {"generator": random, "device": tables.device}
    kind, quiet, straight = torch.rand(3, n, 1, 1, **dice)
    known = torch.where(straight < 0.1, without_straight(tables), tables)
    known = beside(torch.where(kind > 0.95, known.roll(1, 0), known), random)
    known = torch.where(kind < 0.1, known * 10 ** (-0.5 - 1.5 * quiet), known)
    return torch.where((kind >= 0.1) & (kind < 0.2), 0.0, known)


def blocks(samples):
    """How many levels `loop.run` gives for a sound."""
    return -(-samples // F.HOP // BLOCK)


class Fading:
    """Step by step for many loops, each with its own table (batch, groups, PLACES)."""

    def __init__(self, tables):
        batch, _, _ = tables.shape
        device = tables.device
        window, _ = F.windows()
        self.window = torch.tensor(window, dtype=torch.float32, device=device)
        self.bands = F.Bands().to(device)
        # The table at each band.
        edges = torch.tensor(F.band_edges(), device=device)
        middle = (edges[:-1] + edges[1:] - 1) / 2 / EVERY
        place = middle.long().clamp(max=PLACES - 2)
        self.way = torch.lerp(tables[..., place], tables[..., place + 1], middle - place)
        self.sound = torch.zeros(batch, F.N_FFT, device=device)
        self.sum = torch.zeros(batch, F.BANDS, device=device)
        # Twice, so that the last blocks always stand in a row, the newest first.
        self.past = torch.zeros(batch, 2 * BLOCKS, F.BANDS, device=device)
        self.steps = 0
        self.level = torch.full((batch, F.BANDS), NOTHING_DB, device=device)

    def __call__(self, sent):
        """The level of each band that is expected in this step, dB. `sent` is the newest that was played."""
        if self.steps % BLOCK == 0 and self.steps:
            slot = -(self.steps // BLOCK) % BLOCKS
            self.past[:, slot] = self.past[:, slot + BLOCKS] = self.sum / BLOCK
            self.sum.zero_()
            expected, at = 0.0, slot
            for g, blocks in enumerate(GROUPS):
                expected = expected + self.way[:, g] * self.past[:, at : at + blocks].mean(1)
                at += blocks
            self.level = 10 * torch.log10(expected + 10 ** (NOTHING_DB / 10))
        self.sound = torch.cat([self.sound[:, F.HOP :], sent], 1)
        self.sum += F.power_of(torch.fft.rfft(self.sound * self.window), self.window) @ self.bands.down
        self.steps += 1
        return self.level
