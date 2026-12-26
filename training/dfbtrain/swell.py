"""What the ear hears of a mistake: how far something stands out beside the voice.

The same idea as `crates/dfb-bench/src/swell.rs`, on the spectra of the network and with a slope that a
training can follow. A band hides sound 12 dB below it, less and less in the bands beside it and still a
little after it has ended.
"""

import math

import torch

from dfbtrain import features as F

BANDS = 78
#: Two bands for each width of the ear's own filters, from 60 Hz to 16 kHz.
PER_WIDTH = 2.0
HIDES_DB = -12.0
#: How fast the hiding falls towards higher and lower bands, dB for each band, and with every step.
UP_DB, DOWN_DB = 8.0 / PER_WIDTH, 22.0 / PER_WIDTH
AFTER_DB = 2.0 * F.STEP_S / 0.01
#: A look at every fourth step is enough, they overlap by far more, and a card holds only so much.
EVERY = 4
#: Quieter than this against the loud moments nobody hears it in a hall.
FLOOR_DB = -50.0


def _bands(device):
    """The band of each bin; the bins outside of all bands go to one more at the end."""
    hz = torch.arange(F.BINS, device=device) * F.RATE / F.N_FFT
    ear = 21.4 * torch.log10(1 + 0.00437 * hz) - 21.4 * math.log10(1 + 0.00437 * 60)
    band = torch.floor(ear * PER_WIDTH).long()
    return torch.where((band >= 0) & (band < BANDS), band, BANDS)


def _in_bands(power):
    out = torch.zeros(*power.shape[:-1], BANDS + 1, device=power.device, dtype=power.dtype)
    return out.index_add(-1, _bands(power.device), power)[..., :BANDS]


def _falling(level, db, dim):
    """The highest of all levels before, each lower by `db` for every place it lies back."""
    shape = [1] * level.dim()
    shape[dim] = -1
    slope = db * torch.arange(level.shape[dim], device=level.device, dtype=level.dtype).view(shape)
    return (level + slope).cummax(dim).values - slope


@torch.no_grad()
def hidden_db(voice):
    """The level under which the voice hides everything else, for the sizes of its spectra
    (batch, looks, bins): (batch, looks, bands)."""
    power = _in_bands(voice**2)
    loud = 10 * torch.log10(power.sum(-1).quantile(0.9, 1) + 1e-20)
    level = 10 * torch.log10(power + 1e-20) + HIDES_DB
    up = _falling(level, UP_DB, 2)
    down = _falling(level.flip(2), DOWN_DB, 2).flip(2)
    return _falling(torch.maximum(up, down), AFTER_DB * EVERY, 1).maximum(loud[:, None, None] + FLOOR_DB)


def stands_out_db(voice, got, lost=0.0, most=None):
    """How far the difference to the voice stands out in every look and band, dB; zero where the voice
    hides it all. All are the sizes of the spectra of all steps, (batch, steps, bins). What is missing of
    the voice counts `lost` times as much as what is too much, by itself not at all; but not what was
    missing already in `most`, the most that a gain could have let through."""
    voice, got = voice[:, ::EVERY], got[:, ::EVERY]
    could = voice if most is None else torch.minimum(voice, most[:, ::EVERY])
    more, less = (got - voice).clamp(min=0), (could - got).clamp(min=0)
    power = _in_bands(more**2 + lost * less**2)
    return 10 / math.log(10) * torch.log1p(power / 10 ** (hidden_db(voice) / 10))


@torch.no_grad()
def swell_db(voice, got):
    """As in the benchmark, one number for each example: the mean over time of what stands out most, zero
    where the voice hides everything. Turned down or up as a whole counts for nothing."""
    voice, got = voice[:, ::EVERY], got[:, ::EVERY]
    level = (got * voice).sum((1, 2)) / (voice**2).sum((1, 2)).clamp(min=1e-20)
    more = (got / level.clamp(min=1e-6)[:, None, None] - voice).clamp(min=0)
    out = 10 * torch.log10(_in_bands(more**2) + 1e-20) - hidden_db(voice)
    return out.amax(-1).clamp(min=0).mean(1)
