"""The level that must come back, by how the hall fades."""

import numpy as np
import torch
from test_loop import setting

from dfbtrain import fading, hand, loop, rooms, train
from dfbtrain import features as F

WINDOW = torch.tensor(F.windows()[0], dtype=torch.float32)


def error_db(levels, back):
    """How far the expected levels are from the return that was there, dB, (steps, bands), from the second second on."""
    at = 750 // fading.BLOCK
    bands = F.Bands()
    power = F.power_of(F.spectra(back, WINDOW), WINDOW) @ bands.down
    power = power[:, : power.shape[1] // fading.BLOCK * fading.BLOCK].unflatten(1, (-1, fading.BLOCK)).mean(2)
    # From the high tones' wide bands down to 300 Hz. A single frequency goes up and down by itself.
    power, levels = power[:, at:, 6:], 10 ** (levels[:, at : power.shape[1], 6:] / 10)
    smooth = [torch.nn.functional.avg_pool2d(x[:, None], (15, 9), 1)[:, 0] for x in (levels, power)]
    return 10 * torch.log10(smooth[0] / smooth[1])


def noise(n, seed=0):
    x = torch.randn(1, n, generator=torch.Generator().manual_seed(seed))
    # Louder and quieter like words, with pauses.
    t = torch.arange(n) / F.RATE
    return 0.05 * x * (torch.sin(2 * torch.pi * 1.3 * t) > -0.5) * (1.2 + torch.sin(2 * torch.pi * 0.4 * t))


def test_the_expected_level_is_that_of_the_return():
    """With the exact table of the hall, for a canceller that hears the PA and for one that does not, while a hand
    moves."""
    bank = np.stack([rooms.make_room(np.random.default_rng(k)) for k in (4, 5)]).astype(np.float32)
    n = 3 * F.RATE // F.HOP * F.HOP
    voice = noise(n).repeat(2, 1)
    music = noise(n, 1).repeat(2, 1)
    loops = setting(bank, [-6.0, -20.0], [300, 1100])
    loops.feed, loops.after = torch.tensor([0.5, 0.0]), torch.zeros(2)
    loops.hand = hand.path(torch.tensor([3.0, 3.0]), n // F.HOP, torch.Generator().manual_seed(0))
    given = {"music": music * torch.tensor([[1.0], [0.0]]), "loud": torch.ones(2)}
    mic, _, levels = loop.run(voice, loops, tables=train.tables(loops), **given)
    apart = error_db(levels, mic - voice)
    assert apart.mean((1, 2)).abs().max() < 1.5
    assert apart.std((1, 2)).max() < 4


def test_without_a_table_nothing_is_expected():
    hall = fading.Fading(torch.zeros(2, len(fading.GROUPS), fading.PLACES))
    for step in noise(F.HOP * 40).repeat(2, 1).split(F.HOP, 1):
        assert (hall(step) == fading.NOTHING_DB).all()


def test_what_somebody_knows_is_near_the_truth_most_of_the_time():
    truth = 0.1 + torch.rand(
        400, len(fading.GROUPS), fading.PLACES, generator=torch.Generator().manual_seed(0)
    )
    # What comes straight from the loudspeaker.
    truth[:, 2] *= 100
    known = fading.learned(truth, torch.Generator().manual_seed(1))
    nothing = (known == 0).all(2).all(1)
    assert 0.05 < nothing.float().mean() < 0.15
    apart = 10 * torch.log10(known / truth)[~nothing]
    straight = apart[:, 2].mean(1) - apart[:, 8:].mean((1, 2))
    assert 0.05 < (straight < -12).float().mean() < 0.2
    hall = apart[:, 8:].mean((1, 2))
    assert 0.75 < (hall.abs() < 6).float().mean() < 0.95 and hall.min() < -10
