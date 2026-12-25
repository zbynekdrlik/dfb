"""What the ear hears beside a voice, for the training as in the benchmark."""

import math

import torch

from dfbtrain import features as F
from dfbtrain import swell

WINDOW = torch.tensor(F.windows()[0], dtype=torch.float32)


def words(samples=96_000):
    t = torch.arange(samples) / F.RATE
    word = ((t % 0.6) < 0.4).float()
    turn = 2 * torch.pi * torch.cumsum(140 * (1 + 0.05 * torch.sin(3 * t)), 0) / F.RATE
    return t, word, (word * sum(torch.sin(h * turn) / h for h in range(1, 40)) * 0.05)[None]


def sizes(x):
    return F.spectra(x, WINDOW).abs()


def test_only_what_the_voice_does_not_hide_stands_out():
    t, word, voice = words()
    tone = word * torch.sin(2 * torch.pi * 2900 * t) * voice.std() * math.sqrt(2)
    most = lambda x: swell.stands_out_db(sizes(voice), sizes(x)).amax(-1).mean().item()
    assert most(voice) == 0 and most(voice * 0.5) == 0, "less is no whistling"
    assert most(voice + tone * 10 ** (-12 / 20)) > 5
    assert most(voice * (1 + 10 ** (-25 / 20))) < 0.5, "the voice hides it"
    assert most(voice + tone * 10 ** (-70 / 20)) < 0.1, "nobody hears it"


def test_a_tone_after_a_word_is_hidden_only_for_a_moment():
    t, _, voice = words()
    tone = torch.sin(2 * torch.pi * 330 * t) * voice.std() * 10 ** (-25 / 20)
    out = swell.stands_out_db(sizes(voice), sizes(voice + tone)).amax(-1)[0]
    at = lambda seconds: out[round(seconds / (F.STEP_S * swell.EVERY))].item()
    # The first word ends after 0.4 s, the next one begins after 0.6 s.
    assert at(0.3) < 3 and at(0.41) < 6
    assert at(0.58) > at(0.41) + 6


def test_the_slope_leads_away_from_the_whistle():
    t, word, voice = words(48_000)
    tone = word * torch.sin(2 * torch.pi * 2900 * t) * voice.std() * 0.3
    gains = torch.ones(1, 750, F.BINS, requires_grad=True)
    (swell.stands_out_db(sizes(voice), gains * sizes(voice + tone)) ** 2).mean().backward()
    slope = gains.grad.sum((0, 1))
    assert torch.isfinite(gains.grad).all() and (gains.grad >= 0).all()
    assert abs(slope.argmax().item() * F.RATE / F.N_FFT - 2900) < 60
