"""The number that leads a training."""

import numpy as np
import pytest
import torch
from test_mix import make_stage
from test_swell import sizes, words

from dfbtrain import features as F
from dfbtrain import hand, judge, mix, rooms, swell


def test_whistling_swells_and_a_softer_voice_does_not():
    t, word, voice = words()
    tone = word * torch.sin(2 * torch.pi * 2900 * t) * voice.std() * 1.4
    how_much = lambda x: swell.swell_db(sizes(voice), sizes(x)).item()
    assert how_much(voice) == 0 and how_much(voice * 0.5) < 0.1
    assert how_much(voice + 0.1 * tone) > how_much(voice + 0.03 * tone) > 0.5
    assert how_much(0.5 * (voice + 0.1 * tone)) == pytest.approx(how_much(voice + 0.1 * tone), abs=0.1)


def test_clean_is_the_gain_that_swells_as_much_as_today():
    swells = [[0, 5, 0], [1, 6, 0], [2, 7, 0], [4, 8, 0], [8, 9, 1], [9, 9, 2]]
    assert judge.clean_db(swells, [3, 4, 3]).tolist() == [4.5, -3, 12]


class Through(torch.nn.Module):
    """Lets everything through and believes no prediction."""

    inputs = 2

    def forward(self, power, back):
        return torch.ones_like(power), torch.zeros_like(power)


def noises(folder):
    rng = np.random.default_rng(0)
    for name in ("vctk_p1", "vocalset_male1"):
        x = np.repeat(rng.standard_normal(6 * F.RATE // 8), 8) * 1000
        np.save(folder / f"{name}.npy", x.astype(np.int16))
    rooms.make_bank(folder / "bank.dfir", 3, seed=1)
    stage = make_stage(folder / "stage")
    return mix.Material(folder, folder / "bank.dfir", stage, torch.device("cpu"), 5)


class Half(torch.nn.Module):
    """Turns everything down by 6 dB."""

    inputs = 2

    def forward(self, power, back):
        return torch.full_like(power, 0.5), torch.zeros_like(power)


def test_turning_down_gains_nothing(tmp_path, monkeypatch):
    """The loop is quieter and so is the voice, which a fader does as well."""
    monkeypatch.setattr(mix, "SAMPLES", 48_000)
    material = noises(tmp_path)
    monkeypatch.setattr(judge.loop, "Streaming", lambda net, *_: lambda block, back: 0.5 * block)
    got = judge.clean(Half(), material, cases=2, before=0)
    assert all((abs(x) < 1.5).all() for x in got.values()), got


def test_who_does_nothing_gains_nothing(tmp_path, monkeypatch):
    """And speech and singing are told apart."""
    monkeypatch.setattr(mix, "SAMPLES", 48_000)
    material = noises(tmp_path)
    monkeypatch.setattr(judge.loop, "Streaming", lambda net, *_: lambda block, back: block)
    got = judge.clean(Through(), material, cases=2, before=0)
    assert set(got) == {"spoken", "sung"} and all(len(x) == 2 for x in got.values())
    assert all((abs(x) < 1.5).all() for x in got.values()), got


def test_the_microphone_is_with_somebody_who_walks(tmp_path, monkeypatch):
    """Only there the high tones whistle as they do in the hall, and today's channel is held as well."""
    monkeypatch.setattr(mix, "SAMPLES", 48_000)
    material, hands = noises(tmp_path), []
    run = judge.loop.run

    def seen(source, setting, *args, **kwargs):
        hands.append(setting.hand)
        return run(source, setting, *args, **kwargs)

    monkeypatch.setattr(judge.loop, "Streaming", lambda net, *_: lambda block, back: block)
    monkeypatch.setattr(judge.loop, "run", seen)
    judge.clean(Through(), material, cases=2, before=0)
    today, everywhere = hands
    size = today.square().mean((1, 2)).sqrt() / hand.CENTIMETRE
    assert len(size) == 4 and size.min() > 10 and size.max() < 60
    assert everywhere.equal(today.repeat(len(judge.GAINS), 1, 1))
