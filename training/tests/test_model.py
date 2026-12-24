import numpy as np
import pytest
import torch

from dfbtrain import export
from dfbtrain import features as F
from dfbtrain.model import VoiceNet

WINDOW = torch.tensor(F.windows()[0], dtype=torch.float32)


@pytest.fixture
def net():
    torch.manual_seed(1)
    return VoiceNet(32).eval()


def sound(seconds, seed=0, level=0.05):
    torch.manual_seed(seed)
    n = int(seconds * F.RATE) // F.HOP * F.HOP
    beat = (torch.arange(n) % 12_000 < 8_000).float()
    return (torch.randn(n) * beat * level)[None]


def gains(net, x):
    with torch.no_grad():
        return net(F.power_of(F.spectra(x, WINDOW), WINDOW))[0]


def test_windows_add_up_to_one():
    a, s = F.windows()
    both = a[-2 * F.HOP :] * s
    np.testing.assert_allclose(both[: F.HOP] + both[F.HOP :], 1, atol=1e-12)


def test_bands_keep_a_flat_gain_flat():
    bands = F.Bands()
    np.testing.assert_allclose(bands.gains(torch.full((1, F.BANDS), 0.7)), 0.7, atol=1e-6)
    np.testing.assert_allclose(bands.down.sum(0), 1, atol=1e-6)


def test_thirty_db_quieter_gives_the_same_gains(net):
    x = sound(3)
    loud, quiet = gains(net, x), gains(net, x * 10 ** (-30 / 20))
    after = int(0.5 * F.RATE / F.HOP)
    assert (loud - quiet)[after:].abs().max() < 0.02


def test_first_word_after_long_silence_looks_like_any_other_word(net):
    word = sound(1, seed=4)
    again = torch.cat([word, torch.zeros(1, 60 * F.RATE), word], 1)
    level = F.running_level(F.loudness(F.power_of(F.spectra(again, WINDOW), WINDOW)))[0]
    steps = word.shape[1] // F.HOP
    before, after = level[steps - 1], level[-steps + int(0.1 * F.RATE / F.HOP)]
    # A minute of silence must not make the running level forget the voice.
    assert abs(before - after) < 6


def test_step_equals_forward(net):
    power = F.power_of(F.spectra(sound(0.5), WINDOW), WINDOW)
    whole, state = gains(net, sound(0.5)), net.start(1, "cpu")
    with torch.no_grad():
        for k in range(power.shape[1]):
            one, state = net.step(power[:, k], state)
            assert (one[0] - whole[k]).abs().max() < 1e-4


def test_export_round_trip(net):
    other, about = export.unpack(export.pack(net, {"score": 1.5}))
    assert about == {"score": 1.5}
    x = sound(0.3)
    np.testing.assert_allclose(gains(other, x), gains(net, x), atol=1e-7)


def test_a_new_second_input_changes_nothing_at_first(net):
    pair = net.with_return()
    power, back = (F.power_of(F.spectra(sound(0.5, seed), WINDOW), WINDOW) for seed in (0, 1))
    with torch.no_grad():
        gains, shares = pair(power, back)
        assert (gains - net(power)).abs().max() < 1e-6
        assert shares.max() < 0.06
        # Step by step the same, with and without a prediction.
        for given in (back, None):
            whole, state = pair(power, given), pair.start(1, "cpu")
            for k in range(power.shape[1]):
                one, state = pair.step(power[:, k], state, None if given is None else given[:, k])
                for o, w in zip(one, whole):
                    assert (o[0] - w[0, k]).abs().max() < 1e-4
    again, _ = export.unpack(export.pack(pair, {}))
    assert again.inputs == 2 and torch.equal(again.out.weight, pair.out.weight)


def test_a_wider_network_does_the_same_at_first_and_can_learn_more(net):
    pair = net.with_return()
    wide = pair.wider(2 * pair.hidden)
    assert (wide.hidden, wide.inputs) == (2 * pair.hidden, 2)
    power, back = (F.power_of(F.spectra(sound(0.5, seed), WINDOW), WINDOW) for seed in (0, 1))
    with torch.no_grad():
        for w, p in zip(wide(power, back), pair(power, back)):
            assert (w - p).abs().max() < 1e-5
    # The new part is heard from the first step of learning on.
    sum(o.sum() for o in wide(power, back)).backward()
    new = torch.cat([wide.out.weight.grad[:, a : a + pair.hidden] for a in (pair.hidden, 3 * pair.hidden)])
    assert (new.abs().amax(0) > 0).float().mean() > 0.2
    again, _ = export.unpack(export.pack(wide, {}))
    assert again.hidden == wide.hidden and torch.equal(again.first.weight_hh_l0, wide.first.weight_hh_l0)
