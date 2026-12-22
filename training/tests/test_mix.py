import numpy as np
import pytest
import torch

from dfbtrain import features as F
from dfbtrain import loop, mix, rooms, train
from dfbtrain.model import VoiceNet


@pytest.fixture(scope="module")
def material(tmp_path_factory):
    folder = tmp_path_factory.mktemp("material")
    rng = np.random.default_rng(0)
    for name in ("vctk_p1", "vocalset_male1"):
        np.save(folder / f"{name}.npy", (rng.standard_normal(6 * F.RATE) * 1000).astype(np.int16))
    rooms.make_bank(folder / "bank.dfir", 3, seed=1)
    return mix.Material(folder, folder / "bank.dfir", torch.device("cpu"), seed=5)


def test_long_note_without_vibrato_is_in_the_material(monkeypatch, material):
    seen = []
    note = mix.steady_note
    monkeypatch.setattr(mix, "steady_note", lambda rng: seen.append(1) or note(rng))
    for _ in range(400):
        material._voice()
    assert 10 <= len(seen) <= 45

    x = note(np.random.default_rng(1))
    assert len(x) == mix.SAMPLES
    # Half a second out of the first note: strong harmonics, and the pitch stands still.
    level = np.abs(np.fft.rfft(x[9_600:33_600] * np.hanning(24_000)))
    strong = np.flatnonzero(level > level.max() / 30)
    assert strong.max() > 3 * strong.min()


def test_target_is_the_dry_voice(material):
    b = material.batch(16, (-8, 8))
    assert b.target.shape == b.source.shape == (16, mix.SAMPLES)
    voiced = b.target.std(1) > 0
    assert voiced.sum() >= 12
    rest = b.source - b.target
    distance = 20 * torch.log10(b.target.std(1) / rest.std(1))[voiced]
    assert (distance > 2).all() and (distance < 45).all()
    assert (b.setting.delay >= F.HOP).all() and (b.setting.gain_db.amax(1) <= 8).all()
    level = 20 * torch.log10(b.target.std(1)[voiced])
    assert (level > -56).all() and (level < -19).all()


def test_lost_voice_costs_more_than_left_noise():
    window = torch.tensor(F.windows()[0], dtype=torch.float32)
    x = torch.randn(1, 48_000) * 0.1

    class Fixed(torch.nn.Module):
        def __init__(self, gain):
            super().__init__()
            self.gain = gain

        def forward(self, power):
            return torch.full_like(power, self.gain)

    down = train.loss_of(Fixed(0.5), x, x, window)
    up = train.loss_of(Fixed(1.0), x, x * 0.5, window)
    assert train.loss_of(Fixed(1.0), x, x, window) < 1e-8
    assert down > 1.2 * up


def test_pool_keeps_quiet_voices_precise():
    pool = train.Pool(4)
    x = torch.randn(3, mix.SAMPLES) * 1e-4
    pool.add(x, x * 0.5)
    mic, target = pool.draw(2, torch.device("cpu"))
    assert pool.filled == 3
    ratio = mic.std(1) / target.std(1)
    assert (ratio - 2).abs().max() < 1e-3


def test_a_few_steps_make_the_network_better(material):
    torch.manual_seed(0)
    window = torch.tensor(F.windows()[0], dtype=torch.float32)
    b = material.batch(6, (-8, 0))
    mic = loop.run(b.source[:, :48_000], b.setting)[:, 24_000:]
    net = VoiceNet(16)
    optimiser = torch.optim.AdamW(net.parameters(), 1e-2)
    values = []
    for _ in range(25):
        loss = train.loss_of(net, mic, b.target[:, 24_000:48_000], window)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        values.append(loss.item())
    assert values[-1] < 0.8 * values[0]
