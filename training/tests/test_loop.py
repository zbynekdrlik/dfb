import os
import subprocess
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from dfbtrain import export, hand, loop, rooms
from dfbtrain import features as F
from dfbtrain.canceller import Canceller
from dfbtrain.model import VoiceNet

ROOT = Path(__file__).parents[2]


@pytest.fixture(scope="module")
def bench():
    """The benchmark program in Rust."""
    subprocess.run(["cargo", "build", "-q", "--release", "-p", "dfb-bench"], cwd=ROOT, check=True)
    return Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")) / "release" / "dfb-bench"


def setting(bank, gain, delay, walk=0.0, shift=0.0):
    n = len(bank)
    return loop.Setting(
        rooms=torch.tensor(np.array(bank)),
        delay=torch.tensor(delay),
        gain_db=torch.tensor([[g, g] for g in gain]),
        walk=torch.full((n,), walk),
        channel_db=torch.full((n,), float("nan")),
        shift=torch.full((n,), shift),
    )


@pytest.mark.parametrize("walk", [0.0, 1.0])
@pytest.mark.parametrize("inputs", [0, 1, 2, 4])
@pytest.mark.parametrize(("cancel", "shift"), [("", 0.0), ("cancel", 0.0), ("guided", 0.0), ("guided", 3.0)])
def test_gpu_loop_equals_rust_loop(bench, tmp_path, inputs, walk, cancel, shift):
    rooms.make_bank(tmp_path / "bank.dfir", 2, seed=8)
    bank = rooms.read_bank(tmp_path / "bank.dfir")
    n = 48_000
    x = np.random.default_rng(0).standard_normal((2, n)).astype(np.float32) * 0.01
    x[:, 20_000:30_000] = 0
    gain, delay = [-4.0, -9.0], [200, 1111]
    torch.manual_seed(2)
    net = VoiceNet(16, inputs) if inputs else None
    inner = "none"
    if net:
        # Gains near one, so that the loop is felt.
        torch.nn.init.constant_(net.out.bias, 3.0)
        (tmp_path / "net.dfnn").write_bytes(export.pack(net, {}))
        inner = f"net:{tmp_path / 'net.dfnn'}"
    stays = torch.full((2,), 0.99) if cancel else None
    loops = setting(bank, gain, delay, walk, shift)
    got = loop.run(torch.tensor(x), loops, net, stays, cancel == "guided")[0].numpy()
    if cancel:
        inner = f"{cancel}=12288,0.99,{shift}+{inner}"
    for k in range(2):
        sf.write(tmp_path / "in.wav", x[k], 48_000, subtype="FLOAT")
        command = [bench, "loop", "--rooms", tmp_path / "bank.dfir", "--room", k, "--delay", delay[k]]
        command += ["--gain", gain[k], *(["--moving"] if walk else []), "--processor", inner]
        subprocess.run([str(c) for c in [*command, tmp_path / "in.wav", tmp_path / "out.wav"]], check=True)
        want, _ = sf.read(tmp_path / "out.wav", dtype="float32")
        assert np.abs(want - x[k]).max() > 0.002, "the loop is not felt"
        assert np.abs(got[k] - want).max() < 1e-6


@pytest.mark.parametrize("inputs", [2, 4])
@pytest.mark.parametrize("walk", [0.0, 1.0])
def test_gpu_loop_equals_rust_loop_when_the_pa_plays_music(bench, tmp_path, walk, inputs):
    """The canceller of the first loop hears what the PA plays, that of the second its own output."""
    rooms.make_bank(tmp_path / "bank.dfir", 2, seed=8)
    bank = rooms.read_bank(tmp_path / "bank.dfir")
    n = 96_000
    random = np.random.default_rng(0)
    x, music = random.standard_normal((2, 2, n)).astype(np.float32) * 0.01
    x[:, 20_000:30_000] = 0
    gain, delay, after = [-4.0, -9.0], [200, 1111], [250, 0]
    fed = torch.tensor([1.0, 0.0])
    torch.manual_seed(2)
    net = VoiceNet(16, inputs)
    torch.nn.init.constant_(net.out.bias, 3.0)
    (tmp_path / "net.dfnn").write_bytes(export.pack(net, {}))
    loops = setting(bank, gain, delay, walk)
    # There the feed is as loud as the own output is in the module, before the gain to the PA.
    loops.feed, loops.after = fed * 10 ** (-torch.tensor(gain) / 20), torch.tensor(after)
    given = {"music": torch.tensor(music), "loud": torch.ones(2)}
    got = loop.run(torch.tensor(x), loops, net, torch.full((2,), 0.9995), True, **given)[0].numpy()
    for k in range(2):
        for name, sound in (("in", x), ("music", music)):
            sf.write(tmp_path / f"{name}.wav", sound[k], 48_000, subtype="FLOAT")
        command = [bench, "loop", "--rooms", tmp_path / "bank.dfir", "--room", k, "--delay", delay[k]]
        command += ["--gain", gain[k], "--music", tmp_path / "music.wav", *(["--moving"] if walk else [])]
        command += ["--feed", after[k]] if fed[k] else []
        command += ["--processor", f"bare:{tmp_path / 'net.dfnn'}", tmp_path / "in.wav", tmp_path / "out.wav"]
        subprocess.run([str(c) for c in command], check=True)
        want, _ = sf.read(tmp_path / "out.wav", dtype="float32")
        assert np.abs(want - x[k]).max() > 0.002, "the loop is not felt"
        assert np.abs(got[k] - want).max() < 1e-5, k


def test_a_microphone_far_from_the_loudspeakers_is_not_quiet_in_the_pa():
    """Little comes back then, of the music too. But the PA plays the voice as loud as always, and that is where a
    canceller finds a return in a held note that is none."""
    bank = np.stack([rooms.make_room(np.random.default_rng(4))] * 2).astype(np.float32)
    x = torch.randn(2, 24_000, generator=torch.manual_seed(0)) * 0.01
    music = torch.randn(2, 24_000, generator=torch.manual_seed(1)) * 0.01
    told = []

    class Listener(Canceller):
        def hear_pa(self, pa):
            told.append(pa)
            super().hear_pa(pa)

    def heard(gain, loud):
        told.clear()
        loops = setting(bank, gain, [500, 500])
        loops.feed, loops.after = torch.ones(2), torch.zeros(2)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(loop, "Canceller", Listener)
            mic, *_ = loop.run(
                x, loops, None, torch.full((2,), 0.9995), True, music=music, loud=torch.full((2,), loud)
            )
        return (mic - x).std(1), torch.cat(told, 1).std(1).tolist()

    back, pa = heard([-14.0, -44.0], 0.0)
    assert pa[1] == pytest.approx(pa[0], rel=0.05)
    assert 20 * torch.log10(back[0] / back[1]).item() == pytest.approx(30, abs=0.5)
    back, pa = heard([-14.0, -44.0], 1.0)
    assert pa[1] == pytest.approx(pa[0], rel=0.05)
    assert 20 * torch.log10(back[0] / back[1]).item() == pytest.approx(30, abs=0.5)


def test_a_microphone_that_hears_nothing_of_the_pa_teaches_nothing():
    """The PA plays on when a microphone is turned down. From that it would learn that the hall has gone silent."""
    random = torch.manual_seed(0)
    n = 200 * F.HOP
    pa = torch.randn(1, n, generator=random).expand(2, n) * 0.1
    # After 13 ms at half the level, and 60 dB below that.
    back = torch.nn.functional.pad(pa, (640, 0))[:, :n] * torch.tensor([0.5, 0.0005])[:, None]
    fed, after = torch.full((2,), True), torch.full((2,), 500.0)
    # Nobody speaks, and a good network lets nothing through.
    canceller = Canceller(
        lambda block, back: torch.zeros_like(block), torch.full((2,), 0.9995), True, None, fed, after
    )

    def hears(mic):
        for block, played in zip(
            mic.split(F.HOP, 1), torch.nn.functional.pad(pa, (F.HOP, 0)).split(F.HOP, 1)
        ):
            canceller.hear_pa(played)
            canceller(block)
        return canceller.way.clone()

    first = hears(back)
    assert first[0].abs().max() > 0.1 and first[1].abs().max() == 0
    # Then the first one is turned down as well. What it knows stays.
    later = hears(back * torch.tensor([0.001, 1000.0])[:, None])
    assert later[0].allclose(first[0], atol=0.1 * first[0].abs().max()) and later[1].abs().max() > 0.1


def test_a_prediction_that_makes_it_worse_starts_again_and_the_others_go_on():
    """No loop above comes to that point. The microphone may be carried elsewhere at once."""
    late = [torch.zeros(2, F.HOP)]

    def lets_all_through(block, *_):
        late.append(block)
        return late[-2]

    canceller = Canceller(lets_all_through, torch.full((2,), 0.999), guided=True)
    # A small way for one, for the other one that returns ten times what was sent.
    canceller.way[:, 0] = torch.tensor([1e-3, 10.0])[:, None]
    for _ in range(2):
        canceller._use()
    for block in (torch.randn(2, 64 * F.HOP, generator=torch.manual_seed(0)) * 0.1).split(F.HOP, 1):
        canceller(block)
    way = canceller.way.abs().amax((1, 2))
    assert way[0] > 1e-4, "it had no reason to start again"
    assert way[1] < 0.1, "it goes on with a way that is wrong"


def test_what_was_learned_of_a_hall_goes_on():
    """A new voice in the same hall: the return is known from the first second."""
    bank = np.stack([rooms.make_room(np.random.default_rng(k)) for k in (4, 5)]).astype(np.float32)
    where = setting(bank, [-2.0, -2.0], [500, 700])
    random = torch.Generator().manual_seed(0)
    halls = types.SimpleNamespace(learned=None)

    def known():
        """How much alike the expected and the real return are in the first quarter of a second, below 2 kHz. Above
        that a hand turns the return, and what was known of it is soon given up."""
        x = torch.randn(2, 4 * F.RATE, generator=random) * 0.01
        mic, back, _ = loop.run(x, where, None, torch.full((2,), 0.9995), halls=halls)
        real, expected = (torch.fft.rfft(s[:, : F.RATE // 4])[:, :500] for s in (mic - x, back))
        real, expected = (torch.view_as_real(s).flatten(1) for s in (real, expected))
        return torch.nn.functional.cosine_similarity(real, expected)

    new, later = known(), known()
    assert (new < 0.25).all() and (later > new + 0.25).all(), (new, later)


def test_a_loop_above_the_limit_howls_and_one_below_does_not():
    bank = np.stack([rooms.make_room(np.random.default_rng(4))] * 2).astype(np.float32)
    x = torch.randn(2, 96_000) * 1e-3
    mic, *_ = loop.run(x, setting(bank, [-3.0, 4.0], [500, 500]))
    late = mic[:, -9600:].std(1)
    assert late[0] < 0.01 and late[1] > 0.1


def test_channel_closes_in_pauses():
    voice = torch.sin(torch.arange(48_000) * 0.1)[None] * 0.01 * 2**0.5
    x = torch.cat([voice, voice * 0.01], 1)
    channel = loop.Channel(torch.tensor([-40.0]))
    y = torch.cat([channel(b) for b in x.split(64, 1)], 1)
    gain = y.std(1) / x.std(1)
    assert 0.85 < gain < 1.01
    assert abs(20 * torch.log10(y[0, -9600:].std() / x[0, -9600:].std()) + 12) < 0.5


def tone_in_a_hand(hz, cm, walk=None):
    """What comes back of a tone, every 10 ms: how much farther its way is, in centimetres, and how loud it is."""
    n = 10 * F.RATE
    bank = np.zeros((2, 2, 12_000), np.float32)
    bank[:, :, 200] = 0.5
    loops = setting(bank, [-200.0, -200.0], [480, 480])
    if cm is not None:
        random = torch.Generator().manual_seed(3)
        far = None if walk is None else torch.full((2,), walk)
        loops.hand = hand.path(torch.full((2,), cm), n // F.HOP, random, far)
    turn = 2 * np.pi * hz * torch.arange(n, dtype=torch.float64) / F.RATE
    tone = (0.001 * torch.sin(turn)).float().expand(2, n)
    mic = loop.run(torch.zeros(2, n), loops, music=tone, loud=torch.ones(2))[0]
    # The sound was played 680 samples before, and nothing here comes to half a wave from there.
    parts = (mic * torch.exp(-1j * (turn - 2 * np.pi * hz * 680 / F.RATE))).unfold(1, 480, 480).mean(2)
    # A microphone that is as good as closed hears less of the PA as well.
    parts = (parts / 10 ** (loops.reach_db()[:, None] / 20))[:, 10:].numpy() / -0.00025j
    return -np.angle(parts) / 2 / np.pi * 34_300 / hz, np.abs(parts)


def test_a_hand_moves_the_microphone_as_much_as_is_said_and_leaves_the_level():
    for cm in (None, 0.0):
        assert np.abs(tone_in_a_hand(2_000.0, cm)[0]).max() < 0.02, "on a stand"
    for cm in (1.0, 3.0):
        where, _ = tone_in_a_hand(2_000.0, cm)
        assert np.sqrt((where**2).mean()) == pytest.approx(cm, rel=0.35)
    for hz in (500.0, 4_000.0, 10_000.0):
        assert np.abs(tone_in_a_hand(hz, 1.0)[1] - 1).max() < 0.05, hz


def test_a_body_moves_the_microphone_farther_than_any_hand_and_slower():
    for cm in (10.0, 30.0):
        # Half a wave is 1.7 m long here.
        where, loud = tone_in_a_hand(100.0, 0.0, cm)
        assert where.std(1) == pytest.approx(cm, rel=0.6)
        assert np.abs(np.diff(where)).max() / 0.01 < 5 * cm, "cm in a second"
        assert np.abs(loud - 1).max() < 0.05


def test_a_hand_that_does_not_move_changes_nothing_in_a_loop():
    bank = np.stack([rooms.make_room(np.random.default_rng(k)) for k in (4, 5)]).astype(np.float32)
    x = torch.randn(2, 48_000, generator=torch.manual_seed(0)) * 0.01
    for walk in (0.0, 1.0):
        loops = setting(bank, [-3.0, -9.0], [200, 1111], walk)
        still = loop.run(x, loops)[0]
        loops.hand = torch.zeros(2, 3, 751)
        assert (loop.run(x, loops)[0] - still).abs().max() < 5e-5
