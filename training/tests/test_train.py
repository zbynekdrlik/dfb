import json

import numpy as np
import pytest
import torch
from test_mix import make_stage

from dfbtrain import export, mix, own, rooms, train
from dfbtrain import features as F


@pytest.fixture
def home(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    (tmp_path / "rooms").mkdir()
    for k, part in enumerate(("train", "valid")):
        voices = tmp_path / "voices" / part
        voices.mkdir(parents=True)
        for name in ("vctk_p1", "vocalset_male1"):
            np.save(voices / f"{name}.npy", (rng.standard_normal(6 * F.RATE) * 1000).astype(np.int16))
        make_stage(tmp_path / "stage" / part)
        rooms.make_bank(tmp_path / "rooms" / f"{part}.dfir", 3, seed=k)
    monkeypatch.setattr(train, "HOME", tmp_path)
    # Half a second is long enough for these tests; a loop of four takes a minute.
    for module in (mix, train):
        monkeypatch.setattr(module, "SAMPLES", 24_000)
    return tmp_path


def test_a_training_that_goes_on_fills_its_pool_with_what_it_has_learned(home, monkeypatch):
    """Loops around an untrained network would teach it mistakes that it has long unlearned."""
    seen = []

    def heard(batch, kind, net, halls=None):
        seen.append({name: value.clone() for name, value in net.state_dict().items()})
        return batch.source, torch.zeros_like(batch.source), None

    monkeypatch.setattr(train, "heard", heard)
    run = ["a", "--hidden", "8", "--return", "--inside", "0", "--loops", "4", "--pool", "8"]
    run += ["--batch", "2", "--judged", "1", "--rooms", "", "--device", "cpu", "--every", "3"]
    train.main([*run, "--steps", "3"])
    saved = torch.load(home / "runs" / "a" / "checkpoint.pt", weights_only=True)
    seen.clear()
    train.main([*run, "--steps", "4"])
    assert all(seen[0][name].equal(value) for name, value in saved["steady"].items())


def test_new_examples_find_room_on_the_card(home, monkeypatch):
    """What the last steps held of the card is given back before every refill. The transforms of a
    refill take their tables from the card itself, and a full card ended a training that way."""
    calls = []
    fill, batch = train.fill, train.Material.batch

    def filled(*args, **kwargs):
        calls.append("refill")
        return fill(*args, **kwargs)

    def drawn(*args, **kwargs):
        calls.append("examples")
        return batch(*args, **kwargs)

    monkeypatch.setattr(train, "fill", filled)
    monkeypatch.setattr(train.Material, "batch", drawn)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("room"))
    run = ["b", "--hidden", "8", "--return", "--inside", "0", "--loops", "4", "--pool", "8"]
    train.main(
        [
            *run,
            "--batch",
            "2",
            "--judged",
            "1",
            "--rooms",
            "",
            "--device",
            "cpu",
            "--every",
            "1",
            "--steps",
            "1",
        ]
    )
    # The checks of a run draw their examples too, once and before the card is full.
    after = [calls[k + 1 : k + 3] for k, call in enumerate(calls) if call == "refill"]
    assert after and all(a == ["room", "examples"] for a in after), calls


@pytest.mark.parametrize(("more", "share"), [([], 0.0), (["--fed", "0.5"], 0.5)])
def test_the_canceller_hears_the_music_of_the_pa_in_as_many_loops_as_asked_for(
    home, monkeypatch, more, share
):
    shares, batch = set(), train.Material.batch

    def drawn(self, n, gain_db, sung=None, fed=0.0, feeds=None):
        shares.add(fed)
        return batch(self, n, gain_db, sung, fed, feeds)

    monkeypatch.setattr(train.Material, "batch", drawn)
    run = ["a", "--hidden", "8", "--return", "--inside", "0", "--loops", "4", "--pool", "8", "--steps", "1"]
    train.main([*run, "--batch", "2", "--judged", "1", "--rooms", "", "--device", "cpu", *more])
    assert shares == {share}


def test_our_own_recordings_are_learned_from_and_never_judged_on(home, monkeypatch):
    given, make = {}, train.Material

    def seen(voices, *args):
        given[voices.name] = args[-1]
        # What comes of the folder has its own tests.
        return make(voices, *args[:-1])

    monkeypatch.setattr(train, "Material", seen)
    run = ["b", "--hidden", "8", "--return", "--inside", "0", "--loops", "2", "--pool", "4", "--steps", "1"]
    run += ["--batch", "2", "--judged", "1", "--rooms", "", "--device", "cpu", "--own", str(home / "own")]
    train.main(run)
    assert given == {"train": home / "own", "valid": None}


def test_weights_say_when_they_have_learned_from_our_own_recordings(home):
    ours = home / "own"
    ours.mkdir()
    np.save(ours / "voice_000.npy", np.full(6 * F.RATE, 1000, np.int16))
    rooms.make_bank(ours / "rooms.dfir", 3, seed=5)
    small = ["--hidden", "8", "--return", "--inside", "0", "--loops", "2", "--pool", "4", "--steps", "1"]
    small += ["--batch", "2", "--judged", "1", "--rooms", "", "--device", "cpu"]

    def data(name, *more):
        train.main([name, *small, *more])
        return export.unpack((home / "runs" / name / "last.dfnn").read_bytes())[1]["data"]

    assert own.MARK not in data("public")
    assert own.MARK in data("ours", "--own", str(ours))
    # What was learned stays in the weights, whatever they learn from later.
    assert own.MARK in data("later", "--init", str(home / "runs" / "ours" / "last.dfnn"))


@pytest.mark.parametrize("n", [1, 6, 7])
def test_a_step_in_two_halves_learns_the_same_as_in_one(n):
    """Beside a training other programs need the card as well. It must not change what is learned."""
    torch.manual_seed(0)
    window = torch.tensor(F.windows()[0], dtype=torch.float32)
    mic, voice, back = torch.randn(3, n, 9_600) * torch.logspace(-3, 0, n)[None, :, None]
    signals = (mic + back, voice, back, torch.linspace(0.2, 1, n))
    net = train.VoiceNet(8, 2)

    def cost_of(mic, target, back, keeps):
        return train.loss_of(net, mic, target, window, 3.0, back, 0.02, keeps)

    found = []
    for pieces in (1, 2):
        net.zero_grad()
        cost = train.learn(cost_of, signals, pieces)
        found.append((cost, torch.cat([p.grad.flatten() for p in net.parameters()])))
    (whole, slopes), (halves, same) = found
    assert halves == pytest.approx(whole, rel=1e-5) and slopes.abs().max() > 0
    assert (same - slopes).abs().max() < 1e-4 * slopes.abs().max()


def test_a_training_goes_on_with_a_network_that_begins_to_hear_all(home):
    """From weights with two inputs to four, through every part of a training: loops, pool, steps, checks, file."""
    run = ["--hidden", "8", "--return", "--inside", "0", "--loops", "4", "--pool", "8", "--steps", "1"]
    run += ["--batch", "2", "--judged", "1", "--rooms", "", "--device", "cpu"]
    train.main(["two", *run])
    weights = home / "runs" / "two" / "last.dfnn"
    assert export.unpack(weights.read_bytes())[0].inputs == 2
    train.main(["four", *run, "--fit", "--init", str(weights)])
    net, _ = export.unpack((home / "runs" / "four" / "last.dfnn").read_bytes())
    assert net.inputs == 4
    # One that hears all from the beginning finds out how its input is spread.
    train.main(["new", *run, "--fit"])
    net, _ = export.unpack((home / "runs" / "new" / "last.dfnn").read_bytes())
    fit = slice(2 * F.BANDS, 3 * F.BANDS)
    assert net.mean[fit].abs().max() < 1 and net.scale[fit].min() > 1
    with pytest.raises(SystemExit):
        train.main(["alone", *run[:2], "--fit"])


def test_the_same_network_is_worth_the_same_at_every_check(home, capsys):
    """Nothing but the network may make a check better or worse, else luck chooses the best one."""
    run = ["c", "--hidden", "8", "--return", "--fit", "--inside", "0", "--loops", "4", "--pool", "8"]
    run += ["--batch", "2", "--judged", "1", "--rooms", "", "--device", "cpu"]
    train.main([*run, "--every", "1", "--steps", "2", "--rate", "0"])
    lines = (line for line in capsys.readouterr().out.splitlines() if line.startswith("{"))
    first, second = (
        {k: v for k, v in json.loads(line).items() if k not in ("step", "loss", "hours")} for line in lines
    )
    assert first == second and len(first) > 3
