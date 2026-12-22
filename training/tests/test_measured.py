import numpy as np

from dfbtrain import measured, rooms


def response(rng, first=300):
    """A sound that arrives after `first` samples and dies away."""
    n = np.arange(30_000)
    x = rng.standard_normal(30_000) * np.exp(-n / 6000) * 0.1
    x[:first] = 0
    x[first] = 1
    return x


def halls(folder, names, places=6):
    rng = np.random.default_rng(0)
    folder.mkdir()
    for name in names:
        x = np.stack([measured.trim(response(rng)) for _ in range(places)])
        speaker = np.array(["L"] * (places - 1) + ["R"])
        np.savez(folder / f"{name}.npz", x=x, speaker=speaker, place=np.arange(places))


def test_trim_puts_the_first_sound_one_millisecond_in():
    x = measured.trim(response(np.random.default_rng(1), first=5000))
    assert len(x) == rooms.TAPS and x[measured.BEFORE] == 1
    assert np.abs(x[: measured.BEFORE]).max() == 0


def test_no_hall_in_two_parts():
    assert not measured.HELD["valid"] & measured.HELD["test"]
    assert [measured.part_of(h) for h in ("church", "aachen_chapel", "detmold_sommertheater")] == [
        "train",
        "valid",
        "test",
    ]


def test_a_measured_bank_looks_like_a_simulated_one(tmp_path):
    halls(tmp_path / "m", ["church", "aachen_chapel"])
    measured.bank(tmp_path / "m", "train", tmp_path / "bank.dfir", 5, seed=2)
    bank = rooms.read_bank(tmp_path / "bank.dfir")
    assert bank.shape == (5, 2, rooms.TAPS) and np.isfinite(bank).all()
    for a, b in bank:
        assert abs(np.abs(np.fft.rfft(a, 1 << 17)).max() - 1) < 1e-3
        assert np.abs(a[: int(0.002 * rooms.RATE)]).max() < 0.05 * np.abs(a).max()
        assert np.abs(np.corrcoef(a, b)[0, 1]) < 0.95


def test_the_held_out_hall_is_not_in_the_training_bank(tmp_path):
    halls(tmp_path / "m", ["aachen_chapel"])
    try:
        measured.bank(tmp_path / "m", "train", tmp_path / "bank.dfir", 1, seed=2)
    except FileNotFoundError:
        return
    raise AssertionError("a held-out hall was used for training")
