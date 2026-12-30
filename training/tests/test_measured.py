import numpy as np
import pytest
from scipy import signal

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
    assert [measured.part_of(h) for h in ("church", "aachen_chapel", "arvedi")] == [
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


def test_in_front_of_a_loudspeaker_the_sound_comes_straight(tmp_path):
    """All halls had the microphone beside or behind the PA. Our preacher stands in front of it."""
    halls(tmp_path / "m", ["church"])

    def straight_db(front):
        path = tmp_path / f"{front}.dfir"
        measured.bank(tmp_path / "m", "train", path, 12, seed=2, front=front)
        out = []
        for x, _ in np.asarray(rooms.read_bank(path), np.float64):
            at = np.argmax(np.abs(x) > 0.2 * np.abs(x).max())
            straight = (x[at : at + 240] ** 2).sum()
            out.append(10 * np.log10(straight / ((x**2).sum() - straight)))
        return np.array(out)

    front, beside = straight_db(True), straight_db(False)
    assert np.median(front) > np.median(beside) + 5, (front, beside)
    assert (front > -8).all() and front.max() > 4, front


@pytest.mark.parametrize("front", [False, True])
def test_a_hall_whistles_at_high_tones_often_enough_to_be_learned(tmp_path, front):
    """The measured halls swallow the high tones, and of 3500 rooms made from them none rang above 4.5 kHz. In ours
    most whistles of the second trial stood there (29.12.2026)."""
    halls(tmp_path / "m", ["church"])
    hall = dict(np.load(tmp_path / "m" / "church.npz"))
    dull = signal.butter(1, 2500, "low", fs=rooms.RATE, output="sos")
    np.savez(tmp_path / "m" / "church.npz", **hall | {"x": signal.sosfilt(dull, hall["x"])})
    measured.bank(tmp_path / "m", "train", tmp_path / "bank.dfir", 150, seed=2, front=front)
    level = np.abs(np.fft.rfft(np.asarray(rooms.read_bank(tmp_path / "bank.dfir"))[:, 0], 1 << 15))
    high = (np.fft.rfftfreq(1 << 15, 1 / rooms.RATE)[level.argmax(1)] > 4500).mean()
    assert 0.1 < high < 0.35, high


@pytest.mark.parametrize("front", [False, True])
def test_the_halls_that_judge_stay_as_they_were_made(tmp_path, monkeypatch, front):
    """What the training needs must not change them, or no number is comparable with an earlier one."""
    halls(tmp_path / "m", ["church", "aachen_chapel", "arvedi"])
    x = np.stack([measured.trim(response(np.random.default_rng(k))) for k in range(6)])
    line = np.array(["line01"] * 3 + ["line02"] * 3)
    np.savez(tmp_path / "m" / "copenhagen_auditorium.npz", x=x, speaker=line, place=np.arange(6))
    lifted = []
    monkeypatch.setattr(measured, "lift", lambda rng, irs: lifted.append(len(irs)) or irs)
    for part in ("valid", "test"):
        measured.bank(tmp_path / "m", part, tmp_path / f"{part}.dfir", 3, seed=2, front=front)
    measured.walks(tmp_path / "m", tmp_path / "walk.dfir", 2, seed=1, back=front)
    assert not lifted
    measured.bank(tmp_path / "m", "train", tmp_path / "train.dfir", 3, seed=2, front=front)
    assert lifted == [2, 2, 2]


def test_a_bank_that_is_made_again_leaves_the_one_in_use_alone(tmp_path):
    """A training reads from the file for as long as it runs."""
    path = tmp_path / "bank.dfir"
    rooms.make_bank(path, 2, seed=1)
    in_use = rooms.read_bank(path)
    before = np.array(in_use)
    rooms.make_bank(path, 2, seed=2)
    np.testing.assert_array_equal(in_use, before)
    assert not np.array_equal(rooms.read_bank(path), before)
    assert [p.name for p in tmp_path.iterdir()] == ["bank.dfir"]


def test_the_held_out_hall_is_not_in_the_training_bank(tmp_path):
    halls(tmp_path / "m", ["aachen_chapel"])
    try:
        measured.bank(tmp_path / "m", "train", tmp_path / "bank.dfir", 1, seed=2)
    except FileNotFoundError:
        return
    raise AssertionError("a held-out hall was used for training")


def test_a_walk_goes_along_the_line_and_back(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / "m").mkdir()
    x = np.stack([measured.trim(response(rng)) for _ in range(8)])
    speaker = np.array(["line01"] * 4 + ["line02"] * 4)
    np.savez(tmp_path / "m" / "copenhagen_auditorium.npz", x=x, speaker=speaker, place=np.arange(8))
    measured.walks(tmp_path / "m", tmp_path / "walk.dfir", 2, seed=1, back=True)
    bank = rooms.read_bank(tmp_path / "walk.dfir")
    assert bank.shape == (2, 7, rooms.TAPS)
    np.testing.assert_allclose(bank[0, 0], bank[0, 6], atol=1e-6)
    assert np.abs(bank[0, 0] - bank[0, 3]).max() > 0.001
