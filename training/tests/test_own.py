import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from scipy import signal
from test_mix import make_stage

from dfbtrain import features as F
from dfbtrain import mix, own, rooms

#: No other voice of these tests has this value.
OURS = 12_345


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    folder = tmp_path_factory.mktemp("recorded")
    (folder / "clips").mkdir()
    for k in range(2):
        sf.write(folder / "clips" / f"{k}.wav", np.full(5 * F.RATE, OURS, np.int16), F.RATE, subtype="PCM_16")
    rooms.make_bank(folder / "hall.dfir", 3, seed=3)
    own.prepare(folder / "clips", folder / "hall.dfir", folder / "own", count=6, seed=1)
    return folder


def test_own_recordings_are_prepared_where_nobody_else_reads(recorded):
    folder = recorded / "own"
    assert folder.stat().st_mode & 0o077 == 0
    assert sorted(p.name for p in folder.iterdir()) == ["rooms.dfir", "voice_000.npy", "voice_001.npy"]
    x = np.load(folder / "voice_001.npy")
    assert x.dtype == np.int16 and len(x) == 5 * F.RATE and (x == OURS).all()
    bank = np.array(rooms.read_bank(folder / "rooms.dfir"))
    assert bank.shape == (6, 2, rooms.TAPS)
    # Six different rooms out of three places.
    assert all(np.abs(bank[i] - bank[j]).max() > 0.001 for i in range(6) for j in range(i))


def test_a_take_that_is_too_short_is_not_left_out_in_silence(recorded, tmp_path):
    sf.write(tmp_path / "0.wav", np.zeros(F.RATE, np.int16), F.RATE, subtype="PCM_16")
    with pytest.raises(ValueError, match="0.wav"):
        own.prepare(tmp_path, recorded / "hall.dfir", tmp_path / "own", count=1, seed=1)
    with pytest.raises(FileNotFoundError):
        own.prepare(tmp_path / "own", recorded / "hall.dfir", tmp_path / "own", count=1, seed=1)


@pytest.mark.parametrize("kind", ["PCM_16", "PCM_24", "FLOAT"])
def test_a_take_is_as_loud_as_it_was_whatever_its_file_is_made_of(recorded, tmp_path, kind):
    tone = 0.3 * np.sin(np.arange(5 * F.RATE) * 0.05)
    sf.write(tmp_path / "0.wav", tone, F.RATE, subtype=kind)
    own.prepare(tmp_path, recorded / "hall.dfir", tmp_path / "own", count=1, seed=1)
    np.testing.assert_allclose(np.load(tmp_path / "own" / "voice_000.npy") / 32768, tone, atol=1e-4)


def test_takes_of_an_earlier_time_do_not_stay_among_the_new_ones(recorded):
    # Somebody may have taken a voice out because it must not be learned from.
    with pytest.raises(FileExistsError):
        own.prepare(recorded / "clips", recorded / "hall.dfir", recorded / "own", count=1, seed=1)


def test_the_equaliser_of_the_channel_is_a_part_of_the_hall(recorded, tmp_path):
    """Between the module and the PA the channel makes the high tones louder, so they come back louder: that is what
    the hall whistles at, and a sweep that began behind the channel does not hold it."""
    channel = signal.firwin2(511, [0, 4000, 6000, 24_000], [1, 1, 4, 4], fs=F.RATE)
    np.save(tmp_path / "channel.npy", channel)
    own.prepare(recorded / "clips", recorded / "hall.dfir", tmp_path / "own", 24, 1, tmp_path / "channel.npy")

    def high_db(bank):
        level = np.abs(np.fft.rfft(np.asarray(rooms.read_bank(bank))[:, 0], 1 << 15)) ** 2
        hz = np.fft.rfftfreq(1 << 15, 1 / F.RATE)
        high, low = level[:, (hz > 7000) & (hz < 14_000)].sum(1), level[:, (hz > 500) & (hz < 3000)].sum(1)
        return np.median(10 * np.log10(high / low))

    assert high_db(tmp_path / "own" / "rooms.dfir") == pytest.approx(
        high_db(recorded / "hall.dfir") + 12, abs=2
    )


@pytest.mark.parametrize("name", ["voice_000.npy", "rooms.dfir", "last.dfnn"])
def test_git_does_not_see_own_recordings_and_weights(name):
    here = Path(__file__).parent.parent
    assert subprocess.run(["git", "check-ignore", "-q", f"own/{name}"], cwd=here, check=False).returncode == 0


def test_own_voice_and_hall_are_a_part_of_the_mixture(recorded, tmp_path):
    rng = np.random.default_rng(0)
    for name in ("vctk_p1", "vocalset_male1"):
        np.save(tmp_path / f"{name}.npy", (rng.standard_normal(6 * F.RATE) * 1000).astype(np.int16))
    rooms.make_bank(tmp_path / "bank.dfir", 3, seed=1)
    stage = make_stage(tmp_path / "stage")

    def material(folder):
        return mix.Material(tmp_path, tmp_path / "bank.dfir", stage, torch.device("cpu"), 5, own=folder)

    def share(of, sung):
        voices = [of._voice(sung) for _ in range(600)]
        return np.mean([np.allclose(x, OURS / 32767) for x in voices])

    with_ours, without = material(recorded / "own"), material(None)
    recorded_voices = 1 - mix.SILENT - mix.STEADY
    assert share(with_ours, None) == pytest.approx(mix.OWN * recorded_voices, abs=0.04)
    # Our voice is speech: where only singing is asked for, it stays away.
    assert share(with_ours, 1.0) == 0 < share(with_ours, 0.0)
    assert share(without, None) == 0
    assert (len(with_ours.rooms), len(without.rooms)) == (9, 3)
    ours = np.array(rooms.read_bank(recorded / "own" / "rooms.dfir"))
    np.testing.assert_array_equal(np.stack(with_ours.rooms[3:]), ours)
