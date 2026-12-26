import numpy as np
import pytest
import soundfile as sf

from dfbtrain import stage
from dfbtrain.voices import RATE


def test_players_are_read_from_the_names():
    assert stage.player_of("guitar", "05_Jazz3-150-C_comp_mic.wav") == "05"
    beat = "groove/drummer8/eval_session/7_pop-groove7_138_beat_4-4.wav"
    assert stage.player_of("drums", beat) == "drummer8"
    assert stage.player_of("drums", beat.replace("_beat_", "_fill_")) is None
    assert stage.player_of("drums", beat.replace(".wav", ".mid")) is None


def test_a_player_is_in_one_part_and_not_too_long(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "MINUTES", 0.1)
    takes = [(np.random.default_rng(k).standard_normal((44_100 * 4, 2)) * 0.1, 44_100) for k in range(3)]
    about = stage.write(tmp_path, "guitar", "04", iter(takes))
    assert about["part"] == "valid" and about["licence"] == "CC-BY-4.0" and about["seconds"] == 6
    assert [p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.npy")] == ["valid/guitar_04.npy"]
    x = np.load(tmp_path / "valid" / "guitar_04.npy")
    assert x.dtype == np.int16 and len(x) == 6 * RATE
    assert 20 * np.log10(np.std(x / 32767)) == pytest.approx(stage.LEVEL_DB, abs=0.5)


def test_pieces_have_the_stage_in_the_pauses_too(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / "voices").mkdir()
    for name in ("000_vctk_p1", "001_vocalset_male5"):
        sf.write(tmp_path / "voices" / f"{name}.wav", rng.standard_normal(8 * RATE) * 0.05, RATE)
    for name in ("guitar_04", "drums_drummer5"):
        stage.write(tmp_path / "all", *name.split("_"), [(rng.standard_normal(30 * RATE) * 0.1, RATE)])
    stage.clips(tmp_path / "voices", tmp_path / "all" / "valid", tmp_path / "out", 6, seed=1)
    pieces = sorted((tmp_path / "out").glob("*.wav"))
    assert [p.stem.split("_")[1] for p in pieces] == [
        "guitar",
        "guitar",
        "drums",
        "drums",
        "chords",
        "chords",
    ]
    assert {p.stem.split("_")[2] for p in pieces} == {"vctk", "vocalset"}
    for p in pieces:
        x, rate = sf.read(p)
        assert rate == RATE and len(x) == 20 * RATE
        voice, pause = x[RATE : 7 * RATE].std(), x[int(8.2 * RATE) : int(9.8 * RATE)].std()
        assert 15 < 20 * np.log10(voice / pause) < 35, p.name
