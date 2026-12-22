import json
import zipfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from dfbtrain import voices


def talk(seconds, rate, seed=0):
    """Noise syllables with a pause of two seconds in the middle."""
    n = int(seconds * rate)
    x = np.random.default_rng(seed).standard_normal(n) * 0.05
    middle = n // 2
    x[middle - rate : middle + rate] = 0
    return x


def as_bytes(x, rate, tmp_path):
    path = tmp_path / "one.wav"
    sf.write(path, x, rate)
    return path.read_bytes()


@pytest.fixture
def prepared(tmp_path):
    raw = tmp_path / "raw"
    (raw / "vctk").mkdir(parents=True)
    for part, person in (("train", "p1"), ("val", "p2"), ("test", "p3")):
        rows = [
            {
                "audio": as_bytes(talk(12, 48_000, k), 48_000, tmp_path),
                "name": f"{person}/{person}_{k}_mic1.ogg",
            }
            for k in range(3)
        ]
        pq.write_table(pa.Table.from_pylist(rows), raw / "vctk" / f"{part}-mic1-000-000000.parquet")
    with zipfile.ZipFile(raw / "VocalSet.zip", "w") as z:
        for person in ("female1", "female3", "male5"):
            z.writestr(f"FULL/{person}/long/a.wav", as_bytes(talk(12, 44_100), 44_100, tmp_path))
        z.writestr("FULL/female1/inhaled/b.wav", b"not even a wav")
    voices.prepare(raw, tmp_path / "voices", ["vctk", "vocalset"])
    return tmp_path / "voices"


def test_no_person_in_two_parts(prepared):
    people = [p.stem for p in prepared.glob("*/*.npy")]
    assert len(people) == len(set(people)) == 6
    assert not list(prepared.glob("*/*.draft"))
    book = json.loads((prepared / "manifest.json").read_text())
    assert {k: v["part"] for k, v in book.items()} == {
        "vctk_p1": "train",
        "vctk_p2": "valid",
        "vctk_p3": "test",
        "vocalset_female1": "train",
        "vocalset_female3": "test",
        "vocalset_male5": "valid",
    }


def test_every_file_has_a_cc_by_licence(prepared):
    book = json.loads((prepared / "manifest.json").read_text())
    assert set(book) == {p.stem for p in prepared.glob("*/*.npy")}
    assert all(v["licence"] == "CC-BY-4.0" and v["source"].startswith("https://") for v in book.values())


def test_pauses_are_cut_and_the_level_is_equal(prepared):
    x = np.load(prepared / "train" / "vctk_p1.npy") / 32767
    # Three sentences of 12 s with a pause of 2 s each, of which half a second stays.
    assert 30 < len(x) / 48_000 < 32.5
    loud = np.abs(x) > 1e-3
    assert abs(20 * np.log10(np.sqrt(np.mean(x[loud] ** 2))) + 26) < 0.5


def test_clips_mix_speech_and_singing(prepared, tmp_path):
    voices.clips(prepared / "test", tmp_path / "clips", 10, seed=1)
    names = sorted(p.name for p in (tmp_path / "clips").glob("*.wav"))
    assert len(names) == 10 and sum("vctk" in n for n in names) == 6
    x, rate = sf.read(tmp_path / "clips" / names[0])
    assert rate == 48_000 and len(x) == 8 * 48_000


def test_the_further_singers_are_split_and_keep_their_names(tmp_path):
    raw = tmp_path / "raw" / "singing"
    for name in voices.SINGING:
        (raw / name).mkdir(parents=True)
    sound = as_bytes(talk(12, 44_100), 44_100, tmp_path)
    for singer in ("1M", "2M"):
        (raw / "lmssd" / f"LM-SSD__audio__SSD001_AA_CM_C0_{singer}_T1.wav").write_bytes(sound)
    (raw / "lmssd" / "LM-SSD__audio__SSD001_AA_CM_C1_1M_T1.wav").write_bytes(b"with guitar, not read")
    (raw / "emvd" / "audio").mkdir()
    for k in range(8):
        (raw / "emvd" / "audio" / f"Singer{k}_ClearVoice_High_a.wav").write_bytes(sound)
    (raw / "emvd" / "audio" / "Singer1_DeathGrowl_Mid_a.wav").write_bytes(b"a growl, not read")
    voices.prepare(tmp_path / "raw", tmp_path / "voices", ["lmssd", "emvd"])
    parts = {p.stem: p.parent.name for p in (tmp_path / "voices").glob("*/*.npy")}
    assert len(parts) == 10
    assert parts["lmssd_1M"] == "valid" and parts["lmssd_2M"] == "train"
    assert sorted(parts.values()).count("test") == 3 and sorted(parts.values()).count("train") == 3
