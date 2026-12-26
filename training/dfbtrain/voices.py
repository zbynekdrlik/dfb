"""Dry voices, all CC BY 4.0: speech from VCTK, singing from VocalSet, LM-SSD, vocadito, the Jingju
a cappella collection and the clear voices of EMVD.

`fetch` downloads them, `prepare` turns them into one file per person (48 kHz, 16-bit, equal level,
long pauses shortened), `clips` cuts the eight-second pieces the benchmark uses. No person is in more
than one part, so a test always meets people the network has never heard.
"""

import argparse
import io
import json
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from scipy import signal

RATE = 48_000
HOME = Path.home() / "data" / "dfb"
LEVEL_DB = -26.0

VCTK = {
    "licence": "CC-BY-4.0",
    "source": "https://datashare.ed.ac.uk/handle/10283/3443",
    "mirror": "https://huggingface.co/datasets/philgzl/vctk",
}
VOCALSET = {
    "licence": "CC-BY-4.0",
    "source": "https://zenodo.org/records/1193957",
    "file": "https://zenodo.org/api/records/1193957/files/VocalSet.zip/content",
}
SINGING = {
    "lmssd": "https://zenodo.org/records/20287765",
    "vocadito": "https://zenodo.org/records/5578807",
    "jingju": "https://zenodo.org/records/6536490",
    "emvd": "https://zenodo.org/records/17813678",
}
#: Of the further singers of each collection, sorted by name: how many are for valid and for test.
ASIDE = {"lmssd": (1, 0), "vocadito": (4, 4), "jingju": (1, 2), "emvd": (3, 3)}
#: Singers kept out of training. The speakers follow the split of the VCTK mirror.
SINGERS = {"test": {"female3", "female8", "male2", "male7"}, "valid": {"female5", "male5"}}


def part_of_singer(name):
    return next((part for part, names in SINGERS.items() if name in names), "train")


def _get(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    half = path.with_name(path.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, half.open("wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    half.rename(path)


def fetch(raw):
    listing = VCTK["mirror"].replace("/datasets/", "/api/datasets/") + "/tree/main?recursive=true"
    with urllib.request.urlopen(listing, timeout=60) as r:
        files = [x["path"] for x in json.load(r) if "mic1" in x["path"]]
    for name in files:
        _get(f"{VCTK['mirror']}/resolve/main/{name}", raw / "vctk" / Path(name).name)
    _get(VOCALSET["file"], raw / "VocalSet.zip")


def shorten_pauses(x, keep=0.5):
    """Leaves at most `keep` seconds of every pause (more than 40 dB below the loud parts)."""
    step = RATE // 100
    n = len(x) // step
    if n == 0:
        return x
    level = np.sqrt(np.mean(x[: n * step].reshape(n, step) ** 2, axis=1) + 1e-12)
    quiet = level < np.quantile(level, 0.95) * 10 ** (-40 / 20)
    keep_steps = int(keep * 100)
    run = np.zeros(n, int)
    for i in range(1, n):
        run[i] = run[i - 1] + 1 if quiet[i] and quiet[i - 1] else 0
    return x[: n * step].reshape(n, step)[run < keep_steps].reshape(-1)


def tidy(x, rate):
    """48 kHz, no rumble, pauses shortened. The level is set per person, not here."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(1)
    if rate != RATE:
        x = soxr.resample(x, rate, RATE)
    x = signal.sosfiltfilt(signal.butter(2, 60, "high", fs=RATE, output="sos"), x)
    fade = min(480, len(x) // 2)
    if fade:
        x[:fade] *= np.linspace(0, 1, fade)
        x[-fade:] *= np.linspace(1, 0, fade)
    return shorten_pauses(x)


def _speakers(folder):
    """(part, person, samples, rate) of every VCTK sentence."""
    import pyarrow.parquet as pq

    names = {"train": "train", "val": "valid", "test": "test"}
    for path in sorted(folder.glob("*.parquet")):
        part = names[path.name.split("-")[0]]
        for batch in pq.ParquetFile(path).iter_batches(256):
            for row in batch.to_pylist():
                x, rate = sf.read(io.BytesIO(row["audio"]))
                yield part, "vctk_" + row["name"].split("/")[0], x, rate


def _singers(path):
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            bits = name.split("/")
            person = next((b for b in bits if b.startswith(("female", "male")) and b[-1].isdigit()), None)
            if not name.endswith(".wav") or person is None or "inhaled" in name or bits[0] == "__MACOSX":
                continue
            x, rate = sf.read(io.BytesIO(z.read(name)))
            yield part_of_singer(person), "vocalset_" + person, x, rate


def split_singers(collection, singers):
    """{singer: part} for one collection."""
    valid, test = ASIDE[collection]
    names = sorted(singers)
    return {n: "valid" if k < valid else "test" if k < valid + test else "train" for k, n in enumerate(names)}


def _more_singers(folder, collection):
    """(part, person, samples, rate) of one of the smaller collections."""
    files = []
    if collection == "vocadito":
        with zipfile.ZipFile(folder / "vocadito.zip") as z:
            table = z.read("vocadito_metadata.csv").decode().splitlines()[1:]
            for line in table:
                track, singer = line.split(",")[:2]
                files.append((singer, io.BytesIO(z.read(f"Audio/vocadito_{track}.wav"))))
    elif collection == "jingju":
        chosen = json.loads((folder / "chosen.json").read_text())
        number = {name: f"j{k:02d}" for k, name in enumerate(sorted(set(chosen.values())))}
        for path in sorted(folder.glob("*.wav")):
            files.append((number[chosen[path.name.split("__")[-1]]], path))
    else:
        shape = {"lmssd": r"_CM_C0_(\d[MF])_", "emvd": r"Singer(\d+)_ClearVoice"}[collection]
        for path in sorted(folder.rglob("*.wav")):
            m = re.search(shape, path.name)
            if m:
                files.append((m[1], path))
    part = split_singers(collection, {singer for singer, _ in files})
    for singer, sound in files:
        x, rate = sf.read(sound)
        yield part[singer], f"{collection}_{singer}", x, rate


def prepare(raw, out, only=None):
    """One person at a time in memory: all of VCTK would need more than 20 GB."""
    sources = {
        "vctk": (_speakers(raw / "vctk"), VCTK),
        "vocalset": (_singers(raw / "VocalSet.zip"), VOCALSET),
    }
    for name, record in SINGING.items():
        book = {"licence": "CC-BY-4.0", "source": record}
        sources[name] = (_more_singers(raw / "singing" / name, name), book)
    for name, (source, licence) in sources.items():
        if only and name not in only:
            continue
        drafts = {}
        for part, person, x, rate in source:
            draft = out / part / f"{person}.draft"
            if draft not in drafts:
                draft.parent.mkdir(parents=True, exist_ok=True)
                draft.unlink(missing_ok=True)
                drafts[draft] = (part, person)
            with draft.open("ab") as f:
                f.write(tidy(x, rate).astype(np.float32).tobytes())
        for draft, (part, person) in drafts.items():
            _finish(out, draft, part, person, licence)


def _finish(out, draft, part, person, licence):
    """Turns a draft into the final file and writes the person into the manifest."""
    x = np.fromfile(draft, np.float32)
    x *= 10 ** (LEVEL_DB / 20) / np.sqrt(np.mean(x[np.abs(x) > 1e-3] ** 2))
    np.save(out / part / f"{person}.npy", np.round(np.clip(x, -1, 1) * 32767).astype(np.int16))
    draft.unlink()
    book = out / "manifest.json"
    manifest = json.loads(book.read_text()) if book.exists() else {}
    manifest[person] = {
        "part": part,
        "seconds": round(len(x) / RATE),
        "licence": licence["licence"],
        "source": licence["source"],
    }
    book.write_text(json.dumps(manifest, indent=1, sort_keys=True))


def clips(voices, out, count, seed, seconds=8, singers=("vocalset",), speech=6):
    """`count` pieces for the benchmark, `speech` of ten spoken, the others sung."""
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    kinds = {k: sorted(voices.glob(f"{k}_*.npy")) for k in ("vctk", "vocalset", *SINGING)}
    for i in range(count):
        people = kinds["vctk" if i % 10 < speech else singers[i % len(singers)]]
        person = people[rng.integers(len(people))]
        x = np.load(person, mmap_mode="r")
        n = seconds * RATE
        while True:
            at = rng.integers(0, len(x) - n)
            piece = np.asarray(x[at : at + n])
            # The last two seconds decide whether a loop rings, so a voice has to be there.
            if np.std(piece[-2 * RATE :].astype(np.float64)) > 300:
                break
        sf.write(out / f"{i:03d}_{person.stem}.wav", piece, RATE, subtype="PCM_16")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=["fetch", "prepare", "clips"])
    ap.add_argument("--only", nargs="*", help="collections to prepare, all without it")
    args = ap.parse_args()
    step = args.step
    if step == "fetch":
        fetch(HOME / "raw")
    elif step == "prepare":
        prepare(HOME / "raw", HOME / "voices", args.only)
    else:
        clips(HOME / "voices" / "valid", HOME / "bench" / "valid", 60, seed=11)
        clips(HOME / "voices" / "test", HOME / "bench" / "test", 100, seed=12)
        # Only singers, from every collection that has some for the part.
        many = {"singers": ("vocalset", *SINGING), "speech": 0}
        clips(HOME / "voices" / "valid", HOME / "bench" / "valid-singers", 60, seed=13, **many)
        many["singers"] = ("vocalset", "vocadito", "jingju", "emvd")
        clips(HOME / "voices" / "test", HOME / "bench" / "test-singers", 60, seed=14, **many)
