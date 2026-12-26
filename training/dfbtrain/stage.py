"""Instruments near the microphone, all CC BY 4.0: guitar from GuitarSet, drums from Groove.

`fetch` reads single takes out of the remote archives and writes one file per player (48 kHz, 16-bit,
equal level); the archives are not stored. `clips` puts instruments and held chords behind voices of
the benchmark: `dfb-bench harm` must leave these pieces as they are. No player is in two parts.
"""

import argparse
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
import soxr
import torch

from dfbtrain.fetch import Remote, record
from dfbtrain.mix import INSTRUMENTS, Behind
from dfbtrain.voices import HOME, LEVEL_DB, RATE

GUITARS = 3371780
SOURCES = {
    "guitar": f"https://zenodo.org/records/{GUITARS}",
    "drums": "https://magenta.tensorflow.org/datasets/groove",
}
ARCHIVES = {
    "guitar": f"https://zenodo.org/api/records/{GUITARS}/files/audio_mono-mic.zip/content",
    "drums": "https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0.zip",
}
#: Players kept out of training.
ASIDE = {"04": "valid", "05": "test", "drummer5": "valid", "drummer8": "test"}
#: At most this much of one player.
MINUTES = 20
#: How far the stage is below the voice in the pieces for `harm`, dB, and the pauses in them, s.
BELOW, PAUSE = 25, 2


def player_of(kind, name):
    """The player of a file in an archive, None for one that is not used."""
    if not name.endswith(".wav"):
        return None
    if kind == "guitar":
        return name.split("/")[-1].split("_")[0]
    # The short fills are left out.
    return name.split("/")[1] if "_beat_" in name else None


def write(out, kind, player, takes):
    """`takes` gives (samples, rate); as many as fit into the time of one player are used."""
    kept, room = [], round(MINUTES * 60 * RATE)
    for x, rate in takes:
        x = np.asarray(x, np.float64)
        x = x.mean(1) if x.ndim > 1 else x
        x = soxr.resample(x, rate, RATE)[:room]
        kept.append(x)
        room -= len(x)
        if room <= 0:
            break
    x = np.concatenate(kept)
    x *= 10 ** (LEVEL_DB / 20) / np.sqrt(np.mean(x[np.abs(x) > 1e-3] ** 2))
    part = ASIDE.get(player, "train")
    (out / part).mkdir(parents=True, exist_ok=True)
    np.save(out / part / f"{kind}_{player}.npy", np.round(np.clip(x, -1, 1) * 32767).astype(np.int16))
    return {"part": part, "seconds": round(len(x) / RATE), "licence": "CC-BY-4.0", "source": SOURCES[kind]}


def fetch(out):
    record(GUITARS)  # refuses another licence
    jobs = {}
    for kind, url in ARCHIVES.items():
        with zipfile.ZipFile(io.BufferedReader(Remote(url))) as z:
            for name in sorted(z.namelist()):
                if player := player_of(kind, name):
                    jobs.setdefault((kind, player), []).append(name)

    def one(job):
        (kind, player), names = job
        np.random.default_rng(0).shuffle(names)
        with zipfile.ZipFile(io.BufferedReader(Remote(ARCHIVES[kind]))) as z:
            return f"{kind}_{player}", write(
                out, kind, player, (sf.read(io.BytesIO(z.read(n))) for n in names)
            )

    with ThreadPoolExecutor(3) as pool:
        manifest = dict(pool.map(one, jobs.items()))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))


def clips(voices, stage, out, count, seed):
    """`count` pieces of 20 s: a voice with two pauses, and something played behind it all the time."""
    rng, behind = np.random.default_rng(seed), Behind(stage, torch.device("cpu"), seed)
    out.mkdir(parents=True, exist_ok=True)
    kinds = [sorted(voices.glob(f"*_{k}_*.wav")) for k in ("vctk", "vocalset")]
    for i in range(count):
        voice = kinds[i % 2][rng.integers(len(kinds[i % 2]))]
        x = sf.read(voice)[0]
        x = np.tile(np.concatenate([x, np.zeros(PAUSE * RATE)]), 2)
        name = (*INSTRUMENTS, "chords")[i // 2 % 3]
        if name == "chords":
            parts = behind.chords(-(-len(x) // RATE // 4) + 1).numpy()
            edge = np.minimum(
                1, np.minimum(np.arange(parts.shape[1]), np.arange(parts.shape[1])[::-1]) / 2400
            )
            y = (parts * edge).reshape(-1)[: len(x)]
        else:
            players = sorted(stage.glob(f"{name}_*.npy"))
            y = np.load(players[rng.integers(len(players))], mmap_mode="r")
            at = rng.integers(0, len(y) - len(x))
            y = y[at : at + len(x)] / 32767
        x = x + y / y.std() * x.std() * 10 ** (-BELOW / 20)
        sf.write(out / f"{i:02d}_{name}_{voice.stem.split('_', 1)[1]}.wav", x / np.abs(x).max() / 2, RATE)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=["fetch", "clips"])
    if ap.parse_args().step == "fetch":
        fetch(HOME / "stage")
    else:
        for part, seed in (("valid", 21), ("test", 22)):
            clips(HOME / "bench" / part, HOME / "stage" / part, HOME / "bench" / f"stage-{part}", 12, seed)
