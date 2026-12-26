"""Recordings of an own microphone and hall, for `dfbtrain.train --own <folder>`.

They stay in one folder that nobody else can read, apart from the public ones: it is copied to the
computer that trains, and deleted there when the training is over. Neither the folder nor the weights
that learned from it go into this repository.
"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from dfbtrain import measured, rooms
from dfbtrain.mix import SAMPLES

#: Stands in weights that learned from such recordings.
MARK = "recordings of an own microphone and hall, NOT TO BE PUBLISHED"


def prepare(clips, hall, folder, count, seed):
    """`clips`: a folder of dry takes. `hall`: a bank of the places measured in the hall, each with its
    neighbour. The rooms made from them differ as the public ones do, for the network shall learn the hall
    and not a handful of its points."""
    if folder.exists() and any(folder.iterdir()):
        # A take that was left out on purpose would stay in it and be learned from.
        raise FileExistsError(f"{folder} is not empty")
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o700)
    takes = sorted(clips.glob("*.wav"))
    if not takes:
        raise FileNotFoundError(f"no takes in {clips}")
    for k, path in enumerate(takes):
        # As whole numbers a float file would come out as silence.
        x, rate = sf.read(path, dtype="float32")
        if rate != rooms.RATE or x.ndim > 1 or len(x) <= SAMPLES:
            raise ValueError(f"{path} is not one channel at {rooms.RATE} Hz, longer than an example")
        x = np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16)
        np.save(folder / f"voice_{k:03}.npy", x)

    rng = np.random.default_rng(seed)
    places = rooms.read_bank(hall)

    def one():
        here, there = rng.permutation(places[rng.integers(len(places))])
        # Every measurement begins with the straight sound, however long it was on its way.
        return measured.make_room(rng, measured.trim(here), measured.trim(there), front=True)

    rooms.write_bank(folder / "rooms.dfir", (one() for _ in range(count)), count)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--hall", type=Path, required=True)
    ap.add_argument("--count", type=int, default=1000, help="rooms; their number is their share of the loops")
    ap.add_argument("--seed", type=int, default=41)
    args = ap.parse_args()
    prepare(args.clips, args.hall, args.folder, args.count, args.seed)
