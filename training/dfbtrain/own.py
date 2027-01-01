"""Recordings of an own microphone and hall, for `dfbtrain.train --own <folder>`.

They stay in one folder that nobody else can read, apart from the public ones, on our own computers: see the
rules in `AGENTS.md`. The weights that learned from it may be published, the folder may not.
"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from dfbtrain import measured, rooms
from dfbtrain.mix import SAMPLES

#: Stands in weights that learned from such recordings.
MARK = "recordings of an own microphone and hall"


def prepare(clips, hall, folder, count, seed, channel=None, sung=None):
    """`clips`: a folder of dry takes, in which somebody speaks. `sung`: the same with singing. `hall`: a bank of the places measured in the hall, each with its
    neighbour. The rooms made from them differ as the public ones do, for the network shall learn the hall
    and not a handful of its points.

    `channel`: a file of numpy with the impulse response of the channel between the module and what the PA plays, its
    equaliser above all. The loop goes through it as well, and where it lifts a tone the hall whistles first. With it
    the colour is known, so it only differs a little."""
    if folder.exists() and any(folder.iterdir()):
        # A take that was left out on purpose would stay in it and be learned from.
        raise FileExistsError(f"{folder} is not empty")
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o700)
    for source, name in ((clips, "voice"), (sung, "sung")):
        if source is None:
            continue
        takes = sorted(source.glob("*.wav"))
        if not takes:
            raise FileNotFoundError(f"no takes in {source}")
        for k, path in enumerate(takes):
            # As whole numbers a float file would come out as silence.
            x, rate = sf.read(path, dtype="float32")
            if rate != rooms.RATE or x.ndim > 1 or len(x) <= SAMPLES:
                raise ValueError(f"{path} is not one channel at {rooms.RATE} Hz, longer than an example")
            x = np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16)
            np.save(folder / f"{name}_{k:03}.npy", x)

    rng = np.random.default_rng(seed)
    places = rooms.read_bank(hall)
    through = np.ones(1) if channel is None else np.load(channel)
    colour = rooms.pa_colour if channel is None else rooms.slight_colour

    def one():
        # Every measurement begins with the straight sound, however long it was on its way.
        pair = [measured.trim(place) for place in rng.permutation(places[rng.integers(len(places))])]
        pair = [signal.fftconvolve(place, through)[: rooms.TAPS] for place in pair]
        return measured.make_room(rng, *pair, front=True, colour=colour)

    rooms.write_bank(folder / "rooms.dfir", (one() for _ in range(count)), count)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--sung", type=Path, help="a folder of dry takes of our singers")
    ap.add_argument("--hall", type=Path, required=True)
    ap.add_argument(
        "--channel", type=Path, help="what the channel behind the module does, a response in a .npy"
    )
    ap.add_argument("--count", type=int, default=1000, help="rooms; their number is their share of the loops")
    ap.add_argument("--seed", type=int, default=41)
    args = ap.parse_args()
    prepare(args.clips, args.hall, args.folder, args.count, args.seed, args.channel, args.sung)
