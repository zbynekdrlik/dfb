"""Measured rooms, all CC BY 4.0, turned into the same banks as the simulated ones.

`collect` takes one omnidirectional (or single) capsule of each published response. `bank` makes
rooms from them: two neighbouring places of the same loudspeaker, with the colour of a PA, a
microphone that stands beside or behind it, and a reverberation that may be a little shorter than
measured. With `front` the microphone stands in front of the loudspeaker instead, as our preacher does:
most of the sound comes straight. No hall is in more than one part.
"""

import argparse
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from dfbtrain import rooms
from dfbtrain.rooms import RATE, TAPS

HOME = Path.home() / "data" / "dfb"
BEFORE = 48  # samples kept in front of the first sound
#: In front of a loudspeaker: the straight sound against all the rest, dB. In our own hall -9 to +11 dB, half
#: of the places above +2.
STRAIGHT_DB = (-6.0, 10.0)
#: How far the loudest of the high tones, from `HIGH` on, stands above the loudest of all others in a room, dB, and by
#: how much they are turned to get there at most. The measured halls swallow them, and a voice microphone in front of
#: a PA behind a channel with an equaliser does not: in our own hall most whistles stood there.
HIGH, HIGH_DB, TURNED_DB = 4500.0, (-12.0, 3.0), (-3.0, 19.0)
#: Halls kept out of training.
HELD = {
    "valid": {"aachen_chapel", "copenhagen_auditorium", "ok5_jeti_lecture_hall", "ok5_kitchen_akulab"},
    "test": {"arvedi", "detmold_sommertheater", "ok5_karjalainen_lecture_room"},
}


def part_of(hall):
    return next((part for part, halls in HELD.items() if hall in halls), "train")


def trim(x):
    """Starts one millisecond before the first sound and has the length of a bank's rooms."""
    x = np.asarray(x, np.float64)
    first = int(np.argmax(np.abs(x) > 0.1 * np.abs(x).max()))
    x = x[max(0, first - BEFORE) :][:TAPS]
    return np.pad(x, (0, TAPS - len(x))).astype(np.float32)


def _wavs(path, pattern):
    """(match, first channel) of every sound in the archive whose name fits."""
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            m = re.search(pattern, name)
            if m and "__MACOSX" not in name:
                x, rate = sf.read(io.BytesIO(z.read(name)), always_2d=True)
                if rate != RATE:
                    raise ValueError(f"{name} has the rate {rate}")
                yield m, x[:, 0]


def _sources(raw):
    """(hall, loudspeaker, place, response) of everything that is used."""
    import h5py

    for m, x in _wavs(raw / "church" / "ChurchIR.zip", r"OMNI/(S\w)_(M\w)_OMNI_(\d+)\.wav$"):
        yield "church", m[1] + m[2], int(m[3]), x
    path = raw / "arvedi_auditorium" / "arvedi_auditorium_dataset.zip"
    for m, x in _wavs(path, r"rirs/rir-(S\d+)-([A-Z])(\d+)\.wav$"):
        yield "arvedi", m[1] + m[2], int(m[3]), x
    path = raw / "detmold" / "DetmoldSRIR_v01.zip"
    for m, x in _wavs(path, r"SetC_DenseKH_LSOrchestra/Data/Omni/(S\d+)R(\d+)\.wav$"):
        yield "detmold_konzerthaus", m[1], int(m[2]), x
    for hall in ("Brahmssaal", "SommerTheater"):
        for m, x in _wavs(path, rf"SetA_SingleSources/Data/{hall}/OpenArray/(C\d+S\d+)R(\d+)\.wav$"):
            yield f"detmold_{hall.lower()}", m[1], int(m[2]), x
    path = raw / "aachen_chapel" / "impulse_responses.zip"
    for m, x in _wavs(path, r"(Source\d)_BRIR/S\d+-\w+_R(\d+)\.wav$"):
        yield "aachen_chapel", m[1], int(m[2]), x
    with zipfile.ZipFile(raw / "ok5_25_spaces" / "measurements.zip") as z:
        for name in sorted(z.namelist()):
            if name.endswith(".sofa") and "__MACOSX" not in name:
                with h5py.File(io.BytesIO(z.read(name))) as f:
                    for k, x in enumerate(f["Data.IR"][:, 0, : 2 * TAPS]):
                        yield f"ok5_{Path(name).stem}", "S", k, x
    with h5py.File(raw / "niels_bohr_auditorium" / "rir_NBI_line.h5") as f:
        for line in ("line01", "line02", "line03"):
            for k, x in enumerate(f[line]["impulse_response"][:, : 2 * TAPS]):
                yield "copenhagen_auditorium", line, k, x


def collect(raw, out):
    """One file per hall: `x` (places, taps), `speaker` and `place` of each."""
    halls = {}
    for hall, speaker, place, x in _sources(raw):
        halls.setdefault(hall, []).append((speaker, place, trim(x)))
    out.mkdir(parents=True, exist_ok=True)
    for hall, rows in halls.items():
        rows.sort(key=lambda r: r[:2])
        np.savez(
            out / f"{hall}.npz",
            x=np.stack([r[2] for r in rows]),
            speaker=np.array([r[0] for r in rows]),
            place=np.array([r[1] for r in rows]),
        )
    return {hall: len(rows) for hall, rows in halls.items()}


def lift(rng, irs):
    """The high tones as loud as it is drawn for this room, in all of its places alike."""
    hz, level = np.fft.rfftfreq(1 << 16, 1 / RATE), np.abs(np.fft.rfft(irs[0], 1 << 16))
    high, want = hz > HIGH, rng.uniform(*HIGH_DB)

    def misses(db):
        """The shelf lifts a part of what lies below as well."""
        got = level * np.abs(signal.sosfreqz(rooms.shelf(HIGH, db), hz, fs=RATE)[1])
        return abs(20 * np.log10(got[high].max() / got[~high].max()) - want)

    return signal.sosfilt(rooms.shelf(HIGH, min(np.arange(*TURNED_DB), key=misses)), irs)


def make_room(rng, *places, front=False, colour=None, high=False):
    """The responses of a bank from measured ones, in the order a performer would pass them. The first
    place in `front` of a loudspeaker says how close it is for all of them. `colour` makes that of a PA that is known;
    without it any PA and any channel are drawn. `high` draws how loud the high tones are as well: for the training,
    for the halls that judge must stay as they were made."""
    pa = (colour or rooms.pa_colour)(rng)
    behind = 10 ** (-rng.uniform(0, 15) / 20)
    faster = np.exp(-np.arange(TAPS) / RATE * rng.uniform(0, 4))
    late = int(rng.uniform(0.003, 0.03) * RATE)
    edge = signal.get_window("hann", 96)[48:]
    first = np.concatenate([np.ones(BEFORE + 72), edge, np.zeros(TAPS - BEFORE - 120)])
    dull = signal.butter(1, 1000, "low", fs=RATE, output="sos")
    irs = np.zeros((len(places), TAPS))
    # From place to place the sound takes a moment longer or shorter: 2 ms for two far ones.
    longer = np.cumsum(rng.uniform(-1, 1, len(places))) * 0.002 / len(places)
    close = 0.0
    if front:
        straight = places[0] * faster * first
        close = np.linalg.norm(places[0] * faster - straight) / np.linalg.norm(straight)
        close *= 10 ** (rng.uniform(*STRAIGHT_DB) / 20)
    for k, x in enumerate(places):
        x = x * faster
        direct = x * first
        x = x - direct
        x = x + (close * direct if front else behind * direct + (1 - behind) * signal.sosfilt(dull, direct))
        x = signal.sosfilt(pa, x)
        at = max(1, late + (int(longer[k] * RATE) if len(places) == 2 else 0))
        irs[k, at:] = x[: TAPS - at]
    return rooms.finish(lift(rng, irs) if high else irs)


def bank(measured, part, path, count, seed, front=False):
    """A hall counts with the square root of its places: half of the rooms then come from the four
    large halls and half from the many small rooms."""
    rng = np.random.default_rng(seed)
    halls = [np.load(p) for p in sorted(measured.glob("*.npz")) if part_of(p.stem) == part]
    halls = [{k: h[k] for k in ("x", "speaker", "place")} for h in halls]
    if not halls:
        raise FileNotFoundError(f"no measured halls for {part} in {measured}")

    weight = np.sqrt([len(h["x"]) for h in halls])
    how = {"front": front, "high": part == "train"}

    def one():
        h = halls[rng.choice(len(halls), p=weight / weight.sum())]
        i = rng.integers(len(h["x"]))
        near = np.flatnonzero((h["speaker"] == h["speaker"][i]) & (np.arange(len(h["x"])) != i))
        if len(near) == 0:
            return make_room(rng, h["x"][i], h["x"][i], **how)
        near = near[np.argsort(np.abs(h["place"][near] - h["place"][i]), kind="stable")[:3]]
        return make_room(rng, h["x"][i], h["x"][rng.choice(near)], **how)

    rooms.write_bank(path, (one() for _ in range(count)), count)


def walks(measured, path, count, seed, back):
    """Walks along the measured lines of Copenhagen, one place per centimetre. In the eight seconds
    of a benchmark voice that is 0.25 m/s one way, and 0.5 m/s there and `back`."""
    rng = np.random.default_rng(seed)
    h = np.load(measured / "copenhagen_auditorium.npz")
    x, speaker = h["x"], h["speaker"]

    def one(k):
        line = x[speaker == ("line01", "line02")[k % 2]]
        return make_room(rng, *(np.concatenate([line, line[-2::-1]]) if back else line))

    rooms.write_bank(path, (one(k) for k in range(count)), count)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(collect(HOME / "raw" / "rooms", HOME / "rooms" / "measured"), indent=1))
    for name, back in (("slow", False), ("fast", True)):
        walks(HOME / "rooms" / "measured", HOME / "rooms" / f"walk-{name}.dfir", 6, 24, back)
    for part, count, seed in (("train", 2000, 21), ("valid", 60, 22), ("test", 100, 23)):
        bank(HOME / "rooms" / "measured", part, HOME / "rooms" / f"measured-{part}.dfir", count, seed)
    for part, count, seed in (("train", 1500, 31), ("valid", 60, 32), ("test", 100, 33)):
        bank(HOME / "rooms" / "measured", part, HOME / "rooms" / f"front-{part}.dfir", count, seed, True)
