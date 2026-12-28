"""The number that counts, on the card: how much louder a voice may get in a hall that the module knows
before more whistles beside the words than in today's channel. Speech and singing apart.

It leads a training, whose own loss can fall while this gets worse. It is quicker than `clean` of the
benchmark and not the same: four seconds, no cuts, no slow search, halls of both kinds. What a network
reaches, the benchmark says. Until 28.12.2026 the microphone stood still here, so older numbers are higher.

    uv run python -m dfbtrain.judge <weights>...
"""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dfbtrain import export, fading, hand, loop, mix
from dfbtrain import features as F
from dfbtrain.swell import swell_db

#: Today's working gain against the ringing point, and the gains that are tried against it, dB.
WORKING = -6.0
GAINS = (-3.0, 0.0, 3.0, 6.0, 9.0, 12.0)
LEVELS_DB = (-50.0, -44.0, -38.0)
#: How far the hand and the body move every microphone, as `--hand 3 --walk 30` of the benchmark: a preacher who walks.
HAND_CM, WALK_CM = 3.0, 30.0
#: Rows whose spectra are held at once.
ROWS = 16


def clean_db(swells, today):
    """The gain at which each case (columns) swells as much as it does `today`; between two gains on a
    straight line. The lowest gain when it is too much there already, the highest when it never is."""
    out = []
    for column, limit in zip(np.asarray(swells).T, np.asarray(today)):
        over = np.flatnonzero(column > limit)
        k = over[0] if len(over) else len(GAINS)
        if k == 0 or k == len(GAINS):
            out.append(GAINS[0] if k == 0 else GAINS[-1])
            continue
        low, high = column[k - 1], column[k]
        out.append(GAINS[k - 1] + (GAINS[k] - GAINS[k - 1]) * (limit - low) / (high - low))
    return np.array(out)


def _voices(people, cases, rng):
    out = []
    for k in range(cases):
        x = people[rng.integers(len(people))]
        at = rng.integers(0, len(x) - mix.SAMPLES)
        x = np.asarray(x[at : at + mix.SAMPLES], np.float32) / 32767
        out.append(x / max(x.std(), 1e-6) * 10 ** (LEVELS_DB[k % len(LEVELS_DB)] / 20))
    return np.stack(out)


def _heard(voice, mic, back=None, faded=None, net=None):
    """What whistles beside each voice in what goes out, and how loud the voice still is there (dB), one row
    after the other."""
    window = torch.tensor(F.windows()[0], dtype=torch.float32, device=voice.device)
    swells, levels = [], []
    for k in range(0, len(voice), ROWS):
        rows = slice(k, k + ROWS)
        got = F.spectra(mic[rows], window)
        if net is not None:
            wrong = F.spectra(back[rows], window)
            level = None
            if net.inputs > 2:
                level = faded[rows].repeat_interleave(fading.BLOCK, 1)[:, : got.shape[1]]
            gains, shares = net(*F.looks(window, got, wrong, level))
            got = gains * (got - shares * wrong)
        own, got = F.spectra(voice[rows], window).abs(), got.abs()
        swells.append(swell_db(own, got))
        level = (got * own).sum((1, 2)) / (own**2).sum((1, 2)).clamp(min=1e-20)
        levels.append(20 * torch.log10(level + 1e-6))
    return [torch.cat(x).cpu().numpy() for x in (swells, levels)]


@torch.no_grad()
def clean(net, material, cases=24, before=2, seed=1):
    """`clean` of a network that hears the return, one value for each case, by kind of voice. The
    canceller has heard `before` other voices in the hall."""
    rng, device = np.random.default_rng(seed), material.device
    singers = [x for kind, people in material.people.items() if kind != "vctk" for x in people]
    kinds = {"spoken": material.people["vctk"], "sung": singers}
    n = cases * len(kinds)
    rounds = [np.concatenate([_voices(p, cases, rng) for p in kinds.values()]) for _ in range(before + 1)]
    chosen = rng.integers(0, len(material.rooms), n)
    halls = torch.tensor(np.stack([material.rooms[k] for k in chosen]), device=device)
    delay = torch.tensor(rng.integers(192, 1200, n), device=device)
    level = torch.tensor([20 * math.log10(x.std()) for x in rounds[-1]], dtype=torch.float32, device=device)
    dice = torch.Generator(device).manual_seed(seed + 1_000_003)
    cm, walk = (torch.full((n,), far, device=device) for far in (HAND_CM, WALK_CM))
    sways = hand.path(cm, rounds[-1].shape[1] // F.HOP, dice, walk)

    def setting(gains, level):
        """Every case at every gain, with gate and compressor set for voices of this `level`."""
        times, gain = len(gains), torch.tensor(gains, device=device).repeat_interleave(n) + WORKING
        still = torch.zeros(times * n, device=device)
        return loop.Setting(
            rooms=halls.repeat(times, 1, 1),
            delay=delay.repeat(times),
            gain_db=torch.stack([gain, gain], 1),
            walk=still,
            channel_db=level.repeat(times),
            shift=still,
            hand=sways.repeat(times, 1, 1),
        )

    voice = torch.tensor(rounds[-1], device=device)
    today, loud = _heard(voice, loop.run(voice, setting([0.0], level))[0])
    # Set for the microphone, the compressor would have less to do behind a network that turns down.
    silent = torch.full((n, fading.blocks(voice.shape[1]), F.BANDS), fading.NOTHING_DB, device=device)
    kept = torch.tensor(_heard(voice, voice, torch.zeros_like(voice), silent, net)[1], device=device)
    learned, everywhere = SimpleNamespace(learned=None), setting(GAINS, level + kept)
    stays = torch.full((len(GAINS) * n,), 0.9995, device=device)
    # As the module knows it after half a minute: some dB beside the truth.
    tables = None
    if net.inputs > 2:
        random = torch.Generator(device).manual_seed(seed)
        tables = fading.table(halls[:, 0], delay)
        tables = fading.beside(tables, random).repeat(len(GAINS), 1, 1)
    for x in rounds:
        source = torch.tensor(x, device=device).repeat(len(GAINS), 1)
        mic, back, faded = loop.run(source, everywhere, net, stays, guided=True, halls=learned, tables=tables)
    swells, levels = (x.reshape(len(GAINS), n) for x in _heard(source, mic, back, faded, net))
    # What the network took of the voice is not louder in the hall, whatever the fader says.
    values = clean_db(swells, today)
    values += [np.interp(v, GAINS, x) for v, x in zip(values, levels.T)] - loud
    return {name: values[k * cases : (k + 1) * cases] for k, name in enumerate(kinds)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", nargs="+", type=Path)
    ap.add_argument("--home", type=Path, default=Path.home() / "data" / "dfb")
    ap.add_argument("--cases", type=int, default=24)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    device = torch.device(args.device)
    banks = [args.home / "rooms" / f"{b}valid.dfir" for b in ("", "measured-", "front-")]
    material = mix.Material(args.home / "voices" / "valid", banks, args.home / "stage" / "valid", device, 1)
    for path in args.weights:
        net = export.unpack(path.read_bytes())[0].to(device).eval()
        row = {"weights": f"{path.parent.name}/{path.stem}"}
        for name, x in clean(net, material, args.cases).items():
            row[name] = round(float(np.median(x)), 1)
            row[f"{name}, worst tenth"] = round(float(np.quantile(x, 0.1)), 1)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
