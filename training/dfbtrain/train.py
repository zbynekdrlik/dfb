"""Trains the network inside the loop it will work in.

A pool of examples is refilled all the time from several kinds of loops (`KINDS`). At the start every
microphone signal comes from a loop without processing. After `--inside` steps most come from loops
that hold the present network itself, at gains where only a working one keeps the loop quiet. A
network that never heard its own mistakes come back would fail there. A part is made at today's
working gain, where the right thing to do is to leave the voice alone.

With `--return` the network also hears what the canceller expects to return, and learns how much of
it to take away. The canceller in turn learns only from what the network took away. Its loops (`PAIR`)
are only those it will meet: the canceller always runs.

A run that was interrupted goes on from its last checkpoint when it is started again. When its `--minutes`
are over, or a file `<name>.stop` appears beside its folder, it saves the step it is at and ends.
"""

import argparse
import json
import math
import os
import random
import subprocess
import time
from dataclasses import dataclass, fields, replace
from functools import partial
from itertools import accumulate, pairwise
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from dfbtrain import export, fading, judge, loop, mix
from dfbtrain import features as F
from dfbtrain.canceller import OPEN
from dfbtrain.mix import SAMPLES, Material
from dfbtrain.model import VoiceNet
from dfbtrain.own import MARK
from dfbtrain.swell import stands_out_db

DATA = (
    "voices: VCTK, VocalSet, LM-SSD, vocadito, Jingju a cappella, EMVD; halls: ChurchIR, Detmold, "
    "OK5; instruments: GuitarSet, Groove (all CC BY 4.0); simulated rooms and chords"
)
HOME = Path(os.environ.get("DFB_HOME", Path.home() / "data" / "dfb"))


@dataclass(frozen=True)
class Kind:
    gain_db: tuple[float, float]  # loop gain at the end of the example, against the ringing point
    net: bool  # the present network is in the loop
    canceller: bool
    share: float  # of the examples, once the network is in the loop
    sung: float | None = None  # share of singing among the recorded voices, else as in the material
    fed: float = 0.0  # share of the loops whose canceller hears all that the PA plays


KINDS = {
    "bare": Kind((-8.0, 8.0), net=False, canceller=False, share=0.1),
    "alone": Kind((0.0, 14.0), net=True, canceller=False, share=0.15),
    "both": Kind((2.0, 20.0), net=True, canceller=True, share=0.5),
    "normal": Kind((-12.0, -2.0), net=True, canceller=True, share=0.25),
}
#: The same without the canceller, for a network that has to do the work alone.
ALONE = {
    "bare": Kind((-8.0, 8.0), net=False, canceller=False, share=0.1),
    "alone": Kind((0.0, 14.0), net=True, canceller=False, share=0.6),
    "normal": Kind((-12.0, -2.0), net=True, canceller=False, share=0.3),
}
#: For a network that hears the return, as it is used: the canceller always runs. Today's working gain is
#: 6 dB below the ringing point, and what counts is how much louder it gets without whistling: so the
#: gains are those from there to 10 dB above the ringing point. Far above it every loop runs away, whatever
#: the network does, and those loops had most of the cost and taught it little. A howl without any
#: expected return would teach it to take away held notes on sight. `apart` is a microphone that the
#: loudspeakers do not reach, where the canceller finds a return in a held note that is none. That
#: happens most in singing, in the first seconds after switching on, so those two sing more.
PAIR = {
    "both": Kind((-4.0, 10.0), net=True, canceller=True, share=0.55),
    "normal": Kind((-14.0, -4.0), net=True, canceller=True, share=0.3, sung=0.8),
    "apart": Kind((-60.0, -25.0), net=True, canceller=True, share=0.15, sung=0.8),
}
#: How far the canceller trusts the way to stay, from quick to slow.
STAYS = (0.99, 0.9995)
#: Share of the loops that go on in the next refill, and how far the gain is moved in it at most, dB.
#: A quarter begins anew, so a canceller has heard its hall for 16 s in the mean.
GOES_ON, FADER = 0.75, 4.0
#: Loops made at once, and the steps between two refills. A step of 64 samples takes the GPU about
#: the same time for 64 loops and for 512.
LOOPS, REFILL = 512, 64
#: Steps between two checkpoints, at most: about two minutes. A run may be ended by others at any time.
SAVED = 100
#: Exit code of a run that was asked to end before its last step.
ASKED = 5


def calm(mic, target, music=0.0):
    """How much of its voice a loop has to keep by ear, (batch): all of it as long as what comes back is
    30 dB below the voice, where nobody hears it, and nothing from 20 dB below on, which is today's working
    gain. There what is left goes round again and grows with every word, which one look at the microphone
    does not show; whoever has to keep the voice as well leaves the return in it. The PA's `music` in the
    microphone, (batch) as a power, does not grow so and does not count."""
    more = (((mic - target) ** 2).mean(1) - music).clamp(min=0) / (target**2).mean(1).clamp(min=1e-12)
    return ((-20 - 10 * torch.log10(more + 1e-9)) / 10).clamp(0, 1)


def loss_of(net, mic, target, window, lost=2.0, back=None, beside=0.02, keeps=None, faded=None):
    """Difference of the compressed magnitudes. Lost voice counts `lost` times as much. `back` is the
    expected return for a network that hears it, and `faded` the level that must come back, as `loop.run` gives it,
    for one that hears that too.

    That difference asks for the right level everywhere, however quiet; it keeps the stage and the pauses
    as they are. Alone it counts a hiss that nobody hears more than a whistle with every word. So what the
    ear hears of the difference (dB, squared) counts as well, `beside` times. In both directions: whoever
    counts only what is too much turns the voice down. But a return also takes from a voice where the two
    cancel each other, and that no gain brings back: only what the network took is held against it.
    `keeps` (batch): the share of that, where missing voice is to count less by ear."""
    scale = 1 / target.std(1).clamp(min=1e-4)[:, None]
    heard, voice = F.spectra(mic, window), F.spectra(target * scale, window).abs()
    wrong = shares = None
    missed = lost * (torch.ones_like(scale) if keeps is None else keeps[:, None])[..., None]
    if back is None:
        gains = net(F.power_of(heard, window))
    else:
        wrong = F.spectra(back, window)
        gains, shares = net(
            *F.looks(window, heard, wrong, None if faded is None else each_step(faded, heard))
        )

    def cost(rows):
        left = heard[rows] if shares is None else heard[rows] - shares[rows] * wrong[rows]
        # Not `abs`: its slope at zero is not a number.
        size = (left.real**2 + left.imag**2 + 1e-20).sqrt() * scale[rows][..., None]
        with torch.no_grad():
            most = torch.maximum(size, heard[rows].abs() * scale[rows][..., None])
        size = gains[rows] * size
        got, want = (size + 1e-6) ** 0.3, (voice[rows] + 1e-6) ** 0.3
        weight = torch.where(got < want, lost, 1.0)
        level = (weight * (got - want) ** 2).mean((1, 2)).sum()
        by_ear = stands_out_db(voice[rows], size, missed[rows], most)
        return level + beside * (by_ear**2).mean((1, 2)).sum()

    # A few examples at a time, each time made again for the way back: a card has no room for all of them.
    parts = [slice(k, k + 8) for k in range(0, len(mic), 8)]
    return sum(checkpoint(cost, rows, use_reentrant=False) for rows in parts) / len(mic)


def each_step(levels, heard):
    """The levels of `fading` for every step of `heard`."""
    return levels.repeat_interleave(fading.BLOCK, 1)[:, : heard.shape[1]]


def learn(cost_of, signals, pieces=2):
    """Adds the slopes of `cost_of(*signals)` to the parameters and returns the cost. The examples go through one half
    after the other: the slopes are the same, and other programs find room on the card."""
    n, total = len(signals[0]), 0.0
    for part in zip(*(x.split(math.ceil(n / pieces)) for x in signals)):
        cost = cost_of(*part) * (len(part[0]) / n)
        cost.backward()
        total += cost.item()
    return total


class Pool:
    """Microphone signals, their targets and expected returns, in main memory as 16-bit numbers. With `faded` also
    the levels that had to come back, for a network that hears them."""

    def __init__(self, size, faded=False):
        self.kept = torch.zeros(3, size, SAMPLES, dtype=torch.int16)
        self.peaks = torch.zeros(3, size)
        self.faded = (
            torch.zeros(size, fading.blocks(SAMPLES), F.BANDS, dtype=torch.float16) if faded else None
        )
        self.keeps = torch.ones(size)
        self.filled = self.next = 0

    def add(self, *signals, keeps=1.0, faded=None):
        """Microphone, target and return, what `calm` says of each example, and the levels of `fading`. Each signal
        fills the 16 bits by itself: beside a howl a quiet stage would be rounded away, and silence would be taught."""
        size = self.kept.shape[1]
        where = (torch.arange(len(signals[0])) + self.next) % size
        for kept, peaks, x in zip(self.kept, self.peaks, signals):
            peak = x.abs().amax(1).clamp(min=1e-9)
            kept[where] = (x / peak[:, None] * 32767).round().short().cpu()
            peaks[where] = peak.cpu()
        self.keeps[where] = torch.as_tensor(keeps).cpu()
        if self.faded is not None:
            self.faded[where] = faded.half().cpu()
        self.next = int(where[-1] + 1) % size
        self.filled = min(self.filled + len(where), size)

    def draw(self, n, device):
        pick = torch.randint(0, self.filled, (n,))
        peaks = self.peaks[:, pick]
        # A random level again: the network must not learn from it.
        level = 10 ** ((torch.rand(n) * 40 - 40) / 20) / peaks.amax(0).clamp(min=1e-5)
        sizes = (peaks * level / 32767).to(device)[..., None]
        signals = [x[pick].to(device, non_blocking=True).float() * s for x, s in zip(self.kept, sizes)]
        more = []
        if self.faded is not None:
            louder = 20 * torch.log10(level)[:, None, None].to(device)
            more = [self.faded[pick].to(device, non_blocking=True).float() + louder]
        return *signals, *more, self.keeps[pick].to(device)


class Halls:
    """The loops of the refill before. Most of them go on in the next one: the same hall, the microphone
    where it was, and what the canceller has learned there, right or wrong, but another voice. In a
    service it has listened for minutes; an example lasts four seconds."""

    def __init__(self, seed=0, share=None):
        self.dice, self.share = torch.Generator().manual_seed(seed), share or GOES_ON
        self.order = self.setting = self.learned = self.same = None

    def feeds(self, n):
        """Decides which of `n` loops go on, and says how loud the canceller hears the PA in them; NaN for the
        others. The examples are drawn with that: what a PA plays hangs on it."""
        self.same = torch.rand(n, generator=self.dice) < self.share
        if self.setting is None or self.learned is None:
            return None
        return torch.where(self.same, self.setting.feed, float("nan"))

    def go_on(self, new, lowest, highest):
        """`new` with the halls of the loops that go on in place of its own. `lowest` and `highest`
        (batch): the gains at which each loop may end."""
        old = self.setting
        if old is not None and self.learned is not None:
            self._take_over(old, new, lowest, highest)
        # Not on the card: the halls of a refill take 0.2 GB, and the steps between two refills need all of it.
        self.setting = replace(new, **{f.name: getattr(new, f.name).cpu() for f in fields(new)})
        return new

    def _take_over(self, old, new, lowest, highest):
        n, same = len(new.delay), self.same
        if same is None:
            same = torch.rand(n, generator=self.dice) < self.share
        self.same = None
        # Where the microphone came to, and as the other place the one it came from.
        walk = old.walk[:, None]
        here, there = old.rooms[:, 0], old.rooms[:, 1]
        end = here + walk * (there - here)
        places = torch.stack([end, torch.where(walk > 0, here, there)], 1)
        step = torch.rand(n, generator=self.dice) * 2 * FADER - FADER
        gain = old.gain_db[:, 1]
        gains = torch.stack([gain, (gain + step).clamp(lowest, highest)], 1)
        kept = {"rooms": places, "delay": old.delay, "gain_db": gains, "shift": old.shift}
        kept |= {"feed": old.feed, "after": old.after}
        for name, x in kept.items():
            value = getattr(new, name)
            where = same.view(-1, *[1] * (value.dim() - 1)).to(value.device)
            setattr(new, name, torch.where(where, x.to(value), value))
        begin = [torch.zeros(()), torch.tensor(OPEN), torch.zeros(())]
        self.learned = [
            torch.where(same.view(-1, *[1] * (x.dim() - 1)), x, b.to(x.dtype))
            for x, b in zip(self.learned, begin)
        ]


def in_known_halls(name, batch):
    """The loops of a check, and then the same ones with the voice of another example, in the halls that
    the canceller knows by then: name, batch and halls of each."""
    halls, end = Halls(share=1.0), batch.setting.gain_db[:, 1].cpu()
    yield name, batch.moved(halls.go_on(replace(batch.setting), end, end)), halls
    # The halls and gains of `other` are taken over from the loops before, what belongs to its voice stays.
    other = mix.rolled(batch)
    yield name, other.moved(halls.go_on(replace(other.setting), end, end)), halls


def heard(batch, kind, net, halls=None):
    """What the network hears in the loops of a batch: the microphone, the expected return and, if it hears that, the
    level that had to come back. A network with one input gets the microphone without that return, and zeros."""
    stays = None
    if kind.canceller:
        # Even steps on a logarithmic scale of 1 - stays.
        slow, quick = math.log(1 - STAYS[1]), math.log(1 - STAYS[0])
        stays = 1 - torch.exp(torch.linspace(slow, quick, len(batch.source), device=batch.source.device))
    # Only a network that decides itself what to trust may teach the canceller.
    pair = net.inputs > 1
    inside = net if kind.net else None
    music = {"music": batch.played, "loud": batch.loud()} if bool((batch.setting.feed > 0).any()) else {}
    if net.inputs > 2:
        music["tables"] = fading.learned(tables(batch.setting))
    mic, back, faded = loop.run(batch.source, batch.setting, inside, stays, guided=pair, halls=halls, **music)
    return (mic, back, faded) if pair else (mic - back, torch.zeros_like(back), faded)


def tables(setting):
    """How the hall of each loop fades, half way of what the microphone walks."""
    here, there = setting.rooms.unbind(1)
    return fading.table(here + 0.5 * setting.walk[:, None] * (there - here), setting.delay)


def kept_by_ear(batch, mic):
    """`calm` for the loops of a batch."""
    return calm(mic, batch.source, batch.music())


def fill(pool, material, net, n, *kinds, halls=None):
    """`n` new examples, each kind in its share. They run at once, so all of these kinds have the
    network and the canceller alike. A pool that gets one kind at a time holds only a few draws: it
    often lacks a kind, and the network forgets it until the next one. With `halls` most of them go
    on where the last ones ended, which needs the same `n` and kinds every time."""
    if len({(k.net, k.canceller) for k in kinds}) != 1:
        raise ValueError("these kinds cannot run at once")
    whole = sum(k.share for k in kinds)
    ends = [round(n * s / whole) for s in accumulate(k.share for k in kinds)]
    counts = [b - a for a, b in pairwise([0, *ends])]
    # Every new size of a transform takes its tables from the card itself, past what PyTorch keeps for
    # later. After hours of steps PyTorch keeps all of the card, so it gives back what it does not use.
    torch.cuda.empty_cache()
    # The place in a batch decides how quickly the canceller of a loop forgets.
    order = torch.randperm(n)
    feeds = [None] * len(kinds)
    if halls is not None:
        # A loop that goes on keeps its place, and with it how quickly it forgets.
        halls.order = order if halls.order is None else halls.order
        known = halls.feeds(n)
        if known is not None:
            feeds = known[halls.order.argsort()].to(material.device).split(counts)
    batches = [material.batch(c, k.gain_db, k.sung, k.fed, f) for c, k, f in zip(counts, kinds, feeds) if c]
    if halls is None:
        b = batches[0] if len(batches) == 1 else mix.join(batches, order)
        mic, back, faded = heard(b, kinds[0], net)
    else:
        b = mix.join(batches, halls.order)
        # Twice the same examples would leave the loops too little of the card.
        del batches
        ends = torch.tensor([k.gain_db for c, k in zip(counts, kinds) for _ in range(c)])[halls.order]
        b = b.moved(halls.go_on(replace(b.setting), *ends.T))
        mic, back, faded = heard(b, kinds[0], net, halls)
    pool.add(mic, b.source, back, keeps=kept_by_ear(b, mic), faded=faded)


@torch.no_grad()
def input_statistics(net, pool, window, device):
    seen = []
    for _ in range(8):
        mic, _, back, *faded, _ = pool.draw(16, device)
        heard = F.spectra(mic, window)
        faded = [each_step(x, heard) for x in faded]
        looks = F.looks(window, heard, F.spectra(back, window), *faded)[: net.inputs]
        seen.append(net.look(F.running_level(F.loudness(looks[0])), *looks).flatten(0, 1))
    seen = torch.cat(seen)
    net.mean.copy_(seen.mean(0))
    # An even level tells nothing more when it is stretched. How well the return fits has no level.
    least = torch.ones_like(net.scale)
    least[2 * F.BANDS : 3 * F.BANDS] = 0.1
    net.scale.copy_(1 / seen.std(0).clamp(min=least))


def share_of_rate(progress):
    """Learning rate over a run, 0 to 1 in and out: up in the first twentieth, then down in a half cosine."""
    if progress < 0.05:
        return 0.04 + 0.96 * progress / 0.05
    return 0.5 + 0.5 * math.cos(math.pi * (progress - 0.05) / 0.95)


def main(argv=None):
    began = time.monotonic()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", help="folder for this run in ~/data/dfb/runs")
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--inside", type=int, default=6_000, help="step from which the loops hold the network")
    ap.add_argument("--hidden", type=int, default=256, help="units; more than `--init` has: it grows")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--pool", type=int, default=3072)
    ap.add_argument("--rate", type=float, default=1e-3)
    ap.add_argument("--init", type=Path, help="weights to start from")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--rooms", nargs="*", default=["", "measured-", "front-"], help="banks, by the start of their names"
    )
    ap.add_argument("--own", type=Path, help="a folder from `dfbtrain.own`: our own voice and hall")
    ap.add_argument("--lost", type=float, default=3.0, help="how much more lost voice costs than left noise")
    ap.add_argument("--beside", type=float, default=0.02, help="how much whistling beside the voice costs")
    ap.add_argument("--loops", type=int, default=LOOPS, help="loops made at once")
    ap.add_argument("--judged", type=int, default=24, help="cases of speech and of singing in each check")
    ap.add_argument("--every", type=int, default=1000, help="steps between checks and checkpoints")
    ap.add_argument("--minutes", type=float, default=math.inf, help="time after which the run ends itself")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--new-halls", action="store_true", help="every loop begins in a hall it does not know")
    # Most of our microphones get the sound of the PA, and then the return is music as well. A training with 0.6 of
    # that took more of the stage than one without and rang sooner (27.12.2026).
    ap.add_argument(
        "--fed", type=float, default=0.0, help="share of the loops whose canceller hears the PA's music"
    )
    only = ap.add_mutually_exclusive_group()
    only.add_argument("--alone", action="store_true", help="no canceller in any loop")
    only.add_argument("--return", dest="pair", action="store_true", help="hears the expected return too")
    ap.add_argument(
        "--fit",
        action="store_true",
        help="with `--return`: and how well it fits, and how loud it must be by how the hall fades",
    )
    args = ap.parse_args(argv)
    if args.fit and not args.pair:
        ap.error("`--fit` goes with `--return`")
    kinds = ALONE if args.alone else PAIR if args.pair else KINDS
    if args.pair:
        kinds = {name: replace(kind, fed=args.fed) for name, kind in kinds.items()}

    def kinds_at(step):
        if step <= args.inside:
            return [next(iter(kinds.values()))]
        if args.pair:
            return list(kinds.values())
        return rng.choices(list(kinds.values()), [k.share for k in kinds.values()])

    device = torch.device(args.device)
    out = HOME / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    window = torch.tensor(F.windows()[0], dtype=torch.float32, device=device)

    def make(part, seed):
        banks = [HOME / "rooms" / f"{b}{part}.dfir" for b in args.rooms]
        own = args.own if part == "train" else None
        return Material(HOME / "voices" / part, banks, HOME / "stage" / part, device, seed, own)

    def cost_of(net, mic, target, back, *rest):
        *faded, keeps = rest
        given = back if args.pair else None
        return loss_of(net, mic, target, window, args.lost, given, args.beside, keeps, *faded)

    material, checks = make("train", args.seed), make("valid", 1)
    held = {}
    halls = Halls(args.seed) if args.pair and args.inside == 0 and not args.new_halls else None
    for name, kind in kinds.items():
        held[name] = checks.batch(min(64, args.loops), kind.gain_db, fed=kind.fed)
    inputs = 4 if args.fit else 1 + args.pair
    net, before = export.unpack(args.init.read_bytes()) if args.init else (VoiceNet(args.hidden, inputs), {})
    ours = args.own or MARK in before.get("data", "")
    if net.inputs < inputs:
        net = net.with_return(inputs)
    pool = Pool(args.pool, faded=net.inputs > 2)
    if args.hidden > net.hidden:
        net = net.wider(args.hidden)
    net.to(device)
    if device.type == "cuda":
        # The shares of a refill come in many sizes, and by itself PyTorch keeps the tables of 4096.
        torch.backends.cuda.cufft_plan_cache[device.index or 0].max_size = 64
    # A slow average of the weights is steadier than the weights themselves.
    steady = VoiceNet(net.hidden, net.inputs).to(device)
    steady.load_state_dict(net.state_dict())

    saved, stop = out / "checkpoint.pt", out.with_name(f"{args.name}.stop")
    optimiser = torch.optim.AdamW(net.parameters(), lr=args.rate, weight_decay=1e-4)
    code = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    done, best, total, count = 0, float("inf"), 0.0, 0
    if saved.exists():
        state = torch.load(saved, map_location=device, weights_only=True)
        net.load_state_dict(state["net"])
        steady.load_state_dict(state["steady"])
        optimiser.load_state_dict(state["optimiser"])
        done, best = state["step"], state["best"]
        # Other examples than the ones before the break.
        material = make("train", args.seed + done)
        print(f"goes on after step {done}", flush=True)

    # After the checkpoint is read: loops around an untrained network would teach it mistakes again.
    started = time.time()
    while pool.filled < min(2 * args.loops, args.pool):
        fill(pool, material, steady, args.loops, *kinds_at(done + 1), halls=halls)
    print(f"pool of {pool.filled} after {time.time() - started:.0f} s", flush=True)
    if not args.init and not saved.exists():
        input_statistics(net, pool, window, device)
        steady.load_state_dict(net.state_dict())

    def save(step):
        state = {"net": net.state_dict(), "steady": steady.state_dict(), "step": step, "best": best}
        state |= {"optimiser": optimiser.state_dict()}
        torch.save(state, saved.with_suffix(".new"))
        saved.with_suffix(".new").replace(saved)

    for step in range(done + 1, args.steps + 1):
        if step % REFILL == 0:
            fill(pool, material, steady, args.loops, *kinds_at(step), halls=halls)
        for group in optimiser.param_groups:
            group["lr"] = args.rate * share_of_rate(step / args.steps)
        optimiser.zero_grad(set_to_none=True)
        loss = learn(partial(cost_of, net), pool.draw(args.batch, device))
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimiser.step()
        with torch.no_grad():
            for s, n in zip(steady.parameters(), net.parameters()):
                s.lerp_(n, min(0.002, 10 / (10 + step)) if step > 100 else 1.0)
        total, count = total + loss, count + 1
        if step % args.every == 0 or step == args.steps:
            row = {
                "step": step,
                "loss": round(total / count, 5),
                "hours": round((time.time() - started) / 3600, 2),
            }
            checked = [(name, b, None) for name, b in held.items()]
            if halls:
                # One after the other: the second look begins with what the first one has learned.
                checked = (one for name, b in held.items() for one in in_known_halls(name, b))
            # The same dice every time, and the training goes on with its own.
            with torch.no_grad(), torch.random.fork_rng():
                torch.manual_seed(1)
                for name, b, again in checked:
                    mic, back, faded = heard(b, kinds[name], steady, again)
                    signals = (mic, b.source, back, *([faded] if net.inputs > 2 else []), kept_by_ear(b, mic))
                    parts = zip(*(x.split(32) for x in signals))
                    values = [cost_of(steady, *part).item() for part in parts]
                    row[f"{name} known" if name in row else name] = round(sum(values) / len(values), 5)
            if args.pair:
                # What it is all for. The costs above can fall while this does.
                for name, x in judge.clean(steady, checks, args.judged).items():
                    row[f"clean {name}"] = round(float(np.median(x)), 1)
            print(json.dumps(row), flush=True)
            total, count = 0.0, 0
            about = {
                "run": args.name,
                "code": code,
                "data": f"{DATA}; {MARK}" if ours else DATA,
            } | row
            (out / "last.dfnn").write_bytes(export.pack(steady, about))
            score = sum(value for name, value in row.items() if name.split()[0] in kinds)
            if score < best:
                best = score
                (out / "best.dfnn").write_bytes(export.pack(steady, about))
            save(step)
        elif step % SAVED == 0:
            save(step)
        if step < args.steps and (stop.exists() or time.monotonic() - began >= 60 * args.minutes):
            save(step)
            print(f"stopped after step {step}", flush=True)
            raise SystemExit(ASKED)


if __name__ == "__main__":
    main()
