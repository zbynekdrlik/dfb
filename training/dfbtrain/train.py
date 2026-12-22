"""Trains the network, first beside the loop and then inside it.

A pool of examples is refilled all the time. At the start every microphone signal comes from a loop
without processing. After `--inside` steps most of them come from loops that the present network
itself works in, at gains where only a working network keeps the loop quiet. A network that never
heard its own mistakes come back would fail there.

A run that was interrupted goes on from its last checkpoint when it is started again.
"""

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

import torch

from dfbtrain import export, loop
from dfbtrain import features as F
from dfbtrain.mix import SAMPLES, Material
from dfbtrain.model import VoiceNet

HOME = Path(os.environ.get("DFB_HOME", Path.home() / "data" / "dfb"))
BESIDE_DB, INSIDE_DB = (-8.0, 8.0), (0.0, 14.0)
#: Loops made at once, and the steps between two refills. A step of 64 samples takes the GPU about
#: the same time for 64 loops and for 512.
LOOPS, REFILL = 512, 64


def loss_of(net, mic, target, window):
    """Difference of the compressed magnitudes. Lost voice counts double."""
    scale = 1 / target.std(1).clamp(min=1e-4)[:, None]
    heard, voice = F.spectra(mic, window), F.spectra(target * scale, window).abs()
    gains = net(F.power_of(heard, window))
    size = heard.abs() * scale[..., None]
    got, want = (gains * size + 1e-6) ** 0.3, (voice + 1e-6) ** 0.3
    weight = torch.where(got < want, 2.0, 1.0)
    return (weight * (got - want) ** 2).mean()


class Pool:
    """Microphone signals with their dry voices, kept in main memory as 16-bit numbers."""

    def __init__(self, size):
        self.mic = torch.zeros(size, SAMPLES, dtype=torch.int16)
        self.target = torch.zeros(size, SAMPLES, dtype=torch.int16)
        self.filled = self.next = 0

    def add(self, mic, target):
        # Scaled up together, so that a quiet voice keeps its precision.
        top = torch.maximum(mic.abs().amax(1), target.abs().amax(1)).clamp(min=1e-5)[:, None]
        where = (torch.arange(len(mic)) + self.next) % len(self.mic)
        self.mic[where] = (mic / top * 32767).round().short().cpu()
        self.target[where] = (target / top * 32767).round().short().cpu()
        self.next = int(where[-1] + 1) % len(self.mic)
        self.filled = min(self.filled + len(mic), len(self.mic))

    def draw(self, n, device):
        pick = torch.randint(0, self.filled, (n,))
        both = [x[pick].to(device, non_blocking=True).float() / 32767 for x in (self.mic, self.target)]
        # A random level again: the network must not learn from it.
        level = 10 ** ((torch.rand(n, 1, device=device) * 40 - 40) / 20)
        return both[0] * level, both[1] * level


def fill(pool, material, net, n, inside):
    b = material.batch(n, INSIDE_DB if inside else BESIDE_DB)
    pool.add(loop.run(b.source, b.setting, net if inside else None), b.target)


@torch.no_grad()
def input_statistics(net, pool, window, device):
    seen = []
    for _ in range(8):
        power = F.power_of(F.spectra(pool.draw(16, device)[0], window), window)
        seen.append(F.network_input(net.bands, power, F.running_level(F.loudness(power))).flatten(0, 1))
    seen = torch.cat(seen)
    net.mean.copy_(seen.mean(0))
    net.scale.copy_(1 / seen.std(0).clamp(min=1))


def share_of_rate(progress):
    """Learning rate over a run, 0 to 1 in and out: up in the first twentieth, then down in a half cosine."""
    if progress < 0.05:
        return 0.04 + 0.96 * progress / 0.05
    return 0.5 + 0.5 * math.cos(math.pi * (progress - 0.05) / 0.95)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", help="folder for this run in ~/data/dfb/runs")
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--inside", type=int, default=6_000, help="step from which the loops hold the network")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--pool", type=int, default=3072)
    ap.add_argument("--rate", type=float, default=1e-3)
    ap.add_argument("--init", type=Path, help="weights to start from")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--rooms", nargs="*", default=["", "measured-"], help="banks, by the start of their names"
    )
    ap.add_argument("--loops", type=int, default=LOOPS, help="loops made at once")
    ap.add_argument("--every", type=int, default=1000, help="steps between checks and checkpoints")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    out = HOME / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    window = torch.tensor(F.windows()[0], dtype=torch.float32, device=device)
    material = Material(
        HOME / "voices" / "train", [HOME / "rooms" / f"{b}train.dfir" for b in args.rooms], device, args.seed
    )
    checks = Material(
        HOME / "voices" / "valid", [HOME / "rooms" / f"{b}valid.dfir" for b in args.rooms], device, 1
    )
    pool, held = Pool(args.pool), {}
    for inside in (False, True):
        held[inside] = [
            checks.batch(min(64, args.loops), INSIDE_DB if inside else BESIDE_DB) for _ in range(2)
        ]
    net = export.unpack(args.init.read_bytes())[0] if args.init else VoiceNet(args.hidden)
    net.to(device)
    # A slow average of the weights is steadier than the weights themselves.
    steady = VoiceNet(net.hidden).to(device)
    steady.load_state_dict(net.state_dict())

    started = time.time()
    while pool.filled < min(2 * args.loops, args.pool):
        fill(pool, material, None, args.loops, False)
    print(f"pool of {pool.filled} after {time.time() - started:.0f} s", flush=True)
    saved = out / "checkpoint.pt"
    if not args.init and not saved.exists():
        input_statistics(net, pool, window, device)
        steady.load_state_dict(net.state_dict())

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
        material = Material(
            HOME / "voices" / "train",
            [HOME / "rooms" / f"{b}train.dfir" for b in args.rooms],
            device,
            args.seed + done,
        )
        print(f"goes on after step {done}", flush=True)
    for step in range(done + 1, args.steps + 1):
        if step % REFILL == 0:
            inside = step > args.inside and (step // REFILL) % 10 < 6
            fill(pool, material, steady, args.loops, inside)
        mic, target = pool.draw(args.batch, device)
        loss = loss_of(net, mic, target, window)
        for group in optimiser.param_groups:
            group["lr"] = args.rate * share_of_rate(step / args.steps)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimiser.step()
        with torch.no_grad():
            for s, n in zip(steady.parameters(), net.parameters()):
                s.lerp_(n, min(0.002, 10 / (10 + step)) if step > 100 else 1.0)
        total, count = total + loss.item(), count + 1
        if step % args.every == 0 or step == args.steps:
            row = {
                "step": step,
                "loss": round(total / count, 5),
                "hours": round((time.time() - started) / 3600, 2),
            }
            with torch.no_grad():
                for inside, batches in held.items():
                    values = []
                    for b in batches:
                        heard = loop.run(b.source, b.setting, steady if inside else None)
                        values += [
                            loss_of(steady, m, t, window).item()
                            for m, t in zip(heard.split(32), b.target.split(32))
                        ]
                    row["valid_inside" if inside else "valid_beside"] = round(sum(values) / len(values), 5)
            print(json.dumps(row), flush=True)
            total, count = 0.0, 0
            about = {
                "run": args.name,
                "code": code,
                "data": "VCTK, VocalSet (CC BY 4.0), simulated rooms",
            } | row
            (out / "last.dfnn").write_bytes(export.pack(steady, about))
            score = row["valid_beside"] + row["valid_inside"]
            if score < best:
                best = score
                (out / "best.dfnn").write_bytes(export.pack(steady, about))
            state = {"net": net.state_dict(), "steady": steady.state_dict(), "step": step, "best": best}
            state |= {"optimiser": optimiser.state_dict()}
            torch.save(state, saved.with_suffix(".new"))
            saved.with_suffix(".new").rename(saved)


if __name__ == "__main__":
    main()
