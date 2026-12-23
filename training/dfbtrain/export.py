"""Weights as one file for `dfb-core`: DFNN1, length of the JSON, JSON, then the numbers."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

from dfbtrain import features as F
from dfbtrain.model import VoiceNet

MAGIC = b"DFNN1"
SETUP = {
    "rate": F.RATE,
    "window": F.N_FFT,
    "hop": F.HOP,
    "bands": F.BANDS,
    "floor_db": F.FLOOR_DB,
    "rise": F.RISE,
    "fall": F.FALL,
    "fall_in_pause": F.FALL_IN_PAUSE,
    "pause_db": F.PAUSE_DB,
    "voice_bins": list(F.VOICE_BINS),
    "range_db": list(F.RANGE_DB),
}


def pack(net, about):
    """`about` says where the weights come from: code version, data, score."""
    tensors, numbers, at = [], [], 0
    for name, value in net.state_dict().items():
        value = value.detach().cpu().numpy().astype("<f4")
        tensors.append({"name": name, "shape": list(value.shape), "at": at})
        numbers.append(value.tobytes())
        at += value.size
    head = {"about": about, "hidden": net.hidden, "inputs": net.inputs, "setup": SETUP}
    head["edges"] = F.band_edges().tolist()
    text = json.dumps(head | {"tensors": tensors}).encode()
    return MAGIC + struct.pack("<I", len(text)) + text + b"".join(numbers)


def unpack(data):
    """The network of a weights file, and what the file says about itself."""
    if data[:5] != MAGIC:
        raise ValueError("not a DFNN1 file")
    length = struct.unpack("<I", data[5:9])[0]
    head = json.loads(data[9 : 9 + length])
    numbers = np.frombuffer(data, "<f4", offset=9 + length)
    net = VoiceNet(head["hidden"], head.get("inputs", 1))
    state = {
        t["name"]: torch.tensor(numbers[t["at"] : t["at"] + int(np.prod(t["shape"]))].reshape(t["shape"]))
        for t in head["tensors"]
    }
    net.load_state_dict(state)
    return net, head["about"]


def fixture(folder):
    """A small random network and what it does with 0.4 s of sound, for the parity test in Rust."""
    torch.manual_seed(3)
    net = VoiceNet(16)
    n = F.HOP * 300
    x = torch.randn(1, n) * 0.05 * (torch.sin(torch.arange(n) / 1500) > -0.3)
    window = torch.tensor(F.windows()[0], dtype=torch.float32)
    with torch.no_grad():
        gains = net(F.power_of(F.spectra(x, window), window))[0]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "small.dfnn").write_bytes(pack(net, {"note": "random weights for the parity test"}))
    (folder / "sound.f32").write_bytes(x[0].numpy().astype("<f4").tobytes())
    (folder / "gains.f32").write_bytes(gains[::10].numpy().astype("<f4").tobytes())

    # The same with a second input: the sound itself, later and quieter.
    pair = VoiceNet(16, 2)
    back = torch.nn.functional.pad(x, (500, 0))[:, :n] * 0.3
    with torch.no_grad():
        both = pair(*(F.power_of(F.spectra(s, window), window) for s in (x, back)))
    (folder / "pair.dfnn").write_bytes(pack(pair, {"note": "random weights for the parity test"}))
    (folder / "back.f32").write_bytes(back[0].numpy().astype("<f4").tobytes())
    for name, values in zip(("pair-gains", "pair-shares"), both):
        (folder / f"{name}.f32").write_bytes(values[0, ::10].numpy().astype("<f4").tobytes())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fixture", type=Path, help="folder for the files of the parity test")
    fixture(ap.parse_args().fixture)
