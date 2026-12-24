"""Moves many sounds up by a few hertz each, as `crates/dfb-core/src/shift.rs` does it for one.

A chain of filters works sample by sample, which is slow on a GPU. Here the samples of a whole step
and all memories of the filters go through one matrix instead, which is the same sum.
"""

import math

import numpy as np
import torch

from dfbtrain import features as F

CHAINS = (
    (0.6923878, 0.9360654322959, 0.9882295226860, 0.9987488452737),
    (0.4021921162426, 0.8561710882420, 0.9722909545651, 0.9952884791278),
)


def _matrix():
    """From the samples of a step and the state before it to both chains' output and the new state,
    found by sending each input through alone."""
    chains, sections = len(CHAINS), len(CHAINS[0])
    # One sample of the past for the first chain, then two of input and of output for each section.
    state = 1 + chains * sections * 4
    given = np.eye(F.HOP + state)
    sound, before, memory = np.split(given, [F.HOP, F.HOP + 1], 1)
    before, memory = before[:, 0], memory.reshape(-1, chains, sections, 2, 2).copy()
    out = np.zeros((len(given), chains, F.HOP))
    for n in range(F.HOP):
        for c, chain in enumerate(CHAINS):
            x = (before, sound[:, n])[c]
            for k, a in enumerate(chain):
                heard, gave = memory[:, c, k, 0], memory[:, c, k, 1]
                y = a * a * (x + gave[:, 1]) - heard[:, 1]
                memory[:, c, k, 0] = np.stack([x, heard[:, 0]], 1)
                memory[:, c, k, 1] = np.stack([y, gave[:, 0]], 1)
                x = y
            out[:, c, n] = x
        before = sound[:, n]
    return np.concatenate([out.reshape(len(given), -1), before[:, None], memory.reshape(len(given), -1)], 1)


class Shift:
    def __init__(self, hertz):
        """`hertz` (batch): how far each sound is moved; at 0 it stays exactly as it is."""
        self.still = (hertz == 0)[:, None]
        self.turns = (hertz.double() * F.STEP_S / F.HOP)[:, None]
        self.matrix = torch.tensor(_matrix(), dtype=torch.float32, device=hertz.device)
        self.state = torch.zeros(len(hertz), len(self.matrix) - F.HOP, device=hertz.device)
        self.samples = torch.arange(F.HOP, dtype=torch.float64, device=hertz.device)

    def __call__(self, block):
        early, late, self.state = (torch.cat([block, self.state], 1) @ self.matrix).split(
            [F.HOP, F.HOP, self.state.shape[1]], 1
        )
        angle = (2 * math.pi * (self.turns * self.samples % 1)).float()
        self.samples = self.samples + F.HOP
        return torch.where(self.still, block, early * angle.cos() + late * angle.sin())
