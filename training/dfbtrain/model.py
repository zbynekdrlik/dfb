"""The network: a gain for each band, from the present and the past only."""

import torch
from torch import nn

from dfbtrain import features as F


class VoiceNet(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.hidden = hidden
        self.bands = F.Bands()
        self.register_buffer("mean", torch.full((F.BANDS,), -40.0))
        self.register_buffer("scale", torch.full((F.BANDS,), 1 / 20))
        self.into = nn.Linear(F.BANDS, hidden)
        self.first = nn.GRU(hidden, hidden, batch_first=True)
        self.second = nn.GRU(hidden, hidden, batch_first=True)
        self.out = nn.Linear(2 * hidden, F.BANDS)

    def _gains(self, seen, a=None, b=None):
        x = torch.relu(self.into((seen - self.mean) * self.scale))
        one, a = self.first(x, a)
        two, b = self.second(one, b)
        return self.bands.gains(torch.sigmoid(self.out(torch.cat([one, two], -1)))), a, b

    def forward(self, power):
        """Gains for whole recordings: (batch, steps, bins) in and out."""
        level = F.running_level(F.loudness(power))
        return self._gains(F.network_input(self.bands, power, level))[0]

    def start(self, batch, device):
        """The state before the first step."""
        zero = torch.zeros(1, batch, self.hidden, device=device)
        return torch.full((batch,), F.FLOOR_DB, device=device), zero, zero

    def step(self, power, state):
        """One step: (batch, bins) in and out, and the new state."""
        level, a, b = state
        level = F.next_level(level, F.loudness(power))
        seen = F.network_input(self.bands, power, level)
        gains, a, b = self._gains(seen[:, None], a, b)
        return gains[:, 0], (level, a, b)
