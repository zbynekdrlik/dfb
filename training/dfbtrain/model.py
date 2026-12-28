"""The network: a gain for each band, from the present and the past only.

With two inputs it also hears what a canceller expects to return from the PA, and gives for each
band the share of that prediction to take away before the gain. With four it hears besides how well
that prediction fits the microphone, and how loud the return must be by how the hall fades.
"""

import torch
from torch import nn

from dfbtrain import features as F


class VoiceNet(nn.Module):
    def __init__(self, hidden=256, inputs=1):
        super().__init__()
        self.hidden, self.inputs = hidden, inputs
        wide = inputs * F.BANDS
        self.bands = F.Bands()
        self.register_buffer("mean", torch.full((wide,), -40.0))
        self.register_buffer("scale", torch.full((wide,), 1 / 20))
        # How well the return fits is no level, it goes from -1 to 1.
        fit = slice(2 * F.BANDS, 3 * F.BANDS)
        self.mean[fit], self.scale[fit] = 0, 2
        self.into = nn.Linear(wide, hidden)
        self.first = nn.GRU(hidden, hidden, batch_first=True)
        self.second = nn.GRU(hidden, hidden, batch_first=True)
        self.out = nn.Linear(2 * hidden, min(inputs, 2) * F.BANDS)

    def _gains(self, seen, a=None, b=None):
        x = torch.relu(self.into((seen - self.mean) * self.scale))
        one, a = self.first(x, a)
        two, b = self.second(one, b)
        out = torch.sigmoid(self.out(torch.cat([one, two], -1)))
        return [self.bands.gains(o) for o in out.split(F.BANDS, -1)], a, b

    def look(self, level, power, back=None, same=None, faded=None):
        """The input itself, from what `features.looks` gives."""
        seen = [F.network_input(self.bands.levels(power), level)]
        nothing = torch.full_like(seen[0], F.RANGE_DB[0])
        if self.inputs > 1:
            seen.append(nothing if back is None else F.network_input(self.bands.levels(back), level))
        if self.inputs > 2:
            seen.append(torch.zeros_like(nothing) if back is None else F.fit(self.bands, same, power, back))
            seen.append(nothing if back is None else F.network_input(faded, level))
        return torch.cat(seen, -1)

    def forward(self, power, *more):
        """Gains for whole recordings: (batch, steps, bins) in and out. With more inputs also the shares of the
        prediction. They take what `features.looks` gives; the microphone alone means that nothing returns."""
        level = F.running_level(F.loudness(power))
        out = self._gains(self.look(level, power, *more))[0]
        return out[0] if self.inputs == 1 else tuple(out)

    @torch.no_grad()
    def with_return(self, inputs=2):
        """The same network with more inputs, two or four, which it does not listen to yet."""
        net = VoiceNet(self.hidden, inputs).to(self.mean.device)
        old, new = self.state_dict(), net.state_dict()
        heard, given = len(old["mean"]), len(old["out.bias"])
        new["mean"][:heard], new["scale"][:heard] = old["mean"], old["scale"]
        new["into.weight"].zero_()[:, :heard] = old["into.weight"]
        new["into.bias"].copy_(old["into.bias"])
        new["out.weight"].zero_()[:given] = old["out.weight"]
        # A small share: enough to learn from, too little to harm.
        new["out.bias"].fill_(-3.0)[:given] = old["out.bias"]
        for name in old:
            if name.startswith(("first.", "second.")):
                new[name].copy_(old[name])
        net.load_state_dict(new)
        return net

    @torch.no_grad()
    def wider(self, hidden):
        """The same network with more units, which nothing listens to yet."""
        net = VoiceNet(hidden, self.inputs).to(self.mean.device)
        old, new, n = self.state_dict(), net.state_dict(), self.hidden
        for name in ("mean", "scale", "out.bias"):
            new[name].copy_(old[name])
        for name in ("into.weight", "into.bias"):
            new[name][:n] = old[name]
        # The output hears both layers, side by side.
        new["out.weight"].zero_()
        for layer in range(2):
            new["out.weight"][:, layer * hidden :][:, :n] = old["out.weight"][:, layer * n :][:, :n]
        for name in old:
            if name.startswith(("first.", "second.")):
                # Three gates, one below the other. The old units do not hear the new ones.
                for o, w in zip(old[name].chunk(3), new[name].chunk(3)):
                    w[:n] = 0
                    w[(slice(n),) * o.dim()] = o
        net.load_state_dict(new)
        return net

    def start(self, batch, device):
        """The state before the first step."""
        zero = torch.zeros(1, batch, self.hidden, device=device)
        return torch.full((batch,), F.FLOOR_DB, device=device), zero, zero

    def step(self, power, state, *more):
        """One step of `forward`: (batch, bins) in and out, and the new state."""
        level, a, b = state
        level = F.next_level(level, F.loudness(power))
        out, a, b = self._gains(self.look(level, power, *more)[:, None], a, b)
        out = [o[:, 0] for o in out]
        return out[0] if self.inputs == 1 else tuple(out), (level, a, b)
