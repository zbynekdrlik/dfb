"""The hand that holds the microphone, as `crates/dfb-bench/src/hand.rs` has it, for many loops at once.

It is never still, and at 10 kHz a centimetre turns the phase of all that comes back by a third of a circle. Every
arrival comes from one of four directions, and moves by what the hand moves along that. A preacher walks as well while
he speaks: the body moves the same microphone farther and slower.
"""

import math

import torch

from dfbtrain import features as F

#: The corners of a tetrahedron, each one as long as 1.
CORNERS = torch.tensor([[1.0, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / 3**0.5
#: Samples for each centimetre that sound flies.
CENTIMETRE = F.RATE / 34_300
#: Every return waits so many samples for the hand, and it never moves farther than `FAR`.
WAITS, FAR = 128, 114.0
TAPS = 24
#: How often it turns in a second, slowly with the body and faster with the words, and how far each time.
TURNS = ((0.3, 0.8), (1.5, 0.6))
#: How often the body goes there and back in a second.
BODY = 0.2


def path(cm, steps, random, walk=None):
    """Where each hand is before every step and after the last one: (batch, 3, steps + 1), in samples of sound. `cm`
    (batch) is how far it moves along any line, as the root mean square, and `walk` the same for the body."""
    out = torch.zeros(len(cm), 3, steps + 1, device=cm.device)
    moves = [(turns, share * cm) for turns, share in TURNS] + ([(BODY, walk)] if walk is not None else [])
    for turns, far in moves:
        every = F.RATE / F.HOP / 2 / turns
        at = torch.arange(steps + 1, device=cm.device) / every
        # From one place to the next by half a cosine; the mean square on such a way is 3/4 of that of the places.
        places = torch.rand(len(cm), 3, int(at[-1]) + 2, device=cm.device, generator=random) * 4 - 2
        first = at.long()
        t = 0.5 - 0.5 * torch.cos(math.pi * (at - first))
        out += far[:, None, None] * torch.lerp(places[..., first], places[..., first + 1], t)
    return out * CENTIMETRE


def direction(parts, device=None):
    """From which direction each part of a way comes, one step long."""
    return torch.tensor([(k * 2_654_435_761 % 2**32) >> 30 for k in range(parts)], device=device)


class Hand:
    def __init__(self, path):
        self.away = torch.einsum("bas,ca->bcs", path, CORNERS.to(path.device)).clamp(-FAR, FAR)
        self.past = torch.zeros(len(path), len(CORNERS), TAPS + 2 * WAITS, device=path.device)
        self.within = (torch.arange(F.HOP, device=path.device) + 0.5) / F.HOP
        self.taps = torch.arange(TAPS, device=path.device) - (TAPS // 2 - 1)

    def __call__(self, back, k):
        """What the microphone hears in step `k` of what comes `back` from each direction, (batch, 4, samples),
        `WAITS` samples later, give or take what the hand does."""
        self.past = torch.cat([self.past, back], 2)[:, :, -(TAPS + 2 * WAITS + F.HOP) :]
        away = torch.lerp(self.away[..., k, None], self.away[..., k + 1, None], self.within)
        newest = self.past.shape[2] - F.HOP + torch.arange(F.HOP, device=back.device)
        moment = newest - WAITS + away
        whole = moment.floor()
        at = self.taps - (moment - whole)[..., None]
        between = (0.5 + 0.5 * torch.cos(math.pi * at / (TAPS / 2))) * torch.sinc(at)
        where = whole.long()[..., None] + self.taps
        heard = self.past.gather(2, where.flatten(2)).view(where.shape)
        return (heard * between).sum((1, 3))
