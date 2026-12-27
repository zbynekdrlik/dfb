"""The canceller of `crates/dfb-bench/src/canceller.rs` for many loops at once.

It learns the way from the plug-in's own output through the PA and the hall back to the microphone
and hands the predicted return to what comes behind it: `inner(block, back)`.
"""

import math

import torch

from dfbtrain import features as F
from dfbtrain.shift import Shift

BLOCK, ORDER, LOOK = 256, 32, 1024
SIZE = 2 * BLOCK
# A quarter of a second. Half of it leaves more of the hall behind, twice as much learns too slowly.
TAPS = 12288
OPEN = 0.01
# How much less of the way stays the same at 10 kHz, how that grows, and how much it is at most.
TURNS, TURNS_FROM, TURNS_MOST = 0.1, 2_000.0, 0.3
# With the sound of the PA nothing is learned from a microphone that hears it 50 dB below what is played. The live
# version also knows one that is switched off; here there is none.
# What was expected from it is not expected then, when it is 20 dB more than the microphone hears.
DEAF, FAR_BELOW = 1e-5, 0.01


def whitener(x):
    """Coefficients that turn each voice into noise, (batch, ORDER + 1)."""
    n = x.shape[1]
    window = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(n, device=x.device) / n)
    s = torch.fft.rfft(x * window, 2 * n)
    r = torch.fft.irfft(s.real**2 + s.imag**2, 2 * n)[:, : ORDER + 1].double()
    lag = (torch.arange(ORDER)[:, None] - torch.arange(ORDER)[None]).abs().to(x.device)
    matrix = r[:, lag]
    matrix[:, range(ORDER), range(ORDER)] = r[:, :1] * 1.0001 + 1e-9
    a = torch.linalg.solve(matrix, -r[:, 1:])
    return torch.cat([torch.ones_like(r[:, :1]), a], 1).float()


def whiten(x, a):
    """Each row of `x` through its own filter; the first ORDER samples are used up."""
    return torch.nn.functional.conv1d(x[None], a.flip(1)[:, None], groups=len(x))[0]


class Canceller:
    """`inner` is what comes after it. `stays` (batch): how far the way is trusted to stay. `guided`:
    learn only from what `inner` took away, so that a voice is not mistaken for its own return. `shift`
    (batch): how far everything that goes out is moved, hertz. `fed` (batch): it is told what the PA plays, see
    `hear_pa`, and no loudspeaker is heard sooner than `after` (batch) samples later."""

    def __init__(self, inner, stays, guided=False, shift=None, fed=None, after=None):
        self.guided = guided
        self.shift = Shift(shift) if shift is not None else None
        batch, device = len(stays), stays.device
        self.inner = inner
        above = torch.linspace(0, F.RATE / 2, BLOCK + 1, device=device) - TURNS_FROM
        turns = TURNS * (above.clamp(min=0) / (10_000.0 - TURNS_FROM)) ** 2
        self.keep = ((stays[:, None] - turns.clamp(max=TURNS_MOST)) ** 2)[:, None]
        self.turns = (stays**2)[:, None, None] - self.keep
        self.parts = TAPS // BLOCK
        self.way = torch.zeros(batch, self.parts, BLOCK + 1, dtype=torch.complex64, device=device)
        self.doubt = torch.full((batch, self.parts, BLOCK + 1), OPEN, device=device)
        self.rest = torch.zeros(batch, BLOCK + 1, device=device)
        # The way in steps of the loop, ready to use, and the spectra it works on.
        self.steps = TAPS // F.HOP
        self.ready = torch.zeros(batch, self.steps, F.HOP + 1, dtype=torch.complex64, device=device)
        self.next = torch.zeros_like(self.ready)
        self.past = torch.zeros(batch, 2 * self.steps, F.HOP + 1, dtype=torch.complex64, device=device)
        self.mic = torch.zeros(batch, BLOCK + ORDER + F.HOP, device=device)
        # What `inner` let through, one step late.
        self.kept = torch.zeros(batch, BLOCK + ORDER, device=device)
        self.sent = torch.zeros(batch, TAPS + SIZE + ORDER + 2 * F.HOP, device=device)
        self.clean = torch.zeros(batch, LOOK, device=device)
        self.back_before = torch.zeros(batch, F.HOP, device=device)
        self.heard = torch.zeros(batch, device=device)
        self.before = torch.zeros(batch, device=device)
        self.after = torch.zeros(batch, device=device)
        self.fed = fed if fed is not None and bool(fed.any()) else None
        if self.fed is not None:
            # The first sample of the way is one step old.
            taps = torch.arange(TAPS, device=device).reshape(self.parts, BLOCK) + F.HOP
            self.open = ~self.fed[:, None, None] | (taps >= after[:, None, None])
            self.played = torch.zeros(batch, device=device)
            self.deaf = torch.zeros(batch, dtype=torch.long, device=device)
        self.count = 0

    def learned(self):
        """What it knows of the way, for another one that goes on in the same hall."""
        return self.way, self.doubt, self.rest

    def go_on(self, learned):
        """Begins with what another one has learned, as after a break in the sound."""
        self.way, self.doubt, self.rest = (x.to(self.way.device) for x in learned)
        for _ in range(2):
            self._use()

    def hear_pa(self, pa):
        """Before each step: all that the PA played one step ago, the own sound in it. It takes the place of the
        own output."""
        if self.fed is not None:
            self.sent[:, -F.HOP :] = torch.where(self.fed[:, None], pa, self.sent[:, -F.HOP :])

    def _listens(self, block):
        """Which microphones hear so little of the PA that nothing can be learned from them."""
        heard, sent = (block**2).sum(1), (self.sent[:, -F.HOP :] ** 2).sum(1)
        # As long as the way is, the PA is still heard.
        self.played = torch.maximum(sent, self.played * (1 - 1 / self.steps))
        deaf = self.fed & (heard < DEAF * self.played)
        # A look goes this many steps back.
        self.deaf = torch.where(deaf, BLOCK // F.HOP + 2, self.deaf)
        nothing = deaf & (heard < FAR_BELOW * (self.back**2).sum(1))
        self.back = torch.where(nothing[:, None], 0.0, self.back)

    def _back(self):
        """What is expected to return in this step. Nothing returns sooner than one step."""
        slot = self.steps - 1 - self.count % self.steps
        now = torch.fft.rfft(self.sent[:, -2 * F.HOP :])
        self.past[:, slot] = self.past[:, slot + self.steps] = now
        sum_ = (self.past[:, slot : slot + self.steps] * self.ready).sum(1)
        return torch.fft.irfft(sum_, 2 * F.HOP)[:, F.HOP :]

    def _use(self):
        """Takes the way of the block before into use and makes the new one ready. The step between
        gives the live version time to spread the work."""
        taps = torch.fft.irfft(self.way, SIZE)[..., :BLOCK].reshape(len(self.way), self.steps, F.HOP)
        self.ready, self.next = self.next, torch.fft.rfft(taps, 2 * F.HOP)

    def _look(self):
        """Learns and uses it, but nothing changes where the microphone was deaf."""
        if self.fed is None or not bool((self.deaf > 0).any()):
            self._learn()
            self._use()
            return
        names = ("way", "doubt", "rest", "ready", "next")
        before = [getattr(self, name) for name in names]
        self._learn()
        self._use()
        for name, old in zip(names, before):
            new = getattr(self, name)
            setattr(self, name, torch.where((self.deaf > 0).view(-1, *[1] * (new.dim() - 1)), old, new))

    def _learn(self):
        a = whitener(self.clean)
        if self.guided:
            # Everything one step back, where the answer of `inner` is.
            mic, sent = self.mic[:, : -F.HOP] - self.kept, self.sent[:, : -F.HOP]
        else:
            mic, sent = self.mic[:, F.HOP :], self.sent[:, F.HOP :]
        mic, sent = whiten(mic, a), whiten(sent, a)
        x = sent[:, -(SIZE + BLOCK * (self.parts - 1)) :].unfold(1, SIZE, BLOCK).flip(1)
        x = torch.fft.rfft(x)
        power = x.real**2 + x.imag**2
        expected = torch.fft.irfft((self.way * x).sum(1), SIZE)[:, BLOCK:]
        left = torch.fft.rfft(torch.nn.functional.pad(mic - expected, (BLOCK, 0)))
        self.rest = self.rest + 0.3 * (left.real**2 + left.imag**2 - self.rest)
        noise = 2 * self.rest + 1e-9 + 0.5 * (self.doubt * power).sum(1)
        step = self.doubt / noise[:, None]
        # What arrives in a part of the way does so at all frequencies: it may be as loud as it is elsewhere.
        usual = (self.way.real**2 + self.way.imag**2).mean(2, keepdim=True)
        way = self.way + step * x.conj() * left[:, None]
        doubt = (1 - 0.5 * step * power).clamp(min=0) * self.doubt
        size = way.real**2 + way.imag**2
        self.doubt = self.keep * doubt + (1 - self.keep) * (size + 1e-5) + self.turns * usual
        time = torch.fft.irfft(way, SIZE)[..., :BLOCK]
        if self.fed is not None:
            time = time * self.open
        self.way = torch.fft.rfft(time, SIZE)

    def _got_worse(self, mic, without, with_):
        """The rows whose prediction makes it worse start again: the way has changed there.
        A mistake that nobody hears beside the microphone does not count."""
        self.heard += 0.05 * ((mic**2).sum(1) - self.heard)
        self.before += 0.05 * ((without**2).sum(1) - self.before)
        self.after += 0.05 * ((with_**2).sum(1) - self.after)
        lost = self.after > 2 * self.before + 0.01 * self.heard
        if bool(lost.any()):
            self.way[lost] = 0
            self.doubt[lost] = OPEN
            self.rest[lost] = 0
            self.ready[lost] = 0
            self.next[lost] = 0
            self.after = torch.where(lost, self.before, self.after)
            self.back = torch.where(lost[:, None], 0.0, self.back)

    def __call__(self, block):
        self.mic = torch.cat([self.mic[:, F.HOP :], block], 1)
        self.back = self._back()
        if self.fed is not None:
            self._listens(block)
        if not self.guided:
            self._got_worse(block, block, block - self.back)
        expected = self.back
        self.clean = torch.cat([self.clean[:, F.HOP :], block - expected], 1)
        out = self.inner(block, expected, self.sent[:, -F.HOP :])
        self.kept = torch.cat([self.kept[:, F.HOP :], out], 1)
        if self.guided:
            # The prediction of the step before against what `inner` took away of it. Not against the
            # microphone: a voice and its return can cancel each other there.
            mic = self.mic[:, -2 * F.HOP : -F.HOP]
            taken = mic - out
            self._got_worse(mic, taken, taken - self.back_before)
            self.back_before, self.back = self.back, expected
        self.count += 1
        if self.count % (BLOCK // F.HOP) == 0:
            self._look()
        if self.fed is not None:
            self.deaf = (self.deaf - 1).clamp(min=0)
        if self.shift is not None:
            out = self.shift(out)
        self.sent = torch.cat([self.sent[:, F.HOP :], out], 1)
        return out
