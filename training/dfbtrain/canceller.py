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
    (batch): how far everything that goes out is moved, hertz."""

    def __init__(self, inner, stays, guided=False, shift=None):
        self.guided = guided
        self.shift = Shift(shift) if shift is not None else None
        batch, device = len(stays), stays.device
        self.inner, self.keep = inner, (stays**2)[:, None, None]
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
        self.count = 0

    def learned(self):
        """What it knows of the way, for another one that goes on in the same hall."""
        return self.way, self.doubt, self.rest

    def go_on(self, learned):
        """Begins with what another one has learned, as after a break in the sound."""
        self.way, self.doubt, self.rest = (x.to(self.way.device) for x in learned)
        for _ in range(2):
            self._use()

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
        self.rest += 0.3 * (left.real**2 + left.imag**2 - self.rest)
        noise = 2 * self.rest + 1e-9 + 0.5 * (self.doubt * power).sum(1)
        step = self.doubt / noise[:, None]
        way = self.way + step * x.conj() * left[:, None]
        doubt = (1 - 0.5 * step * power).clamp(min=0) * self.doubt
        size = way.real**2 + way.imag**2
        self.doubt = self.keep * doubt + (1 - self.keep) * (size + 1e-5)
        time = torch.fft.irfft(way, SIZE)[..., :BLOCK]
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
        if not self.guided:
            self._got_worse(block, block, block - self.back)
        expected = self.back
        self.clean = torch.cat([self.clean[:, F.HOP :], block - expected], 1)
        out = self.inner(block, expected)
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
            self._learn()
            self._use()
        if self.shift is not None:
            out = self.shift(out)
        self.sent = torch.cat([self.sent[:, F.HOP :], out], 1)
        return out
