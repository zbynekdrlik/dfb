"""Many feedback loops at once on the GPU, to make training material.

The same loop as `crates/dfb-bench/src/closed_loop.rs`, one step of 64 samples at a time. The gate
and the compressor work per step here, not per sample; the benchmark in Rust has the exact ones.
"""

import math
from dataclasses import dataclass

import torch

from dfbtrain import features as F
from dfbtrain.canceller import Canceller
from dfbtrain.fading import BLOCK, NOTHING_DB, Fading, blocks
from dfbtrain.hand import CORNERS, WAITS, Hand, direction

#: A loop gain below this, dB, is a microphone that the loudspeakers hardly reach, not one that is quieter in the PA.
FAR_DB = -14.0


@dataclass
class Setting:
    """One loop per row."""

    rooms: torch.Tensor  # (batch, 2, taps): the two places of the microphone
    delay: torch.Tensor  # samples outside of processing and room, at least one step
    gain_db: torch.Tensor  # at the start and at the end, (batch, 2)
    walk: torch.Tensor  # how much of the way to the second place the microphone goes, 0 to 1
    channel_db: torch.Tensor  # voice level for gate and compressor; NaN for none
    shift: torch.Tensor | None = None  # how far a canceller moves what goes out, hertz; None for not at all
    # How loud a canceller hears all that the PA plays, 0 for its own output instead, and how many samples later no
    # loudspeaker is heard yet.
    feed: torch.Tensor | None = None
    after: torch.Tensor | None = None
    hand: torch.Tensor | None = None  # where the hand is, from `hand.path`; None for a stand

    def reach_db(self):
        """How much less of the PA comes to each microphone than its hall says."""
        return (self.gain_db.amax(1) - FAR_DB).clamp(max=0)


class Streaming:
    """The network step by step, as `Stft` in Rust does it."""

    def __init__(self, net, batch, device):
        a, s = F.windows()
        self.net = net
        self.analysis = torch.tensor(a, dtype=torch.float32, device=device)
        self.synthesis = torch.tensor(s, dtype=torch.float32, device=device)
        self.input = torch.zeros(batch, F.N_FFT, device=device)
        self.expected = torch.zeros(batch, F.N_FFT, device=device)
        # The level that must come back in the next step, by band, dB.
        self.faded = torch.full((batch, F.BANDS), NOTHING_DB, device=device)
        self.tail = torch.zeros(batch, F.HOP, device=device)
        self.state = net.start(batch, device)

    def __call__(self, block, back=None):
        """`back` is what a canceller expects to return in this step. A network with one input gets the microphone
        without it."""
        if back is not None and self.net.inputs == 1:
            block, back = block - back, None
        self.input = torch.cat([self.input[:, F.HOP :], block], 1)
        spectrum = torch.fft.rfft(self.input * self.analysis)
        if back is None:
            gains, self.state = self.net.step(F.power_of(spectrum, self.analysis), self.state)
            gains = gains if self.net.inputs == 1 else gains[0]
        else:
            self.expected = torch.cat([self.expected[:, F.HOP :], back], 1)
            wrong = torch.fft.rfft(self.expected * self.analysis)
            power, *more = F.looks(
                self.analysis, spectrum, wrong, self.faded if self.net.inputs > 2 else None
            )
            (gains, shares), self.state = self.net.step(power, self.state, *more)
            spectrum = spectrum - shares * wrong
        last = torch.fft.irfft(spectrum * gains, F.N_FFT)[:, -2 * F.HOP :] * self.synthesis
        out = self.tail + last[:, : F.HOP]
        self.tail = last[:, F.HOP :]
        return out


def _nothing(block, back=None):
    return block if back is None else block - back


def _share(seconds):
    """How much of the way to its goal a smoothed value goes in one step."""
    return 1 - math.exp(-F.STEP_S / seconds)


HOLD = 1 - _share(0.02)
OPEN, CLOSE, ATTACK, RELEASE = _share(0.005), _share(0.15), _share(0.01), _share(0.12)


def _toward(now, goal, up, down):
    return now + torch.where(goal > now, up, down) * (goal - now)


class Channel:
    """Gate (15 dB below the voice, 12 dB deep) and compressor (3:1 above the voice)."""

    def __init__(self, voice_db):
        self.off = torch.isnan(voice_db)
        self.voice = 10 ** (torch.nan_to_num(voice_db) / 20)
        self.envelope = torch.zeros_like(voice_db)
        self.gate = torch.full_like(voice_db, 0.25)
        self.squeeze = torch.ones_like(voice_db)

    def __call__(self, block):
        self.envelope = torch.maximum(block.abs().amax(1), self.envelope * HOLD)
        level = self.envelope * 0.5 / self.voice
        self.gate = _toward(self.gate, torch.where(level > 0.18, 1.0, 0.25), OPEN, CLOSE)
        goal = torch.where(level > 1, level.clamp(min=1e-6) ** (-2 / 3), 1.0)
        self.squeeze = _toward(self.squeeze, goal, RELEASE, ATTACK)
        gain = torch.where(self.off, 1.0, self.gate * self.squeeze)
        return block * gain[:, None]


@torch.no_grad()
def run(source, setting, net=None, stays=None, guided=False, halls=None, music=None, loud=None, tables=None):
    """The microphone, (batch, samples), with `net` or nothing in the channel, the return a canceller expected in it,
    and with `tables`, one of `fading` for each hall, the level that had to come back in every `fading.BLOCK` steps, by
    band (dB). The canceller is there with `stays`, one value for each loop; `guided` lets it learn only from what the
    network took away. With `halls` it begins with what is learned there and leaves there what it has learned. `music`,
    as long as the source, is what the PA plays beside it, `loud` times in each loop."""
    batch, samples = source.shape
    hop, device = F.HOP, source.device
    steps = samples // hop
    assert int(setting.delay.min()) >= hop, "a loop shorter than one step"

    taps = setting.rooms.shape[-1]
    parts = -(-taps // hop)
    irs = torch.nn.functional.pad(setting.rooms, (0, parts * hop - taps)).reshape(batch, 2, parts, hop)
    irs = torch.fft.rfft(irs, 2 * hop).flip(2)
    here, way = irs[:, 0], (irs[:, 1] - irs[:, 0]) * setting.walk[:, None, None]
    hand = Hand(setting.hand) if setting.hand is not None else None
    if hand is not None:
        assert int(setting.delay.min()) >= hop + WAITS, "no time for the hand"
        comes = torch.nn.functional.one_hot(direction(parts, device), len(CORNERS)).flip(0).to(irs.dtype)
    walking = bool(setting.walk.any())

    past = torch.zeros(batch, 2 * parts, hop + 1, dtype=torch.complex64, device=device)
    longest = int(setting.delay.max())
    speaker = torch.zeros(batch, longest + samples, device=device)
    rows = torch.arange(batch, device=device)[:, None]
    reach = torch.arange(-hop, hop, device=device)[None] + longest - setting.delay[:, None]
    if hand is not None:
        reach = reach + WAITS
    process = inner = Streaming(net, batch, device) if net is not None else _nothing
    feed = setting.feed
    told = (feed > 0, setting.after) if feed is not None else ()
    canceller = Canceller(process, stays, guided, setting.shift, *told) if stays is not None else None
    if halls is not None and halls.learned is not None:
        canceller.go_on(halls.learned)
    process = canceller or process
    channel = Channel(setting.channel_db)
    ramp = torch.linspace(0, 1, steps, device=device)[:, None]
    whole = setting.gain_db[:, 0] + ramp * (setting.gain_db[:, 1] - setting.gain_db[:, 0])
    gains, heard_of_it = 10 ** ((whole - setting.reach_db()) / 20), 10 ** (setting.reach_db() / 20)[:, None]
    mic = torch.zeros(batch, steps * hop, device=device)
    expected = torch.zeros_like(mic)
    pa = torch.zeros(batch, hop, device=device)
    fading = levels = None
    if tables is not None:
        fading = Fading(tables * heard_of_it[..., None] ** 2)
        levels = torch.zeros(batch, blocks(mic.shape[1]), F.BANDS, device=device)
        played = torch.zeros_like(pa)
        own = torch.full((batch, 1), True, device=device) if feed is None else feed[:, None] <= 0

    for k in range(steps):
        at = k * hop
        where = reach + at
        heard = speaker[rows, where.clamp(min=0)] * (where >= 0)
        slot = k % parts
        past[:, slot] = past[:, slot + parts] = torch.fft.rfft(heard)
        filters = here + way * (k / steps) if walking else here
        back = past[:, slot + 1 : slot + 1 + parts] * filters
        if hand is None:
            back = torch.fft.irfft(back.sum(1), 2 * hop)[:, hop:]
        else:
            back = torch.einsum("bpf,pd->bdf", back, comes)
            back = hand(torch.fft.irfft(back, 2 * hop)[..., hop:], k)
        back = back * heard_of_it
        block = (source[:, at : at + hop] + back).clamp(-1, 1)
        if canceller is not None and feed is not None:
            canceller.hear_pa(pa)
        if fading is not None:
            faded = fading(played)
            if k % BLOCK == 0:
                levels[:, k // BLOCK] = faded
            if net is not None:
                inner.faded = faded
        through = process(block)
        out = channel(through) * gains[k, :, None]
        if music is not None:
            out = out + music[:, at : at + hop] * loud[:, None]
        mic[:, at : at + hop] = block
        if canceller is not None:
            expected[:, at : at + hop] = canceller.back
        speaker[:, longest + at : longest + at + hop] = torch.tanh(out)
        pa = out * feed[:, None] if feed is not None else out
        if fading is not None:
            # Whoever does not hear the PA knows only its own output, and how loud that is there.
            played = torch.where(own, through * gains[k, :, None], out)
    if halls is not None:
        halls.learned = [x.cpu() for x in canceller.learned()]
    return mic, expected, levels
