from dataclasses import replace

import numpy as np
import pytest
import torch

from dfbtrain import fading, hand, loop, mix, rooms, train
from dfbtrain import features as F
from dfbtrain.canceller import OPEN
from dfbtrain.model import VoiceNet


def make_stage(folder):
    """Two players: the guitar holds 300 Hz, the drums hit twice a second."""
    folder.mkdir(parents=True)
    t = np.arange(10 * F.RATE) / F.RATE
    beat = np.random.default_rng(0).standard_normal(len(t)) * np.exp(-20 * (t % 0.5))
    for name, x in (("guitar_00", np.sin(2 * np.pi * 300 * t)), ("drums_drummer1", beat / 5)):
        np.save(folder / f"{name}.npy", (x * 8000).astype(np.int16))
    return folder


@pytest.fixture(scope="module")
def material(tmp_path_factory):
    folder = tmp_path_factory.mktemp("material")
    rng = np.random.default_rng(0)
    for name in ("vctk_p1", "vocalset_male1"):
        np.save(folder / f"{name}.npy", (rng.standard_normal(6 * F.RATE) * 1000).astype(np.int16))
    rooms.make_bank(folder / "bank.dfir", 3, seed=1)
    return mix.Material(
        folder, folder / "bank.dfir", make_stage(folder / "stage"), torch.device("cpu"), seed=5
    )


def test_everything_that_can_stand_behind_a_voice_does(material, monkeypatch):
    count = dict.fromkeys(mix.BEHIND, 0)
    for name in count:
        make = getattr(material.behind, name)

        def counted(n, name=name, make=make):
            count[name] += n
            return make(n)

        monkeypatch.setattr(material.behind, name, counted)
    x = material.behind.draw(200)
    # Hum and tones take their hiss from the same place.
    assert count["hiss"] >= 50 and all(count[k] >= 5 for k in count)
    assert x.shape == (200, mix.SAMPLES) and x.isfinite().all()
    assert (x.std(1) - 1).abs().max() < 1e-3


def test_recorded_instruments_are_played(material):
    x = material.behind.played(12)
    level = torch.fft.rfft(x * torch.hann_window(mix.SAMPLES)).abs()
    guitar = level.argmax(1) == round(300 * mix.SAMPLES / F.RATE)
    assert 1 <= guitar.sum() <= 11


def test_much_of_the_music_comes_through_the_hall(material, monkeypatch):
    """Everything behind the voice was heard from close by. In our hall the PA plays music as well, and it
    reaches the microphone through the hall: the network took it for a return and turned it down in the
    pauses, by twice as much as the same music from close by."""

    def click(n):
        x = torch.zeros(n, mix.SAMPLES)
        x[:, F.RATE] = mix.SAMPLES**0.5
        return x

    monkeypatch.setattr(material.behind, "draw", click)
    monkeypatch.setattr(material, "_voice", lambda sung=None: np.zeros(mix.SAMPLES, np.float32))
    b = material.batch(200, (-10.0, 0.0))
    level = b.source.std(1)
    # A click from close by is one sample; through a hall it lasts, and as loud as it was.
    lasts = (b.source.abs() > 1e-3 * b.source.abs().amax(1, keepdim=True)).sum(1) > 1000
    assert 0.3 < lasts.float().mean() < 0.7, lasts.float().mean()
    assert 0.5 < level[lasts].log().mean().exp() / level[~lasts].log().mean().exp() < 2
    # It is the hall of the loop: the same loudspeakers play both.
    k = int(lasts.nonzero()[0])
    hall = b.setting.rooms[k, 0]
    heard = b.source[k, F.RATE : F.RATE + len(hall)]
    assert torch.nn.functional.cosine_similarity(heard, hall, dim=0) > 0.999


@pytest.fixture
def band_only(material, monkeypatch):
    """The voice is over after a quarter of a second, and what stands behind it is one instrument."""
    voice = np.zeros(mix.SAMPLES, np.float32)
    voice[:12_000] = np.random.default_rng(0).standard_normal(12_000)
    monkeypatch.setattr(material, "_voice", lambda sung=None: voice)
    monkeypatch.setattr(material.behind, "own_room", torch.zeros_like)
    monkeypatch.setattr(mix, "OTHERS", 0.0)
    monkeypatch.setattr(mix, "SECOND", 0.0)


def test_music_that_the_canceller_hears_in_the_pa_is_a_return(material, band_only, monkeypatch):
    """It goes to the PA a second time, late. Where nobody tells the canceller of it, it has to stay."""
    monkeypatch.setattr(mix, "STRAIGHT", 0.0)
    monkeypatch.setattr(mix, "THROUGH_HALL", 1.0)
    # A hand carries it to places of the hall where a single note is louder or quieter.
    monkeypatch.setattr(mix, "IN_HAND", 0.0)
    b = material.batch(24, (-14.0, -14.0), fed=0.5)
    fed, plays = b.setting.feed > 0, b.played.std(1) > 0
    assert min((fed & plays).sum(), (~fed & plays).sum()) >= 5
    late = slice(mix.SAMPLES // 2, None)
    stays = b.source[:, late].any(1)
    assert not stays[plays & fed].any() and stays[plays & ~fed].all()
    mic, back, _ = train.heard(b, train.PAIR["both"], VoiceNet(8, 2))
    added = (mic - b.source)[:, late].std(1) / b.played[:, late].std(1)
    assert ((added > 0.7) & (added < 1.4))[plays & fed].all(), added[plays & fed]
    assert (added < 0.4)[plays & ~fed].all(), added[plays & ~fed]
    # And it is expected there. Elsewhere only a held note is, by chance, which the network must not trust.
    alike = torch.nn.functional.cosine_similarity(mic[:, late], back[:, late])
    assert alike[plays & fed].median() > 0.7


def test_what_comes_straight_from_the_stage_as_well_has_to_stay(material, band_only, monkeypatch):
    monkeypatch.setattr(mix, "THROUGH_HALL", 1.0)
    monkeypatch.setattr(mix, "STRAIGHT", 1.0)

    def click(n):
        x = torch.zeros(n, mix.SAMPLES)
        x[:, F.RATE] = mix.SAMPLES**0.5
        return x

    monkeypatch.setattr(material.behind, "draw", click)
    b = material.batch(32, (-30.0, -20.0), fed=1.0)
    behind = b.source[:, F.RATE :].abs()
    level = 20 * torch.log10(behind.amax(1) / b.played.abs().amax(1))
    assert (level > -13).all() and (level < 7).all()
    # Before the PA is heard, and before the way of the canceller begins if that leaves 1.5 m.
    late = behind.argmax(1)
    pa = b.setting.delay + mix.first_sound(b.setting.rooms)
    assert (late > b.setting.after.clamp(max=210) - 1).all() and (late <= b.setting.after).all()
    assert ((pa - b.setting.after) >= 47).all() and ((pa - b.setting.after) <= 481).all()


@pytest.mark.parametrize("faint", [0.0, 1 / 32767])
def test_a_silent_microphone_always_hears_something_that_stays(material, monkeypatch, faint):
    """Beside silence no return is small enough: such loops cost a thousand times as much as all others."""
    monkeypatch.setattr(mix, "STRAIGHT", 0.0)
    monkeypatch.setattr(mix, "THROUGH_HALL", 1.0)
    quiet = np.zeros(mix.SAMPLES, np.float32)
    # The smallest number a recording knows is no voice.
    quiet[1_000] = faint
    monkeypatch.setattr(material, "_voice", lambda sung=None: quiet)
    monkeypatch.setattr(mix, "OTHERS", 0.0)
    b = material.batch(16, (-30.0, -20.0), fed=1.0)
    level = 20 * torch.log10(b.source.std(1) / b.played.std(1))
    assert (level > -14).all(), level


@pytest.mark.parametrize("fed", [(0.0, 1.0), (1.0, 0.0), (1.0, 1.0)])
def test_what_stays_is_right_for_the_loop_that_goes_on(material, monkeypatch, fed):
    """A new example takes over the hall, the feed and the way of a loop before. What was drawn for its own left
    silent microphones with nothing to keep, a thousand times as dear as all others, and sounds of the stage that
    came later than the PA."""
    monkeypatch.setattr(mix, "THROUGH_HALL", 1.0)
    monkeypatch.setattr(mix, "OTHERS", 0.0)
    monkeypatch.setattr(material, "_voice", lambda sung=None: np.zeros(mix.SAMPLES, np.float32))

    def click(n):
        x = torch.zeros(n, mix.SAMPLES)
        x[:, F.RATE] = mix.SAMPLES**0.5
        return x

    monkeypatch.setattr(material.behind, "draw", click)
    before, now = (material.batch(24, (-30.0, -20.0), fed=share) for share in fed)
    before.setting.after[:12] = 100.0
    halls = train.Halls(share=1.0)
    end = before.setting.gain_db[:, 1]
    halls.go_on(before.setting, end, end)
    halls.learned = [torch.zeros(24, 1) for _ in range(3)]
    b = now.moved(halls.go_on(replace(now.setting), end, end))
    assert b.setting.after.equal(before.setting.after)
    level = 20 * torch.log10(b.source.std(1) / b.played.std(1))
    assert (level > -14).all(), level
    if fed[0]:
        late = b.source.abs().argmax(1) - F.RATE
        # Not sooner than 1.5 m away, but a PA that is nearer still comes after it.
        soonest = b.setting.after.clamp(max=210).long()
        assert (late <= b.setting.after).all() and (late >= soonest).all(), late
    else:
        assert (in_its_hall(b) > 0.999).all()


def test_the_pa_also_plays_other_voices_and_more_than_one_instrument(material, monkeypatch):
    drawn = []
    draw = material.behind.draw
    monkeypatch.setattr(material.behind, "draw", lambda n: drawn.append(n) or draw(n))
    voices = []
    voice = material._voice
    monkeypatch.setattr(material, "_voice", lambda sung=None: voices.append(1) or voice(sung))
    x = material._band(draw(200), None)
    assert 25 <= len(voices) <= 60 and 70 <= sum(drawn) <= 130
    level = x.std(1)
    assert ((level - 1).abs() < 1e-3)[level > 0].all() and (level == 0).sum() < 10


def test_a_chord_is_several_notes_that_stand_still(material):
    x = material.behind.chords(8)
    n = F.RATE // 4
    for piece in x[:, :n] * torch.hann_window(n):
        level = torch.fft.rfft(piece).abs()
        peak = (level[1:-1] > level[:-2]) & (level[1:-1] > level[2:]) & (level[1:-1] > level.max() / 10)
        assert peak.sum() >= 3


def test_some_loops_have_more_singing_than_others(material, monkeypatch):
    # Only the sung voice of this material is ever positive.
    monkeypatch.setitem(material.people, "vctk", [np.full(6 * F.RATE, -1000, np.int16)])
    monkeypatch.setitem(material.people, "vocalset", [np.full(6 * F.RATE, 1000, np.int16)])
    monkeypatch.setattr(mix, "STEADY", 0.0)

    def sung(share):
        voices = np.stack([material._voice(share) for _ in range(400)])
        return (voices.mean(1) > 0).sum() / (voices.mean(1) != 0).sum()

    assert abs(sung(None) - 0.18 / 0.68) < 0.08
    assert abs(sung(0.8) - 0.8) < 0.08
    # Where the voice's own past is easily taken for its return, right after switching on.
    more = {name for name, kind in train.PAIR.items() if kind.sung}
    assert more == {"normal", "apart"}


def test_long_note_without_vibrato_is_in_the_material(monkeypatch, material):
    seen = []
    note = mix.steady_note
    monkeypatch.setattr(mix, "steady_note", lambda rng, n: seen.append(1) or note(rng, n))
    for _ in range(400):
        material._voice()
    assert 10 <= len(seen) <= 45

    x = note(np.random.default_rng(1), mix.SAMPLES)
    assert len(x) == mix.SAMPLES
    # Half a second out of the first note: strong harmonics, and the pitch stands still.
    level = np.abs(np.fft.rfft(x[9_600:33_600] * np.hanning(24_000)))
    strong = np.flatnonzero(level > level.max() / 30)
    assert strong.max() > 3 * strong.min()


def test_target_is_everything_the_microphone_hears_without_the_pa(material, monkeypatch):
    """Tones included: only the expected return tells feedback from a note played on the stage."""
    seen = []
    batch = material.batch
    monkeypatch.setattr(material, "batch", lambda *asked: seen.append(batch(*asked)) or seen[-1])
    pool = train.Pool(24)
    train.fill(pool, material, VoiceNet(8, 2), 24, train.ALONE["bare"])
    source, target = seen[0].source, pool.kept[1].float()
    likeness = torch.nn.functional.cosine_similarity(source, target)
    assert (likeness > 0.999).all(), likeness


def test_every_refill_has_all_kinds_in_their_shares(material, monkeypatch):
    """Of one kind at a time, the pool would often lack another, and the network forget it."""
    seen = []
    heard = lambda b, kind, net: seen.append(b) or (b.source, *torch.zeros(2, *b.source.shape))
    monkeypatch.setattr(train, "heard", heard)
    pool = train.Pool(40)
    train.fill(pool, material, None, 40, *train.PAIR.values())
    (b,) = seen
    end = b.setting.gain_db[:, 1]
    count = {
        name: int(((end >= k.gain_db[0]) & (end <= k.gain_db[1])).sum()) for name, k in train.PAIR.items()
    }
    assert count == {"both": 22, "normal": 12, "apart": 6}
    assert pool.filled == 40
    # The place in a batch decides how quickly the canceller of a loop forgets, so no kind has its own.
    both = end > -4
    assert 5 <= both[:20].sum() <= 17


def test_most_loops_go_on_in_the_same_hall(material, monkeypatch):
    """With what their canceller has learned, a new voice, and the microphone where it came to."""
    seen, begins = [], []

    def heard(b, kind, net, halls):
        seen.append(b)
        begins.append(halls.learned)
        # Each loop learns its own number.
        halls.learned = [torch.arange(1.0, 161)[:, None] * k for k in (1, 2, 3)]
        return b.source, *torch.zeros(2, *b.source.shape)

    monkeypatch.setattr(train, "heard", heard)
    monkeypatch.setattr(train, "GOES_ON", 0.75)
    kinds, halls = train.PAIR.values(), train.Halls()
    for _ in range(2):
        train.fill(train.Pool(160), material, None, 160, *kinds, halls=halls)
    (first, second), (nothing, known) = [b.setting for b in seen], begins
    assert nothing is None
    same = first.gain_db[:, 1] == second.gain_db[:, 0]
    assert 100 <= same.sum() <= 140
    assert second.delay[same].equal(first.delay[same])
    assert second.shift[same].equal(first.shift[same])
    walk = first.walk[:, None]
    end = first.rooms[:, 0] + walk * (first.rooms[:, 1] - first.rooms[:, 0])
    assert second.rooms[same, 0].equal(end[same])
    gone = same & (first.walk > 0)
    assert gone.any() and second.rooms[gone, 1].equal(first.rooms[gone, 0])
    number = torch.arange(1.0, 161)[:, None]
    for k, (x, begin) in enumerate(zip(known, (0, OPEN, 0)), 1):
        assert x[same].equal(number[same] * k) and (x[~same] == begin).all()
    # Every loop stays of its kind, and its gain is moved by hand.
    limits = [k.gain_db for k, count in zip(kinds, (88, 48, 24)) for _ in range(count)]
    lowest, highest = torch.tensor(limits)[halls.order].T
    for setting in (first, second):
        end = setting.gain_db[:, 1]
        assert ((lowest <= end) & (end <= highest)).all()
    assert (second.gain_db[same, 1] - second.gain_db[same, 0]).abs().max() <= train.FADER
    assert not seen[0].source.equal(seen[1].source)


def in_its_hall(batch):
    """How alike a click behind the voice sounds to the hall of its loop, one value for each example."""
    halls = batch.setting.rooms[:, 0]
    heard = batch.source[:, F.RATE : F.RATE + halls.shape[1]]
    return torch.nn.functional.cosine_similarity(heard, halls)


@pytest.fixture
def only_clicks(material, monkeypatch):
    """No voice, and behind it one click of the loudspeaker after a second."""

    def click(n):
        x = torch.zeros(n, mix.SAMPLES)
        x[:, F.RATE] = mix.SAMPLES**0.5
        return x

    monkeypatch.setattr(mix, "THROUGH_HALL", 1.0)
    monkeypatch.setattr(material.behind, "draw", click)
    monkeypatch.setattr(material, "_voice", lambda sung=None: np.zeros(mix.SAMPLES, np.float32))
    return material


def test_the_music_comes_through_the_hall_the_loop_goes_on_in(only_clicks, monkeypatch):
    """A loop that goes on gets its old hall back. The music had been put through the new one by then, and
    a training heard music and return through the same known hall only in one loop out of four."""
    seen, halls = [], train.Halls()

    def heard(b, kind, net, halls):
        seen.append(b)
        halls.learned = [torch.zeros(24, 1) for _ in range(3)]
        return b.source, *torch.zeros(2, *b.source.shape)

    monkeypatch.setattr(train, "heard", heard)
    # Where the canceller hears the music, it is not in the source at all.
    kinds = [replace(kind, fed=0.0) for kind in train.PAIR.values()]
    for _ in range(3):
        train.fill(train.Pool(24), only_clicks, None, 24, *kinds, halls=halls)
    for b in seen:
        assert (in_its_hall(b) > 0.999).all(), in_its_hall(b)


def hearing_the_pa():
    """The canceller hears the music of the PA in most loops, as `--fed 0.6` asks for."""
    return [replace(kind, fed=0.6) for kind in train.PAIR.values()]


def test_a_loop_that_goes_on_keeps_the_sound_of_its_pa(only_clicks, monkeypatch):
    """What is learned from the one is no way from the other."""
    seen, halls = [], train.Halls()

    def heard(b, kind, net, halls):
        seen.append(b)
        halls.learned = [torch.zeros(48, 1) for _ in range(3)]
        return b.source, *torch.zeros(2, *b.source.shape)

    monkeypatch.setattr(train, "heard", heard)
    for _ in range(2):
        train.fill(train.Pool(48), only_clicks, None, 48, *hearing_the_pa(), halls=halls)
    first, second = seen
    # Its gain begins where it had ended.
    same = first.setting.gain_db[:, 1] == second.setting.gain_db[:, 0]
    assert 0.5 < same.float().mean() < 0.95
    for name in ("feed", "after"):
        old, new = getattr(first.setting, name), getattr(second.setting, name)
        assert new[same].equal(old[same]), name
    for b in seen:
        fed, plays = b.setting.feed > 0, b.played.any(1)
        assert 0.4 < fed.float().mean() < 0.8
        assert ((in_its_hall(b) > 0.999) == (plays & ~fed)).all()
        assert ((b.loud() > 0) == (plays & fed)).all()


def test_a_loop_that_goes_on_plays_a_band_only_where_the_canceller_hears_it(only_clicks, monkeypatch):
    """Another voice that nobody tells the canceller of has to stay. That was decided by the feed drawn for the
    example, and most loops then went on with the feed they had."""
    seen, halls = [], train.Halls()

    def heard(b, kind, net, halls):
        seen.append(b)
        halls.learned = [torch.zeros(48, 1) for _ in range(3)]
        return b.source, *torch.zeros(2, *b.source.shape)

    monkeypatch.setattr(train, "heard", heard)
    monkeypatch.setattr(only_clicks, "_band", lambda played, sung: played.roll(F.RATE, 1))
    for _ in range(3):
        train.fill(train.Pool(48), only_clicks, None, 48, *hearing_the_pa(), halls=halls)
    for b in seen:
        band = b.played.abs().argmax(1) == 2 * F.RATE
        assert 0.4 < band.float().mean() < 0.8
        assert band.equal(b.setting.feed > 0)


def test_it_is_known_how_loud_the_music_is_in_every_microphone(material, monkeypatch):
    """What a loop has to keep of its voice is decided by what comes back of it, without the music. In a microphone
    that walks through the hall that was wrong by up to 4 dB."""
    monkeypatch.setattr(mix, "THROUGH_HALL", 1.0)
    monkeypatch.setattr(material, "_band", lambda played, sung: played)
    noise = torch.randn(24, mix.SAMPLES, generator=torch.manual_seed(2))
    monkeypatch.setattr(material.behind, "draw", lambda n: noise[:n])
    # Nearly nothing goes round, and what the PA plays is quieter in a far microphone too.
    b = material.batch(24, (-40.0, -16.0), fed=1.0)
    b.setting.walk[:12], b.setting.walk[12:] = 0.0, 1.0
    b.setting.channel_db[:] = float("nan")
    b.source[:] = 0
    monkeypatch.setattr(train, "calm", lambda mic, target, music: music)
    mic, *_ = loop.run(b.source, b.setting, music=b.played, loud=b.loud())
    wrong = 10 * torch.log10(train.kept_by_ear(b, mic) / (mic**2).mean(1))
    assert wrong.abs().max() < 0.7, wrong


def test_the_second_look_of_a_check_is_all_about_the_other_voice(only_clicks, material, monkeypatch):
    """Its gate and compressor stood at the level of the first one, which may be 35 dB off."""
    looks = lambda batch: [b for _, b, halls in train.in_known_halls("both", batch) if learns(halls)]

    def learns(halls):
        halls.learned = [torch.zeros(8, 1) for _ in range(3)]
        return True

    for b in looks(material.batch(8, (-4, 10))):
        assert (in_its_hall(b) > 0.999).all(), in_its_hall(b)
    monkeypatch.undo()
    batch = material.batch(8, (-4, 10))
    batch.setting.channel_db = torch.arange(8.0)
    first, second = looks(batch)
    assert first.setting.channel_db.tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert second.voice.equal(batch.voice.roll(1, 0))
    assert second.setting.channel_db.tolist() == [7, 0, 1, 2, 3, 4, 5, 6]
    assert second.setting.delay.equal(batch.setting.delay)


def test_joined_batches_keep_each_example_together(material):
    a, b = material.batch(2, (-8, 0)), material.batch(3, (2, 8))
    order = torch.tensor([4, 0, 3, 1, 2])
    both = mix.join([a, b], order)
    for row, k in enumerate(order.tolist()):
        whole, at = (a, k) if k < 2 else (b, k - 2)
        assert both.source[row].equal(whole.source[at]) and both.voice[row].equal(whole.voice[at])
        for name, value in vars(both.setting).items():
            assert value[row].allclose(getattr(whole.setting, name)[at], equal_nan=True), name


def test_a_network_that_hears_the_return_learns_what_it_will_meet(material):
    """The canceller runs in every loop, and in some of them nothing comes back."""
    assert all(kind.canceller and kind.net for kind in train.PAIR.values())
    assert sum(kind.share for kind in train.PAIR.values()) == pytest.approx(1)
    b = material.batch(4, train.PAIR["apart"].gain_db)
    mic, *_ = train.heard(b, train.PAIR["apart"], VoiceNet(8, 2))
    added = (mic - b.source).std(1) / b.source.std(1)
    assert (added < 0.1).all(), added


def test_the_training_is_aimed_at_where_the_network_will_work():
    """From today's working gain, 6 dB below the ringing point, to 12 dB more. It once had most loops far
    above that, where everything howls, and none from 2 dB below to 2 dB above the ringing point."""

    def share(low, high):
        """Of all loops, how many end between these gains."""
        within = lambda a, b: max(0.0, min(b, high) - max(a, low)) / (b - a)
        return sum(kind.share * within(*kind.gain_db) for kind in train.PAIR.values())

    assert share(-6, 6) > 0.4
    assert all(share(g, g + 2) > 0.03 for g in range(-6, 6, 2))
    assert share(12, 100) == 0


def test_some_loops_move_the_sound_by_a_few_hertz(material):
    """The shift is off unless a microphone has it switched on, so most loops have none."""
    assert material.batch(2, (-8, 0)).setting.shift.shape == (2,)
    shift = material.shift(1000)
    moved = shift != 0
    assert 0.2 < moved.float().mean() < 0.4
    assert shift[moved].min() >= 1 and shift.max() <= 5


def test_a_voice_often_ends_and_the_loop_goes_on(material):
    """The voices have no long pauses. A howl that is left in the silence after them must be heard too."""
    b = material.batch(64, (-8, 0))
    voiced = b.voice.std(1) > 0
    ended = voiced & (b.voice[:, -F.RATE :] == 0).all(1)
    assert 5 <= ended.sum() <= 28
    assert (b.voice[:, : F.RATE].std(1)[ended] > 0).all()
    # The room and the stage are still there.
    assert (b.source[:, -F.RATE :].std(1)[ended] > 0).all()


def test_some_voices_are_followed_by_a_long_pause(material):
    """Quiet notes that go on for seconds after the last word are no howl. A network that never met more than 2.8 s
    of that took them away, the longer the more."""
    left = material.until(4000)
    pause = (left == 0).sum(1) / F.RATE
    assert 0.05 < (pause > 3).float().mean() < 0.2
    assert (left[:, : F.RATE // 10] > 0).all(), "some begin without a voice"


def test_levels_and_distances_of_the_material(material):
    b = material.batch(48, (-8, 8))
    assert b.source.shape == (48, mix.SAMPLES)
    voiced = b.voice.std(1) > 0
    rest = b.source - b.voice
    # The level of a voice is the one it has while it is there; some end early.
    loud = b.voice.std(1) / (b.voice != 0).float().mean(1).clamp(min=1e-3).sqrt()
    distance = 20 * torch.log10(loud / rest.std(1))[voiced]
    assert (distance > 2).all() and (distance < 45).all()
    assert (b.setting.delay >= F.HOP).all() and (b.setting.gain_db.amax(1) <= 8).all()
    level = 20 * torch.log10(loud[voiced])
    assert (level > -56).all() and (level < -19).all()


def test_lost_voice_costs_more_than_left_noise():
    window = torch.tensor(F.windows()[0], dtype=torch.float32)
    x = torch.randn(1, 48_000) * 0.1

    class Fixed(torch.nn.Module):
        def __init__(self, gain):
            super().__init__()
            self.gain = gain

        def forward(self, power):
            return torch.full_like(power, self.gain)

    # Of the part that asks for the right level. Sound as loud as the voice beside it costs more by ear.
    down = train.loss_of(Fixed(0.5), x, x, window, beside=0)
    up = train.loss_of(Fixed(1.0), x, x * 0.5, window, beside=0)
    assert train.loss_of(Fixed(1.0), x, x, window) < 1e-8
    assert down > 1.2 * up


class Open(torch.nn.Module):
    """Lets everything through."""

    def forward(self, power):
        return torch.ones_like(power)


def test_a_whistle_with_every_word_costs_more_than_a_hiss_nobody_hears():
    """The target counted every quiet frequency like a loud one: hiss 50 dB below the voice cost four
    times as much as a tone 12 dB below it, which the owner heard with every word."""
    window = torch.tensor(F.windows()[0], dtype=torch.float32)
    t = torch.arange(96_000) / F.RATE
    word = ((t % 0.6) < 0.4).float()
    turn = 2 * torch.pi * torch.cumsum(140 * (1 + 0.05 * torch.sin(3 * t)), 0) / F.RATE
    voice = (word * sum(torch.sin(h * turn) / h for h in range(1, 40)) * 0.05)[None]
    tone = (word * torch.sin(2 * torch.pi * 2900 * t))[None]
    hiss = torch.randn(voice.shape, generator=torch.Generator().manual_seed(0))

    def cost(x, db):
        left = x * voice.std() * 10 ** (db / 20) / x.std()
        return train.loss_of(Open(), voice + left, voice, window)

    assert cost(tone, -12) > 2 * cost(hiss, -50)
    # And it is no reason to take voice away instead.
    assert cost(tone, -12) > cost(tone, -24) > cost(tone, -36)


def test_a_weak_return_is_no_reason_to_turn_the_voice_down():
    """A return makes some moments of the voice louder and others quieter. Counting only what is too much
    asks for less voice, and a network that learned from it took 1.5 dB from singers without any loop."""
    window = torch.tensor(F.windows()[0], dtype=torch.float32)
    random = torch.Generator().manual_seed(0)
    t = torch.arange(96_000) / F.RATE
    word = ((t % 0.6) < 0.4).float()
    turn = 2 * torch.pi * torch.cumsum(140 * (1 + 0.05 * torch.sin(3 * t)), 0) / F.RATE
    voice = (word * sum(torch.sin(h * turn) / h for h in range(1, 40)) * 0.05)[None]
    hall = torch.randn(9_600, generator=random) * torch.exp(-torch.arange(9_600) / 3_000)
    hall[:1_500] = 0
    back = torch.fft.irfft(torch.fft.rfft(voice, 1 << 17) * torch.fft.rfft(hall, 1 << 17))[:, :96_000]
    mic = voice + back * voice.std() * 10 ** (-15 / 20) / back.std()

    class Even(torch.nn.Module):
        def __init__(self, db):
            super().__init__()
            self.gain = 10 ** (db / 20)

        def forward(self, power):
            return torch.full_like(power, self.gain)

    cost = {db: train.loss_of(Even(db), mic, voice, window, 3.0).item() for db in (-3, -2, -1.5, -1, -0.5, 0)}
    assert min(cost, key=cost.get) >= -0.5, cost


def test_what_the_return_took_of_the_voice_is_no_fault_of_the_network():
    """No gain brings it back. Counted against the network it was half of all the cost in singing, and
    whoever turned nothing down was right."""
    window = torch.tensor(F.windows()[0], dtype=torch.float32)
    t = torch.arange(48_000) / F.RATE
    voice = 0.05 * sum(torch.sin(2 * torch.pi * 200 * h * t) / h for h in range(1, 20))[None]
    # For 0.1 s out of 0.3 s the return cancels most of it.
    mic = voice * torch.where(t % 0.3 < 0.1, 0.3, 1.0)

    class Even(torch.nn.Module):
        def __init__(self, gain):
            super().__init__()
            self.gain = gain

        def forward(self, power):
            return torch.full_like(power, self.gain)

    def by_ear(gain):
        with_, without = (train.loss_of(Even(gain), mic, voice, window, 3.0, beside=b) for b in (0.02, 0.0))
        return (with_ - without).item()

    # At the edges a look hears both, so a little is left.
    assert by_ear(1.0) < 0.02, by_ear(1.0)
    assert by_ear(0.7) > 0.05, by_ear(0.7)


def test_where_much_comes_back_purity_goes_first_and_elsewhere_the_voice():
    """Asked to keep the voice everywhere, the network left the return in it: 5 dB less clean gain."""
    voice = torch.randn(4, 24_000, generator=torch.Generator().manual_seed(0))
    back = voice.roll(3_000, 1) * 10 ** (torch.tensor([-60.0, -30.0, -25.0, -19.0]) / 20)[:, None]
    keeps = train.calm(voice + back, voice)
    assert keeps.tolist() == pytest.approx([1, 1, 0.5, 0], abs=0.02)
    # What the PA plays besides does not grow with every word.
    music = torch.randn(4, 24_000, generator=torch.Generator().manual_seed(1)) * 0.3
    besides = train.calm(voice + back + music, voice, (music**2).mean(1))
    assert besides.tolist() == pytest.approx([1, 1, 0.5, 0], abs=0.15)

    window = torch.tensor(F.windows()[0], dtype=torch.float32)

    class Half(torch.nn.Module):
        def forward(self, power):
            return torch.full_like(power, 0.5)

    def by_ear(keeps):
        cost = lambda beside: train.loss_of(Half(), voice, voice, window, 3.0, None, beside, keeps)
        return (cost(0.02) - cost(0.0)).item()

    assert by_ear(torch.zeros(4)) == pytest.approx(0, abs=1e-6)
    assert by_ear(torch.ones(4)) == by_ear(None) > by_ear(torch.full((4,), 0.3)) > 0.01


def test_the_loss_needs_little_memory_and_is_the_mean_of_its_examples():
    """The card of the training has no room for all of its intermediate results at once: runs ended for it."""
    window = torch.tensor(F.windows()[0], dtype=torch.float32)
    mic, voice, back = torch.randn(3, 10, 12_000, generator=torch.Generator().manual_seed(0)) * 0.05

    class Fixed(torch.nn.Module):
        """The same share and gain for all."""

        def __init__(self):
            super().__init__()
            self.both = torch.nn.Parameter(torch.tensor([0.8, 0.3]))

        def forward(self, power, wrong):
            return self.both[0].expand_as(power), self.both[1].expand_as(power)

    def of(rows, seen=None):
        net, count = Fixed(), lambda x: seen.append(x) or x if seen is not None else x
        with torch.autograd.graph.saved_tensors_hooks(count, lambda x: x):
            loss = train.loss_of(net, mic[rows], voice[rows], window, 3.0, back[rows])
        loss.backward()
        return loss.item(), net.both.grad

    seen = []
    whole, slope = of(slice(None), seen)
    bytes_kept = sum({x.untyped_storage().data_ptr(): x.untyped_storage().nbytes() for x in seen}.values())
    one = 4 * F.spectra(mic, window).numel()
    assert bytes_kept < 3 * one, f"{bytes_kept / one:.1f} spectra are kept"
    single = [of(slice(k, k + 1)) for k in range(10)]
    assert whole == pytest.approx(sum(x for x, _ in single) / 10, rel=1e-4)
    assert slope.allclose(sum(g for _, g in single) / 10, rtol=1e-3)


def test_pool_keeps_quiet_voices_precise():
    pool = train.Pool(4)
    x = torch.randn(3, mix.SAMPLES) * 1e-4
    pool.add(x, x * 0.5, x * 2)
    mic, target, back, _ = pool.draw(2, torch.device("cpu"))
    assert pool.filled == 3
    assert (back.std(1) / mic.std(1) - 2).abs().max() < 1e-3
    ratio = mic.std(1) / target.std(1)
    assert (ratio - 2).abs().max() < 1e-3


def test_pool_keeps_a_quiet_stage_beside_a_loud_howl():
    """The stage may be 90 dB below a howl at full scale; rounded away it would teach silence."""
    pool = train.Pool(2)
    howl, stage = torch.randn(2, 2, mix.SAMPLES)
    howl, stage = howl / howl.abs().amax(1, keepdim=True), stage * 3e-5
    pool.add(howl, stage, howl)
    mic, target, *_ = pool.draw(1, torch.device("cpu"))
    kept = (target / mic.abs().max())[0]
    likeness = torch.nn.functional.cosine_similarity(kept[None], stage)
    assert likeness.max() > 0.9999
    assert (kept.std() / stage.std() - 1).abs() < 0.05


def test_a_few_steps_make_the_network_better(material):
    torch.manual_seed(0)
    window = torch.tensor(F.windows()[0], dtype=torch.float32)
    b = material.batch(4, (-8, 0))
    mic = loop.run(b.source[:, :48_000], b.setting)[0][:, 24_000:]
    net = VoiceNet(16)
    optimiser = torch.optim.AdamW(net.parameters(), 1e-2)
    values = []
    for _ in range(20):
        loss = train.loss_of(net, mic, b.source[:, 24_000:48_000], window)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        values.append(loss.item())
    assert values[-1] < 0.8 * values[0]


def test_the_rate_goes_up_and_then_down():
    share = [train.share_of_rate(k / 100) for k in range(101)]
    assert share[0] == pytest.approx(0.04) and share[100] == pytest.approx(0, abs=1e-9)
    assert max(share) == pytest.approx(share[5]) == 1
    assert share[5:] == sorted(share[5:], reverse=True)


def test_pool_keeps_the_level_that_must_come_back_for_a_network_that_hears_it():
    """It is as far from the microphone at every level the example is played at."""
    pool = train.Pool(1, faded=True)
    x = torch.randn(3, 1, mix.SAMPLES) * torch.tensor([1, 0.5, 0.2])[:, None, None] * 1e-3
    faded = -70 + 10 * torch.randn(1, fading.blocks(mix.SAMPLES), F.BANDS)
    pool.add(*x, faded=faded)
    for _ in range(10):
        mic, _, _, level, _ = pool.draw(1, torch.device("cpu"))
        louder = 20 * torch.log10(mic.std() / x[0].std())
        assert (level - faded - louder).abs().max() < 0.1


def test_a_network_learns_from_the_fit_whether_the_return_is_there():
    """The same loudness of microphone and prediction every time: only the fit tells one from the other."""
    window = torch.tensor(F.windows()[0], dtype=torch.float32)
    one, other = torch.randn(2, 8, 12_000, generator=torch.Generator().manual_seed(0)) * 0.05
    there = torch.arange(8) % 2 == 0
    # Nothing but the return in half of them, nothing but a voice in the others.
    voice = torch.where(there[:, None], 0.03 * other, one)
    back = torch.where(there[:, None], one, other)
    apart = {}
    for inputs in (2, 4):
        torch.manual_seed(0)
        net, faded = VoiceNet(16, inputs), torch.full((8, 47, F.BANDS), -40.0) if inputs == 4 else None
        optimiser = torch.optim.AdamW(net.parameters(), 1e-2)
        for _ in range(60):
            loss = train.loss_of(net, one, voice, window, back=back, faded=faded)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        with torch.no_grad():
            mic, wrong = F.spectra(one, window), F.spectra(back, window)
            level = None if faded is None else train.each_step(faded, mic)
            shares = net(*F.looks(window, mic, wrong, level))[1][:, 100:]
        apart[inputs] = (shares[there].mean() - shares[~there].mean()).item()
    # Whoever hears only the loudness cannot know, and treats both alike.
    assert abs(apart[2]) < 0.1 and apart[4] > 0.6


def test_a_network_learns_which_prediction_to_trust():
    """Half of the predictions are the return that is there, the others are far too loud to be it."""
    torch.manual_seed(0)
    window = torch.tensor(F.windows()[0], dtype=torch.float32)
    voice, wrong, other = torch.randn(3, 8, 24_000) * 0.05
    good = (torch.arange(8) % 2 == 0)[:, None]
    mic = voice + torch.where(good, wrong, 0.0)
    back = torch.where(good, wrong, other * 3)
    net = VoiceNet(16, 2)
    optimiser = torch.optim.AdamW(net.parameters(), 1e-2)
    for _ in range(60):
        loss = train.loss_of(net, mic, voice, window, back=back)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    with torch.no_grad():
        shares = net(*(F.power_of(F.spectra(x, window), window) for x in (mic, back)))[1][:, 100:]
    trusted, rest = shares[good[:, 0]].mean(), shares[~good[:, 0]].mean()
    assert trusted > 0.7 and trusted > rest + 0.3


@pytest.fixture
def small(tmp_path, monkeypatch):
    """The arguments of a training small enough for a test, with its own voices and rooms."""
    rng = np.random.default_rng(0)
    for part in ("train", "valid"):
        (tmp_path / "voices" / part).mkdir(parents=True)
        for name in ("vctk_p1", "vocalset_male1"):
            x = (rng.standard_normal(6 * F.RATE) * 1000).astype(np.int16)
            np.save(tmp_path / "voices" / part / f"{name}.npy", x)
        rooms.make_bank(tmp_path / "rooms" / f"{part}.dfir", 2, seed=1)
        make_stage(tmp_path / "stage" / part)
    monkeypatch.setattr(train, "HOME", tmp_path)
    for module in (mix, train):
        monkeypatch.setattr(module, "SAMPLES", 24_000)
    command = ["run", "--device", "cpu", "--hidden", "8", "--batch", "2", "--loops", "4", "--pool", "8"]
    return [*command, "--inside", "0", "--rooms", "", "--judged", "1"]


@pytest.mark.parametrize("kind", ["--alone", "--return"])
def test_an_interrupted_run_goes_on(tmp_path, small, capsys, kind):
    command = [*small, "--every", "2", kind]
    train.main([*command, "--steps", "2"])
    first = (tmp_path / "runs" / "run" / "last.dfnn").read_bytes()
    train.main([*command, "--steps", "4"])
    said = capsys.readouterr().out
    assert "goes on after step 2" in said and '"step": 4' in said
    # With a canceller every check is made twice, the second time in halls that it knows.
    assert ('"both known": ' in said) == (kind == "--return")
    assert ('"clean spoken": ' in said and '"clean sung": ' in said) == (kind == "--return")
    last = (tmp_path / "runs" / "run" / "last.dfnn").read_bytes()
    assert len(last) > 1000 and last != first


def test_a_run_that_is_killed_loses_little(small, monkeypatch, capsys):
    """Long before the next checks, whoever needs the memory ends it without a word."""
    monkeypatch.setattr(train, "SAVED", 2)
    draw, drawn = train.Pool.draw, []

    def killed(*args):
        drawn.append(1)
        # Eight for the statistics of the input, then one for each step.
        if len(drawn) == 8 + 4:
            raise KeyboardInterrupt
        return draw(*args)

    command = [*small, "--alone", "--every", "1000"]
    monkeypatch.setattr(train.Pool, "draw", killed)
    with pytest.raises(KeyboardInterrupt):
        train.main([*command, "--steps", "1000"])
    monkeypatch.setattr(train.Pool, "draw", draw)
    train.main([*command, "--steps", "3"])
    assert "goes on after step 2" in capsys.readouterr().out


def test_a_run_whose_time_is_over_keeps_every_step(small, capsys):
    """Far from the next checkpoint, so that only the end itself can have saved the step."""
    command = [*small, "--alone", "--every", "1000", "--steps", "1000"]
    with pytest.raises(SystemExit) as end:
        train.main([*command, "--minutes", "0"])
    assert end.value.code == train.ASKED
    assert "stopped after step 1" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        train.main([*command, "--minutes", "0"])
    said = capsys.readouterr().out
    assert "goes on after step 1" in said and "stopped after step 2" in said


def test_a_run_ends_by_itself_when_asked_by_the_file(tmp_path, small, capsys):
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "run.stop").touch()
    with pytest.raises(SystemExit) as end:
        train.main([*small, "--alone", "--steps", "1000"])
    assert end.value.code == train.ASKED
    assert "stopped after step 1" in capsys.readouterr().out
    assert (tmp_path / "runs" / "run" / "checkpoint.pt").exists()


def test_most_who_hold_a_microphone_walk_with_it(material):
    away = torch.cat([material.hand(64) for _ in range(8)]) / hand.CENTIMETRE
    size = away.square().mean((1, 2)).sqrt()
    # Nobody walks by less than 5 cm, and by chance somebody stays longer on one side.
    walking, still = (size > 5).float().mean(), (size == 0).float().mean()
    assert 0.4 < walking < 0.65 and 0.08 < still < 0.25
    assert size.max() < 120


def test_nothing_hangs_on_how_far_the_hand_moves(material):
    """Two generators with one seed throw the same dice, and the first batch is the one of every check."""
    fresh = [
        torch.Generator().manual_seed(g.initial_seed()) for g in (material.sways, material.behind.random)
    ]
    held, others = (torch.rand(64, generator=g) for g in fresh)
    assert abs(np.corrcoef(held, others)[0, 1]) < 0.4
