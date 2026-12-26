import itertools
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from dfbtrain import watch

LONG = [sys.executable, "-c", "import time; print('works', flush=True); time.sleep(60)"]


def run(folder, command, read):
    files = [folder / name for name in ("a.log", "a.guard", "a.stop")]
    start = time.monotonic()
    code = watch.watch(command, *files, read=read, pause=0.2, grace=1)
    assert time.monotonic() - start < 30, "the work was not stopped"
    return code, files[1].read_text()


def cool():
    return 60, ["80"]


def after(count, then):
    """A card that is cool for `count` looks."""
    looks = iter([cool] * count)
    return lambda: next(looks, then)()


def silent():
    raise subprocess.TimeoutExpired("nvidia-smi", 20)


def test_the_result_of_the_work_is_passed_on(tmp_path):
    assert run(tmp_path, [sys.executable, "-c", "pass"], cool)[0] == watch.DONE
    assert run(tmp_path, [sys.executable, "-c", "raise SystemExit(7)"], cool)[0] == 7


@pytest.mark.parametrize(
    "then, code, words",
    [(lambda: (90, ["80"]), watch.TOO_HOT, "too hot, 90"), (silent, watch.SILENT, "does not answer")],
)
def test_a_card_in_trouble_stops_the_work(tmp_path, then, code, words):
    got, notes = run(tmp_path, LONG, after(3, then))
    assert got == code
    assert words in notes


def test_warm_card_lets_the_work_rest_until_it_is_cool_again(tmp_path):
    """The rest changes nothing in the training, it only takes longer."""
    marks = tmp_path / "marks"
    code = "import pathlib, sys, time\nf = open(sys.argv[1], 'a', buffering=1)\n"
    code += "while not pathlib.Path(sys.argv[2]).exists(): f.write('x'); f.flush(); time.sleep(0.02)\n"
    code += "f.write('saved')"
    heats, sizes = iter([60, 60, 60, 60, 80, 77, 75, 73, 71, 69, 60, 60, 60]), []

    def read():
        sizes.append(marks.stat().st_size if marks.exists() else 0)
        heat = next(heats, None)
        if heat is None:
            (tmp_path / "a.stop").touch()
        return heat or 80, ["80"]

    files = [tmp_path / name for name in ("a.log", "a.guard", "a.stop")]
    command = [sys.executable, "-c", code, str(marks), str(files[2])]
    assert watch.watch(command, *files, read=read, pause=0.3, grace=20) == watch.ASKED
    grown = [b - a for a, b in itertools.pairwise(sizes)]
    assert grown[2] > 0, "it works while the card is cool"
    assert grown[5:8] == [0, 0, 0], "it rests while the card is warm"
    assert min(grown[10:12]) > 0, "it goes on when the card is cool"
    assert marks.read_text().endswith("saved"), "a resting work still saves its state when asked"


def test_a_file_stops_the_work_and_keeps_it_stopped(tmp_path):
    def asked():
        (tmp_path / "a.stop").touch()
        return cool()

    assert run(tmp_path, LONG, after(3, asked))[0] == watch.ASKED
    before = (tmp_path / "a.log").stat().st_mtime_ns
    code, notes = run(tmp_path, LONG, cool)
    assert (code, "not started" in notes) == (watch.ASKED, True)
    assert (tmp_path / "a.log").stat().st_mtime_ns == before


def test_a_silent_card_gets_no_work(tmp_path):
    with pytest.raises(subprocess.TimeoutExpired):
        run(tmp_path, LONG, silent)
    assert not (tmp_path / "a.log").exists()


def test_work_that_ends_itself_when_asked_is_not_cut_off(tmp_path):
    """A training needs a moment to save its state."""
    code = "import pathlib, sys, time\nwhile not pathlib.Path(sys.argv[1]).exists(): time.sleep(0.05)\n"
    code += "time.sleep(1.5); print('saved', flush=True); raise SystemExit(5)"

    def asked():
        (tmp_path / "a.stop").touch()
        return cool()

    files = [tmp_path / name for name in ("a.log", "a.guard", "a.stop")]
    command = [sys.executable, "-c", code, str(files[2])]
    assert watch.watch(command, *files, read=after(3, asked), pause=0.2, grace=20) == watch.ASKED
    assert "saved" in files[0].read_text()


@pytest.mark.parametrize("heat", [60, 80])
def test_a_watch_that_is_ended_leaves_no_work_behind(tmp_path, heat):
    """Without the watch nobody would look at the card, and a resting work would rest for good."""
    code = f"from dfbtrain import watch\nwatch.watch({LONG!r}, *{[str(tmp_path / n) for n in 'ab']!r}, "
    code += f"__import__('pathlib').Path({str(tmp_path / 'c')!r}), read=lambda: ({heat}, ['80']), pause=0.2)"
    guard = subprocess.Popen([sys.executable, "-c", code])
    children = Path(f"/proc/{guard.pid}/task/{guard.pid}/children")
    until = time.monotonic() + 60
    while not (work := children.read_text().split()) and time.monotonic() < until:
        time.sleep(0.05)
    time.sleep(1)
    guard.terminate()
    guard.wait(20)
    state = Path(f"/proc/{work[0]}")
    left = state.exists() and "sleep(60)" in (state / "cmdline").read_text()
    if left:
        os.kill(int(work[0]), signal.SIGKILL)
    assert not left
