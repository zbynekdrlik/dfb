import subprocess
import sys
import time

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
