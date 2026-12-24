"""Runs a training, lets it rest while the graphics card is warm, and stops it when the card gets hot or
does not answer, or when somebody needs the computer: a file `<name>.stop` beside the log is enough. The
training goes on from its last checkpoint when it is started again. A rest changes nothing in the
training, it only takes longer. For Linux.

    python -m dfbtrain.watch <name> <what dfbtrain.train takes>
"""

import signal
import subprocess
import sys
import time

from dfbtrain.train import ASKED, HOME

#: Degrees at which the training stops, at which it rests, and at which it goes on after a rest.
HOT, WARM, COOL = 82, 78, 70
#: Seconds between two looks, and seconds a training that is asked to end has for saving its state. A card
#: under full load gains almost half a degree in a second.
PAUSE, GRACE = 2, 60
DONE, SILENT, TOO_HOT = 0, 3, 4
QUERY = "temperature.gpu,power.draw,clocks.gr,utilization.gpu,memory.used"


def card():
    """Temperature first, then what else is worth a line in the log. Raises when the card is silent."""
    run = subprocess.run(
        ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    values = run.stdout.strip().splitlines()[0].split(", ")
    return int(values[0]), values[1:]


def watch(command, log, notes, stop, read=card, pause=PAUSE, grace=GRACE):
    """The result of `command`, or why it was stopped."""

    def note(text):
        with open(notes, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")

    def ended(number, _):
        raise SystemExit(128 + number)

    if stop.exists():
        note("not started, somebody needs the computer")
        return ASKED
    # Before anything is started: a silent card must not get work.
    note(f"start, card {read()}")
    # By itself Python would end at once here, and leave the work without anybody who looks at the card.
    signals = signal.SIGTERM, signal.SIGHUP
    before = [signal.signal(s, ended) for s in signals]
    with open(log, "a", encoding="utf-8") as out:
        work = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT)
        why, rests = None, False
        try:
            while why is None and work.poll() is None:
                try:
                    heat, rest = read()
                except (OSError, subprocess.SubprocessError, ValueError, IndexError) as e:
                    why = SILENT, f"the card does not answer: {e}"
                    break
                note(f"{heat} {' '.join(rest)}{' rests' if rests else ''}")
                if heat >= HOT:
                    why = TOO_HOT, f"too hot, {heat} degrees"
                elif stop.exists():
                    why = ASKED, "somebody needs the computer"
                else:
                    if heat >= WARM or heat <= COOL:
                        rests = heat >= WARM
                        work.send_signal(signal.SIGSTOP if rests else signal.SIGCONT)
                    try:
                        work.wait(pause)
                    except subprocess.TimeoutExpired:
                        pass
            if why and why[0] == ASKED:
                work.send_signal(signal.SIGCONT)
                try:
                    work.wait(grace)
                except subprocess.TimeoutExpired:
                    note("did not end by itself")
        except SystemExit:
            note("the watch was ended, and the work with it")
            raise
        finally:
            if work.poll() is None:
                work.kill()
            code = work.wait()
            for s, handler in zip(signals, before):
                signal.signal(s, handler)
    if why is None:
        why = code, f"end, exit {code}"
    note(why[1])
    return why[0]


def main():
    name = sys.argv[1]
    runs = HOME / "runs"
    command = [sys.executable, "-u", "-m", "dfbtrain.train", *sys.argv[1:]]
    sys.exit(watch(command, runs / f"{name}.log", runs / f"{name}.guard", runs / f"{name}.stop"))


if __name__ == "__main__":
    main()
