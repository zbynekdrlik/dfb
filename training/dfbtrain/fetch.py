"""Downloads the public data: halls and dry singers, every record CC BY 4.0.

Large archives are read by range requests, so only the files that are used are fetched. VCTK and
VocalSet have their own step in `dfbtrain.voices`.
"""

import argparse
import csv
import io
import json
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOME = Path.home() / "data" / "dfb"
HALLS = {
    "church": 14901751,
    "aachen_chapel": 23312556,
    "niels_bohr_auditorium": 14212820,
    "arvedi_auditorium": 20098848,
    "detmold": 4116247,
    "ok5_25_spaces": 18622201,
}
SINGERS = {"lmssd": 20287765, "vocadito": 5578807, "jingju": 6536490, "emvd": 17813678}
#: Jingju takes from these places are clean; at most this many of one singer.
STUDIOS, TAKES = ("IACAS studio", "UPF studio 51.001"), 8


def _open(url, headers=None):
    head = {"User-Agent": "research-script"} | (headers or {})
    return urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=120)


def record(number):
    """The description of a Zenodo record; refuses one whose licence is not free for any use."""
    with _open(f"https://zenodo.org/api/records/{number}") as r:
        data = json.load(r)
    licence = data["metadata"]["license"]["id"]
    if not free(licence):
        raise ValueError(f"record {number} has the licence {licence}")
    return data


def free(licence):
    return licence.startswith("cc-by-") and "nc" not in licence and "nd" not in licence


class Remote(io.RawIOBase):
    """A file on a web server that can be read from any place."""

    def __init__(self, url, chunk=8 << 20):
        self.url, self.at, self.chunk, self.kept = url, 0, chunk, {}
        with _open(url, {"Range": "bytes=0-0"}) as r:
            if r.status != 206:
                raise OSError(f"{url} does not serve parts")
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = {0: 0, 1: self.at, 2: self.size}[whence] + offset
        return self.at

    def _chunk(self, k):
        if k not in self.kept:
            if len(self.kept) > 4:
                self.kept.pop(next(iter(self.kept)))
            first = k * self.chunk
            last = min(first + self.chunk, self.size) - 1
            with _open(self.url, {"Range": f"bytes={first}-{last}"}) as r:
                self.kept[k] = r.read()
        return self.kept[k]

    def readinto(self, buffer):
        k, offset = divmod(self.at, self.chunk)
        if self.at >= self.size:
            return 0
        data = self._chunk(k)[offset : offset + len(buffer)]
        buffer[: len(data)] = data
        self.at += len(data)
        return len(data)


def _link(number, name):
    return f"https://zenodo.org/api/records/{number}/files/{name}/content"


def whole(number, name, folder):
    """One complete file of a record."""
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        half = path.with_name(name + ".part")
        with _open(_link(number, name)) as r, half.open("wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        half.rename(path)
    return path


def pick(number, archive, folder, wanted):
    """The files of a remote archive for which `wanted(name)` is true."""
    folder.mkdir(parents=True, exist_ok=True)

    def names():
        with zipfile.ZipFile(io.BufferedReader(Remote(_link(number, archive)))) as z:
            return sorted(n for n in z.namelist() if "__MACOSX" not in n and wanted(n))

    def work(part):
        with zipfile.ZipFile(io.BufferedReader(Remote(_link(number, archive)))) as z:
            for name in part:
                path = folder / name.replace("/", "__")
                if not path.exists():
                    half = path.with_name(path.name + ".part")
                    with z.open(name) as r, half.open("wb") as f:
                        shutil.copyfileobj(r, f, 1 << 20)
                    half.rename(path)

    every = names()
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(work, [every[k::3] for k in range(3)]))


def halls(raw):
    jobs = []
    for name, number in HALLS.items():
        jobs += [(number, f["key"], raw / name) for f in record(number)["files"]]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda j: whole(*j), jobs))


def chosen_takes(rows):
    """{file: singer} of the Jingju takes that are used."""
    chosen, count = {}, {}
    for r in rows:
        singer = r["artist"]
        if singer and r["recording setting"] in STUDIOS and count.get(singer, 0) < TAKES:
            count[singer] = count.get(singer, 0) + 1
            chosen[r["file name"]] = singer
    return chosen


def singers(raw):
    for number in SINGERS.values():
        record(number)
    whole(SINGERS["vocadito"], "vocadito.zip", raw / "vocadito")
    pick(SINGERS["lmssd"], "lm-ssd_v1.zip", raw / "lmssd", lambda n: "_CM_C0_" in n)
    archive = whole(SINGERS["emvd"], "audio.tar.xz", raw / "emvd")
    shutil.unpack_archive(archive, raw / "emvd", filter="data")
    table = whole(SINGERS["jingju"], "JaCRC-recordings-info.csv", raw / "jingju")
    takes = chosen_takes(csv.DictReader(table.open(encoding="utf-8-sig"), delimiter=";"))
    (raw / "jingju" / "chosen.json").write_text(json.dumps(takes, ensure_ascii=False))
    pick(
        SINGERS["jingju"],
        "JaCRC-recordings.zip",
        raw / "jingju",
        lambda n: n.split("/")[-1] in takes and "accompaniment" not in n,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=["halls", "singers"])
    if ap.parse_args().what == "halls":
        halls(HOME / "raw" / "rooms")
    else:
        singers(HOME / "raw" / "singing")
