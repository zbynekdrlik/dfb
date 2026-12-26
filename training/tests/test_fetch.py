from dfbtrain import fetch


def test_only_licences_for_any_use_pass():
    assert fetch.free("cc-by-4.0") and fetch.free("cc-by-3.0")
    for licence in ("cc-by-nc-4.0", "cc-by-nc-sa-4.0", "cc-by-nd-4.0", "other-nc", "gpl-3.0"):
        assert not fetch.free(licence)


def test_at_most_eight_studio_takes_of_one_singer():
    rows = [{"file name": f"{k}.wav", "artist": "A", "recording setting": "IACAS studio"} for k in range(12)]
    rows.append({"file name": "b.wav", "artist": "B", "recording setting": "Sony PCM-D50"})
    rows.append({"file name": "c.wav", "artist": "", "recording setting": "IACAS studio"})
    assert list(fetch.chosen_takes(rows)) == [f"{k}.wav" for k in range(8)]
