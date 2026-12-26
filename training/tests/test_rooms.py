import numpy as np

from dfbtrain import rooms


def test_bank_round_trip(tmp_path):
    path = tmp_path / "bank.dfir"
    rooms.make_bank(path, 2, seed=5)
    bank = rooms.read_bank(path)
    assert bank.shape == (2, 2, rooms.TAPS)
    rng = np.random.default_rng(5)
    np.testing.assert_allclose(bank[0], rooms.make_room(rng), atol=1e-6)


def test_a_room_looks_like_a_hall():
    rng = np.random.default_rng(1)
    for _ in range(8):
        a, b = rooms.make_room(rng)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        assert abs(np.abs(np.fft.rfft(a, 1 << 17)).max() - 1) < 1e-6
        # Sound needs time to arrive, and the end of the response is silent.
        assert np.abs(a[:48]).max() < 1e-3
        energy = np.cumsum(a[::-1] ** 2)[::-1]
        assert 10 * np.log10(energy[12_000] / energy[0]) < -8
        # The other place hears another room, not a copy.
        assert abs(np.corrcoef(a, b)[0, 1]) < 0.9


def test_another_seed_gives_other_rooms():
    first = rooms.make_room(np.random.default_rng(1))
    assert not np.allclose(first, rooms.make_room(np.random.default_rng(2)))
