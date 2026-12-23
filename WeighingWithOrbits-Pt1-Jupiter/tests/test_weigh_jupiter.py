"""Tests for weigh_jupiter.py; run with: python -m pytest tests"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import weigh_jupiter as w


@pytest.fixture(scope="module")
def raw():
    data = w.load(0.0, 1.0)
    return data, w.find_moons(*data, 4, 1.0)


def test_data_file_is_complete():
    sighting, day, position = w.load(0.0, 1.0)
    assert len(day) == 159 and len(np.unique(sighting)) == 59
    assert day.min() == pytest.approx(12.703) and day.max() == pytest.approx(61.737)
    assert position.max() == 14.0 and position.min() == -12.0


def test_edge_and_scale_act_on_distance_not_sign():
    plain = w.load(0.0, 1.0)[2]
    moved = w.load(0.5, 0.7)[2]
    assert np.allclose(moved, np.sign(plain) * (np.abs(plain) + 0.5) * 0.7)


def test_kepler_gives_one_sun_for_the_earth():
    assert w.mass_in_suns(w.DAYS_PER_YEAR, 1.0) == pytest.approx(1.0)


def test_modern_moons_give_the_modern_mass():
    for _, period, km in w.MODERN.values():
        ratio = 1.0 / w.mass_in_suns(period, km / w.KM_PER_AU)
        assert ratio == pytest.approx(w.MODERN_SUN_OVER_JUPITER, rel=0.005)


def test_refine_recovers_a_known_moon():
    day = np.linspace(12, 62, 60)
    truth = (7.0, 5.0, 2.0)
    fit, dp, dr, rms = w.refine(day, w.swing(day, *truth), (7.1, 4.0, 2.3))
    assert np.allclose(fit, truth, atol=1e-6) and rms < 1e-6


def test_four_periods_match_modern_values(raw):
    for (moon, *_), (_, period, _) in zip(raw[1][0], w.MODERN.values()):
        assert moon[0] == pytest.approx(period, rel=0.006)


def test_every_dot_belongs_to_one_moon_per_sighting(raw):
    (sighting, _, _), (_, label, _) = raw
    assert (label >= 0).all()
    assert len(set(zip(sighting, label))) == len(label)


def test_edge_correction_makes_the_four_masses_agree_better():
    def spread(edge):
        fits, *_ = w.find_moons(*w.load(edge, 1.0), 4, 1.0)
        m = [w.mass_in_suns(f[0][0], f[0][1]) for f in fits]
        return math.log(max(m) / min(m))
    assert spread(0.5) < 0.5 * spread(0.0)


@pytest.mark.parametrize("bad", [
    ["--try", "0", "11", "17"], ["--try", "16", "-1", "17"], ["--edge", "nan"],
    ["--edge", "-1"], ["--scale", "0"], ["--find", "5"], ["--score"],
    ["--shuffle", "1"], ["--csv", "x.csv"], ["--find", "1", "--weigh"]])
def test_bad_input_is_refused(bad):
    with pytest.raises(SystemExit) as stop:
        w.main(bad)
    assert stop.value.code == 2


def test_weigh_saves_figure_and_csv(tmp_path, capsys):
    w.main(["--weigh", "--edge", "0.5", "--save", str(tmp_path / "k.png"),
            "--csv", str(tmp_path / "k.csv")])
    assert "1/511 of the Sun" in capsys.readouterr().out
    assert (tmp_path / "k.png").stat().st_size > 10_000
    assert len((tmp_path / "k.csv").read_text().splitlines()) == 5
