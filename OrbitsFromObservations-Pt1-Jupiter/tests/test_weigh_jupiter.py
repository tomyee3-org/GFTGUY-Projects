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


def test_distances_that_differ_from_the_1880_text():
    # The 1610 Latin gives 8' (24 January) and 30" (13 February), where the
    # 1880 English text misprints 2' and 3".
    sighting, _, position = w.load(0.0, 1.0)
    assert sorted(position[sighting == 15]) == [-11.0, -3.0]
    assert sorted(position[sighting == 38]) == [-6.0, -2.0, 3.5, 4.0]
    # The Latin also gives 5' (26 January) where the 1880 text has 3'.
    assert sorted(position[sighting == 17]) == pytest.approx(
        [-34 / 3, -16 / 3, 5.0], abs=0.001)
    # On 2 March the second moon was 30" nearer to Jupiter than the first.
    assert sorted(position[sighting == 58]) == [-7.0, -6.5, 2.0]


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


@pytest.mark.parametrize("edge", [0.0, 0.2, 0.5, 0.8, 0.95, 1.0, 1.1, 1.25, 1.5])
def test_names_match_the_right_orbits_at_every_edge(edge):
    fits, label, _ = w.find_moons(*w.load(edge, 1.0), 4)
    reaches = [f[0][1] for f in fits]
    assert reaches == sorted(reaches, reverse=True)
    for (moon, *_), (_, period, _) in zip(fits, w.MODERN.values()):
        assert moon[0] == pytest.approx(period, rel=0.01)
    assert set(label) == {0, 1, 2, 3}


@pytest.mark.parametrize("scale", [0.1, 0.7, 1.3, 7.0])
def test_scale_changes_only_the_sizes(scale):
    data = w.load(0.5, 1.0)
    plain, label, _ = w.find_moons(*data, 4)
    scaled, same, _ = w.find_moons(*data, 4, scale)
    assert np.array_equal(label, same)
    for a, b in zip(plain, scaled):
        assert (b[0][0], b[0][2], b[1]) == (a[0][0], a[0][2], a[1])
        assert b[0][1] == pytest.approx(a[0][1] * scale)
        assert (b[2], b[3]) == pytest.approx((a[2] * scale, a[3] * scale))


def test_equal_matches_do_not_depend_on_rounding_error():
    # Two dots beyond both curves can be shared out in two equally good ways.
    moons = [(10.0, 1.0, 0.0), (10.0, 2.0, 0.0)]
    sighting, day = np.array([0, 0]), np.zeros(2)
    for nudge in (0.0, 1e-13, -1e-13):
        position = np.array([3.0 + nudge, 4.0 - nudge])
        assert list(w.match_all(sighting, day, position, moons)) == [0, 1]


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


def test_cursor_shows_both_coordinates_on_every_plot(raw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (_, day, position), (fits, label, searches) = raw
    moons = [f[0] for f in fits]
    periods = np.array([m[0] for m in moons])
    radii = np.array([m[1] for m in moons])
    figures = [w.draw_log(plt, day, position),
               w.draw_log(plt, day, position, label, moons),
               w.draw_search(plt, searches)]
    for figure in figures:
        for ax in figure.axes:
            assert ax.format_coord(13.0, 50.73).startswith("(x, y) = (13.00, 50.73)")
    assert figures[0].axes[0].format_coord(13.0, 50.73).endswith("Feb 19")
    ax = w.draw_kepler(plt, periods, radii, 1.5, 0.0).axes[0]
    assert ax.format_coord(1.0, 0.5) == (
        "(x, y) = (1.000, 0.500)  10.00\u2032, 3.16 days")
    plt.close("all")


@pytest.mark.parametrize("size", [(6.6, 8.0), (12.0, 5.0), (4.5, 9.0)])
def test_kepler_line_is_drawn_with_a_true_slope(raw, size):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    periods = np.array([f[0][0] for f in raw[1][0]])
    radii = np.array([f[0][1] for f in raw[1][0]])
    slope, intercept = np.polyfit(np.log(radii), np.log(periods), 1)
    figure = w.draw_kepler(plt, periods, radii, slope, intercept)
    figure.set_size_inches(size)
    figure.canvas.draw()
    ax = figure.axes[0]
    for line, expected in zip(ax.lines[:2], (1.5, slope)):
        (x0, y0), (x1, y1) = ax.transData.transform(line.get_xydata())
        assert (y1 - y0) / (x1 - x0) == pytest.approx(expected, rel=1e-6)
    for n in range(4):
        x, y = ax.lines[2 + n].get_xydata()[0]
        assert (10**x, 10**y) == pytest.approx((radii[n], periods[n]))
        assert ax.texts[n].get_text() == (
            f"moon {w.LABELS[n]}\n{periods[n]:.2f} days, {radii[n]:.1f}\u2032")
    plt.close("all")


def test_first_moon_colour_stands_out_from_black():
    from matplotlib.colors import to_rgb
    # Linear RGB as seen with normal vision and with no red, green or blue
    # cones (Machado, Oliveira and Fernandes 2009).
    views = [np.eye(3),
             [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216],
              [-0.003882, -0.048116, 1.051998]],
             [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413],
              [-0.011820, 0.042940, 0.968881]],
             [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602],
              [0.004733, 0.691367, 0.303900]]]

    def brightness(colour, view):
        c = np.array(to_rgb(colour))
        c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        return np.clip(view @ c, 0, 1) @ [0.2126, 0.7152, 0.0722]

    for view in map(np.array, views):
        dot, ink = (brightness(c, view) for c in (w.COLOURS[0], w.INK))
        assert (dot + 0.05) / (ink + 0.05) > 4.0


def test_calendar_date():
    assert [w.calendar_date(d) for d in (12.7, 31.9, 32.0, 59.9, 60.0)] == [
        "Jan 12", "Jan 31", "Feb 1", "Feb 28", "Mar 1"]


@pytest.mark.parametrize("bad", [
    ["--try", "0", "11", "17"], ["--try", "16", "-1", "17"], ["--edge", "nan"],
    ["--edge", "-1"], ["--scale", "0"], ["--find", "5"], ["--score"],
    ["--shuffle", "1"], ["--layout", "labels"], ["--csv", "x.csv"],
    ["--find", "1", "--weigh"], ["--compare"], ["--find", "4", "--compare"],
    ["--edge", "abc"]])
def test_bad_input_is_refused(bad):
    with pytest.raises(SystemExit) as stop:
        w.main(bad)
    assert stop.value.code == 2


def test_weigh_saves_figure_and_csv(tmp_path, capsys):
    w.main(["--weigh", "--edge", "0.5", "--save", str(tmp_path / "k.png"),
            "--csv", str(tmp_path / "k.csv")])
    assert "1/505 of the Sun" in capsys.readouterr().out
    assert (tmp_path / "k.png").stat().st_size > 10_000
    assert len((tmp_path / "k.csv").read_text().splitlines()) == 5


def test_modern_values_appear_only_when_asked_for(tmp_path, capsys):
    save = ["--save", str(tmp_path / "k.png")]
    w.main(["--weigh", "--edge", "0.5", *save])
    plain = capsys.readouterr().out.split("figure saved")[0]
    assert "modern" not in plain and "Callisto" not in plain
    w.main(["--weigh", "--edge", "0.5", "--compare", *save])
    asked = capsys.readouterr().out
    assert "1/1047 of the Sun" in asked and "modern mass:  2.08" in asked
    assert asked.startswith(plain)


def test_try_reports_the_tolerance_it_used(tmp_path, capsys):
    save = ["--save", str(tmp_path / "k.png")]
    w.main(["--try", "14", "11", "17", *save])
    assert "within 2' of your curve: 25 of 59" in capsys.readouterr().out
    w.main(["--try", "14", "11", "17", "--scale", "0.7", *save])
    assert "within 1.4' of your curve" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["missing/folder/a.png", "a.xyz"])
def test_unusable_file_names_give_a_plain_message(tmp_path, capsys, name):
    with pytest.raises(SystemExit) as stop:
        w.main(["--save", str(tmp_path / name)])
    assert stop.value.code == 2
    assert "could not save the file" in capsys.readouterr().err


def test_missing_data_file_gives_a_plain_message(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(w, "DATA_FILE", tmp_path / "galileo_1610.csv")
    with pytest.raises(SystemExit) as stop:
        w.main(["--save", str(tmp_path / "a.png")])
    assert stop.value.code == 2
    assert "cannot find galileo_1610.csv" in capsys.readouterr().err


def test_curves_have_different_line_styles(raw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (_, day, position), (fits, label, _) = raw
    ax = w.draw_log(plt, day, position, label, [f[0] for f in fits]).axes[0]
    curves = [line for line in ax.lines if len(line.get_xdata()) == 3000]
    assert len(curves) == 4
    assert len({str(line._dash_pattern) for line in curves}) == 4
    plt.close("all")
