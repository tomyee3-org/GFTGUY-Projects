"""Weigh Jupiter with the measurements Galileo published in March 1610.

The data file galileo_1610.csv holds 159 distances between Jupiter and its
moons, taken from the nightly notes in "Sidereus Nuncius".  Nothing in the
file says which moon is which.

Examples
--------
  python weigh_jupiter.py                   # plot Galileo's log
  python weigh_jupiter.py --try 14.0 11.0 17.0   # test your own guess
  python weigh_jupiter.py --find 1          # search for the most obvious moon
  python weigh_jupiter.py --find 4          # find all four moons
  python weigh_jupiter.py --weigh           # Kepler's third law and the mass
  python weigh_jupiter.py --weigh --edge 0.5 --compare   # and check it
  python weigh_jupiter.py --weigh --edge 0.5 --scale 0.7
  python weigh_jupiter.py --find 1 --shuffle 1   # is the moon real?

Add --save picture.png to write the figure to a file instead of the screen.
Add --csv results.csv to --find or --weigh to save the fitted numbers.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import math
from pathlib import Path

import numpy as np

VERSION = "0.5.1"
DATA_FILE = Path(__file__).resolve().parent / "galileo_1610.csv"

DAYS_PER_YEAR = 365.25
ARCMIN_PER_RADIAN = 60.0 * 180.0 / math.pi
SUN_KG = 1.98841e30
# Mean Earth-Jupiter distance over Galileo's 59 sightings (modern value).
DISTANCE_AU = 4.66
# A dot counts as a match when it lies this close to a curve.  Galileo put
# his own measuring error at one or two arcminutes.
TOLERANCE = 2.0

LABELS = "ABCD"
# Modern values, used only when --compare asks for them.
MODERN = {
    "A": ("Callisto", 16.689, 1.8827e6),
    "B": ("Ganymede", 7.155, 1.0704e6),
    "C": ("Europa", 3.551, 6.711e5),
    "D": ("Io", 1.769, 4.218e5),
}
KM_PER_AU = 1.495979e8
MODERN_SUN_OVER_JUPITER = 1047.35


# ---------------------------------------------------------------- data

def load(edge: float, scale: float):
    """Return (sighting number, day, position) arrays; west is positive.

    edge is added to every gap to turn a distance from Jupiter's edge into a
    distance from its centre; scale then multiplies the result.
    """
    sighting, day, position = [], [], []
    with DATA_FILE.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            sign = 1.0 if row["side"] == "west" else -1.0
            sighting.append(int(row["observation"]) - 1)
            day.append(float(row["january_day"]))
            position.append(sign * (float(row["gap_arcmin"]) + edge) * scale)
    return np.array(sighting), np.array(day), np.array(position)


# ------------------------------------------------------------- physics

def swing(day, period, reach, west_day):
    """Side-on view of a circular orbit: greatest western distance at west_day."""
    return reach * np.cos(2.0 * np.pi * (day - west_day) / period)


def mass_in_suns(period_days, radius_au):
    """Kepler's third law in units of years, astronomical units and Suns."""
    return radius_au**3 / (period_days / DAYS_PER_YEAR) ** 2


# -------------------------------------------------- searching and fitting

def search_one_moon(sighting, day, position, smallest_reach, tolerance):
    """Try many periods, reaches and phases; return the best-scoring one.

    Each sighting contributes the closeness (0 to 1) of its best dot, so the
    score is roughly the number of sightings that the curve explains.
    Returns (period, reach, west_day), trial periods, best score per period.
    """
    periods = 1.0 / np.arange(1.0 / 20.0, 1.0 / 1.5, 1.0 / 600.0)
    reaches = np.arange(smallest_reach, 14.6, 0.5) * tolerance / TOLERANCE
    phases = np.linspace(0.0, 1.0, 48, endpoint=False)
    starts = np.flatnonzero(np.r_[True, np.diff(sighting) > 0])
    scores = np.zeros(len(periods))
    best = (-1.0, None)
    for i, period in enumerate(periods):
        wave = np.cos(2.0 * np.pi * (day[:, None] / period - phases))
        for reach in reaches:
            miss = (position[:, None] - reach * wave) / tolerance
            close = np.maximum(1.0 - miss * miss, 0.0)
            total = np.maximum.reduceat(close, starts, axis=0).sum(axis=0)
            j = int(total.argmax())
            scores[i] = max(scores[i], total[j])
            if total[j] > best[0]:
                best = (total[j], (period, reach, phases[j] * period))
    return best[1], periods, scores


def nearest_dots(sighting, day, position, moon, tolerance):
    """Index of the closest dot in each sighting, if within the tolerance."""
    miss = np.abs(position - swing(day, *moon))
    chosen = []
    for s in np.unique(sighting):
        here = np.flatnonzero(sighting == s)
        k = here[miss[here].argmin()]
        if miss[k] <= tolerance:
            chosen.append(k)
    return np.array(chosen, dtype=int)


def refine(day, position, moon):
    """Least-squares improvement of one moon by repeated linear steps."""
    period, reach, west_day = moon
    omega = 2.0 * np.pi / period
    middle = day.mean()
    t = day - middle
    phase = omega * (middle - west_day)
    a, b = reach * math.cos(phase), -reach * math.sin(phase)
    for _ in range(30):
        c, s = np.cos(omega * t), np.sin(omega * t)
        design = np.column_stack([c, s, t * (b * c - a * s)])
        step, *_ = np.linalg.lstsq(design, position - a * c - b * s, rcond=None)
        a, b, omega = a + step[0], b + step[1], omega + step[2]
        if abs(step[2]) < 1e-12:
            break
    c, s = np.cos(omega * t), np.sin(omega * t)
    design = np.column_stack([c, s, t * (b * c - a * s)])
    residual = position - a * c - b * s
    variance = residual @ residual / (len(day) - 3)
    cov = variance * np.linalg.inv(design.T @ design)
    reach = math.hypot(a, b)
    period = 2.0 * np.pi / omega
    west_day = (middle + math.atan2(b, a) / omega) % period
    grad = np.array([a, b]) / reach
    return (
        (period, reach, west_day),
        period / omega * math.sqrt(cov[2, 2]),
        math.sqrt(grad @ cov[:2, :2] @ grad),
        math.sqrt(residual @ residual / len(day)),
    )


def match_all(sighting, day, position, moons):
    """Give each dot a different moon so that total mismatch is smallest.

    When two ways of sharing out the dots are equally good, the first one
    tried is kept.  Totals are rounded so that computer rounding error cannot
    decide between them.
    """
    from itertools import permutations

    label = np.full(len(day), -1)
    for s in np.unique(sighting):
        here = np.flatnonzero(sighting == s)
        cost = np.array([[abs(position[k] - swing(day[k], *m)) for m in moons]
                         for k in here])
        rows = np.arange(len(here))
        ways = [list(p) for p in permutations(range(len(moons)), len(here))]
        label[here] = min(ways, key=lambda p: round(cost[rows, p].sum(), 9))
    return label


def find_moons(sighting, day, position, count, scale=1.0):
    """Peel moons off one at a time, widest swing first.

    With all four moons in hand, share out every dot among them and refit
    until nothing changes.  The moons are returned in order of reach, widest
    first.  The positions are fitted unscaled; scale multiplies only the
    reaches and misses that are returned, so it cannot affect the matching.
    """
    tolerance = TOLERANCE
    label = np.full(len(day), -1)
    moons, searches = [], []
    for n in range(count):
        left = np.flatnonzero(label < 0)
        moon, periods, scores = search_one_moon(
            sighting[left], day[left], position[left],
            (9.0, 5.0, 3.0, 1.5)[n], tolerance)
        searches.append((periods, scores))
        chosen = left[nearest_dots(sighting[left], day[left], position[left],
                                   moon, tolerance)]
        label[chosen] = n
        moons.append(moon)
    if count == 4:
        for _ in range(50):
            new = match_all(sighting, day, position, moons)
            moons = [refine(day[new == n], position[new == n], moons[n])[0]
                     for n in range(4)]
            if np.array_equal(new, label):
                break
            label = new
    fits = [refine(day[label == n], position[label == n], moons[n])
            for n in range(count)]
    order = sorted(range(count), key=lambda n: -fits[n][0][1])
    rank = {old: new for new, old in enumerate(order)}
    label = np.array([rank.get(n, -1) for n in label])
    fits = [((fits[n][0][0], fits[n][0][1] * scale, fits[n][0][2]),
             fits[n][1], fits[n][2] * scale, fits[n][3] * scale)
            for n in order]
    return fits, label, [searches[n] for n in order]


# --------------------------------------------------------------- plots

INK, MUTED, GRID = "#1c1c1c", "#6b6257", "#e4ddcd"
# The first colour is much lighter than black, so it stands out from the black
# dots for readers with any common form of colour blindness.
COLOURS = ("#eb6834", "#2a78d6", "#1baa7a", "#8f2d8f")
MARKERS = ("o", "s", "^", "D")
LINES = ("-", (0, (6, 2)), (0, (3, 1.5, 1, 1.5)), (0, (1.2, 1.2)))


def style(ax):
    ax.grid(color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)


def show_cursor(ax, note=lambda x, y: "", places=2):
    """Show both coordinates under the cursor.

    Axes with custom tick labels otherwise report a blank coordinate.
    """
    ax.format_coord = lambda x, y: (
        f"(x, y) = ({x:.{places}f}, {y:.{places}f}){note(x, y)}")


def calendar_date(january_day):
    """Turn a January day number into a date, for example 32.5 into 'Feb 1'."""
    date = datetime.date(1609, 12, 31) + datetime.timedelta(math.floor(january_day))
    return f"{date:%b} {date.day}"


def draw_log(plt, day, position, label=None, moons=(), title="", names=LABELS):
    """Time runs down the page and east is on the left, as in Galileo's book."""
    fig, ax = plt.subplots(figsize=(7.2, 9.0), layout="constrained")
    style(ax)
    ax.axvline(0.0, color="#b5811a", linewidth=5, alpha=0.45)
    t = np.linspace(10, 62, 3000)
    if label is None:
        label = np.full(len(day), -1)
    free = label < 0
    if free.any():
        ax.plot(position[free], day[free], "o", color=INK, markersize=5,
                label="not matched" if moons else "Galileo's measurements")
    for n, moon in enumerate(moons):
        ax.plot(swing(t, *moon), t, color=COLOURS[n], linewidth=1.4,
                linestyle=LINES[n], alpha=0.8)
        mine = label == n
        look = dict(marker=MARKERS[n], color=COLOURS[n], markersize=7,
                    markeredgecolor="white", markeredgewidth=0.6)
        ax.plot(position[mine], day[mine], linestyle="none", **look)
        ax.plot([], [], linestyle=LINES[n], linewidth=1.4, **look,
                label=f"moon {names[n]}: {moon[0]:.2f} days")
    limit = 1.08 * max([np.abs(position).max()] + [m[1] for m in moons])
    ax.set_xlim(-limit, limit)
    ax.set_ylim(62, 10)
    ax.set_yticks([15, 22, 29, 36, 43, 50, 57],
                  ["Jan 15", "Jan 22", "Jan 29", "Feb 5", "Feb 12", "Feb 19",
                   "Feb 26"])
    right = ax.secondary_yaxis("right")
    right.set_ylabel("January day number (Feb 1 = 32)", color=MUTED)
    right.tick_params(colors=MUTED)
    ax.set_xlabel("east  ←   distance from Jupiter (arcminutes)   →  west")
    show_cursor(ax, lambda x, y: f"  {calendar_date(y)}")
    ax.set_title(title, loc="left", fontsize=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), frameon=False,
              handlelength=3.6, ncols=3 if len(moons) != 4 else 2)
    return fig


def draw_search(plt, searches, note=""):
    """Score against trial period for each moon that was looked for."""
    fig, axes = plt.subplots(len(searches), 1, sharex=True, squeeze=False,
                             figsize=(7.6, 1.2 + 1.9 * len(searches)),
                             layout="constrained")
    for n, (ax, (periods, scores)) in enumerate(zip(axes[:, 0], searches)):
        style(ax)
        ax.plot(periods, scores, color=COLOURS[n], linewidth=1.6)
        k = scores.argmax()
        ax.plot(periods[k], scores[k], MARKERS[n], color=COLOURS[n],
                markersize=8)
        ax.annotate(f"moon {LABELS[n]}: {periods[k]:.2f} days",
                    (periods[k], scores[k]), va="center", color=INK,
                    xytext=(-10 if periods[k] > 10 else 10, 0),
                    ha="right" if periods[k] > 10 else "left",
                    textcoords="offset points")
        ax.set_ylim(0, scores.max() * 1.18)
        ax.set_ylabel("score")
        show_cursor(ax)
    ax.set_xscale("log")
    ax.set_xticks([1.5, 2, 3, 4, 5, 7, 10, 15, 20],
                  ["1.5", "2", "3", "4", "5", "7", "10", "15", "20"])
    ax.minorticks_off()
    ax.set_xlabel("trial period (days)")
    axes[0, 0].set_title("How well does one moon explain the sightings?" + note,
                         loc="left", fontsize=12)
    return fig


def draw_kepler(plt, periods, radii, slope, intercept):
    """Plot log period against log radius, with equal scales on both axes.

    Each moon's period and radius are written beside its marker.
    """
    x, y = np.log10(radii), np.log10(periods)
    fig, ax = plt.subplots(figsize=(7.2, 7.4), layout="constrained")
    style(ax)
    line = np.array([x.min() - 0.34, x.max() + 0.32])
    ax.plot(line, y.mean() + 1.5 * (line - x.mean()), "--", color=MUTED,
            linewidth=1.6, label="Kepler's third law: slope 1.5")
    ax.plot(line, slope * line + intercept / math.log(10.0), color=INK,
            linewidth=1.4,
            label=f"best line through the points: slope {slope:.2f}")
    for n in range(4):
        ax.plot(x[n], y[n], MARKERS[n], color=COLOURS[n], markersize=10,
                markeredgecolor="white")
        text = (f"moon {LABELS[n]}\n"
                f"{periods[n]:.2f} days, {radii[n]:.1f}\u2032")
        # The innermost moon's label goes to the left, clear of both lines.
        inner = n == 3
        ax.annotate(text, (x[n], y[n]), textcoords="offset points", color=INK,
                    xytext=(-12, 4) if inner else (14, -8),
                    ha="right" if inner else "left",
                    va="bottom" if inner else "top")
    ax.set_xlim(line)
    ax.set_ylim(y.min() - 0.2, y.max() + 0.38)
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(plt.MultipleLocator(0.2))
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.2))
    ax.set_xlabel("log of orbit radius (radius in arcminutes)")
    ax.set_ylabel("log of period (period in days)")
    show_cursor(ax, lambda u, v: f"  {10.0**u:.2f}\u2032, {10.0**v:.2f} days", 3)
    ax.set_title("Period against orbit size", loc="left", fontsize=12)
    ax.legend(frameon=False, loc="upper left")
    return fig


# -------------------------------------------------------- command line

def number(text):
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None


def positive(text):
    value = number(text)
    if not (math.isfinite(value) and value > 0.0):
        raise argparse.ArgumentTypeError("must be a positive number")
    return value


def edge_value(text):
    value = number(text)
    if not 0.0 <= value <= 1.5:
        raise argparse.ArgumentTypeError("must lie between 0 and 1.5 arcminutes")
    return value


def build_parser():
    p = argparse.ArgumentParser(
        description="Weigh Jupiter with Galileo's 1610 measurements.")
    job = p.add_mutually_exclusive_group()
    job.add_argument("--try", dest="guess", nargs=3, type=positive,
                     metavar=("PERIOD", "REACH", "DAY"),
                     help="test one moon: period in days, greatest distance in "
                          "arcminutes, January day number of a farthest-west "
                          "position")
    job.add_argument("--find", type=int, choices=(1, 2, 3, 4), metavar="N",
                     help="let the program search for N moons (1 to 4)")
    job.add_argument("--weigh", action="store_true",
                     help="find four moons, test Kepler's law, weigh Jupiter")
    p.add_argument("--compare", action="store_true",
                   help="with --weigh, also print the modern values")
    p.add_argument("--edge", type=edge_value, default=0.0,
                   help="arcminutes to add to every gap, 0 to 1.5 (default 0)")
    p.add_argument("--scale", type=positive, default=1.0,
                   help="multiply every distance by this positive number (default 1)")
    p.add_argument("--shuffle", type=int, metavar="SEED",
                   help="with --find, scramble the dates first (a fairness test); "
                        "SEED is a whole number, 0 or more")
    p.add_argument("--score", action="store_true",
                   help="with --find, plot the search scores, not the log")
    p.add_argument("--save", metavar="FILE", help="save the figure to a file")
    p.add_argument("--csv", metavar="FILE",
                   help="with --find or --weigh, save the results as CSV")
    p.add_argument("--version", action="version", version=VERSION)
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.score and args.find is None:
        parser.error("--score needs --find")
    if args.shuffle is not None and (args.shuffle < 0 or not args.find):
        parser.error("--shuffle needs --find and a seed of 0 or more")
    if args.compare and not args.weigh:
        parser.error("--compare needs --weigh")
    if args.csv and not (args.find or args.weigh):
        parser.error("--csv needs --find or --weigh")

    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        sighting, day, position = load(args.edge, 1.0)
    except FileNotFoundError:
        parser.error(f"cannot find {DATA_FILE.name}; keep it in the same "
                     "folder as this program")
    plotted = position * args.scale
    count = len(np.unique(sighting))
    print(f"Galileo's log: {len(day)} distances from {count} sightings, "
          "12 January to 2 March 1610")
    if args.edge or args.scale != 1.0:
        print(f"adjusted: {args.edge:g}' added to each gap, "
              f"then multiplied by {args.scale:g}")
    if args.shuffle is not None:
        first = np.unique(sighting, return_index=True)[1]
        day = np.random.default_rng(args.shuffle).permutation(day[first])[sighting]
        print("DATES SCRAMBLED: the moons found below should not be real")
    rows = []
    note = " (dates scrambled)" if args.shuffle is not None else ""

    if args.guess:
        moon = tuple(args.guess)
        tolerance = TOLERANCE * args.scale
        hits = nearest_dots(sighting, day, plotted, moon, tolerance)
        far = np.unique(sighting[np.abs(swing(day, *moon)) > 0.7 * moon[1]])
        far_hits = np.isin(sighting[hits], far).sum()
        print(f"your moon: period {moon[0]:g} days, reach {moon[1]:g}', "
              f"farthest west on January day {moon[2]:g}")
        print(f"sightings with a dot within {tolerance:g}' of your curve: "
              f"{len(hits)} of {count}")
        print(f"the same, when your moon is far from Jupiter:  "
              f"{far_hits} of {len(far)}")
        label = np.full(len(day), -1)
        label[hits] = 0
        fig = draw_log(plt, day, plotted, label, [moon],
                       "Your trial moon against Galileo's log", ["(yours)"])
    elif args.find or args.weigh:
        n_moons = args.find or 4
        fits, label, searches = find_moons(sighting, day, position, n_moons,
                                           args.scale)
        print("best search score: " + ", ".join(
            f"{LABELS[n]} {scores.max():.1f}"
            for n, (_, scores) in enumerate(searches)))
        print("moon  dots   period (days)     reach (arcmin)   typical miss")
        for n, (moon, dp, dr, rms) in enumerate(fits):
            print(f"  {LABELS[n]}   {(label == n).sum():3d}  "
                  f"{moon[0]:7.3f} +/- {dp:.3f}   {moon[1]:6.2f} +/- {dr:.2f}"
                  f"      {rms:.2f}")
        rows = [{"moon": LABELS[n], "dots": int((label == n).sum()),
                 "period_days": round(f[0][0], 4),
                 "reach_arcmin": round(f[0][1], 3)}
                for n, f in enumerate(fits)]
        if args.weigh:
            fig = weigh(plt, fits, rows, args.compare)
        elif args.score:
            fig = draw_search(plt, searches, note)
        else:
            fig = draw_log(plt, day, plotted, label, [f[0] for f in fits],
                           f"{n_moons} moon{'s' if n_moons > 1 else ''} "
                           f"found in Galileo's log{note}")
    else:
        fig = draw_log(plt, day, plotted,
                       title="Galileo's log, January to March 1610")

    try:
        if args.csv:
            with open(args.csv, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            print(f"results saved to {args.csv}")
        if args.save:
            fig.savefig(args.save, dpi=130)
            print(f"figure saved to {args.save}")
    except (OSError, ValueError) as problem:
        parser.error(f"could not save the file: {problem}")
    if args.save:
        plt.close(fig)
    else:
        plt.show()


def weigh(plt, fits, rows, compare=False):
    periods = np.array([f[0][0] for f in fits])
    radii = np.array([f[0][1] for f in fits])
    slope, intercept = np.polyfit(np.log(radii), np.log(periods), 1)
    radius_au = radii / ARCMIN_PER_RADIAN * DISTANCE_AU
    masses = mass_in_suns(periods, radius_au)
    print(f"\nslope of period against orbit size: {slope:.2f} "
          "(Kepler's third law: 1.50)")
    print(f"Earth to Jupiter: {DISTANCE_AU} AU")
    print("moon  radius (AU)   Jupiter's mass     Sun/Jupiter")
    for n in range(4):
        print(f"  {LABELS[n]}    {radius_au[n]:.5f}    {masses[n]:.5f} Suns   "
              f"{1.0 / masses[n]:8.0f}")
        rows[n].update(radius_au=round(radius_au[n], 6),
                       mass_suns=round(masses[n], 7))
    mean = math.exp(np.log(masses).mean())
    print(f"typical (geometric mean): 1/{1 / mean:.0f} of the Sun "
          f"= {mean * SUN_KG:.2e} kg")
    if compare:
        print(f"modern value:             1/{MODERN_SUN_OVER_JUPITER:.0f} of the "
              f"Sun = {SUN_KG / MODERN_SUN_OVER_JUPITER:.2e} kg")
        print("your mass / modern mass:  "
              f"{mean * MODERN_SUN_OVER_JUPITER:.2f}")
        print("\nmoon  name       period (you, modern)    "
              "radius (you / modern)")
        for n, key in enumerate(LABELS):
            name, period, km = MODERN[key]
            print(f"  {key}   {name:9s}  {periods[n]:7.3f}  {period:7.3f}"
                  f"         {radius_au[n] * KM_PER_AU / km:.2f}")
    return draw_kepler(plt, periods, radii, slope, intercept)


if __name__ == "__main__":
    main()
