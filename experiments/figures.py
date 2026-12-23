"""The figures: results/figures/*.png, 1600 pixels wide, made to be shown at 800.

python experiments/figures.py [--results results]

Sizes below are pixels at 800 wide. Each figure function returns a matplotlib Figure.
"""

import argparse
import io
import sys
from pathlib import Path

import numpy as np
from matplotlib import style
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, MaxNLocator, NullLocator
from PIL import Image

from report import DATA_NAMES, PROJECT, ReportError, interval, paired, pick, read

# A colour for each role, the same in every figure.
OWN, HONEST, TRUTH = "#f47230", "#00b894", "#257de0"
GRADIENT, EVOLUTION = "#6a4ce2", "#666666"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

WIDTH = 800
POINT = 0.72  # one pixel, in the points that matplotlib counts in (8 inches are 800 pixels)
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": TEXT,
    "axes.labelcolor": MUTED,
    "axes.labelsize": 8.5,
    "axes.edgecolor": GRID,
    "axes.linewidth": POINT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "grid.color": GRID,
    "grid.linewidth": POINT,
    "lines.linewidth": 2 * POINT,
}


# What all figures share.


def new_figure(height, title):
    figure = Figure(figsize=(8, height / 100), dpi=200, facecolor="white")
    write(figure, 12, 22, title, size=11, weight="bold")
    return figure


def write(figure, x, y, text, **options):
    """Text at x pixels from the left and y pixels from the top."""
    height = 100 * figure.get_figheight()
    options = {"va": "center"} | options
    figure.text(x / WIDTH, 1 - y / height, text, **options)


def panel(figure, left, top, width, height):
    """Axes at a place given in pixels from the top left corner."""
    total = 100 * figure.get_figheight()
    place = (left / WIDTH, 1 - (top + height) / total, width / WIDTH, height / total)
    return figure.add_axes(place)


def dot(axes, x, y, colour, size=10, name=None):
    """A dot `size` pixels wide with a white ring around it."""
    axes.plot(
        x, y, "o", ms=(size + 2) * POINT, mfc=colour, mec="white", mew=2 * POINT,
        clip_on=False, zorder=3, gid=name,
    )  # fmt: skip


def label(axes, x, y, text, right=0, up=0, **options):
    """Text in dark ink, moved some pixels away from the point (x, y) of the data."""
    options = {"ha": "left", "va": "center", "size": 8, "color": TEXT} | options
    offset = (right * POINT, up * POINT)
    axes.annotate(
        text, (x, y), offset, textcoords="offset points", annotation_clip=False, **options
    )


def apart(heights, gap):
    """Move names that are closer than `gap` away from each other, keeping their order."""
    order = np.argsort(heights, kind="stable")
    moved = np.array(heights, dtype=float)[order]
    for i in range(1, len(moved)):
        moved[i] = max(moved[i], moved[i - 1] + gap)
    moved -= np.mean(moved - np.sort(heights))  # spread around where they were
    result = np.empty_like(moved)
    result[order] = moved
    return result


def per_cent(values):
    """Mean of a {repeat: share} dict, in percent."""
    return 100 * interval(values)[0]


def percent_ticks(axis):
    """Ticks at whole numbers only, so that rounding the label changes nothing."""
    axis.set_major_locator(MaxNLocator(6, steps=[1, 2, 5, 10], integer=True))
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}%"))


# How five blind teams work. A drawing; it shows no results.


def teams_figure(folder):
    figure = new_figure(310, "Five blind teams, each judged on patients it never saw")
    axes = panel(figure, 0, 0, WIDTH, 310)
    axes.set(xlim=(0, WIDTH), ylim=(310, 0), zorder=-1)
    axes.axis("off")
    write(figure, 438, 48, "The patients, in five parts", ha="center", color=MUTED)
    for part in range(5):
        write(figure, 168 + 135 * part, 68, f"Part {part + 1}", ha="center", color=MUTED, size=8.5)
    for team in range(5):
        top = 80 + 36 * team
        write(figure, 50, top + 16, f"Team {team + 1}")
        for part in range(5):
            judged = part == team
            colour = HONEST if judged else "#f0f0f0"
            axes.add_patch(Rectangle((103 + 135 * part, top), 130, 32, color=colour, lw=0))
            write(
                figure, 168 + 135 * part, top + 16,
                "judged here" if judged else "searches here",
                ha="center", size=8.5, color=TEXT if judged else MUTED,
                weight="bold" if judged else "normal",
            )  # fmt: skip
    write(figure, 438, 284, "The five judged parts together give the honest score.", ha="center")
    return figure


# What each method says about itself, and the truth.

ROWS = (  # name in the figure, method with the score, method with the truth
    ("Without a search", "plain", "plain"),
    ("Random search", "random", "random"),
    ("Genetic search", "genetic", "genetic"),
    ("Five teams", "teams_one", "teams_one"),
)


def score_rows(main):
    """{(data, row name): (score, truth, truth of the vote or None)}, in percent."""
    found = {}
    for data in DATA_NAMES:
        for name, scored, true in ROWS:
            score = per_cent(pick(main, "own", data=data, method=scored))
            truth = per_cent(pick(main, "truth", data=data, method=true))
            vote = None
            if scored == "teams_one":
                vote = per_cent(pick(main, "truth", data=data, method="teams"))
            found[data, name] = (score, truth, vote)
    return found


# The truth is a bar and a score is a dot: a dot on the bar means that the score is right.
BAR = {"marker": [(-3, -10), (3, -10), (3, 10), (-3, 10), (-3, -10)], "ms": 20 * POINT}
SCORE = {"marker": "o", "ms": 13 * POINT}


def score_legend(figure):
    def mark(shape, face, edge, text):
        return Line2D([], [], ls="none", mfc=face, mec=edge, mew=2 * POINT, label=text, **shape)

    handles = [
        mark(SCORE, OWN, "white", "Reported score"),
        mark(SCORE, HONEST, "white", "Honest score"),
        mark(BAR, TRUTH, "white", "Truth"),
        mark(BAR, "white", TRUTH, "Truth of the five voting"),
    ]
    top = 1 - 36 / (100 * figure.get_figheight())
    figure.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0, top), ncols=4, frameon=False,
        fontsize=8.5, handletextpad=0.2,
    )  # fmt: skip


def one_row(axes, data, name, y, score, truth, vote):
    def mark(x, shape, face, edge, kind, zorder):
        axes.plot(
            x, y, ls="none", mfc=face, mec=edge, mew=2 * POINT, clip_on=False,
            zorder=zorder, gid=f"{data} {name} {kind}", **shape,
        )  # fmt: skip

    axes.plot([score, truth], [y, y], color="#bbbbbb", lw=2 * POINT, zorder=2)
    if vote is not None:
        mark(vote, BAR, "white", TRUTH, "vote", 2.5)
    mark(truth, BAR, TRUTH, "white", "truth", 3)
    mark(score, SCORE, OWN if vote is None else HONEST, "white", "score", 3.5)
    left, right = sorted([score, truth])
    clear = {"bbox": {"fc": "white", "ec": "none", "pad": 1}}  # no grid line through the number
    if name == "Five teams":
        label(axes, left, y, f"{score:.1f}%", right=-12, ha="right", **clear)
    elif name == "Genetic search":
        label(axes, left, y, f"{left:.1f}%", right=-12, ha="right", **clear)
        label(axes, right, y, f"{right:.1f}%", right=12, **clear)


def scores_title(main):
    """Counts the data sets where the whole 95% interval of the luck is above zero."""
    clear = 0
    for data in DATA_NAMES:
        own = pick(main, "own", data=data, method="genetic")
        mean, half = interval(paired(own, pick(main, "truth", data=data, method="genetic")))
        clear += half is not None and mean - half > 0
    if not clear:
        return "What each method reports, and the truth"
    where = "all four data sets" if clear == 4 else f"{clear} of 4 data sets"
    return f"The genetic search clearly reports more than the truth on {where}"


def scores_figure(folder):
    found = score_rows(read(folder, "main.csv"))
    figure = new_figure(750, scores_title(read(folder, "main.csv")))
    score_legend(figure)
    everything = [v for row in found.values() for v in row if v is not None]
    low, high = 5 * np.floor((min(everything) - 3) / 5), max(everything) + 1.5
    for i, (data, title) in enumerate(DATA_NAMES.items()):
        top = 88 + 156 * i
        write(figure, 12, top - 4, title, weight="bold")
        axes = panel(figure, 140, top, 610, 136)
        axes.set(xlim=(low, high), ylim=(3.5, -0.6))
        axes.set_yticks(range(4), [name for name, _, _ in ROWS])
        axes.grid(axis="x")
        percent_ticks(axes.xaxis)
        axes.tick_params(labelbottom=i == 3)
        for y, (name, _, _) in enumerate(ROWS):
            one_row(axes, data, name, y, *found[data, name])
    axes.set_xlabel("accuracy")
    return figure


# The genetic search as it tries more candidates.


def path_lines(folder, data):
    """For the reported score and the truth: (candidates, means, half widths)."""
    path = read(folder, "main_path.csv")
    counts = sorted({r["candidates"] for r in path if r["data"] == data})
    lines = {}
    for field in ("reported", "truth"):
        found = [
            interval(pick(path, field, data=data, search="genetic", candidates=count))
            for count in counts
        ]
        mean = 100 * np.array([m for m, _ in found])
        half = 100 * np.array([h or 0 for _, h in found])
        lines[field] = (np.array(counts), mean, half)
    return lines


def path_panel(axes, data, lines, plain, span):
    lows = [np.min(mean - half) for _, mean, half in lines.values()]
    highs = [np.max(mean + half) for _, mean, half in lines.values()]
    middle = (min(*lows, plain) + max(*highs, plain)) / 2
    top = min(middle + span / 2, 101)  # an accuracy ends at 100%
    axes.set_ylim(top - span, top)
    counts = lines["truth"][0]
    for field, colour in (("reported", OWN), ("truth", TRUTH)):
        x, mean, half = lines[field]
        axes.fill_between(x, mean - half, mean + half, color=colour, alpha=0.15, lw=0)
        axes.plot(x, mean, color=colour, gid=f"{data} {field}")
        dot(axes, x[-1], mean[-1], colour, 9)
    axes.axhline(plain, color=MUTED, ls=(0, (4, 3)), lw=1.5 * POINT, gid=f"{data} plain")
    ends = [lines["reported"][1][-1], lines["truth"][1][-1], plain]
    names = ["reported", "truth", "without a search"]
    for name, height in zip(names, apart(ends, span * 15 / axes_height(axes))):
        label(axes, counts[-1], height, name, right=9)
    axes.set_xscale("log")
    axes.set_xlim(counts[0], counts[-1])
    ticks = [c for c in (40, 100, 400, 1000) if counts[0] <= c <= counts[-1]]
    axes.xaxis.set_major_locator(FixedLocator(ticks))
    axes.xaxis.set_minor_locator(NullLocator())
    axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    percent_ticks(axes.yaxis)
    axes.grid(axis="y")
    axes.set_xlabel("candidates tried (logarithmic scale)")


def axes_height(axes):
    """Height of the axes in pixels."""
    return axes.get_position().height * 100 * axes.figure.get_figheight()


def path_figure(folder):
    main = read(folder, "main.csv")
    found = {data: path_lines(folder, data) for data in ("coins", "cancer")}
    plain = {data: per_cent(pick(main, "truth", data=data, method="plain")) for data in found}
    rises = [
        lines["reported"][1][-1] - lines["reported"][1][0]
        > lines["truth"][1][-1] - lines["truth"][1][0]
        for lines in found.values()
    ]
    if all(rises):
        title = "Trying more candidates raises the reported score more than the truth"
    else:
        title = "The reported score and the truth as the genetic search tries more candidates"
    figure = new_figure(430, title)
    # The same number of points from bottom to top in both panels, so that gaps compare.
    span = 1.15 * max(
        max(plain[d], *(np.max(m + h) for _, m, h in found[d].values()))
        - min(plain[d], *(np.min(m - h) for _, m, h in found[d].values()))
        for d in found
    )
    span = max(span, 4.0)
    for (data, lines), left in zip(found.items(), (48, 450)):
        write(figure, left - 36, 52, DATA_NAMES[data], weight="bold")
        path_panel(panel(figure, left, 68, 245, 300), data, lines, plain[data], span)
    write(figure, 12, 416, "Bands: 95% interval of the mean.", color=MUTED, size=8)
    return figure


# Training the weights: gradient descent and evolution.

SMALL, LARGE = 4, 256  # units
WAYS = (("gradient", "gradient descent", GRADIENT), ("evolution", "evolution", EVOLUTION))


def truth_lines(rows, units):
    """{way: (work, median, lowest, highest)} of the truth over the seeds, in percent."""
    lines = {}
    for way, _, _ in WAYS:
        where = {"data": "digits", "units": units, "way": way}
        works = sorted({r["work"] for r in rows if all(r[k] == v for k, v in where.items())})
        if not works:
            raise ReportError(f"weights.csv has no rows for digits, {units} units, {way}")
        seeds = [list(pick(rows, "truth", key="seed", work=w, **where).values()) for w in works]
        stats = [[100 * f(truths) for truths in seeds] for f in (np.median, np.min, np.max)]
        lines[way] = (np.array(works), *map(np.array, stats))
    return lines


def weights_panel(axes, units, lines):
    for way, _, colour in WAYS:
        work, middle, lowest, highest = lines[way]
        axes.fill_between(work, lowest, highest, color=colour, alpha=0.15, lw=0)
        axes.plot(work, middle, color=colour, gid=f"{units} {way}")
        for x, y in zip(work, middle):
            dot(axes, x, y, colour, 8)
    axes.set_xscale("log")
    axes.xaxis.set_major_locator(LogLocator())
    axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axes.xaxis.set_minor_locator(NullLocator())
    axes.set_xlabel("work (logarithmic scale)")
    percent_ticks(axes.yaxis)
    axes.grid(axis="y")
    ends = [lines[way][1][-1] for way, _, _ in WAYS]
    low, high = axes.get_ylim()
    for (way, name, _), height in zip(WAYS, apart(ends, (high - low) * 15 / axes_height(axes))):
        label(axes, lines[way][0][-1], height, name, right=9)


def much_slower(lines):
    """Is ten times the work of gradient descent's first mark not enough for the evolution?"""
    work, middle = lines["evolution"][:2]
    return np.all(middle[work <= 10 * lines["gradient"][0][0]] < lines["gradient"][1][0])


def weights_figure(folder):
    rows = read(folder, "weights.csv")
    found = {units: truth_lines(rows, units) for units in (SMALL, LARGE)}
    if all(map(much_slower, found.values())):
        title = "Evolution needs more than 10 times the work, in a small network and in a large one"
    else:
        title = "Accuracy on new rows against work: gradient descent and evolution"
    figure = new_figure(455, title)
    every = np.concatenate([line[2:] for lines in found.values() for line in lines.values()], None)
    for (units, lines), left in zip(found.items(), (48, 450)):
        weights = next(r["weights"] for r in rows if r["data"] == "digits" and r["units"] == units)
        write(figure, left - 36, 52, f"{units} units, {weights:,} weights", weight="bold")
        axes = panel(figure, left, 68, 245, 300)
        axes.set_ylim(every.min() - 2, min(every.max() + 2, 100))  # the same in both panels
        weights_panel(axes, units, lines)
    notes = (
        "Digits, odd or even: accuracy on new rows. Lines: median of the seeds. Bands: the range.",
        "Work 1: all training rows through one network once, forwards or backwards.",
    )
    for y, note in zip((420, 436), notes):
        write(figure, 12, y, note, color=MUTED, size=8)
    return figure


FIGURES = {
    "teams": teams_figure,
    "scores": scores_figure,
    "path": path_figure,
    "weights": weights_figure,
}


def png(figure):
    """The bytes of the picture. 256 colours keep it small; no dates or versions are stored."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    picture = Image.open(buffer).convert("RGB").quantize(256, dither=Image.Dither.NONE)
    small = io.BytesIO()
    picture.save(small, format="png", optimize=True)
    return small.getvalue()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Figures from the CSV files of the experiments.")
    parser.add_argument("--results", type=Path, default=PROJECT / "results")
    args = parser.parse_args(argv)
    sys.path.append(str(PROJECT / "src"))  # the experiment modules import the package
    try:
        with style.context(["default", STYLE]):
            pictures = {name: png(draw(args.results)) for name, draw in FIGURES.items()}
    except ReportError as error:
        print(error, file=sys.stderr)
        return 1
    (args.results / "figures").mkdir(exist_ok=True)
    for name, picture in pictures.items():
        (args.results / "figures" / f"{name}.png").write_bytes(picture)
    return 0


if __name__ == "__main__":
    sys.exit(main())
