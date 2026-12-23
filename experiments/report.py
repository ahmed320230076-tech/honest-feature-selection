"""Tables from the CSV files: results/summary.md and the blocks in the README.

python experiments/report.py [--results results] [--readme README.md] [--check]

A block in the README is a pair of marks, <!-- results:NAME --> and <!-- /results -->, each on its
own line. Everything between them is written again. --check writes nothing and ends with 1 when
the README or the summary is not what the CSV files give.

Every number is a mean over the repeats unless its table says otherwise. Comparisons are paired:
first the difference in each repeat, then the mean of the differences and its interval.
"""

import argparse
import csv
import importlib
import re
import sys
from math import inf
from pathlib import Path
from statistics import median

import numpy as np
from scipy import stats

PROJECT = Path(__file__).resolve().parent.parent
DATA_NAMES = {
    "cancer": "Real diagnoses",
    "coins": "Coin flips",
    "digits": "Digits, odd or even",
    "pair": "Hidden pair",
}
MARK = re.compile(r"(<!-- results:(\S+?) -->\n)(.*?)(<!-- /results -->)", re.DOTALL)


class ReportError(Exception):
    """The message is meant for the user."""


def value(text):
    if text == "":
        return None
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def read(folder, file):
    """The rows of one CSV file, as dicts. The columns must be the ones the experiment writes."""
    experiment = re.split("[_.]", file)[0]
    command = f"python experiments/run.py --only {experiment}"
    path = folder / file
    if not path.exists():
        raise ReportError(f"{file} is missing in {folder.name}. Make it with: {command}")
    columns = importlib.import_module(experiment).FILES[file]
    with open(path, newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    if not rows or rows[0] != columns:
        expected = ",".join(columns)
        raise ReportError(f"{file}: the columns must be {expected}. Make it again with: {command}")
    return [dict(zip(columns, map(value, row), strict=True)) for row in rows[1:]]


def pick(rows, field, /, key="repeat", **where):
    """{repeat: value of `field`} for the rows that match."""
    found = {r[key]: r[field] for r in rows if all(r[k] == v for k, v in where.items())}
    if not found:
        wanted = ", ".join(f"{k} {v}" for k, v in where.items())
        raise ReportError(f"no results for {wanted or field}")
    return found


def paired(first, second):
    """The difference in every repeat that has both."""
    return {k: first[k] - second[k] for k in first if k in second}


def interval(values):
    """Mean and half width of its 95% interval (Student t); no width for a single value."""
    numbers = np.array(list(values.values()), dtype=float)
    n = len(numbers)
    if n == 0:
        raise ReportError("there is no repeat that both sides of a comparison have")
    if n == 1:
        return float(numbers[0]), None
    half = stats.t.ppf(0.975, n - 1) * numbers.std(ddof=1) / np.sqrt(n)
    return float(numbers.mean()), float(half)


def spread(half):
    return "" if half is None else f" ±{100 * half:.1f}"


def percent(values, with_interval=False):
    mean, half = interval(values)
    return f"{100 * mean:.1f}%" + (spread(half) if with_interval else "")


def points(values):
    """A difference in percentage points, with its sign and interval."""
    mean, half = interval(values)
    number = round(100 * mean, 1)
    return (f"{number:+.1f}" if number else "0.0") + spread(half)


def table(header, rows, words=1):
    """A Markdown table. The first `words` columns hold words, the others numbers."""
    align = ["---"] * words + ["--:"] * (len(header) - words)
    return "".join("| " + " | ".join(map(str, line)) + " |\n" for line in [header, align, *rows])


def count_of(groups, word="repeat"):
    """'3 repeats', or '3 to 5 repeats' when the groups differ."""
    sizes = sorted({len(group) for group in groups})
    text = str(sizes[0]) if len(sizes) == 1 else f"{sizes[0]} to {sizes[-1]}"
    return f"{text} {word}" + ("" if sizes == [1] else "s")


def means_over(groups):
    return (
        f"\nMeans over {count_of(groups)}. Differences are in percentage points; "
        "± is half the width of the 95% interval.\n"
    )


# The blocks of the README.


def own_and_truth(main, data, method):
    return (
        pick(main, "own", data=data, method=method),
        pick(main, "truth", data=data, method=method),
    )


def search_block(folder):
    main = read(folder, "main.csv")
    rows, groups = [], []
    for data, name in DATA_NAMES.items():
        own, truth = own_and_truth(main, data, "genetic")
        plain = pick(main, "truth", data=data, method="plain")
        luck = points(paired(own, truth))
        rows.append([name, percent(own), percent(truth), luck, percent(plain)])
        groups.append(own)
    header = ["Data", "The search reports", "The truth", "Luck", "Without a search"]
    return table(header, rows) + means_over(groups)


def teams_block(folder):
    main = read(folder, "main.csv")
    rows, groups = [], []
    for data, name in DATA_NAMES.items():
        honest, truth = own_and_truth(main, data, "teams_one")
        vote = pick(main, "truth", data=data, method="teams")
        difference = points(paired(honest, truth))
        rows.append([name, percent(honest), percent(truth), difference, percent(vote)])
        groups.append(honest)
    header = ["Data", "Honest score", "The truth", "Difference", "The five voting"]
    return table(header, rows) + means_over(groups)


def covered(main, data, method):
    """How often the interval around the own score contains the truth."""
    low, high, truth = (
        pick(main, field, data=data, method=method) for field in ("low", "high", "truth")
    )
    return f"{sum(low[k] <= truth[k] <= high[k] for k in truth)} of {len(truth)}"


def coverage_block(folder):
    """Like with like: the networks that were scored learned from four fifths of the rows, so for
    the last two columns the truth is that of such networks. For the search it is its winner's."""
    main = read(folder, "main.csv")
    rows = [
        [name, *(covered(main, data, method) for method in ("genetic", "plain_one", "teams_one"))]
        for data, name in DATA_NAMES.items()
    ]
    header = ["Data", "The search's own score", "The score without a search", "The honest score"]
    note = (
        "\nThe truth is that of the search's winner. For the other two scores it is that of a "
        "network which learned from four fifths of the rows, as the scored ones did.\n"
    )
    return table(header, rows) + note


def corrections_block(folder):
    main = read(folder, "main.csv")
    rows, groups = [], []
    for search, label in (("random", "Random search"), ("genetic", "Genetic search")):
        for data in ("coins", "cancer"):
            own, truth = own_and_truth(main, data, search)
            corrected = [
                percent(pick(main, "own", data=data, method=f"{search}_{way}"))
                for way in ("bootstrap", "tibshirani")
            ]
            name = f"{label}, {DATA_NAMES[data].lower()}"
            rows.append([name, percent(own), *corrected, percent(truth)])
            groups.append(own)
    header = ["Search and data", "Reported", "Bootstrap", "Tibshirani", "The truth"]
    return table(header, rows) + f"\nMeans over {count_of(groups)}.\n"


WAYS = {
    "genetic": "Genetic search, with its own settings",
    "genetic_plain": "Genetic search's features, plain network",
    "forward": "Forward selection",
    "ranking": "Ranking one by one",
    "random": "Random features",
    "all": "All features",
}
CHOOSE_DATA = ("cancer", "digits", "pair")


def choose_block(folder):
    choose = read(folder, "choose.csv")
    groups = []
    rows = []
    for way, label in WAYS.items():
        truths = [pick(choose, "truth", data=data, way=way) for data in CHOOSE_DATA]
        rows.append([label, *map(percent, truths)])
        groups += truths
    chosen = []
    for data in CHOOSE_DATA:
        count = np.mean(list(pick(choose, "features", data=data, way="genetic").values()))
        total = max(pick(choose, "features", data=data, way="all").values())
        chosen.append(f"{DATA_NAMES[data].lower()} {count:.1f} of {total}")
    header = ["Way to choose", *(DATA_NAMES[data] for data in CHOOSE_DATA)]
    note = f"\nThe truth, mean over {count_of(groups)}. "
    return table(header, rows) + note + f"Features chosen, on average: {'; '.join(chosen)}.\n"


def patients_block(folder):
    patients = read(folder, "patients.csv")
    header, groups = ["Patients"], []
    for data in ("coins", "cancer"):
        header += [f"{DATA_NAMES[data]}: {what}" for what in ("reported", "honest score", "truth")]
    rows = []
    for count in sorted({r["rows"] for r in patients}):
        row = [count]
        for data in ("coins", "cancer"):
            here = {"data": data, "rows": count}
            reported = pick(patients, "own", method="genetic", **here)
            honest = pick(patients, "own", method="teams", **here)
            truth = pick(patients, "truth", method="genetic", **here)
            row += [percent(reported), percent(honest), percent(truth)]
            groups.append(reported)
        rows.append(row)
    note = (
        f"\nMeans over {count_of(groups)}. The truth is that of the genetic search's network. The "
        "honest score judges the network of one team.\n"
    )
    return table(header, rows, words=0) + note


NETWORKS = {
    "baseline": "Without a search",
    "searched_gradient": "Searched, gradient descent",
    "searched_evolution": "Searched, evolution",
}
NOTEBOOK_SEED = 42  # the split of the notebook; it is not one of the other splits


def compared(values, first):
    """How often better, equal and worse than the first row, split by split."""
    difference = np.array(list(paired(values, first).values()))
    same = np.abs(difference) < 1e-6  # the files hold six decimals
    better = np.sum((difference > 0) & ~same)
    return f"{better}, {same.sum()}, {len(difference) - same.sum() - better}"


def notebook_block(folder):
    notebook = read(folder, "notebook.csv")
    rows, first = [], None
    for column, label in NETWORKS.items():
        values = pick(notebook, column, key="seed")
        if NOTEBOOK_SEED not in values:
            raise ReportError(f"notebook.csv has no row for seed {NOTEBOOK_SEED}")
        own = values.pop(NOTEBOOK_SEED)
        versus = "-" if first is None else compared(values, first)
        rows.append([label, f"{100 * own:.1f}%", percent(values), versus])
        first = values if first is None else first
    header = [
        "Network",
        "The notebook's split",
        count_of([first], "other split"),
        "Better, equal, worse than the first row",
    ]
    note = "\nThe other splits: mean, and the number of splits for each outcome.\n"
    return table(header, rows) + note


def median_multiple(rows):
    """The work of the evolution as a multiple of that of gradient descent, or 'never'."""
    work = 2 * importlib.import_module("weights").COMPARE_EPOCHS  # of gradient descent
    multiples = [inf if r["evolution_work"] is None else r["evolution_work"] / work for r in rows]
    middle, never = median(multiples), multiples.count(inf)
    if middle == inf:
        return "never"
    some = f" ({never} of {len(rows)} never)" if never else ""
    return f"{middle:.1f} times{some}"


def weights_block(folder):
    needed = [r for r in read(folder, "weights_needed.csv") if r["data"] == "digits"]
    if not needed:
        raise ReportError("weights_needed.csv has no rows for digits")
    rows, groups = [], []
    for units in sorted({r["units"] for r in needed}):
        here = [r for r in needed if r["units"] == units]
        loss = median(r["gradient_loss"] for r in here)
        rows.append([units, here[0]["weights"], f"{loss:.4f}", median_multiple(here)])
        groups.append(here)
    never = "Never: the evolution stopped before it reached that loss."
    header = [
        "Units",
        "Weights",
        "Loss after 100 epochs of gradient descent",
        "Work the evolution needs for it, as a multiple",
    ]
    note = f"\nDigits, odd or even. Medians over {count_of(groups, 'seed')}."
    if any("never" in row[-1] for row in rows):
        note += f" {never}"
    return table(header, rows, words=0) + note + "\n"


def speed_block(folder):
    speed = read(folder, "speed.csv")
    rows, groups = [], []
    for count in sorted({r["networks"] for r in speed}):
        alone, together = (
            pick(speed, field, key="measurement", networks=count)
            for field in ("one_at_a_time", "together")
        )
        slow, fast = median(alone.values()), median(together.values())
        rows.append([count, f"{slow:.2f}", f"{fast:.2f}", f"{slow / fast:.1f}"])
        groups.append(alone)
    header = ["Networks at once", "One at a time", "Together", "Times faster"]
    note = f"\nMilliseconds for each network, medians of {count_of(groups, 'measurement')}.\n"
    return table(header, rows, words=0) + note


BLOCKS = {
    "search": ("What the search reports", search_block),
    "teams": ("Five teams", teams_block),
    "coverage": ("The usual interval", coverage_block),
    "corrections": ("Corrections", corrections_block),
    "choose": ("Ways to choose features", choose_block),
    "patients": ("More patients", patients_block),
    "notebook": ("The notebook on other splits", notebook_block),
    "weights": ("Training the weights", weights_block),
    "speed": ("Speed", speed_block),
}


# What the summary has on top of the blocks.

METHODS = {
    "plain": "Without a search",
    "plain_one": "Without a search, one of five",
    "plain_x5": "Without a search, five voting",
    "genetic": "Genetic search",
    "genetic_x5": "Genetic search, winner trained five times",
    "genetic_top5": "Genetic search, best five voting",
    "genetic_bootstrap": "Genetic search, bootstrap",
    "genetic_tibshirani": "Genetic search, Tibshirani",
    "random": "Random search",
    "random_x5": "Random search, winner trained five times",
    "random_top5": "Random search, best five voting",
    "random_bootstrap": "Random search, bootstrap",
    "random_tibshirani": "Random search, Tibshirani",
    "teams": "Five teams voting",
    "teams_one": "Five teams, one team",
    "teams_full": "Five teams with the full budget, voting",
    "teams_full_one": "Five teams with the full budget, one team",
}


def every_method(folder):
    main = read(folder, "main.csv")
    text = ""
    for data, name in DATA_NAMES.items():
        rows = []
        for method, label in METHODS.items():
            own, truth = own_and_truth(main, data, method)
            features = pick(main, "features", data=data, method=method)
            rows.append(
                [
                    label,
                    percent(own, True),
                    percent(truth, True),
                    points(paired(own, truth)),
                    f"{np.mean(list(features.values())):.1f}",
                    len(truth),
                ]
            )
        header = ["Method", "Own score", "The truth", "Own minus truth", "Features", "Repeats"]
        text += f"\n### {name}\n\n" + table(header, rows)
    return text


def comparisons(folder):
    main = read(folder, "main.csv")
    pairs = [
        ("teams", other)
        for other in ("genetic", "genetic_top5", "genetic_x5", "plain", "plain_x5", "teams_full")
    ] + [("genetic", "plain"), ("genetic", "random")]
    rows = []
    for data, name in DATA_NAMES.items():
        for first, second in pairs:
            difference = paired(
                pick(main, "truth", data=data, method=first),
                pick(main, "truth", data=data, method=second),
            )
            label = f"{METHODS[first]} minus: {METHODS[second].lower()}"
            rows.append([name, label, points(difference), len(difference)])
        honest, truth = own_and_truth(main, data, "teams_one")
        difference = paired(honest, truth)
        rows.append([name, "Honest score minus the truth of one team", points(difference),
                     len(difference)])  # fmt: skip
    note = "Differences in truth, in percentage points, paired repeat by repeat.\n\n"
    return note + table(["Data", "Comparison", "Difference", "Repeats"], rows, words=2)


def all_coverage(folder):
    main = read(folder, "main.csv")
    methods = ("genetic", "random", "plain", "plain_one", "teams_one")
    rows = [
        [name, *(covered(main, data, method) for method in methods)]
        for data, name in DATA_NAMES.items()
    ]
    header = ["Data", "Genetic search", "Random search", "Without a search",
              "Without a search, one of five", "Honest score"]  # fmt: skip
    return table(header, rows)


def typical_errors(folder):
    main = read(folder, "main.csv")
    scores = {
        "genetic": "Genetic search, reported",
        "genetic_bootstrap": "Genetic search, bootstrap",
        "genetic_tibshirani": "Genetic search, Tibshirani",
        "random": "Random search, reported",
        "random_bootstrap": "Random search, bootstrap",
        "random_tibshirani": "Random search, Tibshirani",
        "teams_one": "Honest score",
    }
    rows = []
    for method, label in scores.items():
        row = [label]
        for data in DATA_NAMES:
            difference = paired(*own_and_truth(main, data, method))
            mean, half = interval({k: abs(v) for k, v in difference.items()})
            row.append(f"{100 * mean:.1f}{spread(half)}")
        rows.append(row)
    note = "The mean distance between score and truth, in percentage points.\n\n"
    return note + table(["Score", *DATA_NAMES.values()], rows)


def verdicts(folder):
    verdict = read(folder, "main_verdict.csv")
    rows = []
    for data, name in DATA_NAMES.items():
        words = list(pick(verdict, "verdict", data=data).values())
        rows.append([name, *(words.count(w) for w in ("better", "worse", "unclear")), len(words)])
    note = "How often the command line tool would call the search better, worse or unclear.\n\n"
    return note + table(["Data", "Better", "Worse", "Unclear", "Repeats"], rows)


def without_penalty(folder):
    """The search with and without 0.2 points off for each feature, on the same rows."""
    main, free = read(folder, "main.csv"), read(folder, "penalty.csv")
    rows, groups = [], []
    for data in dict.fromkeys(r["data"] for r in free):
        plain = pick(main, "truth", data=data, method="plain")
        for label, file, where in (("Yes", main, {"method": "genetic"}), ("No", free, {})):
            features = pick(file, "features", data=data, **where)
            own = pick(file, "own", data=data, **where)
            truth = pick(file, "truth", data=data, **where)
            chosen = f"{np.mean(list(features.values())):.1f}"
            rows.append([DATA_NAMES[data], label, chosen, percent(own), percent(truth),
                         points(paired(truth, plain))])  # fmt: skip
            groups.append(truth)
    note = "Does the genetic search lose only because every feature costs it 0.2 points?\n\n"
    header = ["Data", "Penalty", "Features", "Reported", "The truth", "Truth minus no search"]
    return note + table(header, rows, words=2) + means_over(groups)


def hidden_pair(folder):
    """How often each feature is chosen on the hidden pair data, where 3 and 17 decide."""
    found = [r for r in read(folder, "main_features.csv") if r["data"] == "pair"]
    total = max(pick(read(folder, "main.csv"), "features", data="pair", method="plain").values())
    shares, sizes = {}, {}
    for label, start in (("Genetic search", "genetic"), ("Random search", "random"),
                         ("One team", "team ")):  # fmt: skip
        chosen = [str(r["features"]).split() for r in found if r["method"].startswith(start)]
        if not chosen:
            raise ReportError(f"main_features.csv has no rows for {start.strip()} on pair")
        shares[label] = [np.mean([str(j) in one for one in chosen]) for j in range(total)]
        sizes[label] = np.mean([len(one) for one in chosen])
    rows = []
    for label, share in shares.items():
        others = np.mean([s for j, s in enumerate(share) if j not in (3, 17)])
        numbers = [f"{100 * s:.0f}%" for s in (share[3], share[17], others)]
        rows.append([label, *numbers, f"{sizes[label]:.1f}"])
    header = ["Chosen by", "Feature 3", "Feature 17", "Another feature, on average", "Features"]
    every = [[j, *(f"{100 * s[j]:.0f}%" for s in shares.values())] for j in range(total)]
    return table(header, rows) + "\n" + table(["Feature", *shares], every, words=0)


def along_the_way(folder):
    path = read(folder, "main_path.csv")
    there = {r["candidates"] for r in path}
    stops = sorted({c for c in (40, 120, 400, 1000) if c in there} | {max(there)})
    rows = []
    for data, name in DATA_NAMES.items():
        for search, label in (("genetic", "Genetic search"), ("random", "Random search")):
            for count in stops:
                here = {"data": data, "search": search, "candidates": count}
                reported = pick(path, "reported", **here)
                truth = pick(path, "truth", **here)
                rows.append([name, label, count, percent(reported, True), percent(truth, True)])
    return table(["Data", "Search", "Candidates", "Reported", "The truth"], rows, words=2)


EXTRA = {
    "Every method": every_method,
    "Paired comparisons": comparisons,
    "How often the 95% interval contains the truth": all_coverage,
    "The typical error of a score": typical_errors,
    "What the command line tool would say": verdicts,
    "The search without the penalty for features": without_penalty,
    "Which features are chosen on the hidden pair": hidden_pair,
    "Along the search": along_the_way,
}


def summary_text(folder):
    parts = [
        "# Results\n\nWritten by `python experiments/report.py` from the CSV files in this folder. "
        "± is half the width of the 95% interval (Student t).\n"
    ]
    parts += [f"## {title}\n\n{block(folder)}" for title, block in BLOCKS.values()]
    parts += [f"## {title}\n\n{section(folder).lstrip()}" for title, section in EXTRA.items()]
    return "\n".join(parts)


# The README and the command.


def fill(text, folder):
    """The README with every block written again, and the names of the blocks that changed."""
    changed = []

    def block(match):
        name = match[2]
        if name not in BLOCKS:
            raise ReportError(f"unknown block in the README: {name}")
        if "<!-- results:" in match[3]:
            raise ReportError(f"the block {name} in the README has no end mark")
        body = BLOCKS[name][1](folder)
        if body != match[3]:
            changed.append(name)
        return match[1] + body + match[4]

    filled, count = MARK.subn(block, text)
    if count != text.count("<!-- results:"):
        raise ReportError("a results block in the README is not closed, or not on its own line")
    return filled, changed


def parse(argv):
    parser = argparse.ArgumentParser(description="Tables from the CSV files of the experiments.")
    parser.add_argument("--results", type=Path, default=PROJECT / "results")
    parser.add_argument("--readme", type=Path, default=PROJECT / "README.md")
    parser.add_argument("--check", action="store_true", help="write nothing; 1 if out of date")
    return parser.parse_args(argv)


def write(path, text):
    path.write_text(text, encoding="utf-8", newline="\n")


def main(argv=None):
    args = parse(argv)
    sys.path.append(str(PROJECT / "src"))  # the experiment modules import the package
    summary_path = args.results / "summary.md"
    try:
        summary = summary_text(args.results)
        readme, changed = None, []
        if args.readme.exists():
            readme, changed = fill(args.readme.read_text(encoding="utf-8"), args.results)
    except ReportError as error:
        print(error, file=sys.stderr)
        return 1
    if args.check:
        old = summary_path.read_text(encoding="utf-8") if summary_path.exists() else None
        stale = [f"the README block {name}" for name in changed]
        stale += ["summary.md"] if old != summary else []
        if stale:
            print(f"Not what the CSV files give: {', '.join(stale)}.", file=sys.stderr)
        return 1 if stale else 0
    write(summary_path, summary)
    if changed:
        write(args.readme, readme)
    return 0


if __name__ == "__main__":
    sys.exit(main())
