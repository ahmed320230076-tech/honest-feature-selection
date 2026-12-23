"""Write patients.js (the breast cancer data) and fixtures.json (expected answers of the model).

The model is written here a second time, with numpy, so that the tests of luck.js compare two
independent versions.

    python web/make_files.py          write both files
    python web/make_files.py --check  exit with 1 if a file is not up to date
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer

WEB = Path(__file__).resolve().parent
ROWS_PER_FEATURE = 500  # one measurement costs 1/500 = 0.002 of fitness
FEATURES = 30


def breast_cancer():
    """Names, measurements and labels; 1 means malignant (scikit-learn uses 0 for that)."""
    data = load_breast_cancer()
    return [str(name) for name in data.feature_names], data.data, 1 - data.target


def patients_js():
    names, x, y = breast_cancer()
    table = {"names": names, "x": x.tolist(), "y": y.tolist()}
    return (
        "// Written by make_files.py, do not edit.\n"
        "// Breast Cancer Wisconsin (Diagnostic): Wolberg, Mangasarian, Street, Street.\n"
        "// UCI Machine Learning Repository, licence CC BY 4.0. y = 1 means malignant.\n"
        '"use strict";\n'
        f"globalThis.PATIENTS = {json.dumps(table, separators=(',', ':'))};\n"
    )


def votes(x, y, learn, rows):
    """The vote of every measurement for `rows`, with means and pooled variance from `learn`."""
    ones = x[learn][y[learn] == 1]
    zeros = x[learn][y[learn] == 0]
    squares = ((ones - ones.mean(0)) ** 2).sum(0) + ((zeros - zeros.mean(0)) ** 2).sum(0)
    variance = squares / (len(learn) - 2)
    middle = (ones.mean(0) + zeros.mean(0)) / 2
    return (x[rows] - middle) * (ones.mean(0) - zeros.mean(0)) / variance


def cross_votes(x, y, fold):
    """Five-fold votes: every row is voted on with means from the other folds."""
    table = np.empty_like(x)
    for f in range(fold.max() + 1):
        rows = np.flatnonzero(fold == f)
        table[rows] = votes(x, y, np.flatnonzero(fold != f), rows)
    return table


def judge(table, y, mask):
    sums = table[:, mask].sum(axis=1)
    right = int(((sums > 0) == (y == 1)).sum())
    # One division of whole numbers, as in luck.js: equal fitness gives equal numbers.
    fitness = (ROWS_PER_FEATURE * right - len(y) * int(mask.sum())) / (ROWS_PER_FEATURE * len(y))
    return right, fitness


def rounded(values):
    return np.round(values, 9).tolist()


def case(name, x, y, working, seed):
    """One small problem: `working` rows with five folds, the rest are new rows."""
    rng = np.random.default_rng(seed)
    fold = np.empty(working, dtype=int)
    order = np.lexsort((rng.random(working), y[:working]))
    fold[order] = np.arange(working) % 5
    masks = rng.random((8, FEATURES)) < rng.uniform(0.1, 0.9, (8, 1))
    masks[:, 0] |= ~masks.any(axis=1)

    table = cross_votes(x[:working], y[:working], fold)
    all_rows = np.arange(working)
    new_rows = np.arange(working, len(y))
    fresh = votes(x, y, all_rows, new_rows)

    # The vote of five winners: winner f learned from all working rows but fold f.
    total = np.zeros(len(new_rows))
    for f in range(5):
        learn = np.flatnonzero(fold != f)
        scale = votes(x, y, learn, learn)[:, masks[f]].sum(axis=1).std()
        total += votes(x, y, learn, new_rows)[:, masks[f]].sum(axis=1) / scale

    return {
        "name": name,
        "working": working,
        "x": x.ravel().tolist(),
        "y": y.tolist(),
        "fold": fold.tolist(),
        "masks": masks.astype(int).tolist(),
        "sums": [rounded(table[:, mask].sum(axis=1)) for mask in masks],
        "judged": [judge(table, y[:working], mask) for mask in masks],
        "newSums": [rounded(fresh[:, mask].sum(axis=1)) for mask in masks],
        "newRight": [judge(fresh, y[new_rows], mask)[0] for mask in masks],
        "voteRight": int(((total > 0) == (y[new_rows] == 1)).sum()),
    }


def fixtures_json():
    _, cancer_x, cancer_y = breast_cancer()
    rng = np.random.default_rng(1)
    coins_x = np.round(rng.standard_normal((90, FEATURES)), 6)
    coins_y = rng.integers(0, 2, 90)
    rows = rng.permutation(len(cancer_y))[:120]
    cases = [
        case("coins", coins_x, coins_y, 50, 2),
        case("cancer", cancer_x[rows], cancer_y[rows], 80, 3),
    ]
    return json.dumps({"cases": cases}, separators=(",", ":")) + "\n"


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only say whether files are current")
    check = parser.parse_args(arguments).check

    stale = 0
    for name, make in (("patients.js", patients_js), ("fixtures.json", fixtures_json)):
        path = WEB / name
        text = make()
        if not check:
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {name}")
        elif path.is_file() and path.read_bytes() == text.encode("utf-8"):
            print(f"{name} is up to date")
        else:
            print(f"{name} is not up to date: run python web/make_files.py")
            stale = 1
    return stale


if __name__ == "__main__":
    sys.exit(main())
