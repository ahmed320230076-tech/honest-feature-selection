"""The four data sets of the experiments, and reading a CSV file.

Each data set function takes a random generator and returns the working rows (which a search may
use) and the new rows (which only measure the truth), scaled with the working rows.
"""

import csv
from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits

from .validate import scale, scaling

MIN_ROWS = 30
MIN_PER_CLASS = 10
# Numbers beyond these overflow or lose their digits somewhere between reading and predicting.
SMALLEST, LARGEST = 1e-250, 1e250
MISSING = {"", "na", "nan", "n/a", "null", "?"}


@dataclass
class Data:
    X: np.ndarray  # working rows
    y: np.ndarray  # 0 or 1
    X_new: np.ndarray
    y_new: np.ndarray
    feature_names: list
    class_names: tuple  # the meaning of 0 and of 1


def _split(X, y, rows, rng, feature_names, class_names):
    order = rng.permutation(len(y))
    work, new = order[:rows], order[rows:]
    mean, sd = scaling(X[work])
    X = scale(X, mean, sd)
    y = y.astype(np.float64)
    return Data(X[work], y[work], X[new], y[new], list(feature_names), class_names)


def cancer(rng, rows=150):
    """Breast cancer measurements; class 1 is malignant."""
    bunch = load_breast_cancer()
    y = bunch.target == 0  # scikit-learn codes malignant as 0
    return _split(bunch.data, y, rows, rng, bunch.feature_names, ("benign", "malignant"))


def coins(rng, rows=150):
    """The cancer measurements with fair coin flips instead of the diagnosis: nothing to find."""
    bunch = load_breast_cancer()
    y = rng.integers(2, size=len(bunch.target))
    return _split(bunch.data, y, rows, rng, bunch.feature_names, ("tails", "heads"))


def digits(rng, rows=150):
    """8 x 8 images of digits: even or odd."""
    bunch = load_digits()
    return _split(bunch.data, bunch.target % 2, rows, rng, bunch.feature_names, ("even", "odd"))


def pair(rng, rows=300, new_rows=5000):
    """30 normal features; only the sign of the product of features 3 and 17 decides."""
    X = rng.standard_normal((rows + new_rows, 30))
    y = X[:, 3] * X[:, 17] > 0
    names = [f"feature {j}" for j in range(30)]
    return _split(X, y, rows, rng, names, ("negative", "positive"))


# Reading files.


class DataError(ValueError):
    """Something is wrong with an input file; the message is meant for the user."""


def _fail(path, problems):
    raise DataError(f"cannot use {path}:\n" + "\n".join(f"  - {p}" for p in problems))


def counted(number, one, many=None):
    """'1 row', '2 rows'."""
    return f"{number} {one if number == 1 else many or one + 's'}"


def _listed(names, limit=8):
    """The first few names: a message must stay readable with hundreds of columns."""
    shown = ", ".join(names[:limit])
    return shown if len(names) <= limit else f"{shown}, ... ({len(names)} in all)"


@dataclass
class _Table:
    names: list
    rows: list  # lists of text, as long as names
    lines: list  # where each row is in the file, for messages


def _read_table(path):
    try:
        with open(path, newline="", encoding="utf-8-sig") as file:
            reader = csv.reader(file)
            # Empty lines are no rows, but they count in the line numbers.
            lines = [(reader.line_num, line) for line in reader if line]
    except OSError as error:
        raise DataError(f"cannot open {path}: {error.strerror}") from None
    except (UnicodeDecodeError, csv.Error):
        raise DataError(f"cannot read {path}: it is not a CSV file in UTF-8") from None
    if len(lines) < 2:
        _fail(path, ["it needs a line of column names and at least one row"])
    names = [name.strip() for name in lines[0][1]]
    for mark, word in ((";", "semicolons"), ("\t", "tabs")):
        if len(names) == 1 and mark in names[0]:
            _fail(path, [f"columns must be separated by commas, but the first line has {word}"])
    problems = []
    doubles = sorted({name for name in names if name and names.count(name) > 1})
    if doubles:
        problems.append("column names used twice: " + _listed(doubles))
    ragged = [number for number, row in lines[1:] if len(row) != len(names)]
    if ragged:
        who = counted(len(ragged), "line has", "lines have")
        problems.append(f"{who} the wrong number of values (first: {ragged[0]})")
    if problems:
        _fail(path, problems)
    rows = [[value.strip() for value in row] for _, row in lines[1:]]
    return _Table(names, rows, [number for number, _ in lines[1:]])


def _numbers(table, columns, problems):
    """The given columns as numbers; problems are added to the list."""
    X = np.zeros((len(table.rows), len(columns)))
    for j, column in enumerate(columns):
        missing, text, extreme = [], [], []
        for i, row in enumerate(table.rows):
            value = row[column]
            if value.lower() in MISSING:
                missing.append(table.lines[i])
                continue
            try:
                X[i, j] = float(value)
            except ValueError:
                text.append(value)
                continue
            if not np.isfinite(X[i, j]):
                text.append(value)
            elif X[i, j] != 0 and not SMALLEST <= abs(X[i, j]) <= LARGEST:
                extreme.append(value)
        name = table.names[column]
        if missing:
            how_many = counted(len(missing), "missing value")
            problems.append(f"column '{name}': {how_many} (first in line {missing[0]})")
        if text:
            how_many = counted(
                len(text), "value is not a finite number", "values are not finite numbers"
            )
            problems.append(f"column '{name}': {how_many} (first: '{text[0]}')")
        if extreme:
            how_many = counted(len(extreme), "value is", "values are")
            problems.append(
                f"column '{name}': {how_many} too large or too small to compute with "
                f"(first: '{extreme[0]}'); use another unit"
            )
    return X


def read_csv(path, target, positive=None, ignore=()):
    """Read a table for `fit`: every column but the target and the ignored ones must be numbers.

    Returns X, y (1 for the positive class), feature names and the two class names (negative,
    positive). Without `positive`, the smaller class is the positive one.
    """
    table = _read_table(path)
    names, rows = table.names, table.rows
    problems = []
    for name in (target, *ignore):
        if name not in names:
            _fail(path, [f"there is no column '{name}' (columns: {_listed(names)})"])
    label_column = names.index(target)
    features = [j for j, name in enumerate(names) if name != target and name not in ignore]
    if not features:
        problems.append("there are no feature columns besides the target")
    if "" in names:
        # A row number would be a feature, and in a sorted file it would give the answer away.
        problems.append(
            f"column {names.index('') + 1} has no name; "
            "delete it if it only counts the rows, or if every line ends with a comma"
        )
        features = [j for j in features if names[j]]
    X = _numbers(table, features, problems)

    labels = [row[label_column] for row in rows]
    empty = sum(label.lower() in MISSING for label in labels)
    if empty:
        problems.append(f"target '{target}': {counted(empty, 'missing value')}")
    classes = sorted({label for label in labels if label.lower() not in MISSING})
    if len(classes) != 2:
        problems.append(
            f"target '{target}' needs exactly two classes, "
            f"found {len(classes)}: {_listed(classes, 5)}"
        )
    else:
        counts = [labels.count(c) for c in classes]
        for name, count in zip(classes, counts):
            if count < MIN_PER_CLASS:
                problems.append(
                    f"class '{name}' has {counted(count, 'row')}; "
                    f"at least {MIN_PER_CLASS} are needed"
                )
        if positive is None:
            positive = classes[0] if counts[0] < counts[1] else classes[1]
        elif positive not in classes:
            problems.append(f"--positive '{positive}' is not one of the classes")
    if len(rows) < MIN_ROWS:
        problems.append(f"{counted(len(rows), 'row')}; at least {MIN_ROWS} are needed")
    if problems:
        _fail(path, problems)

    negative = classes[0] if positive == classes[1] else classes[1]
    y = np.array([label == positive for label in labels], dtype=np.float64)
    return X, y, [names[j] for j in features], (negative, positive)


def read_features(path, feature_names):
    """Read the named columns of a CSV file, in the order given. Other columns are ignored."""
    table = _read_table(path)
    absent = [name for name in feature_names if name not in table.names]
    if absent:
        _fail(path, ["missing columns: " + _listed(absent)])
    problems = []
    X = _numbers(table, [table.names.index(name) for name in feature_names], problems)
    if problems:
        _fail(path, problems)
    return X
