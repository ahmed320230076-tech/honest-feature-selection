"""Command line: fit a model to a CSV file, try a demo, or predict with a saved model."""

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import data
from .networks import ACTIVATIONS, Networks
from .scores import Teams, sign_test, teams, without_search
from .validate import FOLDS, stratified_folds

TEAM_SIZE = 25  # candidates in one generation of a team
# One generation in every team: 5 teams x 25 candidates x 4 inner folds = 500 networks, which is
# what 100 candidates of one search with 5 folds cost.
BUDGET_STEP = 100
FORMAT = "honestsearch model 1"


@dataclass
class Fit:
    teams: Teams
    plain_right: np.ndarray


def fit(X, y, seed=0, budget=1000):
    """What `honestsearch fit` computes, for rows X as measured and labels 0 or 1.

    budget: the candidates one search would try. The five teams train as many networks as that.
    """
    if budget < BUDGET_STEP:
        raise data.DataError(f"--budget must be at least {BUDGET_STEP}")
    rng = np.random.default_rng(seed)
    folds = stratified_folds(y, rng, FOLDS)
    # No scaling here: each team and each judge scales with its own rows.
    result = teams(X, y, folds, rng, budget // BUDGET_STEP, TEAM_SIZE, seed=seed)
    return Fit(result, without_search(X, y, folds, rng, seed))


def report(result, y, feature_names, class_names, target):
    """The text that `fit` prints."""
    found = result.teams
    low, high = found.interval
    positives = int(y.sum())
    larger = max(positives, len(y) - positives) / len(y)
    own = found.reported.mean()
    lines = [
        f"{data.counted(len(y), 'row')}, {data.counted(len(feature_names), 'feature')}, "
        f"target {target} = {class_names[1]} ({data.counted(positives, 'row')})",
        f"{found.trained} networks trained by the search",
        "",
    ]
    table = [
        ("What the search says about itself", own, "mean of the five winners' own scores"),
        ("Honest score", found.score, f"95% interval {100 * low:.1f} to {100 * high:.1f}"),
        ("Without a search", result.plain_right.mean(), "all features, same judges"),
        ("Always the larger class", larger, ""),
    ]
    for label, share, note in table:
        lines.append(f"{label:36s}{100 * share:5.1f}%   {note}".rstrip())
    lines.append("")

    search_only, plain_only, p = sign_test(found.right, result.plain_right)
    if p >= 0.05:
        verdict = "The search is not clearly better than the plain network"
    elif search_only > plain_only:
        verdict = "The search is better than the plain network"
    else:
        verdict = "The search is worse than the plain network"
    lines.append(
        f"{verdict} (right alone on {data.counted(search_only, 'row')}, "
        f"wrong alone on {plain_only}; p = {p:.2g})."
    )

    teams_using = found.winners.features.sum(axis=0)
    groups = []
    for count in (FOLDS, FOLDS - 1):
        chosen = [name for name, used in zip(feature_names, teams_using) if used == count]
        if chosen:
            groups.append(f"Chosen by {count} of {FOLDS} teams: {', '.join(chosen)}.")
    lines += groups or [f"No feature was chosen by {FOLDS - 1} or more of the {FOLDS} teams."]

    gap = 100 * (own - found.score)
    side = "above" if gap >= 0 else "below"
    lines.append(
        f"The search's own score is {abs(gap):.1f} points {side} the honest score. "
        "Quote the honest score:"
    )
    lines.append("each row in it was judged by a team that never saw that row.")
    if low <= larger:
        lines.append(
            "The interval reaches down to the share of the larger class: "
            "there may be nothing to find."
        )
    return "\n".join(lines)


def save_model(path, result, feature_names, class_names, target):
    """Everything `predict` needs, as JSON."""
    found = result.teams
    model = {
        "format": FORMAT,
        "target": target,
        "classes": list(class_names),
        "features": list(feature_names),
        "networks": {name: values.tolist() for name, values in vars(found.networks).items()},
        "honest_score": found.score,
        "interval": list(found.interval),
    }
    try:
        with open(path, "w", encoding="utf-8", newline="\n") as file:
            json.dump(model, file, indent=1)
            file.write("\n")
    except OSError as error:
        raise data.DataError(f"cannot write {path}: {error.strerror}") from None


def _is_names(value):
    return isinstance(value, list) and len(value) > 0 and all(isinstance(v, str) for v in value)


def _networks_from(saved, n_features):
    """The saved lists as Networks. Raises if anything is missing or does not fit together."""
    units = np.array(saved["units"])
    if units.ndim != 1 or units.dtype.kind != "i" or len(units) == 0 or units.min() < 1:
        raise ValueError("units")
    activation = np.array(saved["activation"])
    if activation.shape != units.shape or not np.isin(activation, ACTIVATIONS).all():
        raise ValueError("activation")
    total = units.sum()
    shapes = {
        "weights": (n_features, total),
        "bias": (total,),
        "output": (total,),
        "output_bias": (len(units),),
    }
    arrays = {name: np.array(saved[name], dtype=np.float64) for name in shapes}
    for name, values in arrays.items():
        if values.shape != shapes[name] or not np.isfinite(values).all():
            raise ValueError(name)
    return Networks(units, activation, **arrays)


def load_model(path):
    """The saved dictionary, with the five networks as a Networks object."""
    try:
        with open(path, encoding="utf-8") as file:
            model = json.load(file)
    except OSError as error:
        raise data.DataError(f"cannot open {path}: {error.strerror}") from None
    except (ValueError, RecursionError):  # RecursionError: thousands of brackets in each other
        raise data.DataError(f"{path} is not a JSON file") from None
    if not isinstance(model, dict) or model.get("format") != FORMAT:
        raise data.DataError(f"{path} is not a model saved by honestsearch fit --save")
    damaged = data.DataError(f"{path} is incomplete or damaged")
    features, classes = model.get("features"), model.get("classes")
    if not (_is_names(features) and _is_names(classes) and len(classes) == 2):
        raise damaged
    try:
        model["networks"] = _networks_from(model["networks"], len(features))
    except (KeyError, TypeError, ValueError, OverflowError):
        raise damaged from None
    return model


def predict(model, X):
    """Probability of the positive class for rows as measured: the vote of the five networks."""
    return model["networks"].probability(X).mean(axis=1)


def _fit_command(args):
    # The search takes a while, so a mistake in this path should show before it.
    if args.save and not Path(args.save).absolute().parent.is_dir():
        raise data.DataError(f"cannot write {args.save}: there is no such folder")
    X, y, feature_names, class_names = data.read_csv(
        args.data, args.target, args.positive, args.ignore
    )
    result = fit(X, y, args.seed, args.budget)
    print(report(result, y, feature_names, class_names, args.target))
    if args.save:
        save_model(args.save, result, feature_names, class_names, args.target)
        print(f"\nModel saved to {args.save}")


def _demo_command(args):
    examples = {"cancer": data.cancer, "coins": data.coins}
    examples |= {"digits": data.digits, "pair": data.pair}
    example = examples[args.name](np.random.default_rng(args.seed))
    result = fit(example.X, example.y, args.seed, args.budget)
    print(report(result, example.y, example.feature_names, example.class_names, "class"))
    # A demo has rows that nobody used, so the claim can be checked.
    truth = np.mean((result.teams.vote(example.X_new) > 0.5) == (example.y_new > 0.5))
    print(
        f"\nOn {len(example.y_new)} new rows the five winners, voting, "
        f"are right on {100 * truth:.1f}%."
    )


def _predict_command(args):
    model = load_model(args.model)
    X = data.read_features(args.data, model["features"])
    probability = predict(model, X)
    negative, positive = model["classes"]
    try:
        out = open(args.out, "w", encoding="utf-8", newline="") if args.out else sys.stdout
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["row", "prediction", f"probability of {positive}"])
        for i, p in enumerate(probability):
            writer.writerow([i + 1, positive if p > 0.5 else negative, f"{p:.4f}"])
        if args.out:
            out.close()
            print(f"{data.counted(len(probability), 'prediction')} written to {args.out}")
    except OSError as error:
        place = args.out or "the predictions"
        raise data.DataError(f"cannot write {place}: {error.strerror}") from None


def _parser():
    parser = argparse.ArgumentParser(
        prog="honestsearch",
        description="Search for features and settings of a small network, and score it honestly.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    fit_parser = commands.add_parser("fit", help="search on a CSV file")
    fit_parser.add_argument("data", help="CSV file with a line of column names")
    fit_parser.add_argument("--target", required=True, help="column with the two classes")
    fit_parser.add_argument("--positive", help="the class to call positive (default: the smaller)")
    fit_parser.add_argument(
        "--ignore",
        action="append",
        default=[],
        metavar="COLUMN",
        help="a column to leave out, such as a patient number; can be given again",
    )
    fit_parser.add_argument("--save", help="write the model to this JSON file")
    fit_parser.set_defaults(run=_fit_command)

    demo_parser = commands.add_parser("demo", help="try a built-in example")
    demo_parser.add_argument("name", choices=["cancer", "coins", "digits", "pair"])
    demo_parser.set_defaults(run=_demo_command)

    for sub in (fit_parser, demo_parser):
        sub.add_argument(
            "--budget",
            type=int,
            default=1000,
            help=f"candidates one search would try, in steps of {BUDGET_STEP} (default: 1000)",
        )
        sub.add_argument("--seed", type=int, default=0)

    predict_parser = commands.add_parser("predict", help="use a saved model")
    predict_parser.add_argument("model", help="JSON file written by fit --save")
    predict_parser.add_argument("data", help="CSV file with the feature columns")
    predict_parser.add_argument("--out", help="write the predictions to this CSV file")
    predict_parser.set_defaults(run=_predict_command)
    return parser


def main(argv=None):
    """Exit code 0, or 2 for bad input."""
    # A name that the output cannot hold (Greek on a Windows code page, say) is written as \u0394
    # and so on, instead of ending the program with a traceback.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    args = _parser().parse_args(argv)
    try:
        if getattr(args, "seed", 0) < 0:
            raise data.DataError("--seed must not be negative")
        args.run(args)
    except data.DataError as error:
        print(f"honestsearch: {error}", file=sys.stderr)
        return 2
    return 0
