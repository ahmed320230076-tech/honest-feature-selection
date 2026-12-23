"""Other ways to choose as many features as the winner of the genetic search has.

All ways are judged with the plain network, so only the choice of the features differs. The
winner appears twice: with its own settings, and with the plain network.
"""

from dataclasses import replace

import numpy as np

from common import accuracy, draw, job_rng, network_seed, truth_on_new_rows
from honestsearch.networks import Candidates
from honestsearch.search import genetic_search, no_search
from honestsearch.validate import cross_validate, minibatches, stratified_folds
from main import EPOCHS, FULL, QUICK

NAME, TAG = "choose", 4
FILES = {"choose.csv": "data repeat way features candidates truth".split()}
DATA_SETS = ("cancer", "digits", "pair")
REPEATS, QUICK_REPEATS = 30, 2
QUICK_FORWARD = 3  # features; forward selection is by far the slowest way, so --quick stops early


def jobs(quick):
    repeats = QUICK_REPEATS if quick else REPEATS
    return [(name, repeat) for name in DATA_SETS for repeat in range(repeats)]


def plain_with(masks):
    """The plain network on other features: one candidate for each row of masks."""
    plain = no_search(masks.shape[1])
    return Candidates.join([replace(plain, features=mask[None]) for mask in masks])


def mask_of(columns, n_features):
    mask = np.zeros(n_features, dtype=bool)
    mask[np.asarray(columns, dtype=int)] = True
    return mask


def t_values(X, y):
    """|t| of Welch for every column: how far apart the two classes are."""
    one, zero = X[y > 0.5], X[y < 0.5]
    spread = np.sqrt(one.var(axis=0, ddof=1) / len(one) + zero.var(axis=0, ddof=1) / len(zero))
    difference = np.abs(one.mean(axis=0) - zero.mean(axis=0))
    # A column that is constant in both classes tells nothing: 0, not 0 / 0.
    return np.divide(difference, spread, out=np.zeros_like(spread), where=spread > 0)


def forward_selection(X, y, count, folds, batches, seed):
    """Add one feature at a time: the one with the best cross-validated plain network.

    Ties in accuracy are decided by the log loss. Returns the columns and the candidates tried.
    """
    chosen, tried = [], 0
    for _ in range(count):
        rest = [j for j in range(X.shape[1]) if j not in chosen]
        masks = np.array([mask_of([*chosen, j], X.shape[1]) for j in rest])
        probability = cross_validate(X, y, plain_with(masks), folds, batches, seed)
        right = ((probability > 0.5) == (y[:, None] > 0.5)).sum(axis=0)
        p = np.clip(probability, 1e-7, 1 - 1e-7)
        loss = -np.mean(np.where(y[:, None] > 0.5, np.log(p), np.log(1 - p)), axis=0)
        chosen.append(rest[np.lexsort((loss, -right))[0]])  # most right, then least loss
        tried += len(rest)
    return chosen, tried


def run(data_name, repeat, quick):
    size = QUICK if quick else FULL
    rng = job_rng(TAG, data_name, repeat)
    data_rng, fold_rng, genetic_rng, feature_rng = rng.spawn(4)
    seed = network_seed(repeat)

    d = draw(data_name, data_rng)
    folds = stratified_folds(d.y, fold_rng)
    batches = minibatches(folds, EPOCHS, fold_rng)
    trace = genetic_search(
        d.X, d.y, folds, batches, genetic_rng, size.generations, size.population, seed=seed
    )
    winner = trace.candidates.take([trace.best()])
    n_features, count = d.X.shape[1], int(winner.features.sum())

    ranked = np.argsort(-t_values(d.X, d.y), kind="stable")[:count]
    steps = min(count, QUICK_FORWARD) if quick else count
    forward, forward_tried = forward_selection(d.X, d.y, steps, folds, batches, seed)
    at_random = feature_rng.permutation(n_features)[:count]

    searched = len(trace.fitness)
    ways = [
        ("genetic", winner.features[0], searched),
        ("genetic_plain", winner.features[0], searched),
        ("ranking", mask_of(ranked, n_features), 0),
        ("forward", mask_of(forward, n_features), forward_tried),
        ("random", mask_of(at_random, n_features), 0),
        ("all", np.ones(n_features, dtype=bool), 0),
    ]
    # The winner with its own settings, then all the others with the plain network, in one go.
    everyone = Candidates.join([winner, plain_with(np.array([mask for _, mask, _ in ways[1:]]))])
    truth = accuracy(truth_on_new_rows(d, everyone, batches, seed), d.y_new)

    return {
        "choose.csv": [
            (data_name, repeat, way, int(mask.sum()), tried, value)
            for (way, mask, tried), value in zip(ways, truth)
        ]
    }
