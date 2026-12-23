"""Weights by gradient descent or by the notebook's evolution, after the same work.

The package returns the loss along the way, not the weights. For the truth on the new rows the
weights are needed, so `watched` looks over the shoulder of the two training functions: each of
them computes the loss of its current weights once in every epoch or generation.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from common import accuracy, draw, job_rng, network_seed
from honestsearch import evolve
from honestsearch.networks import activate, sigmoid

NAME, TAG = "weights", 5
FILES = {
    "weights.csv": "data units weights seed way work loss truth".split(),
    "weights_needed.csv": "data units weights seed gradient_loss evolution_work".split(),
}
DATA_SETS = ("cancer", "digits")
POPULATION = 60  # of the evolution: the work of one generation
COMPARE_EPOCHS = 100  # the loss the evolution is asked to reach


@dataclass(frozen=True)
class Size:
    units: tuple
    seeds: int
    large_seeds: int  # for 256 units, which cost the most
    marks: tuple  # work at which loss and truth are noted
    limit: int  # the work the evolution may use to reach the loss of gradient descent


FULL = Size((4, 16, 64, 256), 10, 5, (60, 200, 600, 2000, 6000, 20000), 30000)
QUICK = Size((4, 16), 2, 2, (60, 200, 600), 3000)


def jobs(quick):
    size = QUICK if quick else FULL
    return [(name, repeat) for name in DATA_SETS for repeat in range(size.seeds)]


@contextmanager
def watched(function_name, look):
    """While this lasts, every call of evolve.<function_name> is also shown to `look`."""
    real = getattr(evolve, function_name)

    def watching(*arguments):
        value = real(*arguments)
        look(arguments, value)
        return value

    setattr(evolve, function_name, watching)
    try:
        yield
    finally:
        setattr(evolve, function_name, real)


def truth_of(d, W, b, v, c):
    """Accuracy of these weights on the new rows."""
    return accuracy(sigmoid(activate("relu", d.X_new @ W + b) @ v + c), d.y_new)


def descend(d, units, marks, seed):
    """Gradient descent up to the last mark. Returns the curve and {work: truth} at the marks."""
    truths, epoch = {}, [0]

    def look(arguments, loss):
        _, _, W, b, v, c, _ = arguments  # X, y, W, b, v, c, activation
        work = 2 * epoch[0]  # an epoch goes forwards and backwards
        if work in marks:
            truths[work] = truth_of(d, W, b, v, c)
        epoch[0] += 1

    with watched("log_loss", look):
        curve = evolve.gradient_descent(d.X, d.y, units, max(marks) // 2, seed=seed)
    return curve, truths


def evolved(d, units, marks, limit, seed):
    """The evolution up to `limit`. Returns the curve and {work: truth} at the marks.

    A generation costs 60, so a mark such as 200 is noted at the first generation that reaches it
    (240): the evolution gets no less work than gradient descent.
    """
    generations = -(-limit // POPULATION)  # rounded up
    wanted = {-(-mark // POPULATION) for mark in marks}
    truths, generation = {}, [0]

    def look(arguments, losses):
        generation[0] += 1
        if generation[0] in wanted:
            best = arguments[2][np.argmin(losses)]  # X, y, population, units, activation
            W, rest = np.split(best, [d.X.shape[1] * units])
            b, v, c = np.split(rest, [units, 2 * units])
            truths[POPULATION * generation[0]] = truth_of(d, W.reshape(-1, units), b, v, c[0])

    with watched("population_loss", look):
        curve = evolve.evolution(d.X, d.y, units, generations, seed=seed)
    return curve, truths


def run(data_name, repeat, quick):
    size = QUICK if quick else FULL
    d = draw(data_name, job_rng(TAG, data_name, repeat).spawn(1)[0])
    seed = network_seed(repeat)  # both ways start from the same network

    rows, needed = [], []
    for units in size.units:
        if units == 256 and repeat >= size.large_seeds:
            continue
        weights = d.X.shape[1] * units + 2 * units + 1
        gradient, gradient_truths = descend(d, units, size.marks, seed)
        evolution, evolution_truths = evolved(d, units, size.marks, size.limit, seed)

        for way, curve, truths in (
            ("gradient", gradient, gradient_truths),
            ("evolution", evolution, evolution_truths),
        ):
            for work, truth in sorted(truths.items()):
                loss = curve.loss[np.searchsorted(curve.work, work)]
                rows.append((data_name, units, weights, repeat, way, work, loss, truth))

        target = gradient.loss[COMPARE_EPOCHS]
        there = evolution.work[(evolution.loss <= target) & (evolution.work <= size.limit)]
        work_needed = int(there[0]) if len(there) else None
        needed.append((data_name, units, weights, repeat, target, work_needed))
    return {"weights.csv": rows, "weights_needed.csv": needed}
