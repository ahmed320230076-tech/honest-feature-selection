"""Preparation, folds, minibatches and cross-validation."""

import numpy as np

from .networks import Candidates, train

FOLDS = 5
STEPS = 5  # minibatches in one epoch


def scaling(X):
    """Mean and standard deviation of every column, to be taken from learning rows only."""
    # The square of a deviation of 1e-200 is 0 and of one of 1e160 is infinite. So every column is
    # first divided by a power of two near its largest value. That is exact in binary, so ordinary
    # columns give the same numbers as without it, to the last bit.
    exponent = np.frexp(np.abs(X).max(axis=0))[1]
    small = np.ldexp(X, -exponent)
    mean = np.ldexp(small.mean(axis=0), exponent)
    sd = np.ldexp(small.std(axis=0), exponent)
    # A constant column can have a tiny non-zero std from rounding, so compare the values.
    sd[X.max(axis=0) == X.min(axis=0)] = 1
    return mean, sd


def scale(X, mean, sd):
    return (X - mean) / sd


def stratified_folds(y, rng, k=FOLDS):
    """A fold number for every row; every fold has about the same share of each class."""
    order = np.lexsort((rng.random(len(y)), y))  # sorted by class, random within a class
    folds = np.empty(len(y), dtype=int)
    folds[order] = np.arange(len(y)) % k  # dealt out in turn, like cards
    return folds


def minibatches(folds, epochs, rng, steps=STEPS):
    """Row numbers, (epochs, steps, rows in a minibatch), the same count from every fold.

    A network that may not learn from one fold then still gets the same number of rows in every
    step, whichever fold it is. Rows left over (fold size not divisible by steps) sit out one
    epoch; they are different rows each time.
    """
    groups = [np.flatnonzero(folds == f) for f in range(folds.max() + 1)]
    per_step = min(len(group) for group in groups) // steps
    if per_step == 0:
        raise ValueError(f"too few rows: every fold needs at least {steps}")
    batches = []
    for _ in range(epochs):
        shares = [rng.permutation(g)[: steps * per_step].reshape(steps, per_step) for g in groups]
        batches.append(np.concatenate(shares, axis=1))
    return np.array(batches)


def cross_validate(X, y, candidates, folds, batches, seed=0, dtype=np.float32):
    """Out-of-fold probabilities, (rows, candidates).

    For every candidate one network for each fold learns from all other folds. A row gets the
    answer of the network that did not learn from it.
    """
    k = folds.max() + 1
    # All candidates for fold 0, then all of them for fold 1, and so on.
    everyone = Candidates.join([candidates] * k)
    learn = np.repeat(folds[:, None] != np.arange(k), len(candidates), axis=1)
    networks = train(X, y, everyone, learn, batches, seed, dtype)
    probability = networks.probability(X).reshape(len(y), k, len(candidates))
    return probability[np.arange(len(y)), folds]
