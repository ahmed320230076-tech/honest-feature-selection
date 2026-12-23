"""What a search result is worth: corrections, teams, an interval and a test."""

from dataclasses import dataclass
from math import comb, sqrt

import numpy as np

from .networks import Candidates, Networks, train
from .search import Space, fitness_of, genetic_search, no_search
from .validate import minibatches, scale, scaling, stratified_folds

INNER_FOLDS = 4


def bootstrap_corrected(trace, rng, draws=500, first=None):
    """BBC-CV (Tsamardinos, Greasidou and Borboudakis 2018). Trains nothing.

    Draw the rows again with replacement, choose the best candidate on the drawn rows, and count
    how often it is right on the rows that were not drawn. Returns the mean over the draws.
    """
    right = trace.right[:, :first]
    features = trace.candidates.features[:first]
    n = len(right)
    times = rng.multinomial(n, np.full(n, 1 / n), size=draws)  # how often each row is drawn
    drawn_right = times @ right.astype(np.float64)  # right answers among the drawn rows
    chosen = fitness_of(drawn_right, n, features).argmax(axis=1)
    left_out = times == 0
    rows_left = left_out.sum(axis=1)
    hits = (right[:, chosen].T & left_out).sum(axis=1)
    # A draw that uses every row has nothing to judge with (only possible for tiny tables).
    return float(np.mean(hits[rows_left > 0] / rows_left[rows_left > 0]))


def tibshirani_corrected(trace, folds, first=None):
    """Tibshirani and Tibshirani 2009. Trains nothing.

    In every fold, compare the candidate that is best there with the overall winner. The mean
    difference in accuracy estimates the luck and is taken off the reported score.
    """
    right = trace.right[:, :first]
    features = trace.candidates.features[:first]
    winner = trace.best(first)
    luck = []
    for f in range(folds.max() + 1):
        here = right[folds == f]
        count = here.sum(axis=0)
        best_here = fitness_of(count, len(here), features).argmax()
        luck.append((count[best_here] - count[winner]) / len(here))
    return trace.reported(first) - float(np.mean(luck))


def wilson_interval(right, n, z=1.959964):
    """95% interval (for z = 1.96) for a share of `right` in `n`."""
    share = right / n
    centre = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * sqrt(share * (1 - share) / n + z * z / (4 * n * n))
    return centre - half, centre + half


def sign_test(first_right, second_right):
    """Exact two-sided sign test for two classifiers judged on the same rows.

    Only rows where exactly one of them is right can tell them apart. Returns how often only the
    first is right, how often only the second is, and the p value.
    """
    only_first = int(np.sum(first_right & ~second_right))
    only_second = int(np.sum(second_right & ~first_right))
    n = only_first + only_second
    tail = sum(comb(n, i) for i in range(min(only_first, only_second) + 1))
    return only_first, only_second, min(1.0, 2 * tail / 2**n)


@dataclass
class Teams:
    """Result of five searches, each judged on the fold it never saw."""

    score: float  # the honest score: share of right answers over all working rows
    interval: tuple  # its 95% Wilson interval
    right: np.ndarray  # for every working row, judged by the team that never saw it
    winners: Candidates  # one for each team
    networks: Networks  # the winners, trained; they take rows in the units of X
    reported: np.ndarray  # the score each team's own search shows
    trained: int  # networks trained by the searches

    def vote(self, X):
        """Probability of class 1: the mean of the five winners."""
        return self.networks.probability(X).mean(axis=1)


def _train_and_judge(X, y, inside, candidate, batches, seed):
    """Train one candidate on the rows `inside` and judge it on all other rows.

    Mean and deviation come from the inside rows only. The returned network has them built in: it
    takes rows as they are. Also returns right or wrong for every other row.
    """
    mean, sd = scaling(X[inside])
    everything = np.ones((inside.sum(), 1))
    network = train(scale(X[inside], mean, sd), y[inside], candidate, everything, batches, seed)
    network = network.rescaled(mean, sd)
    right = (network.probability(X[~inside])[:, 0] > 0.5) == (y[~inside] > 0.5)
    return network, right


def teams(X, y, folds, rng, generations=10, size=25, space=None, seed=0) -> Teams:
    """One genetic search for each fold, on the other folds only.

    X: the rows as measured. Each team does its own scaling, so that nothing of its fold reaches
    it.

    With the defaults the five searches train 5 x 10 x 25 x 4 = 5,000 networks, as many as one
    search of 1,000 candidates with 5 folds. The same number is not the same training time: a
    team's networks learn from fewer rows.
    """
    space = space or Space()
    right = np.zeros(len(y), dtype=bool)
    winners, networks, reported, trained = [], [], [], 0
    # A generator for each team: what one team draws cannot change what another one gets.
    for f, team_rng in enumerate(rng.spawn(folds.max() + 1)):
        inside = folds != f
        own_rows = scale(X[inside], *scaling(X[inside]))
        inner = stratified_folds(y[inside], team_rng, INNER_FOLDS)
        batches = minibatches(inner, max(space.epochs), team_rng)
        trace = genetic_search(
            own_rows, y[inside], inner, batches, team_rng, generations, size, space, seed
        )
        winner = trace.candidates.take([trace.best()])
        network, right[~inside] = _train_and_judge(X, y, inside, winner, batches, seed)

        winners.append(winner)
        networks.append(network)
        reported.append(trace.reported())
        trained += trace.networks
    return Teams(
        float(right.mean()),
        wilson_interval(right.sum(), len(y)),
        right,
        Candidates.join(winners),
        Networks.join(networks),
        np.array(reported),
        trained,
    )


def without_search(X, y, folds, rng, seed=0):
    """Right or wrong for every row for the network without a search, judged like the teams."""
    right = np.zeros(len(y), dtype=bool)
    candidate = no_search(X.shape[1])
    for f in range(folds.max() + 1):
        inside = folds != f
        # The other folds, renumbered 0 to 3, balance the minibatches.
        _, inner = np.unique(folds[inside], return_inverse=True)
        batches = minibatches(inner, candidate.epochs[0], rng)
        _, right[~inside] = _train_and_judge(X, y, inside, candidate, batches, seed)
    return right
