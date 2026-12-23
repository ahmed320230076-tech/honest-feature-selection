"""The main experiment: what every way of choosing a network says about itself, and the truth.

One job is one repeat of one data set. The data set, the folds, the minibatches and the start
values are drawn once, and every method in the repeat uses them: the comparisons are paired.
"""

from dataclasses import dataclass

import numpy as np

from common import (
    DATA,
    accuracy,
    draw,
    job_rng,
    network_seed,
    plain_network,
    team_truths,
    truth_on_new_rows,
    without_one_fold,
)
from honestsearch.networks import Candidates
from honestsearch.scores import (
    bootstrap_corrected,
    sign_test,
    teams,
    tibshirani_corrected,
    wilson_interval,
    without_search,
)
from honestsearch.search import genetic_search, random_search
from honestsearch.validate import minibatches, stratified_folds

NAME, TAG = "main", 1
FILES = {
    "main.csv": "data repeat method networks features own low high truth".split(),
    "main_path.csv": "data repeat search candidates reported truth".split(),
    "main_features.csv": "data repeat method features".split(),
    "main_verdict.csv": "data repeat only_search only_plain p verdict".split(),
}
EPOCHS = 100  # of the plain network; a search uses the first 10, 20 or 40 of them


@dataclass(frozen=True)
class Size:
    repeats: int
    generations: int  # of the genetic search, and of a team with the full budget
    population: int  # candidates in one generation of those
    team_generations: int
    team_population: int
    full_repeats: int  # repeats that also run the teams with the full budget


# Candidates: 25 x 40 = 1,000 for one search, 10 x 25 = 250 for each team (the same 5,000
# networks), 1,000 for each team with the full budget.
FULL = Size(100, 25, 40, 10, 25, 40)
QUICK = Size(2, 2, 50, 1, 25, 2)  # a tenth: 100 candidates


def jobs(quick):
    size = QUICK if quick else FULL
    return [(name, repeat) for name in DATA for repeat in range(size.repeats)]


def run(data_name, repeat, quick):
    size = QUICK if quick else FULL
    rng = job_rng(TAG, data_name, repeat)
    data_rng, fold_rng, genetic_rng, random_rng, judge_rng = rng.spawn(5)
    # Seeds, not generators, where two methods must get the same draws.
    team_seed, bootstrap_seed = rng.integers(2**63, size=2)
    seed = network_seed(repeat)

    d = draw(data_name, data_rng)
    folds = stratified_folds(d.y, fold_rng)
    batches = minibatches(folds, EPOCHS, fold_rng)

    rows = plain_rows(d, folds, batches, seed)
    path, features = [], []

    count = size.generations * size.population
    genetic = genetic_search(
        d.X, d.y, folds, batches, genetic_rng, size.generations, size.population, seed=seed
    )
    at_random = random_search(
        d.X, d.y, folds, batches, random_rng, count, seed=seed, block=size.population
    )
    for search, trace in (("genetic", genetic), ("random", at_random)):
        checkpoints = range(size.population, count + 1, size.population)
        bootstrap = bootstrap_corrected(trace, np.random.default_rng(bootstrap_seed))
        more_rows, more_path = search_rows(
            search, trace, d, folds, batches, seed, checkpoints, bootstrap
        )
        rows += more_rows
        path += more_path
        features.append((search, numbers_of(trace.candidates.features[trace.best()])))

    # The same generator twice: both kinds of teams get the same inner folds and minibatches.
    found = teams(
        d.X,
        d.y,
        folds,
        np.random.default_rng(team_seed),
        size.team_generations,
        size.team_population,
        seed=seed,
    )
    rows += team_rows("teams", found, d)
    for f, mask in enumerate(found.winners.features):
        features.append((f"team {f + 1}", numbers_of(mask)))

    if repeat < size.full_repeats:
        full = teams(
            d.X,
            d.y,
            folds,
            np.random.default_rng(team_seed),
            size.generations,
            size.population,
            seed=seed,
        )
        rows += team_rows("teams_full", full, d)

    key = (data_name, repeat)
    return {
        "main.csv": [(*key, *row) for row in rows],
        "main_path.csv": [(*key, *row) for row in path],
        "main_features.csv": [(*key, *row) for row in features],
        "main_verdict.csv": [(*key, *verdict(d, found, folds, judge_rng, seed))],
    }


def interval(share, rows):
    """The usual 95% interval around a share of `rows` rows."""
    return wilson_interval(round(share * rows), rows)


def plain_rows(d, folds, batches, seed):
    """method, networks, features, own, low, high, truth for the network without a search."""
    own, truth, truth_one, truth_vote = plain_network(d, folds, batches, seed)
    low, high = interval(own, len(d.y))
    features = d.X.shape[1]
    return [
        (method, 0, features, own, low, high, value)
        for method, value in (("plain", truth), ("plain_one", truth_one), ("plain_x5", truth_vote))
    ]


def best_different(trace, count=5):
    """Numbers of the `count` fittest candidates that differ in features or settings."""
    c = trace.candidates
    chosen, seen = [], set()
    for i in np.argsort(-trace.fitness, kind="stable"):
        key = (c.features[i].tobytes(), c.units[i], c.rate[i], c.activation[i], c.epochs[i])
        if key not in seen:
            seen.add(key)
            chosen.append(i)
        if len(chosen) == count:
            break
    return chosen


def search_rows(search, trace, d, folds, batches, seed, checkpoints, bootstrap):
    """The rows of one search in main.csv and in main_path.csv."""
    so_far = trace.candidates.take([trace.best(first) for first in checkpoints])
    winner = trace.candidates.take([trace.best()])
    top = trace.candidates.take(best_different(trace))

    # Everything that has to be trained again, in one go: the best so far at every checkpoint and
    # the best five on all working rows, and the winner five times, each time without one fold.
    everyone = Candidates.join([so_far, top, *[winner] * 5])
    learn = np.ones((len(d.y), len(everyone)))
    learn[:, -5:] = without_one_fold(folds)
    new = truth_on_new_rows(d, everyone, batches, seed, learn)

    truth_so_far = accuracy(new[:, : len(so_far)], d.y_new)
    truth_top = accuracy(new[:, len(so_far) : -5].mean(axis=1), d.y_new)
    truth_five = accuracy(new[:, -5:].mean(axis=1), d.y_new)
    truth = truth_so_far[-1]  # the last checkpoint is the winner of the whole search

    own = trace.reported()
    low, high = interval(own, len(d.y))
    trained, features = trace.networks, int(winner.features.sum())
    rows = [
        (search, trained, features, own, low, high, truth),
        (f"{search}_x5", trained, features, own, low, high, truth_five),
        (f"{search}_top5", trained, features, own, low, high, truth_top),
        # The corrections give a score, not a new network, and no interval.
        (f"{search}_bootstrap", trained, features, bootstrap, None, None, truth),
        (f"{search}_tibshirani", trained, features, tibshirani_corrected(trace, folds), None, None,
         truth),
    ]  # fmt: skip
    path = [
        (search, first, trace.reported(first), value)
        for first, value in zip(checkpoints, truth_so_far)
    ]
    return rows, path


def team_rows(name, found, d):
    """The honest score, once with the truth of the vote and once with the truth of one team."""
    vote, one = team_truths(d, found)
    features = found.winners.features.sum(axis=1).mean()
    low, high = found.interval
    return [
        (name, found.trained, features, found.score, low, high, vote),
        (f"{name}_one", found.trained, features, found.score, low, high, one),
    ]


def numbers_of(mask):
    """The chosen features as numbers separated by spaces."""
    return " ".join(str(j) for j in np.flatnonzero(mask))


def verdict(d, found, folds, rng, seed):
    """What the command line tool would say: the teams against the plain network, same folds."""
    plain_right = without_search(d.X, d.y, folds, rng, seed)
    only_search, only_plain, p = sign_test(found.right, plain_right)
    if p >= 0.05:
        word = "unclear"
    elif only_search > only_plain:
        word = "better"
    else:
        word = "worse"
    return only_search, only_plain, p, word
