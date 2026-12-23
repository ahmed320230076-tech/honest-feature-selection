"""Luck against the number of working rows.

One job is one repeat of one data set, with 50, 100, 200 and 400 working rows. All four sizes
start from the same seeds, so the 50 rows are among the 100 rows, and so on.
"""

import numpy as np

from common import (
    accuracy,
    draw,
    job_rng,
    network_seed,
    plain_network,
    team_truths,
    truth_on_new_rows,
)
from honestsearch.scores import teams
from honestsearch.search import genetic_search
from honestsearch.validate import minibatches, stratified_folds
from main import EPOCHS, FULL, QUICK

NAME, TAG = "patients", 2
FILES = {"patients.csv": "data rows repeat method own truth".split()}
DATA_SETS = ("cancer", "coins")
ROWS = (50, 100, 200, 400)
REPEATS, QUICK_REPEATS = 30, 2


def jobs(quick):
    repeats = QUICK_REPEATS if quick else REPEATS
    return [(name, repeat) for name in DATA_SETS for repeat in range(repeats)]


def run(data_name, repeat, quick):
    size = QUICK if quick else FULL  # the same searches as in the main experiment
    seeds = job_rng(TAG, data_name, repeat).integers(2**63, size=4)
    seed = network_seed(repeat)
    rows = []
    for count in ROWS:
        data_rng, fold_rng, genetic_rng, team_rng = (np.random.default_rng(s) for s in seeds)
        d = draw(data_name, data_rng, rows=count)
        folds = stratified_folds(d.y, fold_rng)
        batches = minibatches(folds, EPOCHS, fold_rng)

        own, truth, _, _ = plain_network(d, folds, batches, seed)
        trace = genetic_search(
            d.X, d.y, folds, batches, genetic_rng, size.generations, size.population, seed=seed
        )
        winner = trace.candidates.take([trace.best()])
        winner_truth = accuracy(truth_on_new_rows(d, winner, batches, seed)[:, 0], d.y_new)
        found = teams(
            d.X, d.y, folds, team_rng, size.team_generations, size.team_population, seed=seed
        )
        vote, one = team_truths(d, found)

        for method, own_score, true_score in (
            ("plain", own, truth),
            ("genetic", trace.reported(), winner_truth),
            ("teams", found.score, vote),
            ("teams_one", found.score, one),
        ):
            rows.append((data_name, count, repeat, method, own_score, true_score))
    return {"patients.csv": rows}
