"""Does the search lose on real data only because every feature costs it 0.2 points?

The genetic search of the main experiment once more, without that penalty. Rows, folds, minibatches,
start values and the random numbers of the search are those of main.py, so report.py can compare the
two repeat by repeat.
"""

from common import accuracy, draw, job_rng, network_seed, truth_on_new_rows
from honestsearch.search import genetic_search
from honestsearch.validate import minibatches, stratified_folds
from main import EPOCHS, FULL, QUICK, TAG

NAME = "penalty"
FILES = {"penalty.csv": "data repeat features own truth".split()}
DATA_SETS = ("cancer", "digits")  # where the search is not better than no search


def jobs(quick):
    size = QUICK if quick else FULL
    return [(name, repeat) for name in DATA_SETS for repeat in range(size.repeats)]


def run(data_name, repeat, quick, penalty=0):
    size = QUICK if quick else FULL
    data_rng, fold_rng, genetic_rng = job_rng(TAG, data_name, repeat).spawn(3)
    seed = network_seed(repeat)
    d = draw(data_name, data_rng)
    folds = stratified_folds(d.y, fold_rng)
    batches = minibatches(folds, EPOCHS, fold_rng)

    trace = genetic_search(
        d.X,
        d.y,
        folds,
        batches,
        genetic_rng,
        size.generations,
        size.population,
        seed=seed,
        penalty=penalty,
    )
    winner = trace.candidates.take([trace.best()])
    truth = accuracy(truth_on_new_rows(d, winner, batches, seed), d.y_new)[0]
    features = int(winner.features.sum())
    return {"penalty.csv": [(data_name, repeat, features, trace.reported(), truth)]}
