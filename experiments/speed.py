"""Training many networks as one wide network, against one at a time.

This experiment runs alone at the end, in one process: it measures time. One job is one
measurement, with its own candidates; both ways train exactly the same networks.
"""

from time import perf_counter

import numpy as np

from common import draw, job_rng, network_seed
from honestsearch.networks import train, train_one
from honestsearch.search import Space
from honestsearch.validate import minibatches, stratified_folds

NAME, TAG = "speed", 6
FILES = {"speed.csv": "networks measurement together one_at_a_time".split()}
COUNTS, QUICK_COUNTS = (1, 5, 50, 200, 1000), (1, 5, 20)
MEASUREMENTS, QUICK_MEASUREMENTS = 5, 2


def jobs(quick):
    return [("cancer", m) for m in range(QUICK_MEASUREMENTS if quick else MEASUREMENTS)]


def seconds(work, *arguments):
    start = perf_counter()
    work(*arguments)
    return perf_counter() - start


def one_at_a_time(X, y, candidates, learn, batches, seed):
    """The same networks as train(), with its number type, one after the other."""
    for p in range(len(candidates)):
        train_one(X, y, candidates.take([p]), learn[:, p], batches, seed, np.float32)


def run(data_name, repeat, quick):
    """speed.csv holds milliseconds for each network."""
    counts = QUICK_COUNTS if quick else COUNTS
    data_rng, fold_rng, candidate_rng = job_rng(TAG, data_name, repeat).spawn(3)
    d = draw(data_name, data_rng)
    folds = stratified_folds(d.y, fold_rng)
    space = Space()
    batches = minibatches(folds, max(space.epochs), fold_rng)
    candidates = space.candidates(*space.draw(candidate_rng, max(counts), d.X.shape[1]))
    everything = np.ones((len(d.y), max(counts)))
    seed = network_seed(repeat)

    rows = []
    for count in counts:
        work = (d.X, d.y, candidates.take(slice(count)), everything[:, :count], batches, seed)
        together = seconds(train, *work)
        alone = seconds(one_at_a_time, *work)
        rows.append((count, repeat, 1000 * together / count, 1000 * alone / count))
    return {"speed.csv": rows}
