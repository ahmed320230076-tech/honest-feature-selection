"""What several experiments need: data sets, random generators, the truth, the plain network."""

import numpy as np

from honestsearch import data
from honestsearch.networks import Candidates, train
from honestsearch.search import no_search

# The place of a data set in this list is its number in the seed of a random generator.
DATA = ("cancer", "coins", "digits", "pair")


def job_rng(tag, data_name, repeat):
    """The generator of one job. It depends on nothing else, so neither do the numbers.

    Do not draw from it where the start values of networks could repeat the stream: NumPy ignores
    trailing zeros, so take child generators (spawn) or seeds (integers) from it.
    """
    return np.random.default_rng([tag, DATA.index(data_name), repeat])


def network_seed(repeat):
    """The seed of the start values: they differ between repeats, too."""
    return repeat + 1


def draw(data_name, rng, **options):
    """Working rows and new rows of one data set."""
    return getattr(data, data_name)(rng, **options)


def accuracy(probability, y):
    """Share of right answers. probability: (rows,) gives a number, (rows, k) gives k numbers."""
    truth = y if probability.ndim == 1 else y[:, None]
    return np.mean((probability > 0.5) == (truth > 0.5), axis=0)


def without_one_fold(folds):
    """learn matrix of five networks: network f may learn from every row outside fold f."""
    return folds[:, None] != np.arange(folds.max() + 1)


def plain_network(d, folds, batches, seed):
    """The network without a search: six of them, trained in one go.

    Five learn without one fold each, the sixth learns from all working rows. Returns the
    cross-validated accuracy (its own score) and three truths: of the sixth network, the mean of
    the five, and of the five voting.
    """
    six = Candidates.join([no_search(d.X.shape[1])] * 6)
    learn = np.column_stack([without_one_fold(folds), np.ones(len(d.y))])
    networks = train(d.X, d.y, six, learn, batches, seed)

    out_of_fold = networks.probability(d.X)[np.arange(len(d.y)), folds]
    new = networks.probability(d.X_new)
    five, full = new[:, :5], new[:, 5]
    return (
        accuracy(out_of_fold, d.y),
        accuracy(full, d.y_new),
        accuracy(five, d.y_new).mean(),
        accuracy(five.mean(axis=1), d.y_new),
    )


def truth_on_new_rows(d, candidates, batches, seed, learn=None):
    """Probability on the new rows, (new rows, networks), after learning from the working rows."""
    if learn is None:
        learn = np.ones((len(d.y), len(candidates)))
    return train(d.X, d.y, candidates, learn, batches, seed).probability(d.X_new)


def team_truths(d, teams):
    """Truth of the five winners voting, and the mean truth of the five alone."""
    new = teams.networks.probability(d.X_new)
    return accuracy(new.mean(axis=1), d.y_new), accuracy(new, d.y_new).mean()
