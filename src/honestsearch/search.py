"""Two ways to search for features and settings: at random, and with a genetic algorithm."""

from dataclasses import dataclass

import numpy as np

from .networks import ACTIVATIONS, Candidates
from .validate import cross_validate

PENALTY = 0.002  # fitness lost for every feature used
CROSSOVER = 0.8  # chance that a child mixes two parents
FLIP = 0.05  # chance for each feature to be switched on or off
REDRAW = 0.2  # chance for each setting to be drawn again
TOURNAMENT = 3
ELITE = 2  # the best so far stay possible parents


@dataclass(frozen=True)
class Space:
    """The settings a search may choose from. Features are chosen freely besides them."""

    units: tuple = (4, 8, 16)
    rates: tuple = (0.01, 0.03, 0.1, 0.3, 1.0)
    activations: tuple = ACTIVATIONS
    epochs: tuple = (10, 20, 40)

    @property
    def sizes(self):
        return np.array([len(self.units), len(self.rates), len(self.activations), len(self.epochs)])

    def candidates(self, features, genes):
        """genes: (candidates, 4), for each setting the number of the chosen value."""
        return Candidates(
            features,
            np.array(self.units)[genes[:, 0]],
            np.array(self.rates)[genes[:, 1]],
            np.array(self.activations)[genes[:, 2]],
            np.array(self.epochs)[genes[:, 3]],
        )

    def draw(self, rng, count, n_features):
        """Random features and genes. Each candidate has its own share of features, 10 to 90%."""
        share = rng.uniform(0.1, 0.9, size=(count, 1))
        features = _at_least_one(rng.random((count, n_features)) < share, rng)
        genes = rng.integers(self.sizes, size=(count, 4))
        return features, genes


def no_search(n_features):
    """The network the notebook starts with: all features, 16 relu units, rate 0.05, 100 epochs."""
    return Candidates(
        np.ones((1, n_features), dtype=bool),
        np.array([16]),
        np.array([0.05]),
        np.array(["relu"]),
        np.array([100]),
    )


def fitness_of(right, rows, features, penalty=PENALTY):
    """accuracy - penalty * number of features, so that equal fitness gives equal numbers.

    right: how many of `rows` rows each candidate gets right, (..., candidates).
    features: (candidates, features).

    As two floating point terms, 61/150 - 0.01 and 64/150 - 0.03 differ in the last digit, and the
    later candidate would win a tie. Over one denominator the top is a whole number.
    """
    if not penalty:
        return right / rows
    rows_per_feature = round(1 / penalty)  # 500 rows: one more right answer pays for one feature
    return (rows_per_feature * right - rows * features.sum(axis=1)) / (rows_per_feature * rows)


@dataclass
class Trace:
    """Everything a search tried, in the order tried."""

    candidates: Candidates
    right: np.ndarray  # (rows, candidates), True where the out-of-fold answer is right
    fitness: np.ndarray
    networks: int  # networks trained

    def best(self, first=None):
        """Number of the fittest among the first `first` candidates; a tie goes to the earlier."""
        return int(np.argmax(self.fitness[:first]))

    def reported(self, first=None):
        """Cross-validated accuracy of the winner: the number a search shows."""
        return float(self.right[:, self.best(first)].mean())


def _at_least_one(features, rng):
    """Give every candidate without a feature one random feature."""
    spare = rng.integers(features.shape[1], size=len(features))
    empty = ~features.any(axis=1)
    features[empty, spare[empty]] = True
    return features


def _evaluate(X, y, candidates, folds, batches, seed):
    """Right or wrong for every row and candidate, and the number of networks it took."""
    probability = cross_validate(X, y, candidates, folds, batches, seed)
    right = (probability > 0.5) == (y[:, None] > 0.5)
    return right, len(candidates) * (folds.max() + 1)


def _trace(candidates, results, penalty=PENALTY):
    right = np.concatenate([right for right, _ in results], axis=1)
    fitness = fitness_of(right.sum(axis=0), len(right), candidates.features, penalty)
    return Trace(candidates, right, fitness, int(sum(count for _, count in results)))


def random_search(X, y, folds, batches, rng, count=1000, space=None, seed=0, block=40) -> Trace:
    """Try `count` random candidates. `block` of them are trained at a time."""
    space = space or Space()
    candidates = space.candidates(*space.draw(rng, count, X.shape[1]))
    results = [
        _evaluate(X, y, candidates.take(slice(i, i + block)), folds, batches, seed)
        for i in range(0, count, block)
    ]
    return _trace(candidates, results)


def parent_pool(fitness, size):
    """Who may be a parent: the last `size` candidates and the ELITE best so far, fittest first."""
    best_so_far = np.argsort(-fitness, kind="stable")[:ELITE]
    last = np.arange(len(fitness) - size, len(fitness))
    pool = np.union1d(last, best_so_far)  # sorted by number, without doubles
    return pool[np.argsort(-fitness[pool], kind="stable")]


def breed(rng, features, genes, pool, count, space):
    """`count` children. `pool` lists the possible parents, fittest first."""
    # A tournament of three: the pool is sorted, so of three random places in it the smallest
    # number is the fittest of the three.
    mother, father = pool[rng.integers(len(pool), size=(2, count, TOURNAMENT)).min(axis=2)]
    cross = rng.random(count) < CROSSOVER
    # Uniform crossover: each feature, and then each setting, comes from either parent.
    feature_of_father = cross[:, None] & (rng.random((count, features.shape[1])) < 0.5)
    child = np.where(feature_of_father, features[father], features[mother])
    gene_of_father = cross[:, None] & (rng.random((count, 4)) < 0.5)
    child_genes = np.where(gene_of_father, genes[father], genes[mother])

    child = child ^ (rng.random(child.shape) < FLIP)
    redraw = rng.random(child_genes.shape) < REDRAW
    child_genes = np.where(redraw, rng.integers(space.sizes, size=child_genes.shape), child_genes)
    return _at_least_one(child, rng), child_genes


def breed_new(rng, features, genes, pool, count, space, rounds=100):
    """`count` children that differ from each other and from everything tried before.

    Training an old candidate again teaches nothing, so a repeat is bred again. A table with very
    few features has fewer candidates than a search asks for: after `rounds` tries the rest are
    repeats.
    """
    tried = {f.tobytes() + g.tobytes() for f, g in zip(features, genes)}
    children, child_genes = [], []
    for _ in range(rounds):
        for child, gene in zip(*breed(rng, features, genes, pool, count - len(children), space)):
            key = child.tobytes() + gene.tobytes()
            if key not in tried:
                tried.add(key)
                children.append(child)
                child_genes.append(gene)
        if len(children) == count:
            return np.array(children), np.array(child_genes)
    repeats, repeat_genes = breed(rng, features, genes, pool, count - len(children), space)
    return np.array([*children, *repeats]), np.array([*child_genes, *repeat_genes])


def genetic_search(
    X, y, folds, batches, rng, generations=25, size=40, space=None, seed=0, penalty=PENALTY
) -> Trace:
    """`generations` of `size` candidates, each generation bred from the ones before."""
    space = space or Space()
    features, genes = space.draw(rng, size, X.shape[1])
    results = [_evaluate(X, y, space.candidates(features, genes), folds, batches, seed)]
    for _ in range(generations - 1):
        trace = _trace(space.candidates(features, genes), results, penalty)
        pool = parent_pool(trace.fitness, size)
        children, child_genes = breed_new(rng, features, genes, pool, size, space)
        new = space.candidates(children, child_genes)
        results.append(_evaluate(X, y, new, folds, batches, seed))
        features = np.concatenate([features, children])
        genes = np.concatenate([genes, child_genes])
    return _trace(space.candidates(features, genes), results, penalty)
