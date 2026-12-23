"""The two searches: what they try, what it costs, and whether breeding helps."""

import numpy as np
import pytest

from honestsearch import data, scores, search, validate
from honestsearch.networks import Candidates, start_networks
from honestsearch.search import Space, breed, genetic_search, parent_pool, random_search
from honestsearch.validate import minibatches, stratified_folds


@pytest.fixture
def counted(monkeypatch):
    """Replace training by nothing at all and count how many networks were asked for."""
    count = []

    def no_training(X, y, candidates, learn, batches, seed=0, dtype=np.float32):
        count.append(len(candidates))
        return start_networks(candidates, X.shape[1], seed, dtype)

    monkeypatch.setattr(validate, "train", no_training)
    monkeypatch.setattr(scores, "train", no_training)
    return count


def test_one_search_and_five_teams_train_as_many_networks(table, counted):
    X, y, folds, batches = table
    rng = np.random.default_rng(0)
    for run in (genetic_search, random_search):
        counted.clear()
        trace = run(X, y, folds, batches, rng)
        assert sum(counted) == trace.networks == 5000
        assert len(trace.candidates) == 1000

    counted.clear()
    result = scores.teams(X, y, folds, rng)
    assert result.trained == 5000
    assert sum(counted) == 5000 + 5  # and each winner once more on all rows of its team

    counted.clear()
    full = scores.teams(X, y, folds, rng, generations=25, size=40)
    assert full.trained == 20000
    assert sum(counted) == 20005


def test_trace(table):
    X, y, folds, batches = table
    space = Space(epochs=(5,))
    trace = genetic_search(X, y, folds, batches, np.random.default_rng(0), 4, 10, space)
    assert trace.right.shape == (60, 40)
    features = trace.candidates.features.sum(axis=1)
    np.testing.assert_allclose(trace.fitness, trace.right.mean(axis=0) - 0.002 * features)
    for first in (None, 10, 25):
        winner = trace.best(first)
        allowed = trace.fitness[:first]
        assert winner == np.flatnonzero(allowed == allowed.max())[0]
        assert trace.reported(first) == trace.right[:, winner].mean()


def test_penalty_decides_between_equally_accurate_candidates():
    features = np.array([[1, 1, 1], [1, 0, 0], [0, 1, 0]], dtype=bool)
    fitness = search.fitness_of(np.array([90, 90, 90]), 100, features)
    np.testing.assert_allclose(fitness, [0.894, 0.898, 0.898])
    assert fitness.argmax() == 1  # fewest features, and the earlier one of the two


def test_without_the_penalty_only_right_answers_count(table):
    features = np.array([[1] * 10, [1] + [0] * 9], dtype=bool)
    right = np.array([91, 90])
    assert search.fitness_of(right, 100, features).argmax() == 1  # 9 features cost 1.8 points
    np.testing.assert_array_equal(search.fitness_of(right, 100, features, 0), [0.91, 0.9])

    X, y, folds, batches = table
    rng, space = np.random.default_rng(0), Space(epochs=(5,))
    trace = genetic_search(X, y, folds, batches, rng, 3, 10, space, penalty=0)
    np.testing.assert_array_equal(trace.fitness, trace.right.mean(axis=0))


def test_first_generation_has_its_own_share_of_features():
    features, genes = Space().draw(np.random.default_rng(0), 2000, 40)
    share = features.mean(axis=1)
    assert features.any(axis=1).all()
    assert share.min() < 0.15 and share.max() > 0.85
    assert np.std(share) > 0.18  # about 0.05 if every candidate had a share of one half
    for column, size in enumerate(Space().sizes):
        assert set(genes[:, column]) == set(range(size))


def test_the_best_so_far_stay_parents():
    fitness = np.zeros(30)
    fitness[[2, 7]] = 0.9, 0.8  # found long ago
    fitness[[25, 21]] = 0.5, 0.4
    pool = parent_pool(fitness, size=10)
    assert list(pool[:4]) == [2, 7, 25, 21]
    assert sorted(pool) == [2, 7, *range(20, 30)]


def test_children():
    rng = np.random.default_rng(0)
    features = np.zeros((10, 20), dtype=bool)
    features[:, :3] = True
    genes = np.zeros((10, 4), dtype=int)
    child, child_genes = breed(rng, features, genes, np.arange(10), 3000, Space())
    assert child.shape == (3000, 20) and child.any(axis=1).all()
    # Parents are all alike, so every difference is a mutation.
    assert np.mean(child != features[0]) == pytest.approx(0.05, abs=0.01)
    assert np.mean(child_genes[:, 1] != 0) == pytest.approx(0.2 * 4 / 5, abs=0.03)


def test_tournament_prefers_the_fitter_parent():
    features = np.eye(10, dtype=bool)  # candidate i uses feature i
    genes = np.zeros((10, 4), dtype=int)
    pool = np.arange(10)[::-1]  # candidate 9 is the fittest, 0 the least fit
    child, _ = breed(np.random.default_rng(0), features, genes, pool, 3000, Space())
    used = child.mean(axis=0)
    assert used[9] > 5 * used[0]


def test_genetic_search_beats_random_search_on_the_pair_data():
    """Same budget, 240 candidates. Only the product of features 3 and 17 decides the class."""
    space = Space(rates=(0.1, 0.3, 1.0), epochs=(20,))
    genetic, at_random, found = [], [], 0
    for seed in range(3):
        rng = np.random.default_rng(seed)
        example = data.pair(rng, new_rows=0)
        folds = stratified_folds(example.y, rng)
        batches = minibatches(folds, 20, rng)
        ga = genetic_search(example.X, example.y, folds, batches, rng, 12, 20, space)
        rs = random_search(example.X, example.y, folds, batches, rng, 240, space, block=20)
        assert ga.networks == rs.networks
        genetic.append(ga.reported())
        at_random.append(rs.reported())
        found += ga.candidates.features[ga.best()][[3, 17]].all()
    assert np.mean(genetic) - np.mean(at_random) > 0.04
    assert found >= 2


def test_a_tie_goes_to_the_candidate_found_first():
    """61/150 - 0.01 and 64/150 - 0.03 are equal, but not as two floating point terms."""
    features = np.arange(15) < np.array([5, 15])[:, None]
    ones = np.ones(2)
    candidates = Candidates(features, ones.astype(int), ones, np.array(["relu"] * 2), ones)
    right = np.arange(150)[:, None] < np.array([61, 64])
    trace = search._trace(candidates, [(right, 10)])
    assert trace.fitness[0] == trace.fitness[1]
    assert trace.best() == 0


def distinct(trace):
    c = trace.candidates
    return len(set(zip(map(bytes, c.features), c.units, c.rate, c.activation, c.epochs)))


def test_genetic_search_never_trains_a_candidate_twice(table, counted):
    X, y, folds, batches = table
    space = Space(epochs=(5,))
    trace = genetic_search(X, y, folds, batches, np.random.default_rng(0), 25, 40, space)
    assert distinct(trace) == len(trace.candidates) == 1000


def test_a_table_with_one_feature_still_gets_its_budget(table, counted):
    """Only 3 x 5 x 3 = 45 candidates exist: the search must repeat, not run for ever."""
    X, y, folds, batches = table
    space = Space(epochs=(5,))
    trace = genetic_search(X[:, :1], y, folds, batches, np.random.default_rng(0), 6, 20, space)
    assert len(trace.candidates) == 120
    assert distinct(trace) == 45


def test_crossover_mixes_features_and_settings(monkeypatch):
    """Without mutation, a child that is not a copy of a parent comes from the crossover."""
    monkeypatch.setattr(search, "FLIP", 0)
    monkeypatch.setattr(search, "REDRAW", 0)
    features = np.arange(200) < 100
    features = np.array([features, ~features])
    genes = np.array([[0, 0, 0, 0], [1, 1, 1, 1]])
    child, child_genes = breed(
        np.random.default_rng(0), features, genes, np.arange(2), 40000, Space()
    )
    mixed_features = child[:, :100].any(axis=1) & child[:, 100:].any(axis=1)
    mixed_genes = (child_genes == 0).any(axis=1) & (child_genes == 1).any(axis=1)
    # The parents differ if one tournament picks the worse of the two (chance 1/8) and the other
    # does not. Four settings from two parents are all alike with chance 2/16.
    parents_differ = 2 * (7 / 8) * (1 / 8)
    assert mixed_features.mean() == pytest.approx(0.8 * parents_differ, abs=0.008)
    assert mixed_genes.mean() == pytest.approx(0.8 * parents_differ * 14 / 16, abs=0.008)


def test_the_settings_are_those_of_the_definition():
    space = Space()
    assert space.units == (4, 8, 16)
    assert space.rates == (0.01, 0.03, 0.1, 0.3, 1.0)
    assert space.activations == ("relu", "tanh", "sigmoid")
    assert space.epochs == (10, 20, 40)
