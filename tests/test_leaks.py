"""The heart of the project: what may not be seen must not change anything, bit for bit."""

import numpy as np
import pytest

from honestsearch import data, scores
from honestsearch.networks import Candidates, train, train_one
from honestsearch.search import Space
from honestsearch.validate import cross_validate, scale, scaling


def some_candidates():
    features = np.array([[1, 1, 0, 1, 0, 0], [1, 0, 1, 1, 1, 1], [0, 1, 1, 0, 1, 1]], dtype=bool)
    return Candidates(
        features,
        np.array([4, 8, 16]),
        np.array([0.3, 0.1, 1.0]),
        np.array(["relu", "tanh", "sigmoid"]),
        np.array([10, 20, 20]),
    )


def spoil(X, y, rows):
    """Other values and the opposite labels in the given rows."""
    X, y = X.copy(), y.copy()
    X[rows] = 50 * np.random.default_rng(9).standard_normal(X[rows].shape) + 7
    y[rows] = 1 - y[rows]
    return X, y


def assert_same_networks(first, second):
    for name, values in vars(first).items():
        np.testing.assert_array_equal(values, getattr(second, name), err_msg=name)


def test_network_ignores_rows_it_may_not_learn_from(table):
    X, y, folds, batches = table
    candidates = some_candidates()
    learn = np.repeat((folds != 2)[:, None], 3, axis=1)
    X_spoiled, y_spoiled = spoil(X, y, folds == 2)
    assert_same_networks(
        train(X, y, candidates, learn, batches),
        train(X_spoiled, y_spoiled, candidates, learn, batches),
    )
    assert_same_networks(
        train_one(X, y, candidates.take([1]), folds != 2, batches),
        train_one(X_spoiled, y_spoiled, candidates.take([1]), folds != 2, batches),
    )


def test_learn_matrix_is_per_network(table):
    X, y, folds, batches = table
    candidates = some_candidates()
    learn = folds[:, None] != np.arange(3)  # network p may not see fold p
    before = train(X, y, candidates, learn, batches).probability(X)
    after = train(*spoil(X, y, folds == 1), candidates, learn, batches).probability(X)
    other_rows = folds != 1
    np.testing.assert_array_equal(before[other_rows, 1], after[other_rows, 1])
    assert not np.array_equal(before[other_rows, 0], after[other_rows, 0])


def test_out_of_fold_answers_do_not_depend_on_the_labels_of_their_fold(table):
    X, y, folds, batches = table
    candidates = some_candidates()
    before = cross_validate(X, y, candidates, folds, batches)
    for f in range(5):
        flipped = np.where(folds == f, 1 - y, y)
        after = cross_validate(X, flipped, candidates, folds, batches)
        np.testing.assert_array_equal(before[folds == f], after[folds == f])
        assert not np.array_equal(before[folds != f], after[folds != f])


def test_new_rows_do_not_influence_the_preparation():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((80, 3))
    y = rng.integers(2, size=80)
    order = np.random.default_rng(0).permutation(80)
    changed = X.copy()
    changed[order[30:]] = 100 + 10 * changed[order[30:]]
    names, classes = ["a", "b", "c"], ("no", "yes")
    first = data._split(X, y, 30, np.random.default_rng(0), names, classes)
    second = data._split(changed, y, 30, np.random.default_rng(0), names, classes)
    np.testing.assert_array_equal(first.X, second.X)
    np.testing.assert_allclose(first.X.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(first.X.std(axis=0), 1)
    assert not np.allclose(first.X_new, second.X_new)


def test_constant_column():
    X = np.column_stack([np.full(10, 0.1), np.arange(10.0)])
    mean, sd = scaling(X)
    assert sd[0] == 1
    np.testing.assert_allclose((X - mean)[:, 0] / sd[0], 0, atol=1e-15)


def run_teams(X, y, folds):
    space = Space(epochs=(5, 10))
    rng = np.random.default_rng(11)
    return scores.teams(X, y, folds, rng, generations=3, size=8, space=space)


def test_a_whole_team_never_sees_its_fold(table):
    X, y, folds, _ = table
    before = run_teams(X, y, folds)
    for f in (0, 3):
        after = run_teams(*spoil(X, y, folds == f), folds)
        assert_same_networks(before.winners.take([f]), after.winners.take([f]))
        assert before.reported[f] == after.reported[f]
        columns = np.repeat(np.arange(5), before.networks.units) == f
        other = np.repeat(np.arange(5), after.networks.units) == f
        np.testing.assert_array_equal(
            before.networks.weights[:, columns], after.networks.weights[:, other]
        )
        np.testing.assert_array_equal(
            before.networks.probability(X)[:, f], after.networks.probability(X)[:, f]
        )
        # The other teams did see the fold.
        assert not np.array_equal(before.reported, after.reported)


@pytest.mark.parametrize("judge", [run_teams, scores.without_search])
def test_judges_scale_with_their_own_rows(table, monkeypatch, judge):
    X, y, folds, _ = table
    X = X * 3 + 5  # so that unscaled or wrongly scaled rows are easy to see
    seen = []
    real_train = scores.train

    def spy(inputs, *arguments, **options):
        seen.append(inputs)
        return real_train(inputs, *arguments, **options)

    monkeypatch.setattr(scores, "train", spy)
    if judge is scores.without_search:
        judge(X, y, folds, np.random.default_rng(0))
    else:
        judge(X, y, folds)
    assert len(seen) == 5
    for f, inputs in enumerate(seen):
        assert len(inputs) == (folds != f).sum()
        np.testing.assert_allclose(inputs.mean(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(inputs.std(axis=0), 1)


def test_without_search_answers_do_not_depend_on_the_labels_of_their_fold(table):
    X, y, folds, _ = table
    before = scores.without_search(X, y, folds, np.random.default_rng(0))
    for f in (1, 4):
        flipped = np.where(folds == f, 1 - y, y)
        after = scores.without_search(X, flipped, folds, np.random.default_rng(0))
        # The same answers, so right and wrong change places.
        np.testing.assert_array_equal(after[folds == f], ~before[folds == f])


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("size", [1e-200, 1.0, 1e160])
def test_scaling_does_not_depend_on_the_unit(size):
    X = np.random.default_rng(0).standard_normal((50, 3))
    expected = scale(X, X.mean(axis=0), X.std(axis=0))
    np.testing.assert_allclose(scale(X * size, *scaling(X * size)), expected)


def test_scaling_gives_the_plain_mean_and_deviation_to_the_last_bit():
    X = np.random.default_rng(0).standard_normal((50, 3)) * [1, 1000, 0.001] + [0, 7, -5]
    mean, sd = scaling(X)
    np.testing.assert_array_equal(mean, X.mean(axis=0))
    np.testing.assert_array_equal(sd, X.std(axis=0))
