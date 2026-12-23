"""Gradient descent against evolution: the count of the work, and both must learn."""

import numpy as np
import pytest

from honestsearch import evolve
from honestsearch.networks import log_loss


def test_population_loss_is_the_loss_of_each_network(table):
    X, y, _, _ = table
    population = np.random.default_rng(0).standard_normal((5, 6 * 4 + 2 * 4 + 1))
    for activation in ("relu", "tanh", "sigmoid"):
        together = evolve.population_loss(X, y, population, 4, activation)
        for vector, loss in zip(population, together):
            W, b, v, c = evolve._unpack(vector, 6, 4)
            assert loss == pytest.approx(log_loss(X, y, W, b, v, c, activation))


def test_work_and_learning(table):
    X, y, _, _ = table
    descent = evolve.gradient_descent(X, y, units=8, epochs=30)
    np.testing.assert_array_equal(descent.work, 2 * np.arange(31))  # forwards and backwards
    evolved = evolve.evolution(X, y, units=8, generations=30)
    np.testing.assert_array_equal(evolved.work, 60 * np.arange(1, 31))  # forwards only
    for curve in (descent, evolved):
        assert curve.loss[-1] < 0.75 * curve.loss[0]
    # The best four survive, so the best loss can never get worse.
    assert np.all(np.diff(evolved.loss) <= 1e-12)


def test_the_loss_of_the_weights_shown_is_the_loss_in_the_curve(table):
    X, y, _, _ = table
    seen = []

    def watch(work, W, b, v, c):
        seen.append((work, log_loss(X, y, W, b, v, c, "tanh")))

    for train in (evolve.gradient_descent, evolve.evolution):
        seen.clear()
        curve = train(X, y, 4, 12, activation="tanh", watch=watch)
        works, losses = zip(*seen)
        np.testing.assert_array_equal(works, curve.work)
        np.testing.assert_allclose(losses, curve.loss)


def test_evolution_starts_with_the_network_of_gradient_descent(table):
    X, y, _, _ = table
    descent = evolve.gradient_descent(X, y, units=8, epochs=0, seed=3)
    only_that_one = evolve.evolution(X, y, 8, generations=1, population=1, elite=1, seed=3)
    assert only_that_one.loss[0] == pytest.approx(descent.loss[0])


def test_the_mutations_get_smaller(table):
    X, y, _, _ = table
    normal = evolve.evolution(X, y, units=4, generations=20)
    decaying = evolve.evolution(X, y, units=4, generations=20, decay=0.99)
    steady = evolve.evolution(X, y, units=4, generations=20, decay=1.0)
    np.testing.assert_array_equal(normal.loss, decaying.loss)
    assert not np.array_equal(normal.loss, steady.loss)


def test_gradient_descent_shuffles_the_rows_in_every_epoch(table, monkeypatch):
    X, y, _, _ = table
    batches = []
    real_gradients = evolve.gradients

    def spy(rows, *arguments):
        batches.append(rows)
        return real_gradients(rows, *arguments)

    monkeypatch.setattr(evolve, "gradients", spy)
    evolve.gradient_descent(X, y, units=4, epochs=2, batch=20)
    first, second = np.concatenate(batches[:3]), np.concatenate(batches[3:])
    assert not np.array_equal(first, X) and not np.array_equal(first, second)
    np.testing.assert_array_equal(np.sort(first, axis=0), np.sort(second, axis=0))
