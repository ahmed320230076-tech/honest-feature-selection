"""The wide network against the textbook network, and the textbook network against calculus."""

import numpy as np
import pytest

from honestsearch.networks import (
    ACTIVATIONS,
    Candidates,
    gradients,
    log_loss,
    start_networks,
    train,
    train_one,
)


def mixed_population(n_features=6):
    """Twelve candidates with every activation and different sizes, rates and epochs."""
    rng = np.random.default_rng(3)
    count = 12
    features = rng.random((count, n_features)) < 0.5
    features[np.arange(count), rng.integers(n_features, size=count)] = True
    return Candidates(
        features,
        rng.choice([1, 4, 8, 16], count),
        rng.choice([0.03, 0.3, 1.0], count),
        np.array(ACTIVATIONS)[np.arange(count) % 3],
        rng.choice([3, 10, 20], count),
    )


def test_together_equals_alone(table):
    X, y, folds, batches = table
    candidates = mixed_population()
    learn = (folds[:, None] != np.arange(len(candidates)) % 5).astype(float)
    together = train(X, y, candidates, learn, batches, seed=7, dtype=np.float64)
    probability = together.probability(X)
    for p in range(len(candidates)):
        alone = train_one(X, y, candidates.take([p]), learn[:, p], batches, seed=7)
        np.testing.assert_allclose(probability[:, p], alone.probability(X)[:, 0], atol=1e-9)
        column = together.starts[p]
        columns = slice(column, column + candidates.units[p])
        np.testing.assert_allclose(together.weights[:, columns], alone.weights, atol=1e-9)


def test_float32_gives_the_same_answers(table):
    X, y, folds, batches = table
    candidates = mixed_population()
    learn = np.repeat((folds != 0)[:, None], len(candidates), axis=1)
    single = train(X, y, candidates, learn, batches, dtype=np.float32).probability(X)
    double = train(X, y, candidates, learn, batches, dtype=np.float64).probability(X)
    np.testing.assert_array_equal(single > 0.5, double > 0.5)
    np.testing.assert_allclose(single, double, atol=1e-3)


def test_start_values_depend_on_seed_feature_and_unit_only():
    candidates = mixed_population()
    all_of_them = start_networks(candidates, 6, seed=5, dtype=np.float64)
    table = np.random.default_rng([5, 1]).standard_normal((6, 64))
    for p in range(len(candidates)):
        units, chosen = candidates.units[p], candidates.features[p]
        column = all_of_them.starts[p]
        W = all_of_them.weights[:, column : column + units]
        # Normal values times sqrt(2 / number of chosen features), zero for the others.
        expected = table[:, :units] * np.sqrt(2 / chosen.sum()) * chosen[:, None]
        np.testing.assert_allclose(W, expected)
    other_seed = start_networks(candidates, 6, seed=6, dtype=np.float64)
    assert not np.allclose(all_of_them.weights, other_seed.weights)
    assert not all_of_them.bias.any() and not all_of_them.output_bias.any()


@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_backpropagation_against_finite_differences(activation):
    rng = np.random.default_rng(2)
    X = rng.standard_normal((11, 3))
    y = rng.integers(2, size=11).astype(float)
    parameters = [rng.standard_normal(shape) for shape in [(3, 4), (4,), (4,), ()]]
    parameters = [np.array(p) for p in parameters]
    computed = gradients(X, y, *parameters, activation)
    step = 1e-6
    for parameter, gradient in zip(parameters, computed):
        for index in np.ndindex(parameter.shape):
            kept = parameter[index]
            parameter[index] = kept + step
            up = log_loss(X, y, *parameters, activation)
            parameter[index] = kept - step
            down = log_loss(X, y, *parameters, activation)
            parameter[index] = kept
            assert np.asarray(gradient)[index] == pytest.approx((up - down) / (2 * step), abs=1e-6)


def test_joined_and_rescaled_networks_give_the_same_answers(table):
    X, y, folds, batches = table
    candidates = mixed_population()
    learn = np.ones((len(y), len(candidates)))
    networks = train(X, y, candidates, learn, batches, dtype=np.float64)
    mean, sd = np.arange(6.0), np.arange(1.0, 7.0)
    raw = X * sd + mean
    np.testing.assert_allclose(
        networks.rescaled(mean, sd).probability(raw), networks.probability(X)
    )


def test_wrong_input_is_refused(table):
    X, y, _, batches = table
    candidates = mixed_population()
    with pytest.raises(ValueError, match="one column for each network"):
        train(X, y, candidates, np.ones((len(y), 2)), batches)
    with pytest.raises(ValueError, match="fewer epochs"):
        train(X, y, candidates, np.ones((len(y), len(candidates))), batches[:2])
    candidates.features[0] = False
    with pytest.raises(ValueError, match="at least one feature"):
        start_networks(candidates, 6, 0, np.float32)


def test_output_start_values_are_scaled_by_the_number_of_units():
    candidates = mixed_population()
    networks = start_networks(candidates, 6, seed=5, dtype=np.float64)
    table = np.random.default_rng([5, 2]).standard_normal(64)
    for p, units in enumerate(candidates.units):
        column = networks.starts[p]
        expected = table[:units] * np.sqrt(2 / units)
        np.testing.assert_allclose(networks.output[column : column + units], expected)


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_start_values_are_not_the_numbers_that_drew_the_data(seed):
    """default_rng([seed, 0]) is default_rng(seed), which draws the data and the folds."""
    start = start_networks(mixed_population(), 6, seed, np.float64)
    data_stream = np.random.default_rng(seed)
    first_numbers = data_stream.standard_normal((6, 64))
    p = int(np.argmax(mixed_population().units))  # 16 units
    candidates = mixed_population()
    column, units = start.starts[p], candidates.units[p]
    unscaled = start.weights[:, column : column + units] / np.sqrt(2 / candidates.features[p].sum())
    chosen = candidates.features[p]
    assert not np.allclose(unscaled[chosen], first_numbers[chosen, :units])
