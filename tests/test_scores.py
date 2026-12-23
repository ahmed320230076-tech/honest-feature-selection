"""Corrections against slow versions written apart from the code; the teams; the tests of shares."""

from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from honestsearch import data, networks, scores
from honestsearch.networks import Candidates
from honestsearch.search import Space, Trace
from honestsearch.validate import stratified_folds


def small_trace(right, counts):
    """A trace made by hand: right (rows, candidates) and the number of features of each."""
    right = np.array(right, dtype=bool)
    features = np.arange(max(counts)) < np.array(counts)[:, None]
    ones = np.ones(len(counts))
    candidates = Candidates(
        features, ones.astype(int), ones, np.array(["relu"] * len(counts)), ones
    )
    fitness = right.mean(axis=0) - 0.002 * np.array(counts)
    return Trace(candidates, right, fitness, 0)


def random_trace():
    rng = np.random.default_rng(0)
    right = rng.random((37, 12)) < rng.uniform(0.4, 0.8, 12)
    return small_trace(right, rng.integers(1, 6, size=12))


def slow_winner(trace, rows, among):
    """The fittest of the first `among` candidates on the given rows, by plain loops."""
    best, best_fitness = None, -np.inf
    for c in range(among):
        accuracy = Fraction(sum(int(trace.right[i, c]) for i in rows), len(rows))
        fitness = accuracy - Fraction(int(trace.candidates.features[c].sum()), 500)
        if fitness > best_fitness:
            best, best_fitness = c, fitness
    return best


@pytest.mark.parametrize("first", [None, 5])
def test_bootstrap_correction_against_a_slow_version(first):
    trace = random_trace()
    n, among = 37, first or 12
    times = np.random.default_rng(5).multinomial(n, np.full(n, 1 / n), size=60)
    values = []
    for draw in times:
        drawn = [i for i in range(n) for _ in range(draw[i])]
        rest = [i for i in range(n) if draw[i] == 0]
        winner = slow_winner(trace, drawn, among)
        values.append(sum(int(trace.right[i, winner]) for i in rest) / len(rest))
    fast = scores.bootstrap_corrected(trace, np.random.default_rng(5), draws=60, first=first)
    assert fast == pytest.approx(np.mean(values))


@pytest.mark.parametrize("first", [None, 5])
def test_tibshirani_correction_against_a_slow_version(first):
    trace = random_trace()
    folds = np.arange(37) % 5
    among = first or 12
    winner = slow_winner(trace, range(37), among)
    luck = 0
    for f in range(5):
        rows = [i for i in range(37) if folds[i] == f]
        here = slow_winner(trace, rows, among)
        gains = [int(trace.right[i, here]) - int(trace.right[i, winner]) for i in rows]
        luck += sum(gains) / len(rows)
    expected = sum(trace.right[:, winner]) / 37 - luck / 5
    assert scores.tibshirani_corrected(trace, folds, first) == pytest.approx(expected)


def test_tibshirani_by_hand():
    # Two folds of four rows. Candidate 0 is right on 3 + 2 = 5 of 8, candidate 1 on 2 + 4 = 6.
    right = np.array([[1, 1], [1, 1], [1, 0], [0, 0], [1, 1], [1, 1], [0, 1], [0, 1]])
    trace = small_trace(right, [1, 1])
    folds = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    # Winner: candidate 1, reported 6/8. Fold 0: candidate 0 is best there, 3/4 against 2/4.
    # Fold 1: candidate 1 itself is best. Luck = (1/4 + 0) / 2 = 0.125.
    assert trace.reported() == 0.75
    assert scores.tibshirani_corrected(trace, folds) == pytest.approx(0.625)


def test_bootstrap_with_one_candidate_is_about_its_accuracy():
    trace = small_trace(np.arange(100)[:, None] < 70, [3])
    value = scores.bootstrap_corrected(trace, np.random.default_rng(0))
    assert value == pytest.approx(0.7, abs=0.01)


def test_wilson_interval():
    # 8 of 10 with z = 1.96, a textbook example: 0.490 to 0.943.
    low, high = scores.wilson_interval(8, 10)
    assert (low, high) == (pytest.approx(0.4902, abs=1e-4), pytest.approx(0.9433, abs=1e-4))
    low, high = scores.wilson_interval(10, 10)
    assert low < 1 and high == pytest.approx(1)


def test_sign_test_counts_all_outcomes():
    first = np.array([1, 1, 1, 1, 1, 1, 0, 1, 0], dtype=bool)
    second = np.array([0, 0, 0, 0, 0, 0, 1, 1, 0], dtype=bool)
    only_first, only_second, p = scores.sign_test(first, second)
    assert (only_first, only_second) == (6, 1)
    # All 2^7 ways to share out 7 rows; count those at least as uneven as 6 to 1.
    uneven = sum(1 for flips in product([0, 1], repeat=7) if abs(2 * sum(flips) - 7) >= 5)
    assert p == pytest.approx(uneven / 2**7)
    assert scores.sign_test(second, first) == (1, 6, p)
    assert scores.sign_test(first, first) == (0, 0, 1.0)


def test_teams(table, monkeypatch):
    X, y, folds, _ = table
    traces = []
    real_search = scores.genetic_search

    def keep(*arguments):
        traces.append(real_search(*arguments))
        return traces[-1]

    monkeypatch.setattr(scores, "genetic_search", keep)
    result = scores.teams(
        X, y, folds, np.random.default_rng(2), generations=3, size=8, space=Space(epochs=(5, 10))
    )
    assert result.trained == 5 * 3 * 8 * 4
    assert len(result.winners) == len(result.networks) == 5
    for f, trace in enumerate(traces):
        winner = trace.candidates.take([trace.best()])
        np.testing.assert_array_equal(result.winners.features[f], winner.features[0])
        assert result.winners.units[f] == winner.units[0]
        assert result.winners.activation[f] == winner.activation[0]
        assert result.reported[f] == trace.reported()

    probability = result.networks.probability(X)
    own_answer = probability[np.arange(60), folds] > 0.5
    np.testing.assert_array_equal(result.right, own_answer == (y > 0.5))
    assert result.score == result.right.mean()
    assert result.interval == scores.wilson_interval(result.right.sum(), 60)
    np.testing.assert_allclose(result.vote(X), probability.mean(axis=1))


def test_on_coin_flips_the_search_reports_success_and_the_honest_score_does_not():
    reported, honest = [], []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        example = data.coins(rng)
        folds = stratified_folds(example.y, rng)
        result = scores.teams(example.X, example.y, folds, rng, generations=4, size=20)
        reported.append(result.reported.mean())
        honest.append(result.score)
    assert np.mean(reported) > 0.57
    assert 0.40 < np.mean(honest) < 0.58
    assert np.mean(reported) - np.mean(honest) > 0.04


def test_corrections_give_a_tie_to_the_earlier_candidate():
    # 150 rows: 61 right with 5 features and 64 right with 15 are equally fit. Many of the draws
    # meet such a tie.
    rng = np.random.default_rng(0)
    right = np.column_stack([rng.random(150) < 0.41, rng.random(150) < 0.43])
    trace = small_trace(right, [5, 15])
    times = np.random.default_rng(5).multinomial(150, np.full(150, 1 / 150), size=500)
    values = []
    for draw in times:
        drawn = [i for i in range(150) for _ in range(draw[i])]
        winner = slow_winner(trace, drawn, 2)
        values.append(np.mean(trace.right[draw == 0, winner]))
    fast = scores.bootstrap_corrected(trace, np.random.default_rng(5))
    assert fast == pytest.approx(np.mean(values), abs=1e-12)


def test_tibshirani_gives_a_tie_in_a_fold_to_the_earlier_candidate():
    TIE = 20, 1  # rows right and features of the earlier candidate
    # Two folds of 30 rows. In fold 0 both are equally fit: 3 rows of 30 are worth 50 features.
    # In fold 1 the second is right everywhere, so it wins overall.
    first = np.r_[np.arange(30) < TIE[0], np.zeros(30, dtype=bool)]
    second = np.r_[np.arange(30) < TIE[0] + 3, np.ones(30, dtype=bool)]
    trace = small_trace(np.column_stack([first, second]), [TIE[1], TIE[1] + 50])
    trace.fitness = np.array([0.0, 1.0])  # the overall winner is candidate 1
    folds = np.repeat([0, 1], 30)
    # Fold 0: the earlier candidate is the best there, 3 rows behind the winner. Fold 1: nothing.
    expected = trace.reported() - (-3 / 30 + 0) / 2
    assert scores.tibshirani_corrected(trace, folds) == pytest.approx(expected)


@pytest.mark.parametrize("first", [None, 2])
def test_tibshirani_looks_only_at_the_first_candidates(first):
    # The third candidate is right everywhere: it wins, unless only two candidates count.
    right = np.array([[1, 1], [1, 1], [1, 0], [0, 0], [1, 1], [1, 1], [0, 1], [0, 1]])
    trace = small_trace(np.column_stack([right, np.ones(8)]), [1, 1, 1])
    folds = np.repeat([0, 1], 4)
    expected = 0.625 if first else 1.0
    assert scores.tibshirani_corrected(trace, folds, first) == pytest.approx(expected)


def test_one_seed_gives_all_start_values(table, monkeypatch):
    """Every network of every search, winner and judge starts from the table of the given seed."""
    X, y, folds, _ = table
    seeds = []
    real_start = networks.start_networks

    def spy(candidates, n_features, seed, dtype):
        seeds.append(seed)
        return real_start(candidates, n_features, seed, dtype)

    monkeypatch.setattr(networks, "start_networks", spy)
    rng = np.random.default_rng(0)
    scores.teams(X, y, folds, rng, generations=3, size=8, space=Space(epochs=(5,)), seed=7)
    scores.without_search(X, y, folds, rng, seed=7)
    assert len(seeds) >= 5 * (3 + 1) + 5
    assert set(seeds) == {7}


def test_the_inner_folds_of_a_team_are_stratified(table, monkeypatch):
    X, y, folds, _ = table
    seen = []
    real_search = scores.genetic_search

    def keep(*arguments):
        seen.append((arguments[1], arguments[2]))  # labels and inner folds
        return real_search(*arguments)

    monkeypatch.setattr(scores, "genetic_search", keep)
    scores.teams(X, y, folds, np.random.default_rng(0), 2, 8, Space(epochs=(5,)))
    for labels, inner in seen:
        for label in (0, 1):
            share = np.bincount(inner[labels == label], minlength=4)
            assert share.sum() > 0 and share.max() - share.min() <= 1
