"""A small table with something to find, used by several test files."""

import numpy as np
import pytest

from honestsearch.validate import minibatches, scale, scaling, stratified_folds


@pytest.fixture
def table():
    """60 rows, 6 scaled features, class decided by features 0 and 3; folds and minibatches."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((60, 6))
    y = (X[:, 0] + X[:, 3] + 0.3 * rng.standard_normal(60) > 0).astype(np.float64)
    X = scale(X, *scaling(X))
    folds = stratified_folds(y, rng)
    return X, y, folds, minibatches(folds, 40, rng)
