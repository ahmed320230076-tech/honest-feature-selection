"""Training the weights of one network: by gradient descent, or by evolution as in the notebook.

Both return the training loss against the work done. Work 1 = all training rows once through one
network, forwards or backwards. An epoch of gradient descent goes through forwards and backwards:
work 2. A generation of 60 networks, each only judged forwards: work 60. Measuring the loss for
the curve is not counted.

To see the weights along the way, pass watch(work, W, b, v, c). It is called at every point of the
curve with the weights whose loss is noted there. Use or copy them at once: training goes on.
"""

from dataclasses import dataclass

import numpy as np

from .networks import activate, gradients, log_loss


@dataclass
class Curve:
    work: np.ndarray
    loss: np.ndarray  # mean log loss on the training rows


def _start(n_features, units, rng):
    """One network as a flat vector: hidden weights, hidden biases, output weights, output bias."""
    W = rng.standard_normal((n_features, units)) * np.sqrt(2 / n_features)
    v = rng.standard_normal(units) * np.sqrt(2 / units)
    return np.concatenate([W.ravel(), np.zeros(units), v, [0.0]])


def _unpack(vectors, n_features, units):
    """Views of W, b, v, c in one flat vector, or in a (population, length) table of them."""
    split = n_features * units
    W = vectors[..., :split].reshape(*vectors.shape[:-1], n_features, units)
    b = vectors[..., split : split + units]
    v = vectors[..., split + units : split + 2 * units]
    return W, b, v, vectors[..., -1:]


def population_loss(X, y, population, units, activation="relu"):
    """Log loss of every network in a (population, length) table, all computed at once."""
    W, b, v, c = _unpack(population, X.shape[1], units)
    a = activate(activation, X @ W + b[:, None, :])  # (population, rows, units)
    s = (a @ v[:, :, None])[:, :, 0] + c
    return np.mean(np.logaddexp(0, s) - y * s, axis=1)


def gradient_descent(
    X, y, units, epochs, rate=0.05, batch=32, activation="relu", seed=0, watch=None
):
    """Minibatch gradient descent. The curve starts at work 0."""
    rng = np.random.default_rng(seed)
    weights = _start(X.shape[1], units, rng)
    W, b, v, c = _unpack(weights, X.shape[1], units)
    losses = [log_loss(X, y, W, b, v, c, activation)]
    if watch:
        watch(0, W, b, v, c)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(y))
        for i in range(0, len(y), batch):
            rows = order[i : i + batch]
            grad_W, grad_b, grad_v, grad_c = gradients(X[rows], y[rows], W, b, v, c, activation)
            W -= rate * grad_W
            b -= rate * grad_b
            v -= rate * grad_v
            c -= rate * grad_c
        losses.append(log_loss(X, y, W, b, v, c, activation))
        if watch:
            watch(2 * epoch, W, b, v, c)
    return Curve(2 * np.arange(epochs + 1), np.array(losses))


def evolution(
    X,
    y,
    units,
    generations,
    population=60,
    elite=4,
    tournament=3,
    crossover=0.8,
    mutation_rate=0.1,
    mutation_size=0.3,
    decay=0.99,
    activation="relu",
    seed=0,
    watch=None,
):
    """The notebook's genetic algorithm on the weights; the curve follows the best network."""
    rng = np.random.default_rng(seed)
    # As in the notebook, one member is the start network of gradient descent.
    first = _start(X.shape[1], units, np.random.default_rng(seed))
    members = rng.standard_normal((population, len(first))) * 0.5
    members[0] = first
    children = population - elite
    losses = []
    for generation in range(1, generations + 1):
        loss = population_loss(X, y, members, units, activation)
        order = np.argsort(loss, kind="stable")
        members = members[order]  # best first
        losses.append(loss[order[0]])
        if watch:
            watch(population * generation, *_unpack(members[0], X.shape[1], units))

        # The smallest of a few random places is the winner of a tournament.
        mothers, fathers = rng.integers(population, size=(2, children, tournament)).min(axis=2)
        share = rng.random((children, len(first)))
        blend = share * members[mothers] + (1 - share) * members[fathers]
        cross = rng.random(children) < crossover
        born = np.where(cross[:, None], blend, members[mothers])
        mutate = rng.random(born.shape) < mutation_rate
        born += mutate * rng.standard_normal(born.shape) * mutation_size
        members = np.concatenate([members[:elite], born])
        mutation_size *= decay
    return Curve(population * np.arange(1, generations + 1), np.array(losses))
