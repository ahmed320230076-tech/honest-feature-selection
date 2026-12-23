r"""Small neural networks with one hidden layer, many of them trained at once.

A search has to train thousands of tiny networks. One at a time, Python spends most of the time
between the matrix products, not in them. So a whole population is trained as ONE wide network:
the hidden units of all networks stand side by side in one weight matrix.

                    units of network 0 | units of network 1 | units of network 2
    feature 0     [   w    w    w    w |   0    0           |   w    w    w     ]
    feature 1     [   0    0    0    0 |   w    w           |   w    w    w     ]   X @ W: one
    feature 2     [   w    w    w    w |   w    w           |   0    0    0     ]   matrix product
                                 \              |                    /
    outputs              sum of own units   sum of own units   sum of own units   (np.add.reduceat)

A feature that a network does not use has its weights held at zero. learn[i, p] says whether
network p may learn from row i: a row it may not see gets weight zero, and the mean is taken over
the rows it does see. So the networks of all cross-validation folds are trained in the same pass.
The networks share no weights, so the result of one does not depend on the others (apart from the
last digits, because a wider matrix product may round differently).

train_one is the same network written the textbook way.
"""

from dataclasses import dataclass

import numpy as np

ACTIVATIONS = ("relu", "tanh", "sigmoid")
MAX_UNITS = 64


def sigmoid(z):
    # The limit keeps exp from overflowing; the result does not change within float precision.
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def activate(activation, z):
    if activation == "relu":
        # The same as np.maximum(z, 0), which NumPy computes several times more slowly.
        return np.clip(z, 0, np.inf)
    if activation == "tanh":
        return np.tanh(z)
    if activation == "sigmoid":
        return sigmoid(z)
    raise ValueError(f"unknown activation: {activation}")


def slope(activation, a):
    """Derivative of the activation, written with its output a."""
    if activation == "relu":
        return a > 0
    if activation == "tanh":
        return 1 - a * a
    return a * (1 - a)


@dataclass
class Candidates:
    """What to train: entry p of every array describes network p."""

    features: np.ndarray  # (networks, features), True where the network uses the feature
    units: np.ndarray  # number of hidden units
    rate: np.ndarray  # step size of gradient descent
    activation: np.ndarray  # one of ACTIVATIONS
    epochs: np.ndarray

    def __len__(self):
        return len(self.units)

    def take(self, index):
        """The candidates with these numbers (a list, an array or a slice)."""
        return Candidates(*(values[index] for values in vars(self).values()))

    @staticmethod
    def join(parts):
        columns = zip(*(vars(part).values() for part in parts))
        return Candidates(*(np.concatenate(column) for column in columns))


@dataclass
class Networks:
    """Trained networks. The units of network p are the next units[p] columns."""

    units: np.ndarray
    activation: np.ndarray
    weights: np.ndarray  # (features, all units)
    bias: np.ndarray  # (all units,)
    output: np.ndarray  # (all units,), weights from the hidden units to the output
    output_bias: np.ndarray  # (networks,)

    def __len__(self):
        return len(self.units)

    @property
    def starts(self):
        """The first column of every network."""
        return np.cumsum(self.units) - self.units

    def columns(self, members):
        """The columns of these networks, one network after the other."""
        return np.concatenate([self.starts[p] + np.arange(self.units[p]) for p in members])

    def take(self, members):
        """A copy of the networks with these numbers, in this order."""
        columns = self.columns(members)
        return Networks(
            self.units[members],
            self.activation[members],
            self.weights[:, columns],
            self.bias[columns],
            self.output[columns],
            self.output_bias[members],
        )

    def put(self, members, part):
        """Write back the weights of `part`, which is take(members) after training."""
        columns = self.columns(members)
        self.weights[:, columns] = part.weights
        self.bias[columns] = part.bias
        self.output[columns] = part.output
        self.output_bias[members] = part.output_bias

    def probability(self, X):
        """Probability of class 1 for every row and network: (rows, networks)."""
        z = np.asarray(X, self.weights.dtype) @ self.weights + self.bias
        activation_of_unit = np.repeat(self.activation, self.units)
        a = np.empty_like(z)
        for name in ACTIVATIONS:
            columns = activation_of_unit == name
            a[:, columns] = activate(name, z[:, columns])
        return sigmoid(np.add.reduceat(a * self.output, self.starts, axis=1) + self.output_bias)

    def rescaled(self, mean, sd):
        """The same networks for inputs x instead of the (x - mean) / sd they were trained on.

        ((x - mean) / sd) @ W + b  =  x @ (W / sd) + (b - (mean / sd) @ W)
        """
        W = self.weights.astype(np.float64)
        return Networks(
            self.units,
            self.activation,
            W / sd[:, None],
            self.bias - (mean / sd) @ W,
            self.output.astype(np.float64),
            self.output_bias.astype(np.float64),
        )

    @staticmethod
    def join(parts):
        return Networks(
            np.concatenate([p.units for p in parts]),
            np.concatenate([p.activation for p in parts]),
            np.concatenate([p.weights for p in parts], axis=1),
            np.concatenate([p.bias for p in parts]),
            np.concatenate([p.output for p in parts]),
            np.concatenate([p.output_bias for p in parts]),
        )


def start_networks(candidates, n_features, seed, dtype):
    """Untrained networks: normal values times sqrt(2 / number of inputs), biases zero.

    The normal values come from one table that depends only on the seed, the feature and the unit.
    So a network starts the same whatever is trained beside it, and all candidates of a search
    share their luck (common random numbers).

    The tags 1 and 2 keep these streams apart from default_rng(seed), which draws the data and
    the folds. The tag must not be 0: NumPy ignores trailing zeros, so [seed, 0] is seed.
    """
    chosen = candidates.features.sum(axis=1)
    if np.any(chosen == 0):
        raise ValueError("every network needs at least one feature")
    if np.any(candidates.units < 1) or np.any(candidates.units > MAX_UNITS):
        raise ValueError(f"the number of units must be from 1 to {MAX_UNITS}")
    hidden_table = np.random.default_rng([seed, 1]).standard_normal((n_features, MAX_UNITS))
    output_table = np.random.default_rng([seed, 2]).standard_normal(MAX_UNITS)

    units = candidates.units
    owner = np.repeat(np.arange(len(units)), units)  # the network of every column
    unit = np.arange(len(owner)) - (np.cumsum(units) - units)[owner]  # its number there
    weights = hidden_table[:, unit] * np.sqrt(2 / chosen[owner]) * candidates.features[owner].T
    output = output_table[unit] * np.sqrt(2 / units[owner])
    return Networks(
        units.copy(),
        candidates.activation.copy(),
        weights.astype(dtype),
        np.zeros(len(owner), dtype),
        output.astype(dtype),
        np.zeros(len(units), dtype),
    )


def train(X, y, candidates, learn, batches, seed=0, dtype=np.float32):
    """Train all candidates at once.

    X: (rows, features), y: 0 or 1. learn: (rows, networks), 1 where the network may learn from
    the row. batches: row numbers, (epochs, steps, rows in a minibatch).
    """
    X = np.asarray(X, dtype)
    y = np.asarray(y, dtype)
    learn = np.asarray(learn, dtype)
    if learn.shape != (len(X), len(candidates)):
        raise ValueError("learn needs one row for each data row and one column for each network")
    if candidates.epochs.max() > len(batches):
        raise ValueError("there are fewer epochs of minibatches than a candidate asks for")

    networks = start_networks(candidates, X.shape[1], seed, dtype)
    for activation in ACTIVATIONS:
        members = np.flatnonzero(candidates.activation == activation)
        if len(members) == 0:
            continue
        # Longest training first: the networks that still learn are then always the first ones.
        members = members[np.argsort(-candidates.epochs[members], kind="stable")]
        group = networks.take(members)
        _train_group(X, y, group, candidates.take(members), learn[:, members], batches)
        networks.put(members, group)
    return networks


def _train_group(X, y, group, candidates, learn, batches):
    """Gradient descent, in place, for networks of one activation sorted by falling epochs."""
    activation = group.activation[0]
    owner = np.repeat(np.arange(len(group)), group.units)  # the network of every unit
    starts = group.starts
    rate = candidates.rate.astype(X.dtype)
    unit_rate = rate[owner]
    # Zero for the features a network does not use, so those weights stay at zero.
    weight_rate = candidates.features[owner] * unit_rate[:, None]
    all_W = group.weights.T.copy()  # (units, features), see _wide_gradients
    learn = learn.T  # (networks, rows)

    first = 0
    for last in np.unique(candidates.epochs):
        # Up to epoch `last`, only the networks that train that long take part. They come first,
        # so a slice selects them. A slice is a view: updating it updates the whole array.
        live = int((candidates.epochs >= last).sum())  # networks still learning
        width = int(group.units[:live].sum())  # and their units
        W = all_W[:width]
        b = group.bias[:width]
        v = group.output[:width]
        c = group.output_bias[:live]
        for batch in batches[first:last].reshape(-1, batches.shape[2]):
            seen = learn[:live].take(batch, axis=1)  # (networks, rows)
            grad_W, grad_b, grad_v, grad_c = _wide_gradients(
                X[batch], y[batch], seen, W, b, v, c, activation, owner[:width], starts[:live]
            )
            grad_W *= weight_rate[:width]
            W -= grad_W
            b -= unit_rate[:width] * grad_b
            v -= unit_rate[:width] * grad_v
            c -= rate[:live] * grad_c
        first = last
    group.weights[:] = all_W.T


def _wide_gradients(X, y, seen, W, b, v, c, activation, owner, starts):
    """What `gradients` below computes, for many networks standing side by side.

    Arrays are laid out with the units first, (units, rows): picking each unit's error from its
    network and adding up each network's units then work on whole blocks of memory, which is
    several times faster than picking columns. So W is (units, features) here.
    """
    z = W @ X.T
    z += b[:, None]
    a = activate(activation, z)
    s = np.add.reduceat(a * v[:, None], starts, axis=0)  # (networks, rows)
    s += c[:, None]
    # Log loss with a sigmoid output: the error at the output is p - y.
    delta = sigmoid(s)
    delta -= y
    delta *= seen  # a row a network may not see has no error for it
    delta /= np.maximum(seen.sum(axis=1), 1)[:, None]  # the mean over the rows it does see
    hidden_delta = delta.take(owner, axis=0)  # (units, rows)
    grad_v = np.einsum("ij,ij->i", a, hidden_delta)
    hidden_delta *= v[:, None]
    hidden_delta *= slope(activation, a)
    return hidden_delta @ X, hidden_delta.sum(axis=1), grad_v, delta.sum(axis=1)


# The same network, one at a time and written the textbook way.


def log_loss(X, y, W, b, v, c, activation):
    s = activate(activation, X @ W + b) @ v + c
    # log(1 + exp(s)) - y * s is the log loss of sigmoid(s), without log(0).
    return np.mean(np.logaddexp(0, s) - y * s)


def gradients(X, y, W, b, v, c, activation):
    """Backpropagation: the derivatives of log_loss with respect to W, b, v and c."""
    a = activate(activation, X @ W + b)
    p = sigmoid(a @ v + c)
    delta = (p - y) / len(y)
    hidden_delta = np.outer(delta, v) * slope(activation, a)
    return X.T @ hidden_delta, hidden_delta.sum(axis=0), a.T @ delta, delta.sum()


def train_one(X, y, candidate, learn, batches, seed=0, dtype=np.float64):
    """Train a single candidate. learn: 1 for every row the network may learn from."""
    if len(candidate) != 1:
        raise ValueError("train_one takes exactly one candidate")
    X = np.asarray(X, dtype)
    y = np.asarray(y, dtype)
    learn = np.asarray(learn)
    network = start_networks(candidate, X.shape[1], seed, dtype)
    used = np.flatnonzero(candidate.features[0])
    W = network.weights[used]  # a copy with only the chosen features
    b, v, c = network.bias, network.output, network.output_bias
    rate, activation = candidate.rate[0], candidate.activation[0]

    for batch in batches[: candidate.epochs[0]].reshape(-1, batches.shape[2]):
        rows = batch[learn[batch] > 0]
        if len(rows) == 0:
            continue
        grad_W, grad_b, grad_v, grad_c = gradients(
            X[np.ix_(rows, used)], y[rows], W, b, v, c[0], activation
        )
        W -= rate * grad_W
        b -= rate * grad_b
        v -= rate * grad_v
        c -= rate * grad_c

    network.weights[used] = W
    return network
