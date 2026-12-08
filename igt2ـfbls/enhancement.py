"""Random enhancement nodes. The nonlinearity is tanh, as in BLS."""

import numpy as np


class Enhancement:
    def __init__(self, in_dim, nodes_per_group, rng):
        self.weights = []
        self.biases = []
        for width in nodes_per_group:
            width = int(width)
            if width <= 0:
                continue
            self.weights.append(rng.uniform(-1.0, 1.0, size=(in_dim, width)))
            self.biases.append(rng.uniform(-1.0, 1.0, size=(width,)))

    def transform(self, features):
        if not self.weights:
            return np.zeros((features.shape[0], 0))
        parts = [np.tanh(features @ weight + bias) for weight, bias in zip(self.weights, self.biases)]
        return np.concatenate(parts, axis=1)

    def n_parameters(self):
        return int(sum(weight.size + bias.size for weight, bias in zip(self.weights, self.biases)))

    @property
    def width(self):
        return int(sum(weight.shape[1] for weight in self.weights))


def split_enhancement_nodes(total, n_groups):
    """Split a reported enhancement width across L groups."""
    total = int(max(0, total))
    n_groups = int(max(1, n_groups))
    if total == 0:
        return [0]
    base, extra = divmod(total, n_groups)
    return [base + (1 if i < extra else 0) for i in range(n_groups)]
