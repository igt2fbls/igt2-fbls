"""Synthetic corruptions used by the noise and concept-drift studies.

The functions only transform arrays the caller already has. They do not
read a dataset.
"""

import numpy as np


def gaussian_feature_noise(x, std, seed=0):
    rng = np.random.RandomState(seed)
    return np.asarray(x, dtype=float) + rng.normal(0.0, std, size=np.shape(x))


def label_noise(y, rate, n_classes, seed=0):
    """Replace a fraction of labels by a different class."""
    rng = np.random.RandomState(seed)
    y = np.asarray(y).copy()
    n_flip = int(round(float(rate) * y.shape[0]))
    if n_flip <= 0:
        return y
    chosen = rng.choice(y.shape[0], size=n_flip, replace=False)
    shift = rng.randint(1, n_classes, size=n_flip)
    y[chosen] = (y[chosen] + shift) % n_classes
    return y


def controlled_covariate_stream(x, y, n_samples=8000, noise_std=0.15, seed=0):
    """Australia-style stream from the concept-drift section.

    The first half keeps the empirical joint distribution (rows drawn from
    ``x``). At index 4000 the two highest-variance coordinates are swapped
    and independent Gaussian noise is added. At index 6000 a second pair is
    swapped. Returns the stream, the labels, and the two change indices.
    """
    rng = np.random.RandomState(seed)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    drawn = rng.randint(0, x.shape[0], size=n_samples)
    stream = x[drawn].copy()
    labels = y[drawn].copy()
    reference = stream[: min(4000, n_samples)]
    variance = reference.var(axis=0)
    order = np.argsort(variance)[::-1]
    first = order[:2]
    second = order[2:4] if order.size >= 4 else order[:2]
    if n_samples > 4000:
        block = stream[4000:]
        a, b = int(first[0]), int(first[1])
        block[:, [a, b]] = block[:, [b, a]]
        block += rng.normal(0.0, noise_std, size=block.shape)
        stream[4000:] = block
    if n_samples > 6000:
        block = stream[6000:]
        a, b = int(second[0]), int(second[1])
        copied = block.copy()
        copied[:, a] = block[:, b]
        copied[:, b] = block[:, a]
        stream[6000:] = copied
    return stream, labels, (4000, 6000)


def window_accuracy(model, x, y, start, window=500):
    stop = min(start + window, len(y))
    if stop <= start:
        return 0.0
    pred = model.predict(x[start:stop])
    return float(np.mean(pred == y[start:stop]))
