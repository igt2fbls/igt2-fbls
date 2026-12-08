"""Fuzzy c-means on the label-augmented subspace."""

import numpy as np


def fuzzy_cmeans(x, n_clusters, m=2.0, n_iter=40, tol=1e-4, rng=None):
    """Cluster rows of ``x``.

    Returns the membership matrix ``U`` with shape (n_clusters, n_samples)
    and the centers with shape (n_clusters, n_features). Membership columns
    sum to one.
    """
    if rng is None:
        rng = np.random.RandomState(0)
    x = np.asarray(x, dtype=float)
    n_samples, n_features = x.shape
    n_clusters = int(max(1, min(n_clusters, n_samples)))
    membership = rng.random((n_clusters, n_samples))
    membership /= np.maximum(membership.sum(axis=0, keepdims=True), 1e-12)
    centers = np.zeros((n_clusters, n_features))
    exponent = -2.0 / max(m - 1.0, 1e-6)
    for _ in range(n_iter):
        weighted = np.power(membership, m)
        mass = np.maximum(weighted.sum(axis=1, keepdims=True), 1e-12)
        centers = (weighted @ x) / mass
        diff = x[None, :, :] - centers[:, None, :]
        distance = np.sqrt(np.sum(diff * diff, axis=2))
        distance = np.maximum(distance, 1e-12)
        inverse = np.power(distance, exponent)
        updated = inverse / np.maximum(inverse.sum(axis=0, keepdims=True), 1e-12)
        if np.linalg.norm(updated - membership) < tol:
            membership = updated
            break
        membership = updated
    return membership, centers


def fuzzy_covariance(x, center, weights, load=1e-6):
    """Membership-weighted covariance with a diagonal load."""
    x = np.asarray(x, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mass = float(np.sum(weights))
    n_features = x.shape[1]
    if mass < 1e-12:
        return np.eye(n_features) * load
    delta = x - center
    sigma = (delta * weights[:, None]).T @ delta / mass
    sigma = 0.5 * (sigma + sigma.T)
    sigma.flat[:: n_features + 1] += load
    return sigma


def whitening_matrix(sigma, load=1e-6):
    """Return Gamma = Lambda^{-1/2} V^T for Sigma = V Lambda V^T.

    For a column vector, Gamma @ (x - m) is the Mahalanobis whitening
    described in the text. Callers that store samples as rows multiply
    on the right by Gamma.T.
    """
    n_features = sigma.shape[0]
    try:
        evals, evecs = np.linalg.eigh(0.5 * (sigma + sigma.T))
    except np.linalg.LinAlgError:
        return np.eye(n_features)
    evals = np.maximum(evals, load)
    return (1.0 / np.sqrt(evals))[:, None] * evecs.T
