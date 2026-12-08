"""Algorithm 1: subspace draw, fuzzy c-means, and rule seeding."""

import numpy as np

from .constants import COV_LOAD, MF, N_BOOTSTRAP, P_MAX, P_MIN, RHO_FOU
from .fuzzy_cmeans import fuzzy_cmeans, fuzzy_covariance, whitening_matrix
from .gating import gate_logits_from_relevance
from .subsystem import Subsystem


def one_hot(y, n_classes):
    y = np.asarray(y, dtype=int)
    encoded = np.zeros((y.shape[0], n_classes), dtype=float)
    encoded[np.arange(y.shape[0]), y] = 1.0
    return encoded


def _psi2_from_kurtosis(z, weights):
    weights = np.asarray(weights, dtype=float)
    mass = np.sum(weights) + 1e-12
    mu = np.sum(weights * z) / mass
    deviation = z - mu
    second = np.sum(weights * np.square(deviation)) / mass
    fourth = np.sum(weights * np.square(np.square(deviation))) / mass
    if second < 1e-12:
        return 1.0
    excess = fourth / (second * second) - 3.0
    denom = 1.0 + 0.5 * excess
    if denom <= 1e-6:
        return P_MAX
    return float(np.clip(1.0 / denom, P_MIN, P_MAX))


def _correlation_ratio(z, labels, weights):
    weights = np.asarray(weights, dtype=float)
    mass = np.sum(weights) + 1e-12
    mu = np.sum(weights * z) / mass
    total = np.sum(weights * np.square(z - mu)) / mass
    if total < 1e-12:
        return 0.0
    between = 0.0
    for label in np.unique(labels):
        mask = labels == label
        mass_c = np.sum(weights[mask])
        if mass_c < 1e-12:
            continue
        mu_c = np.sum(weights[mask] * z[mask]) / mass_c
        between += mass_c * (mu_c - mu) ** 2
    between /= mass
    return float(between / total)


def _normalize_unit(values):
    values = np.asarray(values, dtype=float)
    low = float(values.min())
    high = float(values.max())
    if high - low < 1e-12:
        return np.full(values.shape, 0.5)
    return (values - low) / (high - low)


def _bootstrap_footprint(augmented, subspace, n_rules, psi2, rng, mf, n_bootstrap):
    """Std. of psi^2 across bootstrap replicas of fuzzy c-means, per rule."""
    n_samples, n_features = subspace.shape
    samples = np.zeros((n_bootstrap, n_rules, n_features))
    for b in range(n_bootstrap):
        draw = rng.randint(0, n_samples, size=n_samples)
        membership, centers = fuzzy_cmeans(
            augmented[draw], n_rules, m=mf, n_iter=12, rng=rng
        )
        rule_count = membership.shape[0]
        for i in range(min(n_rules, rule_count)):
            weights = np.power(membership[i], mf)
            sigma = fuzzy_covariance(subspace[draw], centers[i, :n_features], weights, COV_LOAD)
            gamma = whitening_matrix(sigma, COV_LOAD)
            projected = (subspace[draw] - centers[i, :n_features]) @ gamma.T
            for j in range(n_features):
                samples[b, i, j] = _psi2_from_kurtosis(projected[:, j], weights)
    std = samples.std(axis=0)
    delta2 = np.minimum(std, RHO_FOU * psi2)
    return np.sqrt(np.maximum(delta2, 0.0))


def _nie_tan_from_type1(projected, psi, delta, logits, weights):
    """Seed alpha so the crisp firing matches the type-1 firing in the mean."""
    from .gating import convex_gate, sigmoid
    from .membership import interval_membership

    gate = sigmoid(logits)
    lower, upper = interval_membership(projected, psi, delta)
    lower, upper = convex_gate(lower, upper, gate)
    phi_l = np.prod(np.clip(lower, 1e-8, 1.0), axis=1)
    phi_u = np.prod(np.clip(upper, 1e-8, 1.0), axis=1)
    t_lower, t_upper = interval_membership(projected, psi, np.zeros_like(delta))
    t_lower, t_upper = convex_gate(t_lower, t_upper, gate)
    phi_t1 = 0.5 * (
        np.prod(np.clip(t_lower, 1e-8, 1.0), axis=1)
        + np.prod(np.clip(t_upper, 1e-8, 1.0), axis=1)
    )
    mass = np.sum(weights) + 1e-12
    mean_l = np.sum(weights * phi_l) / mass
    mean_u = np.sum(weights * phi_u) / mass
    mean_t1 = np.sum(weights * phi_t1) / mass
    gap = mean_u - mean_l
    if abs(gap) < 1e-8:
        alpha = 0.5
    else:
        alpha = (mean_t1 - mean_l) / gap
    alpha = float(np.clip(alpha, 0.1, 0.9))
    return np.sqrt(alpha), np.sqrt(1.0 - alpha)


def initialize_subsystem(
    x_scaled,
    y,
    n_rules,
    n_features,
    n_classes,
    rng,
    cluster_fraction=0.2,
    mf=MF,
    n_bootstrap=N_BOOTSTRAP,
    use_gate=True,
    use_whitening=True,
    use_interval=True,
):
    """Build one subsystem from a random subspace of a min--max scaled matrix."""
    x_scaled = np.asarray(x_scaled, dtype=float)
    y = np.asarray(y, dtype=int)
    n_samples, ambient = x_scaled.shape
    n_k = int(max(1, min(n_features, ambient)))
    n_rules = int(max(1, min(n_rules, n_samples)))
    indices = np.sort(rng.choice(ambient, size=n_k, replace=False))
    n_take = max(n_rules, int(round(cluster_fraction * n_samples)))
    n_take = min(n_samples, max(n_take, n_rules))
    take = rng.choice(n_samples, size=n_take, replace=False)
    subspace = x_scaled[take][:, indices]
    labels = y[take]
    augmented = np.concatenate(
        [subspace, (n_k / float(n_classes)) * one_hot(labels, n_classes)],
        axis=1,
    )
    membership, centers = fuzzy_cmeans(augmented, n_rules, m=mf, rng=rng)
    n_rules = membership.shape[0]
    rule_centers = centers[:, :n_k]
    gamma = np.zeros((n_rules, n_k, n_k))
    psi = np.zeros((n_rules, n_k))
    psi2 = np.zeros((n_rules, n_k))
    logits = np.zeros((n_rules, n_k))
    v1 = np.full(n_rules, np.sqrt(0.5))
    v2 = np.full(n_rules, np.sqrt(0.5))
    projected_by_rule = []
    weights_by_rule = []
    for i in range(n_rules):
        weights = np.power(membership[i], mf)
        sigma = fuzzy_covariance(subspace, rule_centers[i], weights, COV_LOAD)
        gamma[i] = whitening_matrix(sigma, COV_LOAD)
        projected = (subspace - rule_centers[i]) @ gamma[i].T
        projected_by_rule.append(projected)
        weights_by_rule.append(weights)
        relevance = np.zeros(n_k)
        for j in range(n_k):
            psi2[i, j] = _psi2_from_kurtosis(projected[:, j], weights)
            relevance[j] = _correlation_ratio(projected[:, j], labels, weights)
        psi[i] = np.sqrt(psi2[i])
        logits[i] = gate_logits_from_relevance(_normalize_unit(relevance))
    if use_interval and n_bootstrap > 0:
        delta = _bootstrap_footprint(
            augmented, subspace, n_rules, psi2, rng, mf, n_bootstrap
        )
    else:
        delta = np.zeros((n_rules, n_k))
    if use_interval:
        for i in range(n_rules):
            v1[i], v2[i] = _nie_tan_from_type1(
                projected_by_rule[i], psi[i], delta[i], logits[i], weights_by_rule[i]
            )
    if not use_whitening:
        for i in range(n_rules):
            gamma[i] = np.eye(n_k)
    if not use_gate:
        logits[:] = 8.0
    consequent = rng.uniform(0.0, 1.0, size=n_rules)
    return Subsystem(
        indices=indices,
        centers=rule_centers,
        gamma=gamma,
        psi=psi,
        delta=delta,
        logits=logits,
        v1=v1,
        v2=v2,
        consequent=consequent,
        use_gate=use_gate,
        use_whitening=use_whitening,
        use_interval=use_interval,
    )
