"""One interaction-aware interval type-2 fuzzy subsystem."""

import numpy as np

from .constants import EPS0, P_MAX, P_MIN
from .gating import convex_gate, sigmoid
from .membership import interval_membership


class Subsystem:
    """Rule parameters for one random subspace.

    Parameter layout of one rule, matching the count
    P = R (n_k^2 + 4 n_k + 3): center, whitening matrix, shape, shape
    uncertainty, gate logits, two Nie--Tan weights, and the scalar consequent.
    """

    def __init__(self, indices, centers, gamma, psi, delta, logits, v1, v2, consequent,
                 use_gate=True, use_whitening=True, use_interval=True, lm_lambda=1.0):
        self.indices = np.asarray(indices, dtype=int)
        self.M = np.asarray(centers, dtype=float)
        self.Gamma = np.asarray(gamma, dtype=float)
        self.psi = np.asarray(psi, dtype=float)
        self.delta = np.asarray(delta, dtype=float)
        self.s = np.asarray(logits, dtype=float)
        self.v1 = np.asarray(v1, dtype=float)
        self.v2 = np.asarray(v2, dtype=float)
        self.y = np.asarray(consequent, dtype=float)
        self.use_gate = bool(use_gate)
        self.use_whitening = bool(use_whitening)
        self.use_interval = bool(use_interval)
        self.lm_lambda = float(lm_lambda)
        self.n_rules = self.M.shape[0]
        self.n_features = self.M.shape[1]

    def features(self, x_scaled):
        """Normalized rule contributions, shape (n_samples, n_rules)."""
        subspace = np.asarray(x_scaled, dtype=float)[:, self.indices]
        n_samples = subspace.shape[0]
        firing = np.empty((n_samples, self.n_rules))
        for i in range(self.n_rules):
            centered = subspace - self.M[i]
            if self.use_whitening:
                projected = centered @ self.Gamma[i].T
            else:
                projected = centered
            delta = self.delta[i] if self.use_interval else np.zeros(self.n_features)
            lower, upper = interval_membership(projected, self.psi[i], delta)
            if self.use_gate:
                gate = sigmoid(self.s[i])
            else:
                gate = np.ones(self.n_features)
            lower, upper = convex_gate(lower, upper, gate)
            phi_lower = np.prod(np.clip(lower, 1e-8, 1.0), axis=1)
            phi_upper = np.prod(np.clip(upper, 1e-8, 1.0), axis=1)
            alpha = self._alpha(i)
            firing[:, i] = (1.0 - alpha) * phi_lower + alpha * phi_upper
        denom = firing.sum(axis=1, keepdims=True) + EPS0
        return (firing * self.y.reshape(1, -1)) / denom

    def _alpha(self, rule):
        numer = self.v1[rule] ** 2
        denom = numer + self.v2[rule] ** 2
        if denom < 1e-12:
            return 0.5
        return float(numer / denom)

    def pack(self):
        parts = []
        for i in range(self.n_rules):
            parts.append(self.M[i].ravel())
            parts.append(self.Gamma[i].ravel())
            parts.append(self.psi[i].ravel())
            parts.append(self.delta[i].ravel())
            parts.append(self.s[i].ravel())
            parts.append(np.array([self.v1[i], self.v2[i], self.y[i]]))
        return np.concatenate(parts)

    def unpack(self, theta):
        theta = np.asarray(theta, dtype=float)
        cursor = 0
        nk = self.n_features
        for i in range(self.n_rules):
            self.M[i] = theta[cursor:cursor + nk]
            cursor += nk
            width = nk * nk
            self.Gamma[i] = theta[cursor:cursor + width].reshape(nk, nk)
            cursor += width
            self.psi[i] = theta[cursor:cursor + nk]
            cursor += nk
            self.delta[i] = theta[cursor:cursor + nk]
            cursor += nk
            self.s[i] = theta[cursor:cursor + nk]
            cursor += nk
            self.v1[i] = theta[cursor]
            self.v2[i] = theta[cursor + 1]
            self.y[i] = theta[cursor + 2]
            cursor += 3
        if cursor != theta.size:
            raise ValueError("parameter vector length does not match this subsystem")

    def project(self):
        """Clip shape exponents and renormalize Nie--Tan weights."""
        psi2 = np.clip(np.square(self.psi), P_MIN, P_MAX)
        self.psi = np.sqrt(psi2)
        delta2 = np.square(self.delta)
        room = np.minimum(psi2 - P_MIN, P_MAX - psi2)
        room = np.maximum(room, 0.0)
        self.delta = np.sqrt(np.minimum(delta2, room))
        norm = np.sqrt(np.square(self.v1) + np.square(self.v2))
        norm = np.maximum(norm, 1e-12)
        self.v1 = self.v1 / norm
        self.v2 = self.v2 / norm
