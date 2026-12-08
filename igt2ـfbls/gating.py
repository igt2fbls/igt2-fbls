"""Convex logistic gate used for unstructured antecedents.

The implemented map is mu_plus = G * mu + (1 - G), applied separately to
the lower and upper memberships. G near 0 replaces the membership by the
tautology 1. G near 1 restores the interval type-2 membership.
"""

import numpy as np

from .constants import G0


def sigmoid(logits):
    clipped = np.clip(logits, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def convex_gate(lower, upper, gate):
    """Apply the convex gate along the coordinate axis."""
    lower_g = gate * lower + (1.0 - gate)
    upper_g = gate * upper + (1.0 - gate)
    return lower_g, upper_g


def gate_logits_from_relevance(eta, g0=G0):
    """Map a relevance score in [0, 1] to a logit whose sigmoid lies in [g0, 1-g0].

    With temperature 1 this is the initialization in the manuscript: the least
    relevant coordinate starts at ``g0`` and the most relevant one at ``1 - g0``.
    """
    eta = np.clip(eta, 0.0, 1.0)
    gate = g0 + (1.0 - 2.0 * g0) * eta
    gate = np.clip(gate, 1e-4, 1.0 - 1e-4)
    return np.log(gate / (1.0 - gate))
