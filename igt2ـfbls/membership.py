"""Interval type-2 membership with an adaptive exponent.

The upper and lower functions are the two branches in the manuscript:
for |z| <= 1 the larger exponent is the upper membership, and for |z| > 1
the smaller exponent is the upper membership. That swap is what keeps
lower <= upper on both sides of |z| = 1.
"""

import numpy as np

from .constants import P_MAX, P_MIN, U_FLOOR, Z_CLIP


def _exponents(psi, delta):
    psi2 = np.clip(np.square(psi), P_MIN, P_MAX)
    delta2 = np.square(delta)
    p_plus = np.clip(psi2 + delta2, P_MIN, P_MAX)
    p_minus = np.clip(psi2 - delta2, P_MIN, P_MAX)
    return p_plus, p_minus


def interval_membership(z, psi, delta):
    """Return lower and upper memberships, each shaped like ``z``.

    ``psi`` and ``delta`` broadcast over the last axis of ``z``.
    """
    z = np.clip(z, -Z_CLIP, Z_CLIP)
    u = np.maximum(np.square(z), U_FLOOR)
    p_plus, p_minus = _exponents(psi, delta)
    mu_plus = np.exp(-0.5 * np.power(u, p_plus))
    mu_minus = np.exp(-0.5 * np.power(u, p_minus))
    inside = np.abs(z) <= 1.0
    upper = np.where(inside, mu_plus, mu_minus)
    lower = np.where(inside, mu_minus, mu_plus)
    return lower, upper
