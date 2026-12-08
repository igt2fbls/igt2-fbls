"""Ridge output weights and the block Cholesky update used when a subsystem is added."""

import numpy as np


def ridge_solve(design, targets, lam):
    """Solve (A^T A + lam I) W = A^T Y. ``design`` is samples by features."""
    design = np.asarray(design, dtype=float)
    targets = np.asarray(targets, dtype=float)
    gram = design.T @ design
    gram.flat[:: gram.shape[0] + 1] += lam
    rhs = design.T @ targets
    try:
        return np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(gram, rhs, rcond=None)[0]


def ridge_objective(design, targets, weights, lam):
    residual = targets - design @ weights
    return float(np.sum(residual ** 2) + lam * np.sum(weights ** 2))


class BlockCholesky:
    """Lower factor R of A^T A + lam I, stored so that M = R R^T.

    Adding columns Z updates the factor by the block formulas in the
    self-organizing section. The new diagonal block is factored on its own.
    """

    def __init__(self, design, lam):
        gram = design.T @ design
        gram.flat[:: gram.shape[0] + 1] += lam
        self.factor = np.linalg.cholesky(0.5 * (gram + gram.T))
        self.lam = float(lam)

    def add_block(self, design, new_columns):
        cross = design.T @ new_columns
        # R E^T = A^T Z, with R lower triangular.
        solved = np.linalg.solve(self.factor, cross)
        coupling = solved.T
        small = new_columns.T @ new_columns - coupling @ coupling.T
        small = 0.5 * (small + small.T)
        small.flat[:: small.shape[0] + 1] += self.lam
        jitter = 1e-10
        corner = None
        for _ in range(6):
            try:
                corner = np.linalg.cholesky(small)
                break
            except np.linalg.LinAlgError:
                small.flat[:: small.shape[0] + 1] += jitter
                jitter *= 10.0
        if corner is None:
            raise np.linalg.LinAlgError("new Cholesky block is indefinite")
        old = self.factor.shape[0]
        extra = corner.shape[0]
        updated = np.zeros((old + extra, old + extra))
        updated[:old, :old] = self.factor
        updated[old:, :old] = coupling
        updated[old:, old:] = corner
        self.factor = updated

    def solve(self, rhs):
        """Solve R R^T W = rhs."""
        forward = np.linalg.solve(self.factor, rhs)
        return np.linalg.solve(self.factor.T, forward)
