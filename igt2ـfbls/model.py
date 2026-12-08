"""IGT2-FBLS classifier.

Batch ``fit`` builds the requested number of subsystems (Algorithm 1) and
solves the ridge output layer once. Online ``fit`` is Algorithm 2: an
EWMA control limit can append a subsystem, a validation check can drop it,
and each training row applies a Levenberg--Marquardt step to every subsystem
that is currently kept.

The manuscript writes the same EWMA for the trigger statistic and for the
center of the control limit. Compared that way, the smoothed residual cannot
cross a limit that sits kappa standard deviations above itself. This
implementation compares the updated smoothed residual with the limit formed
from the mean and variance before the current residual is folded in.
"""

import numpy as np

from .constants import MF
from .enhancement import Enhancement, split_enhancement_nodes
from .initialization import initialize_subsystem, one_hot
from .levenberg_marquardt import lm_step
from .ridge import BlockCholesky, ridge_objective, ridge_solve


class MinMaxScaler:
    def fit(self, x):
        self.minimum = x.min(axis=0)
        span = x.max(axis=0) - self.minimum
        self.span = np.where(span < 1e-8, 1.0, span)
        return self

    def transform(self, x):
        return (np.asarray(x, dtype=float) - self.minimum) / self.span


class FeatureGroup:
    def __init__(self, subsystems, enhancement):
        self.subsystems = list(subsystems)
        self.enhancement = enhancement

    def columns(self, x_scaled):
        mapped = np.concatenate([sub.features(x_scaled) for sub in self.subsystems], axis=1)
        enhanced = self.enhancement.transform(mapped)
        if enhanced.shape[1] == 0:
            return mapped
        return np.concatenate([mapped, enhanced], axis=1)


class IGT2FBLS:
    def __init__(
        self,
        n_subsystems=2,
        n_rules=8,
        n_features=10,
        n_enhancement=10,
        n_enhancement_groups=1,
        lam=1e-4,
        eta=0.95,
        kappa=2.0,
        m_max=8,
        t_ref_ratio=0.02,
        cluster_fraction=0.2,
        mf=MF,
        n_bootstrap=10,
        lm_lambda=1.0,
        lm_nu=10.0,
        use_gate=True,
        use_whitening=True,
        use_interval=True,
        seed=0,
    ):
        self.n_subsystems = int(n_subsystems)
        self.n_rules = int(n_rules)
        self.n_features = int(n_features)
        self.n_enhancement = int(n_enhancement)
        self.n_enhancement_groups = int(n_enhancement_groups)
        self.lam = float(lam)
        self.eta = float(eta)
        self.kappa = float(kappa)
        self.m_max = int(m_max)
        self.t_ref_ratio = float(t_ref_ratio)
        self.cluster_fraction = float(cluster_fraction)
        self.mf = float(mf)
        self.n_bootstrap = int(n_bootstrap)
        self.lm_lambda = float(lm_lambda)
        self.lm_nu = float(lm_nu)
        self.use_gate = bool(use_gate)
        self.use_whitening = bool(use_whitening)
        self.use_interval = bool(use_interval)
        self.seed = int(seed)
        self.rng = np.random.RandomState(self.seed)
        self.groups = []
        self.W = None
        self.scaler = None
        self.classes_ = None
        self.n_classes_ = None

    def fit(self, x, y, online=False):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y)
        self.classes_, y_index = np.unique(y, return_inverse=True)
        self.n_classes_ = int(self.classes_.size)
        self.scaler = MinMaxScaler().fit(x)
        scaled = self.scaler.transform(x)
        self.groups = []
        if online:
            self._fit_online(scaled, y_index)
        else:
            self._fit_batch(scaled, y_index)
        return self

    def predict_scores(self, x):
        scaled = self.scaler.transform(np.asarray(x, dtype=float))
        return self.design_matrix(scaled) @ self.W

    def predict(self, x):
        index = np.argmax(self.predict_scores(x), axis=1)
        return self.classes_[index]

    def design_matrix(self, x_scaled):
        blocks = [group.columns(x_scaled) for group in self.groups]
        return np.concatenate(blocks, axis=1)

    def n_subsystems_kept(self):
        return int(sum(len(group.subsystems) for group in self.groups))

    def augmented_width(self):
        if self.W is None:
            return 0
        return int(self.W.shape[0])

    def n_parameters(self):
        count = 0 if self.W is None else int(self.W.size)
        for group in self.groups:
            count += group.enhancement.n_parameters()
            for subsystem in group.subsystems:
                count += int(subsystem.pack().size)
        return count

    def _new_subsystem(self, x_scaled, y):
        subsystem = initialize_subsystem(
            x_scaled,
            y,
            n_rules=self.n_rules,
            n_features=self.n_features,
            n_classes=self.n_classes_,
            rng=self.rng,
            cluster_fraction=self.cluster_fraction,
            mf=self.mf,
            n_bootstrap=self.n_bootstrap,
            use_gate=self.use_gate,
            use_whitening=self.use_whitening,
            use_interval=self.use_interval,
        )
        subsystem.lm_lambda = self.lm_lambda
        return subsystem

    def _enhancement_for(self, in_dim):
        widths = split_enhancement_nodes(self.n_enhancement, self.n_enhancement_groups)
        return Enhancement(in_dim, widths, self.rng)

    def _fit_batch(self, x_scaled, y):
        subsystems = [
            self._new_subsystem(x_scaled, y) for _ in range(self.n_subsystems)
        ]
        in_dim = sum(subsystem.n_rules for subsystem in subsystems)
        self.groups = [FeatureGroup(subsystems, self._enhancement_for(in_dim))]
        design = self.design_matrix(x_scaled)
        targets = one_hot(y, self.n_classes_)
        self.W = ridge_solve(design, targets, self.lam)

    def _scores_scaled_row(self, x_row):
        row = np.asarray(x_row, dtype=float).reshape(1, -1)
        return (self.design_matrix(row) @ self.W).ravel()

    def _objective(self, x_scaled, y):
        design = self.design_matrix(x_scaled)
        targets = one_hot(y, self.n_classes_)
        return ridge_objective(design, targets, self.W, self.lam)

    def _set_weights(self, x_scaled, y, factor=None, previous_design=None):
        design = self.design_matrix(x_scaled)
        targets = one_hot(y, self.n_classes_)
        if factor is not None and previous_design is not None and design.shape[1] > previous_design.shape[1]:
            new_columns = design[:, previous_design.shape[1]:]
            try:
                factor.add_block(previous_design, new_columns)
                rhs = np.vstack([previous_design.T @ targets, new_columns.T @ targets])
                self.W = factor.solve(rhs)
                return design, factor
            except np.linalg.LinAlgError:
                pass
        self.W = ridge_solve(design, targets, self.lam)
        try:
            factor = BlockCholesky(design, self.lam)
        except np.linalg.LinAlgError:
            factor = None
        return design, factor

    def _try_expand(self, x_scaled, y, train_index, val_index, factor, design):
        before = self._objective(x_scaled[val_index], y[val_index])
        subsystem = self._new_subsystem(x_scaled[train_index], y[train_index])
        self.groups.append(FeatureGroup([subsystem], self._enhancement_for(subsystem.n_rules)))
        saved_w = self.W
        new_design, new_factor = self._set_weights(
            x_scaled[train_index], y[train_index], factor, design
        )
        after = self._objective(x_scaled[val_index], y[val_index])
        if after < before:
            return True, new_design, new_factor
        self.groups.pop()
        self.W = saved_w
        return False, design, factor

    def _fit_online(self, x_scaled, y):
        n_samples = y.shape[0]
        order = self.rng.permutation(n_samples)
        n_val = max(1, int(round(0.1 * n_samples)))
        if n_val >= n_samples:
            n_val = max(1, n_samples // 5)
        val_index = order[:n_val]
        train_index = order[n_val:]
        subsystems = [
            self._new_subsystem(x_scaled[train_index], y[train_index])
            for _ in range(self.n_subsystems)
        ]
        in_dim = sum(subsystem.n_rules for subsystem in subsystems)
        self.groups = [FeatureGroup(subsystems, self._enhancement_for(in_dim))]
        design, factor = self._set_weights(x_scaled[train_index], y[train_index])
        mean = 0.0
        variance = 0.0
        smoothed = 0.0
        last_expansion = -10 ** 9
        refractory = max(1, int(round(self.t_ref_ratio * train_index.size)))
        for step, row in enumerate(train_index):
            target = np.zeros(self.n_classes_)
            target[y[row]] = 1.0
            residual = float(np.sum((target - self._scores_scaled_row(x_scaled[row])) ** 2))
            limit = mean + self.kappa * np.sqrt(max(variance, 0.0))
            smoothed = self.eta * smoothed + (1.0 - self.eta) * residual
            if (
                smoothed > limit
                and (step - last_expansion) > refractory
                and self.n_subsystems_kept() < self.m_max
                and step > 0
            ):
                accepted, design, factor = self._try_expand(
                    x_scaled, y, train_index, val_index, factor, design
                )
                if accepted:
                    last_expansion = step
            for group in self.groups:
                for subsystem in group.subsystems:
                    lm_step(
                        self,
                        subsystem,
                        x_scaled[row],
                        target,
                        nu=self.lm_nu,
                    )
            design, factor = self._set_weights(x_scaled[train_index], y[train_index])
            mean = self.eta * mean + (1.0 - self.eta) * residual
            variance = self.eta * variance + (1.0 - self.eta) * (residual - mean) ** 2
