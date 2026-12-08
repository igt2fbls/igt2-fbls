"""Cross-validation loops corresponding to the experimental protocol.

The low-dimensional section uses 10-fold cross-validation repeated 30 times
with seeds 0 through 29, and a 5-fold grid inside each training fold. Image
and volumetric runs use a caller-supplied split. Nothing here downloads data.
"""

import numpy as np

from .metrics import classification_report
from .model import IGT2FBLS
from .presets import LOW_DIMENSIONAL_GRID, preset_kwargs


def _class_index(labels, classes):
    mapping = {label: index for index, label in enumerate(classes)}
    return np.array([mapping[label] for label in np.asarray(labels)])


def kfold_indices(n_samples, n_splits, seed):
    rng = np.random.RandomState(seed)
    order = rng.permutation(n_samples)
    folds = np.array_split(order, n_splits)
    for held in range(n_splits):
        test = folds[held]
        train = np.concatenate([folds[i] for i in range(n_splits) if i != held])
        yield train, test


def iter_grid(grid):
    keys = list(grid)
    if not keys:
        yield {}
        return
    head, *rest = keys
    tail = {key: grid[key] for key in rest}
    for value in grid[head]:
        for partial in iter_grid(tail):
            chosen = {head: value}
            chosen.update(partial)
            yield chosen


def select_on_inner_folds(x, y, base_kwargs, grid, n_splits=5, seed=0):
    """Pick the grid point with the highest mean inner-fold accuracy."""
    best_score = -np.inf
    best = {}
    for choice in iter_grid(grid):
        scores = []
        for train, test in kfold_indices(len(y), n_splits, seed):
            kwargs = dict(base_kwargs)
            kwargs.update(choice)
            kwargs["seed"] = seed
            model = IGT2FBLS(**kwargs)
            model.fit(x[train], y[train], online=False)
            pred = model.predict(x[test])
            scores.append(float(np.mean(pred == y[test])))
        score = float(np.mean(scores)) if scores else -np.inf
        if score > best_score:
            best_score = score
            best = choice
    return best, best_score


def repeated_kfold(x, y, preset="low_dimensional", n_splits=10, n_repeats=30, seed0=0,
                   search=False, grid=None, online=False):
    """Outer loop used for the six low-dimensional datasets.

    ``search=False`` trains the reported operating point. ``search=True``
    runs the inner grid on each training fold and does not read the outer
    test fold during that search.
    """
    records = []
    grid = LOW_DIMENSIONAL_GRID if grid is None else grid
    for rep in range(n_repeats):
        for train, test in kfold_indices(len(y), n_splits, seed0 + rep):
            kwargs = preset_kwargs(preset, seed=seed0 + rep)
            if search:
                chosen, _ = select_on_inner_folds(
                    x[train], y[train], kwargs, grid, n_splits=5, seed=seed0 + rep
                )
                kwargs.update(chosen)
            model = IGT2FBLS(**kwargs)
            model.fit(x[train], y[train], online=online)
            pred = model.predict(x[test])
            report = classification_report(
                _class_index(y[test], model.classes_),
                _class_index(pred, model.classes_),
                model.n_classes_,
            )
            report["repeat"] = rep
            report["augmented_width"] = model.augmented_width()
            report["n_parameters"] = model.n_parameters()
            records.append(report)
    return records


def holdout_eval(x_train, y_train, x_test, y_test, preset, seed=0, online=False, **overrides):
    """Official-split evaluation used for the image and volumetric benchmarks."""
    model = IGT2FBLS(**preset_kwargs(preset, seed=seed, **overrides))
    model.fit(x_train, y_train, online=online)
    pred = model.predict(x_test)
    report = classification_report(
        _class_index(y_test, model.classes_),
        _class_index(pred, model.classes_),
        model.n_classes_,
    )
    report["augmented_width"] = model.augmented_width()
    report["n_parameters"] = model.n_parameters()
    report["n_subsystems"] = model.n_subsystems_kept()
    return report, model
