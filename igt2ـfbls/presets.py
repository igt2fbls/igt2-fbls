"""Operating points named in the experimental section.

These dictionaries are the configurations the manuscript reports. They do
not include data. Image widths match the neuron column: m * R rule outputs
plus the enhancement nodes.
"""

LAMBDA_GRID = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
ETA_GRID = [0.90, 0.93, 0.95, 0.97, 0.99]
KAPPA_GRID = [1.0, 1.5, 2.0, 2.5, 3.0]

# Low-dimensional search ranges stated for the inner 5-fold grid.
LOW_DIMENSIONAL_GRID = {
    "lam": LAMBDA_GRID,
    "n_subsystems": [2, 4, 6],
    "n_features": [4, 8, 10],
    "eta": ETA_GRID,
    "kappa": KAPPA_GRID,
}

PRESETS = {
    "low_dimensional": {
        "n_subsystems": 2,
        "n_rules": 8,
        "n_features": 10,
        "n_enhancement": 10,
        "n_enhancement_groups": 1,
        "cluster_fraction": 0.2,
        "lam": 1e-4,
        "eta": 0.95,
        "kappa": 2.0,
        "m_max": 8,
    },
    "mnist": {
        "n_subsystems": 10,
        "n_rules": 20,
        "n_features": 6,
        "n_enhancement": 3300,
        "n_enhancement_groups": 1,
        "cluster_fraction": 0.1,
        "lam": 1e-4,
        "eta": 0.95,
        "kappa": 2.0,
        "m_max": 10,
    },
    "norb": {
        "n_subsystems": 10,
        "n_rules": 20,
        "n_features": 6,
        "n_enhancement": 4800,
        "n_enhancement_groups": 1,
        "cluster_fraction": 0.1,
        "lam": 1e-4,
        "eta": 0.95,
        "kappa": 2.0,
        "m_max": 10,
    },
    "cifar10": {
        "n_subsystems": 12,
        "n_rules": 25,
        "n_features": 10,
        "n_enhancement": 6900,
        "n_enhancement_groups": 1,
        "cluster_fraction": 0.1,
        "lam": 1e-4,
        "eta": 0.95,
        "kappa": 2.0,
        "m_max": 12,
    },
    # Midpoint of the reported range: 4--8 rules, 4--10 subsystems,
    # at most 10 coordinates, 10--40 enhancement nodes.
    "ultrahigh": {
        "n_subsystems": 6,
        "n_rules": 6,
        "n_features": 10,
        "n_enhancement": 20,
        "n_enhancement_groups": 1,
        "cluster_fraction": 0.2,
        "lam": 1e-3,
        "eta": 0.95,
        "kappa": 2.0,
        "m_max": 10,
    },
    "medmnist3d": {
        "n_subsystems": 8,
        "n_rules": 8,
        "n_features": 10,
        "n_enhancement": 40,
        "n_enhancement_groups": 1,
        "cluster_fraction": 0.1,
        "lam": 1e-4,
        "eta": 0.95,
        "kappa": 2.0,
        "m_max": 10,
    },
}


def preset_kwargs(name, seed=0, **overrides):
    if name not in PRESETS:
        known = ", ".join(sorted(PRESETS))
        raise KeyError("unknown preset %r; expected one of %s" % (name, known))
    kwargs = dict(PRESETS[name])
    kwargs["seed"] = seed
    kwargs.update(overrides)
    return kwargs
