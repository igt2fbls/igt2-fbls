"""Numerical constants fixed by the manuscript."""

# Exponent of the generalized Gaussian is clipped to this interval.
P_MIN = 0.5
P_MAX = 2.0

# Floor on u = z^2 and clip on |z| in whitened units.
U_FLOOR = 1e-12
Z_CLIP = 4.0

# Stabilizer in the normalized rule contribution.
EPS0 = 1e-8

# Diagonal load that keeps a rule covariance positive definite.
COV_LOAD = 1e-6

# Gate initialization maps the least and most relevant coordinates to these values.
G0 = 0.35

# Footprint width is at most this fraction of the shape regulator.
RHO_FOU = 0.3

# Bootstrap replicas of the partition used to seed the footprint width.
N_BOOTSTRAP = 10

# Fuzzy c-means fuzzifier.
MF = 2.0
