# IGT2-FBLS

The modules follow the architecture and the two learning algorithms in the manuscript:

| Module | Role |
| --- | --- |
| `igt2_fbls/membership.py` | Interval type-2 membership with the adaptive exponent |
| `igt2_fbls/gating.py` | Convex logistic gate for unstructured rules |
| `igt2_fbls/fuzzy_cmeans.py` | Fuzzy c-means, rule covariance, and the whitening matrix |
| `igt2_fbls/initialization.py` | Algorithm 1, including shape, footprint, gate, and Nie–Tan seeding |
| `igt2_fbls/subsystem.py` | One fuzzy subsystem and its normalized rule features |
| `igt2_fbls/enhancement.py` | Random enhancement nodes |
| `igt2_fbls/ridge.py` | Ridge output weights and the block Cholesky update |
| `igt2_fbls/levenberg_marquardt.py` | Sample-wise Levenberg–Marquardt step |
| `igt2_fbls/model.py` | Batch fit and the self-organizing stream (Algorithm 2) |
| `igt2_fbls/presets.py` | Operating points for the low-dimensional, image, ultra-high-dimensional, and volumetric settings |
| `igt2_fbls/protocol.py` | Repeated 10-fold protocol and the inner hyperparameter grid |
| `igt2_fbls/streams.py` | Feature noise, label noise, and the two-shift stream |

Presets record the widths stated for MNIST (`m = 10`, `R = 20`, `n_k = 6`, 3300 enhancement nodes), NORB, and CIFAR-10, and the low-dimensional setting of 8 rules, 2 subsystems, 10 coordinates, and 10 enhancement nodes.