"""Sample-wise Levenberg--Marquardt step on one subsystem.

The Jacobian is a forward difference of the class scores with respect to the
packed subsystem parameters. The step and the gain ratio follow the update
in the manuscript: the parameter moves by (J^T J + lam I)^{-1} J^T e, with
e = y* - y_hat, and lam is divided or multiplied by nu according to rho.
"""

import numpy as np


def lm_step(model, subsystem, x_row, y_row, nu=10.0, difference=1e-5):
    theta = subsystem.pack()
    base = model._scores_scaled_row(x_row)
    error = np.asarray(y_row, dtype=float) - base
    n_outputs = error.shape[0]
    n_params = theta.size
    jacobian = np.zeros((n_outputs, n_params))
    for index in range(n_params):
        theta[index] += difference
        subsystem.unpack(theta)
        shifted = model._scores_scaled_row(x_row)
        jacobian[:, index] = (shifted - base) / difference
        theta[index] -= difference
    subsystem.unpack(theta)
    normal = jacobian.T @ jacobian
    lam = subsystem.lm_lambda
    normal.flat[:: n_params + 1] += lam
    gradient = jacobian.T @ error
    try:
        delta = np.linalg.solve(normal, gradient)
    except np.linalg.LinAlgError:
        delta = np.linalg.lstsq(normal, gradient, rcond=None)[0]
    subsystem.unpack(theta + delta)
    new_error = np.asarray(y_row, dtype=float) - model._scores_scaled_row(x_row)
    actual = float(np.dot(error, error) - np.dot(new_error, new_error))
    predicted_direction = jacobian @ delta
    denom = float(
        np.dot(predicted_direction, lam * delta)
        + 0.5 * np.dot(delta, jacobian.T @ predicted_direction)
    )
    rho = actual / (denom + 1e-12)
    if rho > 0.0:
        subsystem.project()
        subsystem.lm_lambda = max(lam / nu, 1e-8)
    else:
        subsystem.unpack(theta)
        subsystem.lm_lambda = min(lam * nu, 1e8)
    return subsystem.lm_lambda
