"""One bounded linearized update of the existing C checkpoint's hidden layer."""
from __future__ import annotations

import numpy as np


def hidden_adjustment(model, train_x, train_y):
    """Fit first-layer increments using only the current model and training rows."""
    y = np.asarray(train_y, dtype=float)
    if len(y) > 16384:
        indices = np.random.default_rng(42).choice(len(y), 16384, replace=False)
        train_x, y = train_x[indices], y[indices]
    long_life = (y > 200) & (y <= 300)
    far_life = y > 300
    if min(long_life.sum(), far_life.sum()) < 32:
        return None
    inputs = model.normalized(train_x)
    hidden, logits = model.forward(inputs)
    scale = model.meta["target_scale"]
    prediction = logits[:, 0] * scale + model.meta["target_mean"]
    residual = y - prediction
    under = (y > 75) & (y <= 200) & (residual > 30)
    over = (y <= 200) & (prediction >= 140) & (residual < -40)
    severe_over = over & (prediction >= 200) & (residual < -60)
    if min(under.sum(), over.sum()) < 32:
        return None
    weights = np.where(y <= 200, 1., .55)
    for mask, mass in ((under, .15), (over, .12), (severe_over, .10),
                       (long_life, .05), (far_life, .08)):
        if mask.sum() >= 32:
            weights += mass * mask / mask.mean()
    weights /= weights.sum()

    # Linearize tanh at the selected checkpoint. Compute products with the
    # regularized normal matrix without materializing a row-by-parameter matrix.
    x = np.column_stack((inputs, np.ones(len(y))))
    jacobian = (1. - hidden**2) * model.params["w2"][:, 0]
    gradient = x.T @ (jacobian * (weights * residual / scale)[:, None])
    direction = gradient.copy()
    delta = np.zeros_like(gradient)
    for _ in range(16):
        norm_sq = np.sum(gradient**2)
        if norm_sq < 1e-20:
            break
        change = np.sum((x @ direction) * jacobian, axis=1)
        product = x.T @ (jacobian * (weights * change)[:, None]) + .012 * direction
        step = norm_sq / np.sum(direction * product)
        delta += step * direction
        gradient -= step * product
        direction = gradient + (np.sum(gradient**2) / norm_sq) * direction

    change = scale * np.sum((x @ delta) * jacobian, axis=1)
    delta *= min(1., .12 / max(np.abs(delta).max(), 1e-12),
                 3. / max(np.sqrt(np.mean(change**2)), 1e-12))
    return delta
