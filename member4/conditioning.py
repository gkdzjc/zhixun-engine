"""Training-only operating-condition normalization for the C task."""

from __future__ import annotations

import numpy as np


VERSION = "condition-sensor-scaling-v1"
SETTINGS_START = 21
FEATURE_COUNT = 24


def _kmeans(settings: np.ndarray, clusters: int, seed: int = 42):
    """Small deterministic k-means implementation without a new runtime dependency."""

    unique = np.unique(np.round(settings, 8), axis=0)
    clusters = max(1, min(int(clusters), len(unique)))
    rng = np.random.default_rng(seed)
    centers = [unique[rng.integers(len(unique))]]
    for _ in range(1, clusters):
        distances = np.min(
            np.stack(
                [np.sum((unique - center) ** 2, axis=1) for center in centers]
            ),
            axis=0,
        )
        total = float(distances.sum())
        if total <= 1e-15:
            centers.append(unique[rng.integers(len(unique))])
        else:
            centers.append(unique[rng.choice(len(unique), p=distances / total)])
    centers = np.asarray(centers, dtype=np.float64)

    labels = None
    for _ in range(60):
        distances = ((settings[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        next_labels = distances.argmin(axis=1)
        if labels is not None and np.array_equal(labels, next_labels):
            break
        labels = next_labels
        for index in range(clusters):
            members = settings[labels == index]
            if len(members):
                centers[index] = members.mean(axis=0)
    return centers


def fit_condition_normalizer(
    features: np.ndarray,
    *,
    clusters: int = 8,
    seed: int = 42,
    sensor_clip: float = 0.0,
) -> dict:
    """Fit settings clustering and per-condition sensor statistics."""

    if (
        isinstance(sensor_clip, bool)
        or not isinstance(sensor_clip, (int, float))
        or sensor_clip < 0
    ):
        raise ValueError("sensor_clip must be a non-negative number")
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != FEATURE_COUNT:
        raise ValueError("C condition normalization requires 24 input features")
    settings = x[:, SETTINGS_START:]
    settings_mean = settings.mean(axis=0)
    settings_scale = settings.std(axis=0)
    settings_scale[settings_scale < 1e-12] = 1.0
    normalized_settings = (settings - settings_mean) / settings_scale
    centers = _kmeans(normalized_settings, clusters, seed)
    labels = ((normalized_settings[:, None, :] - centers[None, :, :]) ** 2).sum(
        axis=2
    ).argmin(axis=1)

    sensor_mean = np.zeros((len(centers), SETTINGS_START), dtype=np.float64)
    sensor_scale = np.ones_like(sensor_mean)
    for index in range(len(centers)):
        members = x[labels == index, :SETTINGS_START]
        if not len(members):
            continue
        sensor_mean[index] = members.mean(axis=0)
        scale = members.std(axis=0)
        scale[scale < 1e-12] = 1.0
        sensor_scale[index] = scale

    return {
        "version": VERSION,
        "feature_count": FEATURE_COUNT,
        "settings_start": SETTINGS_START,
        "settings_mean": settings_mean.tolist(),
        "settings_scale": settings_scale.tolist(),
        "centers": centers.tolist(),
        "sensor_mean": sensor_mean.tolist(),
        "sensor_scale": sensor_scale.tolist(),
        "sensor_clip": float(sensor_clip),
    }


def model_inputs(model, features: np.ndarray) -> np.ndarray:
    """Map raw C inputs into the parent model's existing normalized input space."""

    x = np.asarray(features, dtype=np.float64)
    normalizer = (getattr(model, "meta", {}) or {}).get("condition_normalizer")
    if not isinstance(normalizer, dict) or normalizer.get("version") != VERSION:
        return x
    if x.ndim != 2 or x.shape[1] != FEATURE_COUNT:
        raise ValueError("C condition normalization requires 24 input features")

    settings_mean = np.asarray(normalizer["settings_mean"], dtype=np.float64)
    settings_scale = np.asarray(normalizer["settings_scale"], dtype=np.float64)
    centers = np.asarray(normalizer["centers"], dtype=np.float64)
    sensor_mean = np.asarray(normalizer["sensor_mean"], dtype=np.float64)
    sensor_scale = np.asarray(normalizer["sensor_scale"], dtype=np.float64)

    transformed = np.empty_like(x)
    transformed[:, SETTINGS_START:] = (
        x[:, SETTINGS_START:] - settings_mean
    ) / settings_scale
    labels = (
        (
            transformed[:, None, SETTINGS_START:]
            - centers[None, :, :]
        )
        ** 2
    ).sum(axis=2).argmin(axis=1)
    transformed[:, :SETTINGS_START] = (
        x[:, :SETTINGS_START] - sensor_mean[labels]
    ) / sensor_scale[labels]
    sensor_clip = float(normalizer.get("sensor_clip", 0.0))
    if sensor_clip > 0:
        transformed[:, :SETTINGS_START] = np.clip(
            transformed[:, :SETTINGS_START],
            -sensor_clip,
            sensor_clip,
        )

    # Model.predict/model.fit normalize by subtracting mean and dividing by scale.
    # This inverse mapping makes that unchanged parent state consume ``transformed``.
    return (
        np.asarray(model.mean, dtype=np.float64)
        + np.asarray(model.scale, dtype=np.float64) * transformed
    )


def predict(model, features: np.ndarray) -> np.ndarray:
    """Predict from raw public features while honoring checkpoint metadata."""

    return model.predict(model_inputs(model, features))
