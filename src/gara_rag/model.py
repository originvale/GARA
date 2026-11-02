"""GARA entry points and comparators for user-supplied states and gains."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_NAMES
from .gara import GARAEstimator, feature_matrix, fit_gara, predict_gara

PAPER_SEED = 20260829
PAPER_TREES = 350
PAPER_MIN_LEAF = 10


def _xy(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(
        [[float(row[name]) for name in FEATURE_NAMES] for row in rows], dtype=float
    )
    y = np.asarray([float(row["observed_delta"]) for row in rows], dtype=float)
    if x.shape != (len(rows), 32) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("invalid feature or target table")
    return x, y


def fit_direct_gain(rows: list[dict[str, Any]], n_jobs: int = 1) -> ExtraTreesRegressor:
    """Fit the scalar direct-gain forest on development actions."""
    x, y = _xy(rows)
    model = ExtraTreesRegressor(
        n_estimators=PAPER_TREES,
        min_samples_leaf=PAPER_MIN_LEAF,
        random_state=PAPER_SEED,
        max_features=1.0,
        bootstrap=False,
        n_jobs=n_jobs,
    )
    return model.fit(x, y)


def fit_dynamic_benefit(
    rows: list[dict[str, Any]], n_jobs: int = 1
) -> ExtraTreesClassifier:
    x, y = _xy(rows)
    model = ExtraTreesClassifier(
        n_estimators=PAPER_TREES,
        min_samples_leaf=PAPER_MIN_LEAF,
        random_state=PAPER_SEED,
        max_features=1.0,
        bootstrap=False,
        class_weight=None,
        n_jobs=n_jobs,
    )
    return model.fit(x, y > 0)


def predict_direct_gain(model: ExtraTreesRegressor, rows: list[dict[str, Any]]) -> np.ndarray:
    x = feature_matrix(rows)
    return np.asarray(model.predict(x), dtype=float)


def predict_dynamic_benefit(
    model: ExtraTreesClassifier, rows: list[dict[str, Any]]
) -> np.ndarray:
    x = feature_matrix(rows)
    if True not in list(model.classes_):
        return np.zeros(len(rows), dtype=float)
    positive = list(model.classes_).index(True)
    return np.asarray(model.predict_proba(x)[:, positive], dtype=float)


def fit_ridge(rows: list[dict[str, Any]], alpha: float = 10.0):
    """Fit training-only standardization and linear signed-gain regression."""
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("Ridge alpha must be finite and nonnegative")
    x, y = _xy(rows)
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="svd")).fit(x, y)


def predict_ridge(model, rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray(model.predict(feature_matrix(rows)), dtype=float)
