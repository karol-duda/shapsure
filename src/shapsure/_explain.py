"""Per-model global SHAP importance for tree models.

XGBoost and LightGBM compute exact TreeSHAP natively, so they need no extra
dependency. Any other model is passed to ``shap.TreeExplainer`` when the
``shap`` package is installed.
"""

from __future__ import annotations

import numpy as np


def _positive_class(values) -> np.ndarray:
    """Return the attribution matrix for the positive class (binary) or the
    single output (regression)."""
    if isinstance(values, list):                       # old shap: one array per class
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:                               # (n, p, n_classes)
        if values.shape[2] > 2:
            raise ValueError("multiclass models are not supported yet")
        values = values[:, :, -1]
    return values


def shap_values(model, X) -> np.ndarray:
    """Local SHAP values of shape (n_rows, n_features)."""
    name = type(model).__module__
    if name.startswith("xgboost"):
        import xgboost as xgb
        booster = model.get_booster() if hasattr(model, "get_booster") else model
        contrib = booster.predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)
        if contrib.ndim == 3:
            raise ValueError("multiclass models are not supported yet")
        return contrib[:, :-1]
    if name.startswith("lightgbm"):
        contrib = model.predict(X, pred_contrib=True)
        contrib = np.asarray(contrib)
        n_feat = X.shape[1]
        if contrib.shape[1] != n_feat + 1:
            raise ValueError("multiclass models are not supported yet")
        return contrib[:, :-1]
    try:
        import shap
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError(
            f"{type(model).__name__} needs the `shap` package: pip install shap") from e
    return _positive_class(shap.TreeExplainer(model).shap_values(X))


def global_importance(model, X) -> np.ndarray:
    """Mean absolute SHAP value of each feature on ``X``."""
    return np.abs(shap_values(model, X)).mean(axis=0)
