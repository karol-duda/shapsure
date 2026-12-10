"""SeedRanking: a SHAP feature ranking that carries its own uncertainty."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

from ._explain import global_importance
from .intervals import rank_intervals

__all__ = ["SeedRanking", "TopK"]

_STATUS = {"in": "certain", "boundary": "uncertain", "out": "out"}


@dataclass(frozen=True)
class TopK:
    """Top-k membership that the data can support.

    ``certain``: in the top k in every ranking consistent with the intervals.
    ``uncertain``: might be in the top k; the seeds cannot decide.
    """
    k: int
    certain: list[str]
    uncertain: list[str]

    @property
    def possible(self) -> list[str]:
        return self.certain + self.uncertain

    def __repr__(self) -> str:
        return (f"TopK(k={self.k}, certain={len(self.certain)}, "
                f"uncertain={len(self.uncertain)})")


@dataclass
class SeedRanking:
    """Feature ranking from several independently seeded models, with
    simultaneous confidence intervals for every feature's rank.

    Build it with :meth:`fit` (trains the models for you) or with
    :meth:`from_importances` (you already have one importance vector per model).
    """

    importances: pd.DataFrame
    level: float = 0.90
    method: str = "maxt"
    n_boot: int = 2000
    random_state: int | None = 0
    models: list = field(default=None, repr=False)

    def __post_init__(self):
        G = self.importances.to_numpy(dtype=float)
        if G.shape[0] < 2:
            raise ValueError("need importances from at least 2 models")
        if G.shape[0] < 10:
            warnings.warn(
                f"only {G.shape[0]} models: with fewer than 10 seeds the max-t "
                "intervals tend to be too narrow; use n_seeds >= 10", stacklevel=3)
        if np.allclose(G, G[0]):
            warnings.warn(
                "importances are identical across models: the model does not depend "
                "on the seed (e.g. no row or column subsampling), so there is no "
                "seed uncertainty to measure", stacklevel=3)
        self._low, self._high = rank_intervals(
            G, self.level, self.method, self.n_boot, self.random_state)

    # ── construction ────────────────────────────────────────────────────────
    @classmethod
    def from_importances(cls, importances, feature_names: Sequence[str] | None = None,
                         **kwargs) -> "SeedRanking":
        """``importances``: array or DataFrame of shape (n_models, n_features)."""
        if isinstance(importances, pd.DataFrame):
            df = importances.copy()
        else:
            arr = np.asarray(importances, dtype=float)
            names = list(feature_names) if feature_names is not None else \
                [f"x{j}" for j in range(arr.shape[1])]
            df = pd.DataFrame(arr, columns=names)
        df.index = pd.RangeIndex(len(df), name="model")
        return cls(df, **kwargs)

    @classmethod
    def fit(cls, estimator, X, y, X_explain=None, n_seeds: int = 10,
            seeds: Sequence[int] | None = None, seed_param: str = "random_state",
            max_explain_rows: int = 5000, fit_params: dict | None = None,
            **kwargs) -> "SeedRanking":
        """Train ``n_seeds`` copies of ``estimator`` that differ only in their seed,
        and rank features by mean |SHAP| with uncertainty.

        ``estimator`` is an unfitted scikit-learn-style tree model (XGBoost,
        LightGBM, or any model ``shap.TreeExplainer`` supports). Its seed must
        matter: use row or column subsampling (e.g. ``subsample=0.8``,
        ``colsample_bytree=0.5``), otherwise every copy is the same model.
        ``X_explain`` defaults to a random sample of ``max_explain_rows`` rows of
        ``X``.
        """
        from sklearn.base import clone

        seeds = list(seeds) if seeds is not None else list(range(n_seeds))
        names = list(X.columns) if hasattr(X, "columns") else \
            [f"x{j}" for j in range(np.shape(X)[1])]
        if X_explain is None:
            n = len(X)
            if n > max_explain_rows:
                idx = np.random.default_rng(0).choice(n, max_explain_rows, replace=False)
                X_explain = X.iloc[idx] if hasattr(X, "iloc") else np.asarray(X)[idx]
            else:
                X_explain = X
        rows, models = [], []
        for s in seeds:
            model = clone(estimator).set_params(**{seed_param: s})
            model.fit(X, y, **(fit_params or {}))
            rows.append(global_importance(model, X_explain))
            models.append(model)
        df = pd.DataFrame(np.array(rows), columns=names)
        df.index = pd.RangeIndex(len(df), name="model")
        return cls(df, models=models, **kwargs)

    # ── results ─────────────────────────────────────────────────────────────
    @property
    def features(self) -> list[str]:
        return list(self.importances.columns)

    @property
    def n_models(self) -> int:
        return len(self.importances)

    def table(self, k: int | None = None) -> pd.DataFrame:
        """One row per feature, most important first: mean importance, its
        standard deviation across seeds, point rank and the rank interval. With
        ``k``, a ``top_k`` column says whether the feature is certainly in,
        uncertain, or certainly out of the top k."""
        mean = self.importances.mean(axis=0)
        df = pd.DataFrame({
            "feature": self.features,
            "importance": mean.to_numpy(),
            "importance_std": self.importances.std(axis=0, ddof=1).to_numpy(),
            "rank_low": self._low,
            "rank_high": self._high,
        })
        df = df.sort_values(["importance", "feature"], ascending=[False, True])
        df.insert(3, "rank", np.arange(1, len(df) + 1))
        if k is not None:
            df[f"top_{k}"] = np.where(df.rank_high <= k, "certain",
                                      np.where(df.rank_low <= k, "uncertain", "out"))
        return df.reset_index(drop=True)

    def top_k(self, k: int) -> TopK:
        t = self.table(k)
        col = t[f"top_{k}"]
        return TopK(k, list(t.feature[col == "certain"]), list(t.feature[col == "uncertain"]))

    def summary(self, k: int = 10) -> str:
        tk = self.top_k(k)
        lines = [f"SeedRanking: {self.n_models} models, {len(self.features)} features, "
                 f"{self.level:.0%} simultaneous rank intervals ({self.method})",
                 f"Top {k}: {len(tk.certain)} certain, {len(tk.uncertain)} uncertain"]
        if tk.certain:
            lines.append("  certain:   " + ", ".join(tk.certain))
        if tk.uncertain:
            lines.append("  uncertain: " + ", ".join(tk.uncertain))
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"SeedRanking(n_models={self.n_models}, n_features={len(self.features)}, "
                f"level={self.level}, method={self.method!r})")

    # ── comparison ──────────────────────────────────────────────────────────
    def compare(self, after: "SeedRanking") -> pd.DataFrame:
        """Which features changed rank between two rankings (e.g. before and
        after a retrain) by more than seed noise.

        A feature has ``moved`` when its two rank intervals do not overlap. This
        is conservative: a real but small change can stay inside the noise.
        Returns all features, changed ones first.
        """
        if set(self.features) != set(after.features):
            raise ValueError("both rankings must have the same features")
        a = self.table().set_index("feature")
        b = after.table().set_index("feature").loc[a.index]
        verdict = np.where(b.rank_high < a.rank_low, "moved up",
                           np.where(b.rank_low > a.rank_high, "moved down", "within noise"))
        out = pd.DataFrame({
            "rank_before": a["rank"], "interval_before": list(zip(a.rank_low, a.rank_high)),
            "rank_after": b["rank"], "interval_after": list(zip(b.rank_low, b.rank_high)),
            "verdict": verdict,
        })
        out["_changed"] = out.verdict != "within noise"
        return (out.sort_values(["_changed", "rank_after"], ascending=[False, True])
                .drop(columns="_changed").reset_index())

    # ── plotting ────────────────────────────────────────────────────────────
    def plot(self, k: int = 10, top: int = 20, ax=None, title: str | None = None):
        """Horizontal rank intervals for the ``top`` features, coloured by
        top-``k`` status. Needs matplotlib."""
        from .plotting import plot_ranking
        return plot_ranking(self, k=k, top=top, ax=ax, title=title)
