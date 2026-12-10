import warnings

import numpy as np
import pandas as pd
import pytest

from shapsure import SeedRanking

NAMES = ["a", "b", "c", "d", "e"]


def _ranking(theta, sd=0.05, m=12, seed=0, **kw):
    rng = np.random.default_rng(seed)
    G = np.asarray(theta) + rng.normal(0, sd, (m, len(theta)))
    return SeedRanking.from_importances(G, NAMES, n_boot=400, **kw)


def test_table_and_top_k():
    r = _ranking([5, 4, 1.02, 1.0, 0.1])
    t = r.table(k=3)
    assert list(t.feature[:2]) == ["a", "b"]
    assert list(t["rank"]) == [1, 2, 3, 4, 5]
    tk = r.top_k(3)
    assert tk.certain == ["a", "b"]
    assert set(tk.uncertain) == {"c", "d"}          # tied around the cut-off
    assert "e" not in tk.possible
    assert "Top 3: 2 certain, 2 uncertain" in r.summary(k=3)


def test_from_dataframe_keeps_names():
    G = pd.DataFrame(np.random.default_rng(0).normal(1, 0.1, (10, 5)), columns=NAMES)
    assert SeedRanking.from_importances(G, n_boot=100).features == NAMES


def test_compare_flags_real_change_not_noise():
    before = _ranking([5, 4, 3, 2, 1], seed=1)
    after = _ranking([5, 4, 3, 2, 1], seed=2)
    assert (before.compare(after).verdict == "within noise").all()
    moved = _ranking([1, 4, 3, 2, 5], seed=3)                # a and e swap
    c = before.compare(moved).set_index("feature")
    assert c.loc["a", "verdict"] == "moved down"
    assert c.loc["e", "verdict"] == "moved up"
    assert c.loc["b", "verdict"] == "within noise"


def test_warnings_for_few_or_identical_models():
    with pytest.warns(UserWarning, match="fewer than 10"):
        _ranking([3, 2, 1, 0.5, 0.1], m=5)
    with pytest.warns(UserWarning, match="does not depend on the seed"):
        SeedRanking.from_importances(np.tile([3.0, 2, 1, 0.5, 0.1], (10, 1)), NAMES)


def test_fit_with_xgboost():
    xgb = pytest.importorskip("xgboost")
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=600, n_features=8, n_informative=4,
                               n_redundant=2, random_state=0)
    X = pd.DataFrame(X, columns=[f"f{j}" for j in range(8)])
    model = xgb.XGBClassifier(n_estimators=30, max_depth=3, subsample=0.7,
                              colsample_bytree=0.6, n_jobs=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                   # 10 seeds: no warning expected
        r = SeedRanking.fit(model, X, y, n_seeds=10, n_boot=300)
    assert r.n_models == 10 and len(r.models) == 10
    t = r.table(k=3)
    assert set(t.columns) >= {"feature", "importance", "rank", "rank_low", "rank_high", "top_3"}
    assert ((t.rank_low <= t["rank"]) & (t["rank"] <= t.rank_high)).all()


def test_fit_with_lightgbm():
    lgb = pytest.importorskip("lightgbm")
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=500, n_features=6, random_state=1)
    model = lgb.LGBMClassifier(n_estimators=30, subsample=0.7, subsample_freq=1,
                               colsample_bytree=0.7, verbose=-1)
    r = SeedRanking.fit(model, X, y, n_seeds=10, n_boot=200)
    assert r.features == [f"x{j}" for j in range(6)]


def test_plot_smoke():
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    ax = _ranking([5, 4, 1.02, 1.0, 0.1]).plot(k=3)
    assert len(ax.patches) >= 5


def test_fit_with_xgboost_regressor():
    xgb = pytest.importorskip("xgboost")
    from sklearn.datasets import make_regression
    X, y = make_regression(n_samples=400, n_features=6, n_informative=3, random_state=0)
    model = xgb.XGBRegressor(n_estimators=30, subsample=0.7, colsample_bytree=0.7, n_jobs=1)
    r = SeedRanking.fit(model, X, y, n_seeds=10, n_boot=200)
    assert len(r.table()) == 6


def test_fit_with_pandas_categoricals():
    xgb = pytest.importorskip("xgboost")
    rng = np.random.default_rng(0)
    n = 500
    X = pd.DataFrame({"num": rng.normal(size=n),
                      "cat": pd.Categorical(rng.choice(["a", "b", "c"], n)),
                      "noise": rng.normal(size=n)})
    y = ((X.num + (X.cat == "a")) > 0.5).astype(int)
    model = xgb.XGBClassifier(n_estimators=30, subsample=0.7, colsample_bytree=0.7,
                              enable_categorical=True, tree_method="hist", n_jobs=1)
    r = SeedRanking.fit(model, X, y, n_seeds=10, n_boot=200)
    assert r.table().feature.iloc[-1] == "noise"
