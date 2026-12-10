# shapsure

**Know which SHAP features you can trust.**

[![tests](https://github.com/karol-duda/shapsure/actions/workflows/tests.yml/badge.svg)](https://github.com/karol-duda/shapsure/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Retrain a gradient-boosted model with a different random seed and you get the
same accuracy but a different SHAP ranking. `shapsure` trains a few seeded copies
of your model and attaches a **simultaneous confidence interval to every
feature's rank**. You then know which top features are certain and which are
noise from the seed.

<p align="center"><img src="docs/example.png" width="640" alt="Rank intervals for an XGBoost model"></p>

## Why this matters

In fraud, AML and credit risk, SHAP rankings become part of the record: alert
narratives, reason codes, model validation reports, drift dashboards. In a
benchmark on 590,000 card transactions, 30 XGBoost models with practically the
same PR-AUC agreed on only **about 70% of their top-5 SHAP features**
([evidence](#evidence)). A single model's ranking therefore mixes signal with
the luck of the seed. Nobody can tell which part is which unless the
uncertainty is measured.

`shapsure` answers three practical questions:

| Question | Call |
|---|---|
| Which features are *certainly* in my top k? | `ranking.top_k(10)` |
| After a retrain, which features really moved and which are noise? | `before.compare(after)` |
| What should the report show? | `ranking.table(k=10)`, `ranking.plot(k=10)` |

## Install

```bash
pip install "shapsure[xgboost,plot] @ git+https://github.com/karol-duda/shapsure"
```

The core needs only numpy, pandas, scipy and scikit-learn. XGBoost and LightGBM
models are explained with their built-in exact TreeSHAP. Other tree models use
`shap.TreeExplainer` (install the `shap` extra).

## Quick start

```python
from xgboost import XGBClassifier
from shapsure import SeedRanking

model = XGBClassifier(n_estimators=200, max_depth=3, subsample=0.8, colsample_bytree=0.5)
ranking = SeedRanking.fit(model, X_train, y_train, n_seeds=20)

print(ranking.summary(k=5))
ranking.plot(k=5)
```

```text
SeedRanking: 20 models, 30 features, 90% simultaneous rank intervals (maxt)
Top 5: 4 certain, 3 uncertain
  certain:   worst concave points, worst area, mean concave points, worst perimeter
  uncertain: worst texture, worst concavity, worst radius
```

On the same data, the 20 single models gave **6 different top-5 lists**.
`shapsure` gives one answer that holds across seeds: four features are certain,
and three compete for the last place. Full script:
[`examples/quickstart.py`](examples/quickstart.py).

`ranking.table(k=5)` returns the full picture as a DataFrame:

| feature | importance | importance_std | rank | rank_low | rank_high | top_5 |
|---|---|---|---|---|---|---|
| worst concave points | 0.866 | 0.058 | 1 | 1 | 2 | certain |
| worst area | 0.787 | 0.102 | 2 | 1 | 4 | certain |
| … | | | | | | |
| worst texture | 0.580 | 0.030 | 5 | 5 | 7 | uncertain |

### Retrain monitoring: drift or noise?

```python
before = SeedRanking.fit(model, X_jan, y_jan, n_seeds=10)
after  = SeedRanking.fit(model, X_feb, y_feb, n_seeds=10)
before.compare(after)   # verdict per feature: "moved up", "moved down" or "within noise"
```

A feature is flagged only when its two rank intervals do not overlap. The test
is deliberately conservative: it will not raise alarms for changes that seed
noise alone can produce.

### Already have per-model importances?

```python
ranking = SeedRanking.from_importances(G, feature_names)   # G: (n_models, n_features)
```

This works for any model family and any importance measure, as long as each
row comes from an independently seeded model.

## How it works

1. Train *m* copies of the model that differ only in the random seed (row and
   column subsampling make the seed matter).
2. For each copy, compute global importance: mean |SHAP| over the explanation
   rows.
3. Compare every pair of features on the same *m* models. Substitute features
   are negatively correlated across seeds, and pairing uses that.
4. Declare *A ≻ B* only when the difference exceeds a critical value that holds
   **for all pairs at once**. The critical value comes from a bootstrap of the
   maximum studentised deviation.
5. A feature's rank interval runs from 1 + (features declared above it) to
   *p* − (features declared below it).

This is the simultaneous rank inference of
[Mogstad, Romano, Shaikh & Wilhelm (2024)](https://www.nber.org/papers/w26883),
applied to the variability across retraining seeds. `method="holm"` gives a
bootstrap-free alternative. It is valid but much wider when there are many
features.

## Evidence

The method was evaluated in **[shapstab](https://github.com/karol-duda/dss_thesis_aml_shap)**,
a frozen and hash-checked benchmark built on my MSc thesis. It uses 30
independent replicates, temporal splits without leakage, and a tamper-evident
log of every run. The intervals from 10 seeds were checked against the ranks
from **100 independent held-out models**:

| | IEEE-CIS (590k payments, 440 features) | IBM AMLworld (3.9M transfers, 30 features) |
|---|---|---|
| Simultaneous coverage, top 30 ranks (target ≥ 0.90) | **1.00** | **0.97** |
| Mean interval width | 12 ranks | 4.5 ranks |
| Features certain in the top 10 (average) | 8 | 8 |
| Features wrongly marked certain | **0** | **0** |
| Without the multiplicity correction | coverage 0.60 | coverage 0.50 |

<p align="center"><img src="docs/benchmark_rank_intervals.png" width="900" alt="Rank intervals on IEEE-CIS and AMLworld"></p>

Other results from the same benchmark:
- Averaging SHAP over 20–30 seeds raises top-5 agreement from about 0.70 to
  0.94–1.00 at no loss of PR-AUC.
- With the same number of models, DASH (Caraker et al., 2026), a recent and much
  more expensive method, was no more stable than plain seed averaging.

<p align="center"><img src="docs/benchmark_stability_vs_m.png" width="900" alt="Stability vs number of seeds"></p>

## Good to know

- **The seed has to matter.** With `subsample=1` and `colsample_bytree=1` an
  XGBoost model is (almost) deterministic. `shapsure` warns when all copies are
  identical.
- **Use at least 10 seeds.** In simulations, max-t intervals from 5 seeds were too
  narrow (coverage 0.66 instead of 0.90). From 10 seeds coverage was at or above
  nominal.
- **What is covered.** The target is the expected importance over seeds, for
  this model, these data and this explanation sample. Uncertainty from
  resampling the data or from model misspecification is a different question.
- **Scope.** Binary classification and regression. Multiclass is not supported
  yet.
- **Status.** Alpha. The benchmark results are from a development split; the
  held-out confirmation is still to be run.

## Related work

- Mogstad, Romano, Shaikh & Wilhelm (2024). *Inference for Ranks with
  Applications to Mobility across Neighbourhoods and Academic Achievement across
  Countries.* Review of Economic Studies 91(1).
- Neuhof & Benjamini (2024). *Confident Feature Ranking.* AISTATS. Rank
  intervals for sampling variability of the data; `shapsure` targets
  variability across retraining seeds.
- Caraker, Arnold & Rhoads (2026). DASH, arXiv:2603.22346. Stability through
  diverse model populations.

## Citation

```bibtex
@software{duda_shapsure_2026,
  author = {Duda, Karol},
  title  = {shapsure: rank intervals for SHAP feature importance across retraining seeds},
  year   = {2026},
  url    = {https://github.com/karol-duda/shapsure}
}
```

## License

MIT
