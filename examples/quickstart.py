"""shapsure quick start on the German credit data (credit-g, OpenML).

Run:  python examples/quickstart.py
Writes docs/example.png and prints the outputs shown in the README.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from sklearn.datasets import fetch_openml
from xgboost import XGBClassifier

from shapsure import SeedRanking

# 1,000 loan applicants, 20 features, target: bad credit risk (downloaded once from OpenML)
data = fetch_openml("credit-g", version=1, as_frame=True)
X, y = data.data, (data.target == "bad").astype(int)
model = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.5,
                      enable_categorical=True, tree_method="hist", n_jobs=4)

# 1. Train 20 copies that differ only in their seed, and rank with uncertainty.
ranking = SeedRanking.fit(model, X, y, n_seeds=20)

# 2. The problem: each single model tells a slightly different story.
singles = [tuple(sorted(row.nlargest(5).index)) for _, row in ranking.importances.iterrows()]
print(f"20 single models on the same data: {len(set(singles))} different top-5 lists\n")

# 3. The fix: say which positions are certain.
print(ranking.summary(k=5), "\n")
print(ranking.table(k=5).head(10).round(4).to_string(index=False), "\n")

# 4. After a "retrain": same data, 20 new seeds. Is anything really different?
retrained = SeedRanking.fit(model, X, y, seeds=range(100, 120))
changes = ranking.compare(retrained)
print("Features that moved beyond seed noise:",
      int((changes.verdict != "within noise").sum()))

ax = ranking.plot(k=5, top=15, title="German credit risk: XGBoost, 20 seeds, 90% rank intervals")
fig = ax.figure
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "docs" / "example.png"
fig.savefig(out, dpi=150)
print("Saved", out.name)
