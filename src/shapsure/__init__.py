"""shapsure: know which SHAP features you can trust.

Retrain a tree model with another random seed and its SHAP ranking changes.
shapsure trains several seeded copies, ranks features by mean |SHAP|, and gives
every rank a simultaneous confidence interval, so you can see which top-k
features are certain and which are within seed noise.

>>> from shapsure import SeedRanking
>>> ranking = SeedRanking.fit(model, X_train, y_train, n_seeds=10)
>>> print(ranking.summary(k=10))
"""

from .intervals import rank_intervals
from .ranking import SeedRanking, TopK

__all__ = ["SeedRanking", "TopK", "rank_intervals"]
__version__ = "0.1.0"
