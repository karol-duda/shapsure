"""Matplotlib view of a SeedRanking."""

from __future__ import annotations

CERTAIN, UNCERTAIN, OUT = "#257de0", "#f47230", "#b8b8b8"
INK, MUTED, GRID = "#191919", "#666666", "#ececec"


def plot_ranking(ranking, k: int = 10, top: int = 20, ax=None, title: str | None = None):
    try:
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        from matplotlib.ticker import MaxNLocator
    except ImportError as e:  # pragma: no cover
        raise ImportError("plotting needs matplotlib: pip install matplotlib") from e

    t = ranking.table(k).head(top)
    n = len(t)
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 0.3 * n + 1.4))
    colours = {"certain": CERTAIN, "uncertain": UNCERTAIN, "out": OUT}
    for i, row in enumerate(t.itertuples()):
        y = n - 1 - i
        ax.barh(y, row.rank_high - row.rank_low + 0.8, left=row.rank_low - 0.4,
                height=0.56, color=colours[getattr(row, f"top_{k}")], zorder=2)
        ax.plot(row.rank, y, "o", ms=4.5, color=INK, zorder=3)
    ax.axvline(k + 0.5, color=MUTED, ls="--", lw=1, zorder=1)
    ax.set_yticks(range(n))
    ax.set_yticklabels(list(t.feature)[::-1])
    ax.set_ylim(-0.6, n - 0.4)
    xmax = min(int(t.rank_high.max()), max(top + 5, k + 5))
    ax.set_xlim(0.3, xmax + 0.7)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("rank (1 = most important)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(title or f"Feature ranks with {ranking.level:.0%} intervals "
                          f"over {ranking.n_models} seeds", loc="left", fontsize=11)
    handles = [Patch(color=CERTAIN, label=f"certain top-{k}"),
               Patch(color=UNCERTAIN, label="uncertain"),
               Patch(color=OUT, label=f"outside top-{k}"),
               Line2D([], [], color=INK, marker="o", ms=4.5, lw=0, label="point rank")]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=8.5)
    return ax
