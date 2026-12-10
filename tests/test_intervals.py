import numpy as np
import pytest

from shapsure import rank_intervals


def test_separated_features_get_point_ranks():
    rng = np.random.default_rng(0)
    G = np.array([4.0, 3.0, 2.0, 1.0]) + rng.normal(0, 0.01, (10, 4))
    low, high = rank_intervals(G, n_boot=300)
    assert list(low) == [1, 2, 3, 4] and list(high) == [1, 2, 3, 4]


@pytest.mark.parametrize("method", ["maxt", "holm"])
def test_ties_share_an_interval_and_zeros_span_their_block(method):
    rng = np.random.default_rng(1)
    G = np.zeros((10, 5))
    G[:, 0] = 3 + rng.normal(0, 0.01, 10)
    G[:, 1] = 1 + rng.normal(0, 0.3, 10)
    G[:, 2] = 1 + rng.normal(0, 0.3, 10)
    low, high = rank_intervals(G, method=method, n_boot=300)
    assert (low[0], high[0]) == (1, 1)
    assert (low[1], high[1]) == (2, 3) and (low[2], high[2]) == (2, 3)
    assert (low[3], high[3]) == (4, 5) and (low[4], high[4]) == (4, 5)


@pytest.mark.parametrize("method", ["maxt", "holm"])
def test_simultaneous_coverage_is_near_nominal(method):
    """Gaussian model with near-ties and correlated substitutes."""
    rng = np.random.default_rng(2)
    theta = np.array([5.0, 4.0, 3.9, 3.0, 2.0, 1.95, 1.0, 0.5, 0.4, 0.1])
    truth = np.argsort(np.argsort(-theta)) + 1
    hits = []
    for s in range(150):
        z = rng.normal(0, 0.3, (10, len(theta)))
        z[:, 2] -= 0.7 * z[:, 1]
        low, high = rank_intervals(theta + z, level=0.9, method=method, n_boot=300,
                                   random_state=s)
        hits.append(((low <= truth) & (truth <= high)).all())
    assert np.mean(hits) >= 0.8


def test_intervals_are_valid_ranks():
    G = np.random.default_rng(3).gamma(2.0, 1.0, (12, 25))
    low, high = rank_intervals(G, n_boot=200)
    assert (1 <= low).all() and (low <= high).all() and (high <= 25).all()


def test_input_validation():
    with pytest.raises(ValueError):
        rank_intervals(np.ones((1, 3)))
    with pytest.raises(ValueError):
        rank_intervals(np.ones((5, 3)), method="nope")
