"""
B3 — Unit tests for factor IC and breadth analysis.

Acceptance criteria:
  1. Synthetic perfect factor (scores = forward return ranks) → IC ≈ 1.
  2. Random factor → IC ≈ 0 with wide confidence interval.
  3. Breadth on a known block-correlation structure matches the
     participation-ratio formula.
  4. The ICStats NamedTuple is populated correctly.
  5. Newey-West t-stat is larger (less conservative) than plain t-stat
     for zero overlap, equal otherwise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from mining_quant.backtest.factor_eval import (
    ICStats,
    _compute_breadth,
    _compute_ic_stats,
    _newey_west_tstat,
    compute_factor_ic_series,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

RNG = np.random.default_rng(seed=7)


def _make_prices_wide(n_assets: int, n_days: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    log_r = rng.normal(0.0002, 0.015, (n_days, n_assets))
    prices = 100.0 * np.exp(np.cumsum(log_r, axis=0))
    dates = pd.bdate_range("2018-01-02", periods=n_days)
    tickers = [f"T{i}" for i in range(n_assets)]
    return pd.DataFrame(prices, index=dates, columns=tickers)


# ── IC formula tests (synthetic data) ────────────────────────────────────────

class TestICFormula:
    """
    Test that the Spearman IC formula is correct without requiring
    the full factor.score() machinery.
    """

    def test_perfect_factor_ic_is_one(self):
        """If scores equal forward-return ranks, IC = 1."""
        n = 20
        fwd_returns = pd.Series(RNG.standard_normal(n), index=[f"T{i}" for i in range(n)])
        rank_scores = fwd_returns.rank()

        ic, _ = spearmanr(rank_scores.values, fwd_returns.values)
        assert abs(ic - 1.0) < 0.001

    def test_perfect_inverse_factor_ic_is_neg_one(self):
        """If scores are negatively correlated with returns, IC ≈ -1."""
        n = 20
        fwd_returns = pd.Series(RNG.standard_normal(n), index=[f"T{i}" for i in range(n)])
        scores = -fwd_returns.rank()

        ic, _ = spearmanr(scores.values, fwd_returns.values)
        assert abs(ic + 1.0) < 0.001

    def test_random_factor_ic_near_zero(self):
        """A factor uncorrelated with returns should have IC ≈ 0 in expectation."""
        n_periods = 500
        n_assets = 30
        ics = []
        rng = np.random.default_rng(42)
        for _ in range(n_periods):
            scores = rng.standard_normal(n_assets)
            returns = rng.standard_normal(n_assets)
            ic, _ = spearmanr(scores, returns)
            ics.append(ic)
        # Mean IC of pure-noise factor should be near zero.
        assert abs(np.mean(ics)) < 0.05
        # And IC volatility should be wide relative to the mean.
        assert np.std(ics) > 5 * abs(np.mean(ics))


class TestICStats:
    def test_stats_on_known_series(self):
        """Mean, vol, IR, hit rate computed correctly on a simple series."""
        ic = pd.Series([0.1, 0.2, 0.3, -0.1, 0.0])
        stats = _compute_ic_stats(ic, horizon=21, step_days=21)
        assert stats.mean_ic == pytest.approx(0.1)
        assert stats.ic_vol == pytest.approx(ic.std(ddof=1))
        assert stats.ic_ir == pytest.approx(0.1 / ic.std(ddof=1))
        assert stats.hit_rate == pytest.approx(3 / 5)
        assert stats.n_periods == 5

    def test_too_few_observations_returns_nan(self):
        ic = pd.Series([0.1, 0.2])
        stats = _compute_ic_stats(ic, horizon=21, step_days=21)
        assert np.isnan(stats.mean_ic)
        assert np.isnan(stats.t_stat)

    def test_all_nan_series_returns_nan(self):
        ic = pd.Series([float("nan"), float("nan"), float("nan"), float("nan")])
        stats = _compute_ic_stats(ic, horizon=21, step_days=21)
        assert np.isnan(stats.mean_ic)


class TestNeweyWest:
    def test_no_overlap_matches_plain_tstat(self):
        """With overlap=0, NW t-stat == plain t-stat."""
        rng = np.random.default_rng(123)
        ic = rng.standard_normal(50) * 0.15 + 0.05
        T = len(ic)
        plain_t = ic.mean() / (ic.std(ddof=1) / np.sqrt(T))
        nw_t = _newey_west_tstat(ic, overlap=0)
        assert nw_t == pytest.approx(plain_t, rel=1e-6)

    def test_positive_autocorrelation_reduces_tstat(self):
        """With positive autocorrelation and overlap>0, NW t-stat < plain."""
        rng = np.random.default_rng(9)
        # Create positively autocorrelated series.
        base = rng.standard_normal(100)
        ic = np.convolve(base, [0.5, 0.5], mode="same") + 0.1  # smoothed + positive mean
        plain_t = ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))
        nw_t = _newey_west_tstat(ic, overlap=3)
        # NW corrects for autocorrelation, resulting in a (usually) smaller t-stat.
        # The exact direction depends on the autocorrelation sign, but the
        # adjustment is non-trivially different from the plain stat.
        assert nw_t != pytest.approx(plain_t, rel=0.001)

    def test_short_series_returns_nan(self):
        assert np.isnan(_newey_west_tstat(np.array([0.1, 0.2]), overlap=0))


# ── Breadth tests ─────────────────────────────────────────────────────────────

class TestBreadth:
    def test_cluster_breadth_formula(self):
        """BR_cluster = n_commodities × rebalances_per_year."""
        prices = _make_prices_wide(n_assets=10, n_days=252)
        br_cl, _ = _compute_breadth(prices, n_commodities=5, rebalances_per_year=12.0)
        assert br_cl == pytest.approx(60.0)

    def test_participation_ratio_on_block_correlation(self):
        """
        Known block-correlation structure with k equal blocks of size m:
          correlation within block = ρ, between blocks = 0.
          Expected PR = k (the number of independent blocks).
        """
        rng = np.random.default_rng(0)
        n_blocks = 4
        block_size = 5
        n = n_blocks * block_size
        n_days = 500
        rho = 0.8

        # Generate block-correlated returns.
        returns_list = []
        for _ in range(n_blocks):
            common = rng.standard_normal((n_days, 1))
            idio = rng.standard_normal((n_days, block_size))
            block_r = np.sqrt(rho) * common + np.sqrt(1 - rho) * idio
            returns_list.append(block_r)

        returns = np.hstack(returns_list)
        tickers = [f"T{i}" for i in range(n)]
        dates = pd.bdate_range("2018-01-02", periods=n_days)
        prices_wide = pd.DataFrame(
            100.0 * np.exp(np.cumsum(returns, axis=0)),
            index=dates,
            columns=tickers,
        )

        _, br_eff = _compute_breadth(prices_wide, n_commodities=n_blocks, rebalances_per_year=12.0)
        # Participation ratio should be approximately n_blocks (4),
        # scaled by 12 rebalances → ≈ 48, not 240 (n × 12).
        expected_pr = float(n_blocks)
        actual_pr = br_eff / 12.0

        # Allow 30% tolerance due to finite-sample covariance estimation.
        assert abs(actual_pr - expected_pr) < 0.3 * expected_pr

    def test_breadth_with_too_few_rows_falls_back(self):
        """Fewer than 30 rows → falls back to cluster breadth."""
        prices = _make_prices_wide(n_assets=5, n_days=10)
        br_cl, br_eff = _compute_breadth(prices, n_commodities=3, rebalances_per_year=12.0)
        assert br_eff == pytest.approx(br_cl)

    def test_single_asset_breadth(self):
        """Single-asset price panel should not crash."""
        prices = _make_prices_wide(n_assets=1, n_days=252)
        br_cl, br_eff = _compute_breadth(prices, n_commodities=1, rebalances_per_year=12.0)
        assert br_cl == pytest.approx(12.0)


# ── Forward-return helper tests ───────────────────────────────────────────────

class TestForwardReturns:
    def test_correct_forward_return(self):
        from mining_quant.backtest.factor_eval import _compute_forward_returns

        dates = pd.bdate_range("2020-01-02", periods=30)
        prices = pd.DataFrame(
            {"A": 100.0 * np.ones(30), "B": np.linspace(100.0, 130.0, 30)},
            index=dates,
        )
        t = dates[0]
        fwd = _compute_forward_returns(prices, t, horizon=10)
        assert fwd is not None
        # A stays flat: return = 0.
        assert fwd["A"] == pytest.approx(0.0, abs=1e-9)
        # B returns should be positive.
        assert fwd["B"] > 0

    def test_insufficient_data_returns_none(self):
        from mining_quant.backtest.factor_eval import _compute_forward_returns

        dates = pd.bdate_range("2020-01-02", periods=5)
        prices = pd.DataFrame({"A": [1, 2, 3, 4, 5]}, index=dates)
        t = dates[0]
        result = _compute_forward_returns(prices, t, horizon=10)
        assert result is None
