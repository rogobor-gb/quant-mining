"""
Unit tests for portfolio layer: RiskParity, ConstraintChecker.

Mathematical verification of key portfolio mechanics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mining_quant.portfolio.constraint_checker import ConstraintChecker
from mining_quant.portfolio.risk_parity import RiskParityOptimiser
from mining_quant.portfolio.transaction_cost import apply_cost_buffer, estimate_transaction_costs

TICKERS = ["FCX", "NEM", "BHP.AX", "VALE", "GLEN.L"]
N = len(TICKERS)
RNG = np.random.default_rng(seed=77)


def _make_returns(
    n_days: int = 300, equal_vol: bool = False
) -> pd.DataFrame:
    """Synthetic daily returns. If equal_vol, all assets have same volatility."""
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    data: dict[str, np.ndarray] = {}
    for i, ticker in enumerate(TICKERS):
        vol = 0.015 if equal_vol else 0.010 + i * 0.005
        data[ticker] = RNG.normal(0.0002, vol, size=n_days)
    return pd.DataFrame(data, index=dates)


COMMODITY_MAP = {
    "FCX": "copper",
    "NEM": "gold",
    "BHP.AX": "iron_ore",
    "VALE": "iron_ore",
    "GLEN.L": "copper",
}


# ── RiskParityOptimiser ───────────────────────────────────────────────────────

class TestRiskParityOptimiser:

    def test_weights_sum_to_one(self) -> None:
        opt = RiskParityOptimiser()
        returns = _make_returns()
        opt.fit(returns)
        weights = opt.optimise()
        assert abs(weights.sum() - 1.0) < 1e-6

    def test_weights_all_positive(self) -> None:
        """Risk parity (long-only) must produce non-negative weights."""
        opt = RiskParityOptimiser()
        returns = _make_returns()
        opt.fit(returns)
        weights = opt.optimise()
        assert (weights >= 0).all()

    def test_equal_vol_gives_approximately_equal_weights(self) -> None:
        """Identical-volatility assets with zero correlation → equal weights."""
        opt = RiskParityOptimiser()
        returns = _make_returns(equal_vol=True)
        opt.fit(returns, window=200)
        weights = opt.optimise()
        expected = 1.0 / N
        for w in weights:
            assert abs(w - expected) < 0.05, (
                f"Equal-vol weight {w:.4f} deviates from {expected:.4f} by > 5 pp."
            )

    def test_erc_condition_approximately_holds(self) -> None:
        """Risk contributions must be approximately equal post-optimisation."""
        opt = RiskParityOptimiser()
        returns = _make_returns()
        opt.fit(returns)
        weights = opt.optimise()
        rc = opt.compute_risk_contributions(weights)

        expected_rc = 1.0 / N
        for asset, rc_val in rc.items():
            assert abs(rc_val - expected_rc) < 0.05, (
                f"{asset}: risk contribution {rc_val:.4f} deviates from {expected_rc:.4f}."
            )

    def test_optimise_before_fit_raises(self) -> None:
        opt = RiskParityOptimiser()
        with pytest.raises(ValueError, match="fit"):
            opt.optimise()

    def test_risk_contributions_sum_to_one(self) -> None:
        opt = RiskParityOptimiser()
        returns = _make_returns()
        opt.fit(returns)
        weights = opt.optimise()
        rc = opt.compute_risk_contributions(weights)
        assert abs(rc.sum() - 1.0) < 1e-6


# ── ConstraintChecker ─────────────────────────────────────────────────────────

class TestConstraintChecker:

    def _checker(self) -> ConstraintChecker:
        return ConstraintChecker(
            max_single_name_weight=0.09,
            max_single_commodity_weight=0.35,
            max_leverage=1.2,
            min_position_weight=0.005,
        )

    def test_single_name_cap_enforced(self) -> None:
        """Weight > 9 % must be clipped to 9 %."""
        checker = self._checker()
        weights = pd.Series([0.20, 0.20, 0.20, 0.20, 0.20], index=TICKERS)
        adjusted, violations = checker.check(weights, COMMODITY_MAP)
        assert (adjusted <= 0.09 + 1e-8).all()
        assert any("Single-name cap" in v for v in violations)

    def test_commodity_cap_enforced(self) -> None:
        """Copper exposure > 35 % must be pro-rata reduced."""
        checker = self._checker()
        # FCX + GLEN.L = both copper; give them 30% each = 60% copper
        weights = pd.Series(
            [0.30, 0.10, 0.10, 0.10, 0.30],  # FCX, NEM, BHP, VALE, GLEN
            index=TICKERS,
        )
        adjusted, violations = checker.check(weights, COMMODITY_MAP)
        copper_tickers = [t for t, c in COMMODITY_MAP.items() if c == "copper"]
        copper_weight = adjusted[copper_tickers].sum()
        assert copper_weight <= 0.35 + 1e-6

    def test_iron_ore_cap_enforced(self) -> None:
        """Iron ore (BHP + VALE) > 35 % must be reduced."""
        checker = self._checker()
        weights = pd.Series([0.05, 0.05, 0.30, 0.30, 0.05], index=TICKERS)
        adjusted, violations = checker.check(weights, COMMODITY_MAP)
        iron_tickers = [t for t, c in COMMODITY_MAP.items() if c == "iron_ore"]
        iron_weight = adjusted[iron_tickers].sum()
        assert iron_weight <= 0.35 + 1e-6

    def test_min_position_zeroed(self) -> None:
        """Weight below min_position (0.5 %) must be zeroed."""
        checker = self._checker()
        weights = pd.Series([0.003, 0.30, 0.30, 0.30, 0.003], index=TICKERS)
        adjusted, violations = checker.check(weights, COMMODITY_MAP)
        assert adjusted.iloc[0] == 0.0
        assert adjusted.iloc[4] == 0.0

    def test_no_constraint_violation_returns_unchanged(self) -> None:
        """Feasible weights must pass through unchanged (no violations)."""
        checker = self._checker()
        weights = pd.Series([0.08, 0.06, 0.08, 0.06, 0.08], index=TICKERS)
        # Iron ore = BHP (0.08) + VALE (0.06) = 0.14 < 0.35 ✓
        # Copper = FCX (0.08) + GLEN (0.08) = 0.16 < 0.35 ✓
        adjusted, violations = checker.check(weights, COMMODITY_MAP)
        for ticker in TICKERS:
            assert abs(adjusted[ticker] - weights[ticker]) < 1e-10

    def test_short_positions_allowed_in_hedge(self) -> None:
        """Hedge sleeve positions may be negative."""
        checker = self._checker()
        weights = pd.Series([0.05, 0.05, 0.05, 0.05, -0.05], index=TICKERS)
        is_hedge = pd.Series([False, False, False, False, True], index=TICKERS)
        adjusted, violations = checker.check(weights, COMMODITY_MAP, is_hedge=is_hedge)
        assert adjusted["GLEN.L"] < 0

    def test_long_only_violation_zeroed(self) -> None:
        """Negative non-hedge positions must be zeroed."""
        checker = self._checker()
        weights = pd.Series([-0.10, 0.20, 0.20, 0.20, 0.20], index=TICKERS)
        adjusted, violations = checker.check(weights, COMMODITY_MAP)
        assert adjusted.iloc[0] == 0.0
        assert any("Long-only" in v for v in violations)

    def test_normalise_to_budget(self) -> None:
        """normalise_to_budget must make long weights sum to 1.0."""
        checker = self._checker()
        weights = pd.Series([0.05, 0.05, 0.05, 0.05, 0.05], index=TICKERS)
        normalised = checker.normalise_to_budget(weights, budget=1.0)
        assert abs(normalised.sum() - 1.0) < 1e-8


# ── TransactionCost ───────────────────────────────────────────────────────────

class TestTransactionCost:

    def test_cost_proportional_to_weight_change(self) -> None:
        """Larger weight change → larger estimated cost."""
        current = pd.Series([0.20, 0.20, 0.20, 0.20, 0.20], index=TICKERS)
        target_small = pd.Series([0.22, 0.20, 0.20, 0.18, 0.20], index=TICKERS)
        target_large = pd.Series([0.30, 0.20, 0.20, 0.10, 0.20], index=TICKERS)

        costs_small = estimate_transaction_costs(current, target_small, 10_000_000)
        costs_large = estimate_transaction_costs(current, target_large, 10_000_000)

        assert (
            costs_large["estimated_cost_usd"].sum()
            > costs_small["estimated_cost_usd"].sum()
        )

    def test_zero_change_gives_zero_cost(self) -> None:
        weights = pd.Series([0.20, 0.20, 0.20, 0.20, 0.20], index=TICKERS)
        costs = estimate_transaction_costs(weights, weights, 10_000_000)
        assert costs["estimated_cost_usd"].sum() == 0.0

    def test_apply_cost_buffer_suppresses_small_trades(self) -> None:
        """Weight changes within the buffer zone must not be traded."""
        current = pd.Series([0.20, 0.20, 0.20, 0.20, 0.20], index=TICKERS)
        # Very small change (2 bps) in FCX → within 5 bp buffer
        target = pd.Series([0.2002, 0.20, 0.20, 0.20, 0.20], index=TICKERS)
        adjusted = apply_cost_buffer(target, current, buffer_bps=5.0)
        assert abs(adjusted["FCX"] - current["FCX"]) < 1e-10

    def test_apply_cost_buffer_allows_large_trades(self) -> None:
        """Weight changes beyond the buffer zone must be traded."""
        current = pd.Series([0.20, 0.20, 0.20, 0.20, 0.20], index=TICKERS)
        target = pd.Series([0.30, 0.20, 0.20, 0.10, 0.20], index=TICKERS)
        adjusted = apply_cost_buffer(target, current, buffer_bps=5.0)
        assert abs(adjusted["FCX"] - 0.30) < 1e-10
