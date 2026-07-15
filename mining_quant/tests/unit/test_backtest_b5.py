"""
B5 — Unit tests for return accounting (drift + TC netting).

Acceptance criteria:
  1. Two-asset world with known prices and one rebalance: computed net
     period return matches a hand calculation including drift and TC,
     to 1e-9.
  2. Net return ≤ gross return on every rebalance day; equal on
     non-rebalance days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mining_quant.backtest.returns import (
    compute_net_returns,
    expand_weights_to_daily,
    net_is_lte_gross_on_rebalance_days,
)


# ── Hand-calculation test (decisive) ─────────────────────────────────────────

class TestTwoAssetHandCalculation:
    """
    Setup
    -----
    Two assets: A, B.  Five trading days (idx 0-4).

    Prices:
        A: [100, 110, 110, 110, 110]   → returns: [nan, +10%, 0, 0, 0]
        B: [100, 100, 105, 105, 105]   → returns: [nan,   0,  +5%, 0, 0]

    Weight panel (two rebalances):
        Day 0: [A=0.60, B=0.40]  ← first rebalance
        Day 3: [A=0.50, B=0.50]  ← second rebalance, TC = 50 bps

    Forward-filled weights (daily grid, for shift(1) in compute_returns):
        Day 0: [0.60, 0.40]
        Day 1: [0.60, 0.40]
        Day 2: [0.60, 0.40]
        Day 3: [0.50, 0.50]
        Day 4: [0.50, 0.50]

    After shift(1) in PerformanceAnalytics.compute_returns:
        Day 0 weight used: NaN → 0.0   (no holdings before first set)
        Day 1 weight used: [0.60, 0.40]
        Day 2 weight used: [0.60, 0.40]
        Day 3 weight used: [0.60, 0.40]  ← pre-rebalance holds earn today
        Day 4 weight used: [0.50, 0.50]

    Gross returns (w_prev · r_today):
        Day 0: 0.0 (zero initial weight)
        Day 1: 0.60 × 0.10 + 0.40 × 0.00 = 0.060
        Day 2: 0.60 × 0.00 + 0.40 × 0.05 = 0.020
        Day 3: 0.60 × 0.00 + 0.40 × 0.00 = 0.000
        Day 4: 0.50 × 0.00 + 0.50 × 0.00 = 0.000

    TC deduction on Day 3: 50 bps = 0.0050
        Net Day 3 = 0.000 − 0.005 = −0.005

    Net returns: [0.0, 0.060, 0.020, -0.005, 0.000]
    Cumulative net: 1.0 × 1.06 × 1.02 × 0.995 × 1.0 ≈ 1.07585...
    """

    def _make_inputs(self):
        dates = pd.bdate_range("2020-01-02", periods=5)

        prices_wide = pd.DataFrame(
            {
                "A": [100.0, 110.0, 110.0, 110.0, 110.0],
                "B": [100.0, 100.0, 105.0, 105.0, 105.0],
            },
            index=dates,
        )

        # Weight panel: two rows (rebalance dates).
        weight_panel = pd.DataFrame(
            {"A": [0.60, 0.50], "B": [0.40, 0.50]},
            index=pd.DatetimeIndex([dates[0], dates[3]]),
        )

        # Rebalance log: TC only on Day 3.
        rebalance_log = pd.DataFrame(
            {"total_cost_bps": [0.0, 50.0]},
            index=pd.DatetimeIndex([dates[0], dates[3]]),
        )

        return dates, prices_wide, weight_panel, rebalance_log

    def test_net_return_day_by_day(self):
        dates, prices_wide, weight_panel, rebalance_log = self._make_inputs()
        gross, net, cum = compute_net_returns(
            weight_panel, prices_wide, rebalance_log
        )

        expected_gross = [0.0, 0.060, 0.020, 0.000, 0.000]
        expected_net   = [0.0, 0.060, 0.020, -0.005, 0.000]

        for i, d in enumerate(dates):
            if d in gross.index:
                assert float(gross.loc[d]) == pytest.approx(expected_gross[i], abs=1e-9), \
                    f"gross day {i}"
                assert float(net.loc[d]) == pytest.approx(expected_net[i], abs=1e-9), \
                    f"net day {i}"

    def test_cumulative_net_matches_hand(self):
        dates, prices_wide, weight_panel, rebalance_log = self._make_inputs()
        _, _, cum = compute_net_returns(
            weight_panel, prices_wide, rebalance_log
        )

        # (1+0.0)(1+0.06)(1+0.02)(1-0.005)(1+0.0) = 1.06 * 1.02 * 0.995
        expected_final = 1.0 * 1.06 * 1.02 * 0.995 * 1.0
        assert float(cum.iloc[-1]) == pytest.approx(expected_final, rel=1e-9)

    def test_net_lte_gross_on_rebalance_day_3(self):
        dates, prices_wide, weight_panel, rebalance_log = self._make_inputs()
        gross, net, _ = compute_net_returns(
            weight_panel, prices_wide, rebalance_log
        )
        rebalance_dates = pd.DatetimeIndex([dates[0], dates[3]])
        assert net_is_lte_gross_on_rebalance_days(gross, net, rebalance_dates)

    def test_net_equals_gross_on_non_rebalance_days(self):
        dates, prices_wide, weight_panel, rebalance_log = self._make_inputs()
        gross, net, _ = compute_net_returns(
            weight_panel, prices_wide, rebalance_log
        )
        # Day 1 and Day 2 are not rebalance days.
        for d in [dates[1], dates[2]]:
            if d in gross.index and d in net.index:
                assert float(gross.loc[d]) == pytest.approx(float(net.loc[d]), abs=1e-12)


# ── Expand weights to daily tests ─────────────────────────────────────────────

class TestExpandWeightsToDaily:
    def test_forward_fill_between_rebalances(self):
        dates = pd.bdate_range("2020-01-02", periods=10)
        weight_panel = pd.DataFrame(
            {"A": [0.6, 0.5], "B": [0.4, 0.5]},
            index=pd.DatetimeIndex([dates[0], dates[5]]),
        )
        daily = expand_weights_to_daily(weight_panel, dates)

        assert daily.index.equals(dates)
        # Days 1-4 should have the Day 0 weights.
        for i in range(1, 5):
            assert daily["A"].iloc[i] == pytest.approx(0.6)
        # Days 5-9 should have the Day 5 weights.
        for i in range(5, 10):
            assert daily["A"].iloc[i] == pytest.approx(0.5)

    def test_days_before_first_rebalance_are_zero(self):
        dates = pd.bdate_range("2020-01-02", periods=10)
        # Weight panel starts on Day 3.
        weight_panel = pd.DataFrame(
            {"A": [0.6], "B": [0.4]},
            index=pd.DatetimeIndex([dates[3]]),
        )
        daily = expand_weights_to_daily(weight_panel, dates)
        # Days 0-2 should be 0.0 (filled with 0 before first rebalance).
        for i in range(3):
            assert daily["A"].iloc[i] == pytest.approx(0.0)
        assert daily["A"].iloc[3] == pytest.approx(0.6)

    def test_empty_weight_panel(self):
        dates = pd.bdate_range("2020-01-02", periods=10)
        daily = expand_weights_to_daily(pd.DataFrame(), dates)
        assert daily.index.equals(dates)
        assert daily.empty


# ── TC invariant utility function ────────────────────────────────────────────

class TestNetLteGrossInvariant:
    def test_all_gross_equal_net_off_rebalance(self):
        dates = pd.bdate_range("2020-01-02", periods=5)
        gross = pd.Series([0.01, 0.02, -0.01, 0.005, 0.0], index=dates)
        net = gross.copy()
        result = net_is_lte_gross_on_rebalance_days(
            gross, net, pd.DatetimeIndex([])
        )
        assert result

    def test_net_greater_than_gross_fails(self):
        dates = pd.bdate_range("2020-01-02", periods=3)
        gross = pd.Series([0.01, 0.02, -0.01], index=dates)
        net = gross + 0.1  # net > gross on all days
        result = net_is_lte_gross_on_rebalance_days(
            gross, net, pd.DatetimeIndex([dates[0]])
        )
        assert not result

    def test_zero_tc_preserves_equality(self):
        dates = pd.bdate_range("2020-01-02", periods=5)
        prices_wide = pd.DataFrame(
            {"A": [10.0, 11.0, 11.0, 11.0, 11.0]},
            index=dates,
        )
        weight_panel = pd.DataFrame(
            {"A": [1.0]}, index=pd.DatetimeIndex([dates[0]])
        )
        rebalance_log = pd.DataFrame(
            {"total_cost_bps": [0.0]},
            index=pd.DatetimeIndex([dates[0]]),
        )
        gross, net, _ = compute_net_returns(weight_panel, prices_wide, rebalance_log)
        # With 0 bps TC, gross == net everywhere.
        pd.testing.assert_series_equal(gross, net)
