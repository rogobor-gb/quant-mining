"""
Unit tests for mining_quant.metrics.mining_metrics.

Each test uses hand-calculated expected values to provide mathematical
verification of the core Layer 1 computations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mining_quant.metrics.mining_metrics import (
    compute_aisc_margin,
    compute_aisc_percentile_rank,
    compute_ev_ebitda_mid_cycle,
    compute_fcf_yield,
    compute_nd_ebitda,
    compute_p_nav,
    compute_reserve_life,
    compute_roic,
)

TICKERS = ["AAL", "BHP", "FCX", "NEM", "VALE"]


def _series(values: list[float | None], index: list[str] | None = None) -> pd.Series:
    idx = index or TICKERS[: len(values)]
    return pd.Series(values, index=idx, dtype=float)


# ── compute_aisc_margin ───────────────────────────────────────────────────────

class TestAISCMargin:

    def test_positive_margin(self) -> None:
        """spot=1800, aisc=1200 → margin = (1800-1200)/1800 = 0.3333..."""
        aisc = _series([1200.0, 1000.0, 800.0, 1500.0, 1100.0])
        result = compute_aisc_margin(spot_price=1800.0, aisc=aisc)
        expected = [(1800 - v) / 1800 for v in [1200, 1000, 800, 1500, 1100]]
        for i, exp in enumerate(expected):
            assert abs(result.iloc[i] - exp) < 1e-10, (
                f"[{i}] expected {exp:.6f}, got {result.iloc[i]:.6f}"
            )

    def test_negative_margin_preserved(self) -> None:
        """spot below AISC → negative margin must NOT be clipped to zero."""
        aisc = _series([2000.0])  # AISC above spot
        result = compute_aisc_margin(spot_price=1800.0, aisc=aisc)
        assert result.iloc[0] < 0, "Negative AISC margin must be preserved."
        expected = (1800.0 - 2000.0) / 1800.0
        assert abs(result.iloc[0] - expected) < 1e-10

    def test_zero_spot_gives_nan(self) -> None:
        """Zero spot price must produce NaN, not a divide-by-zero error."""
        aisc = _series([1200.0])
        result = compute_aisc_margin(spot_price=0.0, aisc=aisc)
        assert pd.isna(result.iloc[0])

    def test_series_spot_price(self) -> None:
        """Broadcast Series spot prices work correctly."""
        aisc = _series([1200.0, 1000.0])
        spot = _series([1800.0, 1600.0])
        result = compute_aisc_margin(spot_price=spot, aisc=aisc)
        assert abs(result.iloc[0] - (1800 - 1200) / 1800) < 1e-10
        assert abs(result.iloc[1] - (1600 - 1000) / 1600) < 1e-10

    def test_aisc_equals_spot_gives_zero(self) -> None:
        """When AISC = spot, margin = 0 exactly."""
        aisc = _series([1800.0])
        result = compute_aisc_margin(spot_price=1800.0, aisc=aisc)
        assert abs(result.iloc[0]) < 1e-12


# ── compute_reserve_life ──────────────────────────────────────────────────────

class TestReserveLife:

    def test_basic_calculation(self) -> None:
        """15 Moz reserves, 500 koz/yr production → 30 years."""
        # reserves_moz * 1000 / production_koz = 15000 / 500 = 30
        reserves = _series([15.0])
        production = _series([500.0])
        result = compute_reserve_life(reserves, production)
        assert abs(result.iloc[0] - 30.0) < 1e-10

    def test_zero_production_gives_nan(self) -> None:
        """Zero annual production must return NaN."""
        reserves = _series([10.0])
        production = _series([0.0])
        result = compute_reserve_life(reserves, production)
        assert pd.isna(result.iloc[0])

    def test_negative_production_gives_nan(self) -> None:
        """Negative production is invalid → NaN."""
        reserves = _series([10.0])
        production = _series([-100.0])
        result = compute_reserve_life(reserves, production)
        assert pd.isna(result.iloc[0])

    def test_negative_reserves_gives_nan(self) -> None:
        """Negative reserves are invalid → NaN."""
        reserves = _series([-5.0])
        production = _series([500.0])
        result = compute_reserve_life(reserves, production)
        assert pd.isna(result.iloc[0])

    def test_multiple_tickers(self) -> None:
        """Verify vectorised calculation over multiple tickers."""
        reserves = _series([10.0, 20.0, 5.0])
        production = _series([500.0, 500.0, 500.0])
        result = compute_reserve_life(reserves, production)
        expected = [10_000 / 500, 20_000 / 500, 5_000 / 500]  # [20, 40, 10]
        for i, exp in enumerate(expected):
            assert abs(result.iloc[i] - exp) < 1e-10


# ── compute_nd_ebitda ─────────────────────────────────────────────────────────

class TestNDEBITDA:

    def test_basic_calculation(self) -> None:
        """net_debt=400, ebitda=200 → ND/EBITDA = 2.0."""
        nd = _series([400.0])
        ebitda = _series([200.0])
        result = compute_nd_ebitda(nd, ebitda)
        assert abs(result.iloc[0] - 2.0) < 1e-10

    def test_capped_at_10(self) -> None:
        """ND/EBITDA > 10 must be capped at 10."""
        nd = _series([5_000.0])
        ebitda = _series([100.0])  # ratio = 50
        result = compute_nd_ebitda(nd, ebitda, cap=10.0)
        assert result.iloc[0] == 10.0

    def test_capped_at_negative_10(self) -> None:
        """Net cash (negative ND) below -10 must be capped at -10."""
        nd = _series([-5_000.0])  # net cash
        ebitda = _series([100.0])
        result = compute_nd_ebitda(nd, ebitda, cap=10.0)
        assert result.iloc[0] == -10.0

    def test_zero_ebitda_gives_nan(self) -> None:
        nd = _series([400.0])
        ebitda = _series([0.0])
        result = compute_nd_ebitda(nd, ebitda)
        assert pd.isna(result.iloc[0])

    def test_negative_ebitda_gives_nan(self) -> None:
        """Negative EBITDA makes ND/EBITDA not meaningful for leverage."""
        nd = _series([400.0])
        ebitda = _series([-100.0])
        result = compute_nd_ebitda(nd, ebitda)
        assert pd.isna(result.iloc[0])

    def test_net_cash_preserved(self) -> None:
        """Net cash company (negative net debt) should show negative ND/EBITDA."""
        nd = _series([-200.0])  # net cash
        ebitda = _series([400.0])
        result = compute_nd_ebitda(nd, ebitda)
        assert result.iloc[0] < 0


# ── compute_fcf_yield ─────────────────────────────────────────────────────────

class TestFCFYield:

    def test_basic_calculation(self) -> None:
        """FCF=200M, mkt_cap=2000M → FCF yield = 0.10 (10%)."""
        fcf = _series([200.0])
        mkt_cap = _series([2_000.0])
        result = compute_fcf_yield(fcf, mkt_cap)
        assert abs(result.iloc[0] - 0.10) < 1e-10

    def test_negative_fcf_preserved(self) -> None:
        """Negative FCF (capex-heavy phase) must not be zeroed."""
        fcf = _series([-100.0])
        mkt_cap = _series([1_000.0])
        result = compute_fcf_yield(fcf, mkt_cap)
        assert result.iloc[0] < 0

    def test_zero_market_cap_gives_nan(self) -> None:
        fcf = _series([100.0])
        mkt_cap = _series([0.0])
        result = compute_fcf_yield(fcf, mkt_cap)
        assert pd.isna(result.iloc[0])


# ── compute_roic ──────────────────────────────────────────────────────────────

class TestROIC:

    def test_basic_calculation(self) -> None:
        """ebit=300, tax=0.30, invested_capital=1500 → ROIC = 300×0.7/1500 = 0.14."""
        ebit = _series([300.0])
        ic = _series([1_500.0])
        result = compute_roic(ebit, tax_rate=0.30, invested_capital=ic)
        expected = 300.0 * 0.70 / 1_500.0
        assert abs(result.iloc[0] - expected) < 1e-10

    def test_zero_invested_capital_gives_nan(self) -> None:
        ebit = _series([300.0])
        ic = _series([0.0])
        result = compute_roic(ebit, tax_rate=0.30, invested_capital=ic)
        assert pd.isna(result.iloc[0])

    def test_negative_invested_capital_gives_nan(self) -> None:
        ebit = _series([300.0])
        ic = _series([-100.0])
        result = compute_roic(ebit, tax_rate=0.30, invested_capital=ic)
        assert pd.isna(result.iloc[0])


# ── compute_ev_ebitda_mid_cycle ───────────────────────────────────────────────

class TestEVEBITDA:

    def test_spot_and_midcycle_differ(self) -> None:
        """Spot EBITDA ≠ mid-cycle EBITDA produces different multiples."""
        mkt_cap = _series([1_000.0])
        net_debt = _series([200.0])
        ebitda_ttm = _series([300.0])
        ebitda_mid = _series([400.0])

        spot, mid = compute_ev_ebitda_mid_cycle(mkt_cap, net_debt, ebitda_ttm, ebitda_mid)
        ev = 1_000 + 200
        assert abs(spot.iloc[0] - ev / 300.0) < 1e-10
        assert abs(mid.iloc[0] - ev / 400.0) < 1e-10
        assert spot.iloc[0] != mid.iloc[0]

    def test_zero_ebitda_gives_nan(self) -> None:
        mkt_cap = _series([1_000.0])
        net_debt = _series([200.0])
        ebitda_ttm = _series([0.0])
        ebitda_mid = _series([0.0])
        spot, mid = compute_ev_ebitda_mid_cycle(mkt_cap, net_debt, ebitda_ttm, ebitda_mid)
        assert pd.isna(spot.iloc[0])
        assert pd.isna(mid.iloc[0])


# ── compute_p_nav ─────────────────────────────────────────────────────────────

class TestPNAV:

    def test_above_nav(self) -> None:
        """P/NAV = 1.2 when mkt_cap = 1.2 × nav."""
        mkt_cap = _series([1_200.0])
        nav = _series([1_000.0])
        result = compute_p_nav(mkt_cap, nav)
        assert abs(result.iloc[0] - 1.2) < 1e-10

    def test_discount_to_nav(self) -> None:
        """P/NAV = 0.8 when trading at a 20% discount."""
        mkt_cap = _series([800.0])
        nav = _series([1_000.0])
        result = compute_p_nav(mkt_cap, nav)
        assert abs(result.iloc[0] - 0.8) < 1e-10

    def test_zero_nav_gives_nan(self) -> None:
        mkt_cap = _series([1_000.0])
        nav = _series([0.0])
        result = compute_p_nav(mkt_cap, nav)
        assert pd.isna(result.iloc[0])


# ── compute_aisc_percentile_rank ──────────────────────────────────────────────

class TestAISCPercentileRank:

    def test_lowest_aisc_gets_rank_near_zero(self) -> None:
        """Lowest AISC (best cost position) must have the lowest percentile rank."""
        aisc = _series([800.0, 1200.0, 1500.0, 2000.0, 1000.0])
        result = compute_aisc_percentile_rank(aisc)
        min_idx = aisc.idxmin()
        assert result[min_idx] == result.min()

    def test_highest_aisc_gets_rank_near_one(self) -> None:
        """Highest AISC (worst cost position) must have the highest percentile rank."""
        aisc = _series([800.0, 1200.0, 1500.0, 2000.0, 1000.0])
        result = compute_aisc_percentile_rank(aisc)
        max_idx = aisc.idxmax()
        assert result[max_idx] == result.max()

    def test_ranks_in_zero_one(self) -> None:
        """All ranks must be in [0, 1]."""
        aisc = _series([800.0, 1200.0, 1500.0, 2000.0, 1000.0])
        result = compute_aisc_percentile_rank(aisc)
        assert (result >= 0).all() and (result <= 1).all()
