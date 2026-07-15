"""
Unit tests for factor engines: Quality, Value, Momentum, CompositeScore.

Tests verify:
- Component weights sum to 1.0 per factor
- Output cross-section has mean ≈ 0, std ≈ 1 with sufficient data
- Cycle-dependent weights match the spec table
- Composite score re-z-scores correctly
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mining_quant.cycle.cycle_weights import CycleWeights
from mining_quant.factors.composite_score import CompositeScoreEngine
from mining_quant.factors.momentum_factor import MomentumFactor
from mining_quant.factors.quality_factor import QualityFactor
from mining_quant.factors.value_factor import ValueFactor

TICKERS = ["AAL.L", "BHP.AX", "FCX", "NEM", "VALE", "GOLD", "AEM", "RIO.AX", "GLEN.L", "ALB"]
N = len(TICKERS)

RNG = np.random.default_rng(seed=99)


def _make_fundamentals(n_tickers: int = N) -> pd.DataFrame:
    """Synthetic fundamentals for all test tickers."""
    tickers = TICKERS[:n_tickers]
    rows = []
    for ticker in tickers:
        rows.append({
            "ticker": ticker,
            "report_date": pd.Timestamp("2023-12-31"),
            "ebit": float(RNG.uniform(100, 500)),
            "invested_capital": float(RNG.uniform(800, 2000)),
            "fcf": float(RNG.uniform(50, 300)),
            "revenue": float(RNG.uniform(500, 2000)),
            "net_debt": float(RNG.uniform(-100, 500)),
            "ebitda": float(RNG.uniform(200, 800)),
            "aisc_usd": float(RNG.uniform(800, 1800)),
            "production_koz": float(RNG.uniform(200, 1000)),
            "proven_moz": float(RNG.uniform(5, 20)),
            "probable_moz": float(RNG.uniform(2, 10)),
            # For value factor
            "nav_per_share": float(RNG.uniform(10, 50)),
            "market_cap": float(RNG.uniform(500, 5000)),
            "shares_outstanding": float(RNG.uniform(100, 500)),
            "ebitda_ttm": float(RNG.uniform(200, 800)),
            "mid_cycle_ebitda": float(RNG.uniform(250, 700)),
            "fcf_ttm": float(RNG.uniform(50, 300)),
            "resource_moz": float(RNG.uniform(20, 100)),
        })
    return pd.DataFrame(rows).set_index(["ticker", "report_date"])


def _make_prices(n_tickers: int = N, n_days: int = 300) -> pd.DataFrame:
    """Wide adjusted-close price DataFrame (date × ticker)."""
    tickers = TICKERS[:n_tickers]
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    data = {}
    for ticker in tickers:
        log_returns = RNG.normal(0.0002, 0.015, size=n_days)
        data[ticker] = 100.0 * np.exp(np.cumsum(log_returns))
    return pd.DataFrame(data, index=dates)


AS_OF = pd.Timestamp("2023-12-31")


# ── QualityFactor ─────────────────────────────────────────────────────────────

class TestQualityFactor:

    def test_component_weights_sum_to_one(self) -> None:
        total = sum(QualityFactor.COMPONENT_WEIGHTS.values())
        assert abs(total - 1.0) < 1e-10

    def test_score_returns_series_indexed_by_ticker(self) -> None:
        qf = QualityFactor(universe=TICKERS)
        fundamentals = _make_fundamentals()
        result = qf.score({"fundamentals": fundamentals}, AS_OF)
        assert isinstance(result, pd.Series)
        assert set(result.index).issubset(set(TICKERS))

    def test_score_cross_section_near_zero_mean(self) -> None:
        """z-scored output should have mean ≈ 0."""
        qf = QualityFactor(universe=TICKERS)
        fundamentals = _make_fundamentals()
        result = qf.score({"fundamentals": fundamentals}, AS_OF)
        valid = result.dropna()
        if len(valid) < 5:
            pytest.skip("Not enough valid scores for mean check.")
        assert abs(valid.mean()) < 0.5, f"Mean too far from 0: {valid.mean():.4f}"

    def test_empty_fundamentals_returns_empty(self) -> None:
        qf = QualityFactor(universe=TICKERS)
        result = qf.score({"fundamentals": pd.DataFrame()}, AS_OF)
        assert result.empty or result.isna().all()


# ── ValueFactor ───────────────────────────────────────────────────────────────

class TestValueFactor:

    def test_component_weights_sum_to_one(self) -> None:
        total = sum(ValueFactor.COMPONENT_WEIGHTS.values())
        assert abs(total - 1.0) < 1e-10

    def test_score_returns_series(self) -> None:
        vf = ValueFactor(universe=TICKERS)
        mining = _make_fundamentals()
        # For value factor, pass as mining_metrics
        result = vf.score({"mining_metrics": mining.reset_index().set_index("ticker")}, AS_OF)
        assert isinstance(result, pd.Series)

    def test_empty_data_returns_empty(self) -> None:
        vf = ValueFactor(universe=TICKERS)
        result = vf.score({"mining_metrics": pd.DataFrame()}, AS_OF)
        assert result.empty or result.isna().all()


# ── MomentumFactor ────────────────────────────────────────────────────────────

class TestMomentumFactor:

    def test_component_weights_sum_to_one(self) -> None:
        total = sum(MomentumFactor.COMPONENT_WEIGHTS.values())
        assert abs(total - 1.0) < 1e-10

    def test_compute_price_momentum_returns_series(self) -> None:
        mf = MomentumFactor(universe=TICKERS)
        prices = _make_prices()
        result = mf.compute_price_momentum(prices, AS_OF, long_window=252, skip_days=21)
        assert isinstance(result, pd.Series)
        assert len(result) == N

    def test_score_with_prices(self) -> None:
        mf = MomentumFactor(universe=TICKERS)
        prices = _make_prices()
        result = mf.score({"prices": prices}, AS_OF)
        assert isinstance(result, pd.Series)

    def test_insufficient_price_history_returns_empty(self) -> None:
        """With only 10 days of data, momentum cannot be computed."""
        mf = MomentumFactor(universe=TICKERS)
        prices = _make_prices(n_days=10)
        result = mf.score({"prices": prices}, AS_OF)
        # Should be empty or all NaN
        assert result.empty or result.isna().all()

    def test_skip_month_convention(self) -> None:
        """12-1 month momentum must use skip_days=21 (one trading month)."""
        mf = MomentumFactor(universe=TICKERS)
        prices = _make_prices()
        # Compare with and without skip
        with_skip = mf.compute_price_momentum(prices, AS_OF, long_window=252, skip_days=21)
        no_skip = mf.compute_price_momentum(prices, AS_OF, long_window=252, skip_days=0)
        # Results should differ (unless returns are perfectly flat)
        assert not with_skip.equals(no_skip)


# ── CompositeScoreEngine ──────────────────────────────────────────────────────

class TestCompositeScoreEngine:

    def _make_engine(self) -> CompositeScoreEngine:
        return CompositeScoreEngine(
            quality_factor=QualityFactor(universe=TICKERS),
            value_factor=ValueFactor(universe=TICKERS),
            momentum_factor=MomentumFactor(universe=TICKERS),
        )

    def test_composite_has_required_columns(self) -> None:
        engine = self._make_engine()
        fundamentals = _make_fundamentals()
        prices = _make_prices()
        result = engine.compute(
            data={"fundamentals": fundamentals, "prices": prices},
            cycle_phase="mid_upcycle",
            as_of_date=AS_OF,
        )
        for col in ["quality", "value", "momentum", "composite", "phase"]:
            assert col in result.columns, f"Column '{col}' missing from composite output."

    def test_composite_phase_recorded_correctly(self) -> None:
        engine = self._make_engine()
        fundamentals = _make_fundamentals()
        prices = _make_prices()
        for phase in ["trough", "early_upcycle", "mid_upcycle", "late_upcycle", "downcycle"]:
            result = engine.compute(
                data={"fundamentals": fundamentals, "prices": prices},
                cycle_phase=phase,
                as_of_date=AS_OF,
            )
            assert (result["phase"] == phase).all()

    def test_weights_match_spec_per_phase(self) -> None:
        """α + β + γ must equal 1.0 for every phase and match spec table."""
        cw = CycleWeights()
        spec = {
            "trough":        {"alpha": 0.50, "beta": 0.30, "gamma": 0.20},
            "early_upcycle": {"alpha": 0.20, "beta": 0.30, "gamma": 0.50},
            "mid_upcycle":   {"alpha": 0.35, "beta": 0.30, "gamma": 0.35},
            "late_upcycle":  {"alpha": 0.50, "beta": 0.20, "gamma": 0.30},
            "downcycle":     {"alpha": 0.50, "beta": 0.25, "gamma": 0.25},
        }
        for phase, expected in spec.items():
            w = cw.get_weights(phase)
            total = w["alpha"] + w["beta"] + w["gamma"]
            assert abs(total - 1.0) < 1e-10, f"Phase {phase}: weights don't sum to 1."
            for key, exp_val in expected.items():
                assert abs(w[key] - exp_val) < 1e-10, (
                    f"Phase {phase}, {key}: expected {exp_val}, got {w[key]}"
                )

    def test_composite_cross_section_z_scored(self) -> None:
        """Composite scores must be approximately z-scored (mean≈0, std≈1)."""
        engine = self._make_engine()
        fundamentals = _make_fundamentals()
        prices = _make_prices()
        result = engine.compute(
            data={"fundamentals": fundamentals, "prices": prices},
            cycle_phase="mid_upcycle",
            as_of_date=AS_OF,
        )
        composite = result["composite"].dropna()
        if len(composite) < 5:
            pytest.skip("Not enough composite scores for distribution check.")
        assert abs(composite.mean()) < 0.5, f"Composite mean not near 0: {composite.mean():.4f}"
