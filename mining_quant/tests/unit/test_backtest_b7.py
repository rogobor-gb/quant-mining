"""
B7 — Unit tests for the survivorship + robustness audit.

Acceptance criteria:
  1. Disclosure block has all four sections (survivorship, regime_count,
     cost_sensitivity, quality_coverage).
  2. Survivorship check flags partial-history universes.
  3. Regime count caveat is raised when transitions < 4.
  4. Cost sensitivity table has one row per multiplier.
  5. Quality coverage caveat is present and non-empty.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mining_quant.backtest.audit import (
    check_cost_sensitivity,
    check_quality_coverage_honesty,
    check_regime_count,
    check_survivorship,
    generate_disclosure_block,
)
from mining_quant.backtest.config import BacktestConfig


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def cfg() -> BacktestConfig:
    return BacktestConfig(
        start=pd.Timestamp("2016-01-01"),
        end=pd.Timestamp("2022-12-31"),
    )


def _make_prices(universe, start, end) -> pd.DataFrame:
    dates = pd.bdate_range(start, end)
    rng = np.random.default_rng(0)
    data = {
        t: 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, len(dates))))
        for t in universe
    }
    return pd.DataFrame(data, index=dates)


def _make_gross_returns(n=252*5) -> pd.Series:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2018-01-02", periods=n)
    return pd.Series(rng.normal(0.0005, 0.012, n), index=dates)


def _make_rebalance_log(dates: pd.DatetimeIndex) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {"total_cost_bps": rng.uniform(5, 50, len(dates))},
        index=dates,
    )


# ── Survivorship tests ────────────────────────────────────────────────────────

class TestSurvivorshipCheck:
    def test_full_history_not_biased(self, cfg):
        universe = ["A", "B", "C"]
        prices = _make_prices(universe, cfg.start, cfg.end)
        result = check_survivorship(universe, cfg.start, prices)
        assert not result["biased"]
        assert result["n_full_history"] == 3
        assert result["tickers_missing_start"] == []

    def test_partial_history_is_biased(self, cfg):
        universe = ["A", "B", "C"]
        # B only has prices from 2018 (after start=2016).
        prices = _make_prices(["A", "C"], cfg.start, cfg.end)
        prices_b = _make_prices(["B"], "2018-01-02", cfg.end)
        prices = pd.concat([prices, prices_b], axis=1)
        result = check_survivorship(universe, cfg.start, prices)
        assert result["biased"]
        assert "B" in result["tickers_missing_start"]
        assert "SURVIVORSHIP-BIASED" in result["label"]

    def test_ticker_not_in_prices_is_flagged(self, cfg):
        universe = ["A", "B", "D"]  # D not in prices
        prices = _make_prices(["A", "B"], cfg.start, cfg.end)
        result = check_survivorship(universe, cfg.start, prices)
        assert result["biased"]
        assert "D" in result["tickers_missing_start"]

    def test_empty_prices_returns_biased(self, cfg):
        result = check_survivorship(["A", "B"], cfg.start, pd.DataFrame())
        assert result["biased"]
        assert result["n_full_history"] == 0


# ── Regime count tests ────────────────────────────────────────────────────────

class TestRegimeCount:
    def test_few_transitions_triggers_caveat(self):
        dates = pd.bdate_range("2018-01-02", "2020-12-31")
        # Only 2 transitions.
        phases = ["mid_upcycle"] * 100 + ["downcycle"] * 100 + ["mid_upcycle"] * (len(dates) - 200)
        history = pd.DataFrame({"phase": phases[:len(dates)]}, index=dates)
        result = check_regime_count(history)
        assert result["n_phase_transitions"] < 4
        assert "not a statistically meaningful" in result["caveat"]

    def test_many_transitions_produces_context_caveat(self):
        dates = pd.bdate_range("2010-01-04", "2023-12-29")
        # Alternate every 100 days → many transitions.
        phases = []
        for i, d in enumerate(dates):
            phases.append("mid_upcycle" if (i // 100) % 2 == 0 else "downcycle")
        history = pd.DataFrame({"phase": phases}, index=dates)
        result = check_regime_count(history)
        assert result["n_phase_transitions"] >= 4
        assert "regime" in result["caveat"].lower()

    def test_empty_history_returns_zero_phases(self):
        result = check_regime_count(pd.DataFrame())
        assert result["n_phases_observed"] == 0
        assert "REGIME CAVEAT" in result["caveat"]


# ── Cost sensitivity tests ────────────────────────────────────────────────────

class TestCostSensitivity:
    def test_one_row_per_multiplier(self, cfg):
        gross = _make_gross_returns()
        rebal_log = _make_rebalance_log(pd.bdate_range("2018-01-31", periods=60, freq="BM"))
        result = check_cost_sensitivity(gross, rebal_log, cfg.portfolio_nav, [1.0, 2.0, 3.0])
        assert len(result) == 3
        assert list(result["tc_multiplier"]) == [1.0, 2.0, 3.0]

    def test_higher_tc_means_lower_sharpe(self, cfg):
        gross = _make_gross_returns()
        rebal_log = _make_rebalance_log(pd.bdate_range("2018-01-31", periods=60, freq="BM"))
        result = check_cost_sensitivity(gross, rebal_log, cfg.portfolio_nav, [1.0, 2.0, 3.0])
        sharpes = result["sharpe_net"].tolist()
        # Sharpe should be non-increasing as TC increases.
        assert sharpes[0] >= sharpes[1] >= sharpes[2]

    def test_default_multipliers(self, cfg):
        gross = _make_gross_returns()
        result = check_cost_sensitivity(gross, pd.DataFrame(), cfg.portfolio_nav)
        assert len(result) == 3  # default [1.0, 2.0, 3.0]


# ── Quality coverage tests ────────────────────────────────────────────────────

class TestQualityCoverageHonesty:
    def test_no_coverage_returns_caveat(self, cfg):
        result = check_quality_coverage_honesty(None, None, cfg)
        assert not result["covered"]
        assert "QUALITY COVERAGE CAVEAT" in result["caveat"]
        assert "Value + Momentum only" in result["caveat"]

    def test_partial_coverage_marks_dates(self, cfg):
        covered_start = pd.Timestamp("2018-06-30")
        covered_end = pd.Timestamp("2022-12-31")
        result = check_quality_coverage_honesty(covered_start, covered_end, cfg)
        assert result["covered"]
        assert result["covered_start"] == covered_start
        assert "2018-06-30" in result["caveat"]

    def test_caveat_mentions_never_full_period(self, cfg):
        result = check_quality_coverage_honesty(
            pd.Timestamp("2019-01-01"),
            pd.Timestamp("2022-12-31"),
            cfg,
        )
        assert "Never present" in result["caveat"] or "only" in result["caveat"].lower()


# ── Disclosure block ──────────────────────────────────────────────────────────

class TestDisclosureBlock:
    def test_disclosure_block_has_all_sections(self, cfg):
        universe = ["A", "B", "C"]
        prices = _make_prices(universe, cfg.start, cfg.end)
        gross = _make_gross_returns()
        regime_history = pd.DataFrame()
        rebal_log = pd.DataFrame()

        block = generate_disclosure_block(
            config=cfg,
            universe=universe,
            prices_wide=prices,
            regime_history=regime_history,
            gross_returns=gross,
            rebalance_log=rebal_log,
        )

        assert "survivorship" in block
        assert "regime_count" in block
        assert "cost_sensitivity" in block
        assert "quality_coverage" in block

    def test_disclosure_block_survivorship_and_quality_non_empty(self, cfg):
        block = generate_disclosure_block(
            config=cfg,
            universe=["A"],
            prices_wide=pd.DataFrame(),
            regime_history=pd.DataFrame(),
            gross_returns=pd.Series(dtype=float),
            rebalance_log=pd.DataFrame(),
        )
        assert block["survivorship"]["label"]
        assert block["quality_coverage"]["caveat"]
