"""
B8 — Unit tests for the backtest report generator.

Acceptance criteria:
  1. Report renders end-to-end on a synthetic run.
  2. Verdict and disclosure block are always present and non-empty.
  3. Numbers tie out to the underlying series (spot-checked).
  4. Report without disclosure block is explicitly detectable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mining_quant.backtest.audit import generate_disclosure_block
from mining_quant.backtest.config import BacktestConfig
from mining_quant.backtest.factor_eval import FactorEvalResult, ICStats
from mining_quant.backtest.report import generate_report, print_report_summary
from mining_quant.backtest.walk_forward import WFResolution


# ── Fixtures ──────────────────────────────────────────────────────────────────

TICKERS = ["A", "B", "C", "D", "E"]
COMMODITY_MAP = {"A": "gold", "B": "gold", "C": "copper", "D": "copper", "E": "iron_ore"}
RNG = np.random.default_rng(seed=42)


@pytest.fixture
def cfg() -> BacktestConfig:
    return BacktestConfig(
        start=pd.Timestamp("2018-01-01"),
        end=pd.Timestamp("2022-12-31"),
        initial_train_end=pd.Timestamp("2020-12-31"),
    )


def _make_factor_result() -> FactorEvalResult:
    ic_stats = ICStats(
        mean_ic=0.08,
        ic_vol=0.15,
        ic_ir=0.08 / 0.15,
        t_stat=2.1,
        hit_rate=0.60,
        n_periods=60,
        covered_start=pd.Timestamp("2019-01-01"),
        covered_end=pd.Timestamp("2022-12-31"),
    )
    return FactorEvalResult(
        ic_by_factor={"Quality": ic_stats, "Value": ic_stats, "Momentum": ic_stats, "Composite": ic_stats},
        regime_ic=pd.DataFrame({"factor": ["Composite"], "phase": ["mid_upcycle"], "mean_ic": [0.08], "n_periods": [30]}),
        breadth_cluster=60.0,
        breadth_eff=24.0,
        rebalances_per_year=12.0,
        implied_ir_cluster={"Composite": 0.08 * 60 ** 0.5},
        implied_ir_eff={"Composite": 0.08 * 24 ** 0.5},
        quality_covered_start=pd.Timestamp("2019-01-01"),
        quality_covered_end=pd.Timestamp("2022-12-31"),
    )


def _make_prices_wide(n_days: int = 252 * 5) -> pd.DataFrame:
    dates = pd.bdate_range("2018-01-02", periods=n_days)
    prices = 100.0 * np.exp(np.cumsum(RNG.normal(0.0002, 0.015, (n_days, len(TICKERS))), axis=0))
    return pd.DataFrame(prices, index=dates, columns=TICKERS)


def _make_weight_panel(price_index: pd.DatetimeIndex, n_rebal: int = 60) -> pd.DataFrame:
    idx = price_index[::int(len(price_index) / n_rebal)][:n_rebal]
    weights = np.full((n_rebal, len(TICKERS)), 1.0 / len(TICKERS))
    return pd.DataFrame(weights, index=idx, columns=TICKERS)


def _make_returns(n: int = 252 * 5) -> pd.Series:
    dates = pd.bdate_range("2018-01-02", periods=n)
    return pd.Series(RNG.normal(0.0005, 0.012, n), index=dates)


def _make_rebalance_log(weight_panel: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {"total_cost_bps": RNG.uniform(10, 40, len(weight_panel))},
        index=weight_panel.index,
    )


def _make_wf_results() -> dict[str, WFResolution]:
    return {
        name: WFResolution(name, 1.0, 0.1, 0.07, False, 1.0, {})
        for name in [
            "mid_cycle_proxy", "momentum_weights", "tactical_buffer",
            "trend_band_sigma", "cycle_phase_confusion", "lam_active_tilt",
            "hedge_tilt", "exploration_premium", "tactical_sizing",
            "streaming_comparability",
        ]
    }


# ── Report generation tests ───────────────────────────────────────────────────

class TestGenerateReport:
    def test_renders_end_to_end_on_synthetic_data(self, cfg):
        prices = _make_prices_wide()
        wp = _make_weight_panel(prices.index)
        gross = _make_returns()
        net = gross - 0.0005
        rebal_log = _make_rebalance_log(wp)
        factor_result = _make_factor_result()

        report = generate_report(
            config=cfg,
            factor_result=factor_result,
            weight_panel=wp,
            gross_returns=gross,
            net_returns=net,
            benchmark_returns=_make_returns(),
            rebalance_log=rebal_log,
            universe=TICKERS,
            commodity_map=COMMODITY_MAP,
            prices_wide=prices,
            regime_history=pd.DataFrame(),
            wf_results=_make_wf_results(),
        )

        assert isinstance(report, dict)
        assert "verdict" in report
        assert "disclosure" in report
        assert "headline_performance" in report
        assert "factor_evidence" in report
        assert "attribution" in report
        assert "parameter_resolutions" in report
        assert "walk_forward_stability" in report

    def test_verdict_is_non_empty(self, cfg):
        factor_result = _make_factor_result()
        prices = _make_prices_wide()
        wp = _make_weight_panel(prices.index)
        gross = _make_returns()
        net = gross - 0.0005

        report = generate_report(
            config=cfg, factor_result=factor_result, weight_panel=wp,
            gross_returns=gross, net_returns=net,
            benchmark_returns=None, rebalance_log=_make_rebalance_log(wp),
            universe=TICKERS, commodity_map=COMMODITY_MAP,
            prices_wide=prices, regime_history=pd.DataFrame(),
        )
        verdict = report["verdict"]
        assert isinstance(verdict, str)
        assert len(verdict) > 20

    def test_disclosure_block_always_present(self, cfg):
        """Even on empty inputs the disclosure block must be present."""
        factor_result = _make_factor_result()

        report = generate_report(
            config=cfg,
            factor_result=factor_result,
            weight_panel=pd.DataFrame(),
            gross_returns=pd.Series(dtype=float),
            net_returns=pd.Series(dtype=float),
            benchmark_returns=None,
            rebalance_log=pd.DataFrame(),
            universe=TICKERS,
            commodity_map=COMMODITY_MAP,
            prices_wide=pd.DataFrame(),
            regime_history=pd.DataFrame(),
        )
        assert report["disclosure"] is not None
        assert report["disclosure"]  # non-empty dict

    def test_headline_performance_ties_out(self, cfg):
        """CAGR from the report should equal direct computation."""
        from mining_quant.reporting.performance import PerformanceAnalytics

        prices = _make_prices_wide()
        wp = _make_weight_panel(prices.index)
        gross = _make_returns()
        net = gross - 0.0005

        report = generate_report(
            config=cfg, factor_result=_make_factor_result(), weight_panel=wp,
            gross_returns=gross, net_returns=net,
            benchmark_returns=None, rebalance_log=_make_rebalance_log(wp),
            universe=TICKERS, commodity_map=COMMODITY_MAP,
            prices_wide=prices, regime_history=pd.DataFrame(),
        )

        analytics = PerformanceAnalytics(risk_free_rate=cfg.risk_free_rate)
        expected_cagr = analytics.compute_annualised_return(net)
        reported_cagr = report["headline_performance"].get("cagr", float("nan"))

        assert reported_cagr == pytest.approx(expected_cagr, rel=1e-6)

    def test_equity_curve_starts_near_one(self, cfg):
        prices = _make_prices_wide()
        wp = _make_weight_panel(prices.index)
        gross = _make_returns()
        net = gross - 0.0005

        report = generate_report(
            config=cfg, factor_result=_make_factor_result(), weight_panel=wp,
            gross_returns=gross, net_returns=net,
            benchmark_returns=None, rebalance_log=_make_rebalance_log(wp),
            universe=TICKERS, commodity_map=COMMODITY_MAP,
            prices_wide=prices, regime_history=pd.DataFrame(),
        )
        eq = report["equity_curve"]
        if not eq.empty:
            assert abs(float(eq.iloc[0]) - (1.0 + float(net.iloc[0]))) < 1e-9

    def test_drawdown_series_non_positive(self, cfg):
        prices = _make_prices_wide()
        wp = _make_weight_panel(prices.index)
        gross = _make_returns()
        net = gross - 0.0005

        report = generate_report(
            config=cfg, factor_result=_make_factor_result(), weight_panel=wp,
            gross_returns=gross, net_returns=net,
            benchmark_returns=None, rebalance_log=_make_rebalance_log(wp),
            universe=TICKERS, commodity_map=COMMODITY_MAP,
            prices_wide=prices, regime_history=pd.DataFrame(),
        )
        dd = report["drawdown_series"]
        if not dd.empty:
            assert (dd <= 0).all()


class TestPrintReportSummary:
    def test_print_does_not_crash(self, cfg, capsys):
        prices = _make_prices_wide()
        wp = _make_weight_panel(prices.index)
        gross = _make_returns()
        net = gross - 0.0005

        report = generate_report(
            config=cfg, factor_result=_make_factor_result(), weight_panel=wp,
            gross_returns=gross, net_returns=net,
            benchmark_returns=None, rebalance_log=_make_rebalance_log(wp),
            universe=TICKERS, commodity_map=COMMODITY_MAP,
            prices_wide=prices, regime_history=pd.DataFrame(),
            wf_results=_make_wf_results(),
        )
        print_report_summary(report)
        captured = capsys.readouterr()
        assert "BACKTEST REPORT" in captured.out
        assert "VERDICT" in captured.out

    def test_missing_disclosure_flagged(self, capsys):
        report = {"verdict": "some verdict", "disclosure": None}
        print_report_summary(report)
        captured = capsys.readouterr()
        assert "MISSING" in captured.out or "disclosure" in captured.out.lower()
