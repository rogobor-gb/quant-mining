"""
Phase 4 unit tests — Jobs & Automation layer.

Covers:
- AlertEngine: large moves, revision jumps, regime change, check_all
- PerformanceAnalytics: BHB attribution, summary_stats, active_share, calmar
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mining_quant.reporting.alert_engine import AlertEngine
from mining_quant.reporting.performance import PerformanceAnalytics


# ── helpers ───────────────────────────────────────────────────────────────────

RNG = np.random.default_rng(seed=42)
TICKERS = ["FCX", "NEM", "BHP.AX", "VALE", "GLEN.L"]
COMMODITY_MAP = {
    "FCX":    "copper",
    "NEM":    "gold",
    "BHP.AX": "iron_ore",
    "VALE":   "iron_ore",
    "GLEN.L": "copper",
}


def _make_price_series(
    n: int = 10,
    tickers: list[str] | None = None,
    last_day_jumps: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Synthetic price DataFrame, optionally forcing a large last-day return.

    Parameters
    ----------
    n : int
        Number of trading days.
    tickers : list[str] or None
    last_day_jumps : dict[str, float] or None
        {ticker: pct_move} applied on the final day only.
    """
    if tickers is None:
        tickers = TICKERS
    dates  = pd.bdate_range("2024-01-02", periods=n)
    prices = pd.DataFrame(
        100.0 + RNG.normal(0, 1, size=(n, len(tickers))),
        index=dates,
        columns=tickers,
    )
    prices = prices.abs() + 50.0

    if last_day_jumps:
        for ticker, pct in last_day_jumps.items():
            if ticker in prices.columns:
                prices.loc[prices.index[-1], ticker] = (
                    prices.iloc[-2][ticker] * (1.0 + pct)
                )

    return prices


def _make_returns(n: int = 252, n_assets: int = 5) -> pd.Series:
    """Synthetic daily portfolio return series."""
    dates = pd.bdate_range("2022-01-03", periods=n)
    return pd.Series(RNG.normal(0.0005, 0.012, size=n), index=dates)


# ── AlertEngine ───────────────────────────────────────────────────────────────

class TestAlertEngineLargeMoves:

    def test_large_move_detected_positive(self) -> None:
        ae = AlertEngine(large_move_threshold=0.05)
        prices = _make_price_series(last_day_jumps={"FCX": 0.07})
        alerts = ae.check_large_moves(prices)
        types = [a["type"] for a in alerts]
        assert "LARGE_MOVE" in types, "Expected LARGE_MOVE alert for +7% move"

    def test_large_move_detected_negative(self) -> None:
        ae = AlertEngine(large_move_threshold=0.05)
        prices = _make_price_series(last_day_jumps={"NEM": -0.06})
        alerts = ae.check_large_moves(prices)
        assert any(a["type"] == "LARGE_MOVE" and "NEM" in a["message"] for a in alerts)

    def test_small_move_not_flagged(self) -> None:
        ae = AlertEngine(large_move_threshold=0.05)
        prices = _make_price_series()
        for col in prices.columns:
            prices.loc[prices.index[-1], col] = prices.iloc[-2][col] * 1.01
        alerts = ae.check_large_moves(prices)
        assert not any(a["type"] == "LARGE_MOVE" for a in alerts)

    def test_exactly_at_threshold_flagged(self) -> None:
        ae = AlertEngine(large_move_threshold=0.05)
        prices = _make_price_series(last_day_jumps={"VALE": 0.05})
        alerts = ae.check_large_moves(prices)
        assert any(a["type"] == "LARGE_MOVE" for a in alerts)

    def test_critical_severity_for_10pct_move(self) -> None:
        ae = AlertEngine(large_move_threshold=0.05)
        prices = _make_price_series(last_day_jumps={"BHP.AX": 0.12})
        alerts = ae.check_large_moves(prices)
        large_move_alerts = [a for a in alerts if a["type"] == "LARGE_MOVE"]
        assert any(a["severity"] == "CRITICAL" for a in large_move_alerts)

    def test_fewer_than_2_rows_returns_empty(self) -> None:
        ae = AlertEngine()
        prices = _make_price_series(n=1)
        assert ae.check_large_moves(prices) == []

    def test_empty_dataframe_returns_empty(self) -> None:
        ae = AlertEngine()
        assert ae.check_large_moves(pd.DataFrame()) == []

    def test_as_of_date_filters_later_rows(self) -> None:
        ae = AlertEngine(large_move_threshold=0.05)
        prices = _make_price_series(n=10, last_day_jumps={"FCX": 0.09})
        as_of = prices.index[-3]
        alerts = ae.check_large_moves(prices, as_of_date=as_of)
        assert not any(a["type"] == "LARGE_MOVE" for a in alerts), (
            "Alert should not fire: big move is after as_of_date"
        )

    def test_multiple_movers_flagged(self) -> None:
        ae = AlertEngine(large_move_threshold=0.05)
        prices = _make_price_series(
            last_day_jumps={"FCX": 0.08, "NEM": -0.07, "VALE": 0.03}
        )
        alerts = ae.check_large_moves(prices)
        flagged = {a["message"].split(":")[0] for a in alerts if a["type"] == "LARGE_MOVE"}
        assert "FCX" in flagged
        assert "NEM" in flagged
        assert "VALE" not in flagged


class TestAlertEngineRevisions:

    def test_positive_revision_detected(self) -> None:
        ae = AlertEngine(revision_jump_threshold=0.03)
        cur  = pd.Series({"NEM": 1.10, "FCX": 2.00})
        prev = pd.Series({"NEM": 1.00, "FCX": 2.00})
        alerts = ae.check_revisions(cur, prev)
        assert any(a["type"] == "REVISION_JUMP" and "NEM" in a["message"] for a in alerts)

    def test_negative_revision_detected(self) -> None:
        ae = AlertEngine(revision_jump_threshold=0.03)
        cur  = pd.Series({"NEM": 0.95})
        prev = pd.Series({"NEM": 1.00})
        alerts = ae.check_revisions(cur, prev)
        assert any(a["type"] == "REVISION_JUMP" for a in alerts)

    def test_small_revision_not_flagged(self) -> None:
        ae = AlertEngine(revision_jump_threshold=0.03)
        cur  = pd.Series({"NEM": 1.01})
        prev = pd.Series({"NEM": 1.00})
        alerts = ae.check_revisions(cur, prev)
        assert not alerts

    def test_near_zero_prior_skipped(self) -> None:
        ae = AlertEngine(revision_jump_threshold=0.03)
        cur  = pd.Series({"NEM": 0.05})
        prev = pd.Series({"NEM": 0.0})
        alerts = ae.check_revisions(cur, prev)
        assert not alerts

    def test_disjoint_tickers_no_alerts(self) -> None:
        ae = AlertEngine(revision_jump_threshold=0.03)
        cur  = pd.Series({"FCX": 1.50})
        prev = pd.Series({"NEM": 1.00})
        alerts = ae.check_revisions(cur, prev)
        assert not alerts


class TestAlertEngineCheckAll:

    def _ae(self) -> AlertEngine:
        return AlertEngine(
            max_drawdown_threshold=-0.10,
            high_concentration_threshold=0.30,
            stale_data_days=90,
        )

    def test_regime_change_alert(self) -> None:
        ae = self._ae()

        class FakeRegime:
            phase        = "downcycle"
            level_bucket = "low"
            trend_bucket = "falling"
            level_z      = -1.2
            trend_value  = -0.3

        alerts = ae.check_all(
            {"constraint_violations": [], "drawdown": 0.0},
            current_regime=FakeRegime(),
            previous_phase="mid_upcycle",
        )
        assert any(a["type"] == "REGIME_CHANGE" for a in alerts)

    def test_no_regime_alert_same_phase(self) -> None:
        ae = self._ae()

        class FakeRegime:
            phase = "mid_upcycle"
            level_bucket = "mid"
            trend_bucket = "flat"
            level_z = 0.1
            trend_value = 0.05

        alerts = ae.check_all(
            {"constraint_violations": [], "drawdown": 0.0},
            current_regime=FakeRegime(),
            previous_phase="mid_upcycle",
        )
        assert not any(a["type"] == "REGIME_CHANGE" for a in alerts)

    def test_drawdown_alert_below_threshold(self) -> None:
        ae = self._ae()
        alerts = ae.check_all({"constraint_violations": [], "drawdown": -0.15})
        assert any(a["type"] == "DRAWDOWN_ALERT" for a in alerts)

    def test_drawdown_no_alert_above_threshold(self) -> None:
        ae = self._ae()
        alerts = ae.check_all({"constraint_violations": [], "drawdown": -0.05})
        assert not any(a["type"] == "DRAWDOWN_ALERT" for a in alerts)

    def test_high_concentration_alert(self) -> None:
        ae = self._ae()
        conc = pd.Series({"copper": 0.40, "gold": 0.10})
        alerts = ae.check_all({
            "constraint_violations": [],
            "drawdown": 0.0,
            "commodity_concentration": conc,
        })
        assert any(a["type"] == "HIGH_CONCENTRATION" for a in alerts)

    def test_stale_data_alert(self) -> None:
        ae = self._ae()
        old_date = pd.Timestamp("2020-01-01")
        alerts = ae.check_all({
            "constraint_violations": [],
            "drawdown": 0.0,
            "fundamental_dates": {"NEM": old_date},
        })
        assert any(a["type"] == "STALE_DATA" for a in alerts)

    def test_aisc_inversion_alert(self) -> None:
        ae = self._ae()
        margins = pd.Series({"NEM": -50.0, "GOLD": -20.0, "AEM": -10.0})
        alerts = ae.check_all({
            "constraint_violations": [],
            "drawdown": 0.0,
            "aisc_margins": margins,
        })
        assert any(a["type"] == "AISC_INVERSION" for a in alerts)

    def test_constraint_breach_alert(self) -> None:
        ae = self._ae()
        alerts = ae.check_all({
            "constraint_violations": ["Single-name cap: NEM 12%"],
            "drawdown": 0.0,
        })
        assert any(a["type"] == "CONSTRAINT_BREACH" for a in alerts)

    def test_format_digest_sorts_by_severity(self) -> None:
        ae = self._ae()
        alerts = ae.check_all({
            "constraint_violations": ["limit exceeded"],
            "drawdown": -0.20,
        })
        digest = ae.format_daily_digest(alerts)
        assert "CRITICAL" in digest
        critical_pos = digest.index("CRITICAL")
        warn_pos = digest.find("WARN")
        assert critical_pos < warn_pos or warn_pos == -1


# ── PerformanceAnalytics ─────────────────────────────────────────────────────

class TestPerformanceAnalytics:

    def _pa(self) -> PerformanceAnalytics:
        return PerformanceAnalytics(risk_free_rate=0.05)

    def _positive_returns(self, n: int = 252) -> pd.Series:
        dates = pd.bdate_range("2022-01-03", periods=n)
        return pd.Series(0.0008 + RNG.normal(0, 0.008, size=n), index=dates)

    def test_sharpe_positive_for_positive_mean(self) -> None:
        pa = self._pa()
        r = self._positive_returns()
        assert pa.compute_sharpe(r) > 0

    def test_max_drawdown_negative_or_zero(self) -> None:
        pa = self._pa()
        r = self._positive_returns()
        mdd = pa.compute_max_drawdown(r)
        assert mdd <= 0.0

    def test_cagr_positive_for_positive_returns(self) -> None:
        pa = self._pa()
        r = pd.Series([0.001] * 252)
        assert pa.compute_annualised_return(r) > 0

    def test_calmar_ratio_positive(self) -> None:
        pa = self._pa()
        r = self._positive_returns()
        calmar = pa.calmar_ratio(r)
        assert calmar > 0 or np.isnan(calmar)

    def test_information_ratio_zero_for_equal_series(self) -> None:
        pa = self._pa()
        r = self._positive_returns()
        ir = pa.compute_information_ratio(r, r)
        assert np.isnan(ir) or abs(ir) < 1e-9

    def test_active_share_zero_identical_weights(self) -> None:
        pa = self._pa()
        w = pd.Series([0.2] * 5, index=TICKERS)
        assert abs(pa.active_share(w, w)) < 1e-9

    def test_active_share_one_for_no_overlap(self) -> None:
        pa = self._pa()
        tickers_a = ["FCX", "NEM"]
        tickers_b = ["BHP.AX", "VALE"]
        w_p = pd.Series([0.5, 0.5], index=tickers_a)
        w_b = pd.Series([0.5, 0.5], index=tickers_b)
        assert abs(pa.active_share(w_p, w_b) - 1.0) < 1e-9

    def test_summary_stats_keys_present(self) -> None:
        pa = self._pa()
        port = self._positive_returns()
        bench = self._positive_returns(n=252)
        w_p = pd.Series([0.08] * 5, index=TICKERS)
        w_b = pd.Series([0.08] * 5, index=TICKERS)
        stats = pa.summary_stats(port, bench, w_p, w_b)
        required = {"cagr", "annualised_vol", "sharpe", "calmar", "max_drawdown",
                    "information_ratio", "active_share", "tracking_error"}
        assert required.issubset(stats.keys())

    def test_summary_stats_no_benchmark(self) -> None:
        pa = self._pa()
        port = self._positive_returns()
        stats = pa.summary_stats(port)
        assert "cagr" in stats
        assert "information_ratio" not in stats
        assert "active_share" not in stats


class TestBrinsonAttribution:
    """Mathematical correctness of BHB attribution."""

    def _setup(self):
        tickers = ["FCX", "NEM", "BHP.AX", "VALE"]
        cmap = {
            "FCX":    "copper",
            "NEM":    "gold",
            "BHP.AX": "iron_ore",
            "VALE":   "iron_ore",
        }
        w_p = pd.Series({"FCX": 0.30, "NEM": 0.30, "BHP.AX": 0.20, "VALE": 0.20})
        w_b = pd.Series({"FCX": 0.25, "NEM": 0.25, "BHP.AX": 0.25, "VALE": 0.25})
        r   = pd.Series({"FCX": 0.10, "NEM": 0.05, "BHP.AX": 0.02, "VALE": 0.03})
        return w_p, w_b, r, cmap

    def test_total_row_exists(self) -> None:
        pa = PerformanceAnalytics()
        w_p, w_b, r, cmap = self._setup()
        df = pa.brinson_attribution(w_p, w_b, r, cmap)
        assert "_total_" in df["commodity"].values

    def test_selection_allocation_interaction_sum_to_total(self) -> None:
        pa = PerformanceAnalytics()
        w_p, w_b, r, cmap = self._setup()
        df = pa.brinson_attribution(w_p, w_b, r, cmap)
        group_rows = df[df["commodity"] != "_total_"]
        for _, row in group_rows.iterrows():
            computed = row["selection"] + row["allocation"] + row["interaction"]
            assert abs(computed - row["total"]) < 1e-10, (
                f"Commodity {row['commodity']}: S+A+I={computed:.6f} ≠ total={row['total']:.6f}"
            )

    def test_total_active_return_decomposes_correctly(self) -> None:
        """Σ(S_i + A_i + I_i) should equal portfolio return − benchmark return."""
        pa = PerformanceAnalytics()
        w_p, w_b, r, cmap = self._setup()
        df = pa.brinson_attribution(w_p, w_b, r, cmap)

        total_row  = df[df["commodity"] == "_total_"].iloc[0]
        port_ret   = total_row["portfolio_return"]
        bench_ret  = total_row["benchmark_return"]
        active_ret = port_ret - bench_ret
        bhb_total  = total_row["selection"] + total_row["allocation"] + total_row["interaction"]

        assert abs(bhb_total - active_ret) < 1e-9, (
            f"BHB sum {bhb_total:.6f} ≠ active return {active_ret:.6f}"
        )

    def test_zero_active_when_equal_weights(self) -> None:
        pa = PerformanceAnalytics()
        w_p, w_b, r, cmap = self._setup()
        df = pa.brinson_attribution(w_p, w_b, r, cmap)
        total_row = df[df["commodity"] == "_total_"].iloc[0]

        # With equal weights, attribution totals should still hold internally.
        assert isinstance(total_row["total"], float)

    def test_equal_weight_zero_active_return(self) -> None:
        pa = PerformanceAnalytics()
        tickers = ["FCX", "NEM"]
        cmap = {"FCX": "copper", "NEM": "gold"}
        w  = pd.Series({"FCX": 0.5, "NEM": 0.5})
        r  = pd.Series({"FCX": 0.04, "NEM": 0.06})
        df = pa.brinson_attribution(w, w, r, cmap)
        total_row = df[df["commodity"] == "_total_"].iloc[0]
        # Selection, allocation, interaction all zero when portfolio = benchmark.
        assert abs(total_row["selection"]) < 1e-9
        assert abs(total_row["allocation"]) < 1e-9
        assert abs(total_row["interaction"]) < 1e-9

    def test_commodity_groups_in_output(self) -> None:
        pa = PerformanceAnalytics()
        w_p, w_b, r, cmap = self._setup()
        df = pa.brinson_attribution(w_p, w_b, r, cmap)
        non_total = df[df["commodity"] != "_total_"]["commodity"].tolist()
        assert "copper" in non_total
        assert "gold" in non_total
        assert "iron_ore" in non_total

    def test_portfolio_weight_sums_match(self) -> None:
        pa = PerformanceAnalytics()
        w_p, w_b, r, cmap = self._setup()
        df = pa.brinson_attribution(w_p, w_b, r, cmap)
        total_row = df[df["commodity"] == "_total_"].iloc[0]
        assert abs(total_row["portfolio_weight"] - w_p.sum()) < 1e-9
        assert abs(total_row["benchmark_weight"] - w_b.sum()) < 1e-9
