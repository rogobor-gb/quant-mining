"""
B8 — Backtest report.

Produces one coherent report leading with the evidence that decides
deployment.

Structure (verdict-first ordering)
-----------------------------------
1. **Verdict.** Fundamental-law ceiling (B3) vs realised OOS IR (B6)
   vs manual target 0.3-0.6.  2-3 sentences: does the strategy clear
   the bar for more than token capital?

2. **Honesty block (B7)** — survivorship, cycle count, TC sensitivity,
   covered period.  Present verbatim; a report without it fails review.

3. **Factor evidence (B3)** — per-factor IC table, regime-conditional
   IC, breadth estimates, implied IR ceiling.

4. **Headline performance** — net-of-cost CAGR, ann. vol, Sharpe, max
   DD, IR vs benchmark, active share.  Equity curve + drawdown series.

5. **Attribution** — BHB selection/allocation/interaction by commodity.

6. **Parameter resolutions (B6)** — recommended value + IS/OOS +
   reject flags for all ten items.

7. **Walk-forward stability** — OOS IR per roll window.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from mining_quant.backtest.audit import generate_disclosure_block, print_disclosure_block
from mining_quant.backtest.config import BacktestConfig
from mining_quant.backtest.factor_eval import FactorEvalResult, print_ic_summary
from mining_quant.backtest.walk_forward import WFResolution
from mining_quant.reporting.performance import PerformanceAnalytics


# ── Internal helpers ──────────────────────────────────────────────────────────

_TARGET_IR_LOW = 0.30
_TARGET_IR_HIGH = 0.60


def _build_verdict(
    factor_result: FactorEvalResult,
    wf_results: "dict[str, WFResolution] | None",
    realised_ir: float,
) -> str:
    """Produce a 2-3 sentence verdict.

    Parameters
    ----------
    factor_result : FactorEvalResult
    wf_results : dict or None
    realised_ir : float
        Realised OOS information ratio from replay.

    Returns
    -------
    str
    """
    composite_stats = factor_result.ic_by_factor.get("Composite")
    implied_ir = factor_result.implied_ir_eff.get("Composite", float("nan"))

    lines = []

    # Ceiling vs target.
    if np.isfinite(implied_ir):
        if implied_ir >= _TARGET_IR_LOW:
            lines.append(
                f"The fundamental-law IR ceiling for the Composite factor is "
                f"{implied_ir:.2f} (BR_eff-adjusted), which is within the "
                f"manual target range of {_TARGET_IR_LOW}–{_TARGET_IR_HIGH}."
            )
        else:
            lines.append(
                f"The fundamental-law IR ceiling is {implied_ir:.2f}, below "
                f"the manual target range of {_TARGET_IR_LOW}–{_TARGET_IR_HIGH}."
            )
    else:
        lines.append("Fundamental-law IR ceiling could not be computed (insufficient factor coverage).")

    # IC significance.
    if composite_stats and np.isfinite(composite_stats.t_stat):
        t = composite_stats.t_stat
        if abs(t) >= 2.0:
            lines.append(
                f"Composite IC is statistically significant (t = {t:.1f}, "
                f"mean IC = {composite_stats.mean_ic:.3f})."
            )
        elif abs(t) >= 1.65:
            lines.append(
                f"Composite IC is marginally significant (t = {t:.1f}); "
                "interpret with caution given the short sample."
            )
        else:
            lines.append(
                f"Composite IC is NOT statistically significant (t = {t:.1f}).  "
                "No demonstrated edge — do not deploy beyond token size."
            )

    # Realised OOS IR.
    if np.isfinite(realised_ir):
        if realised_ir >= _TARGET_IR_LOW:
            lines.append(
                f"Realised OOS IR = {realised_ir:.2f}: the strategy clears the "
                "bar for modest capital deployment.  Continue monitoring OOS "
                "stability before scaling."
            )
        else:
            lines.append(
                f"Realised OOS IR = {realised_ir:.2f}: below target.  "
                "Maintain token-size position until evidence improves."
            )

    return "  ".join(lines) if lines else "Insufficient data for verdict."


def _compute_walk_forward_stability(
    weight_panel: pd.DataFrame,
    prices_wide: pd.DataFrame,
    benchmark_returns: "pd.Series | None",
    config: BacktestConfig,
) -> pd.DataFrame:
    """OOS IR per walk-forward window.

    Parameters
    ----------
    weight_panel : pd.DataFrame
    prices_wide : pd.DataFrame
    benchmark_returns : pd.Series or None
    config : BacktestConfig

    Returns
    -------
    pd.DataFrame
        Columns: oos_start, oos_end, ir.
    """
    from mining_quant.backtest.walk_forward import _make_wf_windows
    from mining_quant.backtest.returns import expand_weights_to_daily

    analytics = PerformanceAnalytics(risk_free_rate=config.risk_free_rate)
    windows = _make_wf_windows(config)
    rows = []

    if weight_panel.empty or prices_wide.empty:
        return pd.DataFrame(columns=["oos_start", "oos_end", "ir"])

    common_tickers = weight_panel.columns.intersection(prices_wide.columns)
    if common_tickers.empty:
        return pd.DataFrame(columns=["oos_start", "oos_end", "ir"])

    daily_weights = expand_weights_to_daily(
        weight_panel[common_tickers], prices_wide.index
    )

    for _, _, oos_start, oos_end in windows:
        oos_mask = (prices_wide.index >= oos_start) & (prices_wide.index <= oos_end)
        if not oos_mask.any():
            continue

        oos_prices = prices_wide.loc[oos_mask, common_tickers]
        oos_weights = daily_weights.loc[oos_mask]

        oos_returns = analytics.compute_returns(oos_weights, oos_prices)

        if benchmark_returns is not None:
            bench_oos = benchmark_returns.reindex(oos_returns.index, fill_value=0.0)
            ir = analytics.compute_information_ratio(oos_returns, bench_oos)
        else:
            bench_oos = pd.Series(0.0, index=oos_returns.index)
            ir = analytics.compute_information_ratio(oos_returns, bench_oos)

        rows.append({"oos_start": oos_start, "oos_end": oos_end, "ir": ir})

    return pd.DataFrame(rows)


# ── Public entry point ────────────────────────────────────────────────────────

def generate_report(
    config: BacktestConfig,
    factor_result: FactorEvalResult,
    weight_panel: pd.DataFrame,
    gross_returns: pd.Series,
    net_returns: pd.Series,
    benchmark_returns: "pd.Series | None",
    rebalance_log: pd.DataFrame,
    universe: list[str],
    commodity_map: dict[str, str],
    prices_wide: pd.DataFrame,
    regime_history: pd.DataFrame,
    wf_results: "dict[str, WFResolution] | None" = None,
) -> dict[str, Any]:
    """Generate the full B8 backtest report as a structured dict.

    Parameters
    ----------
    config : BacktestConfig
    factor_result : FactorEvalResult
        Output of B3 (factor IC and breadth analysis).
    weight_panel : pd.DataFrame
        Output of B4 (PIT replay; rebalance-date target weights).
    gross_returns, net_returns : pd.Series
        Output of B5 (daily return series).
    benchmark_returns : pd.Series or None
        Benchmark daily returns for IR calculation.
    rebalance_log : pd.DataFrame
        Output of B4 (per-rebalance summary).
    universe : list of str
    commodity_map : dict
    prices_wide : pd.DataFrame
    regime_history : pd.DataFrame
    wf_results : dict or None
        Output of B6 (WalkForwardResolver.run()).

    Returns
    -------
    dict
        Structured report.  Keys follow the section order in the module
        docstring.  The ``"disclosure"`` key holds the B7 block verbatim.

    Notes
    -----
    The ``"disclosure"`` section MUST be present and non-empty.  Any
    consumer of this report should assert ``report["disclosure"]`` before
    presenting results.
    """
    analytics = PerformanceAnalytics(risk_free_rate=config.risk_free_rate)

    # ── Section 2: Honesty block (B7) — computed first; gates everything else ──
    disclosure = generate_disclosure_block(
        config=config,
        universe=universe,
        prices_wide=prices_wide,
        regime_history=regime_history,
        gross_returns=gross_returns,
        rebalance_log=rebalance_log,
        quality_covered_start=factor_result.quality_covered_start,
        quality_covered_end=factor_result.quality_covered_end,
    )

    # ── Section 4: Headline performance ───────────────────────────────────────
    last_w = weight_panel.iloc[-1] if not weight_panel.empty else pd.Series(dtype=float)
    bench_w = (
        pd.Series(1.0 / len(universe), index=universe) if universe else pd.Series(dtype=float)
    )

    if not net_returns.empty:
        perf_stats = analytics.summary_stats(
            portfolio_returns=net_returns,
            benchmark_returns=benchmark_returns,
            portfolio_weights=last_w,
            benchmark_weights=bench_w,
        )
    else:
        perf_stats = {}

    realised_ir = perf_stats.get("information_ratio", float("nan"))

    # ── Section 1: Verdict ─────────────────────────────────────────────────────
    verdict = _build_verdict(factor_result, wf_results, realised_ir)

    # ── Section 5: Attribution (Brinson-Hood-Beebower) ────────────────────────
    attribution: pd.DataFrame = pd.DataFrame()
    if not weight_panel.empty and not prices_wide.empty and not net_returns.empty:
        try:
            common = weight_panel.columns.intersection(prices_wide.columns)
            if not common.empty and benchmark_returns is not None:
                period_prices = prices_wide[common].pct_change().fillna(0.0)
                period_returns = period_prices.mean()  # simple equal-weight for period

                attribution = analytics.brinson_attribution(
                    portfolio_weights=last_w.reindex(common, fill_value=0.0),
                    benchmark_weights=bench_w.reindex(common, fill_value=0.0),
                    asset_returns=period_returns,
                    commodity_map=commodity_map,
                )
        except Exception:
            pass

    # ── Section 7: Walk-forward stability ─────────────────────────────────────
    wf_stability = _compute_walk_forward_stability(
        weight_panel, prices_wide, benchmark_returns, config
    )

    # ── Equity curve and drawdown ─────────────────────────────────────────────
    cumulative_net = (1.0 + net_returns).cumprod() if not net_returns.empty else pd.Series()
    drawdown_series = pd.Series(dtype=float)
    if not cumulative_net.empty:
        rolling_max = cumulative_net.cummax()
        drawdown_series = (cumulative_net - rolling_max) / rolling_max

    # ── Assemble report ───────────────────────────────────────────────────────
    report: dict[str, Any] = {
        # Section 1
        "verdict": verdict,
        # Section 2 — B7 block (mandatory; never absent)
        "disclosure": disclosure,
        # Section 3 — B3
        "factor_evidence": {
            "ic_by_factor": {
                k: v._asdict() for k, v in factor_result.ic_by_factor.items()
            },
            "regime_ic": factor_result.regime_ic,
            "breadth_cluster": factor_result.breadth_cluster,
            "breadth_eff": factor_result.breadth_eff,
            "implied_ir_cluster": factor_result.implied_ir_cluster,
            "implied_ir_eff": factor_result.implied_ir_eff,
            "quality_covered_start": factor_result.quality_covered_start,
            "quality_covered_end": factor_result.quality_covered_end,
        },
        # Section 4
        "headline_performance": perf_stats,
        "equity_curve": cumulative_net,
        "drawdown_series": drawdown_series,
        # Section 5
        "attribution": attribution,
        # Section 6 — B6
        "parameter_resolutions": wf_results or {},
        # Section 7
        "walk_forward_stability": wf_stability,
    }

    return report


def print_report_summary(report: dict[str, Any]) -> None:
    """Print a human-readable one-screen summary of the report.

    Parameters
    ----------
    report : dict
        Output of ``generate_report()``.
    """
    print("=" * 70)
    print("BACKTEST REPORT")
    print("=" * 70)

    print("\n[1. VERDICT]")
    print(f"  {report.get('verdict', 'N/A')}")

    # Section 2: disclosure block (mandatory).
    disc = report.get("disclosure")
    if disc:
        print_disclosure_block(disc)
    else:
        print("\n[2. DISCLOSURE BLOCK] *** MISSING — REPORT IS INVALID ***")

    print("\n[3. FACTOR EVIDENCE]")
    fe = report.get("factor_evidence", {})
    for fname, stats in fe.get("ic_by_factor", {}).items():
        mean_ic = stats.get("mean_ic", float("nan"))
        t_stat = stats.get("t_stat", float("nan"))
        print(f"  {fname:<12}  IC={mean_ic:.3f}  t={t_stat:.2f}")

    print(
        f"\n  BR_cluster={fe.get('breadth_cluster', float('nan')):.1f}  "
        f"BR_eff={fe.get('breadth_eff', float('nan')):.1f}"
    )

    comp_ir_eff = fe.get("implied_ir_eff", {}).get("Composite", float("nan"))
    print(f"  Implied IR ceiling (Composite, BR_eff): {comp_ir_eff:.3f}")

    print("\n[4. HEADLINE PERFORMANCE]")
    hp = report.get("headline_performance", {})
    for k, v in hp.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")

    print("\n[6. PARAMETER RESOLUTIONS]")
    for name, res in report.get("parameter_resolutions", {}).items():
        print(f"  {res}")

    wfs = report.get("walk_forward_stability")
    if wfs is not None and isinstance(wfs, pd.DataFrame) and not wfs.empty:
        print("\n[7. WALK-FORWARD STABILITY (OOS IR per window)]")
        print(wfs.to_string(index=False))

    print("=" * 70)
