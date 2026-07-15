"""
B7 — Survivorship + robustness audit.  ★ Honesty layer.

This module is not optional.  For personal savings the failure mode is
believing an inflated backtest.

Checks
------
1. **Survivorship bias.**  universe.yaml is *today's* survivors.
   Backtesting today's survivors over history overstates returns.
   We label results when full-window history is unavailable.

2. **Sample-size / regime-count caveat.**  Count distinct cycle phases
   observed.  Two cycles is not a statistically meaningful sample for
   a regime-switching strategy; this is stated explicitly next to any
   Sharpe/IR.

3. **Cost realism.**  Re-run the net curve at 1×, 2×, 3× modelled TC
   and report IR sensitivity.

4. **Quality-coverage honesty.**  Restate B3's caveat: the full-thesis
   (Q+V+M) result exists only over the fundamentally-covered sub-period.

The disclosure block returned by ``generate_disclosure_block()`` must be
included verbatim in every backtest report (B8).  A results report
without it should fail review.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mining_quant.backtest.config import BacktestConfig
from mining_quant.reporting.performance import PerformanceAnalytics


# ── Public helpers ────────────────────────────────────────────────────────────

def check_survivorship(
    universe: list[str],
    start: pd.Timestamp,
    prices_wide: pd.DataFrame,
) -> dict:
    """Assess survivorship bias for the backtest universe.

    Parameters
    ----------
    universe : list of str
        Tickers in the current (today's) universe.
    start : pd.Timestamp
        Start of the backtest window.
    prices_wide : pd.DataFrame
        Wide price panel; rows = dates, columns = tickers.

    Returns
    -------
    dict with keys:
        biased : bool — True if any ticker lacks full-window history.
        n_full_history : int — tickers with prices from start onwards.
        n_total : int — total universe size.
        tickers_missing_start : list — tickers with no prices at start.
        label : str — disclosure label to attach to results.

    Notes
    -----
    Mitigation options (in order of preference):
      (a) Reconstruct point-in-time universe membership if historical
          constituent data exists.
      (b) At minimum, exclude names that entered after ``start`` and
          label results "survivorship-biased upper bound."
    """
    n_total = len(universe)

    if prices_wide.empty:
        return {
            "biased": True,
            "n_full_history": 0,
            "n_total": n_total,
            "tickers_missing_start": list(universe),
            "label": "SURVIVORSHIP-BIASED UPPER BOUND (no price data to assess)",
        }

    missing: list[str] = []
    for ticker in universe:
        if ticker not in prices_wide.columns:
            missing.append(ticker)
            continue
        series = prices_wide[ticker].dropna()
        if series.empty or series.index.min() > start:
            missing.append(ticker)

    n_full = n_total - len(missing)
    biased = len(missing) > 0

    label = (
        f"SURVIVORSHIP-BIASED UPPER BOUND "
        f"({len(missing)} of {n_total} tickers lack full-window history)"
        if biased
        else "Survivorship assessment: all tickers have full-window price history."
    )

    return {
        "biased": biased,
        "n_full_history": n_full,
        "n_total": n_total,
        "tickers_missing_start": missing,
        "label": label,
    }


def check_regime_count(
    regime_history: pd.DataFrame,
) -> dict:
    """Count distinct cycle phases and assess statistical significance.

    Parameters
    ----------
    regime_history : pd.DataFrame
        Output of CycleClassifier.classify_history; must have a ``phase``
        column and a DatetimeIndex.

    Returns
    -------
    dict with keys:
        n_phases_observed : int
        phases : list of str
        n_phase_transitions : int
        caveat : str — plain-language statistical caveat.
    """
    if regime_history.empty or "phase" not in regime_history.columns:
        return {
            "n_phases_observed": 0,
            "phases": [],
            "n_phase_transitions": 0,
            "caveat": (
                "REGIME CAVEAT: No regime history available.  "
                "Statistical significance of regime-switching results cannot be assessed."
            ),
        }

    phases = list(regime_history["phase"].unique())
    n_phases = len(phases)
    transitions = int((regime_history["phase"] != regime_history["phase"].shift()).sum())

    caveat = (
        f"REGIME CAVEAT: {n_phases} distinct phase(s) observed with "
        f"{transitions} transitions.  "
    )
    if transitions < 4:
        caveat += (
            "Fewer than 4 full cycle transitions is not a statistically meaningful "
            "sample for a regime-switching strategy.  Sharpe and IR figures should "
            "be interpreted with extreme caution."
        )
    else:
        caveat += (
            "A regime-switching strategy requires many cycles for statistical "
            "reliability; treat full-period metrics as indicative, not conclusive."
        )

    return {
        "n_phases_observed": n_phases,
        "phases": phases,
        "n_phase_transitions": transitions,
        "caveat": caveat,
    }


def check_cost_sensitivity(
    gross_returns: pd.Series,
    rebalance_log: pd.DataFrame,
    portfolio_nav: float,
    multipliers: list[float] | None = None,
    risk_free_rate: float = 0.05,
) -> pd.DataFrame:
    """Re-run the net curve at multiple TC multipliers.

    Parameters
    ----------
    gross_returns : pd.Series
        Daily gross portfolio returns.
    rebalance_log : pd.DataFrame
        Must have ``total_cost_bps`` column, date-indexed.
    portfolio_nav : float
    multipliers : list of float or None
        TC scaling factors.  Default [1.0, 2.0, 3.0].
    risk_free_rate : float

    Returns
    -------
    pd.DataFrame
        Columns: tc_multiplier, cagr_net, sharpe_net, max_drawdown_net,
        total_tc_bps_annualised.
        One row per multiplier.
    """
    if multipliers is None:
        multipliers = [1.0, 2.0, 3.0]

    analytics = PerformanceAnalytics(risk_free_rate=risk_free_rate)
    rows = []

    base_tc = (
        rebalance_log["total_cost_bps"].reindex(gross_returns.index, fill_value=0.0)
        if not rebalance_log.empty and "total_cost_bps" in rebalance_log.columns
        else pd.Series(0.0, index=gross_returns.index)
    )

    for mult in multipliers:
        tc_scaled = base_tc * mult
        net = gross_returns - tc_scaled / 10_000.0

        total_tc_annual = float(tc_scaled.sum() * 252 / max(len(net), 1))

        stats = analytics.summary_stats(net)
        rows.append({
            "tc_multiplier": mult,
            "cagr_net": stats["cagr"],
            "sharpe_net": stats["sharpe"],
            "max_drawdown_net": stats["max_drawdown"],
            "total_tc_bps_annualised": total_tc_annual,
        })

    return pd.DataFrame(rows)


def check_quality_coverage_honesty(
    quality_covered_start: "pd.Timestamp | None",
    quality_covered_end: "pd.Timestamp | None",
    config: BacktestConfig,
) -> dict:
    """Build the Quality-coverage disclosure.

    Parameters
    ----------
    quality_covered_start, quality_covered_end : pd.Timestamp or None
        From FactorEvalResult (B3).
    config : BacktestConfig

    Returns
    -------
    dict with keys:
        covered : bool
        covered_start, covered_end : pd.Timestamp or None
        caveat : str
    """
    if quality_covered_start is None:
        return {
            "covered": False,
            "covered_start": None,
            "covered_end": None,
            "caveat": (
                "QUALITY COVERAGE CAVEAT: No AISC/reserve data available.  "
                "Quality factor cannot be evaluated.  All results reflect "
                "Value + Momentum only (2-factor composite), not the full "
                "Quality + Value + Momentum thesis."
            ),
        }

    full_window = config.start.date() == quality_covered_start.date()
    caveat = (
        f"QUALITY COVERAGE CAVEAT: Full Q+V+M composite thesis applies only "
        f"from {quality_covered_start.date()} to {quality_covered_end.date()}.  "
        "Results before this window reflect Value + Momentum only.  "
        "Never present a short-history Quality IC as a full-period result."
    )

    return {
        "covered": True,
        "covered_start": quality_covered_start,
        "covered_end": quality_covered_end,
        "caveat": caveat,
    }


def generate_disclosure_block(
    config: BacktestConfig,
    universe: list[str],
    prices_wide: pd.DataFrame,
    regime_history: pd.DataFrame,
    gross_returns: pd.Series,
    rebalance_log: pd.DataFrame,
    quality_covered_start: "pd.Timestamp | None" = None,
    quality_covered_end: "pd.Timestamp | None" = None,
) -> dict:
    """Build the mandatory disclosure block for every backtest report.

    Parameters
    ----------
    config : BacktestConfig
    universe : list of str
    prices_wide : pd.DataFrame
    regime_history : pd.DataFrame
    gross_returns : pd.Series
    rebalance_log : pd.DataFrame
    quality_covered_start, quality_covered_end : pd.Timestamp or None

    Returns
    -------
    dict — the disclosure block.  Must be included verbatim in B8.

    Keys
    ----
    survivorship : dict (from check_survivorship)
    regime_count : dict (from check_regime_count)
    cost_sensitivity : pd.DataFrame (from check_cost_sensitivity)
    quality_coverage : dict (from check_quality_coverage_honesty)
    """
    survivorship = check_survivorship(universe, config.start, prices_wide)
    regime_count = check_regime_count(regime_history)
    cost_sensitivity = check_cost_sensitivity(
        gross_returns,
        rebalance_log,
        config.portfolio_nav,
        risk_free_rate=config.risk_free_rate,
    )
    quality_coverage = check_quality_coverage_honesty(
        quality_covered_start, quality_covered_end, config
    )

    return {
        "survivorship": survivorship,
        "regime_count": regime_count,
        "cost_sensitivity": cost_sensitivity,
        "quality_coverage": quality_coverage,
    }


def print_disclosure_block(block: dict) -> None:
    """Print the disclosure block to stdout in human-readable form."""
    print("=" * 70)
    print("B7 — MANDATORY DISCLOSURE BLOCK")
    print("=" * 70)

    surv = block.get("survivorship", {})
    print(f"\n[1. Survivorship]")
    print(f"  {surv.get('label', 'N/A')}")
    print(f"  Full-window history: {surv.get('n_full_history')}/{surv.get('n_total')} names")

    reg = block.get("regime_count", {})
    print(f"\n[2. Regime Count]")
    print(f"  {reg.get('caveat', 'N/A')}")

    cs = block.get("cost_sensitivity")
    if cs is not None and isinstance(cs, pd.DataFrame) and not cs.empty:
        print("\n[3. TC Sensitivity]")
        print(cs.to_string(index=False))

    qc = block.get("quality_coverage", {})
    print(f"\n[4. Quality Coverage]")
    print(f"  {qc.get('caveat', 'N/A')}")

    print("=" * 70)
