"""
B3 — Factor IC and breadth analysis.  ★ GATING module.

Run this before building the full replay (B4-B8).  If the composite IC
is statistically indistinguishable from zero, or the implied IR ceiling
is far below the 0.3-0.6 manual target, stop and report that finding —
it is more valuable than a finished backtester wrapping a strategy with
no edge.

Fundamental law of active management
-------------------------------------
    IR ≈ IC · √BR

where IC is the cross-sectional information coefficient (Spearman rank
correlation of factor score to forward return) and BR is breadth (number
of independent bets per year).

Two breadth estimates are computed and reported:
  * Commodity-cluster proxy:
        BR_cluster = n_commodities × rebalances_per_year
  * Correlation-adjusted (participation ratio):
        BR_eff = (Σλᵢ)² / Σλᵢ²  × rebalances_per_year

    where λᵢ are the eigenvalues of the name return correlation matrix.
    The participation ratio measures effective number of independent
    equity factors.

IC statistics
-------------
For non-overlapping periods (h ≤ rebalance step) a plain t-stat is valid:

    t = mean(IC) / (std(IC) / √T)

When h > step (overlapping horizons) the IC series is autocorrelated.
Newey-West standard errors are used instead:

    NW_var = γ₀ + 2 Σₗ₌₁ᴸ (1 − l/(L+1)) γₗ
    L = overlap = ceil(h / step) − 1

where γₗ = autocovariance of IC at lag l.

Quality-coverage caveat (mandatory)
-------------------------------------
Quality IC can only be computed where AISC and reserve data is available.
The module tracks Quality coverage over time and reports IC *only for
the covered sub-period*.  Value + Momentum IC are reported over the full
window.  These sub-periods are never averaged together.
"""

from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from mining_quant.backtest.config import BacktestConfig
from mining_quant.backtest.pit_harness import PITHarness
from mining_quant.cycle.cycle_classifier import CycleClassifier
from mining_quant.factors.composite_score import CompositeScoreEngine
from mining_quant.factors.momentum_factor import MomentumFactor
from mining_quant.factors.quality_factor import QualityFactor
from mining_quant.factors.value_factor import ValueFactor


# ── Data types ────────────────────────────────────────────────────────────────

class ICStats(NamedTuple):
    """Per-factor IC statistics over the evaluated window.

    Parameters
    ----------
    mean_ic : float
    ic_vol : float
    ic_ir : float
        mean_ic / ic_vol.
    t_stat : float
        Newey-West t-stat when h > step, else plain.
    hit_rate : float
        Fraction of dates with IC > 0.
    n_periods : int
        Number of valid IC observations.
    covered_start : pd.Timestamp or None
        First date with sufficient data coverage (Quality only).
    covered_end : pd.Timestamp or None
        Last date with sufficient data coverage (Quality only).
    """

    mean_ic: float
    ic_vol: float
    ic_ir: float
    t_stat: float
    hit_rate: float
    n_periods: int
    covered_start: "pd.Timestamp | None"
    covered_end: "pd.Timestamp | None"


class FactorEvalResult(NamedTuple):
    """Full B3 output.

    Parameters
    ----------
    ic_by_factor : dict
        ``{factor_name: ICStats}``.
    regime_ic : pd.DataFrame
        Mean IC per (factor, phase).  Columns: factor, phase, mean_ic,
        n_periods.
    breadth_cluster : float
        Conservative breadth from commodity clusters.
    breadth_eff : float
        Correlation-adjusted participation-ratio breadth.
    rebalances_per_year : float
    implied_ir_cluster : dict
        ``{factor: IR_ceiling}`` using BR_cluster.
    implied_ir_eff : dict
        ``{factor: IR_ceiling}`` using BR_eff.
    quality_covered_start : pd.Timestamp or None
    quality_covered_end : pd.Timestamp or None
    """

    ic_by_factor: dict
    regime_ic: pd.DataFrame
    breadth_cluster: float
    breadth_eff: float
    rebalances_per_year: float
    implied_ir_cluster: dict
    implied_ir_eff: dict
    quality_covered_start: "pd.Timestamp | None"
    quality_covered_end: "pd.Timestamp | None"


# ── Internal helpers ──────────────────────────────────────────────────────────

def _build_data_dict(
    harness: PITHarness,
    as_of: pd.Timestamp,
    universe: list[str],
    commodity_map: dict[str, str],
) -> dict:
    """Build the data dict expected by factor .score() methods.

    Mirrors RebalanceEngine._load_data.  Reads from PITHarness so all
    data is filtered to ≤ as_of.

    Parameters
    ----------
    harness : PITHarness
    as_of : pd.Timestamp
    universe : list of str
    commodity_map : dict

    Returns
    -------
    dict of str → pd.DataFrame
    """
    data: dict = {}

    always_keys = [
        "prices", "commodity_prices", "macro", "mid_cycle_prices",
    ]
    fundamental_keys = [
        "fundamentals", "fmp_fundamentals",
        "mining_metrics", "etf_holdings", "lme_inventories",
    ]

    for key in always_keys + fundamental_keys:
        try:
            data[key] = harness.read(key, as_of_date=as_of)
        except FileNotFoundError:
            pass

    # Build wide price matrix for risk-parity (same as in engine._load_data).
    if "prices" in data and not data["prices"].empty:
        prices = data["prices"]
        try:
            if isinstance(prices.index, pd.MultiIndex):
                data["prices_wide"] = prices["adj_close"].unstack(level="ticker")
            else:
                data["prices_wide"] = prices
        except (KeyError, ValueError):
            pass

    data["universe"] = [
        {"ticker": t, "primary_commodity": commodity_map.get(t, "")}
        for t in universe
    ]

    return data


def _compute_forward_returns(
    prices_wide: pd.DataFrame,
    t: pd.Timestamp,
    horizon: int,
) -> "pd.Series | None":
    """Compute forward returns over [t, t+horizon] from adjusted close.

    Parameters
    ----------
    prices_wide : pd.DataFrame
        Wide price panel; rows = dates, columns = tickers.  Must contain
        data *after* ``t`` for the forward return to be defined.
    t : pd.Timestamp
        Start date (factor scoring date).
    horizon : int
        Forward-return horizon in trading days.

    Returns
    -------
    pd.Series or None
        Forward return per ticker, or None when insufficient data.

    Notes
    -----
    Forward return = price(t + horizon) / price(t) − 1, using the last
    available price at t and the last available price at/after t+horizon.
    """
    available_dates = prices_wide.index[prices_wide.index >= t]
    if len(available_dates) <= horizon:
        return None

    date_start = available_dates[0]   # on or after t
    date_end = available_dates[horizon]  # h steps later

    p_start = prices_wide.loc[date_start]
    p_end = prices_wide.loc[date_end]

    fwd_return = p_end / p_start - 1.0
    fwd_return = fwd_return.replace([np.inf, -np.inf], np.nan)
    return fwd_return


def _newey_west_tstat(ic_series: np.ndarray, overlap: int) -> float:
    """Compute Newey-West t-statistic for a mean-IC series.

    Parameters
    ----------
    ic_series : np.ndarray
        Array of IC values (one per rebalance period).
    overlap : int
        Number of overlapping periods, L = ceil(h / step) - 1.
        Use 0 for non-overlapping (falls back to plain t-stat).

    Returns
    -------
    float

    Notes
    -----
    Newey-West variance (Bartlett kernel, lag L)::

        NW_var = γ₀ + 2 Σₗ₌₁ᴸ (1 − l/(L+1)) γₗ

    where γₗ = (1/T) Σₜ (x_t − x̄)(x_{t-l} − x̄).

    The t-stat is mean(IC) / √(NW_var / T).
    """
    T = len(ic_series)
    if T < 3:
        return float("nan")

    x = ic_series - ic_series.mean()
    gamma_0 = float(np.dot(x, x)) / T
    nw_var = gamma_0

    if overlap > 0:
        for lag in range(1, overlap + 1):
            weight = 1.0 - lag / (overlap + 1)
            gamma_l = float(np.dot(x[lag:], x[:-lag])) / T
            nw_var += 2.0 * weight * gamma_l

    nw_var = max(nw_var, 1e-12)  # prevent divide-by-zero
    se = np.sqrt(nw_var / T)
    return float(ic_series.mean() / se)


def _compute_ic_stats(
    ic_series: pd.Series,
    horizon: int,
    step_days: int,
) -> ICStats:
    """Aggregate a raw IC time series into summary statistics.

    Parameters
    ----------
    ic_series : pd.Series
        IC(t) for each rebalance date.  NaN entries are dropped.
    horizon : int
        Forward-return horizon in trading days.
    step_days : int
        Approximate days between rebalances (21 for monthly, 5 for weekly).

    Returns
    -------
    ICStats
    """
    clean = ic_series.dropna()
    if len(clean) < 3:
        return ICStats(
            mean_ic=float("nan"),
            ic_vol=float("nan"),
            ic_ir=float("nan"),
            t_stat=float("nan"),
            hit_rate=float("nan"),
            n_periods=len(clean),
            covered_start=None,
            covered_end=None,
        )

    mean_ic = float(clean.mean())
    ic_vol = float(clean.std(ddof=1))
    ic_ir = mean_ic / ic_vol if ic_vol > 1e-10 else float("nan")
    hit_rate = float((clean > 0).mean())

    # Newey-West when horizon > step (overlapping forward windows).
    overlap = max(0, int(np.ceil(horizon / step_days)) - 1)
    t_stat = _newey_west_tstat(clean.values, overlap)

    covered_start = clean.index.min() if not clean.empty else None
    covered_end = clean.index.max() if not clean.empty else None

    return ICStats(
        mean_ic=mean_ic,
        ic_vol=ic_vol,
        ic_ir=ic_ir,
        t_stat=t_stat,
        hit_rate=hit_rate,
        n_periods=len(clean),
        covered_start=covered_start,
        covered_end=covered_end,
    )


def _compute_breadth(
    prices_wide: pd.DataFrame,
    n_commodities: int,
    rebalances_per_year: float,
) -> tuple[float, float]:
    """Compute conservative and correlation-adjusted breadth estimates.

    Parameters
    ----------
    prices_wide : pd.DataFrame
        Wide price panel.
    n_commodities : int
        Number of distinct commodity groups in the universe.
    rebalances_per_year : float

    Returns
    -------
    (br_cluster, br_eff) : (float, float)
        ``br_cluster`` = n_commodities × rebalances_per_year  (lower bound).
        ``br_eff`` = participation-ratio breadth × rebalances_per_year.

    Notes
    -----
    Participation ratio (eigenvalue-based effective count)::

        BR_eff = (Σλᵢ)² / Σλᵢ²    × rebalances_per_year

    where λᵢ are eigenvalues of the return correlation matrix.  This
    measures the effective number of independent return factors.
    """
    br_cluster = n_commodities * rebalances_per_year

    # Correlation-adjusted breadth from eigenvalue participation ratio.
    try:
        returns = prices_wide.pct_change().dropna()
        if returns.shape[0] < 30 or returns.shape[1] < 2:
            return br_cluster, br_cluster

        corr = returns.corr().values
        eigenvalues = np.linalg.eigvalsh(corr)
        eigenvalues = eigenvalues[eigenvalues > 1e-10]

        if len(eigenvalues) == 0:
            return br_cluster, br_cluster

        pr = (eigenvalues.sum() ** 2) / (eigenvalues ** 2).sum()
        br_eff = pr * rebalances_per_year
    except (np.linalg.LinAlgError, ValueError):
        br_eff = br_cluster

    return float(br_cluster), float(br_eff)


def _compute_regime_conditional_ic(
    ic_by_factor: dict[str, pd.Series],
    regime_history: pd.DataFrame,
) -> pd.DataFrame:
    """Mean IC per (factor, cycle phase).

    Parameters
    ----------
    ic_by_factor : dict
        ``{factor_name: IC time series (pd.Series, date-indexed)}``.
    regime_history : pd.DataFrame
        Output of ``CycleClassifier.classify_history``; must have a
        ``phase`` column and a DatetimeIndex.

    Returns
    -------
    pd.DataFrame
        Columns: factor, phase, mean_ic, n_periods.
    """
    rows = []
    phases = regime_history["phase"].unique() if not regime_history.empty else []

    for factor_name, ic_series in ic_by_factor.items():
        if ic_series.empty or regime_history.empty:
            continue

        # Align IC dates to nearest regime date (forward-fill regime to IC dates).
        regime_at_ic_dates = (
            regime_history["phase"]
            .reindex(ic_series.index, method="ffill")
            .dropna()
        )

        for phase in sorted(phases):
            phase_ic = ic_series[
                ic_series.index.isin(regime_at_ic_dates.index[regime_at_ic_dates == phase])
            ].dropna()
            rows.append({
                "factor": factor_name,
                "phase": phase,
                "mean_ic": float(phase_ic.mean()) if len(phase_ic) > 0 else float("nan"),
                "n_periods": len(phase_ic),
            })

    return pd.DataFrame(rows)


# ── Public entry point ────────────────────────────────────────────────────────

def compute_factor_ic_series(
    factor,
    date_grid: pd.DatetimeIndex,
    harness: PITHarness,
    universe: list[str],
    commodity_map: dict[str, str],
    prices_wide: pd.DataFrame,
    horizon: int,
) -> pd.Series:
    """Compute IC(t) time series for a single factor.

    For each grid date t:
      1. Score the cross-section at t using PIT data.
      2. Compute forward return per name over [t, t+h].
      3. IC(t) = Spearman rank correlation between scores and forward
         returns, computed only over names with both non-NaN values.

    Parameters
    ----------
    factor : BaseFactor
        Instantiated factor object (QualityFactor, ValueFactor, etc.).
    date_grid : pd.DatetimeIndex
    harness : PITHarness
    universe : list of str
    commodity_map : dict
    prices_wide : pd.DataFrame
        Wide price panel (all dates including post-backtest).  Forward
        returns are read from this panel; they are always in-sample for
        IC computation purposes.
    horizon : int
        Forward-return horizon in trading days.

    Returns
    -------
    pd.Series
        IC(t) indexed by rebalance date.  NaN when insufficient overlap.
    """
    ic_values: dict[pd.Timestamp, float] = {}

    for t in date_grid:
        # Step 1: score the cross-section with PIT data.
        data = _build_data_dict(harness, t, universe, commodity_map)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                scores = factor.score(data, t)
            except Exception:
                continue

        if scores.isna().all():
            continue

        # Step 2: forward returns.
        fwd = _compute_forward_returns(prices_wide, t, horizon)
        if fwd is None:
            continue

        # Step 3: IC = Spearman correlation over common non-NaN names.
        common = scores.index.intersection(fwd.index)
        s = scores.reindex(common).dropna()
        r = fwd.reindex(s.index).dropna()
        s = s.reindex(r.index)  # align

        if len(s) < 5:  # require at least 5 names
            continue

        ic, _ = spearmanr(s.values, r.values)
        ic_values[t] = float(ic) if np.isfinite(ic) else float("nan")

    return pd.Series(ic_values, name=type(factor).__name__)


def run_factor_evaluation(
    config: BacktestConfig,
    harness: PITHarness,
    universe: list[str],
    commodity_map: dict[str, str],
    n_commodities: int | None = None,
    quality_min_coverage_dates: int = 4,
    params_file=None,
) -> FactorEvalResult:
    """Run the full B3 factor IC and breadth analysis.

    Computes IC series, IC statistics, regime-conditional IC, breadth
    estimates, and the fundamental-law IR ceiling for each factor.

    Parameters
    ----------
    config : BacktestConfig
    harness : PITHarness
    universe : list of str
    commodity_map : dict
        Ticker → primary commodity label.
    n_commodities : int or None
        Number of distinct commodity groups.  Inferred from commodity_map
        when None.
    quality_min_coverage_dates : int
        Minimum number of periods with sufficient Quality coverage to
        report Quality IC at all.
    params_file : Path or None
        Optional CycleClassifier params YAML.

    Returns
    -------
    FactorEvalResult

    Notes
    -----
    **Quality-coverage caveat (mandatory).**  Quality IC is computed and
    reported *only* over dates where the QualityFactor has sufficient
    coverage (``factor.last_coverage_ok == True``).  Value and Momentum
    IC cover the full backtest window.  The sub-periods are never merged
    or averaged.  The returned ``quality_covered_start`` and
    ``quality_covered_end`` mark this window explicitly.
    """
    from mining_quant.backtest.config import make_date_grid

    # Infer n_commodities from commodity_map if not provided.
    if n_commodities is None:
        n_commodities = len(set(commodity_map.values())) or 1

    # Build date grid without price_index first; then intersect when prices available.
    grid = make_date_grid(config)

    # Load full price panel for forward return computation.
    # We read prices *without* an as_of cutoff — forward returns need future prices.
    try:
        raw_prices = harness._store.read("prices")
        if isinstance(raw_prices.index, pd.MultiIndex):
            prices_wide = raw_prices["adj_close"].unstack(level="ticker")
        else:
            prices_wide = raw_prices
    except FileNotFoundError:
        prices_wide = pd.DataFrame()

    if not prices_wide.empty:
        grid = make_date_grid(config, price_index=prices_wide.index)

    step_days = 5 if config.rebalance == "weekly" else 21

    # ── Instantiate factors ───────────────────────────────────────────────────
    quality_factor = QualityFactor(universe=universe)
    value_factor = ValueFactor(universe=universe)
    momentum_factor = MomentumFactor(universe=universe)
    composite_engine = CompositeScoreEngine(
        quality_factor=quality_factor,
        value_factor=value_factor,
        momentum_factor=momentum_factor,
    )

    # ── Compute IC series per factor ──────────────────────────────────────────
    # For composite we need the cycle phase at each date.
    cycle_clf = CycleClassifier(params_file=params_file)

    # Compute IC for Value and Momentum over full window.
    ic_value = compute_factor_ic_series(
        value_factor, grid, harness, universe, commodity_map,
        prices_wide, config.forward_horizon_days,
    )
    ic_momentum = compute_factor_ic_series(
        momentum_factor, grid, harness, universe, commodity_map,
        prices_wide, config.forward_horizon_days,
    )

    # Quality IC: track coverage and restrict to covered sub-period.
    ic_quality_raw: dict[pd.Timestamp, float] = {}
    quality_covered_dates: list[pd.Timestamp] = []

    for t in grid:
        data = _build_data_dict(harness, t, universe, commodity_map)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                scores = quality_factor.score(data, t)
            except Exception:
                continue

        if not quality_factor.last_coverage_ok or scores.isna().all():
            continue

        quality_covered_dates.append(t)
        fwd = _compute_forward_returns(prices_wide, t, config.forward_horizon_days)
        if fwd is None:
            continue

        common = scores.index.intersection(fwd.index)
        s = scores.reindex(common).dropna()
        r = fwd.reindex(s.index).dropna()
        s = s.reindex(r.index)
        if len(s) < 5:
            continue

        ic, _ = spearmanr(s.values, r.values)
        ic_quality_raw[t] = float(ic) if np.isfinite(ic) else float("nan")

    ic_quality = pd.Series(ic_quality_raw, name="QualityFactor")
    quality_covered_start = (
        quality_covered_dates[0] if quality_covered_dates else None
    )
    quality_covered_end = (
        quality_covered_dates[-1] if quality_covered_dates else None
    )

    # Composite IC: use cycle phase at each date.
    ic_composite_raw: dict[pd.Timestamp, float] = {}
    for t in grid:
        data = _build_data_dict(harness, t, universe, commodity_map)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                cp_df = harness.read("commodity_prices", as_of_date=t)
                mc_df = harness.read("mid_cycle_prices", as_of_date=t)
                if not cp_df.empty and not mc_df.empty:
                    regime = cycle_clf.classify(cp_df, mc_df, as_of=t)
                    cycle_phase = regime.phase if regime is not None else "mid_upcycle"
                else:
                    cycle_phase = "mid_upcycle"

                composite_df = composite_engine.compute(data, cycle_phase, t)
                composite_scores = composite_df["composite"]
            except Exception:
                continue

        if composite_scores.isna().all():
            continue

        fwd = _compute_forward_returns(prices_wide, t, config.forward_horizon_days)
        if fwd is None:
            continue

        common = composite_scores.index.intersection(fwd.index)
        s = composite_scores.reindex(common).dropna()
        r = fwd.reindex(s.index).dropna()
        s = s.reindex(r.index)
        if len(s) < 5:
            continue

        ic, _ = spearmanr(s.values, r.values)
        ic_composite_raw[t] = float(ic) if np.isfinite(ic) else float("nan")

    ic_composite = pd.Series(ic_composite_raw, name="Composite")

    # ── Compute IC stats ──────────────────────────────────────────────────────
    ic_series_map: dict[str, pd.Series] = {
        "Quality": ic_quality,
        "Value": ic_value,
        "Momentum": ic_momentum,
        "Composite": ic_composite,
    }

    ic_by_factor: dict[str, ICStats] = {}
    for factor_name, ic_s in ic_series_map.items():
        stats = _compute_ic_stats(ic_s, config.forward_horizon_days, step_days)
        # Override covered_start/end for Quality only.
        if factor_name == "Quality":
            stats = stats._replace(
                covered_start=quality_covered_start,
                covered_end=quality_covered_end,
            )
        ic_by_factor[factor_name] = stats

    # ── Regime-conditional IC ─────────────────────────────────────────────────
    regime_history = pd.DataFrame()
    if not prices_wide.empty:
        try:
            cp_full = harness._store.read("commodity_prices")
            mc_full = harness._store.read("mid_cycle_prices")
            regime_history = cycle_clf.classify_history(cp_full, mc_full)
        except (FileNotFoundError, Exception):
            pass

    regime_ic = _compute_regime_conditional_ic(
        ic_series_map, regime_history
    )

    # ── Breadth ───────────────────────────────────────────────────────────────
    br_cluster, br_eff = _compute_breadth(
        prices_wide, n_commodities, config.rebalances_per_year
    )

    # ── Fundamental law IR ceilings ───────────────────────────────────────────
    implied_ir_cluster: dict[str, float] = {}
    implied_ir_eff: dict[str, float] = {}
    for factor_name, stats in ic_by_factor.items():
        if np.isfinite(stats.mean_ic):
            implied_ir_cluster[factor_name] = abs(stats.mean_ic) * np.sqrt(br_cluster)
            implied_ir_eff[factor_name] = abs(stats.mean_ic) * np.sqrt(br_eff)
        else:
            implied_ir_cluster[factor_name] = float("nan")
            implied_ir_eff[factor_name] = float("nan")

    return FactorEvalResult(
        ic_by_factor=ic_by_factor,
        regime_ic=regime_ic,
        breadth_cluster=br_cluster,
        breadth_eff=br_eff,
        rebalances_per_year=config.rebalances_per_year,
        implied_ir_cluster=implied_ir_cluster,
        implied_ir_eff=implied_ir_eff,
        quality_covered_start=quality_covered_start,
        quality_covered_end=quality_covered_end,
    )


def print_ic_summary(result: FactorEvalResult) -> None:
    """Print the one-screen B3 summary to stdout.

    Emits:
    - Per-factor: mean IC, IC-IR, t-stat, hit rate, n_periods.
    - Regime-conditional IC (if available).
    - Both breadth estimates.
    - Implied IR ceiling vs 0.3-0.6 target.
    - Quality-coverage note.
    - Plain-language verdict.
    """
    target_ir_low, target_ir_high = 0.3, 0.6

    print("=" * 70)
    print("B3 — FACTOR IC / BREADTH / FUNDAMENTAL LAW ANALYSIS")
    print("=" * 70)

    # Per-factor table.
    print("\n[Factor IC Statistics]")
    header = f"{'Factor':<12} {'MeanIC':>8} {'IC-IR':>7} {'t-stat':>8} {'HitRate':>8} {'N':>5}"
    print(header)
    print("-" * len(header))

    for factor_name, s in result.ic_by_factor.items():
        cov_note = ""
        if factor_name == "Quality":
            cov_note = " *"
        print(
            f"{factor_name + cov_note:<12} "
            f"{s.mean_ic:>8.3f} "
            f"{s.ic_ir:>7.3f} "
            f"{s.t_stat:>8.2f} "
            f"{s.hit_rate:>8.1%} "
            f"{s.n_periods:>5d}"
        )

    if result.quality_covered_start is not None:
        print(
            f"\n  * Quality IC covers only {result.quality_covered_start.date()} "
            f"→ {result.quality_covered_end.date()} "
            "(AISC/reserve data availability)."
        )
    else:
        print("\n  * Quality IC: INSUFFICIENT COVERAGE — cannot evaluate.")

    # Regime-conditional IC.
    if not result.regime_ic.empty:
        print("\n[Regime-Conditional IC]")
        print(result.regime_ic.to_string(index=False))

    # Breadth.
    print(f"\n[Breadth Estimates]")
    print(f"  Commodity-cluster proxy:      BR_cluster = {result.breadth_cluster:.1f}")
    print(f"  Correlation-adjusted (λ PR):  BR_eff     = {result.breadth_eff:.1f}")
    print(f"  Rebalances per year:          {result.rebalances_per_year:.0f}")

    # Fundamental law ceiling.
    print("\n[Implied IR Ceiling  IR ≈ IC · √BR]")
    composite_stats = result.ic_by_factor.get("Composite")
    for factor_name in result.ic_by_factor:
        ir_cl = result.implied_ir_cluster[factor_name]
        ir_ef = result.implied_ir_eff[factor_name]
        print(
            f"  {factor_name:<12}  "
            f"cluster={ir_cl:.3f}   eff={ir_ef:.3f}   "
            f"target=[{target_ir_low}, {target_ir_high}]"
        )

    # Verdict.
    print("\n[Verdict]")
    if composite_stats and np.isfinite(composite_stats.t_stat):
        composite_ir = result.implied_ir_eff.get("Composite", float("nan"))
        if abs(composite_stats.t_stat) < 1.65:
            print(
                "  INCONCLUSIVE: Composite IC is statistically indistinguishable "
                "from zero (|t| < 1.65).  The strategy has no demonstrated edge "
                "on this window.  Recommend stopping before B4-B8."
            )
        elif composite_ir < target_ir_low:
            print(
                f"  BELOW TARGET: Implied IR ceiling ({composite_ir:.2f}) is below "
                f"the manual target range ({target_ir_low}-{target_ir_high}).  "
                "Consider pivoting the composite weighting before replay."
            )
        else:
            print(
                f"  CLEARS GATE: Composite IC is statistically significant "
                f"(|t| = {abs(composite_stats.t_stat):.1f}) and the implied IR "
                f"ceiling ({composite_ir:.2f}) is within the target range.  "
                "Proceed to B4."
            )
    else:
        print("  INSUFFICIENT DATA: Cannot evaluate IC gate.")

    print("=" * 70)
