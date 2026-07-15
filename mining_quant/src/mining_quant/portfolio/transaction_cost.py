"""
Transaction cost estimation and rebalance buffer logic (Layer 5).

Uses a three-tier liquidity model rather than a participation-aware
square-root impact formula. Justification: the entire universe is DM
large/mid-cap (>$500M mkt cap, >$5M ADV); at sub-$100M AUM the market-
impact term contributes ≤5 bps — within spread estimation noise.

Tier definitions
----------------
Large  ($10B+ mkt cap): deep NYSE/LSE/ASX blue-chips.           10 bps r/t
Mid    ($2–10B):        mainstream mining equities.             18 bps r/t
Small  (<$2B or cross-listed on thin boards):                   28 bps r/t

Round-trip costs include: half-spread both ways + exchange fees.
These are conservative estimates; actual fills may be tighter.

The ADV capacity check is retained as an operational gate: any trade
requiring >5 days to complete at 20% participation is flagged for
manual review.
"""

from __future__ import annotations

import pandas as pd


# Default tier membership for the DM mining universe.
# Sourced from universe.yaml; overridable by callers.
_DEFAULT_LARGE: frozenset[str] = frozenset({
    "BHP.AX", "RIO.AX", "VALE", "NEM", "FCX",
    "GLEN.L", "AAL.L", "ALB", "GOLD", "AEM",
})

_DEFAULT_MID: frozenset[str] = frozenset({
    "SCCO", "WPM", "KGC", "FNV", "TECK-B.TO",
    "LUN.TO", "SQM", "PAAS", "S32.AX", "SBSW",
    "NST.AX", "ABX.TO", "FMG.AX",
})

# Everything else falls into Small by default.

TIER_COST_BPS: dict[str, float] = {
    "large": 10.0,
    "mid":   18.0,
    "small": 28.0,
}


def get_tier(
    ticker: str,
    large_tickers: frozenset[str] = _DEFAULT_LARGE,
    mid_tickers: frozenset[str] = _DEFAULT_MID,
) -> str:
    """Return the liquidity tier for a ticker.

    Parameters
    ----------
    ticker : str
    large_tickers : frozenset
        Tickers classified as large-cap.
    mid_tickers : frozenset
        Tickers classified as mid-cap.

    Returns
    -------
    str
        ``"large"``, ``"mid"``, or ``"small"``.
    """
    if ticker in large_tickers:
        return "large"
    if ticker in mid_tickers:
        return "mid"
    return "small"


def estimate_transaction_costs(
    current_weights: pd.Series,
    target_weights: pd.Series,
    portfolio_nav: float,
    large_tickers: frozenset[str] = _DEFAULT_LARGE,
    mid_tickers: frozenset[str] = _DEFAULT_MID,
    tier_cost_bps: dict[str, float] = TIER_COST_BPS,
    adv_series: pd.Series | None = None,
    adv_participation_cap: float = 0.20,
    adv_days_flag_threshold: float = 5.0,
) -> pd.DataFrame:
    """Estimate round-trip transaction costs for a rebalance.

    Parameters
    ----------
    current_weights : pd.Series
        Current portfolio weights indexed by ticker.
    target_weights : pd.Series
        Target portfolio weights indexed by ticker.
    portfolio_nav : float
        Portfolio NAV in USD.
    large_tickers : frozenset
        Override the default large-cap set.
    mid_tickers : frozenset
        Override the default mid-cap set.
    tier_cost_bps : dict
        Round-trip cost in bps per tier. Override to update estimates.
    adv_series : pd.Series or None
        20-day average daily volume in USD per ticker. When provided,
        ``adv_days_to_complete`` is computed; trades above
        ``adv_days_flag_threshold`` are flagged.
    adv_participation_cap : float
        Max fraction of ADV to trade per day. Default 20 %.
    adv_days_flag_threshold : float
        Trades taking more than this many days are flagged for review.
        Default 5 days.

    Returns
    -------
    pd.DataFrame
        Columns:
        ``trade_direction``, ``weight_delta``, ``notional_usd``,
        ``tier``, ``cost_bps``, ``estimated_cost_usd``,
        ``adv_days_to_complete``, ``adv_flag``.
        Index = ticker.
    """
    all_tickers = current_weights.index.union(target_weights.index)
    curr = current_weights.reindex(all_tickers, fill_value=0.0)
    tgt  = target_weights.reindex(all_tickers, fill_value=0.0)

    delta    = tgt - curr
    notional = delta.abs() * portfolio_nav

    direction = delta.apply(
        lambda x: "BUY" if x > 1e-8 else ("SELL" if x < -1e-8 else "FLAT")
    )

    tiers = pd.Series(
        {t: get_tier(t, large_tickers, mid_tickers) for t in all_tickers},
        name="tier",
    )
    cost_bps_series = tiers.map(tier_cost_bps).fillna(tier_cost_bps["small"])
    cost = notional * cost_bps_series / 10_000.0

    adv_days = pd.Series(float("nan"), index=all_tickers)
    adv_flag = pd.Series(False, index=all_tickers)
    if adv_series is not None:
        adv_aligned    = adv_series.reindex(all_tickers)
        daily_capacity = adv_aligned * adv_participation_cap
        adv_days = (
            notional / daily_capacity
        ).replace([float("inf"), -float("inf")], float("nan"))
        adv_flag = adv_days > adv_days_flag_threshold

    return pd.DataFrame({
        "trade_direction":     direction,
        "weight_delta":        delta,
        "notional_usd":        notional,
        "tier":                tiers,
        "cost_bps":            cost_bps_series,
        "estimated_cost_usd":  cost,
        "adv_days_to_complete": adv_days,
        "adv_flag":            adv_flag,
    })


def apply_cost_buffer(
    target_weights: pd.Series,
    current_weights: pd.Series,
    buffer_bps: float = 150.0,
) -> pd.Series:
    """Suppress trades where the weight change is too small to justify cost.

    Parameters
    ----------
    target_weights : pd.Series
        New target weights.
    current_weights : pd.Series
        Current holdings weights.
    buffer_bps : float
        Only trade if |target − current| > buffer_bps / 10000.
        Spec default for Core sleeve: 150 bp (1.5 %).

    Returns
    -------
    pd.Series
        Adjusted target weights.  Tickers within the buffer zone retain
        their current weight.
    """
    buffer = buffer_bps / 10_000.0
    all_tickers = current_weights.index.union(target_weights.index)
    curr = current_weights.reindex(all_tickers, fill_value=0.0)
    tgt  = target_weights.reindex(all_tickers, fill_value=0.0)

    within_buffer = (tgt - curr).abs() <= buffer
    adjusted = tgt.copy()
    adjusted[within_buffer] = curr[within_buffer]
    return adjusted


def total_rebalance_cost(
    cost_df: pd.DataFrame,
    portfolio_nav: float,
) -> dict[str, float]:
    """Summarise total estimated rebalance cost.

    Parameters
    ----------
    cost_df : pd.DataFrame
        Output of ``estimate_transaction_costs``.
    portfolio_nav : float
        Portfolio NAV in USD.

    Returns
    -------
    dict
        Keys: ``total_cost_usd``, ``total_cost_bps``,
        ``n_trades``, ``n_adv_flagged``.
    """
    trades = cost_df[cost_df["trade_direction"] != "FLAT"]
    total_usd = float(trades["estimated_cost_usd"].sum())
    total_bps = (total_usd / portfolio_nav) * 10_000.0 if portfolio_nav > 0 else 0.0

    return {
        "total_cost_usd":   total_usd,
        "total_cost_bps":   total_bps,
        "n_trades":         int(len(trades)),
        "n_adv_flagged":    int(cost_df["adv_flag"].sum()),
    }
