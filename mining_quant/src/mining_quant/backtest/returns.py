"""
B5 — Return accounting: drift-correct, net-of-cost daily returns.

Design
------
Between rebalances the held weights drift with prices.  We model this
with a simple forward-fill: target weights from the rebalance date are
held unchanged until the next rebalance.

DECIDE (default): forward-fill target weights between rebalances.  This
is the standard buy-and-hold drift assumption and matches how
PerformanceAnalytics.compute_returns() interprets a weights DataFrame
(it shift(1)s the weights, so a weight set on day t is used to compute
the return on day t+1, representing start-of-day holdings).  This
implicitly assumes no intra-period trading.

Transaction-cost netting
------------------------
At each rebalance date the engine already estimated total_cost_bps.
We deduct it from that day's gross portfolio return:

    r_net(t) = r_gross(t) − total_cost_bps(t) / 10_000

Costs hit only on rebalance days; non-rebalance days: r_net = r_gross.

Output
------
Three series: gross_daily, net_daily, and cumulative_net.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mining_quant.reporting.performance import PerformanceAnalytics


# ── Public helpers ────────────────────────────────────────────────────────────

def expand_weights_to_daily(
    weight_panel: pd.DataFrame,
    daily_index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Forward-fill rebalance-date target weights onto the daily price grid.

    Parameters
    ----------
    weight_panel : pd.DataFrame
        One row per rebalance date, columns = tickers.  Index = date.
    daily_index : pd.DatetimeIndex
        The full trading-day date range (e.g. from the prices DataFrame).

    Returns
    -------
    pd.DataFrame
        Same columns as ``weight_panel``, indexed by ``daily_index``.
        Rebalance-date weights are carried forward until the next
        rebalance.  Days before the first rebalance have zero weight.

    Notes
    -----
    This represents *start-of-day* holdings on each trading day, matching
    the shift(1) convention in PerformanceAnalytics.compute_returns.
    """
    if weight_panel.empty:
        return pd.DataFrame(index=daily_index)

    # Reindex to daily grid and forward-fill.
    weights_daily = (
        weight_panel
        .reindex(daily_index)
        .ffill()
        .fillna(0.0)
    )
    return weights_daily


def compute_net_returns(
    weight_panel: pd.DataFrame,
    prices_wide: pd.DataFrame,
    rebalance_log: pd.DataFrame,
    risk_free_rate: float = 0.05,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute gross and net-of-cost daily returns.

    Parameters
    ----------
    weight_panel : pd.DataFrame
        Rebalance-date target weights.  Index = date, columns = tickers.
    prices_wide : pd.DataFrame
        Adjusted close prices; rows = dates, columns = tickers.
    rebalance_log : pd.DataFrame
        Output of WalkForwardBacktester.run().  Must contain
        ``total_cost_bps`` column.  Index = date.
    risk_free_rate : float
        Annual RFR for Sharpe (passed to PerformanceAnalytics).

    Returns
    -------
    gross_daily : pd.Series
        Daily gross portfolio returns.
    net_daily : pd.Series
        Daily net-of-cost portfolio returns.
    cumulative_net : pd.Series
        Cumulative net return series (starts at 1.0).

    Notes
    -----
    TC netting formula::

        r_net(t) = r_gross(t) − total_cost_bps(t) / 10_000

    Applied only on rebalance dates; r_net(t) = r_gross(t) on all
    other trading days.
    """
    if weight_panel.empty or prices_wide.empty:
        empty = pd.Series(dtype=float)
        return empty, empty, pd.Series([1.0])

    analytics = PerformanceAnalytics(risk_free_rate=risk_free_rate)

    # Align tickers.
    common_tickers = weight_panel.columns.intersection(prices_wide.columns)
    if common_tickers.empty:
        empty = pd.Series(dtype=float)
        return empty, empty, pd.Series([1.0])

    # Expand weights to daily grid.
    weights_daily = expand_weights_to_daily(
        weight_panel[common_tickers],
        prices_wide.index,
    )

    # Gross daily returns via PerformanceAnalytics.compute_returns.
    # That method uses weights.shift(1) internally, so weights_daily must
    # already be on the daily grid with start-of-day semantics.
    gross_daily = analytics.compute_returns(
        weights_history=weights_daily,
        prices=prices_wide[common_tickers],
    )

    # TC netting: deduct cost_bps / 10_000 on rebalance days only.
    net_daily = gross_daily.copy()
    if not rebalance_log.empty and "total_cost_bps" in rebalance_log.columns:
        tc_series = (
            rebalance_log["total_cost_bps"]
            .dropna()
            .reindex(net_daily.index, fill_value=0.0)
        )
        net_daily -= tc_series / 10_000.0

    cumulative_net = (1.0 + net_daily).cumprod()
    cumulative_net.name = "cumulative_net"

    return gross_daily, net_daily, cumulative_net


def net_is_lte_gross_on_rebalance_days(
    gross_daily: pd.Series,
    net_daily: pd.Series,
    rebalance_dates: pd.DatetimeIndex,
) -> bool:
    """Verify TC invariant: net ≤ gross on rebalance days, equal otherwise.

    Parameters
    ----------
    gross_daily, net_daily : pd.Series
    rebalance_dates : pd.DatetimeIndex

    Returns
    -------
    bool
    """
    common = gross_daily.index.intersection(net_daily.index)
    on_rebal = [d for d in rebalance_dates if d in common]
    off_rebal = [d for d in common if d not in rebalance_dates]

    rebal_ok = all(
        net_daily.loc[d] <= gross_daily.loc[d] + 1e-12
        for d in on_rebal
    )
    off_ok = all(
        abs(net_daily.loc[d] - gross_daily.loc[d]) < 1e-12
        for d in off_rebal
    )
    return rebal_ok and off_ok
