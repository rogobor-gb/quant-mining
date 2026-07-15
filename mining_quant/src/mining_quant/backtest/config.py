"""
B1 — Backtest configuration and date-grid generator.

Single source of truth for the test window, rebalance cadence, and cost
assumptions.  Every downstream module receives a BacktestConfig and must
not hard-code any of these values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd
from pandas.tseries.offsets import BMonthEnd, Week


@dataclass(frozen=True)
class BacktestConfig:
    """Configuration for a walk-forward backtest run.

    Parameters
    ----------
    start : pd.Timestamp
        First date of the backtest window (inclusive).
    end : pd.Timestamp
        Last date of the backtest window (inclusive).
    rebalance : {"monthly", "weekly"}
        Core cadence.  "monthly" drives run_monthly_rebalance; "weekly"
        additionally inserts tactical run_daily_rebalance calls between
        month-ends.
    forward_horizon_days : int
        Forward-return horizon used for IC computation (default 21 ≈ 1
        calendar month of trading days).
    initial_train_end : pd.Timestamp
        End of the initial training window for walk-forward parameter
        fitting (e.g. 2019-12-31).  No data before this date may appear
        in an out-of-sample evaluation.  Defaults to start + 3 years.
    oos_step_months : int
        Walk-forward roll step in months.  Default 3 (quarterly re-fit).
    portfolio_nav : float
        Notional NAV in USD for transaction-cost scaling.  Default
        1_000_000.
    benchmark : {"shadow", "equal_weight"}
        Benchmark for IR / attribution.  "shadow" uses the ETF-holdings
        blend when history exists; falls back to "equal_weight" otherwise.
    risk_free_rate : float
        Annual risk-free rate as a decimal for Sharpe computation.
        Default 0.05.

    Notes
    -----
    The dataclass is frozen so it can safely be passed between modules
    without accidental mutation.
    """

    start: pd.Timestamp
    end: pd.Timestamp
    rebalance: Literal["monthly", "weekly"] = "monthly"
    forward_horizon_days: int = 21
    initial_train_end: pd.Timestamp | None = None
    oos_step_months: int = 3
    portfolio_nav: float = 1_000_000.0
    benchmark: Literal["shadow", "equal_weight"] = "shadow"
    risk_free_rate: float = 0.05

    def __post_init__(self) -> None:
        # Default initial_train_end to start + 3 years when not provided.
        if self.initial_train_end is None:
            object.__setattr__(
                self,
                "initial_train_end",
                self.start + pd.DateOffset(years=3),
            )

    @property
    def rebalances_per_year(self) -> float:
        """Approximate rebalances per calendar year for the chosen cadence."""
        return 52.0 if self.rebalance == "weekly" else 12.0


def make_date_grid(
    config: BacktestConfig,
    price_index: pd.DatetimeIndex | None = None,
) -> pd.DatetimeIndex:
    """Build the rebalance date grid for a backtest run.

    For ``"monthly"`` cadence the grid contains the last business day of
    each calendar month within ``[config.start, config.end]``.  For
    ``"weekly"`` cadence the monthly dates are supplemented with every
    Friday within the window.  If ``price_index`` is supplied each
    candidate date is snapped backward to the nearest available price
    date, and dates with no price data are dropped.

    Parameters
    ----------
    config : BacktestConfig
        Backtest configuration.
    price_index : pd.DatetimeIndex or None
        Full set of available trading dates (e.g. from the prices
        DataFrame).  When provided the grid is constrained to dates that
        actually have price data.

    Returns
    -------
    pd.DatetimeIndex
        Sorted, deduplicated rebalance dates.  Every date is a business
        day within ``[config.start, config.end]`` and, when
        ``price_index`` is given, within the price index.

    Notes
    -----
    Snapping logic: for each candidate business month-end (or Friday)
    the last available price date on or before that date is used.  This
    avoids silently dropping month-ends that fall on exchange holidays.
    """
    # Monthly business month-ends using the pandas BMonthEnd offset.
    monthly_candidates = pd.date_range(
        config.start, config.end, freq=BMonthEnd()
    )
    monthly_candidates = monthly_candidates[
        (monthly_candidates >= config.start) & (monthly_candidates <= config.end)
    ]

    if config.rebalance == "weekly":
        friday_candidates = pd.date_range(
            config.start, config.end, freq=Week(weekday=4)
        )
        friday_candidates = friday_candidates[
            (friday_candidates >= config.start)
            & (friday_candidates <= config.end)
        ]
        candidates = monthly_candidates.union(friday_candidates).sort_values()
    else:
        candidates = monthly_candidates

    if price_index is None:
        return candidates.sort_values()

    # Snap each candidate to the nearest prior available price date.
    price_index_sorted = price_index.sort_values()
    snapped: list[pd.Timestamp] = []
    for d in candidates:
        available = price_index_sorted[price_index_sorted <= d]
        if len(available) > 0:
            snapped.append(available[-1])

    if not snapped:
        return pd.DatetimeIndex([])

    return pd.DatetimeIndex(sorted(set(snapped)))
