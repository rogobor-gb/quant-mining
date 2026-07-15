"""
Commodity cycle sub-signal computations (Layer 2).

Each function computes one of the five Cycle Score sub-signals on a
normalised 0–10 scale. A higher score is uniformly bullish (upcycle).

Sub-signals
-----------
1. Price momentum — cross-commodity 12-1M momentum
2. Inventory      — LME/SHFE stock levels (low = bullish)
3. PMI            — Manufacturing PMI distance from 50
4. Curve shape    — Backwardation (low back/front ratio = bullish)
5. Credit         — Credit spread tightening = bullish
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mining_quant.utils.zscore import time_series_zscore


def _clip_to_0_10(series: pd.Series) -> pd.Series:
    """Clip a series to [0, 10].

    Parameters
    ----------
    series : pd.Series

    Returns
    -------
    pd.Series
    """
    return series.clip(lower=0.0, upper=10.0)


def compute_price_momentum_signal(
    commodity_prices: pd.DataFrame,
    lookback_months: int = 12,
    skip_months: int = 1,
    weights: dict[str, float] | None = None,
) -> pd.Series:
    """Cross-commodity price momentum signal (0–10 scale).

    Parameters
    ----------
    commodity_prices : pd.DataFrame
        Daily commodity prices. Date-indexed; one column per commodity.
    lookback_months : int
        Long lookback in months (e.g. 12 for 12-1 month momentum).
    skip_months : int
        Skip this many recent months (to avoid short-term reversal
        contamination). Default 1.
    weights : dict or None
        Commodity weights for the cross-commodity average.
        If None, equal weighting is used.

    Returns
    -------
    pd.Series
        Daily signal on 0–10 scale. NaN for periods with insufficient history.

    Notes
    -----
    The 12-1 month momentum is::

        momentum_t = Price_{t - skip} / Price_{t - lookback} - 1

    This is mapped to 0–10 via rolling z-score then rescaled.
    """
    trading_days_per_month = 21
    long_window = lookback_months * trading_days_per_month
    skip_window = skip_months * trading_days_per_month

    commodities = list(commodity_prices.columns)
    if weights is None:
        w = {c: 1.0 / len(commodities) for c in commodities}
    else:
        w = weights

    per_commodity: list[pd.Series] = []
    for commodity in commodities:
        prices = commodity_prices[commodity]
        # Skip-adjusted return: compare price skip_window ago to long_window ago.
        past_price = prices.shift(long_window)
        skip_price = prices.shift(skip_window)
        momentum = skip_price / past_price - 1.0
        per_commodity.append(momentum * w.get(commodity, 0.0))

    composite = pd.concat(per_commodity, axis=1).sum(axis=1)
    composite = composite.replace(0.0, np.nan)

    # Rescale to 0–10 via rolling z-score → logistic-like mapping.
    z = time_series_zscore(composite, window=252, min_periods=63)
    signal = 5.0 + z  # Centre at 5; z ≈ [-5, 5] → signal ≈ [0, 10]
    return _clip_to_0_10(signal).rename("price_momentum_signal")


def compute_inventory_signal(
    lme_inventories: pd.DataFrame,
    commodity_prices: pd.DataFrame,
    zscore_window: int = 260,
) -> pd.Series:
    """LME/SHFE inventory signal (0–10 scale). Low inventories = bullish.

    Parameters
    ----------
    lme_inventories : pd.DataFrame
        Long-format inventory data with columns: date, commodity,
        inventory_tonnes. Or a wide DataFrame with date index.
    commodity_prices : pd.DataFrame
        Daily commodity prices (same date range).
    zscore_window : int
        Rolling z-score window in trading days.

    Returns
    -------
    pd.Series
        Daily signal on 0–10 scale.

    Notes
    -----
    The inventory signal is the INVERTED rolling z-score of inventory
    levels: low inventory → high z-score of inverse inventory → high
    signal → bullish.
    """
    if "commodity" in lme_inventories.columns and "inventory_tonnes" in lme_inventories.columns:
        # Long format: pivot to wide.
        inventory_wide = lme_inventories.pivot_table(
            index="date", columns="commodity", values="inventory_tonnes", aggfunc="sum"
        )
    else:
        inventory_wide = lme_inventories.copy()

    inventory_wide.index = pd.to_datetime(inventory_wide.index)
    inventory_wide = inventory_wide.sort_index()

    # Use simple total inventory (equally weighted across available commodities).
    total_inventory = inventory_wide.sum(axis=1, min_count=1)

    # Invert: high inventory → low signal.
    inv_z = time_series_zscore(total_inventory, window=zscore_window, min_periods=52)
    signal = 5.0 - inv_z  # Inverted: low inventory → high signal
    return _clip_to_0_10(signal).rename("inventory_signal")


def compute_pmi_signal(
    pmi_series: pd.Series,
    threshold: float = 50.0,
    smoothing_periods: int = 3,
) -> pd.Series:
    """Manufacturing PMI signal (0–10 scale).

    Parameters
    ----------
    pmi_series : pd.Series
        Monthly PMI levels (e.g. China NBS Manufacturing PMI).
    threshold : float
        Expansion/contraction boundary. Default 50.
    smoothing_periods : int
        EMA smoothing periods (months) to reduce noise. Default 3.

    Returns
    -------
    pd.Series
        Signal on 0–10 scale. PMI > 50 → signal > 5 (bullish).

    Notes
    -----
    Signal formula::

        raw = PMI - threshold    (positive = expansion)
        smoothed = EMA(raw, span=smoothing_periods)
        signal = 5.0 + smoothed / scale_factor

    scale_factor = 5 means a 5-point PMI deviation maps to ±5 signal.
    """
    raw = pmi_series - threshold
    smoothed = raw.ewm(span=smoothing_periods, min_periods=1).mean()
    scale_factor = 5.0
    signal = 5.0 + smoothed / scale_factor
    return _clip_to_0_10(signal).rename("pmi_signal")


def compute_curve_shape_signal(
    futures_curves: pd.DataFrame,
    front_col: str = "front",
    back_col: str = "back",
) -> pd.Series:
    """Futures curve shape signal (0–10 scale). Backwardation = bullish.

    Parameters
    ----------
    futures_curves : pd.DataFrame
        DataFrame with date index; must contain ``front_col`` and
        ``back_col`` price series.
    front_col : str
        Column name for front-month contract price.
    back_col : str
        Column name for 6-month deferred contract price.

    Returns
    -------
    pd.Series
        Signal on 0–10 scale. Backwardation → high score.

    Notes
    -----
    Slope = (back - front) / front

    Negative slope (back < front) → backwardation → HIGH signal.
    Positive slope (back > front) → contango → LOW signal.

    signal = 5.0 - rolling_zscore(slope) × 2
    """
    slope = (futures_curves[back_col] - futures_curves[front_col]) / futures_curves[front_col]
    z = time_series_zscore(slope, window=260, min_periods=63)
    signal = 5.0 - z * 2.0  # Invert: negative slope → high signal
    return _clip_to_0_10(signal).rename("curve_shape_signal")


def compute_credit_conditions_signal(
    hy_spread: pd.Series,
    ig_spread: pd.Series,
    zscore_window: int = 260,
) -> pd.Series:
    """Credit spread signal (0–10 scale). Tightening = bullish.

    Parameters
    ----------
    hy_spread : pd.Series
        ICE BofA US High Yield option-adjusted spread (basis points).
    ig_spread : pd.Series
        ICE BofA US Investment Grade option-adjusted spread (basis points).
    zscore_window : int
        Rolling z-score window in trading days.

    Returns
    -------
    pd.Series
        Signal on 0–10 scale. Tightening spreads → high score.

    Notes
    -----
    A simple composite spread = 0.6 × HY + 0.4 × IG (HY has higher
    informational content for risk appetite in the mining sector).

    The signal is the INVERTED z-score: widening spreads → lower signal.
    """
    composite_spread = 0.6 * hy_spread + 0.4 * ig_spread
    z = time_series_zscore(composite_spread, window=zscore_window, min_periods=63)
    signal = 5.0 - z  # Invert: tightening (lower spread) → high signal
    return _clip_to_0_10(signal).rename("credit_conditions_signal")
