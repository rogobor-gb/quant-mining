"""
Reusable validation functions for DataFrames, Series, and weights.

All functions raise ValueError with descriptive messages on failure.
They return the validated object unchanged on success, enabling
call-chaining patterns.
"""

from __future__ import annotations

from typing import Sequence

import pandas as pd


def validate_weight_sum(
    weights: pd.Series,
    expected_sum: float = 1.0,
    tolerance: float = 1e-6,
    label: str = "weights",
) -> pd.Series:
    """Raise if weights do not sum to ``expected_sum`` within tolerance.

    Parameters
    ----------
    weights : pd.Series
        Portfolio or sleeve weights.
    expected_sum : float
        Target sum (1.0 for fully-invested, < 1.0 for cash-buffered).
    tolerance : float
        Acceptable deviation from ``expected_sum``.
    label : str
        Human-readable name used in error messages.

    Returns
    -------
    pd.Series
        Unchanged input on success.

    Raises
    ------
    ValueError
        If ``|sum(weights) - expected_sum| > tolerance``.
    """
    actual = weights.sum()
    if abs(actual - expected_sum) > tolerance:
        raise ValueError(
            f"{label} sum {actual:.8f} deviates from expected "
            f"{expected_sum} by more than tolerance {tolerance}."
        )
    return weights


def validate_no_future_data(
    df: pd.DataFrame,
    as_of_date: pd.Timestamp,
    date_col: str | None = None,
    label: str = "DataFrame",
) -> pd.DataFrame:
    """Raise if any row has a date strictly after ``as_of_date``.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to check.
    as_of_date : pd.Timestamp
        The reference date; no data beyond this should exist.
    date_col : str or None
        Column name containing dates. If None, the index is used.
    label : str
        Name used in error messages.

    Returns
    -------
    pd.DataFrame
        Unchanged input on success.

    Raises
    ------
    ValueError
        If any date exceeds ``as_of_date``.
    """
    if date_col is not None:
        dates = pd.to_datetime(df[date_col])
    else:
        dates = pd.to_datetime(df.index)

    future_mask = dates > as_of_date
    if future_mask.any():
        n = future_mask.sum()
        raise ValueError(
            f"{label} contains {n} row(s) with dates after as_of_date "
            f"{as_of_date.date()}. Possible look-ahead bias."
        )
    return df


def validate_ticker_in_universe(
    tickers: Sequence[str],
    universe: Sequence[str],
    label: str = "tickers",
) -> list[str]:
    """Raise if any ticker is not in the universe.

    Parameters
    ----------
    tickers : sequence of str
        Tickers to validate.
    universe : sequence of str
        Allowed tickers.
    label : str
        Name used in error messages.

    Returns
    -------
    list of str
        Validated tickers.

    Raises
    ------
    ValueError
        If any ticker is outside the universe.
    """
    universe_set = set(universe)
    unknown = [t for t in tickers if t not in universe_set]
    if unknown:
        raise ValueError(
            f"{label} contains tickers not in universe: {unknown}"
        )
    return list(tickers)


def validate_date_index_sorted(
    df: pd.DataFrame,
    label: str = "DataFrame",
) -> pd.DataFrame:
    """Raise if the DatetimeIndex is not monotonically increasing.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with a DatetimeIndex.
    label : str
        Name used in error messages.

    Returns
    -------
    pd.DataFrame
        Unchanged input on success.

    Raises
    ------
    TypeError
        If the index is not a DatetimeIndex.
    ValueError
        If the index is not monotonically increasing.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError(
            f"{label} index must be a DatetimeIndex; "
            f"got {type(df.index).__name__}."
        )
    if not df.index.is_monotonic_increasing:
        raise ValueError(
            f"{label} DatetimeIndex is not monotonically increasing."
        )
    return df


def validate_positive_values(
    series: pd.Series,
    allow_zero: bool = False,
    label: str = "series",
) -> pd.Series:
    """Raise if any non-NaN value is negative (or zero when disallowed).

    Parameters
    ----------
    series : pd.Series
        Numeric series.
    allow_zero : bool
        If True, zero values are permitted.
    label : str
        Name used in error messages.

    Returns
    -------
    pd.Series
        Unchanged input on success.

    Raises
    ------
    ValueError
        If invalid values are found.
    """
    valid = series.dropna()
    if allow_zero:
        bad = valid[valid < 0]
        bound_desc = "negative"
    else:
        bad = valid[valid <= 0]
        bound_desc = "non-positive"

    if not bad.empty:
        raise ValueError(
            f"{label} contains {len(bad)} {bound_desc} value(s): "
            f"{bad.head(5).tolist()}"
        )
    return series


def validate_columns_present(
    df: pd.DataFrame,
    required: Sequence[str],
    label: str = "DataFrame",
) -> pd.DataFrame:
    """Raise if any required column is missing from ``df``.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to check.
    required : sequence of str
        Column names that must be present.
    label : str
        Name used in error messages.

    Returns
    -------
    pd.DataFrame
        Unchanged input on success.

    Raises
    ------
    ValueError
        If any required column is absent.
    """
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"{label} is missing required columns: {missing}. "
            f"Present columns: {df.columns.tolist()}"
        )
    return df
