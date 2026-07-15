"""
Cross-sectional and time-series z-score utilities.

These functions are the mathematical foundation of every factor and cycle
signal. Correctness is critical: winsorisation must happen BEFORE computing
the mean and standard deviation so that outliers do not distort the entire
cross-section.
"""

import numpy as np
import pandas as pd


def cross_sectional_zscore(
    series: pd.Series,
    winsor_threshold: float = 3.0,
    min_observations: int = 5,
) -> pd.Series:
    """Winsorise then z-score a cross-sectional series.

    Parameters
    ----------
    series : pd.Series
        Raw factor values indexed by ticker. NaN values are ignored.
    winsor_threshold : float
        Cap raw values at ±``winsor_threshold`` standard deviations from the
        mean before computing final z-scores. Must be positive.
    min_observations : int
        Minimum number of non-NaN observations required. Raises ValueError
        if this threshold is not met.

    Returns
    -------
    pd.Series
        Z-scored values with the same index. NaN inputs remain NaN in the
        output.

    Raises
    ------
    ValueError
        If fewer than ``min_observations`` non-NaN values are present, or
        if ``winsor_threshold`` is not positive.

    Notes
    -----
    The algorithm is:

    1. Identify non-NaN values.
    2. Compute mean and std of the raw (non-NaN) values.
    3. Clip each value to [mean − k·std, mean + k·std] where k =
       ``winsor_threshold``.
    4. Re-compute mean and std of the *winsorised* values.
    5. Z-score using the winsorised mean and std.

    This ordering is intentional: using the pre-winsorisation statistics to
    set clip bounds, and the post-winsorisation statistics for the final
    z-score, is the standard approach in quantitative equity research.
    """
    if winsor_threshold <= 0:
        raise ValueError(
            f"winsor_threshold must be positive, got {winsor_threshold}"
        )

    valid = series.dropna()
    n_valid = len(valid)

    if n_valid < min_observations:
        raise ValueError(
            f"Need at least {min_observations} non-NaN observations; "
            f"got {n_valid}."
        )

    raw_mean = valid.mean()
    raw_std = valid.std(ddof=1)

    result = series.copy()

    if raw_std == 0.0 or np.isnan(raw_std):
        # All values identical (or a single observation after checking above).
        # Return zeros for valid entries, NaN for missing.
        result[~series.isna()] = 0.0
        return result

    # Step 1: winsorise using pre-winsorisation mean and std.
    lower = raw_mean - winsor_threshold * raw_std
    upper = raw_mean + winsor_threshold * raw_std
    result = result.clip(lower=lower, upper=upper)

    # Step 2: z-score using post-winsorisation statistics.
    w_mean = result.dropna().mean()
    w_std = result.dropna().std(ddof=1)

    if w_std == 0.0 or np.isnan(w_std):
        result[~series.isna()] = 0.0
        return result

    result = (result - w_mean) / w_std
    # Restore NaN positions that were in the original series.
    result[series.isna()] = np.nan
    return result


def time_series_zscore(
    series: pd.Series,
    window: int,
    min_periods: int | None = None,
) -> pd.Series:
    """Rolling z-score for time-series signals (e.g. cycle sub-signals).

    Parameters
    ----------
    series : pd.Series
        Time-series values with a DatetimeIndex.
    window : int
        Rolling window length in periods.
    min_periods : int or None
        Minimum periods required; defaults to ``window // 2``.

    Returns
    -------
    pd.Series
        Rolling z-score with the same index. Values before the minimum
        periods threshold are NaN.

    Notes
    -----
    Unlike ``cross_sectional_zscore``, this function does NOT winsorise,
    because time-series signals are typically already bounded (e.g. a PMI
    distance or inventory z-score). Apply domain-specific bounding before
    calling this function if needed.
    """
    if min_periods is None:
        min_periods = max(1, window // 2)

    roll = series.rolling(window=window, min_periods=min_periods)
    rolling_mean = roll.mean()
    rolling_std = roll.std(ddof=1)

    # Avoid division by zero for constant windows.
    result = (series - rolling_mean) / rolling_std.replace(0.0, np.nan)
    return result


def winsorise(
    series: pd.Series,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
) -> pd.Series:
    """Quantile-based winsorisation (alternative to std-based).

    Parameters
    ----------
    series : pd.Series
        Input series.
    lower_quantile : float
        Lower clip quantile (e.g. 0.01 = 1st percentile).
    upper_quantile : float
        Upper clip quantile (e.g. 0.99 = 99th percentile).

    Returns
    -------
    pd.Series
        Clipped series.
    """
    lower = series.quantile(lower_quantile)
    upper = series.quantile(upper_quantile)
    return series.clip(lower=lower, upper=upper)
