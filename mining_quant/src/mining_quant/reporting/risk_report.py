"""
Risk reporting functions (Layer 6).

Provides portfolio VaR, commodity concentration, and factor exposure reports.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_portfolio_var(
    weights: pd.Series,
    returns: pd.DataFrame,
    confidence: float = 0.95,
    method: str = "historical",
    window: int = 252,
) -> float:
    """Compute 1-day portfolio Value at Risk.

    Parameters
    ----------
    weights : pd.Series
        Portfolio weights indexed by ticker.
    returns : pd.DataFrame
        Daily returns. Rows = dates, columns = tickers.
    confidence : float
        Confidence level. Default 0.95.
    method : str
        ``'historical'`` or ``'parametric'``.
    window : int
        Rolling window for historical VaR.

    Returns
    -------
    float
        1-day portfolio VaR as a positive decimal loss
        (e.g. 0.03 = 3 % portfolio loss at 95 % confidence).
    """
    common = weights.index.intersection(returns.columns)
    w = weights.reindex(common).values
    r = returns[common].tail(window).values

    port_returns = r @ w

    if method == "historical":
        var = float(-np.percentile(port_returns, (1 - confidence) * 100))
    elif method == "parametric":
        from scipy.stats import norm
        mu = port_returns.mean()
        sigma = port_returns.std(ddof=1)
        var = float(-(mu - norm.ppf(confidence) * sigma))
    else:
        raise ValueError(f"Unknown VaR method: '{method}'.")

    return max(0.0, var)


def compute_commodity_concentration(
    weights: pd.Series,
    commodity_map: dict[str, str],
) -> pd.Series:
    """Aggregate portfolio weights by primary commodity.

    Parameters
    ----------
    weights : pd.Series
        Portfolio weights indexed by ticker.
    commodity_map : dict
        Ticker → primary commodity.

    Returns
    -------
    pd.Series
        Commodity weights, sorted descending.
    """
    commodity_weights: dict[str, float] = {}
    for ticker, w in weights.items():
        commodity = commodity_map.get(str(ticker), "other")
        commodity_weights[commodity] = commodity_weights.get(commodity, 0.0) + float(w)
    return pd.Series(commodity_weights).sort_values(ascending=False)


def compute_factor_exposures(
    weights: pd.Series,
    factor_scores: pd.DataFrame,
) -> pd.Series:
    """Compute weighted average factor scores for the portfolio.

    Parameters
    ----------
    weights : pd.Series
        Portfolio weights indexed by ticker.
    factor_scores : pd.DataFrame
        Factor scores with ticker index and columns (quality, value, momentum).

    Returns
    -------
    pd.Series
        Weighted average factor exposure per factor.
    """
    common = weights.index.intersection(factor_scores.index)
    w = weights.reindex(common)
    w_norm = w / w.sum() if w.sum() > 0 else w
    scores = factor_scores.reindex(common)
    exposures = scores.mul(w_norm, axis=0).sum()
    return exposures.rename("portfolio_factor_exposure")


def compute_tracking_error(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    annualise: bool = True,
) -> float:
    """Compute annualised tracking error vs. benchmark.

    Parameters
    ----------
    portfolio_returns : pd.Series
    benchmark_returns : pd.Series
    annualise : bool

    Returns
    -------
    float
    """
    active = portfolio_returns - benchmark_returns
    te = active.std(ddof=1)
    if annualise:
        te *= np.sqrt(252)
    return float(te)
