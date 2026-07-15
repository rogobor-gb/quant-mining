"""
Standard financial ratios used by Quality and Value factor computations.

All functions are pure: they accept aligned pandas Series and return a
Series. No I/O. No side effects.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_roe(
    net_income: pd.Series,
    equity: pd.Series,
) -> pd.Series:
    """Return on Equity = Net Income / Equity.

    Parameters
    ----------
    net_income : pd.Series
        Trailing 12-month net income.
    equity : pd.Series
        Shareholders' equity (period-end).

    Returns
    -------
    pd.Series
        ROE as a decimal. Negative equity produces NaN (not meaningful).
    """
    result = net_income / equity
    result[equity <= 0] = np.nan
    return result.rename("roe")


def compute_interest_coverage(
    ebit: pd.Series,
    interest_expense: pd.Series,
) -> pd.Series:
    """Interest Coverage Ratio = EBIT / Interest Expense.

    Parameters
    ----------
    ebit : pd.Series
        Earnings Before Interest and Tax.
    interest_expense : pd.Series
        Interest expense (must be positive; sign-corrected inside).

    Returns
    -------
    pd.Series
        Coverage ratio. Zero or negative interest → NaN.

    Notes
    -----
    Interest expense may be negative in the raw financials (as a cash
    outflow). This function takes the absolute value before dividing.
    """
    abs_interest = interest_expense.abs()
    result = ebit / abs_interest
    result[abs_interest <= 0] = np.nan
    return result.rename("interest_coverage")


def compute_debt_to_equity(
    total_debt: pd.Series,
    equity: pd.Series,
) -> pd.Series:
    """Debt-to-Equity = Total Debt / Equity.

    Parameters
    ----------
    total_debt : pd.Series
        Total financial debt (short + long term).
    equity : pd.Series
        Shareholders' equity.

    Returns
    -------
    pd.Series
        D/E ratio. Negative equity → NaN.
    """
    result = total_debt / equity
    result[equity <= 0] = np.nan
    return result.rename("debt_to_equity")


def compute_gross_margin(
    revenue: pd.Series,
    cost_of_goods_sold: pd.Series,
) -> pd.Series:
    """Gross Margin = (Revenue - COGS) / Revenue.

    Parameters
    ----------
    revenue : pd.Series
    cost_of_goods_sold : pd.Series
        Direct production costs (positive value expected).

    Returns
    -------
    pd.Series
        Gross margin as a decimal in (-∞, 1]. Zero revenue → NaN.
    """
    result = (revenue - cost_of_goods_sold) / revenue
    result[revenue <= 0] = np.nan
    return result.rename("gross_margin")


def compute_current_ratio(
    current_assets: pd.Series,
    current_liabilities: pd.Series,
) -> pd.Series:
    """Current Ratio = Current Assets / Current Liabilities.

    Parameters
    ----------
    current_assets : pd.Series
    current_liabilities : pd.Series

    Returns
    -------
    pd.Series
        Current ratio. Zero or negative liabilities → NaN.
    """
    result = current_assets / current_liabilities
    result[current_liabilities <= 0] = np.nan
    return result.rename("current_ratio")


def compute_asset_turnover(
    revenue: pd.Series,
    total_assets: pd.Series,
) -> pd.Series:
    """Asset Turnover = Revenue / Total Assets.

    Parameters
    ----------
    revenue : pd.Series
    total_assets : pd.Series

    Returns
    -------
    pd.Series
    """
    result = revenue / total_assets
    result[total_assets <= 0] = np.nan
    return result.rename("asset_turnover")
