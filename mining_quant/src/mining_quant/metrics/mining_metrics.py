"""
Core mining-sector metrics (Layer 1).

All functions are pure: they accept aligned pandas Series (or scalars) and
return a Series. No I/O. No side effects.

Key metrics
-----------
* AISC margin — (spot − AISC) / spot; true economic break-even signal
* Reserve life — proven + probable reserves / annual production
* EV/EBITDA (mid-cycle) — cycle-normalised valuation multiple
* ND/EBITDA — leverage, capped at 10× to prevent distortion
* FCF yield — free cash flow as % of market cap
* ROIC — cycle-normalised return on invested capital
* P/NAV — price relative to net asset value
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_aisc_margin(
    spot_price: pd.Series | float,
    aisc: pd.Series,
    commodity: str = "gold",
) -> pd.Series:
    """AISC margin = (spot − AISC) / spot.

    Parameters
    ----------
    spot_price : pd.Series or float
        Current spot price per unit. If a float, it is broadcast across the
        full index of ``aisc``.
    aisc : pd.Series
        All-In Sustaining Cost per unit. Same unit as ``spot_price``.
    commodity : str
        Commodity name (for documentation; not used in computation).

    Returns
    -------
    pd.Series
        AISC margin as a decimal. Negative values indicate cash destruction
        (spot below AISC) and are preserved — they are not clipped.

    Notes
    -----
    The formula is::

        margin = (spot - AISC) / spot

    A margin of 0.33 means the mine is operating at a 33 % gross margin
    relative to the commodity price. A margin of -0.10 means the commodity
    must rise 10 % before the mine breaks even.
    """
    if isinstance(spot_price, (int, float)):
        spot_series = pd.Series(spot_price, index=aisc.index)
    else:
        spot_series = spot_price

    # Avoid division by zero; NaN for zero spot price.
    result = (spot_series - aisc) / spot_series
    result[spot_series == 0] = np.nan
    return result.rename(f"aisc_margin_{commodity}")


def compute_reserve_life(
    reserves_moz: pd.Series,
    production_koz: pd.Series,
    annualise: bool = True,
) -> pd.Series:
    """Reserve life in years = (proven + probable reserves) / annual production.

    Parameters
    ----------
    reserves_moz : pd.Series
        Total proven + probable reserves in million troy ounces (or million
        tonnes for base metals). Must be in the same unit as
        ``production_koz``.
    production_koz : pd.Series
        Annual production in thousand troy ounces (or thousand tonnes).
    annualise : bool
        If True, treats ``production_koz`` as an annual figure. If False,
        the caller is responsible for annualisation.

    Returns
    -------
    pd.Series
        Reserve life in years. Zero production → NaN. Negative reserves → NaN.

    Notes
    -----
    Unit consistency: ``reserves_moz`` in millions × 1000 = thousands,
    so::

        reserve_life = (reserves_moz * 1000) / production_koz
    """
    reserves_koz = reserves_moz * 1_000.0
    result = reserves_koz / production_koz
    result[production_koz <= 0] = np.nan
    result[reserves_moz < 0] = np.nan
    return result.rename("reserve_life_years")


def compute_ev_ebitda_mid_cycle(
    market_cap: pd.Series,
    net_debt: pd.Series,
    ebitda_ttm: pd.Series,
    mid_cycle_ebitda: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """EV/EBITDA at spot and at mid-cycle-normalised EBITDA.

    Parameters
    ----------
    market_cap : pd.Series
        Current market capitalisation.
    net_debt : pd.Series
        Net debt (total debt minus cash). Positive value = net debtor.
    ebitda_ttm : pd.Series
        Trailing 12-month EBITDA.
    mid_cycle_ebitda : pd.Series
        Cycle-normalised EBITDA estimate (typically a multi-year average
        or analyst consensus mid-cycle estimate).

    Returns
    -------
    tuple[pd.Series, pd.Series]
        (ev_ebitda_spot, ev_ebitda_mid_cycle)

    Notes
    -----
    Enterprise Value = Market Cap + Net Debt.
    EV/EBITDA_spot = EV / EBITDA_TTM
    EV/EBITDA_mid = EV / EBITDA_mid_cycle
    """
    ev = market_cap + net_debt

    ev_ebitda_spot = ev / ebitda_ttm
    ev_ebitda_spot[ebitda_ttm == 0] = np.nan
    ev_ebitda_spot.rename("ev_ebitda_spot", inplace=True)

    ev_ebitda_mid = ev / mid_cycle_ebitda
    ev_ebitda_mid[mid_cycle_ebitda == 0] = np.nan
    ev_ebitda_mid.rename("ev_ebitda_mid_cycle", inplace=True)

    return ev_ebitda_spot, ev_ebitda_mid


def compute_nd_ebitda(
    net_debt: pd.Series,
    ebitda_ttm: pd.Series,
    cap: float = 10.0,
) -> pd.Series:
    """Net Debt / EBITDA leverage ratio, capped at ``cap`` to avoid distortion.

    Parameters
    ----------
    net_debt : pd.Series
        Net debt (positive = net debtor; negative = net cash).
    ebitda_ttm : pd.Series
        Trailing 12-month EBITDA.
    cap : float
        Maximum absolute value of the ratio. Default 10×.

    Returns
    -------
    pd.Series
        ND/EBITDA ratio. Zero or negative EBITDA → NaN (not meaningful
        for leverage analysis). Net cash (negative net debt) is preserved
        as a negative value.
    """
    result = net_debt / ebitda_ttm
    result[ebitda_ttm <= 0] = np.nan
    result = result.clip(lower=-cap, upper=cap)
    return result.rename("nd_ebitda")


def compute_fcf_yield(
    fcf_ttm: pd.Series,
    market_cap: pd.Series,
) -> pd.Series:
    """FCF Yield = Free Cash Flow / Market Cap.

    Parameters
    ----------
    fcf_ttm : pd.Series
        Trailing 12-month free cash flow. Negative FCF is preserved.
    market_cap : pd.Series
        Current market capitalisation.

    Returns
    -------
    pd.Series
        FCF yield as a decimal. Zero or negative market cap → NaN.
    """
    result = fcf_ttm / market_cap
    result[market_cap <= 0] = np.nan
    return result.rename("fcf_yield")


def compute_roic(
    ebit: pd.Series,
    tax_rate: float | pd.Series,
    invested_capital: pd.Series,
) -> pd.Series:
    """Return on Invested Capital = EBIT × (1 − tax_rate) / Invested Capital.

    Parameters
    ----------
    ebit : pd.Series
        Earnings Before Interest and Tax.
    tax_rate : float or pd.Series
        Effective tax rate as a decimal (e.g. 0.28 for 28 %).
    invested_capital : pd.Series
        Invested capital (equity + net debt, or total assets minus
        non-operating current liabilities).

    Returns
    -------
    pd.Series
        ROIC as a decimal. Zero or negative invested capital → NaN.
    """
    nopat = ebit * (1.0 - tax_rate)
    result = nopat / invested_capital
    result[invested_capital <= 0] = np.nan
    return result.rename("roic")


def compute_p_nav(
    market_cap: pd.Series,
    nav: pd.Series,
) -> pd.Series:
    """P/NAV = Market Cap / Net Asset Value.

    Parameters
    ----------
    market_cap : pd.Series
        Current market capitalisation.
    nav : pd.Series
        Net Asset Value (intrinsic / DCF-based).

    Returns
    -------
    pd.Series
        P/NAV ratio. Zero or negative NAV → NaN.

    Notes
    -----
    A P/NAV < 1.0 means the stock trades at a discount to intrinsic value.
    Historical mean-reversion of P/NAV is the core valuation signal for
    mining equities (Section 6.3 of the spec).
    """
    result = market_cap / nav
    result[nav <= 0] = np.nan
    return result.rename("p_nav")


def compute_aisc_percentile_rank(
    aisc_series: pd.Series,
) -> pd.Series:
    """Cross-sectional percentile rank of AISC (lower is better).

    Parameters
    ----------
    aisc_series : pd.Series
        AISC values indexed by ticker. Lower AISC → better cost position.

    Returns
    -------
    pd.Series
        Percentile rank in [0, 1]; rank 0 = lowest cost, rank 1 = highest cost.

    Notes
    -----
    Because lower AISC is better, the rank is NOT inverted here. The factor
    engine inverts it when constructing the quality score component.
    """
    return aisc_series.rank(pct=True, ascending=True, na_option="keep").rename(
        "aisc_pct_rank"
    )
