"""
Factor-assembly helpers — merge disparate ingestion outputs into the
unified schemas expected by QualityFactor and ValueFactor.

Two public functions
--------------------
* ``assemble_fundamentals`` — merges FMP long-format data with manual CSV
  fundamentals into a single MultiIndex (ticker, report_date) frame.
* ``assemble_mining_metrics`` — builds the per-ticker valuation frame that
  ValueFactor consumes (market_cap, nav_per_share, etc.).

Both functions enforce PIT discipline (filter by publication_date <= as_of_date)
and leave fields NaN rather than fabricating data.
"""

from __future__ import annotations

import warnings
from datetime import date
from typing import Sequence

import numpy as np
import pandas as pd

from mining_quant.utils.parquet_store import ParquetStore


# ── FMP field → unified schema column mapping ─────────────────────────────────
# The FMP long-format payload uses camelCase; we normalise to snake_case.
_FMP_FIELD_MAP: dict[str, str] = {
    # Income statement
    "revenue": "revenue",
    "operatingIncome": "ebit",          # FMP's closest proxy for EBIT
    "ebitda": "ebitda",
    "depreciationAndAmortization": "da",
    "netIncome": "net_income",
    "weightedAverageShsOut": "shares_outstanding",
    "weightedAverageShsOutDil": "shares_outstanding_dil",
    # Balance sheet
    "netDebt": "net_debt",
    "totalDebt": "total_debt",
    "cashAndCashEquivalents": "cash",
    "totalEquity": "total_equity",
    "totalAssets": "total_assets",
    # Cash flow
    "freeCashFlow": "fcf",
    "netCashProvidedByOperatingActivities": "cfo",
    "capitalExpenditure": "capex",
    # Key metrics / enterprise
    "investedCapital": "invested_capital",
    "marketCap": "market_cap",
    "enterpriseValue": "enterprise_value",
    "eps": "eps",
}

# Minimum publication-lag in calendar days when the filing date is absent.
_QUARTERLY_LAG_DAYS: int = 60
_ANNUAL_LAG_DAYS: int = 90


def assemble_fundamentals(
    store: ParquetStore,
    universe: list[str],
    as_of_date: pd.Timestamp,
) -> pd.DataFrame:
    """Merge FMP financials + manual CSV fundamentals into a unified schema.

    Reads the latest ``fmp_fundamentals`` and ``fundamentals`` snapshots from
    the store, normalises column names, outer-merges on (ticker, report_date),
    and applies PIT filtering.

    Parameters
    ----------
    store : ParquetStore
    universe : list of str
        Universe tickers (used only for filtering; does not raise if a ticker
        is absent from the store).
    as_of_date : pd.Timestamp
        Only rows whose ``publication_date`` ≤ ``as_of_date`` are kept.

    Returns
    -------
    pd.DataFrame
        MultiIndex (ticker, report_date) with columns spanning both financial
        and mining fields.  Columns may be NaN when data is absent.
    """
    fmp_wide = _load_fmp_wide(store, as_of_date)
    manual = _load_manual(store, as_of_date)

    if fmp_wide.empty and manual.empty:
        return pd.DataFrame()

    if fmp_wide.empty:
        return manual.reset_index().set_index(["ticker", "report_date"])

    if manual.empty:
        return fmp_wide.reset_index().set_index(["ticker", "report_date"])

    # Outer-merge on (ticker, report_date); coalesce duplicate columns.
    fmp_reset = fmp_wide.reset_index()
    man_reset = manual.reset_index()

    shared = [c for c in fmp_reset.columns if c in man_reset.columns
              and c not in ("ticker", "report_date", "publication_date")]

    merged = pd.merge(
        fmp_reset,
        man_reset,
        on=["ticker", "report_date"],
        how="outer",
        suffixes=("_fmp", "_manual"),
    )

    # Coalesce: prefer manual for mining cols, prefer FMP for financial cols.
    for col in shared:
        fmp_col, man_col = f"{col}_fmp", f"{col}_manual"
        if fmp_col in merged and man_col in merged:
            # For financial columns default to FMP; for mining prefer manual.
            if col in ("aisc_usd", "aisc_coproduct_usd",
                       "proven_moz", "probable_moz", "resource_moz",
                       "production_koz", "reserve_life_years"):
                merged[col] = merged[man_col].combine_first(merged[fmp_col])
            else:
                merged[col] = merged[fmp_col].combine_first(merged[man_col])
            merged.drop(columns=[fmp_col, man_col], inplace=True)

    # Coalesce publication_date.
    if "publication_date_fmp" in merged and "publication_date_manual" in merged:
        merged["publication_date"] = merged["publication_date_fmp"].combine_first(
            merged["publication_date_manual"]
        )
        merged.drop(columns=["publication_date_fmp", "publication_date_manual"],
                    inplace=True)

    merged["report_date"] = pd.to_datetime(merged["report_date"])
    merged = merged.dropna(subset=["ticker", "report_date"])
    merged = merged.set_index(["ticker", "report_date"])
    return merged


def assemble_mining_metrics(
    store: ParquetStore,
    universe: list[str],
    commodity_map: dict[str, str],
    as_of_date: pd.Timestamp,
) -> pd.DataFrame:
    """Build the per-ticker valuation frame ValueFactor consumes.

    Required output columns
    -----------------------
    market_cap, nav_per_share, shares_outstanding, net_debt, ebitda_ttm,
    mid_cycle_ebitda, fcf_ttm, resource_moz, date.

    Parameters
    ----------
    store : ParquetStore
    universe : list of str
    commodity_map : dict
        ticker → primary commodity name.
    as_of_date : pd.Timestamp

    Returns
    -------
    pd.DataFrame
        Ticker-indexed (or with ``ticker`` column); date column set to
        ``as_of_date``.  Absent data yields NaN; no values are fabricated.
    """
    fundamentals = _load_assembled_fundamentals(store, as_of_date)
    prices = _load_latest_prices(store, as_of_date)
    nav = _load_nav(store, as_of_date)
    mid_cycle_prices = _load_mid_cycle_prices(store, as_of_date)
    commodity_prices = _load_commodity_prices(store, as_of_date)

    rows: list[dict] = []
    for ticker in universe:
        row: dict = {"ticker": ticker, "date": as_of_date.date()}

        # ── Latest adj_close + shares → market_cap ────────────────────────
        if prices is not None and ticker in prices.index:
            price_row = prices.loc[ticker]
            adj_close = float(price_row.get("adj_close", np.nan)
                              if hasattr(price_row, "get") else np.nan)
            row["adj_close"] = adj_close
        else:
            adj_close = np.nan
            row["adj_close"] = np.nan

        # ── Fundamentals (latest PIT row) ─────────────────────────────────
        fund_row = _latest_fund_row(fundamentals, ticker, as_of_date)

        shares = float(fund_row.get("shares_outstanding", np.nan)) if fund_row else np.nan
        row["shares_outstanding"] = shares

        if not np.isnan(adj_close) and not np.isnan(shares):
            row["market_cap"] = adj_close * shares
        else:
            row["market_cap"] = float(
                fund_row.get("market_cap", np.nan)
            ) if fund_row else np.nan

        row["net_debt"] = float(fund_row.get("net_debt", np.nan)) if fund_row else np.nan

        # ── TTM aggregates (trailing 4 quarters) ──────────────────────────
        row["ebitda_ttm"] = _ttm_sum(fundamentals, ticker, "ebitda", as_of_date)
        row["fcf_ttm"] = _ttm_sum(fundamentals, ticker, "fcf", as_of_date)

        # ── NAV per share ─────────────────────────────────────────────────
        if nav is not None and ticker in nav.index:
            nav_row = nav.loc[ticker]
            row["nav_per_share"] = float(
                nav_row.get("nav_per_share", np.nan)
                if hasattr(nav_row, "get") else np.nan
            )
        else:
            row["nav_per_share"] = np.nan

        # ── Mid-cycle EBITDA (simple proxy) ───────────────────────────────
        # TODO(strategy-review): Replace with analyst-consensus or multi-year
        # average mid-cycle EBITDA.  Current proxy:
        #   mid_cycle_ebitda = ebitda_ttm * (mid_cycle_price / spot_price)
        # This preserves relative ranking but is not a structural estimate.
        row["mid_cycle_ebitda"] = _mid_cycle_ebitda(
            ticker=ticker,
            ebitda_ttm=row.get("ebitda_ttm", np.nan),
            commodity_map=commodity_map,
            mid_cycle_prices=mid_cycle_prices,
            commodity_prices=commodity_prices,
            as_of_date=as_of_date,
        )

        # ── Resource base ─────────────────────────────────────────────────
        resource_moz = (
            float(fund_row.get("resource_moz", np.nan)) if fund_row else np.nan
        )
        if np.isnan(resource_moz) and fund_row:
            proven = float(fund_row.get("proven_moz", 0.0) or 0.0)
            probable = float(fund_row.get("probable_moz", 0.0) or 0.0)
            if proven + probable > 0:
                resource_moz = proven + probable
        row["resource_moz"] = resource_moz

        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("ticker")
    return df


# ── private helpers ────────────────────────────────────────────────────────────

def _load_fmp_wide(
    store: ParquetStore,
    as_of_date: pd.Timestamp,
) -> pd.DataFrame:
    """Load fmp_fundamentals, pivot to wide format, apply PIT filter."""
    try:
        long = store.read("fmp_fundamentals")
    except FileNotFoundError:
        return pd.DataFrame()

    if long.empty:
        return pd.DataFrame()

    # Normalise field names.
    long["field"] = long["field"].map(lambda f: _FMP_FIELD_MAP.get(f, f))

    # Drop fields we don't map (keep only known ones).
    long = long[long["field"].isin(_FMP_FIELD_MAP.values())]

    long["report_date"] = pd.to_datetime(long["report_date"], errors="coerce")
    long["publication_date"] = pd.to_datetime(
        long.get("publication_date", pd.Series(dtype="datetime64[ns]")),
        errors="coerce",
    )

    # Infer missing publication_date from report_date + lag.
    if "publication_date" not in long.columns or long["publication_date"].isna().all():
        long["publication_date"] = long["report_date"] + pd.Timedelta(
            days=_QUARTERLY_LAG_DAYS
        )
    else:
        mask = long["publication_date"].isna()
        long.loc[mask, "publication_date"] = (
            long.loc[mask, "report_date"] + pd.Timedelta(days=_QUARTERLY_LAG_DAYS)
        )

    # PIT filter.
    long = long[long["publication_date"] <= as_of_date]
    long = long.dropna(subset=["ticker", "report_date"])

    if long.empty:
        return pd.DataFrame()

    # Pivot to wide: for each (ticker, report_date) keep the latest value per field.
    wide = (
        long.sort_values("publication_date")
        .groupby(["ticker", "report_date", "field"])["value"]
        .last()
        .unstack("field")
    )

    # Keep publication_date meta per (ticker, report_date).
    pub_dates = (
        long.sort_values("publication_date")
        .groupby(["ticker", "report_date"])["publication_date"]
        .last()
    )
    wide["publication_date"] = pub_dates

    return wide


def _load_manual(
    store: ParquetStore,
    as_of_date: pd.Timestamp,
) -> pd.DataFrame:
    """Load the manual-CSV fundamentals snapshot and apply PIT filter."""
    try:
        df = store.read("fundamentals")
    except FileNotFoundError:
        return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    df = df.reset_index() if isinstance(df.index, pd.MultiIndex) else df

    if "report_date" not in df.columns:
        return pd.DataFrame()

    df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")

    if "publication_date" in df.columns:
        df["publication_date"] = pd.to_datetime(df["publication_date"], errors="coerce")
        mask = df["publication_date"].isna()
        df.loc[mask, "publication_date"] = (
            df.loc[mask, "report_date"] + pd.Timedelta(days=_QUARTERLY_LAG_DAYS)
        )
        df = df[df["publication_date"] <= as_of_date]
    else:
        df = df[df["report_date"] <= as_of_date]

    df = df.dropna(subset=["ticker", "report_date"])
    if df.empty:
        return pd.DataFrame()

    df = df.set_index(["ticker", "report_date"])
    return df


def _load_assembled_fundamentals(
    store: ParquetStore,
    as_of_date: pd.Timestamp,
) -> pd.DataFrame | None:
    """Load the latest assembled fundamentals snapshot (key='fundamentals')."""
    try:
        df = store.read("fundamentals")
    except FileNotFoundError:
        return None
    if df.empty:
        return None
    df = df.reset_index() if isinstance(df.index, pd.MultiIndex) else df.copy()
    if "report_date" in df.columns:
        df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")
        # PIT filter.
        pit_col = "publication_date" if "publication_date" in df.columns else "report_date"
        df[pit_col] = pd.to_datetime(df[pit_col], errors="coerce")
        df = df[df[pit_col] <= as_of_date]
    return df if not df.empty else None


def _load_latest_prices(
    store: ParquetStore,
    as_of_date: pd.Timestamp,
) -> pd.DataFrame | None:
    """Return latest adj_close per ticker on or before as_of_date."""
    try:
        prices = store.read("prices")
    except FileNotFoundError:
        return None
    if prices.empty:
        return None
    prices = prices.reset_index()
    date_col = next((c for c in ("date", "Date") if c in prices.columns), None)
    if date_col is None:
        return None
    prices[date_col] = pd.to_datetime(prices[date_col], errors="coerce")
    prices = prices[prices[date_col] <= as_of_date]
    if prices.empty:
        return None
    prices = (
        prices.sort_values(date_col)
        .groupby("ticker")
        .last()
    )
    return prices


def _load_nav(
    store: ParquetStore,
    as_of_date: pd.Timestamp,
) -> pd.DataFrame | None:
    """Load the latest NAV snapshot."""
    try:
        nav = store.read("nav")
    except FileNotFoundError:
        return None
    if nav.empty:
        return None
    nav = nav.reset_index()
    if "date" in nav.columns:
        nav["date"] = pd.to_datetime(nav["date"], errors="coerce")
        nav = nav[nav["date"] <= as_of_date]
        if nav.empty:
            return None
        nav = nav.sort_values("date").groupby("ticker").last()
    elif "ticker" in nav.columns:
        nav = nav.set_index("ticker")
    return nav


def _load_mid_cycle_prices(
    store: ParquetStore,
    as_of_date: pd.Timestamp,
) -> pd.Series | None:
    """Return the latest mid-cycle price per commodity."""
    try:
        df = store.read("mid_cycle_prices")
    except FileNotFoundError:
        return None
    if df.empty:
        return None
    df = df.reset_index()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df[df["date"] <= as_of_date]
        if df.empty:
            return None
        df = df.sort_values("date").iloc[-1]
        # Drop date column; return series indexed by commodity.
        return df.drop(labels=["date"], errors="ignore")
    # Already a ticker/commodity → price series.
    if isinstance(df.index, pd.RangeIndex) and "commodity" in df.columns:
        return df.set_index("commodity")["price"]
    return df.iloc[-1]


def _load_commodity_prices(
    store: ParquetStore,
    as_of_date: pd.Timestamp,
) -> pd.DataFrame | None:
    """Return recent commodity price history (last 20 rows)."""
    try:
        df = store.read("commodity_prices")
    except FileNotFoundError:
        return None
    if df.empty:
        return None
    if isinstance(df.index, pd.DatetimeIndex):
        df = df[df.index <= as_of_date]
    elif "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df[df["date"] <= as_of_date].set_index("date")
    return df.iloc[-20:] if len(df) > 20 else df


def _latest_fund_row(
    fundamentals: pd.DataFrame | None,
    ticker: str,
    as_of_date: pd.Timestamp,
) -> dict | None:
    """Return the most-recent fundamental row for ``ticker`` as a plain dict."""
    if fundamentals is None or fundamentals.empty:
        return None
    df = fundamentals[fundamentals.get("ticker", fundamentals.index) == ticker] \
        if "ticker" in fundamentals.columns \
        else fundamentals[fundamentals.index.get_level_values("ticker") == ticker] \
        if isinstance(fundamentals.index, pd.MultiIndex) \
        else fundamentals[fundamentals.index == ticker]
    if df.empty:
        return None
    row = df.sort_values("report_date").iloc[-1] if "report_date" in df.columns else df.iloc[-1]
    return row.to_dict()


def _ttm_sum(
    fundamentals: pd.DataFrame | None,
    ticker: str,
    col: str,
    as_of_date: pd.Timestamp,
    n_quarters: int = 4,
) -> float:
    """Trailing n-quarter sum of ``col`` for ``ticker``.

    Parameters
    ----------
    fundamentals : pd.DataFrame or None
    ticker : str
    col : str
    as_of_date : pd.Timestamp
    n_quarters : int

    Returns
    -------
    float
        NaN if data is absent or fewer than 2 quarters are available.
    """
    if fundamentals is None or col not in fundamentals.columns:
        return np.nan
    if "ticker" in fundamentals.columns:
        df = fundamentals[fundamentals["ticker"] == ticker].copy()
    elif isinstance(fundamentals.index, pd.MultiIndex):
        try:
            df = fundamentals.xs(ticker, level="ticker").reset_index()
        except KeyError:
            return np.nan
    else:
        return np.nan
    if df.empty or col not in df.columns:
        return np.nan
    df = df.dropna(subset=["report_date", col])
    df["report_date"] = pd.to_datetime(df["report_date"])
    df = df[df["report_date"] <= as_of_date]
    df = df.sort_values("report_date").tail(n_quarters)
    if len(df) < 2:
        return np.nan
    return float(df[col].sum())


def _mid_cycle_ebitda(
    ticker: str,
    ebitda_ttm: float,
    commodity_map: dict[str, str],
    mid_cycle_prices: pd.Series | None,
    commodity_prices: pd.DataFrame | None,
    as_of_date: pd.Timestamp,
) -> float:
    """Estimate mid-cycle EBITDA via a price-ratio proxy.

    # TODO(strategy-review): Replace with structural/analyst mid-cycle estimate.
    # Current approximation: mid_cycle_ebitda = ebitda_ttm * (mid_price / spot_price)
    # where spot_price is the latest price of the primary commodity.
    # This preserves cross-sectional ranking but is not a DCF-quality estimate.

    Parameters
    ----------
    ticker : str
    ebitda_ttm : float
    commodity_map : dict
    mid_cycle_prices : pd.Series or None
        Index is commodity name; values are mid-cycle prices.
    commodity_prices : pd.DataFrame or None
        Date-indexed, columns are commodity names.
    as_of_date : pd.Timestamp

    Returns
    -------
    float
        NaN when inputs are insufficient.
    """
    if np.isnan(ebitda_ttm) or mid_cycle_prices is None or commodity_prices is None:
        return np.nan
    commodity = commodity_map.get(ticker, "")
    if not commodity:
        return np.nan
    if commodity not in mid_cycle_prices.index:
        return np.nan
    mid_price = float(mid_cycle_prices[commodity])
    if commodity not in commodity_prices.columns:
        return np.nan
    spot_series = commodity_prices[commodity].dropna()
    if spot_series.empty:
        return np.nan
    spot_price = float(spot_series.iloc[-1])
    if spot_price == 0:
        return np.nan
    return ebitda_ttm * (mid_price / spot_price)
