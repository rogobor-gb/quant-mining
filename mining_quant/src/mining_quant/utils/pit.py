"""
Point-in-time (PIT) view orchestrator.

All scoring and portfolio code must consume data through a ``PITView``
rather than calling loaders directly. This eliminates look-ahead bias by
ensuring that every data access is filtered to what was *knowable* on a
given date, accounting for publication lags.

Spec reference: mining_quantamental_system.md §9.3.

Publication-lag rules (configurable in settings / per-source override):
  * Quarterly financial statements : 60 calendar days
  * Annual statements / reserves   : 90 calendar days
  * ETF holdings                   : 0 days (monthly CSV, effectively spot)
  * Market prices / macro          : 0 days (no lag)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Final

import pandas as pd

from mining_quant.utils.parquet_store import ParquetStore


# Default publication lags in calendar days.
DEFAULT_LAGS: Final[dict[str, int]] = {
    "fundamentals": 60,      # quarterly filings
    "fmp_fundamentals": 60,
    "nav": 90,               # NAV models updated with annual data
    "reserves": 90,          # annual reserve statements
    "production": 60,        # quarterly operational reports
    "aisc": 60,
    "etf_holdings": 0,
    "prices": 0,
    "macro": 0,
    "commodity_prices": 0,
    "futures_curves": 0,
    "mid_cycle_prices": 30,  # World Bank Pink Sheet; ~1 month lag
    "quality": 60,           # inherits from fundamentals
    "value": 0,              # inherits from prices + derived
    "momentum": 0,
    "composite": 0,
    "regime": 0,
    "active_score": 0,
    "revisions": 7,          # consensus estimates; ~1-week lag
    "lme_inventories": 1,
}


@dataclass(frozen=True)
class PITView:
    """Immutable, point-in-time snapshot of the processed data store.

    Parameters
    ----------
    store : ParquetStore
        The underlying versioned Parquet store.
    as_of : pd.Timestamp
        The observation date. Every ``read()`` call silently filters the
        data to what was *knowable* on this date: i.e. only records whose
        ``publication_date`` (or equivalent) is <= ``as_of``.
    lag_overrides : dict, optional
        Per-key lag overrides in calendar days, merged over ``DEFAULT_LAGS``.

    Examples
    --------
    In a backtest loop::

        for as_of in rebalance_dates:
            pit = PITView(store, as_of=pd.Timestamp(as_of))
            prices = pit.prices()
            fundamentals = pit.fundamentals()
            # Both are guaranteed look-ahead free.

    In the daily job::

        pit = PITView(store, as_of=pd.Timestamp.utcnow().normalize())
        regime = pit.regime()
    """

    store: ParquetStore
    as_of: pd.Timestamp
    lag_overrides: dict[str, int] = field(default_factory=dict)

    def effective_date(self, key: str) -> pd.Timestamp:
        """Return the effective observation cutoff for a given data key.

        Parameters
        ----------
        key : str
            Dataset key (e.g. ``"fundamentals"``, ``"prices"``).

        Returns
        -------
        pd.Timestamp
            ``as_of`` minus the applicable publication lag.
        """
        lags = {**DEFAULT_LAGS, **self.lag_overrides}
        lag = lags.get(key, 0)
        return self.as_of - pd.Timedelta(days=lag)

    # ---------------------------------------------------------------- readers

    def read(
        self, key: str, *, pit_date_col: str | None = None
    ) -> pd.DataFrame:
        """Load a dataset filtered to the PIT observation window.

        Parameters
        ----------
        key : str
            Dataset key.
        pit_date_col : str or None
            If the dataset has an explicit ``publication_date`` column,
            pass its name here; the filter is applied to that column.
            If None, the lag is applied to the *write timestamp* of the
            Parquet file (i.e. we read the latest file written on or
            before ``effective_date``).

        Returns
        -------
        pd.DataFrame
            Data filtered to the PIT window.
        """
        effective = self.effective_date(key)
        df = self.store.read(key, as_of_date=effective)

        if pit_date_col is not None and pit_date_col in df.columns:
            df = df[
                pd.to_datetime(df[pit_date_col]) <= effective
            ].copy()

        return df

    # -- Convenience accessors (one per major dataset) --------------------

    def prices(self) -> pd.DataFrame:
        """Adjusted OHLCV with MultiIndex (ticker, date). No lag."""
        return self.read("prices")

    def macro(self) -> pd.DataFrame:
        """FRED macro series. No lag."""
        return self.read("macro")

    def commodity_prices(self) -> pd.DataFrame:
        """Commodity spot prices. No lag."""
        return self.read("commodity_prices")

    def fundamentals(self) -> pd.DataFrame:
        """Quarterly fundamentals with 60-day PIT lag."""
        return self.read("fundamentals", pit_date_col="publication_date")

    def fmp_fundamentals(self) -> pd.DataFrame:
        """FMP long-format fundamentals with 60-day PIT lag."""
        return self.read("fmp_fundamentals", pit_date_col="publication_date")

    def nav(self) -> pd.DataFrame:
        """NAV model outputs with 90-day PIT lag."""
        return self.read("nav", pit_date_col="publication_date")

    def etf_holdings(self) -> pd.DataFrame:
        """ETF constituent weights. No lag."""
        return self.read("etf_holdings")

    def mid_cycle_prices(self) -> pd.DataFrame:
        """Mid-cycle commodity reference prices. ~30-day lag (Pink Sheet)."""
        return self.read("mid_cycle_prices")

    def quality(self) -> pd.DataFrame:
        """Quality factor scores. 60-day lag (inherits from fundamentals)."""
        return self.read("quality")

    def value(self) -> pd.DataFrame:
        """Value factor scores. No lag."""
        return self.read("value")

    def momentum(self) -> pd.DataFrame:
        """Momentum factor scores. No lag."""
        return self.read("momentum")

    def composite(self) -> pd.DataFrame:
        """Composite scores. No lag."""
        return self.read("composite")

    def regime(self) -> pd.DataFrame:
        """Cycle regime (phase, level, trend). No lag."""
        return self.read("regime")

    def active_score(self) -> pd.DataFrame:
        """Active scores vs. ETF blend. No lag."""
        return self.read("active_score")

    def lme_inventories(self) -> pd.DataFrame:
        """LME on-warrant inventory levels. 1-day lag."""
        return self.read("lme_inventories")

    def revisions(self) -> pd.DataFrame:
        """Consensus EPS revisions. 7-day lag."""
        return self.read("revisions")

    # ---------------------------------------------------------------- helpers

    def pit_fundamentals_for_ticker(
        self, ticker: str, key: str = "fundamentals"
    ) -> pd.DataFrame:
        """Return PIT-filtered fundamental rows for a single ticker.

        Parameters
        ----------
        ticker : str
        key : str

        Returns
        -------
        pd.DataFrame
            Rows for ``ticker``, sorted by ``publication_date`` ascending.
        """
        df = self.read(key, pit_date_col="publication_date")
        if df.empty:
            return df
        if "ticker" in df.columns:
            df = df[df["ticker"] == ticker]
        elif isinstance(df.index, pd.MultiIndex):
            try:
                df = df.xs(ticker, level="ticker")
            except KeyError:
                return pd.DataFrame()
        if "publication_date" in df.columns:
            df = df.sort_values("publication_date")
        return df

    def latest_fundamentals(
        self, ticker: str, key: str = "fundamentals"
    ) -> pd.Series | None:
        """Return the single most-recent PIT fundamental row for a ticker.

        Parameters
        ----------
        ticker : str
        key : str

        Returns
        -------
        pd.Series or None
        """
        df = self.pit_fundamentals_for_ticker(ticker, key=key)
        if df.empty:
            return None
        return df.iloc[-1]

    def __repr__(self) -> str:
        return (
            f"PITView(as_of={self.as_of.date()}, "
            f"store={self.store._base_dir})"
        )
