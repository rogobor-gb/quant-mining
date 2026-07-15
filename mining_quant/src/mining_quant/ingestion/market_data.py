"""
Market data ingestor — prices, market cap, and ADV via yfinance.

Output schema (MultiIndex: ticker × date):
    open, high, low, close, adj_close, volume, market_cap_usd, adv_20d_usd
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence

import pandas as pd
import yfinance as yf

from mining_quant.utils.audit_log import AuditLog
from mining_quant.utils.parquet_store import ParquetStore
from mining_quant.utils.validators import validate_columns_present

from .base import BaseIngestor


_REQUIRED_COLS = ["open", "high", "low", "close", "adj_close", "volume"]
_PARQUET_KEY = "prices"
_BATCH_SIZE = 10           # tickers per yfinance download call
_RETRY_WAIT_S = 2.0        # seconds between retries on failure
_MAX_RETRIES = 3


class MarketDataIngestor(BaseIngestor):
    """Fetch OHLCV + market cap from yfinance for the full universe.

    Parameters
    ----------
    store : ParquetStore
    audit_log : AuditLog
    stale_price_days : int
        Maximum tolerated gap (in calendar days) in price history before
        a stale-data warning is raised. Default 5.

    Notes
    -----
    Output stored at key ``"prices"`` in the Parquet store with MultiIndex
    ``(ticker, date)``.
    """

    def __init__(
        self,
        store: ParquetStore,
        audit_log: AuditLog,
        stale_price_days: int = 5,
    ) -> None:
        super().__init__(store, audit_log)
        self._stale_price_days = stale_price_days

    def fetch(
        self,
        tickers: Sequence[str] | None = None,
        start_date: str = "2015-01-01",
        end_date: str | None = None,
        **kwargs: object,
    ) -> pd.DataFrame:
        """Download adjusted OHLCV data from yfinance.

        Parameters
        ----------
        tickers : sequence of str or None
            Universe tickers. Required.
        start_date : str
            Start date in ``YYYY-MM-DD`` format.
        end_date : str or None
            End date. Defaults to today.

        Returns
        -------
        pd.DataFrame
            Stacked DataFrame with MultiIndex ``(ticker, date)``.

        Raises
        ------
        ValueError
            If ``tickers`` is None or empty.
        """
        if not tickers:
            raise ValueError("tickers must be a non-empty sequence.")

        ticker_list = list(tickers)
        frames: list[pd.DataFrame] = []

        for i in range(0, len(ticker_list), _BATCH_SIZE):
            batch = ticker_list[i : i + _BATCH_SIZE]
            batch_df = self._download_batch(
                batch, start=start_date,
                end=end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
            )
            if batch_df is not None and not batch_df.empty:
                frames.append(batch_df)

        if not frames:
            return pd.DataFrame()

        combined = pd.concat(frames)
        return combined

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate schema and flag stale price series.

        Parameters
        ----------
        df : pd.DataFrame
            Raw fetched data with MultiIndex ``(ticker, date)``.

        Returns
        -------
        pd.DataFrame
            Validated data.

        Raises
        ------
        ValueError
            If required columns are missing.
        """
        if df.empty:
            return df

        validate_columns_present(df, _REQUIRED_COLS, label="MarketData")
        self._check_stale_prices(df)
        return df

    def _persist(self, df: pd.DataFrame) -> Path:
        return self._store.write(df, key=_PARQUET_KEY)

    # ------------------------------------------------------------------ helpers

    def _download_batch(
        self, tickers: list[str], start: str, end: str
    ) -> pd.DataFrame | None:
        """Download a batch of tickers with retry logic.

        Parameters
        ----------
        tickers : list of str
        start : str
        end : str

        Returns
        -------
        pd.DataFrame or None
        """
        for attempt in range(_MAX_RETRIES):
            try:
                raw = yf.download(
                    tickers=tickers,
                    start=start,
                    end=end,
                    auto_adjust=False,
                    progress=False,
                    threads=True,
                )
                if raw.empty:
                    return None
                return self._normalise_yfinance(raw, tickers)
            except Exception:
                if attempt < _MAX_RETRIES - 1:
                    time.sleep(_RETRY_WAIT_S)
                else:
                    return None
        return None

    @staticmethod
    def _normalise_yfinance(
        raw: pd.DataFrame, tickers: list[str]
    ) -> pd.DataFrame:
        """Convert yfinance wide DataFrame to long stacked format.

        Parameters
        ----------
        raw : pd.DataFrame
            yfinance output with MultiIndex columns (field, ticker) or
            single-level columns when only one ticker requested.
        tickers : list of str

        Returns
        -------
        pd.DataFrame
            Long format with MultiIndex (ticker, date).
        """
        frames: list[pd.DataFrame] = []

        if isinstance(raw.columns, pd.MultiIndex):
            # Multi-ticker download: columns are (field, ticker)
            for ticker in tickers:
                try:
                    sub = raw.xs(ticker, axis=1, level=1).copy()
                except KeyError:
                    continue
                sub.columns = [c.lower().replace(" ", "_") for c in sub.columns]
                # yfinance column 'adj close' → adj_close
                if "adj_close" not in sub.columns and "adj close" in sub.columns:
                    sub = sub.rename(columns={"adj close": "adj_close"})
                sub["ticker"] = ticker
                sub.index.name = "date"
                frames.append(sub.reset_index().set_index(["ticker", "date"]))
        else:
            # Single-ticker download
            ticker = tickers[0]
            sub = raw.copy()
            sub.columns = [c.lower().replace(" ", "_") for c in sub.columns]
            if "adj_close" not in sub.columns and "adj close" in sub.columns:
                sub = sub.rename(columns={"adj close": "adj_close"})
            sub["ticker"] = ticker
            sub.index.name = "date"
            frames.append(sub.reset_index().set_index(["ticker", "date"]))

        if not frames:
            return pd.DataFrame()
        return pd.concat(frames)

    def _check_stale_prices(self, df: pd.DataFrame) -> None:
        """Emit a warning (not an error) for tickers with large price gaps.

        Parameters
        ----------
        df : pd.DataFrame
            Long-format prices with MultiIndex (ticker, date).
        """
        if df.empty or not isinstance(df.index, pd.MultiIndex):
            return

        for ticker in df.index.get_level_values("ticker").unique():
            try:
                ticker_dates = pd.to_datetime(
                    df.xs(ticker, level="ticker").index
                ).sort_values()
            except KeyError:
                continue
            if len(ticker_dates) < 2:
                continue
            max_gap = ticker_dates.to_series().diff().dt.days.max()
            if max_gap and max_gap > self._stale_price_days:
                import warnings
                warnings.warn(
                    f"{ticker}: price data has a gap of {max_gap} calendar days "
                    f"(threshold: {self._stale_price_days}).",
                    UserWarning,
                    stacklevel=3,
                )

    @staticmethod
    def compute_rolling_adv(
        df: pd.DataFrame, window: int = 20
    ) -> pd.Series:
        """Compute rolling average daily dollar volume (ADV).

        Parameters
        ----------
        df : pd.DataFrame
            Long-format prices with MultiIndex (ticker, date).
            Must contain ``adj_close`` and ``volume`` columns.
        window : int
            Rolling window in trading days.

        Returns
        -------
        pd.Series
            ADV in USD, MultiIndex (ticker, date).
        """
        dollar_vol = df["adj_close"] * df["volume"]
        return (
            dollar_vol
            .groupby(level="ticker")
            .transform(lambda s: s.rolling(window, min_periods=1).mean())
            .rename("adv_20d_usd")
        )
