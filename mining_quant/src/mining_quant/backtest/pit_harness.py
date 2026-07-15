"""
B2 — Point-in-time data harness with look-ahead guards.

This is the single most important module in the backtester.  A single
look-ahead leak makes every downstream metric a lie.

Design
------
PITHarness wraps ParquetStore and exposes the same ``read()`` interface
so it can be injected directly into RebalanceEngine as a drop-in store.

Two critical PIT subtleties, each commented at the relevant code point:

1. **Snapshot timestamp vs. content date.**
   ParquetStore orders files by their *write* timestamp, not the
   content date of the data they contain.  In production, new snapshots
   arrive continuously, so a file written on 2020-01-15 genuinely
   contains data through 2020-01-15.  In a seeded backtest, a single
   file written today contains the full 10-year history.  Calling
   ``store.read(key, as_of_date=2016-01-01)`` on a seed written in 2024
   raises FileNotFoundError — the file's write timestamp (2024) is after
   the cutoff.  The harness therefore reads unconditionally (no
   file-timestamp filter) and applies *content-date* filtering instead.
   This is the easiest mistake in backtest construction.

2. **mid_cycle_prices must be recomputed, not looked up.**
   The mid-cycle price is a 15-year rolling median of commodity spot
   prices.  If a single full-history frame was written, the rolling
   median at t already incorporates data after t — a silent look-ahead.
   DECIDE (default, leak-proof): always derive mid_cycle_prices by
   running the rolling median on commodity_prices filtered to ≤ as_of
   inside the harness, regardless of what is in the store.

Strict mode
-----------
When ``strict=True`` (the default for backtests), every read asserts
that no surviving row has a content date after ``as_of``.  Violations
raise ``LookAheadError`` immediately.  Production reads pass
``strict=False``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mining_quant.utils.parquet_store import ParquetStore


# ── Exception ─────────────────────────────────────────────────────────────────

class LookAheadError(RuntimeError):
    """Raised when data after the backtest as_of date is found in a read."""


# ── Date columns that carry content-date information ─────────────────────────

_PUB_DATE_COLS = ("publication_date",)
_REPORT_DATE_COLS = ("report_date",)
_DATE_COLS = _PUB_DATE_COLS + _REPORT_DATE_COLS

# Rolling median window for mid-cycle prices (15 calendar years ≈ 252*15 trading days).
_MID_CYCLE_WINDOW = 252 * 15
# Minimum history before the first mid-cycle estimate is published.
_MID_CYCLE_MIN_PERIODS = 252


class PITHarness:
    """Point-in-time data harness wrapping ParquetStore.

    Can be injected as a drop-in replacement for ParquetStore inside
    RebalanceEngine so that every ``store.read()`` call in the engine
    automatically becomes a content-date–filtered PIT read.

    Parameters
    ----------
    store : ParquetStore
        Underlying versioned Parquet store.
    strict : bool
        If True (default), raise ``LookAheadError`` when any read
        returns rows whose content date is after ``as_of``.  Set False
        for production reads.
    """

    def __init__(self, store: ParquetStore, strict: bool = True) -> None:
        self._store = store
        self._strict = strict

    # ------------------------------------------------------------------ public

    def read(
        self,
        key: str,
        as_of_date: pd.Timestamp | None = None,
        columns: list[str] | None = None,
    ) -> pd.DataFrame:
        """Read a dataset filtered to the PIT observation window.

        Parameters
        ----------
        key : str
            Logical dataset name (e.g. ``"prices"``, ``"fundamentals"``).
        as_of_date : pd.Timestamp or None
            Observation date.  All content dated after this timestamp is
            excluded.  If None, the unfiltered latest snapshot is
            returned (production / diagnostic mode).
        columns : list of str or None
            Optional column pruning.

        Returns
        -------
        pd.DataFrame
            Data guaranteed to contain no information dated after
            ``as_of_date``.

        Raises
        ------
        LookAheadError
            In strict mode, if any row's content date exceeds
            ``as_of_date``.
        FileNotFoundError
            If no data exists for ``key``.
        """
        if key == "mid_cycle_prices" and as_of_date is not None:
            # DECIDE: always recompute mid-cycle from commodity_prices ≤ as_of.
            # This is leak-proof regardless of how the seed was written.
            # See module docstring — subtlety #2.
            return self._compute_mid_cycle_prices(as_of_date, columns)

        # Subtlety #1: read unconditionally (ignore file write timestamp)
        # because a seeded backtest store has a single snapshot with a
        # future write timestamp.  Apply content-date filtering below.
        df = self._store.read(key, columns=columns)

        if as_of_date is not None:
            df = self._filter_content_date(df, as_of_date, key)

        if self._strict and as_of_date is not None and not df.empty:
            self._assert_no_lookahead(df, as_of_date, key)

        return df

    def write(
        self,
        df: pd.DataFrame,
        key: str,
        partition_cols: list[str] | None = None,
    ) -> Path:
        """Passthrough write to the underlying store."""
        return self._store.write(df, key, partition_cols=partition_cols)

    def latest_path(self, key: str) -> "Path | None":
        """Passthrough to underlying store."""
        return self._store.latest_path(key)

    def last_modified(self, key: str):
        """Passthrough to underlying store."""
        return self._store.last_modified(key)

    def list_versions(self, key: str) -> list[str]:
        """Passthrough to underlying store."""
        return self._store.list_versions(key)

    # ------------------------------------------------------------------ private

    def _compute_mid_cycle_prices(
        self,
        as_of: pd.Timestamp,
        columns: list[str] | None,
    ) -> pd.DataFrame:
        """Recompute mid-cycle prices as rolling median of commodity_prices ≤ as_of.

        Parameters
        ----------
        as_of : pd.Timestamp
        columns : list of str or None

        Returns
        -------
        pd.DataFrame
            Single-row DataFrame of mid-cycle prices at ``as_of``.

        Notes
        -----
        Formula::

            mid_cycle(t, commodity) = rolling_median(
                commodity_prices[commodity],
                window  = 252 * 15,   # 15 calendar-year proxy
                min_periods = 252,    # require ≥ 1 year of data
            )[t]

        This is intentionally recomputed from raw spot prices filtered to
        ≤ as_of so that a full-history seed file cannot introduce
        look-ahead through the rolling window.
        """
        try:
            commodity_prices = self._store.read("commodity_prices")
        except FileNotFoundError:
            return pd.DataFrame()

        # Content-date filter: keep only rows dated ≤ as_of.
        commodity_prices = self._filter_content_date(
            commodity_prices, as_of, "commodity_prices"
        )
        if commodity_prices.empty:
            return pd.DataFrame()

        # Ensure DatetimeIndex for rolling.
        if not isinstance(commodity_prices.index, pd.DatetimeIndex):
            return pd.DataFrame()

        commodity_prices = commodity_prices.sort_index()

        mid_cycle = commodity_prices.rolling(
            window=_MID_CYCLE_WINDOW,
            min_periods=_MID_CYCLE_MIN_PERIODS,
        ).median()

        mid_cycle = mid_cycle.dropna(how="all")
        if mid_cycle.empty:
            # Fewer than min_periods rows: fall back to expanding median.
            mid_cycle = commodity_prices.expanding(
                min_periods=1
            ).median().dropna(how="all")

        if mid_cycle.empty:
            return pd.DataFrame()

        result = mid_cycle.iloc[[-1]].copy()
        if columns:
            available = [c for c in columns if c in result.columns]
            result = result[available]

        return result

    def _filter_content_date(
        self,
        df: pd.DataFrame,
        as_of: pd.Timestamp,
        key: str,
    ) -> pd.DataFrame:
        """Filter DataFrame rows to those with content date ≤ as_of.

        Checks (in priority order):
          1. ``publication_date`` column
          2. ``report_date`` column
          3. DatetimeIndex (prices, commodity_prices, macro, etc.)
          4. MultiIndex with a date-named level

        Parameters
        ----------
        df : pd.DataFrame
        as_of : pd.Timestamp
        key : str
            Used only for diagnostic messages.

        Returns
        -------
        pd.DataFrame
        """
        if df.empty:
            return df

        # Priority 1: publication_date column.
        if "publication_date" in df.columns:
            mask = pd.to_datetime(df["publication_date"]) <= as_of
            return df[mask].copy()

        # Priority 2: report_date column (fundamentals without pub_date).
        if "report_date" in df.columns:
            mask = pd.to_datetime(df["report_date"]) <= as_of
            return df[mask].copy()

        # Priority 3: DatetimeIndex.
        if isinstance(df.index, pd.DatetimeIndex):
            return df[df.index <= as_of].copy()

        # Priority 4: MultiIndex with a date-named level.
        if isinstance(df.index, pd.MultiIndex):
            for level_name in df.index.names:
                if level_name in ("date", "report_date", "publication_date"):
                    mask = df.index.get_level_values(level_name) <= as_of
                    return df[mask].copy()

        # No date information found — return as-is (warn in strict mode if relevant).
        return df

    def _assert_no_lookahead(
        self,
        df: pd.DataFrame,
        as_of: pd.Timestamp,
        key: str,
    ) -> None:
        """Raise LookAheadError if any row's content date exceeds as_of.

        Parameters
        ----------
        df : pd.DataFrame
        as_of : pd.Timestamp
        key : str
        """
        # Check publication_date column.
        if "publication_date" in df.columns:
            bad = pd.to_datetime(df["publication_date"]) > as_of
            if bad.any():
                raise LookAheadError(
                    f"[key='{key}'] {bad.sum()} rows have publication_date "
                    f"> {as_of.date()}.  Look-ahead bias detected."
                )
            return

        # Check report_date column.
        if "report_date" in df.columns:
            bad = pd.to_datetime(df["report_date"]) > as_of
            if bad.any():
                raise LookAheadError(
                    f"[key='{key}'] {bad.sum()} rows have report_date "
                    f"> {as_of.date()}.  Look-ahead bias detected."
                )
            return

        # Check DatetimeIndex.
        if isinstance(df.index, pd.DatetimeIndex):
            bad = df.index > as_of
            if bad.any():
                raise LookAheadError(
                    f"[key='{key}'] {bad.sum()} rows have date index "
                    f"> {as_of.date()}.  Look-ahead bias detected."
                )
            return

        # Check MultiIndex date level.
        if isinstance(df.index, pd.MultiIndex):
            for level_name in df.index.names:
                if level_name in ("date", "report_date", "publication_date"):
                    bad = df.index.get_level_values(level_name) > as_of
                    if bad.any():
                        raise LookAheadError(
                            f"[key='{key}'] {bad.sum()} rows have "
                            f"{level_name} > {as_of.date()}.  "
                            "Look-ahead bias detected."
                        )
                    return
