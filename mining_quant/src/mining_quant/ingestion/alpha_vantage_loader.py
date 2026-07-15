"""
Alpha Vantage fundamentals ingestor — OVERVIEW endpoint.

Free-tier constraints
---------------------
Alpha Vantage's free tier allows 25 API calls per day.  With a 34-stock
universe this loader uses a rotating-batch strategy: each daily run refreshes
the ``N_per_run`` least-recently-updated tickers.  At 25 calls/day the full
universe cycles through in ~2 days.

The loader tracks last-update timestamps in
``data/processed/av_last_updated.json``.

Fields extracted from OVERVIEW
-------------------------------
market_cap, ev, ev_to_ebitda, pe_ratio, pb_ratio, ps_ratio_ttm,
dividend_yield, eps_diluted_ttm, forward_pe, shares_outstanding,
profit_margin, operating_margin_ttm, roattm, roettm,
52_week_high, 52_week_low.

These supplement FMP fundamentals and are particularly valuable for the
Value factor (EV/EBITDA cross-section) on days between FMP monthly pulls.

Configuration
-------------
Add to your ``.env`` (or Windows environment variables):

    ALPHA_VANTAGE_API_KEY=your_key_here

Registration (free): https://www.alphavantage.co/support/#api-key

Output
------
``data/processed/av_overview.parquet``
    Wide DataFrame indexed by ticker; one row per ticker, columns =
    extracted OVERVIEW fields + ``av_date`` (last fetch date).

Spec reference: §5.2 (Value factor inputs), §9.1.
"""

from __future__ import annotations

import json
import time
import warnings
from datetime import date, datetime
from pathlib import Path
from typing import Final

import pandas as pd
import requests

from mining_quant.utils.audit_log import AuditLog
from mining_quant.utils.parquet_store import ParquetStore

from .base import BaseIngestor

_AV_BASE: Final[str] = "https://www.alphavantage.co/query"
_PARQUET_KEY: Final[str] = "av_overview"
_LAST_UPDATED_FILE: Final[str] = "av_last_updated.json"
_REQUEST_TIMEOUT_S: Final[int] = 15
_SLEEP_BETWEEN_CALLS_S: Final[float] = 13.0  # stay well within 5 calls/min limit

# Fields to extract from the OVERVIEW response and their internal names.
_FIELD_MAP: Final[dict[str, str]] = {
    "MarketCapitalization":  "market_cap",
    "EBITDA":                "ebitda",
    "EVToEBITDA":            "ev_to_ebitda",
    "PERatio":               "pe_ratio",
    "PriceToBookRatio":      "pb_ratio",
    "PriceToSalesRatioTTM":  "ps_ratio_ttm",
    "DividendYield":         "dividend_yield",
    "DilutedEPSTTM":         "eps_diluted_ttm",
    "ForwardPE":             "forward_pe",
    "SharesOutstanding":     "shares_outstanding",
    "ProfitMargin":          "profit_margin",
    "OperatingMarginTTM":    "operating_margin_ttm",
    "ReturnOnAssetsTTM":     "roa_ttm",
    "ReturnOnEquityTTM":     "roe_ttm",
    "52WeekHigh":            "high_52w",
    "52WeekLow":             "low_52w",
    "AnalystTargetPrice":    "analyst_target_price",
}


class AlphaVantageLoader(BaseIngestor):
    """Fetch per-ticker fundamental overviews from Alpha Vantage.

    Parameters
    ----------
    store : ParquetStore
    audit_log : AuditLog
    api_key : str
        Alpha Vantage API key.
    raw_dir : Path
        Used only for placing the ``av_last_updated.json`` tracker.
    daily_limit : int
        Maximum API calls per run. Default 25 (free-tier ceiling).
    """

    def __init__(
        self,
        store: ParquetStore,
        audit_log: AuditLog,
        api_key: str,
        raw_dir: Path,
        daily_limit: int = 25,
    ) -> None:
        super().__init__(store, audit_log)
        self._api_key     = api_key
        self._raw_dir     = Path(raw_dir)
        self._daily_limit = daily_limit
        self._tracker_path = (
            self._store._base_dir / _LAST_UPDATED_FILE  # type: ignore[attr-defined]
            if hasattr(self._store, "_base_dir")
            else Path(raw_dir).parent / "processed" / _LAST_UPDATED_FILE
        )

    # ================================================================= public

    def fetch(self, tickers: list[str] | None = None, **kwargs: object) -> pd.DataFrame:
        """Fetch OVERVIEW for up to ``daily_limit`` least-recently-updated tickers.

        Parameters
        ----------
        tickers : list of str or None
            Full universe. Defaults to an empty list (nothing fetched).

        Returns
        -------
        pd.DataFrame
            Wide format indexed by ticker; columns = ``_FIELD_MAP`` values +
            ``av_date``.
        """
        if not tickers:
            return pd.DataFrame()

        batch = self._select_batch(tickers)
        if not batch:
            return pd.DataFrame()

        last_updated = self._load_tracker()
        rows: list[dict] = []

        for ticker in batch:
            rec = self._fetch_overview(ticker)
            if rec:
                rec["av_date"] = date.today().isoformat()
                rows.append(rec)
                last_updated[ticker] = date.today().isoformat()
            time.sleep(_SLEEP_BETWEEN_CALLS_S)

        self._save_tracker(last_updated)

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows).set_index("ticker")
        for col in df.columns:
            if col != "av_date":
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        return df  # numeric coercion already done in fetch

    def _persist(self, df: pd.DataFrame) -> Path:
        # Merge with existing overview data (upsert by ticker).
        try:
            existing = self._store.read(_PARQUET_KEY)
            existing = existing[~existing.index.isin(df.index)]
            df = pd.concat([existing, df])
        except FileNotFoundError:
            pass
        return self._store.write(df, key=_PARQUET_KEY)

    # ================================================================ private

    def _select_batch(self, tickers: list[str]) -> list[str]:
        """Pick the least-recently-updated tickers up to ``daily_limit``.

        Parameters
        ----------
        tickers : list of str

        Returns
        -------
        list of str
        """
        last_updated = self._load_tracker()
        never = [t for t in tickers if t not in last_updated]
        stale = sorted(
            [t for t in tickers if t in last_updated],
            key=lambda t: last_updated[t],
        )
        ordered = never + stale
        return ordered[: self._daily_limit]

    def _fetch_overview(self, ticker: str) -> dict | None:
        """Call Alpha Vantage OVERVIEW for one ticker.

        Parameters
        ----------
        ticker : str

        Returns
        -------
        dict or None
        """
        params = {
            "function": "OVERVIEW",
            "symbol":   ticker,
            "apikey":   self._api_key,
        }
        try:
            resp = requests.get(_AV_BASE, params=params, timeout=_REQUEST_TIMEOUT_S)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            warnings.warn(
                f"AlphaVantageLoader: request failed for {ticker}: {exc}",
                UserWarning, stacklevel=3,
            )
            return None

        if not data or "Symbol" not in data:
            if data and data.get("Note"):
                warnings.warn(
                    f"AlphaVantageLoader: rate-limit hit. Message: {data['Note']}",
                    UserWarning, stacklevel=3,
                )
            return None

        rec: dict = {"ticker": data.get("Symbol", ticker)}
        for av_field, internal in _FIELD_MAP.items():
            val = data.get(av_field, "None")
            rec[internal] = None if val in ("None", "", "-") else val

        return rec

    # ================================================================ tracker

    def _load_tracker(self) -> dict[str, str]:
        if self._tracker_path.exists():
            try:
                return json.loads(self._tracker_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def _save_tracker(self, data: dict[str, str]) -> None:
        self._tracker_path.parent.mkdir(parents=True, exist_ok=True)
        self._tracker_path.write_text(
            json.dumps(data, indent=2), encoding="utf-8"
        )
