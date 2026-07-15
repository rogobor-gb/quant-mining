"""
SHFE warehouse-stock scraper.

Primary source
--------------
The Shanghai Futures Exchange publishes daily market data (including warehouse
receipts / 仓单) as a JSON endpoint:

    http://www.shfe.com.cn/data/dailydata/kx/kxYYYYMMDD.dat

The scraper tries the last 5 business days in reverse order and uses the most
recent available date.  The relevant field is ``WARRANTQUANT`` (warehouse
receipt quantity in lots).

Lot-to-tonne conversion
-----------------------
    Cu, Al, Zn, Pb : 5 MT per lot
    Ni, Sn         : 1 MT per lot

Fallback
--------
If the SHFE endpoint is unreachable or returns no useful data, the loader reads
from ``data/raw/manual/shfe_inventories.csv``.  Per the spec (§4.6), SHFE
inventory is corroboration-only — missing data emits a warning rather than
blocking the job.

Output
------
``data/processed/shfe_inventories.parquet``
    Long DataFrame: date (DatetimeIndex), metal (str), stocks_tonnes (float).

Spec reference: §4.6, §9.1.
"""

from __future__ import annotations

import time
import warnings
from datetime import date, timedelta
from pathlib import Path
from typing import Final

import pandas as pd
import requests

from mining_quant.utils.audit_log import AuditLog
from mining_quant.utils.parquet_store import ParquetStore

from .base import BaseIngestor

_SHFE_API_TMPL: Final[str] = (
    "http://www.shfe.com.cn/data/dailydata/kx/kx{date}.dat"
)
# Mapping: SHFE product ID → internal metal name
_PRODUCT_MAP: Final[dict[str, str]] = {
    "cu": "copper",
    "al": "aluminium",
    "zn": "zinc",
    "ni": "nickel",
    "pb": "lead",
    "sn": "tin",
    "au": "gold",
    "ag": "silver",
}
# Lot size in metric tonnes
_LOT_TO_TONNE: Final[dict[str, float]] = {
    "copper":    5.0,
    "aluminium": 5.0,
    "zinc":      5.0,
    "lead":      5.0,
    "nickel":    1.0,
    "tin":       1.0,
    "gold":      0.001,  # 1 kg/lot → 0.001 MT
    "silver":    0.015,  # 15 kg/lot → 0.015 MT
}

_PARQUET_KEY: Final[str] = "shfe_inventories"
_REQUEST_TIMEOUT_S: Final[int] = 15
_LOOKBACK_DAYS: Final[int] = 7      # days to look back for the latest trading day
_MANUAL_CSV_NAME: Final[str] = "shfe_inventories.csv"

_HEADERS: Final[dict[str, str]] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    ),
    "Referer": "http://www.shfe.com.cn/",
}


class SHFEScraper(BaseIngestor):
    """Fetch SHFE warehouse-stock data from the SHFE JSON API.

    Parameters
    ----------
    store : ParquetStore
    audit_log : AuditLog
    raw_dir : Path
        Project raw-data root; manual fallback CSV is read from
        ``raw_dir/manual/shfe_inventories.csv``.
    lookback_days : int
        Number of calendar days to search backwards for the most recent
        available trading-day file. Default 7.
    """

    def __init__(
        self,
        store: ParquetStore,
        audit_log: AuditLog,
        raw_dir: Path,
        lookback_days: int = _LOOKBACK_DAYS,
    ) -> None:
        super().__init__(store, audit_log)
        self._raw_dir     = Path(raw_dir)
        self._lookback    = lookback_days

    # ================================================================= public

    def fetch(self, **kwargs: object) -> pd.DataFrame:
        """Pull the most recent SHFE warehouse-stock snapshot.

        Returns
        -------
        pd.DataFrame
            Long format: columns = [date, metal, stocks_tonnes].
        """
        today = date.today()
        for offset in range(self._lookback):
            candidate = today - timedelta(days=offset)
            df = self._try_fetch_date(candidate)
            if df is not None and not df.empty:
                return df

        warnings.warn(
            "SHFEScraper: could not fetch data from SHFE API for the last "
            f"{self._lookback} days; loading manual fallback.",
            UserWarning, stacklevel=2,
        )
        return self._load_manual_fallback()

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        df["stocks_tonnes"] = pd.to_numeric(df["stocks_tonnes"], errors="coerce")
        df = df.dropna(subset=["date", "stocks_tonnes"])
        df["date"] = pd.to_datetime(df["date"])
        return df

    def _persist(self, df: pd.DataFrame) -> Path:
        return self._store.write(df, key=_PARQUET_KEY)

    # ================================================================ private

    def _try_fetch_date(self, d: date) -> pd.DataFrame | None:
        """Attempt to fetch and parse the SHFE JSON for date ``d``.

        Returns
        -------
        pd.DataFrame or None
            None if the request failed or the file doesn't exist for this date.
        """
        url = _SHFE_API_TMPL.format(date=d.strftime("%Y%m%d"))
        try:
            resp = requests.get(url, headers=_HEADERS, timeout=_REQUEST_TIMEOUT_S)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            payload = resp.json()
        except Exception:
            return None

        return self._parse_shfe_payload(payload, as_of=d)

    def _parse_shfe_payload(
        self, payload: dict, as_of: date
    ) -> pd.DataFrame | None:
        """Parse SHFE API JSON payload into a long DataFrame.

        Parameters
        ----------
        payload : dict
        as_of : date

        Returns
        -------
        pd.DataFrame or None
        """
        records_raw = payload.get("o_cursor") or payload.get("o_CURSOR") or []
        if not records_raw or not isinstance(records_raw, list):
            return None

        rows: list[dict] = []
        for rec in records_raw:
            if not isinstance(rec, dict):
                continue
            product_id = (
                rec.get("PRODUCTID") or rec.get("productid") or ""
            ).strip().lower()
            metal = _PRODUCT_MAP.get(product_id)
            if metal is None:
                continue

            warrant = (
                rec.get("WARRANTQUANT")
                or rec.get("warrantquant")
                or rec.get("WBFUNDINGPROPORTION")   # alt field name seen in some versions
            )
            if warrant is None:
                continue

            try:
                lots = float(warrant)
            except (TypeError, ValueError):
                continue

            tonnes = lots * _LOT_TO_TONNE.get(metal, 1.0)
            rows.append({
                "date":          pd.Timestamp(as_of),
                "metal":         metal,
                "stocks_lots":   lots,
                "stocks_tonnes": tonnes,
            })

        if not rows:
            return None

        return pd.DataFrame(rows)[["date", "metal", "stocks_tonnes"]]

    def _load_manual_fallback(self) -> pd.DataFrame:
        """Load manually maintained SHFE inventory CSV if present."""
        path = self._raw_dir / "manual" / _MANUAL_CSV_NAME
        if not path.exists():
            return pd.DataFrame(columns=["date", "metal", "stocks_tonnes"])
        try:
            df = pd.read_csv(path, parse_dates=["date"])
            df.columns = [c.strip().lower() for c in df.columns]
            required = {"date", "metal", "stocks_tonnes"}
            if not required.issubset(df.columns):
                warnings.warn(
                    f"Manual SHFE CSV {path} missing columns: "
                    f"{required - set(df.columns)}",
                    UserWarning, stacklevel=2,
                )
                return pd.DataFrame(columns=["date", "metal", "stocks_tonnes"])
            return df[["date", "metal", "stocks_tonnes"]].dropna()
        except Exception as exc:
            warnings.warn(
                f"Could not load manual SHFE CSV: {exc}", UserWarning, stacklevel=2
            )
            return pd.DataFrame(columns=["date", "metal", "stocks_tonnes"])
