"""
LME inventory (warehouse stock) scraper — Westmetall mirror.

Primary source
--------------
Westmetall.com publishes LME warehouse-stock tables at:
    https://www.westmetall.com/en/markdaten.php?action=table&field=LME_{METAL}_stocks

Metals: Cu, Al, Ni, Zn, Pb, Sn.  Data is updated whenever LME publishes
(typically each trading day); a weekly scrape (Sunday job) is sufficient.

Fallback
--------
If the web scrape fails for any metal, the loader looks for a manually
maintained CSV at ``data/raw/manual/lme_inventories.csv`` (see
``add_manual_data_guide.md`` for the expected format).

Output
------
``data/processed/lme_inventories.parquet``
    Long DataFrame with columns: date (DatetimeIndex), metal (str),
    stocks_tonnes (float).

Dependencies
------------
``pip install beautifulsoup4 lxml``  (lxml is the fastest HTML parser for
BeautifulSoup; html.parser is used as a fallback if lxml is not installed).

Spec reference: §4.6 (weekly corroboration), §9.1.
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

_WESTMETALL_BASE: Final[str] = (
    "https://www.westmetall.com/en/markdaten.php?action=table&field=LME_{metal}_stocks"
)
_METALS: Final[dict[str, str]] = {
    "Cu": "copper",
    "Al": "aluminium",
    "Ni": "nickel",
    "Zn": "zinc",
    "Pb": "lead",
    "Sn": "tin",
}
_PARQUET_KEY: Final[str] = "lme_inventories"
_REQUEST_TIMEOUT_S: Final[int] = 20
_SLEEP_BETWEEN_REQUESTS_S: Final[float] = 1.0
_MANUAL_CSV_NAME: Final[str] = "lme_inventories.csv"

_HEADERS: Final[dict[str, str]] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def _bs4_available() -> bool:
    try:
        import bs4  # noqa: F401
        return True
    except ImportError:
        return False


class LMEScraper(BaseIngestor):
    """Scrape LME warehouse-stock data from Westmetall.com.

    Parameters
    ----------
    store : ParquetStore
    audit_log : AuditLog
    raw_dir : Path
        Project raw-data root; manual fallback CSV is read from
        ``raw_dir/manual/lme_inventories.csv``.
    lookback_rows : int
        Maximum rows to keep per metal from the HTML table. Default 52
        (one year of weekly observations).
    """

    def __init__(
        self,
        store: ParquetStore,
        audit_log: AuditLog,
        raw_dir: Path,
        lookback_rows: int = 52,
    ) -> None:
        super().__init__(store, audit_log)
        self._raw_dir    = Path(raw_dir)
        self._lookback   = lookback_rows

    # ================================================================= public

    def fetch(self, **kwargs: object) -> pd.DataFrame:
        """Scrape Westmetall for all LME metals or load manual fallback.

        Returns
        -------
        pd.DataFrame
            Long format: columns = [date, metal, stocks_tonnes].
        """
        if not _bs4_available():
            warnings.warn(
                "beautifulsoup4 is not installed — LME scraper cannot run. "
                "Install with: pip install beautifulsoup4 lxml",
                UserWarning, stacklevel=2,
            )
            return self._load_manual_fallback()

        frames: list[pd.DataFrame] = []
        for metal_code, metal_name in _METALS.items():
            url = _WESTMETALL_BASE.format(metal=metal_code)
            try:
                df = self._scrape_metal(url, metal_name)
                if not df.empty:
                    frames.append(df)
            except Exception as exc:
                warnings.warn(
                    f"LMEScraper: failed to scrape {metal_name} ({url}): {exc}",
                    UserWarning, stacklevel=2,
                )
            time.sleep(_SLEEP_BETWEEN_REQUESTS_S)

        if not frames:
            warnings.warn(
                "LMEScraper: all web scrapes failed; loading manual fallback.",
                UserWarning, stacklevel=2,
            )
            return self._load_manual_fallback()

        combined = pd.concat(frames, ignore_index=True)
        # Merge in any manual data for metals not covered by the scrape.
        manual = self._load_manual_fallback()
        if not manual.empty:
            scraped_metals = set(combined["metal"].unique())
            extra = manual[~manual["metal"].isin(scraped_metals)]
            if not extra.empty:
                combined = pd.concat([combined, extra], ignore_index=True)

        return combined.sort_values(["metal", "date"])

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

    def _scrape_metal(self, url: str, metal_name: str) -> pd.DataFrame:
        """Fetch and parse one Westmetall stocks table.

        Parameters
        ----------
        url : str
        metal_name : str

        Returns
        -------
        pd.DataFrame
            Columns: date, metal, stocks_tonnes.
        """
        from bs4 import BeautifulSoup  # lazy import — checked above

        resp = requests.get(url, headers=_HEADERS, timeout=_REQUEST_TIMEOUT_S)
        resp.raise_for_status()

        parser = "lxml" if _lxml_available() else "html.parser"
        soup = BeautifulSoup(resp.text, parser)

        # Find the data table — Westmetall uses a single prominent table per page.
        tables = soup.find_all("table")
        if not tables:
            raise ValueError(f"No <table> found at {url}")

        # Pick the largest table (most rows) — usually the data one.
        target = max(tables, key=lambda t: len(t.find_all("tr")))
        rows = target.find_all("tr")

        records: list[dict] = []
        for row in rows:
            cells = [c.get_text(strip=True) for c in row.find_all(["td", "th"])]
            if len(cells) < 2:
                continue
            date_str, value_str = cells[0], cells[1]
            try:
                dt = pd.to_datetime(date_str, dayfirst=True, errors="raise")
                val = float(value_str.replace(",", "").replace(" ", ""))
                records.append({"date": dt, "metal": metal_name, "stocks_tonnes": val})
            except (ValueError, TypeError):
                continue  # header or non-data row

        df = pd.DataFrame(records)
        if df.empty:
            return df

        df = df.sort_values("date", ascending=False).head(self._lookback)
        return df.reset_index(drop=True)

    def _load_manual_fallback(self) -> pd.DataFrame:
        """Load manually maintained LME inventory CSV if present."""
        path = self._raw_dir / "manual" / _MANUAL_CSV_NAME
        if not path.exists():
            return pd.DataFrame(columns=["date", "metal", "stocks_tonnes"])
        try:
            df = pd.read_csv(path, parse_dates=["date"])
            df.columns = [c.strip().lower() for c in df.columns]
            required = {"date", "metal", "stocks_tonnes"}
            if not required.issubset(df.columns):
                warnings.warn(
                    f"Manual LME CSV {path} missing columns: "
                    f"{required - set(df.columns)}",
                    UserWarning, stacklevel=2,
                )
                return pd.DataFrame(columns=["date", "metal", "stocks_tonnes"])
            return df[["date", "metal", "stocks_tonnes"]].dropna()
        except Exception as exc:
            warnings.warn(f"Could not load manual LME CSV: {exc}", UserWarning, stacklevel=2)
            return pd.DataFrame(columns=["date", "metal", "stocks_tonnes"])


def _lxml_available() -> bool:
    try:
        import lxml  # noqa: F401
        return True
    except ImportError:
        return False
