"""
World Bank commodity price ingestor (Pink Sheet).

Sources
-------
* **World Bank Data API** (primary, free, no key) — JSON endpoint returning
  monthly commodity prices in nominal USD.
* **Local Pink Sheet Excel** (fallback) — the World Bank publishes a
  monthly Excel file; if the user has downloaded it manually, this loader
  can parse it directly.

Commodities covered
-------------------
The World Bank uses the following indicator codes for the Pink Sheet:

    PCOPPER_USD   Copper ($/mt)
    PGOLD_USD     Gold ($/troy oz)
    PIORECR_USD   Iron Ore, cfr spot ($/dmt)
    PZINC_USD     Zinc ($/mt)
    PNICK_USD     Nickel ($/mt)
    PSILVER_USD   Silver (¢/troy oz) — loader converts to $/oz
    PALUM_USD     Aluminium ($/mt)
    PLEAD_USD     Lead ($/mt)
    PCOALSA_USD   Coal, South African ($/mt) — macro proxy

Outputs
-------
* ``data/processed/mid_cycle_prices/`` — monthly nominal + real (CPI-
  deflated) prices + trailing-15yr median + AISC-floor-anchored mid-cycle
  reference. Spec §4.4.
* ``data/processed/commodity_prices/`` — daily/monthly spot prices for
  use in the regime classifier.

Spec reference: mining_quantamental_system.md §4.4 and §9.1.
"""

from __future__ import annotations

import io
import time
import warnings
from datetime import date
from pathlib import Path
from typing import Final

import pandas as pd
import requests

from mining_quant.utils.audit_log import AuditLog
from mining_quant.utils.parquet_store import ParquetStore
from mining_quant.utils.validators import validate_columns_present

from .base import BaseIngestor


# World Bank Data API — commodity price series.
_WB_API_BASE: Final[str] = "https://api.worldbank.org/v2/country/WLD/indicator"
_WB_SERIES: Final[dict[str, str]] = {
    "copper":     "PCOPPER_USD",
    "gold":       "PGOLD_USD",
    "iron_ore":   "PIORECR_USD",
    "zinc":       "PZINC_USD",
    "nickel":     "PNICK_USD",
    "silver":     "PSILVER_USD",   # ¢/troy oz — converted to $/oz below
    "aluminium":  "PALUM_USD",
    "lead":       "PLEAD_USD",
    "coal":       "PCOALSA_USD",   # macro proxy
}

# Unit conversions applied after fetch.
_UNIT_CONVERSIONS: Final[dict[str, float]] = {
    "silver": 0.01,   # ¢/troy oz → $/troy oz
}

_PARQUET_KEY_SPOT    = "commodity_prices"
_PARQUET_KEY_MIDCYC  = "mid_cycle_prices"
_WB_API_TIMEOUT_S    = 20
_WB_API_SLEEP_S      = 0.5        # courtesy delay between indicator calls


class WorldBankLoader(BaseIngestor):
    """Fetch and process World Bank Pink Sheet commodity prices.

    Parameters
    ----------
    store : ParquetStore
    audit_log : AuditLog
    cpi_series : pd.Series or None
        Monthly CPI (all-urban, index) for real-price deflation. If None,
        mid-cycle prices are computed from nominal prices directly; a
        UserWarning is emitted. Pass FRED ``CPIAUCSL`` series for correct
        behaviour.
    series_map : dict or None
        Override the default ``_WB_SERIES`` mapping.
    aisc_p75 : dict or None
        Mapping of commodity → 75th-percentile global AISC in commodity
        units. Used as a floor for mid-cycle prices (spec §4.4). If None,
        no AISC floor is applied.
    """

    def __init__(
        self,
        store: ParquetStore,
        audit_log: AuditLog,
        cpi_series: pd.Series | None = None,
        series_map: dict[str, str] | None = None,
        aisc_p75: dict[str, float] | None = None,
    ) -> None:
        super().__init__(store, audit_log)
        self._cpi = cpi_series
        self._series_map = series_map or _WB_SERIES
        self._aisc_p75 = aisc_p75 or {}

    # =================================================================== public

    def fetch(
        self,
        start_year: int = 2000,
        **kwargs: object,
    ) -> pd.DataFrame:
        """Pull all commodity series from the World Bank API.

        Parameters
        ----------
        start_year : int
            Earliest year to request. Default 2000 (gives 15+ years for the
            rolling-median computation).

        Returns
        -------
        pd.DataFrame
            Wide DataFrame with a monthly DatetimeIndex and one column per
            commodity. Prices are in their raw World Bank units, then
            unit-converted (see ``_UNIT_CONVERSIONS``).
        """
        frames: dict[str, pd.Series] = {}
        for name, indicator in self._series_map.items():
            series = self._fetch_indicator(indicator, start_year=start_year)
            if series is not None and not series.empty:
                factor = _UNIT_CONVERSIONS.get(name, 1.0)
                frames[name] = series * factor
            time.sleep(_WB_API_SLEEP_S)

        if not frames:
            return pd.DataFrame()

        df = pd.DataFrame(frames)
        df.index.name = "date"
        df = df.sort_index()
        return df

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate commodity price DataFrame.

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        pd.DataFrame
        """
        if df.empty:
            return df
        for required in ("copper", "gold"):
            if required not in df.columns:
                warnings.warn(
                    f"World Bank: '{required}' series missing from fetched data.",
                    UserWarning, stacklevel=2,
                )
        # Drop rows where ALL commodities are NaN.
        return df.dropna(how="all")

    def _persist(self, df: pd.DataFrame) -> Path:
        return self._store.write(df, key=_PARQUET_KEY_SPOT)

    def load_from_excel(self, filepath: Path) -> pd.DataFrame:
        """Parse a locally downloaded World Bank Pink Sheet Excel.

        Parameters
        ----------
        filepath : Path
            Path to the Pink Sheet ``.xlsx`` file. The loader is designed
            for the standard layout produced by the World Bank (the
            "Monthly Prices" sheet with commodities as columns and dates
            as rows). Column-name matching is fuzzy.

        Returns
        -------
        pd.DataFrame
            Wide DataFrame with a monthly DatetimeIndex; same schema as
            ``fetch()`` output.

        Notes
        -----
        If the Excel layout changes, inspect the sheet manually and
        adjust the column-mapping logic below.
        """
        xls = pd.read_excel(filepath, sheet_name=None, header=None)

        # The Pink Sheet usually has a sheet named "Monthly Prices" or similar.
        target_sheet = next(
            (s for s in xls if "monthly" in s.lower() or "price" in s.lower()),
            list(xls.keys())[0],
        )
        raw = xls[target_sheet]

        # Find the header row (typically contains "Commodity" and a date).
        header_row = _find_header_row(raw, ["Commodity", "copper", "Copper", "DATE"])
        df = pd.read_excel(filepath, sheet_name=target_sheet, skiprows=header_row)
        df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

        # Transpose so dates become the index.
        date_col = next(
            (c for c in df.columns if "date" in c or "period" in c), None
        )
        if date_col is None:
            raise ValueError(
                "Cannot find a date column in the Pink Sheet. "
                f"Found: {df.columns.tolist()}"
            )
        df = df.set_index(date_col)
        df.index = pd.to_datetime(df.index, errors="coerce")
        df = df[df.index.notna()].sort_index()

        # Map column names to our internal commodity names.
        name_map: dict[str, str] = {
            "copper": "copper", "cu": "copper",
            "gold": "gold", "au": "gold",
            "iron_ore": "iron_ore", "iron ore": "iron_ore",
            "zinc": "zinc", "zn": "zinc",
            "nickel": "nickel", "ni": "nickel",
            "silver": "silver", "ag": "silver",
            "aluminium": "aluminium", "aluminum": "aluminium",
            "lead": "lead", "pb": "lead",
            "coal": "coal",
        }
        rename: dict[str, str] = {}
        for col in df.columns:
            for pattern, canonical in name_map.items():
                if pattern in col:
                    rename[col] = canonical
                    break
        df = df.rename(columns=rename)

        # Apply unit conversions.
        for name, factor in _UNIT_CONVERSIONS.items():
            if name in df.columns:
                df[name] = df[name] * factor

        df.index.name = "date"
        return df.dropna(how="all")

    # ================================================================= derived

    def compute_mid_cycle_prices(
        self,
        nominal_df: pd.DataFrame,
        window_years: int = 15,
    ) -> pd.DataFrame:
        """Compute mid-cycle reference prices (spec §4.4).

        For each commodity and each date, the mid-cycle price is::

            mid_cycle = max(
                real_price_15yr_median,
                aisc_p75   # if provided for this commodity
            )

        Parameters
        ----------
        nominal_df : pd.DataFrame
            Monthly nominal prices (output of ``fetch()``).
        window_years : int
            Rolling window in years for the median computation. Default 15.

        Returns
        -------
        pd.DataFrame
            Columns: one mid-cycle price per commodity.
            Index: monthly DatetimeIndex (same as ``nominal_df``).
        """
        real_df = self._deflate_to_real(nominal_df)
        window = window_years * 12   # months

        mid = pd.DataFrame(index=real_df.index)
        for col in real_df.columns:
            rolling_median = real_df[col].rolling(window=window, min_periods=60).median()
            floor = self._aisc_p75.get(col, 0.0)
            mid[col] = rolling_median.clip(lower=floor)

        mid.index.name = "date"
        return mid

    def _deflate_to_real(self, nominal_df: pd.DataFrame) -> pd.DataFrame:
        """Deflate nominal prices to real prices using CPI.

        Parameters
        ----------
        nominal_df : pd.DataFrame

        Returns
        -------
        pd.DataFrame
            Prices in real (current-date) USD. If no CPI is provided,
            returns nominal prices with a warning.
        """
        if self._cpi is None:
            warnings.warn(
                "No CPI series provided; mid-cycle prices will be computed "
                "from nominal prices. Pass FRED 'CPIAUCSL' for real prices.",
                UserWarning, stacklevel=2,
            )
            return nominal_df.copy()

        cpi = self._cpi.resample("MS").last().ffill()
        latest_cpi = float(cpi.iloc[-1])

        real = nominal_df.copy()
        for col in nominal_df.columns:
            aligned_cpi = cpi.reindex(nominal_df.index, method="ffill")
            real[col] = nominal_df[col] * (latest_cpi / aligned_cpi)

        return real

    # ================================================================ API call

    @staticmethod
    def _fetch_indicator(
        indicator: str, start_year: int = 2000
    ) -> pd.Series | None:
        """Fetch a single indicator from the World Bank Data API.

        Parameters
        ----------
        indicator : str
            World Bank series code (e.g. ``"PCOPPER_USD"``).
        start_year : int

        Returns
        -------
        pd.Series or None
            Monthly series indexed by date. None on failure.

        Notes
        -----
        The World Bank API paginates at 1000 records by default. We use
        ``per_page=600`` which covers 50 years of monthly data in one call.
        """
        url = (
            f"{_WB_API_BASE}/{indicator}"
            f"?format=json&per_page=600&mrv=600&frequency=M"
            f"&date={start_year}:2100"
        )
        try:
            resp = requests.get(url, timeout=_WB_API_TIMEOUT_S)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            warnings.warn(
                f"World Bank API call failed for {indicator}: {exc}",
                UserWarning, stacklevel=3,
            )
            return None

        # WB API returns [metadata_dict, [records]] or [[metadata], [records]]
        if not isinstance(payload, list) or len(payload) < 2:
            warnings.warn(
                f"Unexpected World Bank API response format for {indicator}.",
                UserWarning, stacklevel=3,
            )
            return None

        records = payload[1]
        if not records:
            return None

        rows: list[tuple[str, float]] = []
        for rec in records:
            if not isinstance(rec, dict):
                continue
            date_str = rec.get("date")  # e.g. "2024M01"
            value = rec.get("value")
            if date_str and value is not None:
                try:
                    parsed = _parse_wb_date(date_str)
                    rows.append((parsed, float(value)))
                except (ValueError, TypeError):
                    continue

        if not rows:
            return None

        s = pd.Series(
            {d: v for d, v in rows}, name=indicator, dtype=float
        )
        s.index = pd.to_datetime(s.index)
        return s.sort_index()


# ================================================================= helpers


def _parse_wb_date(date_str: str) -> str:
    """Convert World Bank date string to ISO format.

    Parameters
    ----------
    date_str : str
        World Bank monthly format: ``"2024M01"`` → ``"2024-01-01"``.
        Annual format: ``"2024"`` → ``"2024-01-01"``.

    Returns
    -------
    str
        ISO-8601 date string.
    """
    if "M" in date_str:
        year, month = date_str.split("M")
        return f"{year}-{int(month):02d}-01"
    return f"{date_str.strip()}-01-01"


def _find_header_row(raw: pd.DataFrame, keywords: list[str]) -> int:
    """Scan rows to find the header row of an Excel sheet."""
    for i, row in raw.iterrows():
        if any(
            any(kw.lower() in str(cell).lower() for kw in keywords)
            for cell in row
        ):
            return int(i)
    return 0
