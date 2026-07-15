"""
Macro data ingestor — FRED API for rates, DXY, PMI proxies.

Series fetched:
    DFII10   — 10-Year Treasury Inflation-Indexed Security (real rate)
    T10YIE   — 10-Year Breakeven Inflation Rate
    DTWEXBGS — Nominal Broad U.S. Dollar Index (DXY proxy)
    VIXCLS   — CBOE Volatility Index (VIX)
    BAMLH0A0HYM2 — ICE BofA US High Yield Index Option-Adjusted Spread
    BAMLC0A0CM   — ICE BofA US Corporate Master OAS (IG spread)
    MANEMP   — All Employees: Manufacturing (PMI proxy; use ISM if available)

Output: processed/macro.parquet — date-indexed, one column per series.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mining_quant.utils.audit_log import AuditLog
from mining_quant.utils.parquet_store import ParquetStore

from .base import BaseIngestor

_PARQUET_KEY = "macro"

# Default FRED series to pull.
DEFAULT_FRED_SERIES: dict[str, str] = {
    "real_rate_10y": "DFII10",
    "breakeven_inflation_10y": "T10YIE",
    "dxy_nominal": "DTWEXBGS",
    "vix": "VIXCLS",
    "hy_spread": "BAMLH0A0HYM2",
    "ig_spread": "BAMLC0A0CM",
    "mfg_employment": "MANEMP",   # ISM PMI proxy
}


class MacroLoader(BaseIngestor):
    """Fetch macro series from the FRED API.

    Parameters
    ----------
    store : ParquetStore
    audit_log : AuditLog
    fred_api_key : str
        FRED API key. Obtain from https://fred.stlouisfed.org/docs/api/api_key.html
    series_map : dict or None
        Mapping of local column name → FRED series ID.
        Defaults to ``DEFAULT_FRED_SERIES``.
    """

    def __init__(
        self,
        store: ParquetStore,
        audit_log: AuditLog,
        fred_api_key: str,
        series_map: dict[str, str] | None = None,
    ) -> None:
        super().__init__(store, audit_log)
        self._fred_api_key = fred_api_key
        self._series_map = series_map or DEFAULT_FRED_SERIES

    def fetch(
        self,
        start_date: str = "2015-01-01",
        end_date: str | None = None,
        **kwargs: object,
    ) -> pd.DataFrame:
        """Download all FRED macro series.

        Parameters
        ----------
        start_date : str
        end_date : str or None

        Returns
        -------
        pd.DataFrame
            Date-indexed; one column per series.
        """
        try:
            from fredapi import Fred
        except ImportError as exc:
            raise ImportError(
                "fredapi is required for macro data. "
                "Install with: pip install fredapi"
            ) from exc

        fred = Fred(api_key=self._fred_api_key)
        frames: dict[str, pd.Series] = {}

        for col_name, series_id in self._series_map.items():
            try:
                s = fred.get_series(series_id, observation_start=start_date)
                if end_date:
                    s = s[:end_date]
                frames[col_name] = s
            except Exception as exc:
                import warnings
                warnings.warn(
                    f"Could not fetch FRED series {series_id}: {exc}",
                    UserWarning,
                    stacklevel=2,
                )

        if not frames:
            return pd.DataFrame()

        df = pd.DataFrame(frames)
        df.index.name = "date"
        return df

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate macro DataFrame.

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        pd.DataFrame
        """
        if df.empty:
            return df
        df = df.sort_index()
        return df

    def _persist(self, df: pd.DataFrame) -> Path:
        return self._store.write(df, key=_PARQUET_KEY)

    def compute_real_rate(
        self,
        df: pd.DataFrame,
        nominal_col: str = "nominal_rate_10y",
        inflation_col: str = "breakeven_inflation_10y",
    ) -> pd.Series:
        """Compute the implied real rate as nominal minus breakeven inflation.

        Parameters
        ----------
        df : pd.DataFrame
            Macro DataFrame; must contain ``nominal_col`` and ``inflation_col``.
        nominal_col : str
        inflation_col : str

        Returns
        -------
        pd.Series
            Real rate series; index = date.

        Notes
        -----
        If ``real_rate_10y`` is already available directly from FRED (``DFII10``),
        prefer that over this derived series.
        """
        return df[nominal_col] - df[inflation_col]
