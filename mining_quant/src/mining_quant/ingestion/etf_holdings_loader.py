"""
ETF holdings ingestor — iShares (PICK) and VanEck (XME, MNRS) CSV parsers.

ETF constituent weights are downloaded monthly from issuer websites and
dropped as CSV files in ``data/raw/etf_holdings/``.

Output: processed/etf_holdings.parquet — MultiIndex (etf, date, ticker).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mining_quant.utils.audit_log import AuditLog
from mining_quant.utils.parquet_store import ParquetStore
from mining_quant.utils.validators import validate_columns_present

from .base import BaseIngestor

_PARQUET_KEY = "etf_holdings"


class ETFHoldingsLoader(BaseIngestor):
    """Load and normalise ETF holdings CSV files.

    Parameters
    ----------
    store : ParquetStore
    audit_log : AuditLog
    raw_dir : Path
        Directory containing ETF CSV files.
    universe_tickers : list of str
        Canonical ticker set; holdings are filtered to this universe.

    Notes
    -----
    Expected file names:
        * ``etf_holdings/PICK_{YYYYMM}.csv``  — iShares MSCI Global Metals & Mining
        * ``etf_holdings/XME_{YYYYMM}.csv``   — SPDR S&P Metals & Mining
        * ``etf_holdings/MNRS_{YYYYMM}.csv``  — Sprott Junior Gold Miners
    """

    def __init__(
        self,
        store: ParquetStore,
        audit_log: AuditLog,
        raw_dir: Path,
        universe_tickers: list[str] | None = None,
    ) -> None:
        super().__init__(store, audit_log)
        self._raw_dir = Path(raw_dir)
        self._universe_tickers = set(universe_tickers or [])

    def fetch(self, **kwargs: object) -> pd.DataFrame:
        """Scan raw_dir for all ETF CSVs and load them all.

        Returns
        -------
        pd.DataFrame
            Long DataFrame with columns: etf, date, ticker, weight.
        """
        etf_dir = self._raw_dir / "etf_holdings"
        if not etf_dir.exists():
            return pd.DataFrame(columns=["etf", "date", "ticker", "weight"])

        frames: list[pd.DataFrame] = []
        for filepath in sorted(etf_dir.glob("*.csv")):
            etf_name = filepath.stem.split("_")[0].upper()
            try:
                if etf_name == "PICK":
                    df = self.parse_ishares_csv(filepath, etf_name=etf_name)
                else:
                    df = self.parse_vaneck_csv(filepath, etf_name=etf_name)
                frames.append(df)
            except Exception as exc:
                import warnings
                warnings.warn(
                    f"Could not parse {filepath.name}: {exc}",
                    UserWarning,
                    stacklevel=2,
                )

        if not frames:
            return pd.DataFrame(columns=["etf", "date", "ticker", "weight"])

        combined = pd.concat(frames, ignore_index=True)
        return combined

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        validate_columns_present(
            df, ["etf", "date", "ticker", "weight"], label="ETFHoldings"
        )
        df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
        df = df.dropna(subset=["weight"])
        return df

    def _persist(self, df: pd.DataFrame) -> Path:
        return self._store.write(df, key=_PARQUET_KEY)

    # ------------------------------------------------------------------ parsers

    def parse_ishares_csv(
        self, filepath: Path, etf_name: str = "PICK"
    ) -> pd.DataFrame:
        """Parse an iShares holdings CSV.

        Parameters
        ----------
        filepath : Path
        etf_name : str

        Returns
        -------
        pd.DataFrame
            Columns: etf, date, ticker, weight.

        Notes
        -----
        iShares CSVs typically have a variable number of header rows with
        metadata (fund name, date, etc.) before the actual holdings table.
        We detect the header row by looking for "Ticker" or "Name".
        """
        raw = pd.read_csv(filepath, header=None)
        header_row = self._find_header_row(raw, ["Ticker", "Name", "ISIN"])
        df = pd.read_csv(filepath, skiprows=header_row)
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

        # Map ticker column (iShares uses "ticker" directly).
        ticker_col = next(
            (c for c in df.columns if "ticker" in c or "symbol" in c), None
        )
        weight_col = next(
            (c for c in df.columns if "weight" in c), None
        )

        if ticker_col is None or weight_col is None:
            raise ValueError(
                f"Cannot locate ticker/weight columns in {filepath.name}. "
                f"Found: {df.columns.tolist()}"
            )

        date_str = self._extract_date_from_filename(filepath.stem)

        result = pd.DataFrame(
            {
                "etf": etf_name,
                "date": pd.to_datetime(date_str),
                "ticker": df[ticker_col].astype(str).str.strip(),
                "weight": pd.to_numeric(
                    df[weight_col].astype(str).str.replace("%", "").str.strip(),
                    errors="coerce",
                ) / 100.0,
            }
        )
        return self._filter_to_universe(result)

    def parse_vaneck_csv(
        self, filepath: Path, etf_name: str = "XME"
    ) -> pd.DataFrame:
        """Parse a VanEck holdings CSV.

        Parameters
        ----------
        filepath : Path
        etf_name : str

        Returns
        -------
        pd.DataFrame
            Columns: etf, date, ticker, weight.
        """
        df = pd.read_csv(filepath)
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

        ticker_col = next(
            (c for c in df.columns if c in ("ticker", "symbol", "holding")),
            None,
        )
        weight_col = next(
            (c for c in df.columns if "weight" in c or "%" in c), None
        )

        if ticker_col is None or weight_col is None:
            raise ValueError(
                f"Cannot locate ticker/weight columns in {filepath.name}. "
                f"Found: {df.columns.tolist()}"
            )

        date_str = self._extract_date_from_filename(filepath.stem)

        result = pd.DataFrame(
            {
                "etf": etf_name,
                "date": pd.to_datetime(date_str),
                "ticker": df[ticker_col].astype(str).str.strip(),
                "weight": pd.to_numeric(
                    df[weight_col].astype(str).str.replace("%", "").str.strip(),
                    errors="coerce",
                ) / 100.0,
            }
        )
        return self._filter_to_universe(result)

    def compute_etf_weights(
        self, holdings_df: pd.DataFrame
    ) -> dict[str, pd.Series]:
        """Pivot holdings into per-ETF weight Series.

        Parameters
        ----------
        holdings_df : pd.DataFrame
            Output of ``fetch()`` with columns etf, date, ticker, weight.

        Returns
        -------
        dict[str, pd.Series]
            Mapping ETF name → pd.Series(weight, index=ticker).
            Uses the most recent available holdings date for each ETF.
        """
        result: dict[str, pd.Series] = {}
        for etf_name, group in holdings_df.groupby("etf"):
            latest_date = group["date"].max()
            latest = group[group["date"] == latest_date]
            weights = latest.set_index("ticker")["weight"]
            result[str(etf_name)] = weights
        return result

    # ------------------------------------------------------------------ helpers

    def _filter_to_universe(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._universe_tickers:
            return df
        return df[df["ticker"].isin(self._universe_tickers)]

    @staticmethod
    def _find_header_row(
        raw: pd.DataFrame, keywords: list[str]
    ) -> int:
        for i, row in raw.iterrows():
            if any(
                any(kw.lower() in str(cell).lower() for kw in keywords)
                for cell in row
            ):
                return int(i)  # type: ignore[return-value]
        return 0

    @staticmethod
    def _extract_date_from_filename(stem: str) -> str:
        """Extract a date string from a filename stem.

        Parameters
        ----------
        stem : str
            Filename without extension (e.g. ``"PICK_202403"``).

        Returns
        -------
        str
            Date in ``YYYY-MM-DD`` format. Defaults to ``"2024-01-01"``
            if no recognisable date is found.
        """
        parts = stem.split("_")
        for part in parts:
            if len(part) == 8 and part.isdigit():
                return f"{part[:4]}-{part[4:6]}-{part[6:8]}"
            if len(part) == 6 and part.isdigit():
                return f"{part[:4]}-{part[4:6]}-01"
        return "2024-01-01"
