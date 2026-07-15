"""
Fundamental data loader — ingests manually maintained CSV files.

Mining-specific data (AISC, reserves) cannot be automatically fetched
from any free source and must be maintained as structured CSV drops in
``data/raw/fundamentals/``.

Point-in-time discipline: all data is keyed by ``report_date`` and
forward-filled only up to the next available report date. This prevents
look-ahead bias in backtesting.

Expected CSV file formats
-------------------------
Each file maps to a dedicated loader method. Column names are normalised
to snake_case. Minimum required columns are documented per method.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mining_quant.utils.audit_log import AuditLog
from mining_quant.utils.parquet_store import ParquetStore
from mining_quant.utils.validators import (
    validate_columns_present,
    validate_no_future_data,
)

from .base import BaseIngestor

_PARQUET_KEY = "fundamentals"

# Default publication lag in calendar days when the filing date is absent.
# Quarterly: 60 days. Annual: 90 days.  Spec §9.3.
DEFAULT_QUARTERLY_LAG_DAYS: int = 60
DEFAULT_ANNUAL_LAG_DAYS: int = 90


class FundamentalLoader(BaseIngestor):
    """Load and merge all fundamental CSV data files.

    Parameters
    ----------
    store : ParquetStore
    audit_log : AuditLog
    raw_dir : Path
        Directory containing the fundamental CSV files.

    Notes
    -----
    Expected files (all in ``raw_dir``):

    * ``aisc.csv`` — AISC per ticker per reporting period
    * ``reserves.csv`` — reserve and resource estimates
    * ``production.csv`` — production volumes
    * ``income_statement.csv``
    * ``balance_sheet.csv``
    * ``cashflow.csv``
    """

    def __init__(
        self,
        store: ParquetStore,
        audit_log: AuditLog,
        raw_dir: Path,
    ) -> None:
        super().__init__(store, audit_log)
        self._raw_dir = Path(raw_dir)

    # ------------------------------------------------------------------ public

    def fetch(self, **kwargs: object) -> pd.DataFrame:
        """Load all CSV files and merge into a single wide DataFrame.

        Returns
        -------
        pd.DataFrame
            Point-in-time aligned fundamentals with columns from all
            source files. Indexed by ``(ticker, report_date)``.
        """
        return self.merge_fundamentals()

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate the merged fundamentals DataFrame.

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        pd.DataFrame
        """
        required = ["revenue", "ebitda", "net_income", "total_debt", "cash",
                    "net_debt", "cfo", "capex", "fcf"]
        # Only validate if these came through (files may be partial).
        present = [c for c in required if c in df.columns]
        if len(present) < 3:
            import warnings
            warnings.warn(
                "Fundamentals DataFrame is sparse — fewer than 3 key columns "
                "are present. Check CSV file contents.",
                UserWarning,
                stacklevel=2,
            )
        return df

    def _persist(self, df: pd.DataFrame) -> Path:
        return self._store.write(df, key=_PARQUET_KEY)

    def merge_fundamentals(
        self, as_of_date: pd.Timestamp | None = None
    ) -> pd.DataFrame:
        """Merge all fundamental CSV files into a single point-in-time DataFrame.

        Parameters
        ----------
        as_of_date : pd.Timestamp or None
            If provided, strips all data with report_date > as_of_date.
            Use this in backtesting to prevent look-ahead bias.

        Returns
        -------
        pd.DataFrame
            Wide DataFrame indexed by ``(ticker, report_date)``, one row
            per ticker per reporting period.
        """
        loaders = [
            ("income_statement.csv", self.load_income_statement),
            ("balance_sheet.csv", self.load_balance_sheet),
            ("cashflow.csv", self.load_cashflow),
            ("aisc.csv", self.load_aisc),
            ("reserves.csv", self.load_reserves),
            ("production.csv", self.load_production),
        ]

        frames: list[pd.DataFrame] = []
        for filename, loader_fn in loaders:
            filepath = self._raw_dir / filename
            if not filepath.exists():
                continue
            try:
                df = loader_fn(filepath)
                frames.append(df)
            except Exception as exc:
                import warnings
                warnings.warn(
                    f"Could not load {filename}: {exc}", UserWarning, stacklevel=2
                )

        if not frames:
            return pd.DataFrame()

        # Merge on (ticker, report_date).
        merged = frames[0]
        for frame in frames[1:]:
            merged = merged.merge(
                frame, on=["ticker", "report_date"], how="outer", suffixes=("", "_dup")
            )
            # Drop any duplicate columns introduced by suffix.
            dup_cols = [c for c in merged.columns if c.endswith("_dup")]
            merged = merged.drop(columns=dup_cols)

        merged = merged.sort_values(["ticker", "report_date"])

        # Ensure publication_date is present for PIT discipline (spec §9.3).
        # If the source CSV provided it, use it; otherwise derive from report_date
        # plus the default lag so downstream PITView filtering is conservative.
        if "publication_date" not in merged.columns:
            merged["publication_date"] = pd.NaT
        merged["publication_date"] = pd.to_datetime(
            merged["publication_date"], errors="coerce"
        )
        # Where publication_date is missing, impute report_date + lag.
        if "period" in merged.columns:
            annual_mask = merged["period"].str.upper().isin(["FY", "ANNUAL", "A"])
        else:
            annual_mask = pd.Series(False, index=merged.index)
        lag_days = annual_mask.map(
            {True: DEFAULT_ANNUAL_LAG_DAYS, False: DEFAULT_QUARTERLY_LAG_DAYS}
        ).fillna(DEFAULT_QUARTERLY_LAG_DAYS)
        missing_pub = merged["publication_date"].isna()
        merged.loc[missing_pub, "publication_date"] = (
            merged.loc[missing_pub, "report_date"]
            + pd.to_timedelta(lag_days[missing_pub], unit="D")
        )

        if as_of_date is not None:
            # PIT filter: use publication_date, not report_date.
            pub_mask = merged["publication_date"] <= as_of_date
            merged = merged[pub_mask]
            if merged.empty:
                import warnings
                warnings.warn(
                    f"No fundamentals available as of {as_of_date.date()} "
                    "(after PIT publication-date filter).",
                    UserWarning, stacklevel=2,
                )

        return merged.set_index(["ticker", "report_date"])

    # ------------------------------------------------------------------ loaders

    def load_aisc(self, filepath: Path) -> pd.DataFrame:
        """Load AISC data.

        Parameters
        ----------
        filepath : Path
            Path to ``aisc.csv``.

        Returns
        -------
        pd.DataFrame
            Columns: ticker, report_date, aisc_usd, aisc_unit
            (e.g. ``oz`` for gold, ``lb`` for copper).

        Notes
        -----
        Required CSV columns: ``ticker``, ``report_date``, ``aisc_usd``.
        Optional: ``aisc_unit`` (defaults to ``"oz"`` if absent).
        """
        df = self._read_csv(filepath)
        validate_columns_present(
            df, ["ticker", "report_date", "aisc_usd"], label="aisc.csv"
        )
        df["report_date"] = pd.to_datetime(df["report_date"])
        if "aisc_unit" not in df.columns:
            df["aisc_unit"] = "oz"
        df["aisc_usd"] = pd.to_numeric(df["aisc_usd"], errors="coerce")
        return df[["ticker", "report_date", "aisc_usd", "aisc_unit"]]

    def load_reserves(self, filepath: Path) -> pd.DataFrame:
        """Load reserve and resource estimates.

        Parameters
        ----------
        filepath : Path
            Path to ``reserves.csv``.

        Returns
        -------
        pd.DataFrame
            Columns: ticker, report_date, proven_moz, probable_moz,
            resource_moz, reserve_life_years.
        """
        df = self._read_csv(filepath)
        validate_columns_present(
            df, ["ticker", "report_date"], label="reserves.csv"
        )
        df["report_date"] = pd.to_datetime(df["report_date"])
        for col in ["proven_moz", "probable_moz", "resource_moz", "reserve_life_years"]:
            if col not in df.columns:
                df[col] = float("nan")
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df[["ticker", "report_date", "proven_moz", "probable_moz",
                   "resource_moz", "reserve_life_years"]]

    def load_production(self, filepath: Path) -> pd.DataFrame:
        """Load production volumes.

        Parameters
        ----------
        filepath : Path
            Path to ``production.csv``.

        Returns
        -------
        pd.DataFrame
            Columns: ticker, report_date, production_koz, production_guidance_koz.
        """
        df = self._read_csv(filepath)
        validate_columns_present(
            df, ["ticker", "report_date", "production_koz"], label="production.csv"
        )
        df["report_date"] = pd.to_datetime(df["report_date"])
        df["production_koz"] = pd.to_numeric(df["production_koz"], errors="coerce")
        if "production_guidance_koz" not in df.columns:
            df["production_guidance_koz"] = float("nan")
        df["production_guidance_koz"] = pd.to_numeric(
            df["production_guidance_koz"], errors="coerce"
        )
        return df[["ticker", "report_date", "production_koz",
                   "production_guidance_koz"]]

    def load_income_statement(self, filepath: Path) -> pd.DataFrame:
        """Load income statement data.

        Parameters
        ----------
        filepath : Path

        Returns
        -------
        pd.DataFrame
            Columns: ticker, report_date, revenue, ebitda, ebit, net_income,
            dda, eps_reported, eps_normalized.
        """
        df = self._read_csv(filepath)
        validate_columns_present(
            df, ["ticker", "report_date", "revenue", "ebitda", "net_income"],
            label="income_statement.csv",
        )
        df["report_date"] = pd.to_datetime(df["report_date"])
        numeric_cols = [
            "revenue", "ebitda", "ebit", "net_income", "dda",
            "eps_reported", "eps_normalized",
        ]
        for col in numeric_cols:
            if col not in df.columns:
                df[col] = float("nan")
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df[["ticker", "report_date"] + numeric_cols]

    def load_balance_sheet(self, filepath: Path) -> pd.DataFrame:
        """Load balance sheet data.

        Parameters
        ----------
        filepath : Path

        Returns
        -------
        pd.DataFrame
            Columns: ticker, report_date, total_debt, cash, net_debt,
            total_assets, equity, invested_capital, goodwill.
        """
        df = self._read_csv(filepath)
        validate_columns_present(
            df, ["ticker", "report_date", "total_debt", "cash"],
            label="balance_sheet.csv",
        )
        df["report_date"] = pd.to_datetime(df["report_date"])
        numeric_cols = [
            "total_debt", "cash", "net_debt", "total_assets",
            "equity", "invested_capital", "goodwill",
        ]
        for col in numeric_cols:
            if col not in df.columns:
                df[col] = float("nan")
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Derive net_debt if not provided.
        if df["net_debt"].isna().all():
            df["net_debt"] = df["total_debt"] - df["cash"]

        return df[["ticker", "report_date"] + numeric_cols]

    def load_cashflow(self, filepath: Path) -> pd.DataFrame:
        """Load cash flow statement data.

        Parameters
        ----------
        filepath : Path

        Returns
        -------
        pd.DataFrame
            Columns: ticker, report_date, cfo, capex, fcf, dividends_paid.
        """
        df = self._read_csv(filepath)
        validate_columns_present(
            df, ["ticker", "report_date", "cfo", "capex"],
            label="cashflow.csv",
        )
        df["report_date"] = pd.to_datetime(df["report_date"])
        numeric_cols = ["cfo", "capex", "fcf", "dividends_paid"]
        for col in numeric_cols:
            if col not in df.columns:
                df[col] = float("nan")
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Derive FCF if not provided.
        if df["fcf"].isna().all():
            df["fcf"] = df["cfo"] - df["capex"].abs()

        return df[["ticker", "report_date"] + numeric_cols]

    # ------------------------------------------------------------------ private

    @staticmethod
    def _read_csv(filepath: Path) -> pd.DataFrame:
        """Read a CSV with normalised column names.

        Parameters
        ----------
        filepath : Path

        Returns
        -------
        pd.DataFrame
        """
        df = pd.read_csv(filepath)
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        return df
