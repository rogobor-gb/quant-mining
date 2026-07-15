"""
Integration tests for the ingestion pipeline.

These tests exercise the full CSV → validate → merge path using
fixture-generated data (no network calls).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from mining_quant.ingestion.fundamental_loader import FundamentalLoader
from mining_quant.utils.audit_log import AuditLog
from mining_quant.utils.parquet_store import ParquetStore


class TestFundamentalLoaderPipeline:
    """Integration tests for FundamentalLoader."""

    def test_merge_fundamentals_loads_all_files(
        self,
        fundamental_csv_dir: Path,
        parquet_store: ParquetStore,
        audit_log: AuditLog,
    ) -> None:
        """merge_fundamentals() should produce a non-empty DataFrame."""
        loader = FundamentalLoader(
            store=parquet_store,
            audit_log=audit_log,
            raw_dir=fundamental_csv_dir.parent,
        )
        # Point raw_dir to the fundamentals subfolder.
        loader._raw_dir = fundamental_csv_dir

        df = loader.merge_fundamentals()
        assert not df.empty, "Merged fundamentals must not be empty."

    def test_merge_fundamentals_has_expected_columns(
        self,
        fundamental_csv_dir: Path,
        parquet_store: ParquetStore,
        audit_log: AuditLog,
    ) -> None:
        """Merged DataFrame must contain key income, balance sheet, and mining columns."""
        loader = FundamentalLoader(
            store=parquet_store, audit_log=audit_log, raw_dir=fundamental_csv_dir
        )
        df = loader.merge_fundamentals()
        for col in ["revenue", "ebitda", "total_debt", "net_debt", "aisc_usd",
                    "production_koz", "proven_moz", "fcf"]:
            assert col in df.columns, f"Expected column '{col}' missing from merged fundamentals."

    def test_merge_fundamentals_no_look_ahead_bias(
        self,
        fundamental_csv_dir: Path,
        parquet_store: ParquetStore,
        audit_log: AuditLog,
    ) -> None:
        """With as_of_date constraint, no future dates should appear in output."""
        loader = FundamentalLoader(
            store=parquet_store, audit_log=audit_log, raw_dir=fundamental_csv_dir
        )
        cutoff = pd.Timestamp("2022-06-30")
        df = loader.merge_fundamentals(as_of_date=cutoff)

        if df.empty:
            pytest.skip("No data before cutoff — test cannot validate.")

        # report_date is in the index level 1.
        report_dates = pd.to_datetime(df.index.get_level_values("report_date"))
        assert (report_dates <= cutoff).all(), (
            f"Data after {cutoff.date()} found — look-ahead bias!"
        )

    def test_merge_fundamentals_all_tickers_present(
        self,
        fundamental_csv_dir: Path,
        parquet_store: ParquetStore,
        audit_log: AuditLog,
    ) -> None:
        """All fixture tickers must appear in the merged output."""
        from tests.conftest import SAMPLE_TICKERS

        loader = FundamentalLoader(
            store=parquet_store, audit_log=audit_log, raw_dir=fundamental_csv_dir
        )
        df = loader.merge_fundamentals()
        tickers_in_output = df.index.get_level_values("ticker").unique().tolist()
        for ticker in SAMPLE_TICKERS:
            assert ticker in tickers_in_output, (
                f"Ticker '{ticker}' missing from merged fundamentals."
            )

    def test_load_aisc_returns_correct_schema(
        self,
        fundamental_csv_dir: Path,
        parquet_store: ParquetStore,
        audit_log: AuditLog,
    ) -> None:
        """load_aisc() must return DataFrame with aisc_usd and aisc_unit columns."""
        loader = FundamentalLoader(
            store=parquet_store, audit_log=audit_log, raw_dir=fundamental_csv_dir
        )
        df = loader.load_aisc(fundamental_csv_dir / "aisc.csv")
        assert "aisc_usd" in df.columns
        assert "aisc_unit" in df.columns
        assert (df["aisc_usd"] > 0).all()

    def test_load_balance_sheet_net_debt_derived(
        self,
        fundamental_csv_dir: Path,
        parquet_store: ParquetStore,
        audit_log: AuditLog,
    ) -> None:
        """net_debt should equal total_debt - cash for fixture data."""
        loader = FundamentalLoader(
            store=parquet_store, audit_log=audit_log, raw_dir=fundamental_csv_dir
        )
        df = loader.load_balance_sheet(fundamental_csv_dir / "balance_sheet.csv")
        expected_net_debt = df["total_debt"] - df["cash"]
        diff = (df["net_debt"] - expected_net_debt).abs()
        assert (diff < 1e-6).all(), "net_debt does not equal total_debt - cash."

    def test_run_method_writes_to_parquet_store(
        self,
        fundamental_csv_dir: Path,
        parquet_store: ParquetStore,
        audit_log: AuditLog,
    ) -> None:
        """run() must write a Parquet file and the store must be readable."""
        loader = FundamentalLoader(
            store=parquet_store, audit_log=audit_log, raw_dir=fundamental_csv_dir
        )
        loader.run()
        # Should not raise.
        df = parquet_store.read("fundamentals")
        assert not df.empty
