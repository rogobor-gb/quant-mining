"""
Shared pytest fixtures for unit and integration tests.

All fixtures use deterministic synthetic data (fixed random seeds) so
tests are reproducible and produce no network calls.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest

from mining_quant.utils.audit_log import AuditLog
from mining_quant.utils.db import get_engine
from mining_quant.utils.parquet_store import ParquetStore


# ── Constants ─────────────────────────────────────────────────────────────────

SAMPLE_TICKERS = ["AAL.L", "BHP.AX", "FCX", "NEM", "VALE"]
SAMPLE_DATES = pd.bdate_range("2022-01-03", periods=252)  # ~1 trading year

RNG = np.random.default_rng(seed=42)


# ── Temporary directory fixtures ──────────────────────────────────────────────

@pytest.fixture(scope="session")
def tmp_dir() -> Path:
    """Session-scoped temporary directory (cleaned up at session end)."""
    with TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture
def tmp_dir_fn(tmp_path: Path) -> Path:
    """Function-scoped temporary directory via pytest's built-in tmp_path."""
    return tmp_path


# ── Store and audit log ───────────────────────────────────────────────────────

@pytest.fixture
def parquet_store(tmp_path: Path) -> ParquetStore:
    """Fresh ParquetStore in a temporary directory."""
    return ParquetStore(base_dir=tmp_path / "processed")


@pytest.fixture
def audit_log(tmp_path: Path) -> AuditLog:
    """Fresh AuditLog backed by an in-memory (temp) SQLite database."""
    return AuditLog.from_path(tmp_path / "test.db")


# ── Price fixtures ────────────────────────────────────────────────────────────

@pytest.fixture
def sample_prices() -> pd.DataFrame:
    """Synthetic OHLCV prices for SAMPLE_TICKERS over SAMPLE_DATES.

    Returns
    -------
    pd.DataFrame
        MultiIndex (ticker, date), columns: open, high, low, close,
        adj_close, volume.
    """
    rows = []
    for ticker in SAMPLE_TICKERS:
        # Log-normal random walk starting at $50.
        log_returns = RNG.normal(0.0002, 0.015, size=len(SAMPLE_DATES))
        prices = 50.0 * np.exp(np.cumsum(log_returns))
        for i, date in enumerate(SAMPLE_DATES):
            p = prices[i]
            rows.append(
                {
                    "ticker": ticker,
                    "date": date,
                    "open": p * 0.99,
                    "high": p * 1.01,
                    "low": p * 0.98,
                    "close": p,
                    "adj_close": p,
                    "volume": int(RNG.integers(1_000_000, 5_000_000)),
                }
            )
    df = pd.DataFrame(rows)
    return df.set_index(["ticker", "date"])


@pytest.fixture
def sample_prices_wide(sample_prices: pd.DataFrame) -> pd.DataFrame:
    """Adjusted-close prices pivoted to wide format (date × ticker)."""
    return sample_prices["adj_close"].unstack(level="ticker")


# ── Fundamental fixtures ──────────────────────────────────────────────────────

@pytest.fixture
def sample_fundamentals() -> pd.DataFrame:
    """Synthetic quarterly fundamentals for SAMPLE_TICKERS (4 quarters).

    All values are constructed so that derived metrics (AISC margin,
    ND/EBITDA, ROIC, FCF yield) are easy to verify by hand.
    """
    quarters = pd.period_range("2022Q1", periods=4, freq="Q")
    rows = []
    for ticker in SAMPLE_TICKERS:
        for q in quarters:
            report_date = q.to_timestamp("D", how="end")
            rows.append(
                {
                    "ticker": ticker,
                    "report_date": report_date,
                    # Income statement
                    "revenue": 1_000.0,
                    "ebitda": 400.0,
                    "ebit": 300.0,
                    "net_income": 200.0,
                    "dda": 100.0,
                    "eps_reported": 1.0,
                    "eps_normalized": 1.0,
                    # Balance sheet
                    "total_debt": 500.0,
                    "cash": 100.0,
                    "net_debt": 400.0,     # = 500 - 100
                    "total_assets": 2_000.0,
                    "equity": 1_500.0,
                    "invested_capital": 1_600.0,
                    "goodwill": 50.0,
                    # Cash flow
                    "cfo": 350.0,
                    "capex": 150.0,
                    "fcf": 200.0,          # = 350 - 150
                    "dividends_paid": 50.0,
                    # Mining-specific
                    "aisc_usd": 1_200.0,   # gold: $/oz
                    "aisc_unit": "oz",
                    "production_koz": 500.0,
                    "production_guidance_koz": 520.0,
                    "proven_moz": 10.0,
                    "probable_moz": 5.0,
                    "resource_moz": 20.0,
                    "reserve_life_years": 20.0,  # = (10+5)*1000 / 500
                }
            )
    df = pd.DataFrame(rows)
    return df.set_index(["ticker", "report_date"])


# ── Commodity price fixtures ──────────────────────────────────────────────────

@pytest.fixture
def sample_commodity_prices() -> pd.DataFrame:
    """Synthetic daily commodity prices for copper, gold, silver."""
    data: dict[str, np.ndarray] = {}
    for commodity, start_price in [("copper", 4.0), ("gold", 1800.0), ("silver", 22.0)]:
        log_returns = RNG.normal(0.0001, 0.012, size=len(SAMPLE_DATES))
        data[commodity] = start_price * np.exp(np.cumsum(log_returns))

    df = pd.DataFrame(data, index=SAMPLE_DATES)
    df.index.name = "date"
    return df


# ── ETF holdings fixtures ─────────────────────────────────────────────────────

@pytest.fixture
def sample_etf_holdings() -> pd.DataFrame:
    """Minimal synthetic ETF holdings for PICK and XME."""
    rows = []
    for etf, tickers, weights in [
        ("PICK", ["FCX", "BHP.AX", "NEM", "VALE", "AAL.L"],
         [0.12, 0.15, 0.10, 0.08, 0.07]),
        ("XME", ["FCX", "NEM", "VALE"],
         [0.20, 0.18, 0.15]),
    ]:
        for ticker, weight in zip(tickers, weights):
            rows.append(
                {
                    "etf": etf,
                    "date": pd.Timestamp("2024-01-01"),
                    "ticker": ticker,
                    "weight": weight,
                }
            )
    return pd.DataFrame(rows)


# ── Cycle signal fixtures ─────────────────────────────────────────────────────

@pytest.fixture
def sample_cycle_signals() -> pd.DataFrame:
    """One row per cycle phase boundary for phase-classification tests."""
    rows = []
    for score in [0.5, 1.9, 2.0, 3.5, 4.0, 5.5, 6.0, 7.5, 8.0, 9.9]:
        rows.append(
            {
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(score * 10)),
                "price_momentum": score,
                "inventory": score,
                "pmi": score,
                "curve_shape": score,
                "credit_conditions": score,
            }
        )
    return pd.DataFrame(rows).set_index("date")


# ── CSV file fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def fundamental_csv_dir(tmp_path: Path, sample_fundamentals: pd.DataFrame) -> Path:
    """Write sample fundamentals to CSV files in a temp directory.

    Returns the directory path for use by FundamentalLoader.
    """
    csv_dir = tmp_path / "fundamentals"
    csv_dir.mkdir()

    df = sample_fundamentals.reset_index()

    # income_statement.csv
    df[
        ["ticker", "report_date", "revenue", "ebitda", "ebit",
         "net_income", "dda", "eps_reported", "eps_normalized"]
    ].to_csv(csv_dir / "income_statement.csv", index=False)

    # balance_sheet.csv
    df[
        ["ticker", "report_date", "total_debt", "cash", "net_debt",
         "total_assets", "equity", "invested_capital", "goodwill"]
    ].to_csv(csv_dir / "balance_sheet.csv", index=False)

    # cashflow.csv
    df[
        ["ticker", "report_date", "cfo", "capex", "fcf", "dividends_paid"]
    ].to_csv(csv_dir / "cashflow.csv", index=False)

    # aisc.csv
    df[["ticker", "report_date", "aisc_usd", "aisc_unit"]].to_csv(
        csv_dir / "aisc.csv", index=False
    )

    # reserves.csv
    df[
        ["ticker", "report_date", "proven_moz", "probable_moz",
         "resource_moz", "reserve_life_years"]
    ].to_csv(csv_dir / "reserves.csv", index=False)

    # production.csv
    df[
        ["ticker", "report_date", "production_koz", "production_guidance_koz"]
    ].to_csv(csv_dir / "production.csv", index=False)

    return csv_dir
