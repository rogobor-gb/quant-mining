"""
B2 — Unit tests for PITHarness (look-ahead guard).

Acceptance criteria:
  1. Injecting a row with publication_date = t+1d and reading at t raises
     LookAheadError in strict mode and is excluded in non-strict mode.
  2. mid_cycle_prices at t equals the rolling median computed from
     commodity_prices ≤ t, and is unaffected by appending future prices.
  3. A reads-by-content-date test confirms filtering ignores file write time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mining_quant.backtest.pit_harness import LookAheadError, PITHarness
from mining_quant.utils.parquet_store import ParquetStore


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_store(tmp_path: Path) -> ParquetStore:
    return ParquetStore(base_dir=tmp_path / "store")


def _price_df(dates: pd.DatetimeIndex, n_tickers: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    tickers = [f"T{i}" for i in range(n_tickers)]
    rows = []
    for t in tickers:
        prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, len(dates))))
        for d, p in zip(dates, prices):
            rows.append({"ticker": t, "date": d, "adj_close": p})
    df = pd.DataFrame(rows)
    return df.set_index(["ticker", "date"])


# ── Test 1: publication_date look-ahead ───────────────────────────────────────

class TestPublicationDateLookahead:
    def test_strict_mode_raises_on_future_pub_date(self, tmp_path):
        store = _make_store(tmp_path)
        t = pd.Timestamp("2020-06-30")
        t_future = t + pd.Timedelta(days=1)

        df = pd.DataFrame({
            "ticker": ["A", "B"],
            "publication_date": [t, t_future],
            "value": [1.0, 2.0],
        })
        store.write(df, "fundamentals")

        harness = PITHarness(store, strict=True)
        with pytest.raises(LookAheadError):
            harness.read("fundamentals", as_of_date=t)

    def test_non_strict_mode_excludes_future_pub_date(self, tmp_path):
        store = _make_store(tmp_path)
        t = pd.Timestamp("2020-06-30")
        t_future = t + pd.Timedelta(days=1)

        df = pd.DataFrame({
            "ticker": ["A", "B"],
            "publication_date": [t, t_future],
            "value": [1.0, 2.0],
        })
        store.write(df, "fundamentals")

        harness = PITHarness(store, strict=False)
        result = harness.read("fundamentals", as_of_date=t)
        assert len(result) == 1
        assert result["ticker"].iloc[0] == "A"

    def test_strict_mode_passes_when_all_dates_ok(self, tmp_path):
        store = _make_store(tmp_path)
        t = pd.Timestamp("2020-06-30")

        df = pd.DataFrame({
            "ticker": ["A", "B"],
            "publication_date": [t - pd.Timedelta(days=30), t],
            "value": [1.0, 2.0],
        })
        store.write(df, "fundamentals")

        harness = PITHarness(store, strict=True)
        result = harness.read("fundamentals", as_of_date=t)
        assert len(result) == 2


class TestReportDateLookahead:
    def test_report_date_filter(self, tmp_path):
        store = _make_store(tmp_path)
        t = pd.Timestamp("2020-03-31")

        df = pd.DataFrame({
            "ticker": ["A", "B"],
            "report_date": [t - pd.Timedelta(days=5), t + pd.Timedelta(days=1)],
            "revenue": [100.0, 200.0],
        })
        store.write(df, "fundamentals_alt")

        harness = PITHarness(store, strict=False)
        result = harness.read("fundamentals_alt", as_of_date=t)
        assert len(result) == 1
        assert result["ticker"].iloc[0] == "A"

    def test_report_date_strict_raises(self, tmp_path):
        store = _make_store(tmp_path)
        t = pd.Timestamp("2020-03-31")

        df = pd.DataFrame({
            "ticker": ["A", "B"],
            "report_date": [t, t + pd.Timedelta(days=1)],
            "revenue": [100.0, 200.0],
        })
        store.write(df, "fund2")

        harness = PITHarness(store, strict=True)
        with pytest.raises(LookAheadError):
            harness.read("fund2", as_of_date=t)


# ── Test 2 (decisive): mid_cycle_prices look-ahead ────────────────────────────

class TestMidCyclePricesLookahead:
    """
    The decisive leak test for mid_cycle_prices.

    Appending future commodity prices to the store must not change
    the mid-cycle price returned at a past as_of date.
    """

    def _make_commodity_prices(self, dates: pd.DatetimeIndex) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        prices = 4.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.005, len(dates))))
        return pd.DataFrame({"copper": prices}, index=dates)

    def test_mid_cycle_matches_rolling_median(self, tmp_path):
        """mid_cycle at t equals rolling median of commodity_prices ≤ t."""
        store = _make_store(tmp_path)
        dates = pd.bdate_range("2005-01-03", "2021-12-31")
        cp = self._make_commodity_prices(dates)
        store.write(cp, "commodity_prices")

        harness = PITHarness(store, strict=True)
        t = pd.Timestamp("2020-06-30")
        result = harness.read("mid_cycle_prices", as_of_date=t)

        # Manually compute expected value.
        cp_pit = cp[cp.index <= t]
        expected_series = cp_pit["copper"].rolling(
            window=252 * 15, min_periods=252
        ).median()
        expected = float(expected_series.dropna().iloc[-1])

        assert not result.empty
        actual = float(result["copper"].iloc[-1])
        assert actual == pytest.approx(expected, rel=1e-9)

    def test_mid_cycle_unaffected_by_future_prices(self, tmp_path):
        """
        Appending prices after t to the store must not change mid_cycle(t).
        This is the decisive leak test from the brief.
        """
        store = _make_store(tmp_path)
        past_dates = pd.bdate_range("2005-01-03", "2020-06-30")
        future_dates = pd.bdate_range("2020-07-01", "2021-12-31")

        cp_past = self._make_commodity_prices(past_dates)
        store.write(cp_past, "commodity_prices")

        harness = PITHarness(store, strict=True)
        t = pd.Timestamp("2020-06-30")

        mid_before = float(harness.read("mid_cycle_prices", as_of_date=t)["copper"].iloc[-1])

        # Append future prices — copper soars 50 %.
        future_prices = self._make_commodity_prices(future_dates) * 1.5
        cp_full = pd.concat([cp_past, future_prices])
        store.write(cp_full, "commodity_prices")

        mid_after = float(harness.read("mid_cycle_prices", as_of_date=t)["copper"].iloc[-1])

        # Must be identical regardless of future data in the store.
        assert mid_before == pytest.approx(mid_after, rel=1e-9)

    def test_mid_cycle_falls_back_to_expanding_with_short_history(self, tmp_path):
        """With fewer than 252*15 rows the harness falls back to expanding median."""
        store = _make_store(tmp_path)
        short_dates = pd.bdate_range("2019-01-02", "2020-06-30")  # ~400 days
        cp = self._make_commodity_prices(short_dates)
        store.write(cp, "commodity_prices")

        harness = PITHarness(store, strict=True)
        t = pd.Timestamp("2020-06-30")
        result = harness.read("mid_cycle_prices", as_of_date=t)
        # Should not raise, should return a non-empty result.
        assert not result.empty


# ── Test 3: reads-by-content-date (file timestamp irrelevant) ─────────────────

class TestFileTimestampIgnored:
    """
    Confirms filtering is applied to *content* date, not file write time.
    The seed file is written now (2024) but must serve past-date reads.
    """

    def test_datetime_index_filtered_not_by_write_time(self, tmp_path):
        store = _make_store(tmp_path)

        all_dates = pd.bdate_range("2018-01-02", "2024-01-31")
        prices = pd.DataFrame(
            {"close": np.linspace(10.0, 20.0, len(all_dates))},
            index=all_dates,
        )
        # The file is written today (2024) but data spans 2018-2024.
        store.write(prices, "prices")

        harness = PITHarness(store, strict=True)

        # Reading at 2020-01-31 should return only rows up to that date.
        t = pd.Timestamp("2020-01-31")
        result = harness.read("prices", as_of_date=t)
        assert result.index.max() <= t
        assert len(result) < len(prices)

    def test_multiindex_date_level_filtered(self, tmp_path):
        store = _make_store(tmp_path)
        dates = pd.bdate_range("2019-01-02", "2022-12-30")
        df = _price_df(dates)
        store.write(df, "prices_mi")

        harness = PITHarness(store, strict=True)
        t = pd.Timestamp("2020-12-31")
        result = harness.read("prices_mi", as_of_date=t)

        dates_in_result = result.index.get_level_values("date")
        assert dates_in_result.max() <= t


# ── Test: passthrough write ────────────────────────────────────────────────────

class TestHarnessWrite:
    def test_write_passthrough(self, tmp_path):
        store = _make_store(tmp_path)
        harness = PITHarness(store)
        df = pd.DataFrame({"x": [1, 2, 3]})
        path = harness.write(df, "test_key")
        assert path.exists()
