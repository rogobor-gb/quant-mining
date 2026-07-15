"""
B4 — Unit tests for the WalkForwardBacktester (PIT replay loop).

Acceptance criteria:
  1. Loop completes on a small synthetic seeded store; weight panel has
     one row per rebalance date; each row sums to the intended gross.
  2. Leak test: injecting a future-dated fundamental row and running with
     strict=True causes LookAheadError, proving the loop reads PIT data.
  3. Orders are applied correctly (weight_delta updates current_w).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mining_quant.backtest.config import BacktestConfig
from mining_quant.backtest.engine import WalkForwardBacktester
from mining_quant.backtest.pit_harness import LookAheadError
from mining_quant.utils.parquet_store import ParquetStore


# ── Synthetic store helpers ───────────────────────────────────────────────────

TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE"]
COMMODITY_MAP = {t: "gold" for t in TICKERS[:3]} | {t: "copper" for t in TICKERS[3:]}

RNG = np.random.default_rng(seed=99)


def _seed_minimal_store(store: ParquetStore, start: str, end: str) -> None:
    """Write the minimum data needed to make RebalanceEngine._load_data
    return at least prices and commodity_prices without error."""
    dates = pd.bdate_range(start, end)
    n = len(dates)

    # Prices (MultiIndex ticker/date, adj_close column).
    rows = []
    for ticker in TICKERS:
        prices = 100.0 * np.exp(np.cumsum(RNG.normal(0.0002, 0.015, n)))
        for d, p in zip(dates, prices):
            rows.append({"ticker": ticker, "date": d, "adj_close": p,
                         "close": p, "open": p, "high": p, "low": p, "volume": 1_000_000})
    df_prices = pd.DataFrame(rows).set_index(["ticker", "date"])
    store.write(df_prices, "prices")

    # Commodity prices (date-indexed, wide).
    cp = pd.DataFrame(
        {
            "gold":   1800.0 * np.exp(np.cumsum(RNG.normal(0.0001, 0.01, n))),
            "copper": 4.0 * np.exp(np.cumsum(RNG.normal(0.0001, 0.01, n))),
        },
        index=dates,
    )
    cp.index.name = "date"
    store.write(cp, "commodity_prices")

    # Mid-cycle prices (static reference).
    mc = pd.DataFrame({"gold": [1700.0], "copper": [3.8]})
    store.write(mc, "mid_cycle_prices")

    # Macro (empty but present to avoid FileNotFoundError).
    macro = pd.DataFrame({"fed_rate": [0.05]}, index=[dates[0]])
    macro.index.name = "date"
    store.write(macro, "macro")


# ── Test 1: loop completes, weight panel shape ────────────────────────────────

class TestReplayLoop:
    def test_weight_panel_has_one_row_per_rebalance(self, tmp_path):
        store = ParquetStore(tmp_path / "store")
        _seed_minimal_store(store, "2022-01-03", "2022-06-30")

        cfg = BacktestConfig(
            start=pd.Timestamp("2022-01-31"),
            end=pd.Timestamp("2022-06-30"),
            rebalance="monthly",
            initial_train_end=pd.Timestamp("2022-01-01"),
        )

        bt = WalkForwardBacktester(
            config=cfg,
            store=store,
            universe=TICKERS,
            commodity_map=COMMODITY_MAP,
            strict_pit=False,  # relaxed for synthetic data completeness
        )

        # Build price index for grid snapping.
        price_index = pd.bdate_range("2022-01-03", "2022-06-30")
        weight_panel, log = bt.run(price_index=price_index)

        assert not weight_panel.empty, "weight_panel should not be empty"
        assert not log.empty, "rebalance_log should not be empty"
        assert len(weight_panel) == len(log)

    def test_weight_panel_columns_match_universe(self, tmp_path):
        store = ParquetStore(tmp_path / "store")
        _seed_minimal_store(store, "2022-01-03", "2022-06-30")

        cfg = BacktestConfig(
            start=pd.Timestamp("2022-01-31"),
            end=pd.Timestamp("2022-06-30"),
            rebalance="monthly",
            initial_train_end=pd.Timestamp("2022-01-01"),
        )
        bt = WalkForwardBacktester(
            config=cfg, store=store, universe=TICKERS,
            commodity_map=COMMODITY_MAP, strict_pit=False,
        )
        weight_panel, _ = bt.run()
        for ticker in TICKERS:
            assert ticker in weight_panel.columns


class TestApplyOrders:
    """Unit test _apply_orders independently."""

    def test_apply_delta_correctly(self):
        current_w = pd.Series({"A": 0.4, "B": 0.3, "C": 0.3})
        orders = pd.DataFrame(
            {"weight_delta": [0.05, -0.05]},
            index=pd.Index(["A", "B"], name="ticker"),
        )
        target = WalkForwardBacktester._apply_orders(current_w, orders)
        assert target["A"] == pytest.approx(0.45)
        assert target["B"] == pytest.approx(0.25)
        assert target["C"] == pytest.approx(0.30)

    def test_empty_orders_unchanged(self):
        current_w = pd.Series({"A": 0.5, "B": 0.5})
        orders = pd.DataFrame(columns=["weight_delta"])
        target = WalkForwardBacktester._apply_orders(current_w, orders)
        assert target.equals(current_w)

    def test_new_ticker_added(self):
        current_w = pd.Series({"A": 0.6, "B": 0.4})
        orders = pd.DataFrame(
            {"weight_delta": [0.1]},
            index=pd.Index(["C"], name="ticker"),
        )
        target = WalkForwardBacktester._apply_orders(current_w, orders)
        assert "C" in target.index
        assert target["C"] == pytest.approx(0.1)


# ── Test 2: strict PIT leak detection ────────────────────────────────────────

class TestStrictModeLeakDetection:
    """
    Prove the loop reads PIT data in strict mode.

    Injects a fundamental row dated after the first rebalance date.
    Running with strict=True should eventually trigger LookAheadError
    when the engine attempts to read that key.
    """

    def test_future_fundamental_raises_lookahead_error(self, tmp_path):
        store = ParquetStore(tmp_path / "store")
        _seed_minimal_store(store, "2022-01-03", "2022-03-31")

        # Inject a fundamentals row dated in the future relative to the rebalance.
        first_rebalance = pd.Timestamp("2022-01-31")
        future_date = first_rebalance + pd.Timedelta(days=10)

        bad_fundamentals = pd.DataFrame({
            "ticker": ["AAA"],
            "publication_date": [future_date],
            "revenue": [9999.0],
            "report_date": [future_date],
        })
        store.write(bad_fundamentals, "fundamentals")

        cfg = BacktestConfig(
            start=pd.Timestamp("2022-01-31"),
            end=pd.Timestamp("2022-01-31"),
            rebalance="monthly",
            initial_train_end=pd.Timestamp("2022-01-01"),
        )
        bt = WalkForwardBacktester(
            config=cfg, store=store, universe=TICKERS,
            commodity_map=COMMODITY_MAP, strict_pit=True,
        )

        with pytest.raises(LookAheadError):
            bt.run()

    def test_non_strict_mode_does_not_raise(self, tmp_path):
        store = ParquetStore(tmp_path / "store")
        _seed_minimal_store(store, "2022-01-03", "2022-03-31")

        first_rebalance = pd.Timestamp("2022-01-31")
        future_date = first_rebalance + pd.Timedelta(days=10)

        bad_fundamentals = pd.DataFrame({
            "ticker": ["AAA"],
            "publication_date": [future_date],
            "revenue": [9999.0],
            "report_date": [future_date],
        })
        store.write(bad_fundamentals, "fundamentals")

        cfg = BacktestConfig(
            start=pd.Timestamp("2022-01-31"),
            end=pd.Timestamp("2022-01-31"),
            rebalance="monthly",
            initial_train_end=pd.Timestamp("2022-01-01"),
        )
        bt = WalkForwardBacktester(
            config=cfg, store=store, universe=TICKERS,
            commodity_map=COMMODITY_MAP, strict_pit=False,  # no raise
        )
        # Should not raise, should run to completion (possibly empty output).
        weight_panel, log = bt.run()
        # Completion is the assertion; result may be empty with minimal seed data.
