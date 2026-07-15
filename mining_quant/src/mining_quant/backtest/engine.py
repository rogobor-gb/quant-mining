"""
B4 — PIT replay loop driving the real RebalanceEngine.

Design principle: replay, don't re-implement.  This module calls the
existing RebalanceEngine — which contains the full sleeve / vol-targeting
/ constraint logic — with the PITHarness injected as its data store.
Any change to RebalanceEngine automatically flows into the backtest.

Loop skeleton
-------------
    current_w = None  (equal-weighted on first rebalance)
    for t in grid:
        orders, summary = engine.run_monthly_rebalance(t, current_w)
        target_w = current_w (+) orders.weight_delta
        record(t, target_w, summary)
        current_w = target_w

For weekly config, run_daily_rebalance is called on non-month-end Fridays
(tactical update only: momentum + tactical sleeve).

PIT guarantee: the engine reads all data via PITHarness.read(key,
as_of_date=t) which guarantees no content-dated rows after t are visible.
The strict-mode leak test (inject a future-dated fundamental row, assert
LookAheadError) confirms this end-to-end.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from mining_quant.backtest.config import BacktestConfig, make_date_grid
from mining_quant.backtest.pit_harness import LookAheadError, PITHarness
from mining_quant.execution.rebalance_engine import RebalanceEngine
from mining_quant.utils.audit_log import AuditLog
from mining_quant.utils.parquet_store import ParquetStore


class WalkForwardBacktester:
    """PIT replay loop wrapping the real RebalanceEngine.

    Parameters
    ----------
    config : BacktestConfig
        Backtest configuration.
    store : ParquetStore
        Underlying data store.  Wrapped in PITHarness internally.
    universe : list of str
        Investment universe tickers.
    commodity_map : dict
        Ticker → primary commodity label.
    audit_log : AuditLog or None
        Audit log for engine calls.  A temporary in-memory log is used
        when None.
    strict_pit : bool
        Pass to PITHarness.  Default True — raises LookAheadError on
        any look-ahead violation.
    """

    def __init__(
        self,
        config: BacktestConfig,
        store: ParquetStore,
        universe: list[str],
        commodity_map: dict[str, str],
        audit_log: AuditLog | None = None,
        strict_pit: bool = True,
    ) -> None:
        self._config = config
        self._universe = list(universe)
        self._commodity_map = dict(commodity_map)
        self._strict_pit = strict_pit

        # Wrap store in PITHarness so all engine reads are content-date filtered.
        self._harness = PITHarness(store, strict=strict_pit)

        # Temporary audit log if none provided.
        if audit_log is None:
            import tempfile, sqlite3
            self._tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
            audit_log = AuditLog.from_path(Path(self._tmp.name))
        self._audit_log = audit_log

        # RebalanceEngine receives the PITHarness as its store so _load_data
        # calls harness.read(key, as_of_date=t) for every key.
        self._engine = RebalanceEngine(
            universe=universe,
            commodity_map=commodity_map,
            store=self._harness,      # harness is a drop-in for ParquetStore
            audit_log=self._audit_log,
            portfolio_nav=config.portfolio_nav,
        )

    # ------------------------------------------------------------------ public

    def run(
        self,
        price_index: pd.DatetimeIndex | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Execute the walk-forward replay loop.

        Parameters
        ----------
        price_index : pd.DatetimeIndex or None
            Available trading dates.  Used to snap rebalance grid dates.

        Returns
        -------
        weight_panel : pd.DataFrame
            One row per rebalance date, columns = tickers.  Entry (t, ticker)
            is the *target* weight after the rebalance at t.
        rebalance_log : pd.DataFrame
            One row per rebalance date.  Columns:
              date, cycle_phase, total_cost_bps, quality_coverage,
              value_coverage, momentum_coverage, constraint_violations,
              is_monthly.
        """
        grid = make_date_grid(self._config, price_index=price_index)

        # Determine which dates are month-ends (vs tactical-only weekly dates).
        monthly_ends = make_date_grid(
            BacktestConfig(
                start=self._config.start,
                end=self._config.end,
                rebalance="monthly",
                initial_train_end=self._config.initial_train_end,
            ),
            price_index=price_index,
        )
        monthly_end_set = set(monthly_ends)

        weight_rows: list[dict] = []
        log_rows: list[dict] = []

        equal_w = pd.Series(
            1.0 / len(self._universe),
            index=self._universe,
        )
        current_w: pd.Series = equal_w.copy()

        for t in grid:
            is_monthly = t in monthly_end_set

            if is_monthly:
                orders, summary = self._engine.run_monthly_rebalance(
                    t, current_w
                )
            else:
                # Tactical-only update on weekly dates between month-ends.
                orders = self._engine.run_daily_rebalance(t, current_w)
                summary = {}

            # Reconstruct target weights from orders.
            target_w = self._apply_orders(current_w, orders)
            current_w = target_w

            weight_rows.append({"date": t, **target_w.to_dict()})
            log_rows.append(self._build_log_row(t, is_monthly, summary))

        weight_panel = (
            pd.DataFrame(weight_rows).set_index("date")
            if weight_rows
            else pd.DataFrame()
        )
        rebalance_log = (
            pd.DataFrame(log_rows).set_index("date")
            if log_rows
            else pd.DataFrame()
        )

        return weight_panel, rebalance_log

    # ------------------------------------------------------------------ private

    @staticmethod
    def _apply_orders(
        current_w: pd.Series,
        orders: pd.DataFrame,
    ) -> pd.Series:
        """Apply weight deltas from orders to current_w.

        Parameters
        ----------
        current_w : pd.Series
        orders : pd.DataFrame
            Has a ``weight_delta`` column, indexed by ticker.

        Returns
        -------
        pd.Series
            Updated target weights.

        Notes
        -----
        generate_orders omits tickers with |delta| ≤ 1e-4, so those
        tickers keep their current weight unchanged.
        """
        target = current_w.copy()
        if orders.empty or "weight_delta" not in orders.columns:
            return target

        for ticker, delta in orders["weight_delta"].items():
            if ticker in target.index:
                target.loc[ticker] += delta
            else:
                target[ticker] = delta

        return target

    @staticmethod
    def _build_log_row(
        t: pd.Timestamp,
        is_monthly: bool,
        summary: dict,
    ) -> dict:
        """Extract a flat log row from the engine's rebalance summary.

        Parameters
        ----------
        t : pd.Timestamp
        is_monthly : bool
        summary : dict
            Returned by run_monthly_rebalance.

        Returns
        -------
        dict
        """
        tc = summary.get("tc", {})
        coverage = summary.get("coverage", {})
        violations = summary.get("violations", [])

        return {
            "date": t,
            "is_monthly": is_monthly,
            "cycle_phase": summary.get("cycle_phase", ""),
            "total_cost_bps": tc.get("total_cost_bps", float("nan")),
            "quality_coverage": coverage.get("quality"),
            "value_coverage": coverage.get("value"),
            "momentum_coverage": coverage.get("momentum"),
            "n_violations": len(violations) if violations else 0,
        }
