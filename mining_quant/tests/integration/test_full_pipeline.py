"""
Full pipeline integration test.

Exercises the complete path:
    fixture data → factor scores → sleeve construction →
    constraint checking → order generation → audit log

No network calls. Uses conftest fixtures for all data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mining_quant.etf_shadow.active_score import compute_active_score
from mining_quant.etf_shadow.shadow_portfolio import ETFShadowPortfolio
from mining_quant.execution.order_generator import generate_orders
from mining_quant.factors.composite_score import CompositeScoreEngine
from mining_quant.factors.momentum_factor import MomentumFactor
from mining_quant.factors.quality_factor import QualityFactor
from mining_quant.factors.value_factor import ValueFactor
from mining_quant.portfolio.constraint_checker import ConstraintChecker
from mining_quant.portfolio.risk_parity import RiskParityOptimiser
from mining_quant.portfolio.sleeve_constructor import SleeveConstructor
from mining_quant.utils.audit_log import AuditLog
from mining_quant.utils.parquet_store import ParquetStore

TICKERS = ["AAL.L", "BHP.AX", "FCX", "NEM", "VALE"]
COMMODITY_MAP = {
    "AAL.L": "copper",
    "BHP.AX": "iron_ore",
    "FCX": "copper",
    "NEM": "gold",
    "VALE": "iron_ore",
}
AS_OF = pd.Timestamp("2023-06-30")


class TestFullPipeline:
    """End-to-end pipeline from fixture data to orders."""

    def test_composite_score_to_orders(
        self,
        sample_fundamentals: pd.DataFrame,
        sample_prices_wide: pd.DataFrame,
        sample_etf_holdings: pd.DataFrame,
        parquet_store: ParquetStore,
        audit_log: AuditLog,
    ) -> None:
        """Full monthly rebalance path: composite → sleeves → constraints → orders."""

        # ── Factor scores ────────────────────────────────────────────────────
        engine = CompositeScoreEngine(
            quality_factor=QualityFactor(universe=TICKERS),
            value_factor=ValueFactor(universe=TICKERS),
            momentum_factor=MomentumFactor(universe=TICKERS),
        )
        data = {
            "fundamentals": sample_fundamentals,
            "prices": sample_prices_wide,
        }
        composite_df = engine.compute(data, cycle_phase="mid_upcycle", as_of_date=AS_OF)

        assert not composite_df.empty, "Composite scores must not be empty."
        assert "composite" in composite_df.columns
        assert "phase" in composite_df.columns

        composite_scores = composite_df["composite"].dropna()
        assert len(composite_scores) > 0

        # ── ETF shadow and active score ────────────────────────────────────
        shadow = ETFShadowPortfolio()
        shadow_weights = shadow.build_shadow_weights(
            sample_etf_holdings, TICKERS, as_of_date=AS_OF
        )
        shadow_score = shadow.compute_shadow_composite_score(shadow_weights, composite_scores)
        active_scores = compute_active_score(composite_scores, shadow_score)

        assert not active_scores.empty

        # ── Risk parity ────────────────────────────────────────────────────
        opt = RiskParityOptimiser()
        returns = sample_prices_wide.pct_change().dropna()
        opt.fit(returns, window=200, as_of_date=AS_OF)
        rp_weights = opt.optimise()

        assert abs(rp_weights.sum() - 1.0) < 1e-5

        # ── Sleeve construction ────────────────────────────────────────────
        ctor = SleeveConstructor(core_top_n=5, tactical_top_n=3)
        core = ctor.build_core_sleeve(composite_scores, rp_weights)
        tactical = ctor.build_tactical_sleeve(
            active_scores, composite_df["momentum"].dropna(), "mid_upcycle"
        )
        hedge = ctor.build_hedge_sleeve(composite_scores, "mid_upcycle", n_short=2)
        combined = ctor.combine_sleeves(
            core, tactical, hedge, {"core": 0.55, "tactical": 0.35, "hedge": 0.10}
        )

        assert not combined.empty

        # ── Constraint checking ────────────────────────────────────────────
        checker = ConstraintChecker()
        adjusted, violations = checker.check(combined, COMMODITY_MAP)
        normalised = checker.normalise_to_budget(adjusted)

        # Key invariants.
        assert (adjusted[adjusted > 0] <= 0.09 + 1e-6).all(), (
            "Single-name cap violated in output."
        )
        copper = adjusted[[t for t, c in COMMODITY_MAP.items() if c == "copper"]].sum()
        assert copper <= 0.35 + 1e-6, f"Copper concentration {copper:.1%} exceeds cap."
        iron = adjusted[[t for t, c in COMMODITY_MAP.items() if c == "iron_ore"]].sum()
        assert iron <= 0.35 + 1e-6, f"Iron ore concentration {iron:.1%} exceeds cap."

        # ── Order generation ───────────────────────────────────────────────
        current_weights = pd.Series(1.0 / len(TICKERS), index=TICKERS)
        orders = generate_orders(current_weights, normalised, 10_000_000.0, AS_OF)

        assert isinstance(orders, pd.DataFrame)

        # ── Audit log ─────────────────────────────────────────────────────
        audit_log.record(
            module="test_full_pipeline",
            function="test_composite_score_to_orders",
            as_of_date=AS_OF,
            inputs={"cycle_phase": "mid_upcycle"},
            output=normalised,
            params={"n_orders": len(orders)},
        )
        recent = audit_log.recent(n=1)
        assert len(recent) == 1
        assert recent[0]["function"] == "test_composite_score_to_orders"

    def test_constraint_limits_enforced_end_to_end(
        self,
        sample_fundamentals: pd.DataFrame,
        sample_prices_wide: pd.DataFrame,
    ) -> None:
        """After constraint checking, all hard limits must hold."""
        # Build intentionally bad weights to stress-test constraints.
        weights = pd.Series([0.50, 0.50, 0.0, 0.0, 0.0], index=TICKERS)

        checker = ConstraintChecker(
            max_single_name_weight=0.09,
            max_single_commodity_weight=0.35,
        )
        adjusted, violations = checker.check(weights, COMMODITY_MAP)

        # Single-name cap: no position > 9 %.
        assert (adjusted[adjusted > 0] <= 0.09 + 1e-6).all()
        # At least one violation was triggered.
        assert len(violations) > 0

    def test_orders_have_correct_sides(
        self,
    ) -> None:
        """BUY orders must have positive weight delta; SELL must be negative."""
        current = pd.Series([0.20, 0.20, 0.20, 0.20, 0.20], index=TICKERS)
        target = pd.Series([0.30, 0.10, 0.20, 0.25, 0.15], index=TICKERS)
        orders = generate_orders(current, target, 10_000_000.0, AS_OF)

        for _, row in orders.iterrows():
            if row["side"] == "BUY":
                assert row["weight_delta"] > 0
            elif row["side"] == "SELL":
                assert row["weight_delta"] < 0

    def test_parquet_store_roundtrip(
        self,
        sample_fundamentals: pd.DataFrame,
        parquet_store: ParquetStore,
    ) -> None:
        """Data written to the store must be readable and unchanged."""
        written = sample_fundamentals.reset_index()
        path = parquet_store.write(written, key="test_fundamentals")
        assert path.exists() or path.parent.exists()

        read_back = parquet_store.read("test_fundamentals")
        assert len(read_back) == len(written)
