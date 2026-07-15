"""
Rebalance Engine — orchestrates the full pipeline at each rebalance frequency.

Daily:     momentum + tactical sleeve update
Weekly:    value scores + tactical sleeve + active score
Monthly:   full pipeline — all factors, 2D regime, all sleeves, vol-targeting
Quarterly: monthly + NAV model refresh + universe review

TC model: tiered group cost (Large/Mid/Small) rather than participation-aware
square-root formula (see transaction_cost.py for justification).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from mining_quant.cycle.cycle_classifier import CycleClassifier, RegimeResult
from mining_quant.etf_shadow.active_score import compute_active_score
from mining_quant.etf_shadow.shadow_portfolio import ETFShadowPortfolio
from mining_quant.factors.composite_score import CompositeScoreEngine
from mining_quant.factors.momentum_factor import MomentumFactor
from mining_quant.factors.quality_factor import QualityFactor
from mining_quant.factors.value_factor import ValueFactor
from mining_quant.portfolio.constraint_checker import ConstraintChecker
from mining_quant.portfolio.risk_parity import RiskParityOptimiser
from mining_quant.portfolio.sleeve_constructor import SleeveConstructor
from mining_quant.portfolio.transaction_cost import (
    apply_cost_buffer,
    estimate_transaction_costs,
    total_rebalance_cost,
)
from mining_quant.utils.audit_log import AuditLog
from mining_quant.utils.parquet_store import ParquetStore

from .order_generator import generate_orders


class RebalanceEngine:
    """Orchestrate a full rebalance cycle end-to-end.

    Parameters
    ----------
    universe : list of str
        Canonical universe tickers.
    commodity_map : dict
        Ticker → primary commodity.
    store : ParquetStore
    audit_log : AuditLog
    portfolio_nav : float
        Current portfolio NAV in USD.
    sleeve_weights : dict or None
        Capital budget per sleeve, e.g.
        ``{"core": 0.55, "tactical": 0.35, "hedge": 0.10}``.
    portfolio_vol_target : float
        Annualised portfolio vol target. Default 0.15 (15 %).
    params_file : Path or None
        Path to ``cycle_params.yaml``. Passed to the ``CycleClassifier``.

    Notes
    -----
    The engine reads data from the ParquetStore (pre-populated by
    ingestors) and writes orders to ``store``.

    Vol-targeting summary
    ~~~~~~~~~~~~~~~~~~~~~
    1. Risk parity weights are computed across the full universe.
    2. Each sleeve selects its top-N names and inherits their RP weights.
    3. The sleeve is scaled so its standalone vol ≈ ρ_sleeve × σ_portfolio.
    4. Sleeves are combined using capital budget fractions.
    5. After combination, the constraint checker enforces hard limits.

    Transaction cost model
    ~~~~~~~~~~~~~~~~~~~~~~
    Tiered flat-spread by liquidity bucket (Large 10 bps / Mid 18 bps /
    Small 28 bps round-trip). A 150 bp buffer suppresses trivial rebalances
    in the Core sleeve; 20 bp is applied for daily tactical updates.
    """

    def __init__(
        self,
        universe: list[str],
        commodity_map: dict[str, str],
        store: ParquetStore,
        audit_log: AuditLog,
        portfolio_nav: float = 10_000_000.0,
        sleeve_weights: dict[str, float] | None = None,
        portfolio_vol_target: float = 0.15,
        params_file: Path | None = None,
    ) -> None:
        self._universe = universe
        self._commodity_map = commodity_map
        self._store = store
        self._audit_log = audit_log
        self._nav = portfolio_nav
        self._sleeve_weights = sleeve_weights or {
            "core": 0.55,
            "tactical": 0.35,
            "hedge": 0.10,
        }
        self._vol_target = portfolio_vol_target

        # Sub-components.
        self._quality  = QualityFactor(universe=universe)
        self._value    = ValueFactor(universe=universe)
        self._momentum = MomentumFactor(universe=universe)
        self._composite = CompositeScoreEngine(
            quality_factor=self._quality,
            value_factor=self._value,
            momentum_factor=self._momentum,
        )
        self._cycle_clf = CycleClassifier(params_file=params_file)
        self._risk_parity = RiskParityOptimiser()
        self._sleeve_ctor = SleeveConstructor(
            portfolio_vol_target=portfolio_vol_target,
            sleeve_vol_alloc={k: v for k, v in (sleeve_weights or {
                "core": 0.55, "tactical": 0.35, "hedge": 0.10
            }).items()},
        )
        self._constraint = ConstraintChecker()
        self._shadow = ETFShadowPortfolio()

    # ------------------------------------------------------------------ public

    def run_daily_rebalance(
        self,
        as_of_date: pd.Timestamp,
        current_weights: pd.Series | None = None,
    ) -> pd.DataFrame:
        """Update momentum scores and tactical sleeve only.

        Parameters
        ----------
        as_of_date : pd.Timestamp
        current_weights : pd.Series or None
            Current holdings. If None, assumed equal-weighted.

        Returns
        -------
        pd.DataFrame
            Orders DataFrame with TC estimates.
        """
        data = self._load_data(as_of_date, include_fundamentals=False)
        if not data:
            return pd.DataFrame()

        regime = self._get_regime(data, as_of_date)
        cycle_phase = regime.phase if regime is not None else "mid_upcycle"

        momentum_scores = self._momentum.score(data, as_of_date)
        active_scores = self._get_active_scores(data, momentum_scores, as_of_date)

        tactical = self._sleeve_ctor.build_tactical_sleeve(
            active_scores=active_scores,
            momentum_scores=momentum_scores,
            cycle_phase=cycle_phase,
        )

        current = current_weights if current_weights is not None else pd.Series(
            1.0 / len(self._universe), index=self._universe
        )

        target_tactical = tactical * self._sleeve_weights.get("tactical", 0.35)
        buffered = apply_cost_buffer(target_tactical, current, buffer_bps=20.0)

        adjusted, _ = self._constraint.check(buffered, self._commodity_map)
        return generate_orders(current, adjusted, self._nav, as_of_date)

    def run_monthly_rebalance(
        self,
        as_of_date: pd.Timestamp,
        current_weights: pd.Series | None = None,
    ) -> tuple[pd.DataFrame, dict]:
        """Full pipeline: 2D regime, all factors, all three sleeves, vol-targeting.

        Parameters
        ----------
        as_of_date : pd.Timestamp
        current_weights : pd.Series or None

        Returns
        -------
        tuple[pd.DataFrame, dict]
            (orders_df, rebalance_summary_dict)
        """
        data = self._load_data(as_of_date, include_fundamentals=True)
        if not data:
            return pd.DataFrame(), {}

        # ── Regime ────────────────────────────────────────────────────────────
        regime = self._get_regime(data, as_of_date)
        cycle_phase = regime.phase if regime is not None else "mid_upcycle"

        # ── Factor scores ─────────────────────────────────────────────────────
        composite_df = self._composite.compute(data, cycle_phase, as_of_date)
        composite_scores = composite_df["composite"]

        active_scores = self._get_active_scores(data, composite_scores, as_of_date)

        # ── Risk parity covariance ────────────────────────────────────────────
        prices_wide = data.get("prices_wide")
        cov_matrix: np.ndarray | None = None

        if prices_wide is not None and not prices_wide.empty:
            returns = prices_wide.pct_change().dropna()
            self._risk_parity.fit(returns, window=252, as_of_date=as_of_date)
            rp_weights = self._risk_parity.optimise()
            cov_matrix = self._risk_parity.cov_matrix_
        else:
            rp_weights = pd.Series(
                1.0 / len(self._universe), index=self._universe
            )

        # ── Build sleeves ─────────────────────────────────────────────────────
        core     = self._sleeve_ctor.build_core_sleeve(composite_scores, rp_weights)
        tactical = self._sleeve_ctor.build_tactical_sleeve(
            active_scores, composite_df["momentum"], cycle_phase,
            risk_parity_weights=rp_weights,
        )
        hedge    = self._sleeve_ctor.build_hedge_sleeve(
            composite_scores, cycle_phase,
            commodity_map=self._commodity_map,
        )

        # Vol-targeting: scale each sleeve to its risk budget.
        # After scaling, each sleeve's weights already encode the risk budget;
        # combine_sleeves must NOT re-apply sleeve_weights (that would double-count).
        if cov_matrix is not None:
            cov_tickers = self._risk_parity.tickers_
            core     = self._sleeve_ctor.scale_to_vol_target(
                core, cov_matrix, cov_tickers, "core"
            )
            tactical = self._sleeve_ctor.scale_to_vol_target(
                tactical, cov_matrix, cov_tickers, "tactical"
            )
            hedge    = self._sleeve_ctor.scale_to_vol_target(
                hedge, cov_matrix, cov_tickers, "hedge"
            )
            # Vol-scaled path: unit combine (budget already embedded by vol-scaling).
            combined = self._sleeve_ctor.combine_sleeves(core, tactical, hedge)
        else:
            # No covariance estimate — cannot vol-scale; apply capital budgets once.
            import warnings
            warnings.warn(
                "RebalanceEngine: no covariance matrix available — skipping vol-targeting. "
                "Falling back to capital-budget combine. Portfolio vol target not met.",
                UserWarning,
                stacklevel=2,
            )
            combined = self._sleeve_ctor.combine_sleeves(
                core, tactical, hedge, self._sleeve_weights
            )

        current = current_weights if current_weights is not None else pd.Series(
            1.0 / len(self._universe), index=self._universe
        )

        # Core sleeve uses a 150 bp buffer (spec §7.5); the combined target
        # gets the same buffer applied at portfolio level.
        buffered = apply_cost_buffer(combined, current, buffer_bps=150.0)
        # Use finalise() — fixed-point order: caps → normalise longs → bound gross.
        # The old check() → normalise_to_budget() pair had a bug where normalise
        # re-inflated longs after the leverage cap had scaled them down (A3 fix).
        normalised, violations = self._constraint.finalise(
            buffered, self._commodity_map
        )

        # ── Transaction cost estimate ─────────────────────────────────────────
        tc_df = estimate_transaction_costs(
            current_weights=current,
            target_weights=normalised,
            portfolio_nav=self._nav,
        )
        tc_summary = total_rebalance_cost(tc_df, self._nav)

        # ── Audit ─────────────────────────────────────────────────────────────
        summary = {
            "cycle_phase":    cycle_phase,
            "regime":         regime.__dict__ if regime is not None else {},
            "violations":     violations,
            "tc":             tc_summary,
            "coverage": {
                "quality":   composite_df["quality_coverage_ratio"].iloc[0]
                             if "quality_coverage_ratio" in composite_df.columns
                             else None,
                "value":     composite_df["value_coverage_ratio"].iloc[0]
                             if "value_coverage_ratio" in composite_df.columns
                             else None,
                "momentum":  composite_df["momentum_coverage_ratio"].iloc[0]
                             if "momentum_coverage_ratio" in composite_df.columns
                             else None,
            },
        }

        self._audit_log.record(
            module="mining_quant.execution.rebalance_engine",
            function="run_monthly_rebalance",
            as_of_date=as_of_date,
            inputs=summary,
            output=normalised,
            params={"sleeve_weights": self._sleeve_weights},
        )

        orders = generate_orders(current, normalised, self._nav, as_of_date)
        return orders, summary

    # ------------------------------------------------------------------ private

    def _load_data(
        self,
        as_of_date: pd.Timestamp,
        include_fundamentals: bool,
    ) -> dict[str, pd.DataFrame]:
        """Load all required data from the ParquetStore.

        Parameters
        ----------
        as_of_date : pd.Timestamp
        include_fundamentals : bool

        Returns
        -------
        dict of str → pd.DataFrame
        """
        data: dict[str, pd.DataFrame] = {}

        keys_always = [
            "prices", "commodity_prices", "macro",
            "mid_cycle_prices",
        ]
        keys_fundamentals = [
            "fundamentals", "fmp_fundamentals",
            "mining_metrics", "etf_holdings", "lme_inventories",
        ]

        for key in keys_always:
            try:
                data[key] = self._store.read(key, as_of_date=as_of_date)
            except FileNotFoundError:
                pass

        if include_fundamentals:
            for key in keys_fundamentals:
                try:
                    data[key] = self._store.read(key, as_of_date=as_of_date)
                except FileNotFoundError:
                    pass

        # Build wide price matrix for risk parity.
        if "prices" in data and not data["prices"].empty:
            try:
                prices = data["prices"]
                if isinstance(prices.index, pd.MultiIndex):
                    data["prices_wide"] = prices["adj_close"].unstack(level="ticker")
                else:
                    data["prices_wide"] = prices
            except (KeyError, ValueError):
                pass

        # Pass universe metadata to factors that need it (e.g. ValueFactor P/NAV gate).
        data["universe"] = [
            {"ticker": t, "primary_commodity": self._commodity_map.get(t, "")}
            for t in self._universe
        ]

        return data

    def _get_regime(
        self,
        data: dict,
        as_of_date: pd.Timestamp,
    ) -> RegimeResult | None:
        """Classify the 2D commodity cycle regime.

        Uses ``commodity_prices`` and ``mid_cycle_prices`` from the data
        dictionary.  Falls back to a mid_upcycle default on failure.

        Parameters
        ----------
        data : dict
        as_of_date : pd.Timestamp

        Returns
        -------
        RegimeResult or None
        """
        commodity_prices = data.get("commodity_prices")
        mid_cycle_prices = data.get("mid_cycle_prices")

        if commodity_prices is None or commodity_prices.empty:
            warnings.warn(
                "RebalanceEngine: commodity_prices not available; "
                "cannot classify regime. Using default mid_upcycle.",
                UserWarning,
                stacklevel=2,
            )
            return None

        if mid_cycle_prices is None or mid_cycle_prices.empty:
            warnings.warn(
                "RebalanceEngine: mid_cycle_prices not available; "
                "using last commodity price as mid-cycle approximation.",
                UserWarning,
                stacklevel=2,
            )
            mid_cycle_prices = commodity_prices.iloc[-1]

        try:
            return self._cycle_clf.classify(
                commodity_prices=commodity_prices,
                mid_cycle_prices=mid_cycle_prices,
                as_of=as_of_date,
            )
        except Exception as exc:
            warnings.warn(
                f"RebalanceEngine: regime classification failed ({exc}). "
                "Using default mid_upcycle.",
                UserWarning,
                stacklevel=2,
            )
            return None

    def _get_active_scores(
        self,
        data: dict,
        composite_scores: pd.Series,
        as_of_date: pd.Timestamp,
    ) -> pd.Series:
        """Compute active scores vs. ETF shadow portfolio.

        Parameters
        ----------
        data : dict
        composite_scores : pd.Series
        as_of_date : pd.Timestamp

        Returns
        -------
        pd.Series
        """
        etf_holdings = data.get("etf_holdings")
        if etf_holdings is not None and not etf_holdings.empty:
            shadow_weights = self._shadow.build_shadow_weights(
                etf_holdings, self._universe, as_of_date
            )
        else:
            shadow_weights = pd.Series(0.0, index=self._universe)

        return compute_active_score(composite_scores, shadow_weights)
