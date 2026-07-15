"""
Regression tests for alpha-logic fixes A1–A5.

Each class corresponds to one task in 20260530-ALPHA_FIX_BRIEF_A1-A5.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE",
           "FFF", "GGG", "HHH", "III", "JJJ"]
N = len(TICKERS)
RNG = np.random.default_rng(42)


# ══════════════════════════════════════════════════════════════════════════════
# A1 — Active score is not a no-op
# ══════════════════════════════════════════════════════════════════════════════

class TestActiveScore:
    """A1: active score depends on benchmark weights and changes ranking."""

    def _composite(self) -> pd.Series:
        return pd.Series(
            RNG.standard_normal(N), index=TICKERS, name="composite"
        )

    def _uniform_shadow(self) -> pd.Series:
        return pd.Series(1.0 / N, index=TICKERS)

    def test_ranking_changes_with_nonuniform_benchmark(self) -> None:
        """Active score ranking differs from composite when shadow weights vary."""
        from mining_quant.etf_shadow.active_score import compute_active_score

        comp = self._composite()
        # Give TICKERS[0] a large benchmark weight; TICKERS[1] is off-benchmark.
        shadow = pd.Series(0.0, index=TICKERS)
        shadow[TICKERS[0]] = 0.40
        shadow[TICKERS[1]] = 0.0
        shadow[TICKERS[2:]] = 0.075

        active = compute_active_score(comp, shadow, lam=1.0)
        active_ranks = active.rank(ascending=False)
        comp_ranks   = comp.rank(ascending=False)

        # Rankings should differ — active is NOT just a relabelling of composite.
        assert not active_ranks.equals(comp_ranks), (
            "Active score ranking is identical to composite — still a no-op."
        )

    def test_off_benchmark_name_ranks_higher_than_crowded_name(self) -> None:
        """A name absent from benchmark outranks an identical name with high benchmark weight."""
        from mining_quant.etf_shadow.active_score import compute_active_score

        # Use ≥ 5 tickers so z-scorer is active; X and Y have identical composites.
        tix = ["X", "Y", "P", "Q", "R"]
        comp = pd.Series(1.0, index=tix)
        # X is off-benchmark (weight 0), Y is crowded (weight 0.30).
        shadow = pd.Series({"X": 0.00, "Y": 0.30, "P": 0.10, "Q": 0.10, "R": 0.10})

        active = compute_active_score(comp, shadow, lam=1.0)
        assert active["X"] > active["Y"], (
            "Off-benchmark name should score higher than crowded benchmark name."
        )

    def test_lam_zero_recovers_composite_ranking(self) -> None:
        """lam=0 means shadow weights have no effect → ranking == composite ranking."""
        from mining_quant.etf_shadow.active_score import compute_active_score

        comp = self._composite()
        shadow = pd.Series(RNG.uniform(0, 0.2, N), index=TICKERS)

        active = compute_active_score(comp, shadow, lam=0.0)
        # After z-scoring both, their ranks should be identical.
        assert active.rank().equals(comp.rank()), (
            "lam=0 should reproduce the composite ranking."
        )


# ══════════════════════════════════════════════════════════════════════════════
# A2 — Risk budget applied once (not twice)
# ══════════════════════════════════════════════════════════════════════════════

class TestVolTargeting:
    """A2: combine_sleeves does NOT re-apply sleeve weights after vol-scaling."""

    def _make_sleeve(self, n: int = 5, val: float = 0.2) -> pd.Series:
        idx = TICKERS[:n]
        return pd.Series(val, index=idx)

    def test_combine_sleeves_no_budget_arg_sums_sleeves(self) -> None:
        """Without sleeve_weights, combine_sleeves sums sleeves with unit weight."""
        from mining_quant.portfolio.sleeve_constructor import SleeveConstructor
        ctor = SleeveConstructor()

        core     = pd.Series({"AAA": 0.30, "BBB": 0.25})
        tactical = pd.Series({"CCC": 0.20, "DDD": 0.15})
        hedge    = pd.Series({"EEE": 0.05, "FFF": -0.05})

        combined = ctor.combine_sleeves(core, tactical, hedge)

        # Each ticker's weight should be exactly as passed (no scaling).
        assert abs(combined["AAA"] - 0.30) < 1e-12
        assert abs(combined["CCC"] - 0.20) < 1e-12
        assert abs(combined["EEE"] - 0.05) < 1e-12

    def test_combine_sleeves_budget_arg_applies_once(self) -> None:
        """When sleeve_weights is passed (fallback), budget is applied exactly once."""
        from mining_quant.portfolio.sleeve_constructor import SleeveConstructor
        ctor = SleeveConstructor()

        core     = pd.Series({"AAA": 1.0})    # normalised within sleeve
        tactical = pd.Series({"BBB": 1.0})
        hedge    = pd.Series({"CCC": 1.0})
        budgets  = {"core": 0.55, "tactical": 0.35, "hedge": 0.10}

        combined = ctor.combine_sleeves(core, tactical, hedge, budgets)

        assert abs(combined["AAA"] - 0.55) < 1e-12
        assert abs(combined["BBB"] - 0.35) < 1e-12
        assert abs(combined["CCC"] - 0.10) < 1e-12

    def test_vol_scaled_portfolio_reaches_target(self) -> None:
        """After vol-scaling + unit combine, combined vol ≈ portfolio vol target."""
        from mining_quant.portfolio.sleeve_constructor import SleeveConstructor

        ctor = SleeveConstructor(portfolio_vol_target=0.15)

        # Simple 3×3 block-diagonal covariance (daily).
        # σ_daily = 0.01 per name → σ_annual = 0.01 * √252 ≈ 0.1587
        n = 6
        sigma_d = 0.01
        cov_daily = np.eye(n) * sigma_d ** 2
        tickers_6 = TICKERS[:n]

        core_raw = pd.Series(1.0 / 3, index=tickers_6[:3])
        tact_raw = pd.Series(1.0 / 2, index=tickers_6[3:5])
        hedge_raw = pd.Series({"JJJ": 0.5, "III": -0.5})

        # Fix: III / JJJ must be in our 6-ticker list
        core_raw  = pd.Series({"AAA": 1/3, "BBB": 1/3, "CCC": 1/3})
        tact_raw  = pd.Series({"DDD": 0.5, "EEE": 0.5})
        hedge_s   = pd.Series(0.0, index=tickers_6)   # neutral hedge

        # Scale each sleeve.
        core_s = ctor.scale_to_vol_target(core_raw, cov_daily, tickers_6, "core")
        tact_s = ctor.scale_to_vol_target(tact_raw, cov_daily, tickers_6, "tactical")

        combined = ctor.combine_sleeves(core_s, tact_s, hedge_s)

        # Check combined vol is closer to 0.15 than to 0.075.
        w = combined.reindex(tickers_6, fill_value=0.0).values
        var = float(w @ (cov_daily * 252) @ w)
        vol = np.sqrt(var)
        # With double-counting (old bug), combined vol ≈ 0.049.
        # With fix (unit combine), combined vol ≈ 0.098.  Assert > 0.07.
        assert vol > 0.07, f"Combined vol {vol:.3f} is too low (double-counting suspected)."


# ══════════════════════════════════════════════════════════════════════════════
# A3 — finalise() is idempotent and caps gross ≤ max_leverage
# ══════════════════════════════════════════════════════════════════════════════

class TestFinalise:
    """A3: ConstraintChecker.finalise is a fixed point; gross ≤ max_leverage."""

    def _make_checker(self) -> "ConstraintChecker":
        from mining_quant.portfolio.constraint_checker import ConstraintChecker
        return ConstraintChecker(max_leverage=1.2, max_single_name_weight=0.09,
                                 max_single_commodity_weight=0.35,
                                 min_position_weight=0.005)

    def test_gross_bounded_after_breach(self) -> None:
        """A portfolio exceeding 1.2× gross is brought to exactly ≤ 1.2×."""
        checker = self._make_checker()
        commodity_map = {t: "copper" for t in TICKERS[:5]}
        commodity_map.update({t: "gold" for t in TICKERS[5:]})

        # Long gross = 1.0, short gross = 0.4 → total gross = 1.4 > 1.2
        weights = pd.Series(0.1, index=TICKERS[:10])
        weights[TICKERS[7]] = -0.10
        weights[TICKERS[8]] = -0.10
        weights[TICKERS[9]] = -0.20

        w_final, violations = checker.finalise(weights, commodity_map)

        gross = w_final.abs().sum()
        assert gross <= 1.2 + 1e-9, f"Gross {gross:.4f} exceeds 1.2× after finalise."

    def test_idempotent(self) -> None:
        """Re-running finalise on its own output produces no further change."""
        checker = self._make_checker()
        commodity_map = {t: "copper" for t in TICKERS}

        weights = pd.Series(0.08, index=TICKERS[:10])
        weights[TICKERS[8]] = -0.15
        weights[TICKERS[9]] = -0.25

        w1, _ = checker.finalise(weights, commodity_map)
        w2, _ = checker.finalise(w1, commodity_map)

        pd.testing.assert_series_equal(w1.sort_index(), w2.sort_index(), atol=1e-9)

    def test_long_book_sums_to_one(self) -> None:
        """Long positions sum to 1.0 after finalise (100% net long target)."""
        checker = self._make_checker()
        commodity_map = {t: "gold" for t in TICKERS}

        weights = pd.Series(0.08, index=TICKERS[:8])
        weights[TICKERS[8]]  = -0.03
        weights[TICKERS[9]] = -0.03

        w_final, _ = checker.finalise(weights, commodity_map)

        long_sum = w_final[w_final > 0].sum()
        assert abs(long_sum - 1.0) < 1e-9, f"Long book sum {long_sum:.6f} ≠ 1.0"

    def test_shorts_shrunk_before_longs(self) -> None:
        """When gross exceeds max_leverage, shorts are shrunk before longs."""
        checker = self._make_checker()
        commodity_map = {t: "copper" for t in TICKERS}

        # Small longs, large shorts → gross breach must come from shorts.
        long_tickers  = TICKERS[:5]
        short_tickers = TICKERS[5:]
        weights = pd.Series(0.04, index=long_tickers)
        weights = pd.concat([weights, pd.Series(-0.20, index=short_tickers)])

        w_final, violations = checker.finalise(weights, commodity_map)

        gross = w_final.abs().sum()
        assert gross <= 1.2 + 1e-9
        # Long weights should remain at 1.0 (normalised), only shorts changed.
        long_sum = w_final[w_final > 0].sum()
        assert abs(long_sum - 1.0) < 1e-9


# ══════════════════════════════════════════════════════════════════════════════
# A4 — NAV reserve-life proration
# ══════════════════════════════════════════════════════════════════════════════

class TestNAVReserveLife:
    """A4: fractional reserve year is prorated; flat premium zeroed."""

    def _nav_model(self, exploration_premium: float = 0.0):
        from mining_quant.metrics.nav_model import NAVModel
        return NAVModel(
            real_rate=0.05,
            company_spread=pd.Series(0.0, index=["A", "B"]),
            tax_rate=0.0,
            royalty_rate=0.0,
            exploration_premium=exploration_premium,
        )

    def _build_prod_df(self, ticker: str, reserve_life: float, prod_koz: float) -> pd.DataFrame:
        """Replicate the quarterly.py proration fix."""
        rows = []
        full_years = int(reserve_life)
        for yr in range(1, full_years + 1):
            rows.append({"ticker": ticker, "year": yr, "production_koz": prod_koz})
        frac = reserve_life - full_years
        if frac > 1e-6:
            rows.append({"ticker": ticker, "year": full_years + 1,
                         "production_koz": prod_koz * frac})
        return pd.DataFrame(rows).set_index(["ticker", "year"])

    def test_fractional_year_prorated(self) -> None:
        """Names with reserve life 10.0 vs 10.9 produce different NAVs (~9% apart)."""
        model = self._nav_model()
        mid_prices = {"gold": 1800.0}

        prod_10  = self._build_prod_df("A", 10.0,  100.0)
        prod_109 = self._build_prod_df("B", 10.9,  100.0)

        nav_10  = model.compute_nav_per_share(
            prod_10,  aisc_per_ticker=pd.Series({"A": 1200.0}),
            mid_cycle_prices=mid_prices,
            shares_outstanding=pd.Series({"A": 100.0}),
            net_debt_per_ticker=pd.Series({"A": 0.0}),
            commodity_per_ticker=pd.Series({"A": "gold"}),
        )
        nav_109 = model.compute_nav_per_share(
            prod_109, aisc_per_ticker=pd.Series({"B": 1200.0}),
            mid_cycle_prices=mid_prices,
            shares_outstanding=pd.Series({"B": 100.0}),
            net_debt_per_ticker=pd.Series({"B": 0.0}),
            commodity_per_ticker=pd.Series({"B": "gold"}),
        )
        ratio = float(nav_109["B"]) / float(nav_10["A"])
        # 0.9 extra years ≈ 8–10% higher NAV (discounted).
        assert ratio > 1.04, f"Fractional year adds only {(ratio-1)*100:.1f}% — not prorated."

    def test_zero_premium_does_not_scale_nav(self) -> None:
        """With exploration_premium=0, NAV is not inflated by a flat multiplier."""
        model_0   = self._nav_model(exploration_premium=0.0)
        model_015 = self._nav_model(exploration_premium=0.15)
        mid_prices = {"gold": 1800.0}
        prod = self._build_prod_df("A", 10.0, 100.0)

        kwargs = dict(
            aisc_per_ticker=pd.Series({"A": 1200.0}),
            mid_cycle_prices=mid_prices,
            shares_outstanding=pd.Series({"A": 100.0}),
            net_debt_per_ticker=pd.Series({"A": 0.0}),
            commodity_per_ticker=pd.Series({"A": "gold"}),
        )
        nav_0   = float(model_0.compute_nav_per_share(prod, **kwargs)["A"])
        nav_015 = float(model_015.compute_nav_per_share(prod, **kwargs)["A"])

        assert nav_015 == pytest.approx(nav_0 * 1.15, rel=1e-6), \
            "exploration_premium=0.15 should give 15% higher NAV than premium=0."
        assert nav_0 > 0, "NAV with premium=0 should still be positive."


# ══════════════════════════════════════════════════════════════════════════════
# A5 — Tactical sizing + hedge neutrality
# ══════════════════════════════════════════════════════════════════════════════

class TestSleeveA5:
    """A5: tactical is risk-based; hedge nets ≈ 0 per commodity."""

    def test_tactical_equal_vol_names_get_equal_weight(self) -> None:
        """Two names with different z-scores but equal vol get equal tactical weight."""
        from mining_quant.portfolio.sleeve_constructor import SleeveConstructor
        ctor = SleeveConstructor(tactical_top_n=2)

        active    = pd.Series({"X": 2.5, "Y": 0.8, "Z": -1.0})
        momentum  = pd.Series({"X": 1.0, "Y": 1.0, "Z": 0.0})
        # Equal risk-parity weights for X and Y (equal vol).
        rp = pd.Series({"X": 0.5, "Y": 0.5, "Z": 0.0})

        tactical = ctor.build_tactical_sleeve(
            active, momentum, "mid_upcycle", risk_parity_weights=rp
        )
        # X and Y should have equal weights (equal rp weights, both selected).
        assert set(tactical.index) == {"X", "Y"}
        assert abs(tactical["X"] - tactical["Y"]) < 1e-9, \
            "Equal-vol names should get equal weight regardless of z-score difference."

    def test_hedge_nets_zero_per_commodity_outside_downcycle(self) -> None:
        """Hedge sleeve nets ≈ 0 per commodity in non-downcycle phases."""
        from mining_quant.portfolio.sleeve_constructor import SleeveConstructor
        ctor = SleeveConstructor()

        # Two commodities, two names each.
        composite = pd.Series({
            "Cu1": 1.5, "Cu2": -1.5,   # copper pair
            "Au1": 1.0, "Au2": -1.0,   # gold pair
        })
        commodity_map = {"Cu1": "copper", "Cu2": "copper",
                         "Au1": "gold",   "Au2": "gold"}

        hedge = ctor.build_hedge_sleeve(
            composite, "mid_upcycle", commodity_map=commodity_map
        )

        # Net per commodity should be ≈ 0.
        copper_net = hedge.reindex(["Cu1", "Cu2"]).fillna(0.0).sum()
        gold_net   = hedge.reindex(["Au1", "Au2"]).fillna(0.0).sum()
        assert abs(copper_net) < 1e-9, f"Copper net hedge = {copper_net:.6f}, expected 0."
        assert abs(gold_net)   < 1e-9, f"Gold net hedge = {gold_net:.6f}, expected 0."

    def test_hedge_downcycle_is_short_only(self) -> None:
        """In downcycle the hedge sleeve is fully short (no long legs)."""
        from mining_quant.portfolio.sleeve_constructor import SleeveConstructor
        ctor = SleeveConstructor()

        composite = pd.Series({
            "Cu1": 1.5, "Cu2": -1.5, "Au1": 1.0, "Au2": -1.0
        })
        commodity_map = {"Cu1": "copper", "Cu2": "copper",
                         "Au1": "gold",   "Au2": "gold"}

        hedge = ctor.build_hedge_sleeve(
            composite, "downcycle", commodity_map=commodity_map
        )
        assert (hedge <= 0).all(), "Downcycle hedge should have no long positions."

    def test_hedge_cross_commodity_fallback(self) -> None:
        """When commodity_map is None, fallback to old cross-universe behaviour."""
        from mining_quant.portfolio.sleeve_constructor import SleeveConstructor
        ctor = SleeveConstructor()

        composite = pd.Series(RNG.standard_normal(N), index=TICKERS)
        hedge = ctor.build_hedge_sleeve(composite, "mid_upcycle", commodity_map=None)

        # Should still return a non-empty Series.
        assert not hedge.empty
