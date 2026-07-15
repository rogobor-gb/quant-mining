"""
Unit tests for mining_quant.metrics.nav_model.

Mathematical verification of the DCF NAV model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mining_quant.metrics.nav_model import NAVModel


def _make_single_ticker_profile(
    ticker: str,
    years: int,
    production_koz_per_year: float,
) -> pd.DataFrame:
    """Helper: build a simple uniform production profile."""
    records = [(ticker, y, production_koz_per_year) for y in range(1, years + 1)]
    df = pd.DataFrame(records, columns=["ticker", "year", "production_koz"])
    return df.set_index(["ticker", "year"])["production_koz"]


class TestNAVModel:
    """Tests for NAVModel.compute_nav_per_share."""

    def _default_model(self, spread: float = 0.0) -> NAVModel:
        company_spread = pd.Series({"FCX": spread})
        return NAVModel(
            real_rate=0.05,
            company_spread=company_spread,
            tax_rate=0.0,      # zero tax for clean math verification
            royalty_rate=0.0,  # zero royalty for clean math
            exploration_premium=0.0,
        )

    def test_single_period_exact_dcf(self) -> None:
        """One year, one unit of production, spot=100, aisc=0.

        Expected NAV_pre_debt:
            CF_1 = 1000 oz × (100 - 0) / 1000 = $100k / 1000 = $0.1M
            PV   = 0.1 / (1.05)^1 ≈ $0.09524M
        With net_debt=0, NAV = $0.09524M
        shares=1M → NAV/share = $0.09524

        Notes
        -----
        production = 1 koz (1000 oz), spot = $100/oz, aisc = $0/oz
        annual_CF = 1000 oz × $100/oz = $100k
        after tax/royalty = $100k (both zero here)
        PV = $100k / 1.05 = $95,238
        $95,238 / 1000 (koz→$k) / 1000 ($k→$M) = $0.09524M
        shares = 1M → nav_per_share ≈ $0.09524
        """
        model = self._default_model()
        prod = _make_single_ticker_profile("FCX", years=1, production_koz_per_year=1.0)

        result = model.compute_nav_per_share(
            production_profile=prod,
            aisc_per_ticker=pd.Series({"FCX": 0.0}),
            spot_price_per_commodity={"gold": 100.0},
            shares_outstanding=pd.Series({"FCX": 1.0}),  # 1M shares
            net_debt_per_ticker=pd.Series({"FCX": 0.0}),
            commodity_per_ticker=pd.Series({"FCX": "gold"}),
        )

        expected = (1.0 * 100.0) / 1_000.0 / (1.05 ** 1)
        assert abs(result["FCX"] - expected) < 1e-8, (
            f"Expected {expected:.8f}, got {result['FCX']:.8f}"
        )

    def test_higher_discount_rate_gives_lower_nav(self) -> None:
        """Monotonicity: higher discount rate must produce lower NAV."""
        prod = _make_single_ticker_profile("FCX", years=10, production_koz_per_year=100.0)
        shares = pd.Series({"FCX": 100.0})
        net_debt = pd.Series({"FCX": 0.0})
        aisc = pd.Series({"FCX": 800.0})
        spot = {"gold": 1800.0}
        commodity = pd.Series({"FCX": "gold"})

        model_low = NAVModel(
            real_rate=0.05,
            company_spread=pd.Series({"FCX": 0.0}),
            tax_rate=0.0, royalty_rate=0.0, exploration_premium=0.0,
        )
        model_high = NAVModel(
            real_rate=0.10,
            company_spread=pd.Series({"FCX": 0.0}),
            tax_rate=0.0, royalty_rate=0.0, exploration_premium=0.0,
        )

        nav_low = model_low.compute_nav_per_share(prod, aisc, spot, shares, net_debt, None, commodity)
        nav_high = model_high.compute_nav_per_share(prod, aisc, spot, shares, net_debt, None, commodity)

        assert nav_low["FCX"] > nav_high["FCX"], (
            "Higher discount rate must produce a lower NAV."
        )

    def test_higher_spot_gives_higher_nav(self) -> None:
        """Higher commodity price → higher NAV (monotonicity)."""
        prod = _make_single_ticker_profile("FCX", years=5, production_koz_per_year=100.0)
        shares = pd.Series({"FCX": 100.0})
        net_debt = pd.Series({"FCX": 0.0})
        aisc = pd.Series({"FCX": 800.0})
        commodity = pd.Series({"FCX": "gold"})

        model = NAVModel(
            real_rate=0.05,
            company_spread=pd.Series({"FCX": 0.0}),
            tax_rate=0.0, royalty_rate=0.0, exploration_premium=0.0,
        )
        nav_base = model.compute_nav_per_share(prod, aisc, {"gold": 1800.0}, shares, net_debt, None, commodity)
        nav_high = model.compute_nav_per_share(prod, aisc, {"gold": 2200.0}, shares, net_debt, None, commodity)
        assert nav_high["FCX"] > nav_base["FCX"]

    def test_net_debt_reduces_nav(self) -> None:
        """Adding net debt must reduce the NAV per share dollar-for-dollar."""
        prod = _make_single_ticker_profile("FCX", years=5, production_koz_per_year=100.0)
        shares = pd.Series({"FCX": 100.0})
        aisc = pd.Series({"FCX": 800.0})
        commodity = pd.Series({"FCX": "gold"})
        spot = {"gold": 1800.0}

        model = NAVModel(
            real_rate=0.05,
            company_spread=pd.Series({"FCX": 0.0}),
            tax_rate=0.0, royalty_rate=0.0, exploration_premium=0.0,
        )

        nav_no_debt = model.compute_nav_per_share(
            prod, aisc, spot, shares, pd.Series({"FCX": 0.0}), None, commodity
        )
        nav_with_debt = model.compute_nav_per_share(
            prod, aisc, spot, shares, pd.Series({"FCX": 100.0}), None, commodity
        )

        # net_debt=100M, shares=100M → NAV/share diff = $1.00
        diff = nav_no_debt["FCX"] - nav_with_debt["FCX"]
        assert abs(diff - 1.0) < 1e-8, (
            f"Expected NAV/share reduction of $1.00, got ${diff:.6f}"
        )

    def test_invalid_real_rate_raises(self) -> None:
        with pytest.raises(ValueError, match="real_rate"):
            NAVModel(real_rate=0.0, company_spread=pd.Series(dtype=float))

    def test_invalid_tax_rate_raises(self) -> None:
        with pytest.raises(ValueError, match="tax_rate"):
            NAVModel(real_rate=0.05, company_spread=pd.Series(dtype=float), tax_rate=1.5)

    def test_sensitivity_table_has_correct_columns(self) -> None:
        """sensitivity_to_spot must return a DataFrame with the expected columns."""
        prod = _make_single_ticker_profile("FCX", years=5, production_koz_per_year=100.0)
        shares = pd.Series({"FCX": 100.0})
        aisc = pd.Series({"FCX": 800.0})
        net_debt = pd.Series({"FCX": 0.0})
        commodity = pd.Series({"FCX": "gold"})
        spot = {"gold": 1800.0}

        model = NAVModel(
            real_rate=0.05,
            company_spread=pd.Series({"FCX": 0.0}),
            tax_rate=0.0, royalty_rate=0.0, exploration_premium=0.0,
        )
        base_nav = model.compute_nav_per_share(prod, aisc, spot, shares, net_debt, None, commodity)
        sensitivity = model.sensitivity_to_spot(
            base_nav, prod, aisc, spot, shares, net_debt, commodity, delta_pct=0.10
        )

        for col in ["nav_base", "nav_up", "nav_down", "pct_change_up", "pct_change_down"]:
            assert col in sensitivity.columns

    def test_sensitivity_up_positive_down_negative(self) -> None:
        """When aisc < spot, +10% spot should give a positive pct_change_up."""
        prod = _make_single_ticker_profile("FCX", years=5, production_koz_per_year=100.0)
        shares = pd.Series({"FCX": 100.0})
        aisc = pd.Series({"FCX": 800.0})
        net_debt = pd.Series({"FCX": 0.0})
        commodity = pd.Series({"FCX": "gold"})
        spot = {"gold": 1800.0}

        model = NAVModel(
            real_rate=0.05,
            company_spread=pd.Series({"FCX": 0.0}),
            tax_rate=0.0, royalty_rate=0.0, exploration_premium=0.0,
        )
        base_nav = model.compute_nav_per_share(prod, aisc, spot, shares, net_debt, None, commodity)
        sensitivity = model.sensitivity_to_spot(
            base_nav, prod, aisc, spot, shares, net_debt, commodity, delta_pct=0.10
        )

        assert sensitivity.loc["FCX", "pct_change_up"] > 0
        assert sensitivity.loc["FCX", "pct_change_down"] < 0
