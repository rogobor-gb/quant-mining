"""
B1 — Unit tests for BacktestConfig and make_date_grid.

Acceptance criteria:
  - make_date_grid returns only business days within bounds.
  - Monthly grid has one date per calendar month.
  - Grid is a subset of the price index when one is provided.
"""

from __future__ import annotations

import pandas as pd
import pytest

from mining_quant.backtest.config import BacktestConfig, make_date_grid


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def cfg_monthly() -> BacktestConfig:
    return BacktestConfig(
        start=pd.Timestamp("2020-01-01"),
        end=pd.Timestamp("2020-12-31"),
        rebalance="monthly",
    )


@pytest.fixture
def cfg_weekly() -> BacktestConfig:
    return BacktestConfig(
        start=pd.Timestamp("2020-01-01"),
        end=pd.Timestamp("2020-03-31"),
        rebalance="weekly",
    )


# ── B1 tests ──────────────────────────────────────────────────────────────────

class TestBacktestConfig:
    def test_defaults(self, cfg_monthly):
        assert cfg_monthly.rebalance == "monthly"
        assert cfg_monthly.forward_horizon_days == 21
        assert cfg_monthly.oos_step_months == 3
        assert cfg_monthly.risk_free_rate == 0.05
        assert cfg_monthly.portfolio_nav == 1_000_000.0

    def test_initial_train_end_default(self, cfg_monthly):
        # Defaults to start + 3 years.
        expected = pd.Timestamp("2020-01-01") + pd.DateOffset(years=3)
        assert cfg_monthly.initial_train_end == expected

    def test_initial_train_end_explicit(self):
        cfg = BacktestConfig(
            start=pd.Timestamp("2015-01-01"),
            end=pd.Timestamp("2025-12-31"),
            initial_train_end=pd.Timestamp("2019-12-31"),
        )
        assert cfg.initial_train_end == pd.Timestamp("2019-12-31")

    def test_frozen_immutable(self, cfg_monthly):
        with pytest.raises(Exception):  # FrozenInstanceError
            cfg_monthly.start = pd.Timestamp("2021-01-01")  # type: ignore[misc]

    def test_rebalances_per_year_monthly(self, cfg_monthly):
        assert cfg_monthly.rebalances_per_year == 12.0

    def test_rebalances_per_year_weekly(self, cfg_weekly):
        assert cfg_weekly.rebalances_per_year == 52.0


class TestMakeDateGrid:
    def test_monthly_one_per_month(self, cfg_monthly):
        grid = make_date_grid(cfg_monthly)
        # Should have exactly 12 dates for 12 months of 2020.
        assert len(grid) == 12

    def test_monthly_all_business_days(self, cfg_monthly):
        grid = make_date_grid(cfg_monthly)
        for d in grid:
            assert d.weekday() < 5, f"{d} is not a business day"

    def test_monthly_within_bounds(self, cfg_monthly):
        grid = make_date_grid(cfg_monthly)
        assert grid.min() >= cfg_monthly.start
        assert grid.max() <= cfg_monthly.end

    def test_monthly_one_date_per_month(self, cfg_monthly):
        grid = make_date_grid(cfg_monthly)
        months = pd.DatetimeIndex(grid).month.tolist()
        assert len(months) == len(set(months)), "More than one date per month"

    def test_monthly_last_business_day(self, cfg_monthly):
        grid = make_date_grid(cfg_monthly)
        # Jan 2020: last business day = 2020-01-31 (Friday).
        assert pd.Timestamp("2020-01-31") in grid
        # Feb 2020: last business day = 2020-02-28 (Friday).
        assert pd.Timestamp("2020-02-28") in grid

    def test_price_index_subset(self, cfg_monthly):
        # Build a price index that excludes some month-end days.
        price_index = pd.bdate_range("2020-01-01", "2020-12-31")
        grid = make_date_grid(cfg_monthly, price_index=price_index)
        assert set(grid).issubset(set(price_index))

    def test_snap_to_nearest_prior_price_date(self):
        """If month-end is not a price date, snap backward to nearest prior."""
        cfg = BacktestConfig(
            start=pd.Timestamp("2020-01-01"),
            end=pd.Timestamp("2020-02-29"),
        )
        # Remove Jan 31 from the price index to force snapping.
        full_index = pd.bdate_range("2020-01-01", "2020-02-29")
        truncated = full_index[full_index != pd.Timestamp("2020-01-31")]
        grid = make_date_grid(cfg, price_index=truncated)
        assert pd.Timestamp("2020-01-31") not in grid
        jan_dates = [d for d in grid if d.month == 1]
        assert len(jan_dates) == 1
        # Should have snapped to the last available date before Jan 31.
        assert jan_dates[0] == pd.Timestamp("2020-01-30")

    def test_weekly_more_dates_than_monthly(self, cfg_weekly):
        monthly_grid = make_date_grid(
            BacktestConfig(
                start=cfg_weekly.start,
                end=cfg_weekly.end,
                rebalance="monthly",
            )
        )
        weekly_grid = make_date_grid(cfg_weekly)
        assert len(weekly_grid) > len(monthly_grid)

    def test_empty_price_index_returns_empty(self):
        cfg = BacktestConfig(
            start=pd.Timestamp("2020-01-01"),
            end=pd.Timestamp("2020-03-31"),
        )
        empty_index = pd.DatetimeIndex([])
        grid = make_date_grid(cfg, price_index=empty_index)
        assert len(grid) == 0
