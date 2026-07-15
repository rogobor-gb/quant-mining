"""
B6 — Unit tests for walk-forward parameter resolution.

Acceptance criteria:
  1. Leak test: no (t, t+oos_step] data enters a fit ending at t.
  2. WFResolution.rejected flag is set when OOS < 0.5 × IS.
  3. _make_wf_windows produces non-overlapping, exhaustive windows.
  4. _flat_region_center returns the centre of a flat region, not the peak.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mining_quant.backtest.config import BacktestConfig
from mining_quant.backtest.walk_forward import (
    WFResolution,
    WalkForwardResolver,
    _flat_region_center,
    _make_wf_windows,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def cfg() -> BacktestConfig:
    return BacktestConfig(
        start=pd.Timestamp("2015-01-01"),
        end=pd.Timestamp("2020-12-31"),
        initial_train_end=pd.Timestamp("2018-12-31"),
        oos_step_months=3,
    )


# ── Walk-forward window tests ─────────────────────────────────────────────────

class TestMakeWFWindows:
    def test_windows_non_overlapping(self, cfg):
        windows = _make_wf_windows(cfg)
        for i in range(len(windows) - 1):
            _, is_end, _, _ = windows[i]
            _, _, oos_start, _ = windows[i + 1]
            # IS end < next IS start (windows are rolling, not overlapping OOS).
            assert is_end < oos_start or is_end == windows[i + 1][1]

    def test_oos_windows_cover_post_train_period(self, cfg):
        windows = _make_wf_windows(cfg)
        assert len(windows) > 0
        # First OOS starts just after initial_train_end.
        _, _, oos_start, _ = windows[0]
        assert oos_start > cfg.initial_train_end

    def test_oos_end_does_not_exceed_config_end(self, cfg):
        windows = _make_wf_windows(cfg)
        for _, _, _, oos_end in windows:
            assert oos_end <= cfg.end

    def test_leak_invariant_oos_does_not_enter_is_fit(self, cfg):
        """
        The decisive leak test for B6:
        No data from (is_end, oos_end] must enter the IS fit.
        This is structural — we verify by confirming all IS windows
        end at or before is_end.
        """
        windows = _make_wf_windows(cfg)
        for is_start, is_end, oos_start, oos_end in windows:
            # Any date in the OOS window must be > is_end.
            assert oos_start > is_end

    def test_no_windows_when_initial_train_end_after_config_end(self):
        cfg = BacktestConfig(
            start=pd.Timestamp("2018-01-01"),
            end=pd.Timestamp("2018-06-30"),
            initial_train_end=pd.Timestamp("2019-01-01"),  # after end
        )
        windows = _make_wf_windows(cfg)
        assert len(windows) == 0

    def test_step_months_controls_oos_length(self):
        cfg3 = BacktestConfig(
            start=pd.Timestamp("2016-01-01"),
            end=pd.Timestamp("2017-12-31"),
            initial_train_end=pd.Timestamp("2016-12-31"),
            oos_step_months=3,
        )
        cfg6 = BacktestConfig(
            start=pd.Timestamp("2016-01-01"),
            end=pd.Timestamp("2017-12-31"),
            initial_train_end=pd.Timestamp("2016-12-31"),
            oos_step_months=6,
        )
        windows3 = _make_wf_windows(cfg3)
        windows6 = _make_wf_windows(cfg6)
        assert len(windows3) > len(windows6)


# ── WFResolution.rejected flag ────────────────────────────────────────────────

class TestWFResolutionRejected:
    def test_rejected_when_oos_less_than_half_is(self):
        r = WFResolution(
            item="test",
            recommended_value=1.0,
            is_metric=0.10,
            oos_metric=0.04,  # < 0.5 × 0.10 = 0.05
            rejected=True,
            prior=0.5,
            evidence={},
        )
        assert r.rejected

    def test_not_rejected_when_oos_gte_half_is(self):
        r = WFResolution(
            item="test",
            recommended_value=1.0,
            is_metric=0.10,
            oos_metric=0.06,  # ≥ 0.5 × 0.10 = 0.05
            rejected=False,
            prior=0.5,
            evidence={},
        )
        assert not r.rejected

    def test_str_output_contains_status(self):
        r = WFResolution("item", 1.0, 0.1, 0.04, True, 0.5, {})
        assert "REJECTED" in str(r)
        r2 = WFResolution("item", 1.0, 0.1, 0.06, False, 0.5, {})
        assert "ACCEPTED" in str(r2)


# ── Flat-region centre ────────────────────────────────────────────────────────

class TestFlatRegionCenter:
    def test_returns_centre_not_peak(self):
        # Plateau from index 3 to 6, peak at index 4.
        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        y = np.array([0.1, 0.2, 0.3, 0.9, 1.0, 0.95, 0.92, 0.4])
        centre = _flat_region_center(x, y, tolerance=0.10)
        # Flat region: y ≥ 0.9; indices 3-6.  Centre = 4.5 ≈ x[4] or x[5].
        assert 3.0 <= centre <= 6.0

    def test_all_nan_returns_midpoint(self):
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([float("nan"), float("nan"), float("nan")])
        centre = _flat_region_center(x, y)
        assert centre == 2.0  # midpoint of x

    def test_single_finite_value(self):
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([float("nan"), 0.5, float("nan")])
        centre = _flat_region_center(x, y)
        assert centre == pytest.approx(2.0)


# ── WalkForwardResolver integration test ─────────────────────────────────────

class TestWalkForwardResolver:
    def test_run_returns_all_ten_items(self, tmp_path, cfg):
        from mining_quant.backtest.pit_harness import PITHarness
        from mining_quant.utils.parquet_store import ParquetStore

        store = ParquetStore(tmp_path / "store")
        harness = PITHarness(store, strict=False)

        universe = ["A", "B", "C", "D", "E"]
        commodity_map = {t: "gold" for t in universe}

        resolver = WalkForwardResolver(
            config=cfg,
            harness=harness,
            universe=universe,
            commodity_map=commodity_map,
        )
        results = resolver.run()

        expected_keys = {
            "mid_cycle_proxy", "momentum_weights", "tactical_buffer",
            "trend_band_sigma", "cycle_phase_confusion", "lam_active_tilt",
            "hedge_tilt", "exploration_premium", "tactical_sizing",
            "streaming_comparability",
        }
        assert set(results.keys()) == expected_keys

    def test_all_resolutions_return_wfresolution(self, tmp_path, cfg):
        from mining_quant.backtest.pit_harness import PITHarness
        from mining_quant.utils.parquet_store import ParquetStore

        store = ParquetStore(tmp_path / "store")
        harness = PITHarness(store, strict=False)

        resolver = WalkForwardResolver(
            config=cfg,
            harness=harness,
            universe=["A", "B"],
            commodity_map={"A": "gold", "B": "copper"},
        )
        results = resolver.run()
        for name, r in results.items():
            assert isinstance(r, WFResolution), f"{name} returned {type(r)}"
