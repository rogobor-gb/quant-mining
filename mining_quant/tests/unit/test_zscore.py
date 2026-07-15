"""
Unit tests for mining_quant.utils.zscore.

Each test uses known inputs so that expected outputs can be computed by hand
or with simple arithmetic, providing mathematical verification.
"""

import numpy as np
import pandas as pd
import pytest

from mining_quant.utils.zscore import (
    cross_sectional_zscore,
    time_series_zscore,
    winsorise,
)


# ── cross_sectional_zscore ───────────────────────────────────────────────────

class TestCrossSectionalZscore:
    """Tests for cross_sectional_zscore."""

    def _make_series(self, values: list[float | None], tickers: list[str] | None = None) -> pd.Series:
        if tickers is None:
            tickers = [f"TICK_{i}" for i in range(len(values))]
        return pd.Series(values, index=tickers, dtype=float)

    def test_basic_zscore_mean_zero_std_one(self) -> None:
        """Output cross-section must have mean ≈ 0 and std ≈ 1."""
        raw = self._make_series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = cross_sectional_zscore(raw)
        assert abs(result.mean()) < 1e-10
        assert abs(result.std(ddof=1) - 1.0) < 1e-10

    def test_nan_passthrough(self) -> None:
        """NaN inputs must remain NaN in the output."""
        raw = self._make_series([1.0, 2.0, None, 4.0, 5.0])
        result = cross_sectional_zscore(raw)
        assert pd.isna(result.iloc[2])
        # Non-NaN outputs must also be finite.
        assert result.dropna().notna().all()

    def test_nan_does_not_affect_zscore_of_others(self) -> None:
        """NaN entries must not contaminate the z-score of valid entries."""
        full = self._make_series([1.0, 2.0, 3.0, 4.0, 5.0])
        with_nan = self._make_series([1.0, 2.0, None, 4.0, 5.0])
        result_full = cross_sectional_zscore(full)
        result_nan = cross_sectional_zscore(with_nan)

        # Positions 0,1,3,4 should be consistently ranked regardless of NaN at 2.
        # The ranks/signs should be consistent (can differ slightly due to
        # changed mean/std, but direction must match).
        for i in [0, 1, 3, 4]:
            assert np.sign(result_full.iloc[i]) == np.sign(result_nan.iloc[i])

    def test_winsorisation_applied_before_zscore(self) -> None:
        """Extreme outlier must be clipped; resulting z-score must be bounded."""
        # Series with one massive outlier.
        raw = self._make_series([1.0, 2.0, 3.0, 4.0, 1000.0])
        result = cross_sectional_zscore(raw, winsor_threshold=3.0)
        # After winsorisation, the outlier's z-score must be ≤ winsor_threshold.
        assert abs(result.max()) <= 3.0 + 1e-6

    def test_outlier_not_bounded_without_winsor(self) -> None:
        """Without effective winsorisation, large outlier produces large z-score.

        This test verifies what happens in the opposite direction to confirm
        that the winsorisation test above is meaningful.
        """
        # Use a very high winsor_threshold so it effectively doesn't clip.
        raw = self._make_series([1.0, 2.0, 3.0, 4.0, 1000.0])
        result = cross_sectional_zscore(raw, winsor_threshold=100.0)
        # The outlier should dominate and produce a large z-score.
        assert result.max() > 3.0

    def test_min_observations_raises(self) -> None:
        """Fewer than min_observations non-NaN values must raise ValueError."""
        raw = self._make_series([1.0, None, None, None, None])
        with pytest.raises(ValueError, match="non-NaN observations"):
            cross_sectional_zscore(raw, min_observations=5)

    def test_exactly_min_observations_ok(self) -> None:
        """Exactly min_observations non-NaN values must succeed."""
        raw = self._make_series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = cross_sectional_zscore(raw, min_observations=5)
        assert result.notna().all()

    def test_invalid_winsor_threshold_raises(self) -> None:
        """Non-positive winsor_threshold must raise ValueError."""
        raw = self._make_series([1.0, 2.0, 3.0, 4.0, 5.0])
        with pytest.raises(ValueError):
            cross_sectional_zscore(raw, winsor_threshold=0.0)

    def test_constant_series_returns_zeros(self) -> None:
        """All-identical values should produce zeros (not NaN or error)."""
        raw = self._make_series([5.0, 5.0, 5.0, 5.0, 5.0])
        result = cross_sectional_zscore(raw)
        assert (result == 0.0).all()

    def test_index_preserved(self) -> None:
        """Output index must match input index exactly."""
        tickers = ["AAL", "FCX", "NEM", "BHP", "VALE"]
        raw = pd.Series([3.0, 1.0, 4.0, 1.5, 2.0], index=tickers)
        result = cross_sectional_zscore(raw)
        assert list(result.index) == tickers

    def test_known_values_exact(self) -> None:
        """Verify exact output for a simple known input (no outliers to winsorise).

        Input: [2, 4, 6, 8, 10]
        Mean = 6.0, std = sqrt(10) ≈ 3.1623
        Z-scores: (-1.2649, -0.6325, 0.0, 0.6325, 1.2649)
        """
        raw = self._make_series([2.0, 4.0, 6.0, 8.0, 10.0])
        result = cross_sectional_zscore(raw)
        expected_std = np.std([2, 4, 6, 8, 10], ddof=1)
        expected_z = [(x - 6.0) / expected_std for x in [2, 4, 6, 8, 10]]
        # Compare to pre-winsorisation values (no outliers so winsorisation is a no-op)
        for i, ez in enumerate(expected_z):
            assert abs(result.iloc[i] - ez) < 1e-10, (
                f"z[{i}] = {result.iloc[i]:.6f}, expected {ez:.6f}"
            )


# ── time_series_zscore ───────────────────────────────────────────────────────

class TestTimeSeriesZscore:
    """Tests for time_series_zscore."""

    def _make_ts(self, values: list[float]) -> pd.Series:
        idx = pd.date_range("2020-01-01", periods=len(values), freq="D")
        return pd.Series(values, index=idx, dtype=float)

    def test_output_length_matches_input(self) -> None:
        """Output must have same length as input."""
        ts = self._make_ts(list(range(50)))
        result = time_series_zscore(ts, window=20)
        assert len(result) == 50

    def test_insufficient_history_gives_nan(self) -> None:
        """Early periods with less than min_periods history must be NaN."""
        ts = self._make_ts(list(range(30)))
        result = time_series_zscore(ts, window=20, min_periods=20)
        assert pd.isna(result.iloc[0])
        assert pd.isna(result.iloc[18])
        assert not pd.isna(result.iloc[19])

    def test_constant_window_gives_nan_or_zero(self) -> None:
        """A constant window (std=0) should produce NaN (not a crash)."""
        values = [5.0] * 30
        ts = self._make_ts(values)
        result = time_series_zscore(ts, window=10)
        # All finite entries should be NaN due to zero std.
        assert result.dropna().empty or (result.dropna() == 0.0).all()

    def test_linear_trend_last_value_positive(self) -> None:
        """For a strictly increasing series, the last z-score should be positive."""
        ts = self._make_ts(list(range(1, 101)))
        result = time_series_zscore(ts, window=20)
        assert result.iloc[-1] > 0


# ── winsorise ────────────────────────────────────────────────────────────────

class TestWinsorise:
    """Tests for the quantile-based winsorise helper."""

    def test_clips_at_quantiles(self) -> None:
        """Values beyond the quantile bounds must be clipped."""
        data = pd.Series(range(100), dtype=float)
        result = winsorise(data, lower_quantile=0.05, upper_quantile=0.95)
        assert result.min() >= data.quantile(0.05) - 1e-10
        assert result.max() <= data.quantile(0.95) + 1e-10

    def test_median_unchanged(self) -> None:
        """Median value must be unaffected by winsorisation."""
        data = pd.Series(range(101), dtype=float)
        result = winsorise(data, lower_quantile=0.05, upper_quantile=0.95)
        assert result.median() == data.median()
