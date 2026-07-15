"""
Unit tests for the cycle classifier and weights.

Tests verify:
- Phase boundary assignment (inclusive lower, exclusive upper)
- Score is bounded to [0, 10]
- Equal sub-signals produce the correct composite score
- Weights sum to 1.0 for every phase
"""

from __future__ import annotations

import pandas as pd
import pytest

from mining_quant.cycle.cycle_classifier import CycleClassifier
from mining_quant.cycle.cycle_weights import CycleWeights


class TestCycleClassifier:
    """Tests for CycleClassifier."""

    @pytest.fixture
    def clf(self) -> CycleClassifier:
        return CycleClassifier()  # use built-in defaults

    def _score(self, clf: CycleClassifier, value: float) -> tuple[float, str]:
        """Score all five signals at the same value."""
        return clf.compute_score(
            price_momentum=value,
            inventory=value,
            pmi=value,
            curve_shape=value,
            credit_conditions=value,
        )

    # ── Phase assignment ────────────────────────────────────────────────

    def test_all_signals_zero_gives_trough(self, clf: CycleClassifier) -> None:
        score, phase = self._score(clf, 0.0)
        assert score == 0.0
        assert phase == "trough"

    def test_all_signals_five_gives_mid_upcycle(self, clf: CycleClassifier) -> None:
        """Equal signals at 5.0 → score = 5.0 → mid_upcycle."""
        score, phase = self._score(clf, 5.0)
        assert abs(score - 5.0) < 1e-10
        assert phase == "mid_upcycle"

    def test_all_signals_ten_gives_downcycle(self, clf: CycleClassifier) -> None:
        score, phase = self._score(clf, 10.0)
        assert score == 10.0
        assert phase == "downcycle"

    def test_score_1_9_is_trough(self, clf: CycleClassifier) -> None:
        """1.9 is in [0, 2) → trough."""
        score, phase = self._score(clf, 1.9)
        assert abs(score - 1.9) < 1e-10
        assert phase == "trough"

    def test_score_2_0_is_early_upcycle(self, clf: CycleClassifier) -> None:
        """Boundary: 2.0 is lower bound of early_upcycle, not trough."""
        score, phase = self._score(clf, 2.0)
        assert abs(score - 2.0) < 1e-10
        assert phase == "early_upcycle"

    def test_score_3_5_is_early_upcycle(self, clf: CycleClassifier) -> None:
        score, phase = self._score(clf, 3.5)
        assert phase == "early_upcycle"

    def test_score_4_0_is_mid_upcycle(self, clf: CycleClassifier) -> None:
        """Boundary: 4.0 is lower bound of mid_upcycle."""
        score, phase = self._score(clf, 4.0)
        assert phase == "mid_upcycle"

    def test_score_6_0_is_late_upcycle(self, clf: CycleClassifier) -> None:
        """Boundary: 6.0 is lower bound of late_upcycle."""
        score, phase = self._score(clf, 6.0)
        assert phase == "late_upcycle"

    def test_score_8_0_is_downcycle(self, clf: CycleClassifier) -> None:
        """Boundary: 8.0 is lower bound of downcycle."""
        score, phase = self._score(clf, 8.0)
        assert phase == "downcycle"

    def test_score_7_9_is_late_upcycle(self, clf: CycleClassifier) -> None:
        score, phase = self._score(clf, 7.9)
        assert phase == "late_upcycle"

    # ── Score bounds ────────────────────────────────────────────────────

    def test_score_capped_at_10(self, clf: CycleClassifier) -> None:
        """Score cannot exceed 10 even if signals are > 10."""
        score, _ = clf.compute_score(
            price_momentum=15.0, inventory=15.0, pmi=15.0,
            curve_shape=15.0, credit_conditions=15.0,
        )
        assert score <= 10.0

    def test_score_floored_at_0(self, clf: CycleClassifier) -> None:
        """Score cannot be < 0."""
        score, _ = clf.compute_score(
            price_momentum=-5.0, inventory=-5.0, pmi=-5.0,
            curve_shape=-5.0, credit_conditions=-5.0,
        )
        assert score >= 0.0

    # ── Equal-weight scoring ────────────────────────────────────────────

    def test_equal_signals_at_3_gives_score_3(self, clf: CycleClassifier) -> None:
        """With equal weights summing to 1 and all signals = 3, score = 3."""
        score, phase = self._score(clf, 3.0)
        assert abs(score - 3.0) < 1e-10

    # ── History computation ─────────────────────────────────────────────

    def test_compute_score_history_returns_correct_columns(
        self, clf: CycleClassifier
    ) -> None:
        dates = pd.date_range("2024-01-01", periods=5, freq="ME")
        signals = pd.DataFrame(
            {
                "price_momentum": [5.0] * 5,
                "inventory": [5.0] * 5,
                "pmi": [5.0] * 5,
                "curve_shape": [5.0] * 5,
                "credit_conditions": [5.0] * 5,
            },
            index=dates,
        )
        result = clf.compute_score_history(signals)
        assert "cycle_score" in result.columns
        assert "phase" in result.columns
        assert len(result) == 5

    def test_compute_score_history_all_mid_upcycle(
        self, clf: CycleClassifier
    ) -> None:
        """All signals at 5.0 → all rows classified as mid_upcycle."""
        dates = pd.date_range("2024-01-01", periods=3, freq="ME")
        signals = pd.DataFrame(
            {col: [5.0, 5.0, 5.0]
             for col in ["price_momentum", "inventory", "pmi",
                         "curve_shape", "credit_conditions"]},
            index=dates,
        )
        result = clf.compute_score_history(signals)
        assert (result["phase"] == "mid_upcycle").all()


class TestCycleWeights:
    """Tests for CycleWeights."""

    @pytest.fixture
    def cw(self) -> CycleWeights:
        return CycleWeights()  # built-in defaults

    def test_weights_sum_to_one_for_all_phases(self, cw: CycleWeights) -> None:
        """α + β + γ must equal 1.0 for every defined phase."""
        for phase in cw.all_phases():
            w = cw.get_weights(phase)
            total = w["alpha"] + w["beta"] + w["gamma"]
            assert abs(total - 1.0) < 1e-10, (
                f"Phase '{phase}': weights sum to {total}, not 1.0."
            )

    def test_trough_quality_overweight(self, cw: CycleWeights) -> None:
        """In trough, Quality (alpha) must be the largest weight."""
        w = cw.get_weights("trough")
        assert w["alpha"] >= w["beta"]
        assert w["alpha"] >= w["gamma"]

    def test_early_upcycle_momentum_overweight(self, cw: CycleWeights) -> None:
        """In early upcycle, Momentum (gamma) must be the largest weight."""
        w = cw.get_weights("early_upcycle")
        assert w["gamma"] >= w["alpha"]
        assert w["gamma"] >= w["beta"]

    def test_unknown_phase_raises(self, cw: CycleWeights) -> None:
        with pytest.raises(KeyError, match="Unknown cycle phase"):
            cw.get_weights("nonexistent_phase")

    def test_all_phases_listed(self, cw: CycleWeights) -> None:
        phases = cw.all_phases()
        for expected in ["trough", "early_upcycle", "mid_upcycle",
                         "late_upcycle", "downcycle"]:
            assert expected in phases
