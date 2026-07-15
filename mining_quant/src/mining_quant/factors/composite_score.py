"""
Composite Score Engine — combines Quality, Value, Momentum into α·Q + β·V + γ·M.

The weights (α, β, γ) are determined by the current commodity cycle phase.
Publication is coverage-gated: any factor whose coverage is below
``min_coverage`` contributes an all-NaN series and sets the corresponding
flag in the output; the remaining weights are renormalised.

The final composite score is re-z-scored cross-sectionally after weighting.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mining_quant.cycle.cycle_weights import CycleWeights
from mining_quant.utils.zscore import cross_sectional_zscore

from .momentum_factor import MomentumFactor
from .quality_factor import QualityFactor
from .value_factor import ValueFactor


class CompositeScoreEngine:
    """Compute the cycle-weighted composite alpha score.

    Parameters
    ----------
    quality_factor : QualityFactor
    value_factor : ValueFactor
    momentum_factor : MomentumFactor
    cycle_weights : CycleWeights or None
        If None, built-in default weights are used.

    Notes
    -----
    Formula::

        composite = α · z(Quality) + β · z(Value) + γ · z(Momentum)

    where z(·) denotes cross-sectional z-score and weights come from
    the cycle phase. The result is then re-z-scored so the final
    composite has mean ≈ 0 and std ≈ 1 cross-sectionally.

    When a factor's coverage is below its ``min_coverage`` threshold,
    ``factor.score()`` returns all-NaN.  The composite engine detects this
    (all-NaN factor output) and renormalises the remaining weights rather
    than silently zeroing-out the contribution.
    """

    def __init__(
        self,
        quality_factor: QualityFactor,
        value_factor: ValueFactor,
        momentum_factor: MomentumFactor,
        cycle_weights: CycleWeights | None = None,
    ) -> None:
        self._quality = quality_factor
        self._value = value_factor
        self._momentum = momentum_factor
        self._cycle_weights = cycle_weights or CycleWeights()

    def compute(
        self,
        data: dict[str, pd.DataFrame],
        cycle_phase: str,
        as_of_date: pd.Timestamp,
        prior_composite: pd.Series | None = None,
    ) -> pd.DataFrame:
        """Compute the cycle-weighted composite alpha score for all tickers.

        Parameters
        ----------
        data : dict
            Named data inputs forwarded to each factor's ``score()`` method.
        cycle_phase : str
            Current cycle phase label (e.g. ``"mid_upcycle"``).
        as_of_date : pd.Timestamp
            Point-in-time date for data selection.
        prior_composite : pd.Series or None
            The most recent persisted composite (from the previous run).
            If all factors are suppressed (``weight_used == 0``), this series
            is returned unchanged as the carry-forward value. If None and all
            factors suppress, returns zeros with ``carried_forward=True``.

        Returns
        -------
        pd.DataFrame
            Columns: quality, value, momentum, composite, carried_forward,
            phase, alpha, beta, gamma,
            quality_coverage_ok, value_coverage_ok, momentum_coverage_ok,
            quality_coverage_ratio, value_coverage_ratio, momentum_coverage_ratio.
            Index = ticker.

        Notes
        -----
        Per-name effective-weight normalisation (P2-11):
            Each ticker is normalised by the sum of factor weights for the
            factors that ticker actually has data for, rather than by a single
            global ``weight_used``.  This removes the coverage-correlated bias
            that pushed partially-covered names toward neutral relative to
            fully-covered names.
            # TODO(strategy-review): measure cross-sectional impact vs. old
            # global-weight normalisation in the backtest.

        Carry-forward on full suppression (P2-10):
            When all factors are suppressed (``weight_used == 0`` globally),
            the prior composite is returned unchanged and ``carried_forward``
            is set to ``True`` for all tickers.
        """
        weights = self._cycle_weights.get_weights(cycle_phase)
        alpha = weights["alpha"]
        beta  = weights["beta"]
        gamma = weights["gamma"]

        # Compute individual factor scores (coverage-gated z-scores).
        quality_scores   = self._safe_score(self._quality,   data, as_of_date)
        value_scores     = self._safe_score(self._value,     data, as_of_date)
        momentum_scores  = self._safe_score(self._momentum,  data, as_of_date)

        # Record coverage flags from last score() call.
        quality_ok  = self._quality.last_coverage_ok
        value_ok    = self._value.last_coverage_ok
        momentum_ok = self._momentum.last_coverage_ok

        q_ratio = self._quality.last_coverage_ratio
        v_ratio = self._value.last_coverage_ratio
        m_ratio = self._momentum.last_coverage_ratio

        # Align to common index.
        all_tickers = (
            quality_scores.index
            .union(value_scores.index)
            .union(momentum_scores.index)
        )
        q = quality_scores.reindex(all_tickers)
        v = value_scores.reindex(all_tickers)
        m = momentum_scores.reindex(all_tickers)

        # Determine which factors have sufficient cross-sectional coverage.
        q_active = quality_ok  and q.notna().sum() >= 5
        v_active = value_ok    and v.notna().sum() >= 5
        m_active = momentum_ok and m.notna().sum() >= 5

        global_weight_used = (
            (alpha if q_active else 0.0)
            + (beta  if v_active else 0.0)
            + (gamma if m_active else 0.0)
        )

        # ── P2-10: carry-forward on full suppression ──────────────────────
        if global_weight_used == 0.0:
            import warnings
            warnings.warn(
                "CompositeScoreEngine: all factors suppressed — "
                "carrying forward prior composite.",
                UserWarning,
                stacklevel=2,
            )
            if prior_composite is not None:
                # Use prior's index when all factor scores are empty (all_tickers is ∅).
                idx = all_tickers if len(all_tickers) else prior_composite.index
                composite = prior_composite.reindex(idx)
            else:
                composite = pd.Series(0.0, index=all_tickers)
            return pd.DataFrame({
                "quality":  q,
                "value":    v,
                "momentum": m,
                "composite": composite,
                "carried_forward": True,
                "phase": cycle_phase,
                "alpha": alpha,
                "beta":  beta,
                "gamma": gamma,
                "quality_coverage_ok":      quality_ok,
                "value_coverage_ok":        value_ok,
                "momentum_coverage_ok":     momentum_ok,
                "quality_coverage_ratio":   q_ratio,
                "value_coverage_ratio":     v_ratio,
                "momentum_coverage_ratio":  m_ratio,
            })

        # ── P2-11: per-name effective-weight normalisation ────────────────
        # Build a per-ticker numerator and denominator separately so that
        # a ticker missing one factor is normalised only by the weights of
        # the factors it actually has.  # TODO(strategy-review): quantify
        # cross-sectional impact in backtest vs. global-weight normalisation.
        numerator   = pd.Series(0.0, index=all_tickers)
        denominator = pd.Series(0.0, index=all_tickers)

        if q_active:
            has_q = q.notna()
            numerator   += alpha * q.fillna(0.0)
            denominator += alpha * has_q.astype(float)

        if v_active:
            has_v = v.notna()
            numerator   += beta * v.fillna(0.0)
            denominator += beta * has_v.astype(float)

        if m_active:
            has_m = m.notna()
            numerator   += gamma * m.fillna(0.0)
            denominator += gamma * has_m.astype(float)

        # Divide per-ticker; tickers with no data at all get NaN.
        composite = numerator.where(denominator > 0, other=float("nan"))
        composite = numerator / denominator.replace(0, float("nan"))

        # Re-z-score composite cross-sectionally.
        if composite.notna().sum() >= 5:
            composite = cross_sectional_zscore(composite, winsor_threshold=3.0)

        return pd.DataFrame({
            "quality":  q,
            "value":    v,
            "momentum": m,
            "composite": composite,
            "carried_forward": False,
            "phase": cycle_phase,
            "alpha": alpha,
            "beta":  beta,
            "gamma": gamma,
            "quality_coverage_ok":      quality_ok,
            "value_coverage_ok":        value_ok,
            "momentum_coverage_ok":     momentum_ok,
            "quality_coverage_ratio":   q_ratio,
            "value_coverage_ratio":     v_ratio,
            "momentum_coverage_ratio":  m_ratio,
        })

    # ------------------------------------------------------------------ private

    @staticmethod
    def _safe_score(
        factor: QualityFactor | ValueFactor | MomentumFactor,
        data: dict[str, pd.DataFrame],
        as_of_date: pd.Timestamp,
    ) -> pd.Series:
        """Call ``factor.score()`` and return an empty Series on exception.

        Parameters
        ----------
        factor : BaseFactor subclass
        data : dict
        as_of_date : pd.Timestamp

        Returns
        -------
        pd.Series
        """
        try:
            return factor.score(data, as_of_date)
        except Exception as exc:
            import warnings
            warnings.warn(
                f"{factor.__class__.__name__}.score() raised an exception: {exc}",
                UserWarning,
                stacklevel=3,
            )
            # Ensure coverage flags are reset so callers get safe defaults.
            factor.last_coverage_ok = False
            factor.last_coverage_ratio = 0.0
            return pd.Series(dtype=float)
