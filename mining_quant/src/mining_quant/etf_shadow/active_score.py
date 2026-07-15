"""
Active Score computation (Layer 4).

Active Score = per-name benchmark-underweight tilt of the composite.

Names already heavily owned by the benchmark ETF blend receive a penalty
proportional to their shadow weight, so genuinely off-benchmark ideas with
high composite scores rank above crowded benchmark names with equivalent
composite scores.

The previous implementation subtracted a single scalar (the
benchmark-weighted mean composite) from the composite vector, then
re-z-scored — which is a mathematical identity: z(x − c) ≡ z(x).  That
made the active score identical to the composite, giving the benchmark-
relative tilt claimed by the strategy manual no effect on selection.
"""

from __future__ import annotations

import pandas as pd

from mining_quant.utils.zscore import cross_sectional_zscore


def compute_active_score(
    firm_composite: pd.Series,
    shadow_weights: pd.Series,
    lam: float = 1.0,
) -> pd.Series:
    """Tilt the composite away from heavily benchmark-weighted names.

    Parameters
    ----------
    firm_composite : pd.Series
        Cross-sectionally z-scored composite scores, indexed by ticker.
    shadow_weights : pd.Series
        Per-name ETF shadow portfolio weight (decimal).  Names absent from
        the benchmark are treated as weight 0, giving them the maximum
        off-benchmark boost.
    lam : float
        Tilt strength.  ``lam=0`` recovers the pure composite ranking;
        larger values penalise crowded benchmark names more heavily.
        # TODO(strategy-review): calibrate lam against historical active
        # returns and TE; default 1.0 is conservative.

    Returns
    -------
    pd.Series
        Active score, re-z-scored cross-sectionally.
        Positive → overweight candidate vs. benchmark; negative → avoid.

    Notes
    -----
    Conservative default (A1 fix, option (a) from the brief):

        active_i = composite_i − λ · z(shadow_weight_i)

    Subtracting the per-name z-scored benchmark weight means a name that
    is heavy in the benchmark must have a sufficiently high composite to
    compensate — the ranking is genuinely benchmark-relative.

    Option (b) — Grinold–Kahn active weight (portfolio minus benchmark) —
    belongs in the sleeve/combine stage and is not implemented here.
    # TODO(strategy-review): evaluate option (b) in the backtest.
    """
    bw = shadow_weights.reindex(firm_composite.index).fillna(0.0)
    bw_z = cross_sectional_zscore(bw, winsor_threshold=3.0).fillna(0.0)

    active = firm_composite - lam * bw_z

    if active.notna().sum() >= 5:
        active = cross_sectional_zscore(active, winsor_threshold=3.0)

    return active.rename("active_score")
