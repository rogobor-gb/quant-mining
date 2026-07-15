"""
Portfolio constraint checker — enforces all hard limits (Layer 5).

Limits applied in strict order:
    1. Single-name cap (max_single_name_weight)
    2. Single-commodity cap (max_single_commodity_weight) — pro-rata reduction
    3. Leverage cap (max_leverage)
    4. Minimum position size (min_position_weight → zero)
    5. Weights normalised to sum to target budget

All constraint violations are logged as human-readable strings.
"""

from __future__ import annotations

import pandas as pd


class ConstraintChecker:
    """Validate and enforce all hard portfolio limits.

    Parameters
    ----------
    max_single_name_weight : float
        Maximum allowed weight per ticker. Default 0.09.
    max_single_commodity_weight : float
        Maximum allowed aggregate weight per commodity. Default 0.35.
    max_leverage : float
        Maximum gross exposure (long + |short|). Default 1.2.
    min_position_weight : float
        Positions with absolute weight below this are zeroed. Default 0.005.

    Notes
    -----
    The hedge sleeve may have short (negative) positions. The ``is_hedge``
    parameter to ``check()`` identifies these positions so that the
    long-only constraint is not applied to them.
    """

    def __init__(
        self,
        max_single_name_weight: float = 0.09,
        max_single_commodity_weight: float = 0.35,
        max_leverage: float = 1.2,
        min_position_weight: float = 0.005,
    ) -> None:
        self._max_name = max_single_name_weight
        self._max_commodity = max_single_commodity_weight
        self._max_leverage = max_leverage
        self._min_position = min_position_weight

    def check(
        self,
        weights: pd.Series,
        commodity_map: dict[str, str],
        is_hedge: pd.Series | None = None,
    ) -> tuple[pd.Series, list[str]]:
        """Apply all constraints and return adjusted weights.

        Parameters
        ----------
        weights : pd.Series
            Raw target portfolio weights indexed by ticker.
        commodity_map : dict
            Mapping ticker → primary commodity.
        is_hedge : pd.Series or None
            Boolean Series indicating which tickers are in the hedge sleeve
            (allowed to have short positions). If None, all positions
            must be non-negative.

        Returns
        -------
        tuple[pd.Series, list[str]]
            (adjusted_weights, list_of_violation_strings)
        """
        w = weights.copy().astype(float)
        violations: list[str] = []

        if is_hedge is None:
            is_hedge = pd.Series(False, index=w.index)

        # 1. Long-only for non-hedge positions.
        long_only_mask = ~is_hedge.reindex(w.index, fill_value=False)
        neg_names = w[long_only_mask & (w < 0)].index.tolist()
        if neg_names:
            violations.append(
                f"Long-only violation: {neg_names} have negative weights. Zeroed."
            )
            w[long_only_mask & (w < 0)] = 0.0

        # 2. Single-name cap.
        over_cap = w[w > self._max_name].index.tolist()
        if over_cap:
            violations.append(
                f"Single-name cap ({self._max_name:.0%}) breached by: {over_cap}. Clipped."
            )
            w = w.clip(upper=self._max_name)

        # 3. Single-commodity cap — pro-rata reduction.
        commodity_groups: dict[str, list[str]] = {}
        for ticker in w.index:
            commodity = commodity_map.get(ticker, "unknown")
            commodity_groups.setdefault(commodity, []).append(ticker)

        for commodity, tickers in commodity_groups.items():
            commodity_weight = w[tickers].sum()
            if commodity_weight > self._max_commodity:
                scale = self._max_commodity / commodity_weight
                violations.append(
                    f"Commodity cap ({self._max_commodity:.0%}) breached by "
                    f"'{commodity}' (exposure {commodity_weight:.1%}). "
                    f"Pro-rata scaled by {scale:.4f}."
                )
                w[tickers] *= scale

        # 4. Leverage cap.
        gross_exposure = w.abs().sum()
        if gross_exposure > self._max_leverage:
            scale = self._max_leverage / gross_exposure
            violations.append(
                f"Leverage cap ({self._max_leverage:.1f}×) breached "
                f"(gross={gross_exposure:.3f}×). Scaled by {scale:.4f}."
            )
            w *= scale

        # 5. Minimum position size.
        small_long = w[(w > 0) & (w < self._min_position)].index.tolist()
        if small_long:
            violations.append(
                f"Min position ({self._min_position:.1%}) violated by: "
                f"{small_long}. Zeroed."
            )
            w[small_long] = 0.0

        return w, violations

    def normalise_to_budget(
        self,
        weights: pd.Series,
        budget: float = 1.0,
    ) -> pd.Series:
        """Rescale weights to sum to ``budget``.

        Parameters
        ----------
        weights : pd.Series
            Portfolio weights (may not sum to budget after constraint application).
        budget : float
            Target sum. Default 1.0.

        Returns
        -------
        pd.Series
            Rescaled weights. If sum is 0 (no valid positions), returns
            unchanged weights.
        """
        total = weights.abs().sum()
        if total == 0:
            return weights
        long_sum = weights[weights > 0].sum()
        if long_sum > 0:
            # Rescale long positions to budget; preserve short signs.
            long_scale = budget / long_sum
            result = weights.copy()
            result[result > 0] *= long_scale
            return result
        return weights

    def finalise(
        self,
        weights: pd.Series,
        commodity_map: dict[str, str],
        is_hedge: pd.Series | None = None,
    ) -> tuple[pd.Series, list[str]]:
        """Apply caps, normalise the long book, then bound gross — fixed-point order.

        This replaces the former ``check(…) → normalise_to_budget(…)`` two-step
        sequence, which had a bug: ``check`` scaled the book down to satisfy the
        leverage cap, then ``normalise_to_budget`` re-inflated the longs to 1.0,
        undoing the cap.  ``finalise`` is idempotent: re-running on its own output
        produces no further changes.

        Target (conservative default, A3):
            * Long book = 1.0 (100% net long).
            * Hedge shorts add gross up to ``max_leverage``; if
              ``long_gross + |short_gross| > max_leverage``, **shorts are shrunk
              first** to preserve the core long thesis.
            # TODO(strategy-review): consider whether the hedge should be
            # dollar-neutral against a carve-out of the long book instead.

        Parameters
        ----------
        weights : pd.Series
            Raw target weights (may include shorts from the hedge sleeve).
        commodity_map : dict
            Ticker → primary commodity.
        is_hedge : pd.Series or None
            Boolean mask for hedge-sleeve tickers (allowed to go short).

        Returns
        -------
        tuple[pd.Series, list[str]]
            (finalised_weights, violation_strings)
        """
        # Step 1: apply per-name and commodity caps + zero sub-minimum positions.
        w, violations = self.check(weights, commodity_map, is_hedge)

        # Step 2: normalise long book to 1.0 (shorts are preserved as-is).
        long_sum = w[w > 0].sum()
        if long_sum > 0:
            w[w > 0] *= 1.0 / long_sum

        # Step 3: bound gross by shrinking shorts first, then everything if still over.
        gross = w.abs().sum()
        if gross > self._max_leverage:
            short_mask = w < 0
            short_gross = w[short_mask].abs().sum()
            excess = gross - self._max_leverage
            if short_gross >= excess:
                # Shrink shorts enough to bring gross within the cap.
                shrink = (short_gross - excess) / short_gross
                w[short_mask] *= shrink
            else:
                # Shorts alone can't cover the excess; scale everything.
                w *= self._max_leverage / gross
            violations.append(
                f"Gross bounded to {self._max_leverage}× (shorts shrunk first)."
            )

        return w, violations
