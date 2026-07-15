"""
Three-sleeve portfolio constructor with vol-targeting (Layer 5).

Sleeves:
    Core (50–60 % of risk budget):   High-quality producers, monthly rebalance
    Tactical (30–40 %):              Momentum + cycle tilts, weekly rebalance
    Hedge (10–20 %):                 Defensive/short, event-driven

Vol-targeting (spec §7.3)
--------------------------
Each sleeve carries a volatility budget::

    σ_sleeve = ρ_sleeve × σ_portfolio

where σ_portfolio is the overall portfolio annualised vol target (default 15 %)
and ρ_sleeve is the risk allocation fraction for that sleeve.

Within a sleeve, initial weights come from inverse-volatility or risk-parity.
The sleeve is then scaled so its standalone annualised vol ≈ σ_sleeve::

    scale = σ_sleeve / σ_raw
    w_scaled = w × scale

where σ_raw = √(252 × w^T Σ_daily w) and Σ_daily is the daily covariance matrix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class SleeveConstructor:
    """Build and combine the three portfolio sleeves with vol-targeting.

    Parameters
    ----------
    core_top_n : int
        Number of names in the Core sleeve. Default 20.
    tactical_top_n : int
        Number of names in the Tactical sleeve. Default 15.
    portfolio_vol_target : float
        Annualised portfolio vol target (decimal). Default 0.15 (15 %).
    sleeve_vol_alloc : dict or None
        Risk allocation fraction per sleeve. Must sum ≤ 1.0.
        Default: core=0.55, tactical=0.35, hedge=0.10.
    """

    def __init__(
        self,
        core_top_n: int = 20,
        tactical_top_n: int = 15,
        portfolio_vol_target: float = 0.15,
        sleeve_vol_alloc: dict[str, float] | None = None,
    ) -> None:
        self._core_top_n = core_top_n
        self._tactical_top_n = tactical_top_n
        self._portfolio_vol_target = portfolio_vol_target
        self._sleeve_vol_alloc = sleeve_vol_alloc or {
            "core":     0.55,
            "tactical": 0.35,
            "hedge":    0.10,
        }

    # ------------------------------------------------------------------ public

    def build_core_sleeve(
        self,
        composite_scores: pd.Series,
        risk_parity_weights: pd.Series,
        top_n: int | None = None,
    ) -> pd.Series:
        """Build the Core sleeve from top-N composite scores.

        Parameters
        ----------
        composite_scores : pd.Series
            Composite factor scores indexed by ticker.
        risk_parity_weights : pd.Series
            Risk parity weights for the full universe (used within the sleeve).
        top_n : int or None
            Override for the number of names to include.

        Returns
        -------
        pd.Series
            Core sleeve weights normalised to sum to 1.0 within the sleeve
            (before vol-scaling).
        """
        n = top_n or self._core_top_n
        top = composite_scores.nlargest(n)
        sleeve_weights = risk_parity_weights.reindex(top.index).fillna(0.0)
        sleeve_sum = sleeve_weights.sum()
        if sleeve_sum > 0:
            sleeve_weights /= sleeve_sum
        return sleeve_weights.rename("core_weight")

    def build_tactical_sleeve(
        self,
        active_scores: pd.Series,
        momentum_scores: pd.Series,
        cycle_phase: str,
        top_n: int | None = None,
        risk_parity_weights: pd.Series | None = None,
    ) -> pd.Series:
        """Build the Tactical sleeve from momentum and active scores.

        Selection uses the blended score; sizing uses risk-parity weights
        (consistent with the Core sleeve) rather than raw z-score magnitude.
        Sizing by z-score magnitude is unstable — a 2.5σ name would get ~3×
        the weight of a 0.8σ name purely from score scale, not economics.
        # TODO(strategy-review): evaluate rank-transform or softmax sizing
        as an alternative to risk-parity within the tactical sleeve.

        Parameters
        ----------
        active_scores : pd.Series
            Active scores (per-name benchmark-underweight tilt of composite).
        momentum_scores : pd.Series
            Momentum factor scores.
        cycle_phase : str
            Current cycle phase; determines momentum tilt.
        top_n : int or None
            Override for number of names.
        risk_parity_weights : pd.Series or None
            Risk-parity weights for the universe.  When provided, selected
            names are sized by their risk-parity weights (normalised within
            the sleeve).  When None, falls back to equal weighting.

        Returns
        -------
        pd.Series
            Tactical sleeve weights normalised to sum to 1.0 within the sleeve.
        """
        n = top_n or self._tactical_top_n

        # Blend scores for selection only.
        momentum_tilt_phases = {"early_upcycle", "mid_upcycle"}
        if cycle_phase in momentum_tilt_phases:
            alpha_m, alpha_a = 0.60, 0.40
        else:
            alpha_m, alpha_a = 0.35, 0.65

        common = active_scores.index.intersection(momentum_scores.index)
        blend = (
            alpha_a * active_scores.reindex(common).fillna(0.0)
            + alpha_m * momentum_scores.reindex(common).fillna(0.0)
        )

        # Select top-N by blend score.
        top_tickers = blend.nlargest(n).index

        # Size by risk-parity (or equal weight as fallback).
        if risk_parity_weights is not None and not risk_parity_weights.empty:
            weights = risk_parity_weights.reindex(top_tickers).fillna(0.0)
        else:
            weights = pd.Series(1.0, index=top_tickers)

        w_sum = weights.sum()
        if w_sum > 0:
            weights /= w_sum
        return weights.rename("tactical_weight")

    def build_hedge_sleeve(
        self,
        composite_scores: pd.Series,
        cycle_phase: str,
        commodity_map: dict[str, str] | None = None,
        n_short: int = 5,
    ) -> pd.Series:
        """Build a commodity-neutral hedge sleeve (long best / short worst within each commodity).

        The previous implementation shorted the bottom-N *across the whole
        universe*, which could create net-short exposure to a commodity rather
        than a within-commodity spread.  The documented intent (strategy_manual
        §5.1) is "long best / short worst *within each commodity*" — a spread
        that is approximately commodity-price-neutral.

        Parameters
        ----------
        composite_scores : pd.Series
            Composite scores indexed by ticker.
        cycle_phase : str
            In ``"downcycle"`` all pairs carry a net-short tilt (long leg
            removed); in other phases each commodity pair nets ≈ 0.
        commodity_map : dict or None
            Ticker → primary commodity.  When None (or when a commodity has
            only one name), falls back to the old cross-universe behaviour.
        n_short : int
            Max number of commodity pairs to include.

        Returns
        -------
        pd.Series
            Hedge sleeve weights.  Net ≈ 0 per commodity outside downcycle.
        """
        if commodity_map is None or len(commodity_map) == 0:
            # Fallback: old behaviour for missing commodity data.
            if cycle_phase == "downcycle":
                bottom = composite_scores.nsmallest(n_short)
                weights = pd.Series(-1.0 / max(len(bottom), 1), index=bottom.index)
            else:
                n_each = max(1, n_short // 2)
                top = composite_scores.nlargest(n_each)
                bottom = composite_scores.nsmallest(n_each)
                long_w  = pd.Series(0.5 / n_each, index=top.index)
                short_w = pd.Series(-0.5 / n_each, index=bottom.index)
                weights = pd.concat([long_w, short_w])
            return weights.rename("hedge_weight")

        # Group tickers by commodity; only commodities with ≥ 2 names participate.
        commodity_groups: dict[str, list[str]] = {}
        for ticker in composite_scores.index:
            comm = commodity_map.get(ticker, "")
            if comm:
                commodity_groups.setdefault(comm, []).append(ticker)

        eligible = {c: ts for c, ts in commodity_groups.items() if len(ts) >= 2}
        if not eligible:
            # No commodity has ≥ 2 names; fall back to cross-universe.
            bottom = composite_scores.nsmallest(n_short)
            weights = pd.Series(-1.0 / max(len(bottom), 1), index=bottom.index)
            return weights.rename("hedge_weight")

        # Build pairs: best and worst within each commodity.
        pair_weight = 1.0 / len(eligible)  # equal weight across commodities
        legs: dict[str, float] = {}
        for commodity, tickers in eligible.items():
            scores = composite_scores.reindex(tickers).dropna()
            if len(scores) < 2:
                continue
            best  = scores.idxmax()
            worst = scores.idxmin()
            if cycle_phase == "downcycle":
                # Fully short the worst in each commodity; omit the long leg.
                legs[worst] = legs.get(worst, 0.0) - pair_weight
            else:
                # Dollar-neutral pair: equal long + short within commodity.
                half = pair_weight / 2.0
                legs[best]  = legs.get(best,  0.0) + half
                legs[worst] = legs.get(worst, 0.0) - half

        if not legs:
            return pd.Series(dtype=float).rename("hedge_weight")

        return pd.Series(legs).rename("hedge_weight")

    def scale_to_vol_target(
        self,
        weights: pd.Series,
        cov_matrix_daily: np.ndarray,
        tickers: list[str],
        sleeve_name: str,
    ) -> pd.Series:
        """Scale sleeve weights so standalone vol ≈ σ_sleeve.

        Parameters
        ----------
        weights : pd.Series
            Un-scaled sleeve weights (should sum to ≈ 1 within sleeve).
        cov_matrix_daily : np.ndarray
            Daily covariance matrix estimated from historical returns.
            Annualised by × 252 internally.
        tickers : list of str
            Ordered list of assets corresponding to rows/cols of cov_matrix.
        sleeve_name : str
            "core", "tactical", or "hedge" — determines σ_sleeve.

        Returns
        -------
        pd.Series
            Scaled weights.  The sleeve's standalone annualised vol will
            approximately equal ρ_sleeve × σ_portfolio.
        """
        rho = self._sleeve_vol_alloc.get(sleeve_name, 0.35)
        vol_target = rho * self._portfolio_vol_target

        w_aligned = weights.reindex(tickers, fill_value=0.0).values
        sigma_ann = cov_matrix_daily * 252.0

        portfolio_var = float(w_aligned @ sigma_ann @ w_aligned)
        vol_raw = float(np.sqrt(portfolio_var)) if portfolio_var > 0 else 0.0

        if vol_raw < 1e-9:
            return weights  # can't scale; return unchanged

        scale = vol_target / vol_raw
        scaled = weights * scale
        return scaled

    def combine_sleeves(
        self,
        core: pd.Series,
        tactical: pd.Series,
        hedge: pd.Series,
        sleeve_weights: dict[str, float] | None = None,
    ) -> pd.Series:
        """Merge the three sleeves into a single portfolio weight vector.

        When sleeves have already been vol-scaled by ``scale_to_vol_target``
        (the normal path), each sleeve's weights already encode its risk
        budget; summing them with unit weight is correct.  Do **not** pass
        ``sleeve_weights`` in that case — it would apply the budget a second
        time, halving the portfolio's realised volatility.

        If ``sleeve_weights`` is provided (the no-covariance fallback path
        where vol-scaling could not run), it is used to apply the capital
        budget once, substituting for vol-scaling.

        Parameters
        ----------
        core : pd.Series
            Core sleeve weights.
        tactical : pd.Series
            Tactical sleeve weights.
        hedge : pd.Series
            Hedge sleeve weights.
        sleeve_weights : dict or None
            Capital budget per sleeve (``{"core": 0.55, …}``).  Only pass
            when sleeves have **not** been vol-scaled (no-cov fallback).
            If None, sleeves are summed directly (vol-scaled path).

        Returns
        -------
        pd.Series
            Combined portfolio weights indexed by ticker.
        """
        combined: dict[str, float] = {}
        for sleeve_series, sleeve_name in [
            (core,     "core"),
            (tactical, "tactical"),
            (hedge,    "hedge"),
        ]:
            budget = sleeve_weights.get(sleeve_name, 1.0) if sleeve_weights else 1.0
            for ticker, w in sleeve_series.items():
                combined[ticker] = combined.get(ticker, 0.0) + float(w) * budget

        return pd.Series(combined)
