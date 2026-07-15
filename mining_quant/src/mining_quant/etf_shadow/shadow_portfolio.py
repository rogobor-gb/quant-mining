"""
ETF shadow portfolio — benchmark decomposition and weighted profile.

The shadow portfolio is a blended representation of the benchmark ETFs
(PICK, XME, MNRS), filtered to the DM mining universe. It serves as the
reference point for computing active scores.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mining_quant.utils.validators import validate_weight_sum


class ETFShadowPortfolio:
    """Construct a blended ETF benchmark portfolio from monthly holdings data.

    Parameters
    ----------
    etf_blend_weights : dict or None
        Weighting of each ETF in the shadow portfolio blend.
        Default: PICK=50 %, XME=30 %, MNRS=20 %.

    Notes
    -----
    The shadow portfolio weights are computed as::

        w_ticker = Σ_etf (blend_weight_etf × holdings_weight_ticker_in_etf)

    The result is normalised to sum to 1.0 after filtering to the DM
    universe.
    """

    DEFAULT_BLEND: dict[str, float] = {
        "PICK": 0.50,
        "XME": 0.30,
        "MNRS": 0.20,
    }

    def __init__(
        self,
        etf_blend_weights: dict[str, float] | None = None,
    ) -> None:
        self._blend = etf_blend_weights or dict(self.DEFAULT_BLEND)
        blend_sum = sum(self._blend.values())
        if abs(blend_sum - 1.0) > 1e-6:
            # Normalise silently.
            self._blend = {k: v / blend_sum for k, v in self._blend.items()}

    def build_shadow_weights(
        self,
        etf_holdings: pd.DataFrame,
        universe_tickers: list[str],
        as_of_date: pd.Timestamp | None = None,
    ) -> pd.Series:
        """Build normalised shadow portfolio weights.

        Parameters
        ----------
        etf_holdings : pd.DataFrame
            Long-format ETF holdings with columns: etf, date, ticker, weight.
        universe_tickers : list of str
            DM mining universe; holdings are filtered to this set.
        as_of_date : pd.Timestamp or None
            Use the most recent holdings on or before this date per ETF.
            If None, use the most recent holdings regardless of date.

        Returns
        -------
        pd.Series
            Blended shadow portfolio weights indexed by ticker.
            Sums to 1.0 (or close to 1.0 if some universe tickers are absent
            from all ETF holdings).
        """
        etf_weights: dict[str, pd.Series] = {}
        for etf_name, blend_w in self._blend.items():
            if blend_w == 0.0:
                continue
            etf_df = etf_holdings[etf_holdings["etf"] == etf_name]
            if etf_df.empty:
                continue

            if as_of_date is not None:
                etf_df = etf_df[etf_df["date"] <= as_of_date]

            if etf_df.empty:
                continue

            latest_date = etf_df["date"].max()
            latest = etf_df[etf_df["date"] == latest_date]
            weights = latest.set_index("ticker")["weight"]
            etf_weights[etf_name] = weights

        if not etf_weights:
            return pd.Series(dtype=float)

        # Blend ETF weights.
        all_tickers = set().union(*[w.index for w in etf_weights.values()])
        blended = pd.Series(0.0, index=sorted(all_tickers))

        for etf_name, holdings in etf_weights.items():
            blend_w = self._blend.get(etf_name, 0.0)
            for ticker, w in holdings.items():
                if ticker in blended.index:
                    blended[ticker] += blend_w * float(w)

        # Filter to universe.
        universe_set = set(universe_tickers)
        blended = blended[blended.index.isin(universe_set)]
        blended = blended[blended > 0]

        if blended.sum() > 0:
            blended = blended / blended.sum()

        return blended.rename("shadow_weight")

    def compute_shadow_composite_score(
        self,
        shadow_weights: pd.Series,
        composite_scores: pd.Series,
    ) -> float:
        """Compute the weighted average composite score of the shadow portfolio.

        Parameters
        ----------
        shadow_weights : pd.Series
            ETF shadow portfolio weights indexed by ticker.
        composite_scores : pd.Series
            Composite factor scores indexed by ticker.

        Returns
        -------
        float
            Weighted average composite score of the benchmark.
        """
        common = shadow_weights.index.intersection(composite_scores.index)
        if common.empty:
            return 0.0

        w = shadow_weights.reindex(common)
        s = composite_scores.reindex(common)

        # Normalise weights for the available overlap.
        w_norm = w / w.sum() if w.sum() > 0 else w
        return float((w_norm * s).sum())
