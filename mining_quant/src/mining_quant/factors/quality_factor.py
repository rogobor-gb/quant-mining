"""
Quality Factor — updated monthly from fundamental data (Layer 3).

Measures the structural quality of each firm, independent of current
market pricing. Components and weights:

    ROIC (vs. WACC)          30 %
    FCF margin               20 %
    ND/EBITDA (inverted)     20 %
    AISC percentile rank     20 %
    Reserve life             10 %

Each component is independently z-scored before weighting to prevent
any single metric from dominating when data is sparse.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd

from mining_quant.metrics.mining_metrics import (
    compute_aisc_percentile_rank,
    compute_nd_ebitda,
    compute_reserve_life,
    compute_roic,
)
from mining_quant.utils.zscore import cross_sectional_zscore

from .base_factor import BaseFactor


class QualityFactor(BaseFactor):
    """Layer 3 Quality score — updated monthly from fundamental data.

    Parameters
    ----------
    universe : list of str
    winsor_threshold : float
    min_coverage : float
    wacc : float
        Assumed sector WACC for ROIC-vs-WACC spread computation.
        Default 0.08 (8 %).

    Notes
    -----
    Component weights must sum to 1.0 (enforced at import time via
    ``assert``).

    All components are winsorised and z-scored independently before being
    combined so that a missing data source for one component does not
    distort the others.
    """

    COMPONENT_WEIGHTS: ClassVar[dict[str, float]] = {
        "roic": 0.30,
        "fcf_margin": 0.20,
        "nd_ebitda_inv": 0.20,
        "aisc_pct_rank_inv": 0.20,
        "reserve_life": 0.10,
    }

    def __init__(
        self,
        universe: list[str],
        winsor_threshold: float = 3.0,
        min_coverage: float = 0.70,
        wacc: float = 0.08,
    ) -> None:
        super().__init__(universe, winsor_threshold, min_coverage)
        self._wacc = wacc

        total = sum(self.COMPONENT_WEIGHTS.values())
        assert abs(total - 1.0) < 1e-10, (
            f"QualityFactor component weights sum to {total}, not 1.0."
        )

    def compute(
        self,
        data: dict[str, pd.DataFrame],
        as_of_date: pd.Timestamp,
    ) -> pd.Series:
        """Compute raw Quality score for all universe tickers.

        Parameters
        ----------
        data : dict
            Must contain keys:

            * ``"fundamentals"`` — DataFrame with MultiIndex (ticker, report_date)
              and columns: ebit, invested_capital, fcf, revenue, net_debt,
              ebitda, aisc_usd, production_koz, proven_moz, probable_moz.

        as_of_date : pd.Timestamp
            Computation date; only data ≤ this date is used.

        Returns
        -------
        pd.Series
            Raw quality scores indexed by ticker (before z-scoring).
        """
        fundamentals = data.get("fundamentals")
        if fundamentals is None or fundamentals.empty:
            return pd.Series(dtype=float)

        # Filter to point-in-time: take the most recent report before as_of_date.
        df = self._latest_fundamentals(fundamentals, as_of_date)

        components: dict[str, pd.Series] = {}

        # 1. ROIC vs. WACC spread
        if {"ebit", "invested_capital"}.issubset(df.columns):
            roic = compute_roic(df["ebit"], tax_rate=0.28, invested_capital=df["invested_capital"])
            components["roic"] = roic - self._wacc  # ROIC excess return

        # 2. FCF margin = FCF / Revenue
        if {"fcf", "revenue"}.issubset(df.columns):
            fcf_margin = df["fcf"] / df["revenue"]
            fcf_margin[df["revenue"] <= 0] = np.nan
            components["fcf_margin"] = fcf_margin

        # 3. ND/EBITDA (inverted — lower leverage = higher score)
        if {"net_debt", "ebitda"}.issubset(df.columns):
            nd_ebitda = compute_nd_ebitda(df["net_debt"], df["ebitda"])
            components["nd_ebitda_inv"] = -nd_ebitda  # inverted

        # 4. AISC percentile rank within universe (inverted — lower AISC = higher score).
        # Prefer co-product normalised AISC when available (removes by-product credit noise).
        aisc_col = (
            "aisc_coproduct_usd"
            if "aisc_coproduct_usd" in df.columns and df["aisc_coproduct_usd"].notna().any()
            else "aisc_usd" if "aisc_usd" in df.columns
            else None
        )
        if aisc_col is not None:
            rank = compute_aisc_percentile_rank(df[aisc_col])
            components["aisc_pct_rank_inv"] = 1.0 - rank  # invert rank

        # 5. Reserve life
        if {"proven_moz", "probable_moz", "production_koz"}.issubset(df.columns):
            total_reserves = df["proven_moz"].fillna(0.0) + df["probable_moz"].fillna(0.0)
            reserve_life = compute_reserve_life(total_reserves, df["production_koz"])
            components["reserve_life"] = reserve_life

        if not components:
            return pd.Series(dtype=float)

        # Z-score each component independently, then combine.
        composite = pd.Series(0.0, index=df.index)
        weight_used = 0.0

        for name, component_series in components.items():
            w = self.COMPONENT_WEIGHTS.get(name, 0.0)
            n_valid = component_series.notna().sum()
            if n_valid < 5:
                continue
            z = cross_sectional_zscore(
                component_series, winsor_threshold=self._winsor_threshold
            )
            composite += w * z.fillna(0.0)
            weight_used += w

        if weight_used < 0.5:
            return pd.Series(dtype=float)

        # Rescale to account for missing components.
        if weight_used < 1.0:
            composite /= weight_used

        return composite.rename("quality_raw")

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _latest_fundamentals(
        fundamentals: pd.DataFrame,
        as_of_date: pd.Timestamp,
    ) -> pd.DataFrame:
        """Select the most recent fundamental row per ticker available as of ``as_of_date``.

        PIT discipline: filter by ``publication_date`` when present; fall back
        to ``report_date`` only when ``publication_date`` is absent.  This
        prevents look-ahead bias from using data before it was publicly released.

        Parameters
        ----------
        fundamentals : pd.DataFrame
            MultiIndex (ticker, report_date) or flat DataFrame with those columns.
        as_of_date : pd.Timestamp

        Returns
        -------
        pd.DataFrame
            One row per ticker; indexed by ticker.
        """
        df = fundamentals.reset_index()
        df["report_date"] = pd.to_datetime(df["report_date"])

        # PIT filter using publication_date where available.
        if "publication_date" in df.columns:
            df["publication_date"] = pd.to_datetime(df["publication_date"])
            pit_date = df["publication_date"].fillna(df["report_date"])
            mask = pit_date <= as_of_date
        else:
            mask = df["report_date"] <= as_of_date

        df = df[mask]
        if df.empty:
            return df

        df = df.sort_values("report_date").groupby("ticker").last()
        return df
