"""
Momentum Factor — updated daily from price data (Layer 3).

Captures price and earnings revision trends.

Components and weights (per strategy_manual §4.3):
    12-1 month price momentum      40 %
    1-month short-term reversal    30 %   (negated 1m return; contrarian)
    Earnings revision momentum     20 %
    Commodity trend                10 %

# TODO(strategy-review): calibrate 12-1 / reversal / revision / commodity
# weight split against historical data.  The 3m intermediate momentum
# component was present in a prior version; the manual specifies reversal
# instead — verify empirically before the strategy phase.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd

from mining_quant.utils.zscore import cross_sectional_zscore

from .base_factor import BaseFactor


def _normalize_ts(ts: pd.Timestamp) -> pd.Timestamp:
    """Strip timezone and normalise to ns precision for safe comparisons."""
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.as_unit("ns")


def _normalize_index(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Strip tz and force ns precision on a DatetimeIndex."""
    idx = pd.DatetimeIndex(pd.to_datetime(idx))
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.as_unit("ns")


class MomentumFactor(BaseFactor):
    """Layer 3 Momentum score — updated daily.

    Parameters
    ----------
    universe : list of str
    winsor_threshold : float
    min_coverage : float
    """

    COMPONENT_WEIGHTS: ClassVar[dict[str, float]] = {
        "momentum_12_1":      0.40,
        "short_term_reversal": 0.30,  # 1-month reversal; sign-inverted
        "earnings_revision":   0.20,
        "commodity_trend":     0.10,
    }

    def __init__(
        self,
        universe: list[str],
        winsor_threshold: float = 3.0,
        min_coverage: float = 0.70,
    ) -> None:
        super().__init__(universe, winsor_threshold, min_coverage)
        total = sum(self.COMPONENT_WEIGHTS.values())
        assert abs(total - 1.0) < 1e-10

    def compute(
        self,
        data: dict[str, pd.DataFrame],
        as_of_date: pd.Timestamp,
    ) -> pd.Series:
        """Compute raw Momentum score for all universe tickers.

        Parameters
        ----------
        data : dict
            Expected keys:

            * ``"prices"`` — wide DataFrame (date × ticker) with adj_close.
            * ``"earnings_revisions"`` — optional; Series or DataFrame with
              4-week consensus EPS change by ticker.
            * ``"commodity_prices"`` — optional; commodity price DataFrame
              for the commodity trend component.

        as_of_date : pd.Timestamp

        Returns
        -------
        pd.Series
            Raw momentum scores indexed by ticker.
        """
        prices_raw = data.get("prices")
        if prices_raw is None or (hasattr(prices_raw, "empty") and prices_raw.empty):
            return pd.Series(dtype=float)

        # Ensure wide format (date × ticker)
        prices = self._to_wide_prices(prices_raw, as_of_date)
        if prices.empty:
            return pd.Series(dtype=float)

        components: dict[str, pd.Series] = {}

        # 1. 12-1 month momentum (252 days back to 21 days back)
        m12_1 = self.compute_price_momentum(prices, as_of_date, long_window=252, skip_days=21)
        if not m12_1.empty:
            components["momentum_12_1"] = m12_1

        # 2. Short-term reversal (negated 1-month return, skip 0).
        # A sharp 1-month decline → *higher* reversal score (contrarian).
        # Per strategy_manual §4.3.  # TODO(strategy-review): weight calibration.
        rev_1m = self.compute_price_momentum(prices, as_of_date, long_window=21, skip_days=0)
        if not rev_1m.empty:
            components["short_term_reversal"] = -rev_1m  # inverted sign

        # 3. Earnings revision momentum (optional)
        revisions = data.get("earnings_revisions")
        if revisions is not None:
            if isinstance(revisions, pd.Series):
                components["earnings_revision"] = revisions
            elif isinstance(revisions, pd.DataFrame) and "eps_revision" in revisions.columns:
                components["earnings_revision"] = revisions["eps_revision"]

        # 4. Commodity trend (optional)
        commodity_prices = data.get("commodity_prices")
        commodity_map = data.get("commodity_map")
        if commodity_prices is not None and commodity_map is not None:
            commodity_trend = self._compute_commodity_trend(
                commodity_prices, commodity_map, as_of_date
            )
            if not commodity_trend.empty:
                components["commodity_trend"] = commodity_trend

        if not components:
            return pd.Series(dtype=float)

        composite = pd.Series(0.0, index=pd.Index(self._universe))
        weight_used = 0.0

        for name, component_series in components.items():
            w = self.COMPONENT_WEIGHTS.get(name, 0.0)
            aligned = component_series.reindex(self._universe)
            n_valid = aligned.notna().sum()
            if n_valid < 5:
                continue
            z = cross_sectional_zscore(aligned, winsor_threshold=self._winsor_threshold)
            composite = composite.add(w * z.fillna(0.0), fill_value=0.0)
            weight_used += w

        if weight_used < 0.3:
            return pd.Series(dtype=float)

        if weight_used < 1.0:
            composite /= weight_used

        return composite.rename("momentum_raw")

    def compute_price_momentum(
        self,
        prices: pd.DataFrame,
        as_of_date: pd.Timestamp,
        long_window: int = 252,
        skip_days: int = 21,
    ) -> pd.Series:
        """12-1 month (or other) price momentum for all tickers.

        Parameters
        ----------
        prices : pd.DataFrame
            Wide DataFrame (date × ticker) — adjusted close prices.
        as_of_date : pd.Timestamp
        long_window : int
            Lookback period in trading days.
        skip_days : int
            Skip the most recent ``skip_days`` trading days.

        Returns
        -------
        pd.Series
            Cross-sectional momentum values indexed by ticker.
        """
        as_of_date = _normalize_ts(as_of_date)
        prices = prices.copy()
        prices.index = _normalize_index(prices.index)
        prices_to_date = prices[prices.index <= as_of_date]
        if len(prices_to_date) < long_window + 1:
            return pd.Series(dtype=float)

        # Price at the skip point (21 days ago).
        price_skip = prices_to_date.iloc[-(skip_days + 1)]
        # Price at the long lookback point.
        price_long = prices_to_date.iloc[-(long_window + 1)]

        momentum = price_skip / price_long - 1.0
        momentum[price_long == 0] = np.nan
        return momentum.rename(f"momentum_{long_window}d_skip{skip_days}d")

    @staticmethod
    def _to_wide_prices(
        prices_raw: pd.DataFrame,
        as_of_date: pd.Timestamp,
    ) -> pd.DataFrame:
        """Ensure prices are in wide (date × ticker) format.

        Parameters
        ----------
        prices_raw : pd.DataFrame
            Either wide or long format with MultiIndex (ticker, date).
        as_of_date : pd.Timestamp

        Returns
        -------
        pd.DataFrame
            Wide format with DatetimeIndex.
        """
        if isinstance(prices_raw.index, pd.MultiIndex):
            # Long format: unstack ticker level.
            col = "adj_close" if "adj_close" in prices_raw.columns else prices_raw.columns[0]
            wide = prices_raw[col].unstack(level="ticker")
        else:
            wide = prices_raw

        wide.index = _normalize_index(wide.index)
        as_of_date = _normalize_ts(as_of_date)
        return wide[wide.index <= as_of_date]

    @staticmethod
    def _compute_commodity_trend(
        commodity_prices: pd.DataFrame,
        commodity_map: dict[str, str],
        as_of_date: pd.Timestamp,
        window: int = 63,
        skip: int = 21,
    ) -> pd.Series:
        """Map commodity price momentum to each ticker via commodity_map.

        Parameters
        ----------
        commodity_prices : pd.DataFrame
            Wide DataFrame (date × commodity).
        commodity_map : dict
            Mapping ticker → primary commodity name.
        as_of_date : pd.Timestamp
        window : int
            Lookback in trading days.
        skip : int
            Skip most recent days.

        Returns
        -------
        pd.Series
            Commodity trend score indexed by ticker.
        """
        as_of_date = _normalize_ts(as_of_date)
        cp = commodity_prices.copy()
        cp.index = _normalize_index(cp.index)
        prices = cp[cp.index <= as_of_date]
        if len(prices) < window + 1:
            return pd.Series(dtype=float)

        commodity_momentum: dict[str, float] = {}
        for commodity in prices.columns:
            p_skip = prices[commodity].iloc[-(skip + 1)]
            p_long = prices[commodity].iloc[-(window + 1)]
            if p_long > 0:
                commodity_momentum[commodity] = float(p_skip / p_long - 1.0)

        ticker_trend: dict[str, float] = {}
        for ticker, commodity in commodity_map.items():
            ticker_trend[ticker] = commodity_momentum.get(commodity, float("nan"))

        return pd.Series(ticker_trend)
