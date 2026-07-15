"""
Value Factor — updated weekly from market and mining metrics (Layer 3).

Measures whether the firm is cheap or expensive relative to its
fundamentals and history.

Components and weights:
    P/NAV (inverted)                35 %
    EV/EBITDA mid-cycle (inverted)  35 %
    FCF yield                       20 %
    EV/Resource (inverted)          10 %

P/NAV gating (spec §5.2)
------------------------
When the primary commodity for a ticker is in the bottom quintile of its
3-year trailing drawdown, the P/NAV component is set to NaN for that ticker.
A commodity in severe drawdown is likely in a value trap — low P/NAV alone
is not a buy signal.  The other components (EV/EBITDA, FCF yield,
EV/Resource) are unaffected.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd

from mining_quant.metrics.mining_metrics import (
    compute_ev_ebitda_mid_cycle,
    compute_fcf_yield,
    compute_p_nav,
)
from mining_quant.utils.zscore import cross_sectional_zscore

from .base_factor import BaseFactor


class ValueFactor(BaseFactor):
    """Layer 3 Value score — updated weekly.

    Parameters
    ----------
    universe : list of str
    winsor_threshold : float
    min_coverage : float
    drawdown_gate_quintile : float
        Bottom quintile threshold for commodity drawdown gate.  Tickers
        whose primary commodity 3yr drawdown is below this percentile have
        their P/NAV signal suppressed.  Default 0.20 (bottom quintile).
    """

    COMPONENT_WEIGHTS: ClassVar[dict[str, float]] = {
        "p_nav_inv": 0.35,
        "ev_ebitda_mid_inv": 0.35,
        "fcf_yield": 0.20,
        "ev_resource_inv": 0.10,
    }

    def __init__(
        self,
        universe: list[str],
        winsor_threshold: float = 3.0,
        min_coverage: float = 0.70,
        drawdown_gate_quintile: float = 0.20,
    ) -> None:
        super().__init__(universe, winsor_threshold, min_coverage)
        self._drawdown_gate_quintile = drawdown_gate_quintile
        total = sum(self.COMPONENT_WEIGHTS.values())
        assert abs(total - 1.0) < 1e-10

    def compute(
        self,
        data: dict[str, pd.DataFrame],
        as_of_date: pd.Timestamp,
    ) -> pd.Series:
        """Compute raw Value score for all universe tickers.

        Parameters
        ----------
        data : dict
            Expected keys:

            * ``"mining_metrics"`` — DataFrame with columns:
              nav_per_share, market_cap, net_debt, ebitda_ttm,
              mid_cycle_ebitda, fcf_ttm, resource_moz.
            * ``"commodity_prices"`` — optional; date-indexed price history
              used to apply the P/NAV commodity-drawdown gate.
            * ``"universe"`` — optional; list of dicts with keys 'ticker'
              and 'primary_commodity', used to map tickers to commodities.

        as_of_date : pd.Timestamp

        Returns
        -------
        pd.Series
            Raw value scores indexed by ticker.
        """
        mining = data.get("mining_metrics")
        if mining is None or mining.empty:
            return pd.Series(dtype=float)

        df = self._latest_metrics(mining, as_of_date)
        components: dict[str, pd.Series] = {}

        # 1. P/NAV (inverted — lower is cheaper)
        if {"market_cap", "nav_per_share", "shares_outstanding"}.issubset(df.columns):
            nav_total = df["nav_per_share"] * df["shares_outstanding"]
            p_nav = compute_p_nav(df["market_cap"], nav_total)
            p_nav[p_nav <= 0] = np.nan
            p_nav_inv = -p_nav  # inverted

            # Apply commodity drawdown gate.
            commodity_prices = data.get("commodity_prices")
            universe_meta = data.get("universe")
            if commodity_prices is not None and universe_meta is not None:
                gated = self._apply_pnav_drawdown_gate(
                    p_nav_inv, commodity_prices, universe_meta, as_of_date
                )
                components["p_nav_inv"] = gated
            else:
                components["p_nav_inv"] = p_nav_inv

        # 2. EV/EBITDA mid-cycle (inverted)
        if {"market_cap", "net_debt", "ebitda_ttm", "mid_cycle_ebitda"}.issubset(df.columns):
            _, ev_ebitda_mid = compute_ev_ebitda_mid_cycle(
                df["market_cap"], df["net_debt"],
                df["ebitda_ttm"], df["mid_cycle_ebitda"],
            )
            ev_ebitda_mid[ev_ebitda_mid <= 0] = np.nan
            components["ev_ebitda_mid_inv"] = -ev_ebitda_mid

        # 3. FCF yield (higher = better)
        if {"fcf_ttm", "market_cap"}.issubset(df.columns):
            fcf_yield = compute_fcf_yield(df["fcf_ttm"], df["market_cap"])
            components["fcf_yield"] = fcf_yield

        # 4. EV/Resource (inverted — lower multiple of resource base is cheaper)
        if {"market_cap", "net_debt", "resource_moz"}.issubset(df.columns):
            ev = df["market_cap"] + df["net_debt"]
            ev_resource = ev / df["resource_moz"]
            ev_resource[df["resource_moz"] <= 0] = np.nan
            components["ev_resource_inv"] = -ev_resource

        if not components:
            return pd.Series(dtype=float)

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

        if weight_used < 0.3:
            return pd.Series(dtype=float)

        if weight_used < 1.0:
            composite /= weight_used

        return composite.rename("value_raw")

    # ------------------------------------------------------------------ private

    def _apply_pnav_drawdown_gate(
        self,
        p_nav_inv: pd.Series,
        commodity_prices: pd.DataFrame,
        universe_meta: list[dict],
        as_of_date: pd.Timestamp,
    ) -> pd.Series:
        """Null P/NAV signal for tickers whose commodity is in deep drawdown.

        A commodity is in deep drawdown when its 3-year trailing drawdown is
        in the bottom quintile across the basket. Tickers mapped to that
        commodity have their P/NAV component set to NaN to avoid value traps.

        Parameters
        ----------
        p_nav_inv : pd.Series
            Inverted P/NAV values indexed by ticker.
        commodity_prices : pd.DataFrame
            Date-indexed commodity price history.
        universe_meta : list of dict
            Each dict has 'ticker' and 'primary_commodity'.
        as_of_date : pd.Timestamp

        Returns
        -------
        pd.Series
            p_nav_inv with NaN for tickers in gated commodities.
        """
        ticker_to_commodity = {
            u["ticker"]: u.get("primary_commodity", "")
            for u in universe_meta
        }

        # Compute 3yr trailing drawdown per commodity.
        lookback = int(3 * 252)
        prices_window = commodity_prices[commodity_prices.index <= as_of_date].iloc[-lookback:]

        drawdowns: dict[str, float] = {}
        for col in prices_window.columns:
            series = prices_window[col].dropna()
            if len(series) < 21:
                continue
            rolling_max = series.cummax()
            dd = (series / rolling_max - 1.0).iloc[-1]
            drawdowns[col] = float(dd)

        if len(drawdowns) < 2:
            return p_nav_inv

        dd_series = pd.Series(drawdowns)
        gate_threshold = dd_series.quantile(self._drawdown_gate_quintile)

        gated_commodities = set(
            c for c, dd in drawdowns.items() if dd <= gate_threshold
        )

        result = p_nav_inv.copy()
        for ticker in result.index:
            commodity = ticker_to_commodity.get(ticker, "")
            if commodity in gated_commodities:
                result[ticker] = np.nan

        return result

    @staticmethod
    def _latest_metrics(
        metrics: pd.DataFrame,
        as_of_date: pd.Timestamp,
    ) -> pd.DataFrame:
        """Select the most recent metric row per ticker ≤ as_of_date.

        Parameters
        ----------
        metrics : pd.DataFrame
        as_of_date : pd.Timestamp

        Returns
        -------
        pd.DataFrame
            One row per ticker; indexed by ticker.
        """
        df = metrics.reset_index() if isinstance(metrics.index, pd.MultiIndex) else metrics.copy()
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            df = df[df["date"] <= as_of_date]
            df = df.sort_values("date").groupby("ticker").last()
        elif "ticker" in df.columns:
            df = df.set_index("ticker")
        return df
