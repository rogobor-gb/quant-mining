"""
Performance analytics and attribution (Layer 6).

Provides:
- Standard performance statistics (CAGR, Sharpe, Calmar, max DD, IR).
- Brinson-Hood-Beebower attribution decomposed into stock selection,
  commodity-group allocation, and interaction.
- Active share.

Brinson-Hood-Beebower in mining context
-----------------------------------------
"Sectors" = primary commodity groups (copper, gold, iron_ore, …).

For each commodity group i:

    Selection_i   = w_b_i × (r_p_i  − r_b_i)
    Allocation_i  = (w_p_i − w_b_i) × (r_b_i  − r_B)
    Interaction_i = (w_p_i − w_b_i) × (r_p_i  − r_b_i)
    Total_i       = Selection_i + Allocation_i + Interaction_i

where:
    w_p_i  = portfolio weight in commodity i
    w_b_i  = benchmark weight in commodity i
    r_p_i  = portfolio return from commodity i
             (weighted avg stock returns within i, portfolio weights)
    r_b_i  = benchmark return from commodity i
             (weighted avg stock returns within i, benchmark weights)
    r_B    = total benchmark return over the period
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class PerformanceAnalytics:
    """Portfolio performance attribution and analytics.

    Parameters
    ----------
    risk_free_rate : float
        Annual risk-free rate as a decimal. Default 0.05.
    """

    def __init__(self, risk_free_rate: float = 0.05) -> None:
        self._rfr = risk_free_rate

    # ------------------------------------------------------------------ core stats

    def compute_returns(
        self,
        weights_history: pd.DataFrame,
        prices: pd.DataFrame,
    ) -> pd.Series:
        """Compute daily portfolio returns from a holdings history.

        Parameters
        ----------
        weights_history : pd.DataFrame
            Holdings weights. Rows = dates, columns = tickers.
        prices : pd.DataFrame
            Adjusted close prices. Same column set and date index.

        Returns
        -------
        pd.Series
            Daily portfolio returns. Index = date.
        """
        asset_returns = prices.pct_change().fillna(0.0)
        common_cols  = weights_history.columns.intersection(asset_returns.columns)
        common_dates = weights_history.index.intersection(asset_returns.index)

        w = weights_history.loc[common_dates, common_cols].shift(1).fillna(0.0)
        r = asset_returns.loc[common_dates, common_cols]
        return (w * r).sum(axis=1).rename("portfolio_return")

    def compute_sharpe(self, returns: pd.Series, annualise: bool = True) -> float:
        """Annualised Sharpe ratio.

        Parameters
        ----------
        returns : pd.Series
            Daily returns.
        annualise : bool

        Returns
        -------
        float
        """
        daily_rfr = self._rfr / 252
        excess = returns - daily_rfr
        if excess.std(ddof=1) == 0:
            return float("nan")
        sharpe = excess.mean() / excess.std(ddof=1)
        return float(sharpe * np.sqrt(252) if annualise else sharpe)

    def compute_max_drawdown(self, returns: pd.Series) -> float:
        """Maximum drawdown from daily returns.

        Returns
        -------
        float
            Negative decimal (e.g. -0.25 = -25 %).
        """
        cumulative  = (1 + returns).cumprod()
        rolling_max = cumulative.cummax()
        return float(((cumulative - rolling_max) / rolling_max).min())

    def calmar_ratio(self, returns: pd.Series) -> float:
        """Calmar ratio = annualised return / |max drawdown|.

        Returns
        -------
        float
        """
        cagr = self.compute_annualised_return(returns)
        mdd  = self.compute_max_drawdown(returns)
        if mdd == 0 or np.isnan(mdd):
            return float("nan")
        return float(cagr / abs(mdd))

    def compute_information_ratio(
        self,
        portfolio_returns: pd.Series,
        benchmark_returns: pd.Series,
    ) -> float:
        """Annualised Information Ratio (alpha / TE).

        Parameters
        ----------
        portfolio_returns : pd.Series
        benchmark_returns : pd.Series

        Returns
        -------
        float
        """
        active = portfolio_returns - benchmark_returns
        te = active.std(ddof=1) * np.sqrt(252)
        if te == 0:
            return float("nan")
        return float((active.mean() * 252) / te)

    def compute_annualised_return(self, returns: pd.Series) -> float:
        """CAGR from daily returns.

        Returns
        -------
        float
        """
        n = len(returns)
        if n == 0:
            return float("nan")
        cumulative = float((1 + returns).prod())
        return float(cumulative ** (252 / n) - 1)

    def active_share(
        self,
        portfolio_weights: pd.Series,
        benchmark_weights: pd.Series,
    ) -> float:
        """Active Share = 0.5 × Σ |w_p_i − w_b_i|.

        Parameters
        ----------
        portfolio_weights : pd.Series
        benchmark_weights : pd.Series

        Returns
        -------
        float in [0, 1].
        """
        all_tickers = portfolio_weights.index.union(benchmark_weights.index)
        p = portfolio_weights.reindex(all_tickers, fill_value=0.0)
        b = benchmark_weights.reindex(all_tickers, fill_value=0.0)
        return float(0.5 * (p - b).abs().sum())

    def summary_stats(
        self,
        portfolio_returns: pd.Series,
        benchmark_returns: pd.Series | None = None,
        portfolio_weights: pd.Series | None = None,
        benchmark_weights: pd.Series | None = None,
    ) -> dict[str, float]:
        """Compute a standard performance stat table.

        Parameters
        ----------
        portfolio_returns : pd.Series
        benchmark_returns : pd.Series or None
        portfolio_weights : pd.Series or None
            Used for active share.
        benchmark_weights : pd.Series or None

        Returns
        -------
        dict
            Keys: cagr, annualised_vol, sharpe, calmar, max_drawdown,
                  information_ratio (if benchmark provided),
                  active_share (if weights provided).
        """
        stats: dict[str, float] = {
            "cagr":           self.compute_annualised_return(portfolio_returns),
            "annualised_vol": float(portfolio_returns.std(ddof=1) * np.sqrt(252)),
            "sharpe":         self.compute_sharpe(portfolio_returns),
            "calmar":         self.calmar_ratio(portfolio_returns),
            "max_drawdown":   self.compute_max_drawdown(portfolio_returns),
        }

        if benchmark_returns is not None:
            stats["information_ratio"] = self.compute_information_ratio(
                portfolio_returns, benchmark_returns
            )
            active = portfolio_returns - benchmark_returns
            stats["annualised_alpha"] = float(active.mean() * 252)
            stats["tracking_error"]   = float(active.std(ddof=1) * np.sqrt(252))

        if portfolio_weights is not None and benchmark_weights is not None:
            stats["active_share"] = self.active_share(
                portfolio_weights, benchmark_weights
            )

        return stats

    # ------------------------------------------------------------------ attribution

    def brinson_attribution(
        self,
        portfolio_weights: pd.Series,
        benchmark_weights: pd.Series,
        asset_returns: pd.Series,
        commodity_map: dict[str, str],
        benchmark_total_return: float | None = None,
    ) -> pd.DataFrame:
        """Brinson-Hood-Beebower attribution decomposed by commodity group.

        Parameters
        ----------
        portfolio_weights : pd.Series
            Portfolio weights at the start of the period. Index = ticker.
        benchmark_weights : pd.Series
            Benchmark weights at the start of the period. Index = ticker.
        asset_returns : pd.Series
            Total returns for the period. Index = ticker.
        commodity_map : dict
            Ticker → primary commodity label.
        benchmark_total_return : float or None
            Benchmark total portfolio return for the period.
            Computed from ``benchmark_weights × asset_returns`` when None.

        Returns
        -------
        pd.DataFrame
            Columns: commodity, portfolio_weight, benchmark_weight,
            portfolio_return, benchmark_return,
            selection, allocation, interaction, total.
            Includes a ``_total_`` summary row.
        """
        all_tickers = portfolio_weights.index.union(benchmark_weights.index)
        w_p = portfolio_weights.reindex(all_tickers, fill_value=0.0)
        w_b = benchmark_weights.reindex(all_tickers, fill_value=0.0)
        r   = asset_returns.reindex(all_tickers, fill_value=0.0)

        if benchmark_total_return is None:
            benchmark_total_return = float((w_b * r).sum())

        # Group by commodity.
        commodities = sorted({commodity_map.get(str(t), "other") for t in all_tickers})
        rows = []

        for comm in commodities:
            members = [t for t in all_tickers if commodity_map.get(str(t), "other") == comm]

            wp_i = float(w_p[members].sum())
            wb_i = float(w_b[members].sum())

            r_members = r[members]
            # Portfolio return within group (RP-weighted).
            if wp_i > 0:
                rp_i = float((w_p[members] / wp_i * r_members).sum())
            else:
                rp_i = float(r_members.mean()) if len(members) > 0 else 0.0

            # Benchmark return within group (benchmark-weighted).
            if wb_i > 0:
                rb_i = float((w_b[members] / wb_i * r_members).sum())
            else:
                rb_i = float(r_members.mean()) if len(members) > 0 else 0.0

            selection   = wb_i * (rp_i - rb_i)
            allocation  = (wp_i - wb_i) * (rb_i - benchmark_total_return)
            interaction = (wp_i - wb_i) * (rp_i - rb_i)

            rows.append({
                "commodity":        comm,
                "portfolio_weight": wp_i,
                "benchmark_weight": wb_i,
                "portfolio_return": rp_i,
                "benchmark_return": rb_i,
                "selection":        selection,
                "allocation":       allocation,
                "interaction":      interaction,
                "total":            selection + allocation + interaction,
            })

        df = pd.DataFrame(rows)

        # Summary row.
        totals = {
            "commodity":        "_total_",
            "portfolio_weight": df["portfolio_weight"].sum(),
            "benchmark_weight": df["benchmark_weight"].sum(),
            "portfolio_return":  float((w_p * r).sum()),
            "benchmark_return":  benchmark_total_return,
            "selection":         df["selection"].sum(),
            "allocation":        df["allocation"].sum(),
            "interaction":       df["interaction"].sum(),
            "total":             df["total"].sum(),
        }
        df = pd.concat([df, pd.DataFrame([totals])], ignore_index=True)

        return df
