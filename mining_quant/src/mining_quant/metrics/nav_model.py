"""
NAV (Net Asset Value) model — depletion-DCF with ARO and streaming carve-out.

Spec reference: mining_quantamental_system.md §6.1 (v2.0).

Formula (operational producers)
---------------------------------
::

    NAV = Σ_{i,t} q_{i,t} · (P̄_i - C_{i,t}) · (1 - τ) · (1 + r)^{-t}
          + V_opt
          − ND
          − ARO
          − GA_cap

where:
    q_{i,t}  = production of mine i in year t (koz or kt)
    P̄_i      = mid-cycle price for commodity i ($/unit, real)
    C_{i,t}  = co-product AISC for mine i in year t ($/unit)
    τ        = effective tax rate
    r        = real discount rate = TIPS_10yr + company_spread
    V_opt    = exploration optionality premium (fraction of resource NPV)
    ND       = net debt ($M)
    ARO      = asset retirement obligation PV ($M, from reclamation_liability)
    GA_cap   = PV of corporate G&A as perpetuity = annual_ga / r ($M)

For flat-production assumption (no explicit schedule), a constant annual
production is used across the reserve life::

    q_{i,t} = total_production_koz / reserve_life_years

Streaming / royalty firms
--------------------------
For tickers flagged ``type = "streaming"`` in universe.yaml, a separate
royalty-stream NAV model is applied.  Streaming NAV is estimated as::

    streaming_NAV = Σ_i (royalty_fraction_i · P̄_i · GEO_i) · (1-τ) / r

where GEO_i is the gold-equivalent ounces (GEO) attributable per year from
each royalty/stream.  When GEO data is not provided, the model falls back
to a price/earnings multiple applied to royalty revenue.

Units
------
All monetary values in $M (millions of USD).
Production in koz (thousands of ounces) or kt (thousands of metric tonnes).
Prices in $/oz or $/t.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


class NAVModel:
    """Depletion-DCF NAV model for mining equities.

    Parameters
    ----------
    real_rate : float
        Base real discount rate (e.g. 0.05 for 5 %). Sourced from FRED
        DFII10 at computation time.
    company_spread : pd.Series
        Additional credit / project-risk spread per ticker (decimal).
        Index = ticker.
    tax_rate : float
        Effective corporate tax rate. Default 0.28.
    royalty_rate : float
        Average royalty rate on gross revenue. Default 0.035.
    exploration_premium : float
        Fraction of base NAV added as exploration / optionality premium.
        Default 0.0 (disabled).  A flat constant premium washes out of the
        cross-sectional P/NAV ranking (it is a scalar multiplier), so it
        adds nothing to selection.  Set to a data-driven value (e.g.
        resource-to-reserve ratio) when that data is available.
        # TODO(strategy-review): replace with a resource/reserve-ratio-
        # driven premium so the uplift varies cross-sectionally.
    streaming_pe_fallback : float
        Price-to-earnings multiple applied to royalty revenue when GEO
        data is unavailable for streaming tickers. Default 30.0.

    Notes
    -----
    The discount rate applied to ticker ``t`` is::

        r_t = real_rate + company_spread.get(t, 0.0)

    If ``real_rate`` is not yet available (FRED data missing), the caller
    should pass a conservative default such as 0.06 (real 6 %).
    """

    def __init__(
        self,
        real_rate: float,
        company_spread: pd.Series,
        tax_rate: float = 0.28,
        royalty_rate: float = 0.035,
        exploration_premium: float = 0.0,
        streaming_pe_fallback: float = 30.0,
    ) -> None:
        if real_rate <= 0:
            raise ValueError(f"real_rate must be positive; got {real_rate}.")
        if not (0.0 <= tax_rate <= 1.0):
            raise ValueError(f"tax_rate must be in [0, 1]; got {tax_rate}.")
        if not (0.0 <= royalty_rate <= 1.0):
            raise ValueError(f"royalty_rate must be in [0, 1]; got {royalty_rate}.")
        if not (0.0 <= exploration_premium <= 1.0):
            raise ValueError(
                f"exploration_premium must be in [0, 1]; got {exploration_premium}."
            )

        self.real_rate = real_rate
        self.company_spread = company_spread
        self.tax_rate = tax_rate
        self.royalty_rate = royalty_rate
        self.exploration_premium = exploration_premium
        self.streaming_pe_fallback = streaming_pe_fallback

    # ------------------------------------------------------------------ public

    def compute_nav_per_share(
        self,
        production_profile: pd.DataFrame,
        aisc_per_ticker: pd.Series,
        mid_cycle_prices: dict[str, float],
        shares_outstanding: pd.Series,
        net_debt_per_ticker: pd.Series,
        commodity_per_ticker: pd.Series | None = None,
        aro_per_ticker: pd.Series | None = None,
        corporate_overhead_per_ticker: pd.Series | None = None,
        streaming_tickers: list[str] | None = None,
        streaming_geo_per_ticker: pd.Series | None = None,
        streaming_royalty_revenue_per_ticker: pd.Series | None = None,
    ) -> pd.Series:
        """Compute NAV per share for each ticker.

        Parameters
        ----------
        production_profile : pd.DataFrame
            Annual production estimates.  MultiIndex ``(ticker, year)``
            with one column ``production_koz`` (or ``production_kt``).
            Year values are integers (1 = one year from now).
        aisc_per_ticker : pd.Series
            Co-product AISC per ticker, same unit as ``mid_cycle_prices``.
            Index = ticker.
        mid_cycle_prices : dict
            Mid-cycle price per commodity key (e.g. ``"gold": 1650.0``).
        shares_outstanding : pd.Series
            Diluted shares outstanding in millions.  Index = ticker.
        net_debt_per_ticker : pd.Series
            Net debt in $M.  Index = ticker.
        commodity_per_ticker : pd.Series or None
            Primary commodity key per ticker.  Defaults to ``"gold"`` for
            all tickers when None.
        aro_per_ticker : pd.Series or None
            Present value of asset retirement obligations in $M.
            When None, ARO is ignored (conservative underestimate of liabilities).
        corporate_overhead_per_ticker : pd.Series or None
            Annual G&A / corporate overhead in $M.  Capitalised as a
            perpetuity: GA_cap = overhead / r.
        streaming_tickers : list of str or None
            Tickers classified as streaming / royalty firms.  These use the
            streaming NAV formula rather than depletion-DCF.
        streaming_geo_per_ticker : pd.Series or None
            Annual attributable gold-equivalent ounces (koz) per streaming ticker.
        streaming_royalty_revenue_per_ticker : pd.Series or None
            Annual royalty revenue ($M) per streaming ticker — used as
            fallback when GEO data is absent.

        Returns
        -------
        pd.Series
            NAV per share by ticker.  Index = ticker.
        """
        if commodity_per_ticker is None:
            commodity_per_ticker = pd.Series(
                "gold", index=aisc_per_ticker.index
            )

        streaming_set = set(streaming_tickers) if streaming_tickers else set()
        tickers = aisc_per_ticker.index.tolist()
        navs: dict[str, float] = {}

        for ticker in tickers:
            if ticker in streaming_set:
                navs[ticker] = self._compute_streaming_nav(
                    ticker=ticker,
                    mid_cycle_prices=mid_cycle_prices,
                    net_debt=float(net_debt_per_ticker.get(ticker, 0.0)),
                    aro=float(aro_per_ticker.get(ticker, 0.0)) if aro_per_ticker is not None else 0.0,
                    geo_koz=(
                        float(streaming_geo_per_ticker.get(ticker, np.nan))
                        if streaming_geo_per_ticker is not None
                        else np.nan
                    ),
                    royalty_revenue=(
                        float(streaming_royalty_revenue_per_ticker.get(ticker, np.nan))
                        if streaming_royalty_revenue_per_ticker is not None
                        else np.nan
                    ),
                )
            else:
                navs[ticker] = self._compute_operational_nav(
                    ticker=ticker,
                    production_profile=production_profile,
                    aisc=float(aisc_per_ticker.get(ticker, np.nan)),
                    mid_cycle_price=mid_cycle_prices.get(
                        str(commodity_per_ticker.get(ticker, "gold")), np.nan
                    ),
                    net_debt=float(net_debt_per_ticker.get(ticker, 0.0)),
                    aro=(
                        float(aro_per_ticker.get(ticker, 0.0))
                        if aro_per_ticker is not None
                        else 0.0
                    ),
                    corporate_overhead=(
                        float(corporate_overhead_per_ticker.get(ticker, 0.0))
                        if corporate_overhead_per_ticker is not None
                        else 0.0
                    ),
                )

        nav_series = pd.Series(navs)
        shares = shares_outstanding.reindex(nav_series.index)
        nav_per_share = nav_series / shares
        nav_per_share[shares <= 0] = np.nan
        return nav_per_share.rename("nav_per_share")

    def sensitivity_to_spot(
        self,
        base_nav: pd.Series,
        production_profile: pd.DataFrame,
        aisc_per_ticker: pd.Series,
        base_mid_cycle: dict[str, float],
        shares_outstanding: pd.Series,
        net_debt_per_ticker: pd.Series,
        commodity_per_ticker: pd.Series | None = None,
        aro_per_ticker: pd.Series | None = None,
        corporate_overhead_per_ticker: pd.Series | None = None,
        streaming_tickers: list[str] | None = None,
        streaming_geo_per_ticker: pd.Series | None = None,
        delta_pct: float = 0.10,
    ) -> pd.DataFrame:
        """Sensitivity of NAV per share to ±``delta_pct`` shift in mid-cycle prices.

        Parameters
        ----------
        base_nav : pd.Series
            Baseline NAV per share from a prior ``compute_nav_per_share`` call.
        delta_pct : float
            Fractional price shift applied symmetrically.  Default 0.10 (10 %).

        Returns
        -------
        pd.DataFrame
            Columns: nav_base, nav_up, nav_down, pct_change_up, pct_change_down.
        """
        spot_up   = {k: v * (1 + delta_pct) for k, v in base_mid_cycle.items()}
        spot_down = {k: v * (1 - delta_pct) for k, v in base_mid_cycle.items()}

        nav_up = self.compute_nav_per_share(
            production_profile, aisc_per_ticker, spot_up,
            shares_outstanding, net_debt_per_ticker,
            commodity_per_ticker, aro_per_ticker, corporate_overhead_per_ticker,
            streaming_tickers, streaming_geo_per_ticker,
        )
        nav_down = self.compute_nav_per_share(
            production_profile, aisc_per_ticker, spot_down,
            shares_outstanding, net_debt_per_ticker,
            commodity_per_ticker, aro_per_ticker, corporate_overhead_per_ticker,
            streaming_tickers, streaming_geo_per_ticker,
        )

        base_abs = base_nav.abs().replace(0, np.nan)
        return pd.DataFrame({
            "nav_base": base_nav,
            "nav_up": nav_up,
            "nav_down": nav_down,
            "pct_change_up":   (nav_up   - base_nav) / base_abs,
            "pct_change_down": (nav_down - base_nav) / base_abs,
        })

    # ------------------------------------------------------------------ private

    def _compute_operational_nav(
        self,
        ticker: str,
        production_profile: pd.DataFrame,
        aisc: float,
        mid_cycle_price: float,
        net_debt: float,
        aro: float,
        corporate_overhead: float,
    ) -> float:
        """Depletion-DCF NAV for an operational producer.

        Parameters
        ----------
        ticker : str
        production_profile : pd.DataFrame
            MultiIndex (ticker, year) with column(s) for production volume.
        aisc : float
            AISC in $/unit.
        mid_cycle_price : float
            Mid-cycle price in $/unit.
        net_debt : float
            Net debt in $M.
        aro : float
            PV of asset retirement obligation in $M.
        corporate_overhead : float
            Annual G&A in $M; capitalised as perpetuity.

        Returns
        -------
        float
            NAV in $M.
        """
        if np.isnan(aisc) or np.isnan(mid_cycle_price):
            return np.nan

        spread = float(self.company_spread.get(ticker, 0.0))
        r = self.real_rate + spread
        if r <= 0:
            warnings.warn(
                f"Discount rate for {ticker} is non-positive ({r:.4f}); "
                "using floor of 0.01.",
                UserWarning,
                stacklevel=3,
            )
            r = 0.01

        # Extract production schedule.
        try:
            prod_schedule = production_profile.xs(ticker, level="ticker")
        except KeyError:
            return np.nan

        # Resolve production column.
        prod_col = None
        for candidate in ("production_koz", "production_kt", "production"):
            if candidate in prod_schedule.columns:
                prod_col = candidate
                break
        if prod_col is None and not prod_schedule.empty:
            prod_col = prod_schedule.columns[0]
        if prod_col is None:
            return np.nan

        nav_pre_debt: float = 0.0
        for year, prod_vol in prod_schedule[prod_col].items():
            if pd.isna(prod_vol) or prod_vol <= 0:
                continue
            t = int(year)
            # Annual margin in $k (production in koz, price in $/oz → $k).
            margin_k = (mid_cycle_price - aisc) * float(prod_vol)
            # After-tax, after-royalty cash flow in $k.
            cf_k = margin_k * (1.0 - self.tax_rate) * (1.0 - self.royalty_rate)
            nav_pre_debt += cf_k / ((1.0 + r) ** t)

        # Convert from $k to $M.
        nav_pre_debt /= 1_000.0

        # Deduct PV of corporate G&A (perpetuity).
        if corporate_overhead > 0:
            nav_pre_debt -= corporate_overhead / r

        # Add exploration optionality premium.
        nav_pre_debt *= (1.0 + self.exploration_premium)

        # Deduct net debt and ARO.
        nav = nav_pre_debt - net_debt - aro

        return nav

    def _compute_streaming_nav(
        self,
        ticker: str,
        mid_cycle_prices: dict[str, float],
        net_debt: float,
        aro: float,
        geo_koz: float,
        royalty_revenue: float,
    ) -> float:
        """Royalty-stream NAV for streaming / royalty firms.

        Uses attributable GEO if available, otherwise falls back to a
        price-to-earnings multiple on royalty revenue.

        Parameters
        ----------
        ticker : str
        mid_cycle_prices : dict
        net_debt : float ($M)
        aro : float ($M)
        geo_koz : float
            Annual attributable gold-equivalent ounces (koz).
        royalty_revenue : float
            Annual royalty revenue ($M) — fallback when GEO is NaN.

        Returns
        -------
        float
            NAV in $M.
        """
        spread = float(self.company_spread.get(ticker, 0.0))
        r = self.real_rate + spread
        if r <= 0:
            r = 0.01

        gold_price = mid_cycle_prices.get("gold", np.nan)

        if not np.isnan(geo_koz) and geo_koz > 0 and not np.isnan(gold_price):
            # Annual attributable royalty revenue in $M.
            # GEO in koz, gold_price in $/oz → revenue in $k → /1000 for $M.
            annual_royalty_m = (geo_koz * gold_price) / 1_000.0
            royalty_nav = annual_royalty_m * (1.0 - self.tax_rate) / r
        elif not np.isnan(royalty_revenue) and royalty_revenue > 0:
            # Fallback: revenue multiple on royalty revenue (NOT a PE multiple).
            # This is a revenue-multiple NAV, not directly comparable to the
            # GEO-DCF branch above.  Use only when GEO data is unavailable.
            # # TODO(strategy-review): prefer GEO-DCF; flag when this branch fires
            # so analysts can supply GEO data and move streamers to the DCF path.
            royalty_nav = royalty_revenue * self.streaming_pe_fallback
        else:
            return np.nan

        # Add optionality premium and deduct liabilities.
        royalty_nav *= (1.0 + self.exploration_premium)
        nav = royalty_nav - net_debt - aro
        return nav
