"""
Alert engine — generates actionable alerts when thresholds are breached.

Alert types:
    REGIME_CHANGE       — 2D cycle phase transitioned
    LARGE_MOVE          — single-name price move > ±threshold
    REVISION_JUMP       — consensus EPS revision > ±threshold
    CONSTRAINT_BREACH   — hard portfolio limit exceeded pre-rebalance
    STALE_DATA          — fundamental data > stale_data_days old
    HIGH_CONCENTRATION  — commodity > pre-cap warning threshold
    DRAWDOWN_ALERT      — portfolio drawdown > threshold
    AISC_INVERSION      — spot below AISC for ≥ N names
"""

from __future__ import annotations

from datetime import date

import pandas as pd


_SEVERITY_INFO     = "INFO"
_SEVERITY_WARN     = "WARN"
_SEVERITY_CRITICAL = "CRITICAL"


class AlertEngine:
    """Generate and format portfolio alerts.

    Parameters
    ----------
    max_drawdown_threshold : float
        Drawdown alert level. Default -0.10 (-10 %).
    high_concentration_threshold : float
        Pre-cap commodity warning. Default 0.30 (30 %).
    stale_data_days : int
        Fundamental data age trigger. Default 90.
    aisc_inversion_min_names : int
        AISC inversion alert when this many names are below spot. Default 3.
    large_move_threshold : float
        Single-day return trigger for LARGE_MOVE. Default ±0.05 (5 %).
    revision_jump_threshold : float
        EPS revision trigger for REVISION_JUMP. Default ±0.03 (3 %).
    """

    def __init__(
        self,
        max_drawdown_threshold: float = -0.10,
        high_concentration_threshold: float = 0.30,
        stale_data_days: int = 90,
        aisc_inversion_min_names: int = 3,
        large_move_threshold: float = 0.05,
        revision_jump_threshold: float = 0.03,
    ) -> None:
        self._dd_threshold     = max_drawdown_threshold
        self._conc_threshold   = high_concentration_threshold
        self._stale_days       = stale_data_days
        self._aisc_min         = aisc_inversion_min_names
        self._large_move_thr   = large_move_threshold
        self._revision_thr     = revision_jump_threshold

    # ------------------------------------------------------------------ public

    def check_all(
        self,
        portfolio_state: dict,
        current_regime: object | None = None,
        previous_phase: str | None = None,
    ) -> list[dict]:
        """Run all checks and return a list of alert dictionaries.

        Parameters
        ----------
        portfolio_state : dict
            * ``"weights"`` — pd.Series of current portfolio weights
            * ``"drawdown"`` — current drawdown as a negative decimal
            * ``"constraint_violations"`` — list of violation strings
            * ``"commodity_concentration"`` — pd.Series of commodity weights
            * ``"fundamental_dates"`` — dict[str, pd.Timestamp]
            * ``"aisc_margins"`` — pd.Series (negative = spot < AISC)
        current_regime : RegimeResult or None
            Output of ``CycleClassifier.classify()``.  When provided and
            the phase differs from ``previous_phase``, a REGIME_CHANGE alert
            is emitted.
        previous_phase : str or None
            Phase label from the prior run.

        Returns
        -------
        list[dict]
            Each dict: ``type``, ``severity``, ``message``, ``timestamp``.
        """
        alerts: list[dict] = []
        ts = pd.Timestamp.now()

        # 1. Regime change.
        if current_regime is not None and previous_phase is not None:
            current_phase = getattr(current_regime, "phase", str(current_regime))
            if current_phase != previous_phase:
                level  = getattr(current_regime, "level_bucket", "?")
                trend  = getattr(current_regime, "trend_bucket", "?")
                lz     = getattr(current_regime, "level_z", float("nan"))
                tv     = getattr(current_regime, "trend_value", float("nan"))
                alerts.append(self._alert(
                    "REGIME_CHANGE", _SEVERITY_INFO,
                    f"Cycle phase changed: {previous_phase} → {current_phase} "
                    f"(level={level}, trend={trend}, "
                    f"level_z={lz:.3f}, trend_value={tv:.3f})",
                    ts,
                ))

        # 2. Constraint breaches.
        for v in portfolio_state.get("constraint_violations", []):
            alerts.append(self._alert("CONSTRAINT_BREACH", _SEVERITY_WARN, v, ts))

        # 3. Drawdown alert.
        drawdown = float(portfolio_state.get("drawdown", 0.0))
        if drawdown < self._dd_threshold:
            alerts.append(self._alert(
                "DRAWDOWN_ALERT", _SEVERITY_CRITICAL,
                f"Portfolio drawdown {drawdown:.1%} breaches "
                f"{self._dd_threshold:.1%} threshold.",
                ts,
            ))

        # 4. High commodity concentration.
        conc = portfolio_state.get("commodity_concentration")
        if conc is not None:
            for commodity, w in conc.items():
                if float(w) >= self._conc_threshold:
                    alerts.append(self._alert(
                        "HIGH_CONCENTRATION", _SEVERITY_WARN,
                        f"Commodity '{commodity}' at {float(w):.1%} — "
                        "approaching hard cap.",
                        ts,
                    ))

        # 5. Stale fundamental data.
        today = pd.Timestamp.today()
        for ticker, last_update in portfolio_state.get("fundamental_dates", {}).items():
            days_old = int((today - pd.Timestamp(last_update)).days)
            if days_old > self._stale_days:
                alerts.append(self._alert(
                    "STALE_DATA", _SEVERITY_WARN,
                    f"{ticker}: fundamental data is {days_old}d old "
                    f"(threshold: {self._stale_days}d).",
                    ts,
                ))

        # 6. AISC inversion (spot below cost floor).
        aisc_margins = portfolio_state.get("aisc_margins")
        if aisc_margins is not None:
            inverted = aisc_margins[aisc_margins < 0]
            if len(inverted) >= self._aisc_min:
                alerts.append(self._alert(
                    "AISC_INVERSION", _SEVERITY_WARN,
                    f"{len(inverted)} names have spot < AISC: "
                    f"{inverted.index.tolist()}. Potential margin pressure.",
                    ts,
                ))

        return alerts

    def check_large_moves(
        self,
        prices: pd.DataFrame,
        as_of_date: pd.Timestamp | None = None,
    ) -> list[dict]:
        """Flag single-name price moves ≥ ``large_move_threshold`` on ``as_of_date``.

        Parameters
        ----------
        prices : pd.DataFrame
            Adjusted close prices. Date-indexed, columns = tickers.
        as_of_date : pd.Timestamp or None
            Date to check. Defaults to the last available date.

        Returns
        -------
        list[dict]
            LARGE_MOVE alerts for each ticker that breached the threshold.
        """
        if prices.empty or len(prices) < 2:
            return []

        ts = pd.Timestamp.now()
        if as_of_date is not None:
            prices = prices[prices.index <= as_of_date]

        if len(prices) < 2:
            return []

        today_prices = prices.iloc[-1]
        prev_prices  = prices.iloc[-2]
        returns = (today_prices - prev_prices) / prev_prices.abs().replace(0, float("nan"))

        alerts = []
        for ticker, ret in returns.items():
            if abs(float(ret)) >= self._large_move_thr:
                direction = "UP" if float(ret) > 0 else "DOWN"
                alerts.append(self._alert(
                    "LARGE_MOVE",
                    _SEVERITY_WARN if abs(float(ret)) < 0.10 else _SEVERITY_CRITICAL,
                    f"{ticker}: {direction} {abs(float(ret)):.1%} on "
                    f"{prices.index[-1].date()} "
                    f"(threshold ±{self._large_move_thr:.0%}).",
                    ts,
                ))

        return alerts

    def check_revisions(
        self,
        current_estimates: pd.Series,
        prior_estimates: pd.Series,
    ) -> list[dict]:
        """Flag consensus EPS revisions ≥ ``revision_jump_threshold``.

        Parameters
        ----------
        current_estimates : pd.Series
            Current-period consensus EPS. Index = ticker.
        prior_estimates : pd.Series
            Prior-period consensus EPS (e.g. 4 weeks ago). Index = ticker.

        Returns
        -------
        list[dict]
            REVISION_JUMP alerts for each ticker that breached the threshold.
        """
        ts = pd.Timestamp.now()
        alerts = []

        all_tickers = current_estimates.index.intersection(prior_estimates.index)
        for ticker in all_tickers:
            cur  = float(current_estimates[ticker])
            prev = float(prior_estimates[ticker])

            if abs(prev) < 1e-9:
                continue

            pct_change = (cur - prev) / abs(prev)
            if abs(pct_change) >= self._revision_thr:
                direction = "UP" if pct_change > 0 else "DOWN"
                alerts.append(self._alert(
                    "REVISION_JUMP", _SEVERITY_INFO,
                    f"{ticker}: EPS revision {direction} {pct_change:.1%} "
                    f"(threshold ±{self._revision_thr:.0%}). "
                    f"Prior: {prev:.2f} → Current: {cur:.2f}.",
                    ts,
                ))

        return alerts

    def format_daily_digest(self, alerts: list[dict]) -> str:
        """Format alerts as a plain-text daily digest.

        Parameters
        ----------
        alerts : list[dict]

        Returns
        -------
        str
        """
        if not alerts:
            return "Mining Quant — Daily Digest: No alerts today.\n"

        severity_order = {_SEVERITY_CRITICAL: 0, _SEVERITY_WARN: 1, _SEVERITY_INFO: 2}
        sorted_alerts  = sorted(
            alerts, key=lambda x: severity_order.get(x["severity"], 9)
        )

        lines = ["Mining Quant — Daily Digest", "=" * 50]
        for a in sorted_alerts:
            lines.append(f"[{a['severity']:8s}] {a['type']}: {a['message']}")
        lines.append("=" * 50)
        return "\n".join(lines)

    # ------------------------------------------------------------------ private

    @staticmethod
    def _alert(
        alert_type: str,
        severity: str,
        message: str,
        timestamp: pd.Timestamp,
    ) -> dict:
        return {
            "type":      alert_type,
            "severity":  severity,
            "message":   message,
            "timestamp": timestamp,
        }
