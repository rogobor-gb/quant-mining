"""
Commodity cycle classifier — 2D regime (level × trend).

Spec reference: mining_quantamental_system.md §4 (v2.0).

Classification grid (3 × 3 → 5 phases):

             falling     flat        rising
    high     downcycle   late_up     late_up
    mid      downcycle   mid_up      mid_up
    low      trough      trough      early_up

Inputs
------
* commodity_prices : pd.DataFrame
    Date-indexed, columns = commodity names (e.g. "copper", "gold", "iron_ore").
    Prices in USD per standard unit.
* mid_cycle_prices : pd.DataFrame or pd.Series
    Same columns; each cell is the current mid-cycle reference price.
    If a Series, treated as a fixed reference vector (no time dimension).

Output
------
RegimeResult dataclass with phase label + dimension values + factor weights.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class RegimeResult:
    """Immutable snapshot of the current commodity cycle regime.

    Parameters
    ----------
    phase : str
        Phase label: trough / early_upcycle / mid_upcycle / late_upcycle / downcycle.
    level_bucket : str
        "low" / "mid" / "high" based on log(spot / mid_cycle).
    trend_bucket : str
        "falling" / "flat" / "rising" based on EMA-smoothed 6m return.
    level_z : float
        Basket-weighted log(spot / mid_cycle) composite score.
    trend_value : float
        EMA-smoothed 6m log-return of the basket (decimal).
    level_p33 : float
        33rd-percentile of the trailing level distribution (threshold low→mid).
    level_p67 : float
        67th-percentile of the trailing level distribution (threshold mid→high).
    trend_sigma : float
        Trailing σ of the trend series used to define the flat band.
    alpha : float
        Quality factor weight for this phase.
    beta : float
        Value factor weight for this phase.
    gamma : float
        Momentum factor weight for this phase.
    as_of : pd.Timestamp
        Classification date.
    """

    phase: str
    level_bucket: str
    trend_bucket: str
    level_z: float
    trend_value: float
    level_p33: float
    level_p67: float
    trend_sigma: float
    alpha: float
    beta: float
    gamma: float
    as_of: pd.Timestamp


# Fallback phase conditions when YAML is not available.
_DEFAULT_CONDITIONS: dict[str, list[tuple[str, str]]] = {
    "trough":        [("low", "falling"), ("low", "flat")],
    "early_upcycle": [("low", "rising")],
    "mid_upcycle":   [("mid", "flat"), ("mid", "rising")],
    "late_upcycle":  [("high", "flat"), ("high", "rising")],
    "downcycle":     [("mid", "falling"), ("high", "falling")],
}

_DEFAULT_WEIGHTS: dict[str, dict[str, float]] = {
    "trough":        {"alpha": 0.50, "beta": 0.35, "gamma": 0.15},
    "early_upcycle": {"alpha": 0.25, "beta": 0.30, "gamma": 0.45},
    "mid_upcycle":   {"alpha": 0.35, "beta": 0.30, "gamma": 0.35},
    "late_upcycle":  {"alpha": 0.50, "beta": 0.20, "gamma": 0.30},
    "downcycle":     {"alpha": 0.55, "beta": 0.25, "gamma": 0.20},
}

_DEFAULT_BASKET: dict[str, float] = {
    "copper": 0.45,
    "iron_ore": 0.35,
    "gold": 0.20,
}

_DEFAULT_LEVEL_PARAMS: dict[str, float] = {
    "lookback_years": 15.0,
    "tercile_low_pctile": 33.3,
    "tercile_high_pctile": 66.7,
}

_DEFAULT_TREND_PARAMS: dict[str, float | int] = {
    "lookback_months": 6,
    "ema_smoothing_months": 3,
    "sigma_lookback_years": 10,
    "flat_band_multiplier": 0.5,
}


class CycleClassifier:
    """2D commodity cycle regime classifier (level × trend).

    Parameters
    ----------
    params_file : Path or None
        Path to ``cycle_params.yaml``. If None, built-in defaults are used.

    Notes
    -----
    Level dimension
    ~~~~~~~~~~~~~~~
    For each commodity ``c`` in the basket, compute::

        l_c(t) = log(spot_c(t) / mid_cycle_c(t))

    Basket level = Σ_c w_c × l_c(t) (basket-weighted).

    Tercile thresholds (P33, P67) are computed over the trailing
    ``lookback_years`` of daily observations. Level is bucketed as:

        level_z ≤ P33  → "low"
        P33 < level_z ≤ P67 → "mid"
        level_z > P67  → "high"

    Trend dimension
    ~~~~~~~~~~~~~~~
    For the basket, compute 6-month log-return series, then apply a
    3-month EMA to smooth::

        return_t = log(P_basket_t / P_basket_{t-126})   (≈ 6m)
        T(t) = EMA(return_t, span=63)                   (≈ 3m EMA)

    σ_T is computed over trailing ``sigma_lookback_years`` of T.

    Buckets:
        T < −0.5·σ_T  → "falling"
        |T| ≤ 0.5·σ_T → "flat"
        T > +0.5·σ_T  → "rising"

    Phase lookup
    ~~~~~~~~~~~~
    Phase is determined by matching (level_bucket, trend_bucket) against
    the ``conditions`` lists in the YAML / default table.  If no match is
    found, falls back to ``"mid_upcycle"``.
    """

    def __init__(self, params_file: Path | None = None) -> None:
        self._conditions = _DEFAULT_CONDITIONS
        self._weights = _DEFAULT_WEIGHTS
        self._basket = _DEFAULT_BASKET
        self._level_params = dict(_DEFAULT_LEVEL_PARAMS)
        self._trend_params = dict(_DEFAULT_TREND_PARAMS)

        if params_file is not None:
            p = Path(params_file)
            if p.exists():
                self._load_from_yaml(p)
            else:
                warnings.warn(
                    f"CycleClassifier: params_file '{p}' not found; using defaults.",
                    UserWarning,
                    stacklevel=2,
                )

    # ------------------------------------------------------------------ public

    def classify(
        self,
        commodity_prices: pd.DataFrame,
        mid_cycle_prices: pd.DataFrame | pd.Series,
        as_of: pd.Timestamp | None = None,
    ) -> RegimeResult:
        """Classify the current regime at a single point in time.

        Parameters
        ----------
        commodity_prices : pd.DataFrame
            Date-indexed price history. Columns must include the commodities
            in the basket (copper, iron_ore, gold).  Additional columns are
            ignored.
        mid_cycle_prices : pd.DataFrame or pd.Series
            Mid-cycle reference prices. If DataFrame, the row closest to
            ``as_of`` is used. If Series, treated as a fixed reference.
        as_of : pd.Timestamp or None
            Classification date. Defaults to the last date in ``commodity_prices``.

        Returns
        -------
        RegimeResult
        """
        if as_of is None:
            as_of = pd.Timestamp(commodity_prices.index[-1])

        prices_to = commodity_prices[commodity_prices.index <= as_of]
        if prices_to.empty:
            raise ValueError(
                f"No commodity price data available on or before {as_of.date()}."
            )

        mid_vec = self._resolve_mid_cycle(mid_cycle_prices, as_of)

        level_z = self._compute_level(prices_to, mid_vec, as_of)
        p33, p67 = self._level_thresholds(prices_to, mid_vec)
        level_bucket = self._bucket_level(level_z, p33, p67)

        trend_value, sigma_t = self._compute_trend(prices_to)
        trend_bucket = self._bucket_trend(
            trend_value, sigma_t, self._trend_params["flat_band_multiplier"]
        )

        phase = self._lookup_phase(level_bucket, trend_bucket)
        w = self._weights.get(phase, {"alpha": 1/3, "beta": 1/3, "gamma": 1/3})

        return RegimeResult(
            phase=phase,
            level_bucket=level_bucket,
            trend_bucket=trend_bucket,
            level_z=float(level_z),
            trend_value=float(trend_value),
            level_p33=float(p33),
            level_p67=float(p67),
            trend_sigma=float(sigma_t),
            alpha=w["alpha"],
            beta=w["beta"],
            gamma=w["gamma"],
            as_of=as_of,
        )

    def classify_history(
        self,
        commodity_prices: pd.DataFrame,
        mid_cycle_prices: pd.DataFrame | pd.Series,
        min_history_days: int = 252,
    ) -> pd.DataFrame:
        """Classify regime for every trading day with sufficient history.

        Parameters
        ----------
        commodity_prices : pd.DataFrame
        mid_cycle_prices : pd.DataFrame or pd.Series
        min_history_days : int
            Minimum number of days required before the first classification.
            Default 252 (≈ 1 year).

        Returns
        -------
        pd.DataFrame
            Columns: phase, level_bucket, trend_bucket, level_z,
            trend_value, alpha, beta, gamma.  Date-indexed.
        """
        dates = commodity_prices.index[commodity_prices.index >= (
            commodity_prices.index[0] + pd.Timedelta(days=min_history_days)
        )]

        rows = []
        for date in dates:
            try:
                result = self.classify(commodity_prices, mid_cycle_prices, as_of=pd.Timestamp(date))
                rows.append({
                    "date": date,
                    "phase": result.phase,
                    "level_bucket": result.level_bucket,
                    "trend_bucket": result.trend_bucket,
                    "level_z": result.level_z,
                    "trend_value": result.trend_value,
                    "alpha": result.alpha,
                    "beta": result.beta,
                    "gamma": result.gamma,
                })
            except Exception:
                pass

        if not rows:
            return pd.DataFrame()

        return pd.DataFrame(rows).set_index("date")

    def get_factor_weights(self, phase: str) -> dict[str, float]:
        """Return (alpha, beta, gamma) for the given phase.

        Parameters
        ----------
        phase : str
            Phase label.

        Returns
        -------
        dict with keys 'alpha', 'beta', 'gamma'
        """
        w = self._weights.get(phase.lower())
        if w is None:
            raise KeyError(
                f"Unknown phase '{phase}'. Valid: {list(self._weights.keys())}"
            )
        return dict(w)

    # ------------------------------------------------------------------ private

    def _resolve_mid_cycle(
        self,
        mid_cycle_prices: pd.DataFrame | pd.Series,
        as_of: pd.Timestamp,
    ) -> pd.Series:
        """Extract mid-cycle price vector at ``as_of``."""
        if isinstance(mid_cycle_prices, pd.Series):
            return mid_cycle_prices

        df = mid_cycle_prices[mid_cycle_prices.index <= as_of]
        if df.empty:
            return mid_cycle_prices.iloc[0]
        return df.iloc[-1]

    def _compute_level(
        self,
        prices: pd.DataFrame,
        mid_vec: pd.Series,
        as_of: pd.Timestamp,
    ) -> float:
        """Compute basket log(spot / mid_cycle) at ``as_of``."""
        spot = prices.iloc[-1]
        total_weight = 0.0
        level_z = 0.0

        for commodity, weight in self._basket.items():
            if commodity not in spot.index or commodity not in mid_vec.index:
                continue
            s = float(spot[commodity])
            m = float(mid_vec[commodity])
            if s > 0 and m > 0:
                level_z += weight * np.log(s / m)
                total_weight += weight

        if total_weight < 1e-6:
            return 0.0
        return level_z / total_weight

    def _level_thresholds(
        self,
        prices: pd.DataFrame,
        mid_vec: pd.Series,
    ) -> tuple[float, float]:
        """Compute P33/P67 of historical level_z distribution."""
        lookback_days = int(self._level_params["lookback_years"] * 252)
        hist = prices.iloc[-lookback_days:]

        levels: list[float] = []
        for date, row in hist.iterrows():
            val = 0.0
            total_w = 0.0
            for commodity, weight in self._basket.items():
                if commodity not in row.index or commodity not in mid_vec.index:
                    continue
                s = float(row[commodity])
                m = float(mid_vec[commodity])
                if s > 0 and m > 0:
                    val += weight * np.log(s / m)
                    total_w += weight
            if total_w > 1e-6:
                levels.append(val / total_w)

        if len(levels) < 10:
            return -0.1, 0.1

        arr = np.array(levels)
        p33 = float(np.percentile(arr, self._level_params["tercile_low_pctile"]))
        p67 = float(np.percentile(arr, self._level_params["tercile_high_pctile"]))
        return p33, p67

    @staticmethod
    def _bucket_level(level_z: float, p33: float, p67: float) -> str:
        if level_z <= p33:
            return "low"
        if level_z <= p67:
            return "mid"
        return "high"

    def _compute_trend(self, prices: pd.DataFrame) -> tuple[float, float]:
        """Compute EMA-smoothed 6m basket log-return and its trailing σ.

        Notes
        -----
        # TODO(strategy-review): σ calibration.  The flat band is ``0.5 * σ_T``
        # where σ_T is the std of an EMA-smoothed series of overlapping 126-day
        # log-returns.  Overlap (every return shares ~125/126 days with its
        # neighbours) combined with EMA smoothing strongly depresses σ_T, so
        # the "flat" classification rarely triggers and the regime tends to
        # oscillate rising ↔ falling — exactly the whipsaw the 5-day phase
        # confirmation (P1-7 / ``confirm_phase``) is meant to damp.
        # Proposal: estimate σ from non-overlapping 6m windows (every 126th
        # observation) or apply a Newey-West (HAC) correction for the overlap.
        # Calibrate against hand-labelled historical regime data before applying.
        # No behavioural change here.
        """
        lookback_months = int(self._trend_params["lookback_months"])
        ema_months = int(self._trend_params["ema_smoothing_months"])
        sigma_years = float(self._trend_params["sigma_lookback_years"])

        horizon_days = lookback_months * 21       # approx trading days
        ema_span = ema_months * 21

        # Build basket price series (weighted geometric mean via log-space).
        basket_log: pd.Series = pd.Series(0.0, index=prices.index)
        total_w = 0.0
        for commodity, weight in self._basket.items():
            if commodity not in prices.columns:
                continue
            col = prices[commodity].dropna()
            if col.empty:
                continue
            col = col.reindex(prices.index).ffill()
            log_col = np.log(col.clip(lower=1e-9))
            basket_log += weight * log_col
            total_w += weight

        if total_w < 1e-6 or basket_log.isna().all():
            return 0.0, 1.0

        basket_log = basket_log / total_w

        # 6-month log-return series.
        returns = basket_log - basket_log.shift(horizon_days)
        returns = returns.dropna()

        if len(returns) < ema_span:
            return float(returns.iloc[-1]) if not returns.empty else 0.0, 1.0

        # EMA smoothing.
        smoothed = returns.ewm(span=ema_span, adjust=False).mean()

        trend_value = float(smoothed.iloc[-1])

        # Trailing σ_T over sigma_lookback_years.
        sigma_window = int(sigma_years * 252)
        sigma_series = smoothed.iloc[-sigma_window:]
        sigma_t = float(sigma_series.std()) if len(sigma_series) > 10 else 1.0
        if sigma_t < 1e-9:
            sigma_t = 1.0

        return trend_value, sigma_t

    @staticmethod
    def _bucket_trend(trend: float, sigma: float, multiplier: float) -> str:
        band = multiplier * sigma
        if trend < -band:
            return "falling"
        if trend > band:
            return "rising"
        return "flat"

    def _lookup_phase(self, level_bucket: str, trend_bucket: str) -> str:
        """Find the phase whose conditions list contains (level, trend)."""
        pair = (level_bucket, trend_bucket)
        for phase, conditions in self._conditions.items():
            for cond in conditions:
                if tuple(cond) == pair:
                    return phase
        warnings.warn(
            f"CycleClassifier: no phase matched ({level_bucket}, {trend_bucket}); "
            "defaulting to 'mid_upcycle'.",
            UserWarning,
            stacklevel=3,
        )
        return "mid_upcycle"

    def _load_from_yaml(self, filepath: Path) -> None:
        with open(filepath, encoding="utf-8") as f:
            data = yaml.safe_load(f)

        phases = data.get("phases", {})
        if phases:
            self._conditions = {}
            self._weights = {}
            for phase_key, phase_data in phases.items():
                self._conditions[phase_key] = [
                    list(c) for c in phase_data.get("conditions", [])
                ]
                self._weights[phase_key] = {
                    "alpha": float(phase_data.get("alpha", 1 / 3)),
                    "beta":  float(phase_data.get("beta",  1 / 3)),
                    "gamma": float(phase_data.get("gamma", 1 / 3)),
                }

        basket = data.get("portfolio_basket", {})
        if basket:
            total = sum(float(v) for v in basket.values())
            if abs(total - 1.0) > 1e-4:
                warnings.warn(
                    f"portfolio_basket weights sum to {total:.4f}, not 1.0.",
                    UserWarning,
                    stacklevel=2,
                )
            self._basket = {k: float(v) for k, v in basket.items()}

        level = data.get("level", {})
        if level:
            self._level_params.update({k: float(v) for k, v in level.items()})

        trend = data.get("trend", {})
        if trend:
            self._trend_params.update(trend)


def confirm_phase(
    history: pd.DataFrame,
    min_days: int = 5,
) -> str:
    """Return the confirmed phase using an anti-whipsaw debounce rule.

    A phase is *active* only after it has been the raw classification for
    ``min_days`` consecutive business days; otherwise the previously confirmed
    phase is held.  (Spec §3 trigger note, §8.4.)

    Parameters
    ----------
    history : pd.DataFrame
        Must have columns ``date`` and ``phase``, sorted ascending by date.
        The latest row carries the most recent raw classification.
    min_days : int
        Number of consecutive calendar rows (business days) the new phase
        must persist before it becomes active.  Default 5.

    Returns
    -------
    str
        The confirmed (debounced) phase label.  Returns the most recent raw
        phase when the history is shorter than ``min_days`` rows.

    Notes
    -----
    This is a pure function with no side effects — safe to call in unit tests
    without any store or settings dependencies.
    """
    if history.empty or "phase" not in history.columns:
        return "mid_upcycle"

    df = history.copy()
    if "date" in df.columns:
        df = df.sort_values("date")

    phases = df["phase"].tolist()
    n = len(phases)

    if n < min_days:
        return phases[-1]

    # Walk backwards from the latest raw phase; find the run length.
    latest_phase = phases[-1]
    run_length = 0
    for p in reversed(phases):
        if p == latest_phase:
            run_length += 1
        else:
            break

    if run_length >= min_days:
        return latest_phase

    # New phase hasn't been held long enough; return the last *confirmed* phase.
    # Scan for the last phase that had a sufficient consecutive run.
    confirmed = phases[0]
    i = 0
    while i < n:
        current = phases[i]
        run = 0
        j = i
        while j < n and phases[j] == current:
            run += 1
            j += 1
        if run >= min_days:
            confirmed = current
        i = j

    return confirmed
