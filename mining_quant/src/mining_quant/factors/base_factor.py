"""
Abstract base class for all factor score engines (Layer 3).

Concrete factor classes (Quality, Value, Momentum) must implement
``compute()``. The base class provides cross-sectional z-scoring with
winsorisation, coverage-gated publishing, and audit logging hooks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from mining_quant.utils.zscore import cross_sectional_zscore


class BaseFactor(ABC):
    """Base class for Quality, Value, and Momentum factor engines.

    Parameters
    ----------
    universe : list of str
        Canonical tickers in the investment universe.
    winsor_threshold : float
        Cap raw factor values at ±winsor_threshold standard deviations
        before z-scoring. Default 3.0.
    min_coverage : float
        Minimum fraction of universe tickers that must have non-NaN values
        before a score is published. When coverage is below this threshold,
        ``score()`` returns an all-NaN Series and sets
        ``self.last_coverage_ok = False``. Default 0.70.

    Notes
    -----
    The ``compute()`` method must return raw (un-z-scored) values. The
    ``score()`` method is the public entry point that calls ``compute()``
    and then applies cross-sectional z-scoring — or suppresses publication
    when coverage is insufficient.
    """

    def __init__(
        self,
        universe: list[str],
        winsor_threshold: float = 3.0,
        min_coverage: float = 0.70,
    ) -> None:
        self._universe = list(universe)
        self._winsor_threshold = winsor_threshold
        self._min_coverage = min_coverage
        self.last_coverage_ok: bool = True
        self.last_coverage_ratio: float = 1.0

    # ------------------------------------------------------------------ public

    @abstractmethod
    def compute(
        self,
        data: dict[str, pd.DataFrame],
        as_of_date: pd.Timestamp,
    ) -> pd.Series:
        """Compute raw (un-normalised) factor values.

        Parameters
        ----------
        data : dict of str → pd.DataFrame
            Named data inputs (e.g. ``"fundamentals"``, ``"prices"``).
        as_of_date : pd.Timestamp
            Computation date. Data must be filtered to ≤ as_of_date
            before this method is called.

        Returns
        -------
        pd.Series
            Raw factor values indexed by ticker. May contain NaN for
            tickers with insufficient data.
        """
        ...

    def score(
        self,
        data: dict[str, pd.DataFrame],
        as_of_date: pd.Timestamp,
    ) -> pd.Series:
        """Compute raw factor, check coverage, and z-score cross-sectionally.

        Publication is suppressed (all-NaN returned) when the fraction of
        universe tickers with valid data is below ``min_coverage``.  The
        caller can inspect ``self.last_coverage_ok`` and
        ``self.last_coverage_ratio`` after each call.

        Parameters
        ----------
        data : dict of str → pd.DataFrame
        as_of_date : pd.Timestamp

        Returns
        -------
        pd.Series
            Cross-sectionally z-scored factor scores, or all-NaN Series if
            coverage is below the minimum threshold.
        """
        raw = self.compute(data, as_of_date)
        raw = raw.reindex(self._universe)

        n_valid = int(raw.notna().sum())
        n_total = len(self._universe)
        coverage = n_valid / n_total if n_total > 0 else 0.0
        self.last_coverage_ratio = coverage
        self.last_coverage_ok = coverage >= self._min_coverage

        if not self.last_coverage_ok:
            import warnings
            warnings.warn(
                f"{self.__class__.__name__}: coverage {coverage:.1%} is below "
                f"minimum {self._min_coverage:.1%} ({n_valid}/{n_total} tickers). "
                "Publishing suppressed — returning all-NaN.",
                UserWarning,
                stacklevel=2,
            )
            return pd.Series(float("nan"), index=self._universe)

        return self.zscore_cross_section(raw)

    def zscore_cross_section(self, raw: pd.Series) -> pd.Series:
        """Apply cross-sectional z-scoring with winsorisation.

        Parameters
        ----------
        raw : pd.Series
            Raw factor values (un-normalised).

        Returns
        -------
        pd.Series
            Winsorised and z-scored values. NaN inputs remain NaN.
        """
        n_valid = raw.notna().sum()
        if n_valid < 5:
            return pd.Series(float("nan"), index=raw.index)

        return cross_sectional_zscore(
            raw,
            winsor_threshold=self._winsor_threshold,
            min_observations=max(5, int(len(self._universe) * self._min_coverage)),
        )
