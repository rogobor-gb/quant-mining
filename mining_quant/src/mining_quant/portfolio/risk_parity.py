"""
Risk Parity (Equal Risk Contribution) optimiser (Layer 5).

Implements the iterative ERC algorithm from Maillard, Roncalli &
Teïletche (2010): "The Properties of Equally Weighted Risk Contribution
Portfolios."

The ERC condition requires that each position contributes equally to
total portfolio volatility::

    w_i × (Σw)_i / σ_p = 1 / N    for all i

where (Σw)_i is the i-th element of the covariance-weighted weight
vector and σ_p is portfolio volatility.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


class RiskParityOptimiser:
    """Equal Risk Contribution portfolio optimiser.

    Parameters
    ----------
    cov_estimator : str
        Covariance estimator. One of ``'sample'``, ``'ledoit_wolf'``.
        Default ``'ledoit_wolf'`` (recommended for moderate N, short history).
    ewma_halflife : int
        Half-life in days for EWMA returns weighting. Only used when
        ``cov_estimator`` is ``'ewma'`` (not yet implemented; reserved).
    max_iterations : int
        Maximum iterations for the ERC convergence loop. Default 1000.
    tolerance : float
        Convergence tolerance for the weight update step. Default 1e-8.

    Attributes
    ----------
    cov_matrix_ : np.ndarray
        Estimated covariance matrix (set after ``fit``).
    tickers_ : list of str
        Asset names in order (set after ``fit``).
    """

    def __init__(
        self,
        cov_estimator: str = "ledoit_wolf",
        ewma_halflife: int = 60,
        max_iterations: int = 1_000,
        tolerance: float = 1e-8,
    ) -> None:
        self._cov_estimator = cov_estimator
        self._ewma_halflife = ewma_halflife
        self._max_iterations = max_iterations
        self._tolerance = tolerance

        self.cov_matrix_: np.ndarray | None = None
        self.tickers_: list[str] = []

    def fit(
        self,
        returns: pd.DataFrame,
        window: int = 252,
        as_of_date: pd.Timestamp | None = None,
    ) -> "RiskParityOptimiser":
        """Estimate the covariance matrix from a returns window.

        Parameters
        ----------
        returns : pd.DataFrame
            Daily log returns. Rows = dates, columns = tickers.
            NaN values are forward-filled then dropped.
        window : int
            Number of most recent trading days to use. Default 252.
        as_of_date : pd.Timestamp or None
            If provided, only rows ≤ as_of_date are used.

        Returns
        -------
        RiskParityOptimiser
            Self (for method chaining).
        """
        if as_of_date is not None:
            returns = returns[returns.index <= as_of_date]

        returns = returns.tail(window).dropna(how="all").ffill().dropna()

        if returns.empty:
            raise ValueError("Returns DataFrame is empty after filtering.")

        self.tickers_ = list(returns.columns)
        X = returns.values.astype(float)

        if self._cov_estimator == "ledoit_wolf":
            lw = LedoitWolf()
            lw.fit(X)
            self.cov_matrix_ = lw.covariance_
        else:
            self.cov_matrix_ = np.cov(X.T)

        return self

    def optimise(
        self,
        target_risk_contributions: pd.Series | None = None,
    ) -> pd.Series:
        """Solve for ERC portfolio weights.

        Parameters
        ----------
        target_risk_contributions : pd.Series or None
            Desired risk contribution per asset. If None, equal
            contributions (1/N) are used.

        Returns
        -------
        pd.Series
            Portfolio weights indexed by ticker. Sum ≈ 1.0.

        Raises
        ------
        ValueError
            If ``fit`` has not been called first.
        """
        if self.cov_matrix_ is None:
            raise ValueError("Call fit() before optimise().")

        n = len(self.tickers_)
        sigma = self.cov_matrix_

        if target_risk_contributions is None:
            b = np.ones(n) / n
        else:
            b = target_risk_contributions.reindex(self.tickers_).values
            b = b / b.sum()

        # Initialise from inverse volatility.
        vol = np.sqrt(np.diag(sigma))
        vol = np.where(vol > 0, vol, 1e-8)
        w = 1.0 / vol
        w /= w.sum()

        # Iterative convergence (cyclical coordinate descent).
        for _ in range(self._max_iterations):
            w_old = w.copy()
            for i in range(n):
                # Partial derivative of portfolio variance w.r.t. w_i.
                sigma_w = sigma @ w
                # Solve for w_i such that w_i × (σ w)_i = b_i × σ_p²
                # Using the cyclical update: w_i → w_i × sqrt(b_i / RC_i)
                rc_i = w[i] * sigma_w[i]
                sigma_p2 = float(w @ sigma_w)
                if rc_i > 0 and sigma_p2 > 0:
                    w[i] *= np.sqrt(b[i] * sigma_p2 / rc_i)

            w /= w.sum()
            if np.max(np.abs(w - w_old)) < self._tolerance:
                break

        return pd.Series(w, index=self.tickers_)

    def compute_risk_contributions(self, weights: pd.Series) -> pd.Series:
        """Compute the actual risk contribution of each position.

        Parameters
        ----------
        weights : pd.Series
            Portfolio weights indexed by ticker.

        Returns
        -------
        pd.Series
            Fractional risk contribution of each asset (sums to 1.0).

        Notes
        -----
        Risk contribution of asset i::

            RC_i = w_i × (Σw)_i / σ_p
        """
        if self.cov_matrix_ is None:
            raise ValueError("Call fit() before compute_risk_contributions().")

        w = weights.reindex(self.tickers_).values
        sigma = self.cov_matrix_
        sigma_w = sigma @ w
        portfolio_vol = float(np.sqrt(w @ sigma_w))

        if portfolio_vol == 0:
            return pd.Series(1.0 / len(w), index=self.tickers_)

        rc = w * sigma_w / portfolio_vol
        rc /= rc.sum()
        return pd.Series(rc, index=self.tickers_)
