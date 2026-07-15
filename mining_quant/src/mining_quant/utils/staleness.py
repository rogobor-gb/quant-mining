"""
Staleness gate — enforces max-age rules on processed data artefacts.

Each artefact written by the ingestion pipeline has a maximum age after
which downstream jobs must refuse to publish results and must instead
emit a STALE warning in the report bundle.

Spec reference: mining_quantamental_system.md §9.4.

Usage (in a scheduled job)::

    checker = StalenessChecker(settings.data_processed_dir)
    report = checker.check_all()
    for result in report:
        bundle.add_staleness(result.artefact, result.age_biz_days,
                             result.gate_biz_days)
    if checker.has_blocking_stale(report):
        bundle.add_note("Rebalance suppressed: stale data detected.")
        return  # skip rebalance
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import pandas as pd


Status = Literal["OK", "WARN", "STALE", "MISSING"]

# Max ages in *business days* (Mon-Fri only, no holiday calendar).
# Key = canonical filename in data/processed/.
DEFAULT_GATES: dict[str, int] = {
    "prices.parquet":            2,
    "macro.parquet":             3,
    "commodity_prices.parquet":  3,
    "futures_curves.parquet":    3,
    "regime.parquet":            3,
    "momentum.parquet":          3,
    "composite.parquet":         3,
    "value.parquet":             5,
    "active_score.parquet":      5,
    "revisions.parquet":         5,
    "quality.parquet":          60,
    "fundamentals.parquet":     60,
    "fmp_fundamentals.parquet": 60,
    "etf_holdings.parquet":     45,
    "nav.parquet":              60,
    "mid_cycle_prices.parquet": 60,
    "lme_inventories.parquet":   7,
}

# Artefacts whose staleness *blocks* a portfolio rebalance.
# Others are warnings only.
BLOCKING_ARTEFACTS: frozenset[str] = frozenset({
    "prices.parquet",
    "macro.parquet",
    "composite.parquet",
    "etf_holdings.parquet",
})


@dataclass(frozen=True)
class StalenessResult:
    """Staleness check result for a single artefact.

    Parameters
    ----------
    artefact : str
        Filename (e.g. ``"prices.parquet"``).
    status : str
        ``OK``, ``WARN``, ``STALE``, or ``MISSING``.
    age_biz_days : int
        Age in business days (very large for MISSING artefacts).
    gate_biz_days : int
        Configured max age.
    path : Path or None
        Resolved path on disk.
    """

    artefact: str
    status: Status
    age_biz_days: int
    gate_biz_days: int
    path: Path | None

    @property
    def is_ok(self) -> bool:
        return self.status == "OK"

    @property
    def blocks_rebalance(self) -> bool:
        return (
            self.artefact in BLOCKING_ARTEFACTS
            and self.status in ("STALE", "MISSING")
        )


class StalenessChecker:
    """Check the age of all processed artefacts against configured gates.

    Parameters
    ----------
    processed_dir : Path
        ``data/processed`` directory.
    gates : dict or None
        Filename → max-age (biz days). Defaults to ``DEFAULT_GATES``.
    warn_fraction : float
        If age / gate > warn_fraction, status is WARN (not yet STALE).
        Default 0.75 — warns at 75 % of the gate.

    Notes
    -----
    The checker resolves the *latest* Parquet file under
    ``{processed_dir}/{key}/{key}_*.parquet`` because ParquetStore writes
    versioned files. The mtime of that file is used as the age anchor.
    """

    def __init__(
        self,
        processed_dir: Path,
        gates: dict[str, int] | None = None,
        warn_fraction: float = 0.75,
    ) -> None:
        self._dir = Path(processed_dir)
        self._gates = gates or DEFAULT_GATES
        self._warn_frac = warn_fraction

    def check_all(
        self, as_of: date | None = None
    ) -> list[StalenessResult]:
        """Check every artefact in the gate table.

        Parameters
        ----------
        as_of : datetime.date or None
            Reference date for age computation. Defaults to today.

        Returns
        -------
        list of StalenessResult
            One entry per configured artefact, sorted by status severity.
        """
        today = as_of or date.today()
        results = [
            self._check_one(artefact, gate, today)
            for artefact, gate in self._gates.items()
        ]
        # Sort: MISSING first, then STALE, WARN, OK.
        _order = {"MISSING": 0, "STALE": 1, "WARN": 2, "OK": 3}
        return sorted(results, key=lambda r: _order[r.status])

    def check(self, artefact: str, as_of: date | None = None) -> StalenessResult:
        """Check a single artefact.

        Parameters
        ----------
        artefact : str
        as_of : datetime.date or None

        Returns
        -------
        StalenessResult
        """
        gate = self._gates.get(artefact, 7)
        return self._check_one(artefact, gate, as_of or date.today())

    @staticmethod
    def has_blocking_stale(results: list[StalenessResult]) -> bool:
        """Return True if any result would block a portfolio rebalance.

        Parameters
        ----------
        results : list of StalenessResult

        Returns
        -------
        bool
        """
        return any(r.blocks_rebalance for r in results)

    def summary_table(
        self, results: list[StalenessResult]
    ) -> pd.DataFrame:
        """Convert results to a tidy DataFrame for report emission.

        Parameters
        ----------
        results : list of StalenessResult

        Returns
        -------
        pd.DataFrame
            Columns: artefact, status, age_biz_days, gate_biz_days,
            blocks_rebalance.
        """
        return pd.DataFrame(
            [
                {
                    "artefact": r.artefact,
                    "status": r.status,
                    "age_biz_days": r.age_biz_days,
                    "gate_biz_days": r.gate_biz_days,
                    "blocks_rebalance": r.blocks_rebalance,
                }
                for r in results
            ]
        )

    # ---------------------------------------------------------------- private

    def _check_one(
        self, artefact: str, gate: int, today: date
    ) -> StalenessResult:
        key = artefact.replace(".parquet", "")
        path = self._resolve_path(key)

        if path is None:
            return StalenessResult(
                artefact=artefact,
                status="MISSING",
                age_biz_days=10**6,
                gate_biz_days=gate,
                path=None,
            )

        from datetime import datetime as _dt
        mtime = _dt.fromtimestamp(path.stat().st_mtime).date()
        age = _biz_days_between(mtime, today)

        if age > gate:
            status: Status = "STALE"
        elif age > gate * self._warn_frac:
            status = "WARN"
        else:
            status = "OK"

        return StalenessResult(
            artefact=artefact,
            status=status,
            age_biz_days=age,
            gate_biz_days=gate,
            path=path,
        )

    def _resolve_path(self, key: str) -> Path | None:
        """Find the newest Parquet file for a given key.

        ParquetStore writes versioned files under ``{processed_dir}/{key}/``.
        We also check for a flat ``{processed_dir}/{key}.parquet`` fallback.
        """
        # Versioned layout: processed_dir / key / key_YYYYMMDD_HHMMSS.parquet
        versioned_dir = self._dir / key
        if versioned_dir.is_dir():
            candidates = sorted(versioned_dir.glob(f"{key}_*.parquet"))
            if candidates:
                return candidates[-1]

        # Flat layout fallback.
        flat = self._dir / f"{key}.parquet"
        if flat.exists():
            return flat

        return None


def _biz_days_between(start: date, end: date) -> int:
    """Count business days (Mon-Fri) between ``start`` and ``end``."""
    if end <= start:
        return 0
    return int(pd.bdate_range(start=start, end=end).size) - 1
