"""
Shared helpers for scheduled jobs.

Responsibilities:

* Resolve paths (project root, reports root, data directories).
* Load the universe and settings.
* Business-day / weekend gating.
* Staleness checks for key processed artefacts.
* A thin runner that wraps job logic in try/except + audit log +
  report-bundle flush.

No business logic lives here — only plumbing.
"""

from __future__ import annotations

import sys
import traceback
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable

import yaml

import pandas as pd

from mining_quant.config.settings import Settings, get_settings
from mining_quant.utils.parquet_store import ParquetStore
from mining_quant.utils.report_writer import ReportBundle


# Artefact staleness gates (spec §9.4). Keys are logical ParquetStore keys.
# Max age in business days.
STALENESS_GATES_BIZ_DAYS: dict[str, int] = {
    "prices": 2,
    "macro": 3,
    "commodity_prices": 3,
    "regime": 3,
    "etf_holdings": 45,
    "fundamentals": 120,
    "mid_cycle_prices": 120,
}


def load_universe(settings: Settings) -> list[dict]:
    """Load universe.yaml and return the list of constituent records.

    Parameters
    ----------
    settings : Settings

    Returns
    -------
    list[dict]
        Each dict: ``{ticker, name, exchange, primary_commodity,
        secondary_commodities, etf_memberships, domicile, type?}``.
    """
    with open(settings.universe_file, encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    return list(doc.get("universe", []))


def is_business_day(d: date | None = None) -> bool:
    """Return True if ``d`` is Mon-Fri. (Public holidays are ignored.)

    Parameters
    ----------
    d : datetime.date or None
        Defaults to today.

    Returns
    -------
    bool
    """
    d = d or date.today()
    return d.weekday() < 5


def is_first_business_day_of_month(d: date | None = None) -> bool:
    """Return True if ``d`` is the first business day of its month."""
    d = d or date.today()
    if not is_business_day(d):
        return False
    # Walk back from d within the same month; if no business day found, d is first.
    prev = d.replace(day=1)
    while prev < d:
        if is_business_day(prev):
            return False
        prev = prev.fromordinal(prev.toordinal() + 1)
    return True


def check_staleness(
    bundle: ReportBundle,
    data_processed_dir: Path,
    store: ParquetStore | None = None,
    gates: dict[str, int] = STALENESS_GATES_BIZ_DAYS,
) -> None:
    """Populate the bundle's staleness section for each expected artefact.

    Uses ``ParquetStore.last_modified`` to resolve the latest versioned file
    for each logical key, so the flat-filename path mis-match is avoided.

    Parameters
    ----------
    bundle : ReportBundle
    data_processed_dir : pathlib.Path
    store : ParquetStore or None
        If None, a temporary ``ParquetStore`` is constructed from
        ``data_processed_dir``.
    gates : dict
        Logical ParquetStore key → max age in business days.
    """
    _store = store or ParquetStore(data_processed_dir)
    today = date.today()
    for key, gate_days in gates.items():
        last_mod = _store.last_modified(key)
        if last_mod is None:
            bundle.add_alert(
                type_="missing_artefact",
                detail={
                    "artefact": key,
                    "path": str(data_processed_dir / key),
                },
            )
            bundle.add_staleness(key, age_days=10**6, gate_days=gate_days)
            continue
        age_days = _business_days_between(last_mod.date(), today)
        bundle.add_staleness(key, age_days=age_days, gate_days=gate_days)


def _business_days_between(start: date, end: date) -> int:
    """Count business days (Mon-Fri) strictly between ``start`` and ``end``."""
    if end <= start:
        return 0
    return int(pd.bdate_range(start=start, end=end).size) - 1


def _latest_weights(
    store: ParquetStore,
    universe: list[str],
) -> pd.Series:
    """Return the most recent target weights as a ticker-indexed Series.

    Falls back to equal weights when the store has no ``portfolio_weights``
    snapshot or the snapshot lacks the expected ``weight`` column.

    Parameters
    ----------
    store : ParquetStore
    universe : list of str
        Ticker symbols used to construct the equal-weight fallback.

    Returns
    -------
    pd.Series
        Ticker-indexed weight Series.
    """
    try:
        df = store.read("portfolio_weights")
    except Exception:
        return pd.Series(1.0 / len(universe), index=universe)
    if "weight" not in df.columns:
        return pd.Series(1.0 / len(universe), index=universe)
    if "as_of" in df.columns and df["as_of"].nunique() > 1:
        latest = df["as_of"].max()
        df = df[df["as_of"] == latest]
    s = df["weight"].copy()
    if df.index.name == "ticker":
        s.index = df.index
    elif "ticker" in df.columns:
        s.index = df["ticker"].values
    return s


def _send_email(frequency: str, report_dir: Path) -> None:
    """Send the summary.md for this run as an email (best-effort, never raises)."""
    summary_path = report_dir / "summary.md"
    if not summary_path.exists():
        return
    try:
        from mining_quant.utils.emailer import send_report
        summary_md = summary_path.read_text(encoding="utf-8")
        send_report(frequency=frequency, summary_md=summary_md, report_dir=report_dir)
        print(f"[{frequency}] Email sent.")
    except Exception as exc:
        print(f"[{frequency}] Email skipped: {exc}")


def make_bundle(
    frequency: str, settings: Settings | None = None
) -> ReportBundle:
    """Create a ReportBundle rooted at ``<project>/reports``.

    Parameters
    ----------
    frequency : {"daily", "weekly", "monthly", "quarterly"}
    settings : Settings or None

    Returns
    -------
    ReportBundle
    """
    s = settings or get_settings()
    reports_root = s.data_processed_dir.parent.parent / "reports"
    return ReportBundle(
        frequency=frequency,
        as_of_date=datetime.now(timezone.utc),
        reports_root=reports_root,
    )


def run_job(
    frequency: str, logic: Callable[[ReportBundle, Settings], None]
) -> int:
    """Wrap job logic in error handling and bundle flushing.

    Parameters
    ----------
    frequency : str
        Used for the report directory and the bundle frequency tag.
    logic : callable
        Takes ``(bundle, settings)`` and mutates the bundle in place.

    Returns
    -------
    int
        Unix-style exit code (0 success, 1 failure).
    """
    settings = get_settings()
    bundle = make_bundle(frequency, settings)

    if frequency == "daily" and not is_business_day():
        bundle.add_note("Non-business day — daily job exits early.")
        bundle.write()
        return 0

    try:
        logic(bundle, settings)
        report_path = bundle.write()
        n_notes  = len(bundle.notes)
        n_alerts = len(bundle.alerts)
        n_tables = len(bundle.tables)
        print(
            f"[{frequency}] OK — {n_notes} notes, {n_alerts} alerts, "
            f"{n_tables} tables. Report: {report_path}"
        )
        _send_email(frequency, report_path)
        return 0
    except Exception as exc:  # pragma: no cover - last resort safety
        bundle.add_alert(
            type_="job_failure",
            detail={"error": str(exc), "traceback": traceback.format_exc()},
        )
        bundle.add_note(
            "Job raised an unhandled exception — see payload.json `alerts`."
        )
        try:
            bundle.write()
        except Exception:
            pass
        print(f"[{frequency}] FAILED: {exc}", file=sys.stderr)
        return 1
