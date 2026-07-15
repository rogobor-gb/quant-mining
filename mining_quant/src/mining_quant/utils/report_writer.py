"""
Claude Cowork-compatible report writer.

Every scheduled job writes a triplet of artefacts to a run directory:

    reports/{freq}/{YYYY-MM-DD}/
      ├── summary.md         ← primary LLM-readable review artefact
      ├── tables/*.csv       ← structured tabular sections
      └── payload.json       ← machine-readable snapshot

Spec reference: mining_quantamental_system.md §8 and Appendix C.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class ReportBundle:
    """In-memory accumulator for a single job run's outputs.

    Parameters
    ----------
    frequency : {"daily", "weekly", "monthly", "quarterly", "adhoc"}
    as_of_date : datetime.date
        Logical report date (not the clock time of execution).
    reports_root : pathlib.Path
        Root directory where all reports live (typically ``project/reports``).
    run_id : str
        Unique ID for this run; defaults to a UUID4 hex.

    Notes
    -----
    The bundle is a pure data container. Call ``.write()`` at the end
    of the job to flush ``summary.md``, ``payload.json``, and every
    accumulated table CSV to disk.
    """

    frequency: str
    as_of_date: datetime
    reports_root: Path
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    started_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    # Sections of the report.
    regime: dict[str, Any] = field(default_factory=dict)
    coverage: dict[str, float] = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    alerts: list[dict[str, Any]] = field(default_factory=list)
    staleness: dict[str, dict[str, Any]] = field(default_factory=dict)
    trades: pd.DataFrame | None = None
    notes: list[str] = field(default_factory=list)
    extra_sections: dict[str, str] = field(default_factory=dict)

    # ---------------------------------------------------------------- section API

    def set_regime(
        self,
        phase: str,
        level_bucket: str,
        trend_bucket: str,
        level_z: float,
        trend_value: float,
        alpha: float,
        beta: float,
        gamma: float,
    ) -> None:
        """Record the current cycle regime (spec §4)."""
        self.regime = {
            "phase": phase,
            "level_bucket": level_bucket,
            "trend_bucket": trend_bucket,
            "level_z": float(level_z),
            "trend_value": float(trend_value),
            "alpha": float(alpha),
            "beta": float(beta),
            "gamma": float(gamma),
        }

    def set_coverage(self, quality: float, value: float, momentum: float) -> None:
        """Record factor coverage percentages (0-1) (spec §5.4 gate)."""
        self.coverage = {
            "quality": float(quality),
            "value": float(value),
            "momentum": float(momentum),
        }

    def add_table(self, name: str, df: pd.DataFrame) -> None:
        """Attach a DataFrame to be written as ``tables/{name}.csv``."""
        self.tables[name] = df.copy()

    def add_alert(
        self,
        type_: str,
        detail: dict[str, Any] | None = None,
        *,
        ticker: str | None = None,
    ) -> None:
        """Append an alert row (e.g. large_move, revision_jump, staleness)."""
        self.alerts.append({
            "type": type_,
            "ticker": ticker,
            "detail": detail or {},
        })

    def add_staleness(
        self, artefact: str, age_days: int, gate_days: int
    ) -> None:
        """Record a staleness check result (spec §9.4)."""
        status = "OK" if age_days <= gate_days else "STALE"
        self.staleness[artefact] = {
            "age_days": int(age_days),
            "gate_days": int(gate_days),
            "status": status,
        }
        if status == "STALE":
            self.add_alert(
                type_="stale_data",
                detail={"artefact": artefact, "age_days": age_days,
                        "gate_days": gate_days},
            )

    def set_trades(self, df: pd.DataFrame) -> None:
        """Attach the proposed trade list (weekly/monthly)."""
        self.trades = df.copy()

    def add_note(self, text: str) -> None:
        """Append a free-text note to the Notes section."""
        self.notes.append(text)

    def add_section(self, heading: str, markdown_body: str) -> None:
        """Attach an extra markdown section appended at the end of summary.md."""
        self.extra_sections[heading] = markdown_body

    # ----------------------------------------------------------------------- I/O

    @property
    def run_dir(self) -> Path:
        """Resolve the run directory: ``reports_root / frequency / YYYY-MM-DD``."""
        date_str = self.as_of_date.strftime("%Y-%m-%d")
        return self.reports_root / self.frequency / date_str

    def write(self) -> Path:
        """Flush all accumulated artefacts to disk.

        Returns
        -------
        pathlib.Path
            The run directory path.
        """
        run_dir = self.run_dir
        tables_dir = run_dir / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)

        for name, df in self.tables.items():
            df.to_csv(tables_dir / f"{name}.csv", index=True)

        if self.trades is not None:
            self.trades.to_csv(tables_dir / "trades.csv", index=False)

        if self.alerts:
            pd.DataFrame(self.alerts).to_csv(
                tables_dir / "alerts.csv", index=False
            )

        payload_path = run_dir / "payload.json"
        summary_path = run_dir / "summary.md"

        payload_path.write_text(
            json.dumps(self._payload_dict(), indent=2, default=str),
            encoding="utf-8",
        )
        summary_path.write_text(self._render_markdown(), encoding="utf-8")
        return run_dir

    # ------------------------------------------------------------------ private

    def _payload_dict(self) -> dict[str, Any]:
        """Build the ``payload.json`` content (spec Appendix C.2)."""
        return {
            "run_id": self.run_id,
            "frequency": self.frequency,
            "as_of_date": self.as_of_date.strftime("%Y-%m-%d"),
            "started_at_utc": self.started_at.isoformat(),
            "duration_seconds": (
                datetime.now(timezone.utc) - self.started_at
            ).total_seconds(),
            "regime": self.regime,
            "coverage": self.coverage,
            "alerts": self.alerts,
            "staleness": self.staleness,
            "top_composite": _df_to_records(self.tables.get("top_composite")),
            "bottom_composite": _df_to_records(self.tables.get("bottom_composite")),
            "trades": _df_to_records(self.trades),
        }

    def _render_markdown(self) -> str:
        """Assemble summary.md from the accumulated sections."""
        parts: list[str] = []
        parts.append(
            f"# Mining Quant — {self.frequency.capitalize()} Report"
        )
        parts.append(
            f"**Date**: {self.as_of_date.strftime('%Y-%m-%d')}  "
            f"**Run ID**: `{self.run_id}`  "
            f"**Started**: {self.started_at.isoformat()}"
        )
        parts.append("")

        parts.append("## Regime")
        if self.regime:
            r = self.regime
            parts.append(
                f"- **Phase**: `{r['phase']}` "
                f"(level: {r['level_bucket']}, trend: {r['trend_bucket']})"
            )
            parts.append(
                f"- Level z: {r['level_z']:+.3f}   "
                f"Trend (6m EMA): {r['trend_value']:+.4f}"
            )
            parts.append(
                f"- Factor weights — α (Q): {r['alpha']:.2f}   "
                f"β (V): {r['beta']:.2f}   γ (M): {r['gamma']:.2f}"
            )
        else:
            parts.append("_(regime not set)_")
        parts.append("")

        parts.append("## Factor Coverage")
        if self.coverage:
            parts.append("| Factor | % Covered | Status |")
            parts.append("|---|---|---|")
            for f, pct in self.coverage.items():
                status = "OK" if pct >= 0.70 else "WARN" if pct >= 0.50 else "SUPPRESSED"
                parts.append(f"| {f.capitalize()} | {pct*100:.0f}% | {status} |")
        else:
            parts.append("_(coverage not reported)_")
        parts.append("")

        top = self.tables.get("top_composite")
        if top is not None and not top.empty:
            parts.append("## Top 10 Composite")
            parts.append(_df_to_markdown(top.head(10)))
            parts.append("")

        bot = self.tables.get("bottom_composite")
        if bot is not None and not bot.empty:
            parts.append("## Bottom 10 Composite")
            parts.append(_df_to_markdown(bot.head(10)))
            parts.append("")

        parts.append("## Alerts")
        if self.alerts:
            for a in self.alerts:
                detail = ", ".join(f"{k}={v}" for k, v in a["detail"].items())
                tk = f" [{a['ticker']}]" if a.get("ticker") else ""
                parts.append(f"- **{a['type']}**{tk} {detail}")
        else:
            parts.append("_(no alerts)_")
        parts.append("")

        parts.append("## Data Freshness")
        if self.staleness:
            parts.append("| Artefact | Age (days) | Gate | Status |")
            parts.append("|---|---|---|---|")
            for name, s in self.staleness.items():
                parts.append(
                    f"| {name} | {s['age_days']} | {s['gate_days']} | {s['status']} |"
                )
        else:
            parts.append("_(no staleness data)_")
        parts.append("")

        if self.trades is not None and not self.trades.empty:
            parts.append("## Proposed Trades")
            parts.append(_df_to_markdown(self.trades))
            parts.append("")

        for heading, body in self.extra_sections.items():
            parts.append(f"## {heading}")
            parts.append(body)
            parts.append("")

        if self.notes:
            parts.append("## Notes")
            for n in self.notes:
                parts.append(f"- {n}")
            parts.append("")

        return "\n".join(parts)


# ============================================================= helpers


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavoured markdown table.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    str
    """
    if df is None or df.empty:
        return "_(empty)_"
    try:
        return df.to_markdown(index=False, floatfmt=".3f")
    except Exception:
        # Fallback without the ``tabulate`` dependency.
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |",
                 "|" + "|".join(["---"] * len(cols)) + "|"]
        for _, row in df.iterrows():
            lines.append(
                "| " + " | ".join(
                    f"{v:.3f}" if isinstance(v, (int, float)) else str(v)
                    for v in row
                ) + " |"
            )
        return "\n".join(lines)


def _df_to_records(df: pd.DataFrame | None) -> list[dict[str, Any]]:
    """Convert DataFrame to JSON-safe list of dicts; returns [] for None/empty."""
    if df is None or df.empty:
        return []
    return df.reset_index().to_dict(orient="records")
