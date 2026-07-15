"""
Phase 3 soft-signal analyser.

Takes raw news items from ``data/raw/news/`` and uses Claude to produce:

1. **Relevance filter** (Haiku) — discard noise, tag each item with
   sentiment (+1 / 0 / −1) and relevance category.
2. **Signal extraction** (Haiku) — per-company and per-commodity signals
   with a severity label (ALERT / WATCH / INFO).
3. **Weekly narrative** (Sonnet) — synthesise into a structured markdown
   report with five sections:
   - Regime Corroboration
   - Company Alerts
   - Commodity Signals
   - Geopolitical Risk
   - Market Sentiment Shift

Output: ``reports/weekly/{YYYY-MM-DD}/soft_signals.md``

Model selection
---------------
* Haiku 4.5 for bulk filtering/tagging (low cost, fast).
* Sonnet 4.6 for synthesis narrative (better coherence, still fast).

Spec reference: Phase 3, ``docs/strategy_manual.md`` §12.
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_HAIKU_MODEL  = "claude-haiku-4-5-20251001"
_SONNET_MODEL = "claude-sonnet-4-6"

_FILTER_SYSTEM = """You are a mining equity analyst assistant.
Given a list of news headlines and snippets, return a JSON array where each element is:
{
  "index": <int>,
  "relevant": <true|false>,
  "sentiment": <1|-1|0>,
  "category": <"company_result"|"commodity_price"|"regulatory"|"macro"|"geopolitical"|"sector_trend"|"noise">,
  "ticker": <string|null>,
  "severity": <"ALERT"|"WATCH"|"INFO"|null>
}
Rules:
- relevant=false and category="noise" for earnings gossip, unrelated sectors, typos
- sentiment: 1=positive for miners, -1=negative, 0=neutral/ambiguous
- severity ALERT: production cut, major accident, sanctions, demand shock
- severity WATCH: guidance revision, regulatory risk, supply concern
- severity INFO: routine quarterly update, minor commentary
- ticker: fill if headline clearly names a company in the universe; else null
Return ONLY the JSON array."""

_NARRATIVE_SYSTEM = """You are a senior mining equity analyst writing a concise weekly soft-information brief.
Synthesise the supplied structured signals into a report with exactly these five sections:

## 1. Regime Corroboration
Does the news flow support or contradict the current commodity cycle phase?
Cite 2-3 specific headlines as evidence. One paragraph.

## 2. Company Alerts
Table of companies with ALERT or WATCH signals. Columns: Ticker | Signal | Sentiment | Headline.
If none, write "No company-level alerts this week."

## 3. Commodity Signals
Bullet points per commodity (copper, gold, iron ore, nickel, lithium, silver, PGMs).
Each bullet: sentiment emoji (🟢/🔴/⬜) + one sentence summary + source count.

## 4. Geopolitical Risk
Key geopolitical or regulatory events affecting supply chains or pricing. One paragraph or "None notable."

## 5. Market Sentiment Shift
Is there a detectable shift in market narrative vs. last week? One paragraph.

Tone: factual, brief, analyst-grade. Cite headline counts, not speculative language.
Return ONLY the markdown report."""


class SoftSignalAnalyzer:
    """Analyse raw news items and produce structured soft-signal reports.

    Parameters
    ----------
    api_key : str
        Anthropic API key.
    reports_dir : Path
        Root reports directory; output written to
        ``reports_dir/weekly/{date}/soft_signals.md``.
    raw_dir : Path
        ``data/raw/`` directory containing ``news/`` subdirectory.
    tickers : list[str]
        Universe tickers.
    company_names : dict[str, str]
        Mapping ticker → full company name.
    """

    def __init__(
        self,
        api_key: str,
        reports_dir: Path,
        raw_dir: Path,
        tickers: list[str],
        company_names: dict[str, str] | None = None,
    ) -> None:
        self._api_key     = api_key
        self._reports_dir = Path(reports_dir)
        self._news_dir    = Path(raw_dir) / "news"
        self._tickers     = tickers
        self._names       = company_names or {}
        self._client: Any = None

    # ================================================================= public

    def run(self, as_of: datetime | None = None) -> str:
        """Load this week's news and produce the soft-signal report.

        Parameters
        ----------
        as_of : datetime or None
            Reference date (defaults to now UTC).

        Returns
        -------
        str
            Markdown report text.
        """
        as_of = as_of or datetime.now(tz=timezone.utc)
        items = self._load_recent_news(days=7)

        if not items:
            report = self._empty_report(as_of)
            self._save(report, as_of)
            return report

        tagged   = self._filter_and_tag(items)
        signals  = [t for t in tagged if t.get("relevant") and t.get("severity")]
        report   = self._generate_narrative(tagged, signals, items, as_of)
        self._save(report, as_of)
        print(
            f"[soft_signal_analyzer] Report generated: {len(items)} items → "
            f"{len(signals)} signals. Saved to reports/weekly/{as_of.date()}/"
        )
        return report

    # ================================================================ private

    def _load_recent_news(self, days: int = 7) -> list[dict]:
        """Load JSON files from the last ``days`` days."""
        if not self._news_dir.exists():
            return []
        items: list[dict] = []
        cutoff = datetime.now(tz=timezone.utc).timestamp() - days * 86400
        for path in sorted(self._news_dir.glob("*_news.json")):
            try:
                mtime = path.stat().st_mtime
                if mtime < cutoff:
                    continue
                batch = json.loads(path.read_text(encoding="utf-8"))
                items.extend(batch)
            except Exception:
                pass
        return items

    def _filter_and_tag(self, items: list[dict]) -> list[dict]:
        """Send items to Haiku for relevance + sentiment tagging."""
        client = self._get_client()
        tagged: list[dict] = []

        # Process in chunks of 50 to stay within context limits.
        chunk_size = 50
        for start in range(0, len(items), chunk_size):
            chunk = items[start:start + chunk_size]
            payload = [
                {"index": i, "headline": it.get("headline", ""),
                 "snippet": it.get("snippet", "") or ""}
                for i, it in enumerate(chunk)
            ]
            prompt = f"News items:\n{json.dumps(payload, ensure_ascii=False)}"
            try:
                resp = client.messages.create(
                    model=_HAIKU_MODEL,
                    max_tokens=4096,
                    system=_FILTER_SYSTEM,
                    messages=[{"role": "user", "content": prompt}],
                )
                raw = resp.content[0].text.strip()
                # Strip markdown fences if present.
                if raw.startswith("```"):
                    import re
                    raw = re.sub(r"^```[a-z]*\n?", "", raw)
                    raw = re.sub(r"\n?```$", "", raw)
                result = json.loads(raw)
                # Merge with original item data.
                for tag in result:
                    idx = tag.get("index", 0)
                    if 0 <= idx < len(chunk):
                        merged = {**chunk[idx], **tag}
                        tagged.append(merged)
            except Exception as exc:
                warnings.warn(
                    f"[soft_signal_analyzer] Haiku filter failed: {exc}",
                    UserWarning, stacklevel=2,
                )
                # Fall through: mark all as INFO/neutral.
                for it in chunk:
                    tagged.append({**it, "relevant": True, "sentiment": 0,
                                   "category": "sector_trend", "severity": "INFO"})
        return tagged

    def _generate_narrative(
        self,
        tagged: list[dict],
        signals: list[dict],
        raw_items: list[dict],
        as_of: datetime,
    ) -> str:
        """Use Sonnet to write the five-section narrative."""
        client = self._get_client()

        # Build compact signal summary for the prompt.
        alert_rows = [
            {"ticker": t.get("ticker"), "severity": t.get("severity"),
             "sentiment": t.get("sentiment"), "headline": t.get("headline", "")[:120],
             "category": t.get("category")}
            for t in tagged
            if t.get("severity") in ("ALERT", "WATCH")
        ]

        commodity_counts: dict[str, dict[str, int]] = {}
        commodity_kw = {
            "copper": ["copper", "cu ", "fcx", "scco", "ivn", "ero"],
            "gold":   ["gold", "nem", "barrick", "agnico", "kinross", "anglogold"],
            "iron ore": ["iron ore", "bhp", "rio", "fmg", "vale", "fortescue"],
            "nickel": ["nickel", "nic.ax", "vale nickel"],
            "lithium": ["lithium", "alb", "sqm", "pls.ax", "min.ax"],
            "silver": ["silver", "paas", "first majestic", "ag "],
            "pgms":   ["platinum", "palladium", "pgm", "sbsw", "sibanye"],
        }
        for commodity, kws in commodity_kw.items():
            pos = neg = neu = 0
            for t in tagged:
                text = (t.get("headline", "") + " " + (t.get("snippet", "") or "")).lower()
                if not any(kw in text for kw in kws):
                    continue
                s = t.get("sentiment", 0)
                if s == 1:  pos += 1
                elif s == -1: neg += 1
                else: neu += 1
            commodity_counts[commodity] = {"positive": pos, "negative": neg, "neutral": neu}

        context = {
            "as_of":            as_of.isoformat(),
            "total_items":      len(raw_items),
            "relevant_items":   len([t for t in tagged if t.get("relevant")]),
            "alert_signals":    alert_rows[:40],
            "commodity_counts": commodity_counts,
            "geopolitical_items": [
                t.get("headline", "")[:120]
                for t in tagged
                if t.get("category") == "geopolitical"
            ][:10],
        }

        prompt = (
            f"Date: {as_of.strftime('%Y-%m-%d')}\n"
            f"Analysis context:\n{json.dumps(context, indent=2)}\n\n"
            "Write the five-section soft-information brief."
        )

        try:
            resp = client.messages.create(
                model=_SONNET_MODEL,
                max_tokens=2048,
                system=_NARRATIVE_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.content[0].text.strip()
        except Exception as exc:
            warnings.warn(
                f"[soft_signal_analyzer] Sonnet narrative failed: {exc}",
                UserWarning, stacklevel=2,
            )
            return self._empty_report(as_of, note=str(exc))

    def _empty_report(self, as_of: datetime, note: str = "") -> str:
        d = as_of.strftime("%Y-%m-%d")
        return (
            f"# Soft-Signal Brief — {d}\n\n"
            "_No news items collected this week, or LLM analysis unavailable._\n"
            + (f"\n**Error:** {note}" if note else "")
        )

    def _save(self, report: str, as_of: datetime) -> Path:
        date_str = as_of.strftime("%Y-%m-%d")
        out_dir  = self._reports_dir / "weekly" / date_str
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "soft_signals.md"
        out_path.write_text(report, encoding="utf-8")
        return out_path

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import anthropic
            except ImportError:
                raise ImportError(
                    "anthropic not installed: pip install anthropic"
                )
            self._client = anthropic.Anthropic(api_key=self._api_key)
        return self._client
