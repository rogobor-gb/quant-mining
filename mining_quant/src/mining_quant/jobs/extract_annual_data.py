"""
Phase 2 orchestration CLI: download, extract, review, and approve annual
report data for the full mining universe.

Usage::

    # Full pipeline for fiscal year 2024
    python -m mining_quant.jobs.extract_annual_data --all --year 2024

    # Step by step
    python -m mining_quant.jobs.extract_annual_data --download --year 2024
    python -m mining_quant.jobs.extract_annual_data --extract  --year 2024
    python -m mining_quant.jobs.extract_annual_data --review   --year 2024
    python -m mining_quant.jobs.extract_annual_data --approve  --year 2024

    # Restrict to specific tickers
    python -m mining_quant.jobs.extract_annual_data --extract --year 2024 --tickers FCX,NEM,GOLD

Steps
-----
``--download``
    Download annual report PDFs using PDFDownloader (3-tier: direct URL,
    IR scrape, SEC EDGAR).

``--extract``
    Run LLMExtractor over each downloaded PDF and stage JSON outputs to
    ``data/staging/aisc_extraction/``.

``--review``
    Print or save a human-readable markdown review sheet of staged
    extractions for spot-checking.

``--approve``
    Merge approved staged extractions into ``data/manual/aisc_reserves.csv``.
    Only tickers present in staging *and* passing basic validation are merged.
    Any existing row for the same (ticker, fiscal_year) is replaced.

Spec reference: Phase 2, ``docs/strategy_manual.md`` §11.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

# ── Project root discovery ────────────────────────────────────────────────────
# src/mining_quant/jobs/extract_annual_data.py → project root is 4 levels up
_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_STAGING_DIR  = _PROJECT_ROOT / "data" / "staging" / "aisc_extraction"
_MANUAL_CSV   = _PROJECT_ROOT / "data" / "manual" / "aisc_reserves.csv"
_IR_CONFIG    = _PROJECT_ROOT / "config" / "ir_urls.yaml"

_AISC_CSV_COLUMNS = [
    "ticker", "report_date", "publication_date",
    "aisc_reported", "aisc_coproduct", "aisc_currency",
    "production_unit", "production_volume",
    "reserve_life_yrs", "pp_reserves",
    "source_doc",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_ir_entries(tickers: list[str] | None) -> list[dict]:
    try:
        import yaml
    except ImportError:
        raise ImportError("pyyaml not installed: pip install pyyaml")
    with open(_IR_CONFIG, encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    entries: list[dict] = doc.get("ir_entries", [])
    if tickers:
        entries = [e for e in entries if e.get("ticker") in tickers]
    return entries


def _load_settings():
    try:
        from mining_quant.config.settings import get_settings
        return get_settings()
    except Exception:
        return None


# ── Step implementations ──────────────────────────────────────────────────────

def step_download(year: int, tickers: list[str] | None) -> dict[str, Path | None]:
    """Download PDFs via PDFDownloader."""
    from mining_quant.ingestion.pdf_downloader import PDFDownloader
    dl = PDFDownloader(project_root=_PROJECT_ROOT, ir_config_path=_IR_CONFIG)
    return dl.run(year=year, tickers=tickers, skip_existing=True)


def step_extract(
    year: int,
    tickers: list[str] | None,
    api_key: str,
) -> dict[str, dict | None]:
    """Run LLMExtractor over each available PDF."""
    from mining_quant.ingestion.llm_extractor import LLMExtractor
    import yaml

    with open(_IR_CONFIG, encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    entries: list[dict] = doc.get("ir_entries", [])
    if tickers:
        entries = [e for e in entries if e.get("ticker") in tickers]

    raw_dir = _PROJECT_ROOT / "data" / "raw" / "annual_reports"
    extractor = LLMExtractor(
        api_key=api_key,
        staging_dir=_STAGING_DIR,
    )

    results: dict[str, dict | None] = {}
    for entry in entries:
        ticker = entry.get("ticker", "UNKNOWN")
        pdf_path = raw_dir / f"{ticker.replace('/', '_')}_{year}.pdf"
        company_notes = entry.get("notes", "")
        result = extractor.extract(
            pdf_path=pdf_path,
            ticker=ticker,
            year=year,
            company_notes=company_notes,
        )
        results[ticker] = result

    ok      = sum(1 for v in results.values() if v is not None)
    missing = sum(1 for v in results.values() if v is None)
    print(f"\n[extract_annual_data] Extraction complete: {ok} succeeded, {missing} failed.")
    return results


def step_review(year: int, out_file: Path | None = None) -> str:
    """Generate and print the human review sheet."""
    from mining_quant.ingestion.llm_extractor import LLMExtractor

    extractor = LLMExtractor(api_key="", staging_dir=_STAGING_DIR)
    sheet = extractor.generate_review_sheet(year)

    if out_file:
        out_file.write_text(sheet, encoding="utf-8")
        print(f"[extract_annual_data] Review sheet written → {out_file}")
    else:
        print(sheet)

    return sheet


def step_approve(year: int, tickers: list[str] | None = None) -> int:
    """Merge staged extractions into data/manual/aisc_reserves.csv.

    Returns
    -------
    int
        Number of rows merged.
    """
    staging_files = sorted(_STAGING_DIR.glob(f"*_{year}.json"))
    if tickers:
        ticker_set = set(tickers)
        staging_files = [
            f for f in staging_files
            if f.stem.split("_")[0] in ticker_set
            or "_".join(f.stem.split("_")[:-1]) in ticker_set
        ]

    if not staging_files:
        print(f"[extract_annual_data] No staged files for {year}. Run --extract first.")
        return 0

    # Load existing CSV rows, keyed by (ticker, fiscal_year).
    existing: dict[tuple[str, str], dict] = {}
    if _MANUAL_CSV.exists():
        with open(_MANUAL_CSV, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = (row.get("ticker", ""), row.get("report_date", "")[:4])
                existing[key] = row

    merged = 0
    for path in staging_files:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"  [skip] {path.name}: JSON read error — {exc}")
            continue

        ticker    = d.get("_ticker") or d.get("ticker", "")
        fy        = str(d.get("_year") or d.get("fiscal_year", year))
        conf      = d.get("confidence", "low")

        # Basic sanity: must have ticker and AISC (or streaming flag).
        if not ticker:
            print(f"  [skip] {path.name}: missing ticker.")
            continue
        aisc_val = d.get("aisc_reported")
        is_streaming = aisc_val is None and d.get("streaming_obligations")
        if aisc_val is None and not is_streaming:
            print(f"  [skip] {ticker} {fy}: aisc_reported is null and not a streamer.")
            continue

        # Build the CSV row.
        report_date = d.get("report_date") or f"{fy}-12-31"
        pub_date    = d.get("publication_date") or date.today().isoformat()
        source_note = (
            f"LLM-extracted {date.today().isoformat()} "
            f"[confidence={conf}] "
            f"pages={d.get('source_pages', [])}"
        )
        new_row = {
            "ticker":            ticker,
            "report_date":       report_date,
            "publication_date":  pub_date,
            "aisc_reported":     "" if aisc_val is None else str(aisc_val),
            "aisc_coproduct":    "" if d.get("aisc_coproduct") is None
                                 else str(d["aisc_coproduct"]),
            "aisc_currency":     d.get("aisc_currency", ""),
            "production_unit":   d.get("production_unit", ""),
            "production_volume": "" if d.get("production_volume") is None
                                 else str(d["production_volume"]),
            "reserve_life_yrs":  "" if d.get("reserve_life_yrs") is None
                                 else str(d["reserve_life_yrs"]),
            "pp_reserves":       "" if d.get("pp_reserves") is None
                                 else str(d["pp_reserves"]),
            "source_doc":        source_note,
        }

        key = (ticker, fy)
        action = "updated" if key in existing else "added"
        existing[key] = new_row
        merged += 1
        print(f"  [{action}] {ticker} {fy} (confidence={conf})")

    # Write back.
    _MANUAL_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(_MANUAL_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_AISC_CSV_COLUMNS)
        writer.writeheader()
        for row in sorted(existing.values(), key=lambda r: (r["ticker"], r["report_date"])):
            writer.writerow(row)

    print(
        f"\n[extract_annual_data] Approve complete: {merged} row(s) merged → {_MANUAL_CSV}"
    )
    return merged


# ── CLI ───────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m mining_quant.jobs.extract_annual_data",
        description="Phase 2 annual report extraction pipeline.",
    )
    p.add_argument(
        "--year", type=int,
        default=date.today().year - 1,
        help="Fiscal year to process (default: previous year).",
    )
    p.add_argument(
        "--tickers", type=str, default=None,
        help="Comma-separated list of tickers to process (default: all).",
    )
    p.add_argument("--download", action="store_true", help="Download PDFs.")
    p.add_argument("--extract",  action="store_true", help="Run LLM extraction.")
    p.add_argument("--review",   action="store_true", help="Print review sheet.")
    p.add_argument("--approve",  action="store_true", help="Merge staged data to CSV.")
    p.add_argument("--all",      action="store_true", help="Run all steps.")
    p.add_argument(
        "--review-out", type=Path, default=None,
        help="Save review sheet to this path instead of stdout.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    """Entry point: ``python -m mining_quant.jobs.extract_annual_data``."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    tickers = [t.strip() for t in args.tickers.split(",")] if args.tickers else None
    year    = args.year
    run_all = args.all

    settings = _load_settings()

    if run_all or args.download:
        print(f"\n=== DOWNLOAD — fiscal year {year} ===")
        step_download(year, tickers)

    if run_all or args.extract:
        print(f"\n=== EXTRACT — fiscal year {year} ===")
        api_key = ""
        if settings and getattr(settings, "anthropic_api_key", ""):
            api_key = settings.anthropic_api_key
        if not api_key:
            import os
            api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            print("[extract_annual_data] ERROR: ANTHROPIC_API_KEY not set.")
            return 1
        step_extract(year, tickers, api_key)

    if run_all or args.review:
        print(f"\n=== REVIEW — fiscal year {year} ===")
        step_review(year, out_file=args.review_out)

    if run_all or args.approve:
        print(f"\n=== APPROVE — fiscal year {year} ===")
        step_approve(year, tickers)

    if not any([run_all, args.download, args.extract, args.review, args.approve]):
        parser.print_help()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
