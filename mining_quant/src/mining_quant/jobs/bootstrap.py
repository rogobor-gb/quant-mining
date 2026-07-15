"""
Phase 1 bootstrap — one-shot data foundation initialiser.

Run this ONCE manually to build the initial processed-data store before
the scheduled jobs take over. It is safe to re-run: all writes are
versioned (ParquetStore timestamps), so nothing is overwritten.

Execution order (spec §9.1 source assignment):

    1. Create directory structure.
    2. Pull FRED macro series (rates, DXY, HY spread, VIX, PMI proxy).
    3. Pull World Bank commodity prices + compute mid-cycle reference prices.
    4. Pull universe OHLCV + ADV via yfinance (2015-01-01 → today).
    5. Pull FMP fundamentals for all non-streaming universe names.
    6. Load manual CSVs (AISC, reserves, production, IS, BS, CF).
    7. Run staleness check and write a bootstrap report.

Invocation::

    python -m mining_quant.jobs.bootstrap

    # Or with explicit FMP key (overrides .env):
    FMP_API_KEY=xxx python -m mining_quant.jobs.bootstrap

Output: ``reports/adhoc/{YYYY-MM-DD-HHMM}/summary.md``
        ``data/processed/`` — all freshly written Parquet files.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from mining_quant.config.settings import get_settings
from mining_quant.utils.audit_log import AuditLog
from mining_quant.utils.db import get_engine
from mining_quant.utils.parquet_store import ParquetStore
from mining_quant.utils.report_writer import ReportBundle
from mining_quant.utils.staleness import StalenessChecker


def main() -> int:
    """Run the Phase 1 bootstrap.

    Returns
    -------
    int
        0 on success, 1 on failure.
    """
    settings = get_settings()
    now = datetime.now(timezone.utc)

    print("[bootstrap] Starting Phase 1 data foundation initialisation.")
    print(f"[bootstrap] as_of = {now.date()}")

    # ── Setup ──────────────────────────────────────────────────────────────
    settings.data_raw_dir.mkdir(parents=True, exist_ok=True)
    settings.data_processed_dir.mkdir(parents=True, exist_ok=True)

    engine = get_engine(settings.db_path)
    audit  = AuditLog(engine)
    store  = ParquetStore(settings.data_processed_dir)

    reports_root = settings.data_processed_dir.parent.parent / "reports"
    bundle = ReportBundle(
        frequency="adhoc",
        as_of_date=now,
        reports_root=reports_root,
        run_id=f"bootstrap_{now.strftime('%Y%m%d_%H%M')}",
    )

    # ── Load universe ──────────────────────────────────────────────────────
    with open(settings.universe_file, encoding="utf-8") as f:
        universe_doc = yaml.safe_load(f)
    universe = universe_doc.get("universe", [])
    all_tickers = [u["ticker"] for u in universe]
    streaming   = [u["ticker"] for u in universe if u.get("type") == "streaming"]
    operational = [t for t in all_tickers if t not in streaming]
    bundle.add_note(
        f"Universe: {len(all_tickers)} total, {len(streaming)} streaming, "
        f"{len(operational)} operational."
    )
    print(f"[bootstrap] Universe: {len(all_tickers)} names "
          f"({len(streaming)} streaming).")

    # ── Step 1: FRED macro ─────────────────────────────────────────────────
    print("[bootstrap] Step 1/6 — FRED macro series …")
    if settings.fred_api_key:
        try:
            from mining_quant.ingestion.macro_loader import MacroLoader
            macro_loader = MacroLoader(
                store=store, audit_log=audit,
                fred_api_key=settings.fred_api_key,
            )
            macro_df = macro_loader.run(start_date="2015-01-01")
            bundle.add_note(f"FRED macro: {len(macro_df)} rows fetched.")
            print(f"  ✓ FRED macro: {len(macro_df)} rows.")
        except Exception as exc:
            bundle.add_alert("step_failure", detail={"step": "FRED macro", "error": str(exc)})
            print(f"  ✗ FRED macro failed: {exc}")
    else:
        bundle.add_alert(
            "missing_config",
            detail={"step": "FRED macro", "reason": "FRED_API_KEY not set in .env"},
        )
        print("  ⚠ FRED_API_KEY not configured — skipping macro pull.")

    # ── Step 2: World Bank commodity prices + mid-cycle ───────────────────
    print("[bootstrap] Step 2/6 — World Bank commodity prices …")
    try:
        from mining_quant.ingestion.world_bank_loader import WorldBankLoader

        # Pass CPI from FRED if available.
        cpi: pd.Series | None = None
        try:
            macro_df_local = store.read("macro")
            if "cpi" in macro_df_local.columns:
                cpi = macro_df_local["cpi"].dropna()
        except FileNotFoundError:
            pass

        wb_loader = WorldBankLoader(store=store, audit_log=audit, cpi_series=cpi)
        commodity_df = wb_loader.run(start_year=2000)
        print(f"  ✓ Commodity prices: {len(commodity_df)} months, "
              f"{commodity_df.shape[1]} series.")

        if not commodity_df.empty:
            mid_cycle_df = wb_loader.compute_mid_cycle_prices(commodity_df)
            store.write(mid_cycle_df, key="mid_cycle_prices")
            bundle.add_note(
                f"Mid-cycle prices computed: {mid_cycle_df.shape[1]} commodities."
            )
            print(f"  ✓ Mid-cycle prices written.")
    except Exception as exc:
        bundle.add_alert("step_failure", detail={"step": "World Bank", "error": str(exc)})
        print(f"  ✗ World Bank failed: {exc}")

    # ── Step 3: yfinance OHLCV ────────────────────────────────────────────
    print("[bootstrap] Step 3/6 — yfinance OHLCV for universe …")
    try:
        from mining_quant.ingestion.market_data import MarketDataIngestor
        mkt = MarketDataIngestor(store=store, audit_log=audit)
        prices_df = mkt.run(
            tickers=all_tickers,
            start_date="2015-01-01",
        )
        n_tickers = len(prices_df.index.get_level_values("ticker").unique()) \
            if isinstance(prices_df.index, pd.MultiIndex) else 0
        bundle.add_note(f"yfinance prices: {n_tickers} tickers fetched.")
        print(f"  ✓ Prices: {n_tickers} tickers.")

        # Commodity spot (separate call for futures)
        from mining_quant.ingestion.commodity_loader import CommodityLoader
        comm_loader = CommodityLoader(
            store=store, audit_log=audit,
            raw_dir=settings.data_raw_dir,
        )
        comm_df = comm_loader.run(start_date="2015-01-01")
        print(f"  ✓ Commodity spot from yfinance: {comm_df.shape[1]} series.")
    except Exception as exc:
        bundle.add_alert("step_failure", detail={"step": "yfinance", "error": str(exc)})
        print(f"  ✗ yfinance failed: {exc}")

    # ── Step 4: FMP fundamentals ──────────────────────────────────────────
    print("[bootstrap] Step 4/6 — FMP fundamentals …")
    if settings.fmp_api_key:
        try:
            from mining_quant.ingestion.fmp_loader import FMPLoader
            fmp = FMPLoader(
                store=store, audit_log=audit,
                api_key=settings.fmp_api_key,
                raw_dir=settings.data_raw_dir,
                daily_call_budget=settings.fmp_daily_call_budget,
            )
            # Initial backfill: IS, BS, CF, key-metrics, ratios for all operational names.
            # This consumes ~150 calls for 30 names × 5 endpoints.
            fmp_df = fmp.run(
                tickers=operational,
                endpoints=["income_statement", "balance_sheet", "cash_flow",
                           "key_metrics", "ratios"],
                period="quarter",
                limit=20,
            )
            bundle.add_note(
                f"FMP fundamentals: {len(fmp_df)} rows, "
                f"{fmp._calls_made} API calls used."
            )
            print(f"  ✓ FMP fundamentals: {len(fmp_df)} long-format rows.")
        except Exception as exc:
            bundle.add_alert("step_failure", detail={"step": "FMP", "error": str(exc)})
            print(f"  ✗ FMP failed: {exc}")
    else:
        bundle.add_alert(
            "missing_config",
            detail={"step": "FMP", "reason": "FMP_API_KEY not set in .env"},
        )
        print("  ⚠ FMP_API_KEY not configured — skipping FMP pull.")

    # ── Step 5: Manual CSV fundamentals ──────────────────────────────────
    print("[bootstrap] Step 5/6 — Manual CSV fundamentals …")
    try:
        from mining_quant.ingestion.fundamental_loader import FundamentalLoader
        fund_loader = FundamentalLoader(
            store=store, audit_log=audit,
            raw_dir=settings.data_raw_dir / "fundamentals",
        )
        fund_df = fund_loader.run()
        if not fund_df.empty:
            bundle.add_note(
                f"Manual fundamentals: {len(fund_df)} rows from CSV files."
            )
            print(f"  ✓ Manual CSV fundamentals: {len(fund_df)} rows.")
        else:
            bundle.add_note(
                "Manual fundamentals CSVs exist but are empty (template only). "
                "Fill in data/raw/fundamentals/*.csv to enable scoring."
            )
            print("  ⚠ Manual CSV fundamentals are empty templates — fill in values.")
    except Exception as exc:
        bundle.add_alert(
            "step_failure", detail={"step": "CSV fundamentals", "error": str(exc)}
        )
        print(f"  ✗ CSV fundamentals failed: {exc}")

    # ── Step 6: Staleness report ──────────────────────────────────────────
    print("[bootstrap] Step 6/6 — Staleness check …")
    checker = StalenessChecker(settings.data_processed_dir)
    results = checker.check_all()
    stale_table = checker.summary_table(results)
    bundle.add_table("staleness", stale_table)
    for r in results:
        bundle.add_staleness(r.artefact, r.age_biz_days, r.gate_biz_days)

    n_ok      = sum(1 for r in results if r.status == "OK")
    n_missing = sum(1 for r in results if r.status == "MISSING")
    n_stale   = sum(1 for r in results if r.status == "STALE")
    print(f"  Staleness: {n_ok} OK, {n_stale} STALE, {n_missing} MISSING.")

    bundle.set_regime("mid_upcycle", "mid", "rising", 0.0, 0.0,
                      settings.default_alpha, settings.default_beta,
                      settings.default_gamma)
    bundle.set_coverage(0.0, 0.0, 0.0)
    bundle.add_section(
        "Bootstrap Complete — Next Steps",
        "1. Fill in `data/raw/fundamentals/aisc.csv`, `reserves.csv`, "
        "`production.csv` with your own data.\n"
        "2. Run `python -m mining_quant.jobs.daily` to verify the daily "
        "pipeline end-to-end.\n"
        "3. Once all manual CSVs are populated, proceed to Phase 2 "
        "(regime classifier + scoring).\n"
        "4. Register Windows Task Scheduler tasks per `scheduler_setup.md`.",
    )

    run_dir = bundle.write()
    print(f"\n[bootstrap] Done. Report written to: {run_dir}")
    return 0


# ── Private helper to access private attribute (see FMPLoader note) ─────────
# FMPLoader._calls_made is private; accessing via name mangling below
# is intentional: only the bootstrap script needs this diagnostic.
class _FMPLoaderCallCounter:
    """Mixin that exposes call count publicly."""
    @property
    def calls_made(self) -> int:
        return self._calls_made  # type: ignore[attr-defined]


if __name__ == "__main__":
    sys.exit(main())
