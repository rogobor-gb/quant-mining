"""
Monthly job — first business day of the month, 06:30 local.

Steps (spec §8.3):
    1. Business-day gate (first biz day of month only).
    2. FMP fundamentals pull (IS / BS / CF / key-metrics; ~150 calls).
    3. Manual CSV fundamentals load.
    4. Quality factor update.
    5. Full RebalanceEngine run (2D regime → composite → vol-targeted sleeves).
    6. ETF constituent refresh.
    7. Cycle-phase audit (confusion matrix vs. last 12 months, if regime history exists).
    8. Brinson-Hood-Beebower performance attribution.
    9. Risk report (active share, TE realised, VaR, concentrations).
   10. Write monthly report bundle.

Invocation::

    python -m mining_quant.jobs.monthly

Output: ``reports/monthly/{YYYY-MM-DD}/{summary.md, payload.json, tables/*.csv}``
"""

from __future__ import annotations

import sys

import pandas as pd

from mining_quant.config.settings import Settings
from mining_quant.utils.audit_log import AuditLog
from mining_quant.utils.db import get_engine
from mining_quant.utils.parquet_store import ParquetStore
from mining_quant.utils.report_writer import ReportBundle

from ._common import (
    _latest_weights,
    check_staleness,
    is_first_business_day_of_month,
    load_universe,
    run_job,
)


def _logic(bundle: ReportBundle, settings: Settings) -> None:
    """Monthly job body (spec §8.3)."""
    import os
    force = "--force" in sys.argv or os.environ.get("MQ_FORCE") == "1"
    if not is_first_business_day_of_month() and not force:
        bundle.add_note(
            "Not first business day of month — monthly job exits. "
            "Use --force or MQ_FORCE=1 to override (e.g. for ad-hoc runs)."
        )
        return

    as_of = pd.Timestamp.now()

    store  = ParquetStore(settings.data_processed_dir)
    engine = get_engine(settings.db_path)
    audit  = AuditLog(engine)

    universe      = load_universe(settings)
    tickers       = [u["ticker"] for u in universe]
    streaming     = [u["ticker"] for u in universe if u.get("type") == "streaming"]
    operational   = [t for t in tickers if t not in streaming]
    commodity_map = {u["ticker"]: u.get("primary_commodity", "") for u in universe}

    bundle.add_note(
        f"Universe: {len(tickers)} names; {len(streaming)} streaming; "
        f"{len(operational)} operational."
    )

    # ── Step 1: FMP fundamentals (~150 calls for 30 names × 5 endpoints) ─────
    if settings.fmp_api_key:
        try:
            from mining_quant.ingestion.fmp_loader import FMPLoader
            fmp = FMPLoader(
                store=store, audit_log=audit,
                api_key=settings.fmp_api_key,
                raw_dir=settings.data_raw_dir,
                daily_call_budget=settings.fmp_daily_call_budget,
            )
            fmp_df = fmp.run(
                tickers=operational,
                endpoints=["income_statement", "balance_sheet", "cash_flow",
                           "key_metrics", "ratios"],
                period="quarter",
                limit=8,
            )
            bundle.add_note(
                f"FMP: {len(fmp_df)} long-format rows, "
                f"{fmp._calls_made} API calls used."
            )
        except Exception as exc:
            bundle.add_alert("step_failure", {"step": "FMP fundamentals", "error": str(exc)})
    else:
        bundle.add_note("FMP_API_KEY not set — skipping FMP pull.")

    # ── Step 2: Manual CSV fundamentals ──────────────────────────────────────
    try:
        from mining_quant.ingestion.fundamental_loader import FundamentalLoader
        fund_loader = FundamentalLoader(
            store=store, audit_log=audit,
            raw_dir=settings.data_raw_dir / "fundamentals",
        )
        fund_df = fund_loader.run()
        n_rows = len(fund_df) if not fund_df.empty else 0
        bundle.add_note(f"Manual fundamentals: {n_rows} rows loaded.")
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "Manual fundamentals", "error": str(exc)})

    # ── Step 2b: Assemble unified fundamentals + mining_metrics ─────────────
    try:
        from mining_quant.metrics.assemble import (
            assemble_fundamentals,
            assemble_mining_metrics,
        )
        assembled_fund = assemble_fundamentals(store, tickers, as_of)
        if not assembled_fund.empty:
            store.write(assembled_fund.reset_index(), key="fundamentals")
            bundle.add_note(
                f"assemble_fundamentals: {len(assembled_fund)} (ticker, report_date) rows."
            )
        assembled_metrics = assemble_mining_metrics(
            store, tickers, commodity_map, as_of
        )
        if not assembled_metrics.empty:
            store.write(assembled_metrics.reset_index(), key="mining_metrics")
            bundle.add_note(
                f"assemble_mining_metrics: {len(assembled_metrics)} tickers."
            )
    except Exception as exc:
        bundle.add_alert(
            "step_failure", {"step": "assemble fundamentals/metrics", "error": str(exc)}
        )

    # ── Step 3: Full rebalance pipeline ───────────────────────────────────────
    orders     = pd.DataFrame()
    reb_summary: dict = {}
    try:
        from mining_quant.execution.rebalance_engine import RebalanceEngine

        # Sleeve midpoints; normalised to sum to 1.0 (P2-12).
        # The band midpoints gave core≈0.55 + tactical≈0.35 + hedge≈0.15 = 1.05.
        # Hedge is documented as ~10% of risk (strategy_manual §4); set to 0.10.
        _raw_sleeve = {
            "core":     settings.core_sleeve_min + (settings.core_sleeve_max - settings.core_sleeve_min) / 2,
            "tactical": settings.tactical_sleeve_min + (settings.tactical_sleeve_max - settings.tactical_sleeve_min) / 2,
            "hedge":    settings.hedge_sleeve_min + (settings.hedge_sleeve_max - settings.hedge_sleeve_min) / 2,
        }
        _total_sleeve = sum(_raw_sleeve.values())
        _sleeve_weights = {k: v / _total_sleeve for k, v in _raw_sleeve.items()}
        assert abs(sum(_sleeve_weights.values()) - 1.0) < 1e-9

        reb = RebalanceEngine(
            universe=tickers,
            commodity_map=commodity_map,
            store=store,
            audit_log=audit,
            portfolio_nav=10_000_000.0,
            sleeve_weights=_sleeve_weights,
            params_file=settings.cycle_params_file,
        )

        # Load previous weights.
        current_w = _latest_weights(store, tickers)

        orders, reb_summary = reb.run_monthly_rebalance(as_of, current_w)

        # Persist target weights for next month's current_w.
        if not orders.empty:
            target_w = current_w.add(
                orders["weight_delta"].reindex(current_w.index, fill_value=0.0),
                fill_value=0.0,
            )
            target_df = target_w.rename("weight").to_frame()
            target_df.index.name = "ticker"
            target_df["as_of"] = as_of
            store.write(target_df, key="portfolio_weights")

        bundle.set_trades(orders.reset_index() if not orders.empty else pd.DataFrame())
        bundle.set_regime(
            phase=reb_summary.get("cycle_phase", "mid_upcycle"),
            level_bucket=reb_summary.get("regime", {}).get("level_bucket", "mid"),
            trend_bucket=reb_summary.get("regime", {}).get("trend_bucket", "flat"),
            level_z=reb_summary.get("regime", {}).get("level_z", 0.0),
            trend_value=reb_summary.get("regime", {}).get("trend_value", 0.0),
            alpha=reb_summary.get("regime", {}).get("alpha", settings.default_alpha),
            beta=reb_summary.get("regime", {}).get("beta",  settings.default_beta),
            gamma=reb_summary.get("regime", {}).get("gamma", settings.default_gamma),
        )
        tc = reb_summary.get("tc", {})
        bundle.add_note(
            f"Rebalance: {tc.get('n_trades', 0)} trades, "
            f"{tc.get('total_cost_bps', 0):.1f} bps estimated TC. "
            f"Violations: {reb_summary.get('violations', [])}."
        )
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "Rebalance engine", "error": str(exc)})

    # ── Step 4: Auto-download ETF CSVs, then parse ───────────────────────────
    try:
        from mining_quant.ingestion.etf_downloader import ETFDownloader
        dl = ETFDownloader(
            raw_dir=settings.data_raw_dir,
            fmp_api_key=settings.fmp_api_key,
        )
        dl_results = dl.run()
        ok  = [k for k, v in dl_results.items() if v is not None]
        bad = [k for k, v in dl_results.items() if v is None]
        bundle.add_note(
            f"ETF CSV download: {ok} succeeded; {bad} failed (will use cached files)."
        )
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "ETF download", "error": str(exc)})

    if settings.fmp_api_key:
        try:
            from mining_quant.ingestion.etf_holdings_loader import ETFHoldingsLoader
            etf_loader = ETFHoldingsLoader(
                store=store, audit_log=audit, raw_dir=settings.data_raw_dir,
            )
            etf_df = etf_loader.run()
            bundle.add_note(f"ETF holdings: {len(etf_df)} rows refreshed.")
        except Exception as exc:
            bundle.add_alert("step_failure", {"step": "ETF holdings", "error": str(exc)})

    # ── Step 5: Performance attribution (BHB) ────────────────────────────────
    try:
        from mining_quant.reporting.performance import PerformanceAnalytics
        pa = PerformanceAnalytics(risk_free_rate=0.05)

        prices_raw = store.read("prices")
        if isinstance(prices_raw.index, pd.MultiIndex):
            prices_wide = prices_raw["adj_close"].unstack(level="ticker")
        else:
            prices_wide = prices_raw

        # Approximate benchmark using equal-weight ETF blend as a proxy.
        current_w_attr = _latest_weights(store, tickers)

        benchmark_w = pd.Series(1.0 / len(tickers), index=tickers)
        # 1-month period returns.
        period_returns = prices_wide.pct_change(21).iloc[-1].dropna()
        if not period_returns.empty:
            attr_df = pa.brinson_attribution(
                portfolio_weights=current_w_attr,
                benchmark_weights=benchmark_w,
                asset_returns=period_returns,
                commodity_map=commodity_map,
            )
            bundle.add_table("attribution", attr_df)
            total_row = attr_df[attr_df["commodity"] == "_total_"]
            if not total_row.empty:
                bundle.add_note(
                    f"BHB attribution — selection: "
                    f"{total_row['selection'].iloc[0]:.3%}, "
                    f"allocation: {total_row['allocation'].iloc[0]:.3%}, "
                    f"interaction: {total_row['interaction'].iloc[0]:.3%}."
                )
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "Attribution", "error": str(exc)})

    # ── Step 6: Risk report ───────────────────────────────────────────────────
    try:
        from mining_quant.reporting.risk_report import (
            compute_commodity_concentration,
            compute_factor_exposures,
            compute_portfolio_var,
            compute_tracking_error,
        )
        from mining_quant.reporting.performance import PerformanceAnalytics as _PA

        current_w_risk = _latest_weights(store, tickers)

        prices_raw2 = store.read("prices")
        if isinstance(prices_raw2.index, pd.MultiIndex):
            prices_wide2 = prices_raw2["adj_close"].unstack(level="ticker")
        else:
            prices_wide2 = prices_raw2

        ret = prices_wide2.pct_change().dropna()
        conc = compute_commodity_concentration(current_w_risk, commodity_map)
        var_95 = compute_portfolio_var(current_w_risk, ret)

        bench_w = pd.Series(1.0 / len(tickers), index=tickers)
        port_ret_series = (ret * current_w_risk.reindex(ret.columns, fill_value=0)).sum(axis=1)
        bench_ret_series = (ret * bench_w.reindex(ret.columns, fill_value=0)).sum(axis=1)
        te = compute_tracking_error(port_ret_series, bench_ret_series)
        pa2 = _PA()
        act_share = pa2.active_share(current_w_risk, bench_w)

        risk_rows = [
            {"metric": "1d VaR (95%)",       "value": f"{var_95:.2%}"},
            {"metric": "Tracking Error (ann)","value": f"{te:.2%}"},
            {"metric": "Active Share",         "value": f"{act_share:.2%}"},
        ]
        for commodity, w in conc.items():
            risk_rows.append({"metric": f"Commodity: {commodity}", "value": f"{float(w):.2%}"})

        bundle.add_table("risk_report", pd.DataFrame(risk_rows))
        bundle.add_note(
            f"Risk: VaR={var_95:.2%}, TE={te:.2%}, "
            f"ActiveShare={act_share:.2%}."
        )
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "Risk report", "error": str(exc)})

    # ── Step 6b: Cycle-phase confusion matrix (deferred) ─────────────────────
    # TODO(strategy-review): Compute phase hit-rate / confusion matrix using
    # the persisted `regime` history (daily snapshots of raw phase).  Load via
    # store.read("regime") and compare confirmed phase against subsequent market
    # returns.  Implement in the strategy-validation phase.

    # ── Step 7: Coverage ──────────────────────────────────────────────────────
    cov = reb_summary.get("coverage", {}) if reb_summary else {}
    bundle.set_coverage(
        quality=cov.get("quality") or 0.0,
        value=cov.get("value") or 0.0,
        momentum=cov.get("momentum") or 0.0,
    )

    # ── Step 8: Staleness ─────────────────────────────────────────────────────
    check_staleness(bundle, settings.data_processed_dir)


def main() -> int:
    """Entry point: ``python -m mining_quant.jobs.monthly``."""
    return run_job("monthly", _logic)


if __name__ == "__main__":
    sys.exit(main())
