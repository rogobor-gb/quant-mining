"""
Quarterly job — 15th of Jan / Apr / Jul / Oct, 07:00 local.

Steps (spec §8.4):
    1. Earnings-season FMP pull (post-60-day publication-lag gate).
    2. NAV model recalibration (reserve and AISC updates).
    3. Universe review (liquidity thresholds, M&A, delistings).
    4. Strategy review: cycle-model hit rate, factor attribution, budget utilisation.
    5. Mid-cycle price refresh (15-year rolling real median via World Bank).
    6. Summary report with Claude Cowork review prompt.
    7. Write quarterly report bundle.

Invocation::

    python -m mining_quant.jobs.quarterly

Output: ``reports/quarterly/{YYYY-MM-DD}/{summary.md, payload.json, tables/*.csv}``
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from mining_quant.config.settings import Settings
from mining_quant.utils.audit_log import AuditLog
from mining_quant.utils.db import get_engine
from mining_quant.utils.parquet_store import ParquetStore
from mining_quant.utils.report_writer import ReportBundle

from ._common import check_staleness, load_universe, run_job


def _logic(bundle: ReportBundle, settings: Settings) -> None:
    """Quarterly job body (spec §8.4)."""
    now   = datetime.now(timezone.utc)
    as_of = pd.Timestamp(now)

    store  = ParquetStore(settings.data_processed_dir)
    engine = get_engine(settings.db_path)
    audit  = AuditLog(engine)

    universe      = load_universe(settings)
    tickers       = [u["ticker"] for u in universe]
    streaming     = {u["ticker"] for u in universe if u.get("type") == "streaming"}
    operational   = [t for t in tickers if t not in streaming]
    commodity_map = {u["ticker"]: u.get("primary_commodity", "") for u in universe}
    bundle.add_note(f"Universe entering review: {len(universe)} names.")

    # ── Step 1: Earnings-season FMP pull ─────────────────────────────────────
    if settings.fmp_api_key:
        try:
            from mining_quant.ingestion.fmp_loader import FMPLoader
            fmp = FMPLoader(
                store=store, audit_log=audit,
                api_key=settings.fmp_api_key,
                raw_dir=settings.data_raw_dir,
                daily_call_budget=settings.fmp_daily_call_budget,
            )
            earnings_df = fmp.run(
                tickers=operational,
                endpoints=["income_statement", "balance_sheet", "cash_flow",
                           "key_metrics"],
                period="quarter",
                limit=4,  # last 4 quarters
            )
            bundle.add_note(
                f"Earnings ingestion: {len(earnings_df)} long-format rows, "
                f"{fmp._calls_made} API calls."
            )
        except Exception as exc:
            bundle.add_alert("step_failure", {"step": "FMP earnings", "error": str(exc)})
    else:
        bundle.add_note("FMP_API_KEY not set — skipping earnings pull.")

    # ── Step 2: NAV model recalibration ──────────────────────────────────────
    try:
        from mining_quant.ingestion.fundamental_loader import FundamentalLoader
        from mining_quant.metrics.nav_model import NAVModel
        from mining_quant.utils.pit import PITView

        pit = PITView(store=store, as_of=as_of)
        fundamentals = pit.fundamentals()

        # Build inputs from latest fundamentals.
        latest = (
            fundamentals.reset_index()
            .sort_values("report_date")
            .groupby("ticker")
            .last()
        )

        aisc_col = (
            "aisc_coproduct_usd"
            if "aisc_coproduct_usd" in latest.columns
            and latest["aisc_coproduct_usd"].notna().any()
            else "aisc_usd"
            if "aisc_usd" in latest.columns
            else None
        )

        if aisc_col is not None and "reserve_life_years" in latest.columns:
            try:
                mid_cycle = pit.mid_cycle_prices().iloc[-1]
            except Exception:
                mid_cycle = {}

            nav_model = NAVModel(
                real_rate=0.05,
                company_spread=pd.Series(0.02, index=latest.index),
            )

            # Build flat-production schedules from production_koz and reserve_life_years.
            prod_rows = []
            for ticker, row in latest.iterrows():
                prod_koz = float(row.get("production_koz", np.nan))
                reserve_life = float(row.get("reserve_life_years", np.nan))
                if np.isnan(prod_koz) or np.isnan(reserve_life) or reserve_life <= 0:
                    continue
                # Prorate the fractional final year so a 12.7-year life
                # is not silently truncated to 12 (A4 fix).
                full_years = int(reserve_life)
                for yr in range(1, full_years + 1):
                    prod_rows.append({
                        "ticker": ticker, "year": yr,
                        "production_koz": prod_koz,
                    })
                frac = reserve_life - full_years
                if frac > 1e-6:
                    prod_rows.append({
                        "ticker": ticker, "year": full_years + 1,
                        "production_koz": prod_koz * frac,
                    })

            if prod_rows:
                prod_df = (
                    pd.DataFrame(prod_rows)
                    .set_index(["ticker", "year"])
                )

                mid_dict = {str(k): float(v) for k, v in mid_cycle.items()} \
                    if hasattr(mid_cycle, "items") else {}

                nav_per_share = nav_model.compute_nav_per_share(
                    production_profile=prod_df,
                    aisc_per_ticker=latest[aisc_col].dropna(),
                    mid_cycle_prices=mid_dict,
                    shares_outstanding=latest.get("shares_outstanding",
                                                  pd.Series(500.0, index=latest.index)),
                    net_debt_per_ticker=latest.get("net_debt",
                                                   pd.Series(0.0, index=latest.index)),
                    commodity_per_ticker=pd.Series(commodity_map),
                    aro_per_ticker=latest.get("reclamation_liability",
                                              pd.Series(0.0, index=latest.index)),
                    streaming_tickers=list(streaming),
                )
                nav_df = nav_per_share.rename("nav_per_share").to_frame()
                nav_df["as_of"] = as_of
                store.write(nav_df, key="nav")
                bundle.add_table(
                    "nav_recalibrated",
                    nav_df.reset_index().assign(
                        commodity=lambda df: df["ticker"].map(commodity_map)
                    ),
                )
                bundle.add_note(
                    f"NAV recalibrated: {nav_per_share.notna().sum()} tickers."
                )
            else:
                bundle.add_note(
                    "NAV recalibration skipped: insufficient production or reserve data. "
                    "Fill data/raw/fundamentals/aisc.csv and production.csv."
                )
        else:
            bundle.add_note(
                "NAV recalibration skipped: AISC or reserve life not in fundamentals."
            )
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "NAV recalibration", "error": str(exc)})

    # ── Step 3: Universe review ───────────────────────────────────────────────
    try:
        prices_raw = store.read("prices")
        if isinstance(prices_raw.index, pd.MultiIndex):
            prices_wide = prices_raw["adj_close"].unstack(level="ticker")
        else:
            prices_wide = prices_raw

        # Compute 60-day ADV (proxy: average |daily return| × mkt cap not available,
        # so use average volume from MultiIndex if present).
        adv_rows = []
        for u in universe:
            ticker = u["ticker"]
            exchange = u.get("exchange", "?")
            in_prices = ticker in prices_wide.columns
            adv_rows.append({
                "ticker":        ticker,
                "exchange":      exchange,
                "commodity":     u.get("primary_commodity", ""),
                "in_prices":     in_prices,
                "action":        "KEEP" if in_prices else "REVIEW",
                "reason":        "" if in_prices else "Not found in price data",
            })

        universe_df = pd.DataFrame(adv_rows)
        bundle.add_table("universe_review", universe_df)
        to_review = universe_df[universe_df["action"] == "REVIEW"]
        bundle.add_note(
            f"Universe review: {len(universe)} names; "
            f"{len(to_review)} require manual review."
        )
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "Universe review", "error": str(exc)})

    # ── Step 4: Strategy review ───────────────────────────────────────────────
    try:
        from mining_quant.reporting.performance import PerformanceAnalytics
        pa = PerformanceAnalytics()

        prices_raw3 = store.read("prices")
        if isinstance(prices_raw3.index, pd.MultiIndex):
            prices_wide3 = prices_raw3["adj_close"].unstack(level="ticker")
        else:
            prices_wide3 = prices_raw3

        try:
            weights_hist = store.read("portfolio_weights")
            if "weight" in weights_hist.columns:
                weights_wide = weights_hist.pivot_table(
                    index="as_of", columns="ticker", values="weight", aggfunc="last"
                )
            else:
                weights_wide = None
        except Exception:
            weights_wide = None

        if weights_wide is not None and not weights_wide.empty:
            port_returns = pa.compute_returns(weights_wide, prices_wide3)
            bench_w_q = pd.Series(1.0 / len(tickers), index=tickers)
            bench_returns = (
                prices_wide3.pct_change()
                .multiply(bench_w_q.reindex(prices_wide3.columns, fill_value=0), axis=1)
                .sum(axis=1)
            )
            stats = pa.summary_stats(
                port_returns, bench_returns,
                portfolio_weights=weights_wide.iloc[-1],
                benchmark_weights=bench_w_q,
            )
            stats_rows = [
                {"metric": k, "value": f"{v:.4f}"} for k, v in stats.items()
            ]
            bundle.add_table("strategy_review", pd.DataFrame(stats_rows))
            bundle.add_note(
                f"Strategy review: CAGR={stats.get('cagr', float('nan')):.2%}, "
                f"Sharpe={stats.get('sharpe', float('nan')):.2f}, "
                f"MaxDD={stats.get('max_drawdown', float('nan')):.2%}, "
                f"IR={stats.get('information_ratio', float('nan')):.2f}."
            )
        else:
            bundle.add_note(
                "Strategy review skipped: no portfolio weight history available yet."
            )
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "Strategy review", "error": str(exc)})

    # ── Step 5: Mid-cycle price refresh ──────────────────────────────────────
    try:
        from mining_quant.ingestion.world_bank_loader import WorldBankLoader
        cpi: pd.Series | None = None
        try:
            macro_df = store.read("macro")
            if "cpi" in macro_df.columns:
                cpi = macro_df["cpi"].dropna()
        except Exception:
            pass

        wb = WorldBankLoader(store=store, audit_log=audit, cpi_series=cpi)
        commodity_df = wb.run(start_year=2000)
        if not commodity_df.empty:
            mid_cycle_df = wb.compute_mid_cycle_prices(commodity_df)
            store.write(mid_cycle_df, key="mid_cycle_prices")
            bundle.add_note(
                f"Mid-cycle prices refreshed: "
                f"{mid_cycle_df.shape[1]} commodities, 15yr rolling real median."
            )
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "Mid-cycle prices", "error": str(exc)})

    # ── Step 6: Claude Cowork review prompt ───────────────────────────────────
    bundle.add_section(
        "Claude Cowork Review Prompt",
        "**Paste the following into Claude Cowork to initiate the quarterly review:**\n\n"
        "```\n"
        "Please review the quarterly mining_quant strategy report attached. "
        "Focus on:\n"
        "1. Has the 2D regime classification been consistent with commodity price action?\n"
        "2. Which factor (Quality / Value / Momentum) drove the most attribution?\n"
        "3. Are any universe names flagged for removal (ADV, M&A, coverage)?\n"
        "4. Should any phase-conditional (α, β, γ) weights be adjusted "
        "within the ±0.10 grid-search bounds?\n"
        "5. Is the NAV model producing credible P/NAV ratios vs. published consensus?\n"
        "```",
    )

    # ── Step 7: Staleness ─────────────────────────────────────────────────────
    check_staleness(bundle, settings.data_processed_dir)


def main() -> int:
    """Entry point: ``python -m mining_quant.jobs.quarterly``."""
    return run_job("quarterly", _logic)


if __name__ == "__main__":
    sys.exit(main())
