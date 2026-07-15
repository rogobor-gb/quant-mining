"""
Weekly job — Sunday 06:00 local.

Steps (spec §8.2):
    1. Refresh commodity prices + macro (incremental yfinance / FRED pull).
    2. Re-classify 2D regime.
    3. Value factor refresh (P/NAV, EV/EBITDA mid-cycle, FCF yield).
    4. FMP analyst-estimates pull (revisions feed momentum next daily run).
    5. Recompute composite score.
    6. Active score vs. ETF shadow blend.
    7. Tactical sleeve re-weight (150 bp buffer).
    8. Cycle corroboration panel (informational — not classifier input).
    9. Risk snapshot (VaR, commodity concentration, tracking error).
   10. Revision-jump alerts.
   11. Write weekly report bundle.

Invocation::

    python -m mining_quant.jobs.weekly

Output: ``reports/weekly/{YYYY-MM-DD}/{summary.md, payload.json, tables/*.csv}``
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from mining_quant.config.settings import Settings
from mining_quant.utils.audit_log import AuditLog
from mining_quant.utils.db import get_engine
from mining_quant.utils.parquet_store import ParquetStore
from mining_quant.utils.report_writer import ReportBundle

from ._common import _latest_weights, check_staleness, load_universe, run_job


def _logic(bundle: ReportBundle, settings: Settings) -> None:
    """Weekly job body (spec §8.2)."""
    as_of = pd.Timestamp.now()

    store  = ParquetStore(settings.data_processed_dir)
    engine = get_engine(settings.db_path)
    audit  = AuditLog(engine)

    universe      = load_universe(settings)
    tickers       = [u["ticker"] for u in universe]
    streaming     = {u["ticker"] for u in universe if u.get("type") == "streaming"}
    commodity_map = {u["ticker"]: u.get("primary_commodity", "") for u in universe}
    bundle.add_note(
        f"Universe: {len(tickers)} names; {len(streaming)} streaming."
    )

    # ── Step 1: Incremental data refresh ─────────────────────────────────────
    try:
        from mining_quant.ingestion.market_data import MarketDataIngestor
        from mining_quant.ingestion.commodity_loader import CommodityLoader
        mkt  = MarketDataIngestor(store=store, audit_log=audit)
        mkt.run(tickers=tickers, start_date="2015-01-01")
        comm = CommodityLoader(store=store, audit_log=audit, raw_dir=settings.data_raw_dir)
        comm.run(start_date="2015-01-01")
        bundle.add_note("Market + commodity data refreshed.")
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "Data refresh", "error": str(exc)})

    # ── Step 1b: LME inventory scrape (Westmetall) ───────────────────────────
    try:
        from mining_quant.ingestion.lme_scraper import LMEScraper
        lme = LMEScraper(store=store, audit_log=audit, raw_dir=settings.data_raw_dir)
        lme_df = lme.run()
        n_lme = len(lme_df) if not lme_df.empty else 0
        bundle.add_note(f"LME inventories: {n_lme} rows ({lme_df['metal'].nunique() if n_lme else 0} metals).")
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "LME scrape", "error": str(exc)})

    # ── Step 1c: SHFE inventory scrape ───────────────────────────────────────
    try:
        from mining_quant.ingestion.shfe_scraper import SHFEScraper
        shfe = SHFEScraper(store=store, audit_log=audit, raw_dir=settings.data_raw_dir)
        shfe_df = shfe.run()
        n_shfe = len(shfe_df) if not shfe_df.empty else 0
        bundle.add_note(f"SHFE inventories: {n_shfe} rows ({shfe_df['metal'].nunique() if n_shfe else 0} metals).")
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "SHFE scrape", "error": str(exc)})

    if settings.fred_api_key:
        try:
            from mining_quant.ingestion.macro_loader import MacroLoader
            MacroLoader(
                store=store, audit_log=audit,
                fred_api_key=settings.fred_api_key,
            ).run(start_date="2015-01-01")
            bundle.add_note("Macro (FRED) refreshed.")
        except Exception as exc:
            bundle.add_alert("step_failure", {"step": "FRED macro", "error": str(exc)})

    # ── Step 2: 2D regime ─────────────────────────────────────────────────────
    regime = None
    try:
        from mining_quant.cycle.cycle_classifier import CycleClassifier
        clf = CycleClassifier(params_file=settings.cycle_params_file)
        commodity_prices = store.read("commodity_prices")
        try:
            mid_cycle = store.read("mid_cycle_prices")
        except FileNotFoundError:
            mid_cycle = commodity_prices.iloc[-1]
        regime = clf.classify(commodity_prices, mid_cycle, as_of=as_of)
        # Apply 5-day phase confirmation using persisted regime history.
        from mining_quant.cycle.cycle_classifier import confirm_phase as _confirm_phase
        from dataclasses import replace as _dc_replace
        try:
            regime_hist = store.read("regime")
            confirmed = _confirm_phase(regime_hist, min_days=5)
            regime = _dc_replace(regime, phase=confirmed)
        except FileNotFoundError:
            pass
        bundle.set_regime(
            phase=regime.phase,
            level_bucket=regime.level_bucket,
            trend_bucket=regime.trend_bucket,
            level_z=regime.level_z,
            trend_value=regime.trend_value,
            alpha=regime.alpha,
            beta=regime.beta,
            gamma=regime.gamma,
        )
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "Regime", "error": str(exc)})
        bundle.set_regime(
            phase="mid_upcycle", level_bucket="mid", trend_bucket="flat",
            level_z=0.0, trend_value=0.0,
            alpha=settings.default_alpha,
            beta=settings.default_beta,
            gamma=settings.default_gamma,
        )

    # Build data dict for factor scoring.
    data: dict = {
        "universe": [
            {"ticker": t, "primary_commodity": commodity_map.get(t, "")}
            for t in tickers
        ],
        "commodity_map": commodity_map,
    }
    for key in ("prices", "commodity_prices", "macro", "fundamentals",
                "fmp_fundamentals", "mid_cycle_prices"):
        try:
            raw = store.read(key)
            if key == "prices" and isinstance(raw.index, pd.MultiIndex):
                data[key] = raw["adj_close"].unstack(level="ticker")
            else:
                data[key] = raw
        except FileNotFoundError:
            pass

    # Build earnings_revisions from the two most recent revisions snapshots.
    revisions_versions = store.list_versions("revisions")
    if len(revisions_versions) >= 2:
        try:
            rev_now = store.read("revisions")
            rev_prior = store.read(
                "revisions",
                as_of_date=pd.Timestamp(revisions_versions[-2].replace("_", " ")),
            )
            eps_now = rev_now.groupby("ticker")["estimated_eps_avg"].last()
            eps_prior = rev_prior.groupby("ticker")["estimated_eps_avg"].last()
            denom = eps_prior.abs().replace(0, np.nan)
            data["earnings_revisions"] = (eps_now - eps_prior) / denom
        except Exception:
            pass

    # ── Step 2b: Assemble mining_metrics for Value factor ────────────────────
    try:
        from mining_quant.metrics.assemble import assemble_mining_metrics
        assembled_metrics = assemble_mining_metrics(
            store, tickers, commodity_map, as_of
        )
        if not assembled_metrics.empty:
            store.write(assembled_metrics.reset_index(), key="mining_metrics")
        data["mining_metrics"] = assembled_metrics
    except Exception as exc:
        bundle.add_alert(
            "step_failure",
            {"step": "assemble mining_metrics", "error": str(exc)},
        )
        # Fall back to store snapshot if available.
        try:
            data["mining_metrics"] = store.read("mining_metrics")
        except FileNotFoundError:
            pass

    # ── Step 3: Value factor ──────────────────────────────────────────────────
    try:
        from mining_quant.factors.value_factor import ValueFactor
        vf = ValueFactor(universe=tickers)
        value_scores = vf.score(data, as_of)
        bundle.add_note(
            f"Value: {value_scores.notna().sum()}/{len(tickers)} scored "
            f"(coverage_ok={vf.last_coverage_ok})."
        )
        store.write(
            pd.DataFrame({"value": value_scores, "as_of": as_of}),
            key="value_scores",
        )
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "Value factor", "error": str(exc)})

    # ── Step 4: FMP analyst estimates (revisions) ─────────────────────────────
    prior_estimates: pd.Series | None = None
    current_estimates: pd.Series | None = None
    if settings.fmp_api_key:
        try:
            from mining_quant.ingestion.fmp_loader import FMPLoader
            fmp = FMPLoader(
                store=store, audit_log=audit,
                api_key=settings.fmp_api_key,
                raw_dir=settings.data_raw_dir,
                daily_call_budget=settings.fmp_daily_call_budget,
            )

            # Read the previous revisions snapshot BEFORE writing the new one
            # so that prior_estimates is available for revision-jump alerts.
            try:
                prev_rev = store.read("revisions")
                eps_col = next(
                    (c for c in ("estimated_eps_avg", "eps_avg")
                     if c in prev_rev.columns),
                    None,
                )
                if eps_col:
                    grp_col = "ticker" if "ticker" in prev_rev.columns else "symbol"
                    prior_estimates = prev_rev.groupby(grp_col)[eps_col].last()
            except FileNotFoundError:
                pass

            est_df = fmp.fetch_analyst_estimates(
                tickers=[t for t in tickers if t not in streaming]
            )
            if not est_df.empty:
                eps_col = next(
                    (c for c in ("estimated_eps_avg", "eps_avg")
                     if c in est_df.columns),
                    None,
                )
                if eps_col:
                    grp_col = "ticker" if "ticker" in est_df.columns else "symbol"
                    current_estimates = est_df.groupby(grp_col)[eps_col].last()
                store.write(est_df, key="revisions")
                bundle.add_note(f"FMP estimates: {len(est_df)} rows.")
        except Exception as exc:
            bundle.add_alert("step_failure", {"step": "FMP estimates", "error": str(exc)})

    # ── Step 5: Composite ─────────────────────────────────────────────────────
    composite_df = pd.DataFrame()
    try:
        from mining_quant.factors.composite_score import CompositeScoreEngine
        from mining_quant.factors.quality_factor import QualityFactor
        from mining_quant.factors.value_factor import ValueFactor as _VF
        from mining_quant.factors.momentum_factor import MomentumFactor
        qf  = QualityFactor(universe=tickers)
        vf2 = _VF(universe=tickers)
        mf  = MomentumFactor(universe=tickers)
        eng = CompositeScoreEngine(qf, vf2, mf)
        phase = regime.phase if regime is not None else "mid_upcycle"
        try:
            prior_comp = store.read("composite")["composite"]
        except Exception:
            prior_comp = None
        composite_df = eng.compute(data, phase, as_of, prior_composite=prior_comp)
        composite_scores = composite_df["composite"]
        store.write(composite_df, key="composite")
        bundle.set_coverage(
            quality=composite_df.get("quality_coverage_ratio", pd.Series([0.0])).iloc[0]
                if "quality_coverage_ratio" in composite_df.columns else 0.0,
            value=composite_df.get("value_coverage_ratio", pd.Series([0.0])).iloc[0]
                if "value_coverage_ratio" in composite_df.columns else 0.0,
            momentum=composite_df.get("momentum_coverage_ratio", pd.Series([0.0])).iloc[0]
                if "momentum_coverage_ratio" in composite_df.columns else 0.0,
        )
        bundle.add_note(
            f"Composite: {composite_scores.notna().sum()} tickers scored."
        )
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "Composite", "error": str(exc)})
        bundle.set_coverage(quality=0.0, value=0.0, momentum=0.0)
        composite_scores = pd.Series(dtype=float)

    # ── Step 6: Active score vs. ETF shadow ───────────────────────────────────
    active_scores = pd.Series(dtype=float)
    shadow_w: pd.Series | None = None
    try:
        from mining_quant.etf_shadow.shadow_portfolio import ETFShadowPortfolio
        from mining_quant.etf_shadow.active_score import compute_active_score
        etf_holdings = store.read("etf_holdings")
        shadow = ETFShadowPortfolio()
        shadow_w = shadow.build_shadow_weights(etf_holdings, tickers, as_of)
        active_scores = compute_active_score(composite_scores, shadow_w)
        bundle.add_note(
            f"Active scores: {active_scores.notna().sum()} tickers."
        )
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "Active score", "error": str(exc)})

    # ── Step 7: Tactical re-weight ────────────────────────────────────────────
    try:
        from mining_quant.factors.momentum_factor import MomentumFactor as _MF2
        from mining_quant.portfolio.sleeve_constructor import SleeveConstructor
        from mining_quant.portfolio.transaction_cost import (
            apply_cost_buffer, estimate_transaction_costs, total_rebalance_cost
        )
        mf_tactical = _MF2(universe=tickers)
        momentum_scores = mf_tactical.score(data, as_of)

        ctor = SleeveConstructor()
        phase = regime.phase if regime is not None else "mid_upcycle"
        # Pass risk-parity weights for risk-based tactical sizing (A5).
        # Approximate from current weights when covariance is unavailable.
        try:
            from mining_quant.portfolio.risk_parity import RiskParityOptimiser
            _prices_rp = data.get("prices")
            if _prices_rp is not None and not _prices_rp.empty:
                _rp = RiskParityOptimiser()
                _rp.fit(_prices_rp.pct_change().dropna(), window=252, as_of_date=as_of)
                _rp_weights = _rp.optimise()
            else:
                _rp_weights = None
        except Exception:
            _rp_weights = None
        tactical_w = ctor.build_tactical_sleeve(
            active_scores, momentum_scores, phase, risk_parity_weights=_rp_weights
        )

        # Load current weights (last known portfolio).
        current_w = _latest_weights(store, tickers)

        # Tactical buffer driven by settings.rebalance_buffer_bps (default 20 bp).
        # Core sleeve uses a hardcoded 150 bp buffer.
        # TODO(strategy-review): confirm intended weekly tactical buffer (spec
        # mentions 150 bp core buffer and 20 bp daily tactical buffer; weekly
        # tactical sits between — settings.rebalance_buffer_bps is used here).
        tactical_budget = settings.tactical_sleeve_min + (
            settings.tactical_sleeve_max - settings.tactical_sleeve_min
        ) / 2

        # Reconstruct the full-portfolio target as:
        #   new_full_target = (current non-tactical portion) + (new tactical)
        # This ensures core and hedge positions do not appear as trade targets.
        # The non-tactical portion is approximated as current_w scaled to
        # (1 - tactical_budget); the tactical slice is replaced entirely.
        current_non_tactical = current_w * (1.0 - tactical_budget)
        new_tactical = tactical_w * tactical_budget
        all_tix = current_w.index.union(new_tactical.index)
        full_new_target = (
            current_non_tactical.reindex(all_tix, fill_value=0.0)
            + new_tactical.reindex(all_tix, fill_value=0.0)
        )

        # Persist so _latest_weights() and the daily carry-forward can read it.
        _w_sum = full_new_target.sum()
        _target_normalised = full_new_target / _w_sum if _w_sum > 0 else full_new_target
        store.write(
            _target_normalised.rename("weight").to_frame().assign(as_of=as_of),
            key="portfolio_weights",
        )

        buffered = apply_cost_buffer(
            full_new_target, current_w, buffer_bps=settings.rebalance_buffer_bps
        )
        tc_df = estimate_transaction_costs(current_w, buffered, portfolio_nav=10_000_000)
        tc_sum = total_rebalance_cost(tc_df, 10_000_000)

        trades_out = tc_df[tc_df["trade_direction"] != "FLAT"][
            ["trade_direction", "weight_delta", "notional_usd", "tier", "cost_bps"]
        ].reset_index()
        bundle.set_trades(trades_out)
        bundle.add_note(
            f"Tactical re-weight: {tc_sum['n_trades']} trades, "
            f"{tc_sum['total_cost_bps']:.1f} bps estimated TC."
        )
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "Tactical sleeve", "error": str(exc)})
        bundle.set_trades(pd.DataFrame())

    # ── IB target output ──────────────────────────────────────────────────────
    try:
        from mining_quant.output.ib_target_writer import write_ib_outputs
        _target_w = store.read("portfolio_weights")["weight"]
        _ib_paths = write_ib_outputs(
            weights=_target_w,
            output_dir=settings.mine_output_dir,
            as_of_date=as_of.date(),
            benchmark_weights=shadow_w,
            weights_prev=current_w,
            health_flag="OK",
        )
        bundle.add_note(f"IB target written: {_ib_paths['target'].name}")
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "IB target writer", "error": str(exc)})

    # ── Step 8: Cycle corroboration panel ────────────────────────────────────
    try:
        from mining_quant.cycle.cycle_signals import (
            lme_inventory_signal,
            pmi_signal,
        )
        corr_rows = []
        macro_df = data.get("macro", pd.DataFrame())
        if not macro_df.empty:
            if "pmi" in macro_df.columns:
                pmi_z = macro_df["pmi"].dropna()
                if not pmi_z.empty:
                    corr_rows.append({
                        "signal": "PMI",
                        "current": round(float(pmi_z.iloc[-1]), 2),
                        "zscore": None,
                        "direction": "expansion" if float(pmi_z.iloc[-1]) >= 50 else "contraction",
                        "notes": "Informational only — not classifier input"
                    })

        # Add LME / SHFE inventory rows to the corroboration panel.
        for inv_key, label in (("lme_inventories", "LME"), ("shfe_inventories", "SHFE")):
            try:
                inv_df = store.read(inv_key)
                if not inv_df.empty:
                    latest = inv_df.sort_values("date").groupby("metal").last()
                    for metal, row in latest.iterrows():
                        corr_rows.append({
                            "signal":    f"{label} {metal} stocks (tonnes)",
                            "current":   round(float(row["stocks_tonnes"]), 0),
                            "zscore":    None,
                            "direction": "informational",
                            "notes":     "Informational only — not classifier input",
                        })
            except FileNotFoundError:
                pass
        bundle.add_table(
            "cycle_corroboration",
            pd.DataFrame(corr_rows) if corr_rows else pd.DataFrame(
                columns=["signal", "current", "zscore", "direction", "notes"]
            ),
        )
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "Corroboration", "error": str(exc)})
        bundle.add_table("cycle_corroboration", pd.DataFrame(
            columns=["signal", "current", "zscore", "direction", "notes"]
        ))

    # ── Step 9: Risk snapshot ─────────────────────────────────────────────────
    try:
        from mining_quant.reporting.risk_report import (
            compute_commodity_concentration, compute_portfolio_var,
        )
        current_w = _latest_weights(store, tickers)

        conc = compute_commodity_concentration(current_w, commodity_map)
        bundle.add_table("commodity_concentration", conc.reset_index().rename(
            columns={"index": "commodity", 0: "weight"}
        ))

        prices_wide_r = data.get("prices")
        if prices_wide_r is not None and not prices_wide_r.empty:
            ret = prices_wide_r.pct_change().dropna()
            var_95 = compute_portfolio_var(current_w, ret, confidence=0.95)
            bundle.add_note(f"Portfolio 1d VaR (95%): {var_95:.2%}.")
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "Risk snapshot", "error": str(exc)})

    # ── Step 10: Revision-jump alerts ─────────────────────────────────────────
    if current_estimates is not None and prior_estimates is not None:
        try:
            from mining_quant.reporting.alert_engine import AlertEngine
            ae = AlertEngine(revision_jump_threshold=0.03)
            rev_alerts = ae.check_revisions(current_estimates, prior_estimates)
            for a in rev_alerts:
                bundle.add_alert("revision_jump", {"message": a["message"]})
            bundle.add_note(f"Revision alerts: {len(rev_alerts)}.")
        except Exception as exc:
            bundle.add_alert("step_failure", {"step": "Revision alerts", "error": str(exc)})

    # ── Step 11: Soft-signal analysis (Phase 3) ──────────────────────────────
    if getattr(settings, "anthropic_api_key", ""):
        try:
            from mining_quant.ingestion.news_collector import NewsCollector
            from mining_quant.ingestion.soft_signal_analyzer import SoftSignalAnalyzer

            company_names = {u["ticker"]: u.get("name", u["ticker"]) for u in universe}
            nc = NewsCollector(
                raw_dir=settings.data_raw_dir,
                tickers=tickers,
                company_names=company_names,
                newsapi_key=getattr(settings, "newsapi_key", ""),
                twitter_bearer_token=getattr(settings, "twitter_bearer_token", ""),
                reddit_client_id=getattr(settings, "reddit_client_id", ""),
                reddit_client_secret=getattr(settings, "reddit_client_secret", ""),
            )
            news_items = nc.run()
            bundle.add_note(f"News collector: {len(news_items)} items.")

            reports_dir = settings.data_processed_dir.parent.parent / "reports"
            sa = SoftSignalAnalyzer(
                api_key=settings.anthropic_api_key,
                reports_dir=reports_dir,
                raw_dir=settings.data_raw_dir,
                tickers=tickers,
                company_names=company_names,
            )
            soft_report = sa.run(as_of=as_of.to_pydatetime())
            bundle.add_note("Soft-signal brief generated.")
            # Embed the soft-signal brief as a named table attachment.
            import pandas as _pd
            bundle.add_table(
                "soft_signals",
                _pd.DataFrame([{"report": soft_report}]),
            )
        except Exception as exc:
            bundle.add_alert("step_failure", {"step": "Soft signals", "error": str(exc)})

    # ── Step 12: Staleness ────────────────────────────────────────────────────
    check_staleness(bundle, settings.data_processed_dir)


def main() -> int:
    """Entry point: ``python -m mining_quant.jobs.weekly``."""
    return run_job("weekly", _logic)


if __name__ == "__main__":
    sys.exit(main())
