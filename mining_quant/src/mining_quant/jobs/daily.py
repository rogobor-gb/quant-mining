"""
Daily job — weekdays 05:30 local.

Steps (spec §8.1):
    1. Business-day gate (handled by run_job).
    2. Pull universe OHLCV + commodity prices via yfinance.
    3. Pull / refresh FRED macro series (if key configured).
    4. Classify 2D commodity cycle regime (level × trend).
    5. Refresh Momentum factor score.
    6. Recompute composite score with current regime weights.
    7. Flag large moves (>±5 %) and EPS revision jumps (>±3 %).
    8. Run staleness gates.
    9. Write daily report bundle.

Invocation::

    python -m mining_quant.jobs.daily

Output: ``reports/daily/{YYYY-MM-DD}/{summary.md, payload.json, tables/*.csv}``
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

from ._common import check_staleness, load_universe, run_job

# Per spec §8.3: ±15% for single names; ±5% for the commodity basket.
SINGLE_NAME_MOVE_THRESHOLD = 0.15   # ±15 %
BASKET_MOVE_THRESHOLD      = 0.05   # ±5 %
REVISION_JUMP_THRESHOLD    = 0.03   # ±3 %


def _logic(bundle: ReportBundle, settings: Settings) -> None:
    """Daily job body (spec §8.1).

    Parameters
    ----------
    bundle : ReportBundle
    settings : Settings
    """
    as_of = pd.Timestamp.now()

    store = ParquetStore(settings.data_processed_dir)
    engine = get_engine(settings.db_path)
    audit  = AuditLog(engine)

    universe     = load_universe(settings)
    tickers      = [u["ticker"] for u in universe]
    commodity_map = {u["ticker"]: u.get("primary_commodity", "") for u in universe}
    bundle.add_note(f"Universe: {len(tickers)} names.")

    # ── Step 1: Pull OHLCV + commodity prices ─────────────────────────────────
    try:
        from mining_quant.ingestion.market_data import MarketDataIngestor
        mkt = MarketDataIngestor(store=store, audit_log=audit)
        prices_df = mkt.run(tickers=tickers, start_date="2015-01-01")
        n_tickers = (
            len(prices_df.index.get_level_values("ticker").unique())
            if isinstance(prices_df.index, pd.MultiIndex)
            else 0
        )
        bundle.add_note(f"OHLCV updated: {n_tickers} tickers.")
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "OHLCV pull", "error": str(exc)})

    try:
        from mining_quant.ingestion.commodity_loader import CommodityLoader
        comm_loader = CommodityLoader(
            store=store, audit_log=audit,
            raw_dir=settings.data_raw_dir,
        )
        comm_df = comm_loader.run(start_date="2015-01-01")
        bundle.add_note(f"Commodity prices updated: {comm_df.shape[1]} series.")
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "Commodity pull", "error": str(exc)})

    # ── Step 1b: Alpha Vantage OVERVIEW (rotating batch, up to 25/day) ──────
    if settings.alpha_vantage_api_key:
        try:
            from mining_quant.ingestion.alpha_vantage_loader import AlphaVantageLoader
            av = AlphaVantageLoader(
                store=store,
                audit_log=audit,
                api_key=settings.alpha_vantage_api_key,
                raw_dir=settings.data_raw_dir,
                daily_limit=settings.alpha_vantage_daily_limit,
            )
            av_df = av.run(tickers=tickers)
            bundle.add_note(
                f"Alpha Vantage OVERVIEW: {len(av_df)} tickers refreshed today."
            )
        except Exception as exc:
            bundle.add_alert("step_failure", {"step": "Alpha Vantage", "error": str(exc)})

    # ── Step 2: FRED macro (skipped if no key) ────────────────────────────────
    if settings.fred_api_key:
        try:
            from mining_quant.ingestion.macro_loader import MacroLoader
            macro = MacroLoader(
                store=store, audit_log=audit,
                fred_api_key=settings.fred_api_key,
            )
            macro_df = macro.run(start_date="2015-01-01")
            bundle.add_note(f"Macro series updated: {len(macro_df)} rows.")
        except Exception as exc:
            bundle.add_alert("step_failure", {"step": "FRED macro", "error": str(exc)})

    # ── Step 3: 2D regime classification ──────────────────────────────────────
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
        bundle.add_note(
            f"Regime: {regime.phase} | "
            f"level={regime.level_bucket} (z={regime.level_z:.3f}) | "
            f"trend={regime.trend_bucket} ({regime.trend_value:.3f}) | "
            f"α={regime.alpha:.2f} β={regime.beta:.2f} γ={regime.gamma:.2f}"
        )

        # ── Persist regime history and derive confirmed phase ─────────────
        from mining_quant.cycle.cycle_classifier import confirm_phase as _confirm_phase
        try:
            regime_hist = store.read("regime")
        except FileNotFoundError:
            regime_hist = pd.DataFrame(columns=[
                "date", "phase", "level_bucket", "trend_bucket",
                "level_z", "trend_value", "alpha", "beta", "gamma",
            ])
        new_row = pd.DataFrame([{
            "date": as_of.date(),
            "phase": regime.phase,
            "level_bucket": regime.level_bucket,
            "trend_bucket": regime.trend_bucket,
            "level_z": regime.level_z,
            "trend_value": regime.trend_value,
            "alpha": regime.alpha,
            "beta": regime.beta,
            "gamma": regime.gamma,
        }])
        regime_hist = pd.concat([regime_hist, new_row], ignore_index=True)
        regime_hist["date"] = pd.to_datetime(regime_hist["date"])
        regime_hist = regime_hist.drop_duplicates(subset=["date"], keep="last")
        regime_hist = regime_hist.sort_values("date").reset_index(drop=True)
        store.write(regime_hist, key="regime")

        confirmed = _confirm_phase(regime_hist, min_days=5)
        bundle.add_note(
            f"Regime confirmed phase: {confirmed} "
            f"(raw: {regime.phase}; history rows: {len(regime_hist)})"
        )
        # Override the live regime phase with the confirmed phase so all downstream
        # allocation uses the debounced value; raw phase is logged above.
        from dataclasses import replace as _dc_replace
        regime = _dc_replace(regime, phase=confirmed)
        bundle.set_regime(
            phase=confirmed,
            level_bucket=regime.level_bucket,
            trend_bucket=regime.trend_bucket,
            level_z=regime.level_z,
            trend_value=regime.trend_value,
            alpha=regime.alpha,
            beta=regime.beta,
            gamma=regime.gamma,
        )
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "Regime classify", "error": str(exc)})
        bundle.set_regime(
            phase="mid_upcycle", level_bucket="mid", trend_bucket="flat",
            level_z=0.0, trend_value=0.0,
            alpha=settings.default_alpha,
            beta=settings.default_beta,
            gamma=settings.default_gamma,
        )

    # ── Step 4: Momentum factor ────────────────────────────────────────────────
    composite_df = pd.DataFrame()
    momentum_scores = pd.Series(dtype=float)
    try:
        prices_wide = store.read("prices")
        if isinstance(prices_wide.index, pd.MultiIndex):
            prices_wide = prices_wide["adj_close"].unstack(level="ticker")

        data: dict = {
            "prices":           prices_wide,
            "commodity_prices": store.read("commodity_prices"),
            "commodity_map":    commodity_map,
        }
        try:
            data["macro"] = store.read("macro")
        except FileNotFoundError:
            pass
        try:
            data["fmp_fundamentals"] = store.read("fmp_fundamentals")
        except FileNotFoundError:
            pass

        data["universe"] = [
            {"ticker": t, "primary_commodity": commodity_map.get(t, "")}
            for t in tickers
        ]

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

        from mining_quant.factors.momentum_factor import MomentumFactor
        mf = MomentumFactor(universe=tickers)
        momentum_scores = mf.score(data, as_of)
        bundle.add_note(
            f"Momentum: {momentum_scores.notna().sum()}/{len(tickers)} "
            f"tickers scored (coverage_ok={mf.last_coverage_ok})."
        )
        bundle.set_coverage(
            quality=0.0,
            value=0.0,
            momentum=mf.last_coverage_ratio,
        )
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "Momentum factor", "error": str(exc)})
        bundle.set_coverage(quality=0.0, value=0.0, momentum=0.0)

    # ── Step 5: Composite (momentum only; daily cadence) ──────────────────────
    try:
        from mining_quant.factors.composite_score import CompositeScoreEngine
        from mining_quant.factors.quality_factor import QualityFactor
        from mining_quant.factors.value_factor import ValueFactor
        from mining_quant.factors.momentum_factor import MomentumFactor as _MF

        # Use daily-available data only; quality / value return all-NaN on missing data.
        qf = QualityFactor(universe=tickers)
        vf = ValueFactor(universe=tickers)
        mf2 = _MF(universe=tickers)
        engine_cse = CompositeScoreEngine(qf, vf, mf2)

        phase = regime.phase if regime is not None else "mid_upcycle"
        try:
            prior_comp = store.read("composite")["composite"]
        except Exception:
            prior_comp = None
        composite_df = engine_cse.compute(data, phase, as_of, prior_composite=prior_comp)
        composite_scores = composite_df["composite"].dropna().sort_values(ascending=False)

        top10 = composite_df.nlargest(10, "composite")[["quality","value","momentum","composite"]].reset_index()
        bot10 = composite_df.nsmallest(10, "composite")[["quality","value","momentum","composite"]].reset_index()
        top10.insert(1, "commodity", top10["ticker"].map(commodity_map))
        bot10.insert(1, "commodity", bot10["ticker"].map(commodity_map))

        bundle.add_table("top_composite",    top10)
        bundle.add_table("bottom_composite", bot10)
        bundle.add_note(
            f"Composite scored: {composite_df['composite'].notna().sum()} tickers."
        )
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "Composite score", "error": str(exc)})
        bundle.add_table("top_composite",    pd.DataFrame())
        bundle.add_table("bottom_composite", pd.DataFrame())

    # ── Step 6: Alerts ────────────────────────────────────────────────────────
    try:
        from mining_quant.reporting.alert_engine import AlertEngine
        alert_engine = AlertEngine(
            large_move_threshold=SINGLE_NAME_MOVE_THRESHOLD,
            revision_jump_threshold=REVISION_JUMP_THRESHOLD,
        )

        prices_raw = store.read("prices")
        if isinstance(prices_raw.index, pd.MultiIndex):
            prices_wide_chk = prices_raw["adj_close"].unstack(level="ticker")
        else:
            prices_wide_chk = prices_raw

        move_alerts = alert_engine.check_large_moves(prices_wide_chk, as_of_date=as_of)
        for a in move_alerts:
            bundle.add_alert("large_move", {"message": a["message"], "severity": a["severity"]})

        bundle.add_note(f"Alert engine: {len(move_alerts)} large-move alert(s).")
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "Alert engine", "error": str(exc)})

    # ── Step 7: Staleness ─────────────────────────────────────────────────────
    check_staleness(bundle, settings.data_processed_dir)

    # ── IB target carry-forward ───────────────────────────────────────────────
    # The weekly job computes and persists fresh weights; daily just re-emits
    # them with today's date so the tracker always finds a current-dated file.
    try:
        from mining_quant.output.ib_target_writer import (
            _MODEL_VERSION,
            append_model_diag,
            write_daily_target,
        )
        from mining_quant.jobs._common import _business_days_between

        _pw_df = store.read("portfolio_weights")
        _target_w = _pw_df["weight"]
        _age = (
            _business_days_between(_pw_df["as_of"].max().date(), as_of.date())
            if "as_of" in _pw_df.columns
            else 99
        )
        _health = "STALE" if _age > 5 else "OK"
        write_daily_target(
            _target_w,
            settings.mine_output_dir,
            as_of_date=as_of.date(),
            model_version=_MODEL_VERSION,
            health_flag=_health,
            note="carry-forward from weekly" if _age > 0 else "",
        )
        append_model_diag(
            settings.mine_output_dir,
            as_of_date=as_of.date(),
            model_version=_MODEL_VERSION,
            n_names=int((_target_w > 0).sum()),
            weights_curr=_target_w,
            health_flag=_health,
            note="daily carry-forward",
        )
        bundle.add_note(
            f"IB target carry-forward written (weights age: {_age} biz days, "
            f"health: {_health})."
        )
    except Exception as exc:
        bundle.add_alert("step_failure", {"step": "IB daily carry-forward", "error": str(exc)})


def main() -> int:
    """Entry point: ``python -m mining_quant.jobs.daily``."""
    return run_job("daily", _logic)


if __name__ == "__main__":
    sys.exit(main())
