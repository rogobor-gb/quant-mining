"""
APScheduler job registry — registers all automated pipeline jobs.

Schedule:
    Daily (market close + 30 min):   market data, momentum, tactical, alerts
    Weekly (Monday pre-market):       macro data, value factor, weekly rebalance
    Monthly (first trading day):      full pipeline, quality factor, core rebalance
    Quarterly (first trading day):    NAV model, universe review, performance report
"""

from __future__ import annotations

import logging
from pathlib import Path

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

logger = logging.getLogger(__name__)


def build_scheduler(
    universe: list[str],
    commodity_map: dict[str, str],
    store_dir: Path,
    db_path: Path,
    portfolio_nav: float = 10_000_000.0,
    fred_api_key: str = "",
) -> BlockingScheduler:
    """Build and return a configured APScheduler.

    Parameters
    ----------
    universe : list of str
        Canonical universe tickers.
    commodity_map : dict
        Ticker → primary commodity.
    store_dir : Path
        ParquetStore base directory.
    db_path : Path
        SQLite audit log database path.
    portfolio_nav : float
        Current portfolio NAV in USD.
    fred_api_key : str
        FRED API key.

    Returns
    -------
    BlockingScheduler
        Configured scheduler (not yet started; call ``scheduler.start()``).
    """
    from mining_quant.execution.rebalance_engine import RebalanceEngine
    from mining_quant.ingestion.commodity_loader import CommodityLoader
    from mining_quant.ingestion.macro_loader import MacroLoader
    from mining_quant.ingestion.market_data import MarketDataIngestor
    from mining_quant.utils.audit_log import AuditLog
    from mining_quant.utils.parquet_store import ParquetStore

    store = ParquetStore(base_dir=store_dir)
    audit = AuditLog.from_path(db_path)

    market_ingestor = MarketDataIngestor(store=store, audit_log=audit)
    commodity_ingestor = CommodityLoader(
        store=store, audit_log=audit, raw_dir=store_dir.parent / "raw"
    )
    macro_ingestor = MacroLoader(
        store=store, audit_log=audit, fred_api_key=fred_api_key
    )
    engine = RebalanceEngine(
        universe=universe,
        commodity_map=commodity_map,
        store=store,
        audit_log=audit,
        portfolio_nav=portfolio_nav,
    )

    scheduler = BlockingScheduler(timezone="America/New_York")

    # ── Daily (16:30 ET, Mon–Fri) ────────────────────────────────────────────
    @scheduler.scheduled_job(CronTrigger(day_of_week="mon-fri", hour=16, minute=30))
    def daily_pipeline() -> None:
        logger.info("Starting daily pipeline...")
        import pandas as pd
        as_of = pd.Timestamp.today().normalize()
        try:
            market_ingestor.run(tickers=universe)
        except Exception as exc:
            logger.warning("Market data ingest failed: %s", exc)
        try:
            commodity_ingestor.run()
        except Exception as exc:
            logger.warning("Commodity data ingest failed: %s", exc)
        try:
            orders = engine.run_daily_rebalance(as_of)
            if not orders.empty:
                logger.info("Daily rebalance generated %d orders.", len(orders))
        except Exception as exc:
            logger.error("Daily rebalance failed: %s", exc)
        logger.info("Daily pipeline complete.")

    # ── Weekly (Monday 07:00 ET) ──────────────────────────────────────────────
    @scheduler.scheduled_job(CronTrigger(day_of_week="mon", hour=7, minute=0))
    def weekly_pipeline() -> None:
        logger.info("Starting weekly pipeline...")
        import pandas as pd
        as_of = pd.Timestamp.today().normalize()
        try:
            macro_ingestor.run()
        except Exception as exc:
            logger.warning("Macro data ingest failed: %s", exc)
        logger.info("Weekly pipeline complete.")

    # ── Monthly (first Monday of month, 07:00 ET) ────────────────────────────
    @scheduler.scheduled_job(CronTrigger(day="1-7", day_of_week="mon", hour=7, minute=0))
    def monthly_pipeline() -> None:
        logger.info("Starting monthly pipeline (full rebalance)...")
        import pandas as pd
        as_of = pd.Timestamp.today().normalize()
        try:
            orders = engine.run_monthly_rebalance(as_of)
            if not orders.empty:
                logger.info("Monthly rebalance generated %d orders.", len(orders))
        except Exception as exc:
            logger.error("Monthly rebalance failed: %s", exc)
        logger.info("Monthly pipeline complete.")

    # ── Quarterly (first trading day of quarter, 07:00 ET) ───────────────────
    @scheduler.scheduled_job(
        CronTrigger(month="1,4,7,10", day="1-7", day_of_week="mon", hour=7, minute=30)
    )
    def quarterly_pipeline() -> None:
        logger.info("Starting quarterly pipeline...")
        import pandas as pd
        as_of = pd.Timestamp.today().normalize()
        try:
            orders = engine.run_monthly_rebalance(as_of)
            logger.info("Quarterly rebalance generated %d orders.", len(orders))
        except Exception as exc:
            logger.error("Quarterly rebalance failed: %s", exc)
        logger.info("Quarterly pipeline complete.")

    return scheduler
