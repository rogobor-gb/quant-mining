"""
Scheduled job entry points for the mining-quant system.

Each job is invoked by Windows Task Scheduler via
``python -m mining_quant.jobs.{daily|weekly|monthly|quarterly}``.

Jobs share a common lifecycle:

1. Check business-day / trading-calendar gate; exit early on holidays.
2. Load configuration, universe, and the prior run's outputs (if any).
3. Pull and/or refresh data sources via ingestion loaders.
4. Run the stage(s) specific to the frequency (§8 of the spec).
5. Emit a Claude-Cowork-compatible report bundle
   (summary.md + payload.json + CSV tables).
6. Record an audit entry with inputs, outputs, and duration.

See ``mining_quant.utils.report_writer.ReportBundle`` for the output
contract.
"""
