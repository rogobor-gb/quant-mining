# mining_quant

A quantamental research system for mining-sector equities: commodity-cycle
regime classification, per-firm factor scoring (quality / value / momentum),
portfolio construction under hard risk limits, and scheduled daily / weekly
/ monthly / quarterly reporting jobs.

See [`DISCLAIMER.md`](DISCLAIMER.md) — this is research software, not
investment advice.

## Status

The codebase completed a consolidation pass (see commit history / `docs/`)
that made the composite score, staleness gates, and the four scheduled jobs
internally consistent with the documented methodology. It has **not** been
backtested end-to-end on a fully validated methodology, and several
methodology choices are still open, marked `# TODO(strategy-review)` in the
source:

- **Mid-cycle EBITDA proxy** (`metrics/assemble.py`) is approximated as
  `ebitda_ttm × (mid_cycle_price / spot_price)`, not a structural DCF
  estimate.
- **Momentum component weights** (`factors/momentum_factor.py`): 12-1 month
  momentum (40%), 1-month reversal (30%), earnings-revision momentum (20%),
  commodity trend (10%) — unverified empirically.
- **Weekly tactical rebalance buffer** (`jobs/weekly.py`) uses a 20 bp
  default; whether that's appropriate relative to the 20 bp daily / 150 bp
  core-sleeve buffers is unconfirmed.
- **Trend-band σ calibration** (`cycle/cycle_classifier.py`): overlapping,
  EMA-smoothed returns depress σ and can bias regime classification; a
  non-overlapping or Newey-West estimator is proposed but not implemented.
- **Per-name weight normalisation** (`factors/composite_score.py`) changes
  cross-sectional rankings relative to a prior global-weight approach; the
  effect hasn't been measured in a backtest.

Treat outputs (regime calls, scores, proposed trades) as research artifacts
under active development, not validated signals.

## Quickstart

```bash
# Python 3.11+ (developed against 3.14)
python -m venv .venv   # or: conda create -n mine python=3.14
source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env
# fill in FRED_API_KEY and FMP_API_KEY at minimum — see .env.example for
# the full list of optional keys and overrides

# optional: enable email delivery of job reports
cp email_config.toml.example email_config.toml
# fill in SMTP credentials, or leave unconfigured — jobs run fine without it,
# email delivery just fails loudly

python -m mining_quant.jobs.daily
```

This should create `reports/daily/<today>/summary.md` and exit 0. If it
fails, fix the error before scheduling anything — jobs are designed to fail
loudly (see `jobs/_common.py` staleness/reconciliation gates) rather than
publish silently-bad output.

Run the test suite:

```bash
pytest
```

## Architecture

- [`docs/strategy_manual.md`](docs/strategy_manual.md) — the strategy
  methodology (commodity-cycle regime, firm-level scoring, allocation,
  transaction costs).
- [`docs/architecture.md`](docs/architecture.md) — soft-information
  ingestion architecture (news/sentiment/LLM extraction layers).
- [`docs/data_guide.md`](docs/data_guide.md) — dataset schemas and
  point-in-time conventions.
- [`SPEC.md`](SPEC.md) — canonical index of `spec §X.X` citations used in
  code comments.
- [`docs/operations/scheduler_setup.md`](docs/operations/scheduler_setup.md)
  — registering the four scheduled jobs (Task Scheduler reference setup;
  adapts to cron/systemd).

## Data

`data/` is gitignored — none of the licensed inputs (Bloomberg, FMP,
yfinance) permit redistribution, and manually-curated proprietary files
(`data/manual/`) aren't published either. See `docs/data_guide.md` for the
schema of each dataset. A synthetic-fixture set for running the pipeline
without licensed data is not yet published (tracked as follow-up work).

## License

MIT, with an additional no-investment-advice disclaimer — see
[`LICENSE`](../LICENSE) and [`DISCLAIMER.md`](DISCLAIMER.md).
