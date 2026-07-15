# Mining Quantamental System — Technical Specification Index

This file is the canonical reference for `spec §X.X` citations in the codebase.
All section numbers below correspond to topics in `docs/strategy_manual.md` and
`docs/data_guide.md`.  Where the full technical spec (`mining_quantamental_system.md`)
is referenced in code comments, treat this file as the authoritative index until the
full spec is restored.

---

## §3 — Commodity Cycle Regime

See `docs/strategy_manual.md §3 (The Commodity Cycle Regime)` and
`config/cycle_params.yaml`.

- 2D classifier: level × trend → 5 phases
- Anti-whipsaw: phase changes confirmed only after **5 consecutive business days**
  in the new classification (`cycle/cycle_classifier.py: confirm_phase`)
- Weights per phase: see `cycle_params.yaml`

## §4 — Firm-Level Scoring

See `docs/strategy_manual.md §4 (Firm-Level Scoring)`.

### §4.3 — Momentum Factor Components

- 12-1 month price momentum (40%)
- 1-month short-term reversal / negated (30%)
- Earnings revision momentum (20%)
- Commodity trend (10%)

### §4.4 — Composite Score Suppression

When all factors are suppressed, the prior composite is carried forward
(`factors/composite_score.py: CompositeScoreEngine.compute`).

## §5 — Position Allocation

See `docs/strategy_manual.md §5 (Position Allocation)`.

### §5.2 — P/NAV Commodity Drawdown Gate

P/NAV component for a ticker is suppressed when its primary commodity is in
the bottom quintile of its 3-year trailing drawdown
(`factors/value_factor.py: _apply_pnav_drawdown_gate`).

### §5.4 — Transaction Cost Model

Tiered flat-spread model (see `docs/strategy_manual.md §5.4`).
Square-root impact formula is a future option for higher-AUM regimes.

## §7.3 — Hard Portfolio Limits

See `config/portfolio_limits.yaml`.

- Max single name: 9% of NAV
- Max single commodity: 35%
- Max leverage: 1.2×
- Min position: 0.5%

## §8 — Scheduled Jobs

### §8.1 — Daily job

`jobs/daily.py` — price updates, momentum, composite (momentum-weighted daily).

### §8.2 — Weekly job

`jobs/weekly.py` — commodity + macro refresh, regime, value + composite (all three
factors), tactical re-weight.

### §8.3 — Monthly job

`jobs/monthly.py` — FMP fundamentals, factor assembly, full rebalance, attribution,
risk report.

### §8.4 — Phase Confirmation

5-day consecutive business days in new phase before confirming transition.

### §8.5 — Staleness Gates

`jobs/_common.py: STALENESS_GATES_BIZ_DAYS` — max age in business days per artefact:

| Key | Max age |
|---|---|
| prices | 2 biz days |
| macro | 3 biz days |
| commodity_prices | 3 biz days |
| regime | 3 biz days |
| etf_holdings | 45 biz days |
| fundamentals | 120 biz days |
| mid_cycle_prices | 120 biz days |

## §9 — Data Ingestion

### §9.2 — FMP Loader

See `ingestion/fmp_loader.py`. Free tier: 250 calls/day; budget 240.

### §9.3 — PIT Discipline

Publication-date lag defaults: 60 calendar days (quarterly), 90 days (annual).
(`ingestion/fundamental_loader.py`)

### §9.4 — Staleness gates

See §8.5 above.
