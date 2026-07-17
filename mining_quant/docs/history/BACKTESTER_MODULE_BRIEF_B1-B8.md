# Backtester Module Brief — `mining_quant.backtest`

**Audience:** an autonomous coding agent with write access to the repository.
**Goal:** build a point-in-time **walk-forward backtester** that (a) measures whether the strategy has
real edge before any capital is committed, and (b) resolves the ten `TODO(strategy-review)` calibration
items honestly, on held-out data.

**Design philosophy: replay, don't re-implement.** A backtest here is the existing jobs run on a loop
over historical `as_of` dates, reading only point-in-time data. The PIT machinery already exists
(`ParquetStore.read(key, as_of_date=...)`, `publication_date` filtering in the loaders, the factors'
`as_of` filtering). The backtester is a thin driver around `RebalanceEngine`, plus an analytics layer.
**Do not rebuild the strategy logic inside the backtester** — call the real engine, so the backtest
tests the code that will actually trade.

**Prerequisites.** This brief assumes `ALPHA_FIX_BRIEF_A1-A5.md` has landed. Backtesting before A1–A3
measures a strategy whose benchmark tilt is a no-op (A1) and whose vol is half-target (A2) — i.e. not
the documented strategy. If A1–A5 are not yet done, the agent should stop and flag this.

**No heavy framework.** Pure `pandas`/`numpy` + the existing modules. `scipy.stats.spearmanr` for rank
correlation; optionally `statsmodels` for Newey–West t-stats. Do **not** introduce vectorbt/zipline/bt
— they add constraint without value for a 34-name monthly strategy.

**Conventions for the agent**
- New package: `src/mining_quant/backtest/`. Paths below are within it unless noted.
- PEP 8; NumPy-style docstrings; show the formula in the docstring where one applies.
- One commit per task (`feat(B3): factor IC and breadth analysis`).
- A task is done only when its acceptance criteria pass under `pytest`. Add a test per task.
- Methodology choices marked `DECIDE` have a stated default; implement it and leave a comment. Do not
  invent strategy behaviour — when in doubt, call the real engine and measure.

---

## The decisive principle: measure edge before measuring returns

With ~34 names clustered into a handful of commodity bets, an attractive equity curve over one or two
cycles is almost always luck. The honest gate is the **fundamental law of active management**:

$$\text{IR} \approx \text{IC} \cdot \sqrt{\text{breadth}}$$

where IC is the cross-sectional information coefficient (rank correlation of factor score to forward
return) and breadth is the number of *independent* bets per year. **B3 computes this first** because it
is cheap (needs only factor scores + forward returns, not the full replay) and decisive: if the blended
composite IC is near zero, or the implied IR ceiling is far below the manual's 0.3–0.6 target, the
engineering effort is not justified and the project should stop or pivot before B4–B8.

---

## Execution order

```
B1  Backtest config + date grid                     (foundation)
B2  Point-in-time data harness + look-ahead guards   (foundation — the integrity layer)
B3  Factor IC + breadth analysis                     ★ GATING — run and read before continuing
B4  PIT replay loop (drives the real RebalanceEngine)
B5  Return accounting (drift + transaction-cost netting)
B6  Walk-forward parameter resolution (the ten TODOs)
B7  Survivorship + robustness audit                  (honesty layer)
B8  Backtest report
```

B3 depends only on B1+B2. Implement B1, B2, B3, then **pause and inspect B3's output** before building
the replay. The cross-cutting gate at the end defines "backtester complete."

---

## B1 — Backtest configuration + date grid

**File:** `config.py`.

**Objective.** A single typed config object and a date-grid generator, so every downstream module shares
one source of truth for the test window, rebalance cadence, and cost assumptions.

**Design.**

```python
@dataclass(frozen=True)
class BacktestConfig:
    """Configuration for a walk-forward backtest run.

    Parameters
    ----------
    start, end : pd.Timestamp
        Backtest window bounds.
    rebalance : {"monthly", "weekly"}
        Core cadence. Monthly drives run_monthly_rebalance; weekly adds the
        tactical re-weight between month-ends.
    forward_horizon_days : int
        Forward-return horizon for IC (default 21 ≈ 1 month).
    initial_train_end : pd.Timestamp
        End of the initial training window for walk-forward parameter fitting
        (e.g. 2019-12-31). Nothing before this is ever used out-of-sample.
    oos_step_months : int
        Walk-forward roll step. Default 3 (quarterly re-fit).
    portfolio_nav : float
        Notional NAV for transaction-cost scaling. Default 1_000_000.
    benchmark : {"shadow", "equal_weight"}
        Benchmark for IR/attribution. "shadow" uses the ETF blend if
        etf_holdings history exists; else falls back to equal_weight.
    risk_free_rate : float
        Annual RFR for Sharpe. Default 0.05.
    """
```

Provide `make_date_grid(config) -> pd.DatetimeIndex` returning business month-ends (and week-ends if
weekly) within `[start, end]`, intersected with available price dates.

**Acceptance.** `make_date_grid` returns only business days within bounds; monthly grid has one date per
month; the grid is a subset of the price index. Unit-tested.

---

## B2 — Point-in-time data harness + look-ahead guards  ★ integrity layer

**File:** `pit_harness.py`.
**Wraps:** `utils/parquet_store.ParquetStore`, `utils/pit.PITView`.

**Objective.** Guarantee that at backtest date `t`, **no** data published after `t` is visible. This is
the single most important property of the whole module — a look-ahead leak makes every downstream number
a lie. The harness centralises PIT reads and provides an assertion mode that *fails loudly* on any leak.

**Design.**
- `PITHarness(store, strict=True)` exposes `read(key, as_of)` that delegates to
  `store.read(key, as_of_date=as_of)` (which already selects the latest snapshot written ≤ `as_of`).
- For frames carrying `publication_date` (fundamentals, revisions), additionally filter rows to
  `publication_date <= as_of`. For `report_date`-only frames, filter `report_date <= as_of`.
- In `strict=True`, after every read, **assert** no surviving row violates the cutoff; raise
  `LookAheadError` if it does. Backtests run strict; production reads do not.
- Critical PIT subtleties to handle explicitly (comment each):
  - **`mid_cycle_prices`** must use the *vintage available at `t`*, not today's — a 15-yr rolling median
    recomputed with future data is a classic leak. `store.read("mid_cycle_prices", as_of_date=t)` gives
    the right vintage **only if** historical vintages were written; if the seed wrote a single
    full-history frame, the harness must instead recompute the rolling median using data ≤ `t`. `DECIDE`:
    default to recomputing the rolling median from `commodity_prices ≤ t` inside the harness, which is
    leak-proof regardless of how the seed was written. Document this.
  - **Snapshot timestamp vs. content date.** `ParquetStore` orders by *write* time, not content date. In
    a backtest the store is seeded once with full history, so a single snapshot contains all dates; the
    harness must filter by *content* date (the frame's own date/report_date/publication_date), never rely
    on the file timestamp. State this prominently — it is the easiest mistake to make.

**Acceptance.**
- Injecting a row with `publication_date = t + 1 day` and reading at `t` raises `LookAheadError` in strict
  mode and is excluded in non-strict mode. Unit-tested.
- `mid_cycle_prices` at `t` equals the rolling median computed from commodity prices ≤ `t`, and is
  unaffected by appending future commodity prices. Unit-tested (the decisive leak test).
- A reads-by-content-date test confirms filtering ignores file write time.

---

## B3 — Factor IC + breadth analysis  ★ GATING

**File:** `factor_eval.py`.
**Reuses:** the factor classes (`factors/*`), `PITHarness`, `metrics/assemble.py`.

**Objective.** Quantify each factor's predictive power and the strategy's achievable IR ceiling — the
go/no-go evidence — **without** running the full portfolio replay.

**Design / formulas.**

For each factor F ∈ {Quality, Value, Momentum, Composite} and each grid date `t`:
1. Score the cross-section at `t` using PIT data (call the real factor `.score(data, t)`).
2. Compute forward return per name over `[t, t + h]` (h = `forward_horizon_days`), from adjusted close.
3. **IC(t)** = Spearman rank correlation between scores and forward returns across names with both.

Aggregate:
- **Mean IC**, **IC volatility**, **IC IR** = mean(IC) / std(IC), and a **t-stat** on mean IC. Because
  monthly rebalances with a 21-day horizon are *non-overlapping*, a plain t-stat is valid; if `h` >
  step, use **Newey–West** (lag = overlap) — implement the NW correction and comment why.
- **Regime-conditional IC**: mean IC within each cycle phase (uses `CycleClassifier.classify_history`).
  The manual claims momentum leads in early upcycle, quality in downcycle — this is where that is tested.
- **Hit rate**: fraction of dates with IC > 0.

**Breadth.** Raw N = 34 overstates independence because names cluster by commodity. Estimate effective
breadth conservatively two ways and report both:
- **Commodity-cluster proxy**: `BR ≈ n_commodities × rebalances_per_year` (conservative lower bound).
- **Correlation-adjusted**: `BR_eff = (Σλ_i)² / Σλ_i²` from the eigenvalues λ of the name return
  correlation matrix (participation ratio), × rebalances_per_year.

**Fundamental law.** Report the implied ceiling `IR ≈ IC · √BR` for both breadth estimates, against the
manual's 0.3–0.6 target. Add a plain-language verdict line.

**Quality-coverage caveat (mandatory).** Quality can only be evaluated where real AISC/reserve data
exists. Compute and report Quality IC **only over the covered sub-period**, and Value+Momentum over the
full window, clearly separated. Never present a short-history Quality IC as a full-period result.

**Acceptance.**
- A synthetic factor equal to forward return ranks → IC ≈ 1; a random factor → IC ≈ 0 with a wide CI.
  Unit-tested.
- Breadth on a known block-correlation structure matches the participation-ratio formula. Unit-tested.
- The module emits a one-screen summary: per-factor mean IC, IC-IR, t-stat, regime-conditional IC, both
  breadth estimates, implied IR ceiling, and the covered-period note for Quality.

---

## B4 — PIT replay loop

**File:** `engine.py`.
**Drives:** `execution/rebalance_engine.RebalanceEngine` (do not reimplement it).

**Objective.** Walk the date grid, calling the real engine at each rebalance date with PIT data, and
collect the target-weight panel and per-rebalance trade/cost records.

**Design.**
- `WalkForwardBacktester(config, store, universe, commodity_map)`.
- Seed the engine to read through the `PITHarness` (inject the harness, or pass `as_of` to every
  `store.read`). Confirm the engine's `_load_data` honours `as_of_date` — it already does
  (`rebalance_engine.py` ≈ 322–333); verify in a test.
- Loop:
  ```
  current_w = empty (or equal-weight on first rebalance)
  for t in grid:
      orders, summary = engine.run_monthly_rebalance(t, current_w)   # PIT reads inside
      target_w = current_w (+) orders.weight_delta                    # apply the diff
      record(t, target_w, summary["tc"], summary["cycle_phase"], summary["coverage"])
      current_w = target_w
  ```
- For a weekly config, interleave `run_daily_rebalance` (tactical) between month-ends, holding core/hedge.
- Persist the weight panel and a per-rebalance log (phase, coverage, TC bps, violations).

**Acceptance.**
- Against a small synthetic seeded store, the loop completes, produces a weight panel with one row per
  rebalance date, and every row sums to the intended gross. Unit-tested.
- A leak test: corrupt a future fundamental row, run strict; the backtest raises `LookAheadError`
  (proves the loop reads PIT, not whole-history).

---

## B5 — Return accounting (drift + transaction-cost netting)

**File:** `returns.py`.
**Reuses:** `reporting/performance.PerformanceAnalytics.compute_returns`.

**Objective.** Turn the rebalance-date weight panel into a daily, net-of-cost return series, handling
intra-period weight drift correctly.

**Design / formulas.**
- **Weight drift.** Between rebalances, held weights drift with prices. Forward-fill the rebalance
  weights onto the **daily** price grid, then let `PerformanceAnalytics.compute_returns(weights_daily,
  prices)` do the accounting — note it uses `weights.shift(1)` (`performance.py` ≈ 74), so weights must
  already be on the daily grid and represent *start-of-day* holdings. `DECIDE`: default to
  forward-filling the target weights (buy-and-hold drift between rebalances), which is the standard and
  matches `compute_returns`'s assumption. Document that this assumes no intra-period trading.
- **Transaction-cost netting.** At each rebalance date, deduct the cost the model already estimated
  (`summary["tc"]["total_cost_bps"]`, from `transaction_cost.total_rebalance_cost`) from that day's
  portfolio return: `r_net(t) = r_gross(t) − total_cost_bps(t)/10_000`. Costs hit only on rebalance days.
- Output: `gross_daily`, `net_daily`, and the cumulative net curve.

**Acceptance.**
- A synthetic two-asset world with known prices and one rebalance: the computed net period return matches
  a hand calculation including drift and the deducted TC, to 1e-9. Unit-tested.
- Net return ≤ gross return on every rebalance day; equal on non-rebalance days. Unit-tested.

---

## B6 — Walk-forward parameter resolution (the ten TODOs)

**File:** `walk_forward.py`.

**Objective.** Resolve the ten `TODO(strategy-review)` items on **held-out** data, with discipline that
respects how few cycles and names this strategy has.

**The overfitting hazard is the main risk here.** With ~2 cycles in 2015–2026 and ~6 effective bets,
jointly grid-searching ten parameters will fit noise. Mandatory disciplines:
- **Walk-forward only.** Fit on `[start, t]`, evaluate on `(t, t + oos_step]`, roll. Nothing is selected
  on data it is later scored on. Reuse the `PITHarness` so the fit itself cannot peek.
- **Wide grids, robustness over peak.** Prefer the centre of a flat performance region to the argmax.
- **Reject fragile fits.** For every fitted parameter, report in-sample vs out-of-sample metric; if
  `OOS < 0.5 × IS`, **reject** the fit and keep the conservative prior.
- **Resolve in priority tiers, not jointly.** Most items are evaluated by IC robustness or a single
  1-D sweep, not a joint search.

Per-item evaluation (each returns a recommended value + IS/OOS evidence):

| TODO item | Source | Metric to compute |
|---|---|---|
| Mid-cycle EBITDA proxy | P0-4 | Value-factor IC under 3 proxies (spot-ratio / trailing-avg / price-deck); pick the most IC-robust |
| Momentum component weights | P2-14 | Per-component IC, pooled and regime-conditional; weight by realised IC, not the hard-coded 40/30/20/10 |
| Weekly tactical buffer | P1-8 | 1-D sweep 0→200 bp of net-of-cost IR vs turnover; pick high end of flat region |
| Trend-band σ multiplier | P2-16 | Regime-flip frequency + forward-commodity-return predictiveness; minimise flipping subject to predictiveness |
| Cycle-phase confusion matrix | P1-7 | Classified phase × sign of forward commodity return — a *validation output*, not a tuned param |
| `lam` (active-tilt strength) | A1 | Active-return IC vs the benchmark blend; pick the IC-maximising `lam` on IS, confirm OOS |
| Hedge tilt | A3/A5 | Realised hedge-sleeve contribution to net return and to drawdown reduction |
| Exploration premium | A4 | P/NAV ranking stability with premium = 0 vs resource-ratio-scaled |
| Tactical sizing transform | A5 | Net IR under risk-parity vs softmax vs z-weight sizing |
| Streaming comparability | A4 | Streamer rank stability across GEO-DCF vs revenue-multiple branches |

**Acceptance.**
- A leak test: assert no `(t, t+oos_step]` data enters a fit ending at `t`. Unit-tested.
- For each item, the module emits a recommended value, the IS and OOS metric, and a `REJECTED — kept
  prior` flag where OOS degradation exceeds the threshold.
- The confusion matrix is produced and rendered.

---

## B7 — Survivorship + robustness audit  ★ honesty layer

**File:** `audit.py`.

**Objective.** Quantify and disclose the biases that flatter every long-only equity backtest, so the
headline numbers are read with the right discount. **Not optional** — for capital deployed on these
signals, the failure mode is believing an inflated backtest.

**Checks.**
- **Survivorship bias.** `universe.yaml` is *today's* survivors; the data guide already notes a delisted
  name (WMCK.AX). Backtesting today's survivors over history overstates returns. Mitigations, in order of
  preference: (a) reconstruct point-in-time universe membership if any historical constituent data
  exists; (b) at minimum, exclude names that entered the universe after `start`, and **label the entire
  result a "survivorship-biased upper bound."** Report the number of names with full-window history vs
  total.
- **Sample-size / regime-count caveat.** Count distinct cycle phases observed in the window. Two cycles
  is not a statistically meaningful sample for a regime-switching strategy; state this explicitly next to
  any Sharpe/IR.
- **Cost realism.** Re-run the net curve at 1×, 2×, 3× the modelled TC; report IR sensitivity. Thin names
  in a downcycle cost more than the tiered model assumes.
- **Quality-coverage honesty.** Restate B3's caveat at the portfolio level: the full-thesis (Q+V+M)
  result exists only over the fundamentally-covered sub-period.

**Acceptance.** The audit emits a disclosure block with: survivorship status + covered-name count, cycle
count, TC-sensitivity table, and the covered-period boundary. The backtest report (B8) must include this
block verbatim — a results report without it should fail review.

---

## B8 — Backtest report

**File:** `report.py`.
**Reuses:** `PerformanceAnalytics.summary_stats`, `.brinson_attribution`; writes via the existing
`ReportBundle` if convenient.

**Objective.** One coherent report a human can act on, leading with the evidence that decides deployment.

**Structure (in this order — verdict first).**
1. **Verdict.** The fundamental-law ceiling (B3) vs realised OOS IR (B6) vs the manual's 0.3–0.6 target,
   in two or three sentences: does the strategy clear the bar for more than token capital?
2. **The honesty block** (B7) — survivorship status, cycle count, cost sensitivity, covered period.
3. **Factor evidence** (B3) — per-factor IC table, regime-conditional IC, breadth, implied ceiling.
4. **Headline performance** — net-of-cost CAGR, ann. vol, Sharpe, max DD, IR vs benchmark, active share,
   from `summary_stats`. Equity curve and drawdown series.
5. **Attribution** — BHB selection/allocation/interaction by commodity (`brinson_attribution`), to show
   whether returns came from stock selection (the thesis) or commodity allocation (beta).
6. **Parameter resolutions** (B6) — recommended value + IS/OOS + reject flags for all ten items.
7. **Walk-forward stability** — OOS IR per roll window; a strategy whose OOS IR swings wildly is not
   deployable regardless of the full-period number.

**Acceptance.** The report renders end-to-end on a synthetic run; the verdict and honesty block are
present and non-empty; numbers tie out to the underlying series (spot-checked in a test).

---

## Cross-cutting acceptance gate (definition of "backtester complete")

1. **No look-ahead.** The strict-mode leak tests (B2, B4, B6) all pass; corrupting a future row raises.
2. **Edge measured first.** B3 runs standalone and emits the IC/breadth/implied-IR panel before any
   replay is needed.
3. **Replay drives the real engine** — no duplicated strategy logic; a change to `RebalanceEngine` flows
   into the backtest automatically.
4. **Returns are net and drift-correct** — the synthetic two-asset hand-check passes.
5. **Walk-forward is genuinely out-of-sample** — fit/test separation tested; fragile fits are rejected,
   not kept.
6. **The honesty block is mandatory and present** in every report.
7. **Quality is reported only over its covered period**, never as a full-window result.
8. **Test suite green**, with a regression test per task (B1–B8).

---

## Notes for the agent

- Build and **stop after B3.** Print the IC/breadth verdict and surface it before continuing to B4–B8.
  If the composite IC is statistically indistinguishable from zero, or the implied IR ceiling is far
  below 0.3, say so plainly in the commit summary — that finding is more valuable than a finished
  backtester wrapped around a strategy with no edge.
- The point of replaying the real engine is that the backtest stays honest as the code evolves. Resist
  any temptation to "simplify" by re-implementing scoring or sleeve logic inside `backtest/`.
- Every `DECIDE` default is chosen to be leak-proof or conservative. Keep the comment; the strategy
  review will revisit them with the B6 evidence in hand.
- This module produces *evidence for a deployment decision*, not a deployment. The first-steps guide's
  rule stands: token size until the OOS evidence clears the bar.
