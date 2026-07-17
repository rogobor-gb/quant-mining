# Consolidation Agent Brief — `mining_quant`

**Audience:** an autonomous coding agent (e.g. Claude Code) with write access to the
full repository.
**Goal:** bring the system to a *consolidated, internally consistent* state in which the
composite score reflects the documented thesis (Quality + Value + Momentum, cycle-weighted),
the safety/staleness machinery actually functions, and the four scheduled jobs are mutually
consistent. This brief does **not** change the strategy or add a backtest — those follow in a
later phase.

**Scope boundary:** this brief covers correctness and wiring only. Do **not** alter the
mathematical definition of any factor, the regime grid, the sleeve risk budgets, or the
hard limits except where a fix is explicitly specified below. Where a methodology choice is
debatable (flagged `DISCUSS`), implement the conservative fix and leave a `# TODO(strategy-review)`
marker rather than redesigning.

**Conventions for the agent**
- All file paths below are repository-relative to the package root (the directory the flattened
  review files map to; in the live tree this is `src/mining_quant/...`). Line numbers refer to the
  versions reviewed and may have drifted by ±a few lines — match on the quoted code, not the number.
- Every change must keep functions PEP 8-compliant and preserve NumPy-style docstrings.
- After each task, add or update a unit test under `tests/` and run the suite. A task is not
  "done" until its acceptance criteria pass.
- Make one commit per task with the task ID in the message (e.g. `fix(P0-1): staleness gates`).
- Do not commit secrets. Do not weaken any check in `critical_security`/validators to make a test pass.

---

## 0. Execution order

```
P0  (correctness / safety / secrets)   →  must land first, in this order
    P0-1  Rotate & remove committed API keys
    P0-2  Fix staleness gate path resolution
    P0-3  Fix portfolio_weights read pattern
    P0-4  Build the factor-assembly layer (fundamentals + mining_metrics)
P1  (signal integrity)
    P1-5  Wire momentum commodity_map + earnings_revisions
    P1-6  Populate prior_estimates for revision alerts
    P1-7  Persist regime + implement 5-day phase confirmation
    P1-8  Fix weekly tactical-only rebalance diff
    P1-9  Resolve lme_inventories schema collision
P2  (methodology / consistency — implement conservatively, mark for strategy review)
    P2-10 Composite carry-forward on suppression
    P2-11 Per-name effective-weight normalisation
    P2-12 Sleeve budget normalisation (sums to 1.05)
    P2-13 Large-move threshold + unused buffer setting
    P2-14 Short-term reversal sub-factor
    P2-15 Reserve-unit schema alignment (docs ↔ loader)
    P2-16 Trend-band σ calibration (flag only)
P3  (documentation)
    P3-17 Reconcile docs with code; add missing spec/config files
```

Rationale: P0-2/3/4 are what stand between the current build and a composite that reflects the
thesis. P0-1 is independent and must be done immediately because live credentials are exposed.

---

## P0 — Correctness, safety, secrets

### P0-1 — Rotate and remove committed API keys

**Files:** `config/settings.py` (≈ lines 59, 62).

**Problem.** Two live credentials are committed to source:
- `fmp_api_key` has a real key as its **`default=`** value, so it is actively used.
- `fred_api_key` has what appears to be a real key sitting inside the **`description=`** string.

```python
fred_api_key: str = Field(default="", description="<REDACTED_FRED_KEY>")
fmp_api_key: str = Field(default="<REDACTED_FMP_KEY>", description="...")
```

**Remediation.**
1. Set `default=""` for both; move the human-readable note into the `description` (no key material).
2. Confirm both are loaded from `.env` / environment (the `SettingsConfigDict(env_file=".env")` path already supports this).
3. Add `.env` to `.gitignore` if not already present; add a `.env.example` listing variable names only.
4. **Out of band (instruct the human):** rotate both keys at the provider, and scrub them from git
   history (`git filter-repo` or BFG). The agent should print this instruction in its summary; it
   must not assume rotation happened.

**Acceptance.** A grep for the two leaked key values returns nothing. `Settings()` with no env still
constructs (keys empty). Jobs that need a key skip gracefully (existing `if settings.fmp_api_key:` guards).

---

### P0-2 — Fix staleness-gate path resolution

**Files:** `jobs/_common.py` (`STALENESS_GATES_BIZ_DAYS` ≈ 32–40; `check_staleness` ≈ 91–117).
**Interacts with:** `utils/parquet_store.py` (naming convention).

**Problem.** The gate keys are bare filenames (`"prices.parquet"`, `"fundamentals.parquet"`, …) and
`check_staleness` does `path = data_processed_dir / artefact`. But `ParquetStore` writes to
`data_processed_dir / {key} / {key}_{YYYYMMDD_HHMMSS}.parquet`. The flat path **never exists**, so
every artefact is reported missing with `age_days = 10**6` on every run. The staleness safety layer
(spec §8.5) is effectively dead, and every report carries spurious `missing_artefact` alerts.

**Remediation.** Rewrite the gate table to use **logical keys** and resolve each to its latest
versioned file:

```python
STALENESS_GATES_BIZ_DAYS: dict[str, int] = {
    "prices": 2,
    "macro": 3,
    "commodity_prices": 3,
    "regime": 3,                 # requires P1-7 (regime now persisted)
    "etf_holdings": 45,
    "fundamentals": 120,
    "mid_cycle_prices": 120,
}
```

In `check_staleness`, for each key resolve the newest file via the store rather than a flat path.
Prefer reusing `ParquetStore` internals over re-globbing:

```python
def check_staleness(bundle, data_processed_dir, store=None, gates=STALENESS_GATES_BIZ_DAYS):
    today = date.today()
    base = Path(data_processed_dir)
    for key, gate_days in gates.items():
        key_dir = base / key
        candidates = sorted(key_dir.glob(f"{key}_*.parquet")) if key_dir.exists() else []
        if not candidates:
            bundle.add_alert("missing_artefact", {"artefact": key, "path": str(key_dir)})
            bundle.add_staleness(key, age_days=10**6, gate_days=gate_days)
            continue
        mtime = datetime.fromtimestamp(candidates[-1].stat().st_mtime).date()
        bundle.add_staleness(key, age_days=_business_days_between(mtime, today), gate_days=gate_days)
```

(Optionally add a `ParquetStore.latest_path(key)` / `ParquetStore.last_modified(key)` helper and call
that instead of re-globbing — cleaner and keeps the naming convention in one place. Preferred.)

**Acceptance.** With a freshly written `prices` snapshot, `check_staleness` reports `age_days ≈ 0` and
**no** `missing_artefact` alert for `prices`. A deliberately old snapshot trips the gate. Unit test
writes two snapshots and asserts the latest mtime is used.

---

### P0-3 — Fix `portfolio_weights` read pattern

**Files:** `jobs/monthly.py` (≈ 134, 211, 248), `jobs/weekly.py` (≈ 245, 319).
**Reference correct pattern:** `jobs/quarterly.py` (≈ 220–229) already does it right.

**Problem.** `portfolio_weights` is persisted ticker-indexed with columns `["weight", "as_of"]`
(`monthly.py` ≈ 146–149). The consumers do:

```python
current_w = store.read("portfolio_weights").iloc[-1]
```

`.iloc[-1]` returns the **last row** = the last ticker's `(weight, as_of)` pair — a 2-element Series,
not a ticker→weight vector. This silently feeds garbage into the rebalance baseline, the risk report,
and the monthly attribution. (Note also: `ParquetStore.read` returns only the **latest snapshot**, so
there is no multi-date history in a single read regardless.)

**Remediation.** Replace every `store.read("portfolio_weights").iloc[-1]` with a helper that returns
the latest ticker→weight Series:

```python
def _latest_weights(store, universe):
    """Return the most recent target weights as a ticker-indexed Series."""
    try:
        df = store.read("portfolio_weights")
    except Exception:
        return pd.Series(1.0 / len(universe), index=universe)
    if "weight" not in df.columns:
        return pd.Series(1.0 / len(universe), index=universe)
    # If multiple as_of values are present in one frame, keep the latest.
    if "as_of" in df.columns and df["as_of"].nunique() > 1:
        latest = df["as_of"].max()
        df = df[df["as_of"] == latest]
    s = df["weight"]
    s.index = df.index if df.index.name == "ticker" else df.get("ticker", df.index)
    return s
```

Put this in `jobs/_common.py` and call it everywhere the bad pattern appears.

**Acceptance.** `_latest_weights` returns a Series whose index is the universe tickers and whose values
sum to ≈ the intended gross. Monthly rebalance baseline, weekly risk snapshot, and monthly attribution
all consume a valid weight vector. Unit test round-trips a written `portfolio_weights` frame.

---

### P0-4 — Build the factor-assembly layer  ★ highest-impact

**New file:** `metrics/assemble.py`.
**Consumers that currently starve:** `factors/quality_factor.py` (reads `data["fundamentals"]`),
`factors/value_factor.py` (reads `data["mining_metrics"]`).
**Producers that exist but aren't merged:** `ingestion/fmp_loader.py` (writes key `fmp_fundamentals`),
`ingestion/fundamental_loader.py` (writes key `fundamentals` from manual CSVs only),
`metrics/nav_model.py` (NAV per share, written to key `nav` by quarterly job),
`ingestion/world_bank_loader.py` (writes `mid_cycle_prices`).

**Problem.** Two frames the factors need are never assembled:

1. **`fundamentals`** must carry, in one frame, the financial fields (`ebit, invested_capital, fcf,
   revenue, net_debt, ebitda`) **and** the mining fields (`aisc_usd`/`aisc_coproduct_usd`, `proven_moz`,
   `probable_moz`, `production_koz`, `reserve_life_years`). Today the financials live in a **separate**
   store key `fmp_fundamentals`, and nothing merges them into `fundamentals`. Unless the manual
   `income_statement.csv` / `balance_sheet.csv` / `cashflow.csv` are hand-filled (duplicating the FMP
   pull), the ROIC/FCF-margin/ND-EBITDA components (70% of Quality weight) have no inputs and Quality
   self-suppresses on coverage (`base_factor.py` ≈ 110–121).

2. **`mining_metrics`** is read by `ValueFactor` and by `RebalanceEngine._load_data`
   (`rebalance_engine.py` ≈ 319) but **written by nobody**. `metrics/mining_metrics.py` holds only pure
   compute helpers. Value is therefore **unconditionally dead** even with full manual CSVs.

Net effect across daily/weekly/monthly: `CompositeScoreEngine.compute` gets all-NaN Quality and Value,
`weight_used` collapses to γ, and the "composite" is a renormalised **momentum-only** score. The
cycle-conditional α/β weighting acts on nothing.

**Remediation.** Add `metrics/assemble.py` with two functions, and write their outputs to the store at
the right cadence.

```python
def assemble_fundamentals(store, universe, as_of_date):
    """Merge fmp_fundamentals + manual fundamentals into the unified schema.

    Returns a MultiIndex (ticker, report_date) frame containing both financial
    and mining columns, with publication_date preserved for PIT discipline.
    """
    # 1. read fmp_fundamentals (financials) and fundamentals (manual: AISC/reserves/prod)
    # 2. normalise FMP column names to the QualityFactor schema
    #    (revenue, ebitda, ebit, net_income, net_debt, fcf, invested_capital, ...)
    # 3. outer-merge on (ticker, report_date); coalesce duplicate columns
    # 4. ensure publication_date present (reuse FundamentalLoader's lag logic: 60d Q / 90d A)
    # 5. return set_index(["ticker","report_date"])
```

```python
def assemble_mining_metrics(store, universe, commodity_map, as_of_date):
    """Build the per-ticker valuation frame ValueFactor consumes.

    Columns required by ValueFactor.compute:
        market_cap, nav_per_share, shares_outstanding,
        net_debt, ebitda_ttm, mid_cycle_ebitda, fcf_ttm, resource_moz
    """
    # market_cap        = latest adj_close * shares_outstanding   (prices + fundamentals)
    # nav_per_share     = latest `nav` snapshot (NAVModel output)  — may be sparse early
    # ebitda_ttm        = trailing-4Q sum of ebitda from assembled fundamentals
    # mid_cycle_ebitda  = ebitda re-priced at mid_cycle_prices (DISCUSS: simplest credible
    #                     proxy = ebitda_ttm * (mid_cycle_price / spot_price) for the primary
    #                     commodity; mark TODO(strategy-review) — this is an approximation)
    # fcf_ttm           = trailing-4Q sum of fcf
    # resource_moz      = latest resource_moz from reserves
    # net_debt          = latest net_debt
    # shares_outstanding= latest shares_outstanding
```

**Wiring.**
- In `jobs/monthly.py`, after the FMP pull (Step 1) and manual load (Step 2) and after the NAV step,
  call `assemble_fundamentals(...)` and `store.write(..., key="fundamentals")` **before** the rebalance,
  then `assemble_mining_metrics(...)` and `store.write(..., key="mining_metrics")`. Order matters: NAV
  (quarterly) feeds `mining_metrics`; if `nav` is absent, write `mining_metrics` with `nav_per_share`
  NaN (P/NAV component will gate out, the other three Value components still score).
- In `jobs/weekly.py` Step 3 (Value), build `data["mining_metrics"]` the same way (read the latest
  assembled snapshot, or assemble inline) instead of relying on a key that is never produced.
- In `execution/rebalance_engine.py._load_data`, `mining_metrics` is already in `keys_fundamentals`;
  once it is written, it will be picked up. No change needed there beyond confirming the read.

**Caveats to encode.**
- Keep strict PIT: filter by `publication_date <= as_of_date` exactly as `QualityFactor._latest_fundamentals`
  does (`quality_factor.py` ≈ 201–207).
- `mid_cycle_ebitda` is the one genuinely new modelling choice. Implement the simple proxy above, isolate
  it behind a single function, and mark `# TODO(strategy-review)` — we will revisit it in the strategy phase.
- Do not fabricate AISC/reserves. If mining fields are absent, leave them NaN; Quality will score on the
  components it has (its internal renormalisation already handles this, `quality_factor.py` ≈ 165–171).

**Acceptance.**
- With a seeded `fmp_fundamentals` snapshot (financials for ≥ 70% of the universe) and empty manual CSVs,
  `assemble_fundamentals` yields a frame where ROIC/FCF-margin/ND-EBITDA inputs are present, and
  `QualityFactor.score` returns a non-NaN cross-section with `last_coverage_ok == True`.
- With seeded `prices` + assembled `fundamentals` + a `nav` snapshot, `assemble_mining_metrics` yields a
  frame where `ValueFactor.score` returns a non-NaN cross-section.
- In a monthly run, `composite_df` shows `weight_used` spanning all three factors (i.e. `quality` and
  `value` columns are not all-NaN), and `quality_coverage_ratio` / `value_coverage_ratio` are > 0.
- Add an integration test that runs the monthly `_logic` against a small synthetic store and asserts the
  composite is **not** identical to the standalone momentum z-score.

---

## P1 — Signal integrity

### P1-5 — Wire momentum `commodity_map` and `earnings_revisions`

**Files:** `factors/momentum_factor.py` (≈ 115–130), `jobs/daily.py` (data dict ≈ 162–178),
`jobs/weekly.py` (data dict ≈ 130–142, 236–237).

**Problem.** `MomentumFactor.compute` looks for `data["commodity_map"]` (for the 10% commodity-trend
component, ≈ 124) and `data["earnings_revisions"]` (for the 20% EPS-revision component, ≈ 115). The jobs
never put either key in the `data` dict — they pass `data["universe"]` and write estimates to the
**store** key `revisions`. Result: momentum is **price-only** (12-1 + 3m), silently renormalised; 30% of
the intended momentum signal never fires.

**Remediation.**
- In both jobs, add `data["commodity_map"] = commodity_map` to the dict passed to factor scoring.
- Build `data["earnings_revisions"]` as a ticker→Δ-consensus-EPS Series from the `revisions` store:
  read the latest two `revisions` snapshots, compute the 4-week consensus EPS change per ticker
  (`(eps_now - eps_prior) / |eps_prior|`), and pass it in. If only one snapshot exists, omit the key
  (component gates out cleanly — that path already works).

**Acceptance.** In a daily/weekly run with a commodity map and ≥ 2 revision snapshots present, the
momentum composite's `weight_used` reaches 1.0 (all four components contribute). Unit test asserts the
commodity-trend and revision components are non-empty when their inputs are supplied.

---

### P1-6 — Populate `prior_estimates` for revision-jump alerts

**Files:** `jobs/weekly.py` (≈ 161–180 estimates pull; ≈ 336–346 alert block).

**Problem.** `prior_estimates` is initialised to `None` and never assigned, so the guard
`if current_estimates is not None and prior_estimates is not None:` can never be true. The
`REVISION_JUMP` alert path (spec §4.4 / §8.x) is dead.

**Remediation.** Before writing the new `revisions` snapshot, read the previous snapshot and set
`prior_estimates = prev_df.groupby("symbol")["eps_avg"].last()`. Use `ParquetStore.list_versions("revisions")`
to find the prior file, or read the latest then write the new one afterwards. Then the existing
`AlertEngine.check_revisions(current, prior)` call will fire.

**Acceptance.** With two successive `revisions` snapshots that differ by > 3% for some name, the weekly
report contains a `revision_jump` alert for that name. Unit test on `AlertEngine.check_revisions`.

---

### P1-7 — Persist regime + implement 5-day phase confirmation  `DISCUSS`

**Files:** new persistence in `jobs/daily.py` (after Step 3) and `cycle/cycle_classifier.py`;
gate table in `jobs/_common.py` (the `"regime"` entry from P0-2).

**Problem.** Two linked gaps:
1. The `regime` key is **never written** (confirmed: no `store.write(..., key="regime")` anywhere).
   So the staleness `regime` gate has nothing to check and there is no regime history for the monthly
   "cycle-phase confusion matrix" the `monthly.py` docstring promises (Step 7) — which is also not coded.
2. The manual's anti-whipsaw rule — *"phase changes are confirmed only after 5 consecutive business days
   in the new classification"* (§3 trigger note, §8.4) — **is not implemented**. `classify()` returns the
   instantaneous phase and jobs act on it immediately.

**Remediation.**
- After regime classification in the **daily** job, append a row to a persisted `regime` frame
  (`date, phase, level_bucket, trend_bucket, level_z, trend_value, alpha, beta, gamma`) and
  `store.write(..., key="regime")`. (Because `ParquetStore.read` returns the latest snapshot only,
  either (a) read-append-write the full history each day, or (b) add a small append helper. Prefer (a)
  for simplicity now; revisit if the frame grows large.)
- Add a `confirmed_phase` concept: a phase becomes *active* only after it has been the raw classification
  for **5 consecutive business days**; otherwise the previously confirmed phase is held. Implement as a
  pure function `confirm_phase(history: pd.DataFrame, min_days: int = 5) -> str` in the classifier (so it
  is unit-testable), and have the jobs use the confirmed phase to drive weights/sleeves while still
  reporting the raw phase in the email for transparency.
- `DISCUSS`: the monthly confusion-matrix/hit-rate report can be deferred to the strategy phase — leave a
  `# TODO(strategy-review)` and a stub that reads the `regime` history.

**Acceptance.** `regime` snapshots accumulate daily; `confirm_phase` holds the prior phase through a
< 5-day excursion and switches on the 5th consecutive day (unit-tested with a synthetic phase sequence).
Daily/weekly/monthly drive allocation off the confirmed phase. Staleness `regime` gate reports a real age.

---

### P1-8 — Fix weekly tactical-only rebalance diff

**Files:** `jobs/weekly.py` (≈ 229–260).
**Reference correct pattern:** `execution/rebalance_engine.py.run_daily_rebalance` (≈ 128–170)
and `run_monthly_rebalance` (combine → buffer → constraints).

**Problem.** The weekly tactical step does:

```python
buffered = apply_cost_buffer(tactical_w * 0.35, current_w, buffer_bps=150.0)
tc_df = estimate_transaction_costs(current_w, buffered, portfolio_nav=10_000_000)
```

It diffs a **tactical-only, 35%-scaled** target against the **full** current portfolio. Every core/hedge
holding shows up as a large SELL delta, so the emitted trade list and TC summary are spurious. (The
monthly path combines all three sleeves before diffing and is correct.)

**Remediation.** The weekly job must only re-weight the **tactical slice** and hold core/hedge fixed.
Two acceptable approaches:
- **Preferred:** delegate to `RebalanceEngine.run_daily_rebalance` (it already builds the tactical sleeve,
  scales by the tactical budget, applies the 20 bp buffer, runs the constraint checker, and diffs only the
  tactical target). Replace the bespoke block with a call to it (using the weekly buffer of ~20 bp or a
  documented weekly value), so weekly and the engine share one code path.
- **If kept inline:** reconstruct the current target as `core_current + hedge_current + tactical_new`,
  buffer against `current_w`, and diff. Do not diff a partial target against the whole book.

`DISCUSS`: confirm the intended weekly tactical buffer (spec text mentions a 150 bp core buffer and a
20 bp daily tactical buffer; weekly tactical sits between — pick one, document it, don't hardcode silently).

**Acceptance.** A weekly run where only the tactical sleeve has moved produces trades **only** in the
tactical names; core/hedge positions show FLAT. TC summary reflects tactical turnover, not whole-book churn.

---

### P1-9 — Resolve `lme_inventories` schema collision

**Files:** `ingestion/commodity_loader.py` (`load_lme_inventories` ≈ 200–243),
`ingestion/lme_scraper.py` (≈ output schema, key constant ≈ 59), `jobs/weekly.py` (≈ 286–298 consumer).

**Problem.** Two writers target the **same** key `lme_inventories` with **different** schemas:
- `lme_scraper.py` → columns `(date, metal, stocks_tonnes)`.
- `commodity_loader.load_lme_inventories` → columns `(date, commodity, inventory_tonnes)`.

The weekly corroboration panel reads with `groupby("metal")` and `row["stocks_tonnes"]`
(`weekly.py` ≈ 290–294). Whichever wrote last wins; if `commodity_loader` wrote last, the weekly block
raises `KeyError` (caught, but the panel silently loses LME rows).

**Remediation.** Standardise on **one** schema — `(date, metal, stocks_tonnes)` (it matches the consumer
and the Bloomberg seed). Update `commodity_loader.load_lme_inventories` to emit `metal`/`stocks_tonnes`
(rename on read; map commodity→metal), or remove that method if `lme_scraper` is the canonical source and
have `commodity_loader` defer to it. Document the single owner of the key.

**Acceptance.** Both code paths (scrape success; manual-CSV fallback) produce a frame with identical
columns `(date, metal, stocks_tonnes)`. The weekly corroboration panel renders LME rows without the
`KeyError` fallback. Unit test asserts schema equality across both writers.

---

## P2 — Methodology / consistency (implement conservatively; mark for strategy review)

### P2-10 — Composite carry-forward on suppression
**File:** `factors/composite_score.py` (≈ 121, 136–143).
**Problem.** Manual §4.4/§8.2: when a factor is `SUPPRESSED`, carry forward the **prior** composite. Code
initialises the composite to `0.0` and, on full suppression, returns zeros (a neutral cross-section), not
the prior run.
**Remediation.** Pass an optional `prior_composite: pd.Series | None` into `compute`; when the live
`weight_used == 0` (or below a floor), return the prior composite with a `carried_forward=True` flag in
the output frame. The job should load the latest `composite` snapshot to supply `prior_composite`.
**Acceptance.** When all factors suppress, the returned composite equals the prior snapshot and the frame
flags carry-forward; a `COVERAGE_WARN` alert is emitted. Unit-tested.

### P2-11 — Per-name effective-weight normalisation  `DISCUSS`
**File:** `factors/composite_score.py` (≈ 121–138); same pattern in each factor's component combine.
**Problem.** A name missing one factor still has that factor's weight in the global `weight_used`
denominator (its contribution was `0.0`), shrinking partially-covered names toward neutral relative to
fully-covered names — a coverage-correlated bias that survives the final re-z-score.
**Remediation.** Normalise **per name** by the sum of weights for the factors that name actually has,
not by a single global `weight_used`. Build a per-ticker effective-weight denominator. Keep the change
isolated and mark `# TODO(strategy-review)` so we can measure its effect in the backtest.
**Acceptance.** A name with only Quality present gets the same standardised exposure as if Quality were
the sole factor (not diluted by absent Value/Momentum). Unit test with a hand-built coverage pattern.

### P2-12 — Sleeve budget normalisation
**File:** `jobs/monthly.py` (≈ 118–128).
**Problem.** Midpoints of the configured bands give core 0.55 + tactical 0.35 + hedge 0.15 = **1.05**;
hedge midpoint (0.15) also contradicts the manual's "~10% of risk."
**Remediation.** Normalise the three sleeve weights to sum to 1.0 before passing to `RebalanceEngine`
(or set hedge to its documented ~0.10). Do not change the band definitions in `settings.py`; normalise at
the point of use.
**Acceptance.** `sum(sleeve_weights.values()) == 1.0` (±1e-9) in the monthly run; hedge ≈ 0.10.

### P2-13 — Large-move threshold + unused buffer setting
**Files:** `jobs/daily.py` (≈ 36), `config/settings.py` (`rebalance_buffer_bps` ≈ 144).
**Problem.** (a) `LARGE_MOVE_THRESHOLD = 0.05` for single names; manual §8.3 specifies **±15%** for single
names and ±5% for the commodity *basket*. (b) `settings.rebalance_buffer_bps = 5.0` is defined but never
used — buffers are hardcoded (150/20 bp).
**Remediation.** (a) Split into `SINGLE_NAME_MOVE_THRESHOLD = 0.15` and `BASKET_MOVE_THRESHOLD = 0.05`;
pass the right one to each `AlertEngine` check. (b) Either consume `rebalance_buffer_bps` where buffers are
applied, or remove it and document the per-sleeve hardcoded buffers. Pick one; don't leave a dead setting.
**Acceptance.** A single name at +12% does **not** trip `LARGE_MOVE`; at +16% it does. Buffer source is
unambiguous (setting-driven or documented constant, not both).

### P2-14 — Short-term reversal sub-factor  `DISCUSS`
**File:** `factors/momentum_factor.py` (≈ 109–112).
**Problem.** Manual §4.3 lists a **1-month reversal** sub-factor (contrarian: negative 1m → higher score).
The code uses a **3-month momentum** component instead. Different signal; the documented reversal effect is
absent.
**Remediation.** Add a `short_term_reversal` component = **negated** 1-month return (skip 0), with the
weight the manual intends, and reconcile the component weight table with the docstring (which currently
says 12-1 40% / 3m 30% / revision 20% / commodity 10%). `DISCUSS` whether 3m momentum and 1m reversal
should both exist (the manual implies 12-1 momentum + 1m reversal + revisions + commodity). Implement to
match the manual; mark `# TODO(strategy-review)` for weight calibration.
**Acceptance.** Reversal component is present, sign-correct (a name with a sharp 1-month drop scores
*higher* on that component), and weights sum to 1.0. Unit-tested for sign.

### P2-15 — Reserve-unit schema alignment
**Files:** `data_guide.md` §2.4, `ingestion/fundamental_loader.py` (`load_reserves` ≈ 235–259).
**Problem.** The data guide documents `reserves.csv` with `proven_mt` (million **tonnes**); the loader
reads `proven_moz` (million **ounces**). Filling the CSV per the guide yields all-NaN reserves and silent
reserve-life loss.
**Remediation.** Decide the canonical schema (the loader and `QualityFactor`/`mining_metrics` use `_moz`),
update `data_guide.md` to match, and add an explicit unit column + a validator note. If both units are
genuinely needed (oz for precious, tonnes for base), document the convention and convert in the loader.
**Acceptance.** A `reserves.csv` filled per the (corrected) guide loads non-NaN `proven_moz`/`probable_moz`
and reserve life computes. Doc and loader agree.

### P2-16 — Trend-band σ calibration (flag only, no behavioural change yet)
**File:** `cycle/cycle_classifier.py` (`_compute_trend` ≈ 398–445).
**Problem.** The flat band is `0.5σ` where σ is the std of an EMA-smoothed series of **overlapping**
126-day returns. Overlap + smoothing depress σ, so "flat" rarely triggers and the regime tends to oscillate
rising↔falling — exactly the whipsaw the 5-day confirmation (P1-7) is meant to damp.
**Remediation.** Do **not** change the band now. Add a `# TODO(strategy-review)` and a docstring note
proposing σ estimation from non-overlapping (or Newey-West-adjusted) returns. We will calibrate this in the
strategy phase against historical regime labels.
**Acceptance.** Comment + note present; no behavioural change. (Listed so the agent doesn't "fix" it ad hoc.)

---

## P3 — Documentation reconciliation

### P3-17 — Reconcile docs with code; add missing referenced files
**Files:** `strategy_manual.md`, `data_guide.md`; missing `config/*.yaml`; missing spec.

**Problem.** Several referenced artefacts are absent and several doc claims contradict the code:
1. The canonical spec the code cites throughout (`spec §8.1`, `mining_quantamental_system.md`) and the
   `add_manual_data_guide.md` are **not in the repo**.
2. `config/universe.yaml`, `config/cycle_params.yaml`, `config/portfolio_limits.yaml` are referenced
   everywhere but **absent**, so the classifier silently runs on built-in defaults
   (`cycle_classifier.py` ≈ 168–184) and the universe loader has nothing to load.
3. `strategy_manual.md` §5.4 presents the √-impact TC formula as if implemented; `transaction_cost.py`
   deliberately uses a tiered flat-spread model (a reasonable, documented choice — but the manual should
   say so).
4. The reserve-unit mismatch (P2-15).
5. `data_guide.md` implies IS/BS/CF arrive automatically from FMP into `fundamentals`; the wiring
   contradicts this (see P0-4).

**Remediation.**
- Author the three config YAMLs to match the in-code defaults (basket weights, tercile params, trend
  params, phase conditions/weights, hard limits, the 34-name universe). These are the single source of
  truth the code already expects.
- Add a short `SPEC.md` (or restore the referenced spec) that the section citations point to, **or**
  update the citations to point at the existing `strategy_manual.md` sections. Don't leave dangling refs.
- Update `strategy_manual.md` §5.4 to describe the tiered TC model actually in use, noting the √-impact
  formula as a future option.
- Apply the P2-15 doc fix.
- Correct the `data_guide.md` data-flow table to reflect that FMP financials land in `fmp_fundamentals`
  and are merged into `fundamentals` by the new assembler (P0-4).

**Acceptance.** No doc references a non-existent file. `CycleClassifier(params_file=config/cycle_params.yaml)`
loads without the "params_file not found; using defaults" warning. `load_universe` reads a real
`universe.yaml`. The TC section matches the code.

---

## Cross-cutting acceptance gate (definition of "consolidated")

Run the four jobs against a small **synthetic seeded store** (or the Bloomberg seed, once available) and
assert:

1. **No spurious staleness alerts.** Fresh snapshots report `age_days ≈ 0`; only genuinely missing keys alert.
2. **Composite is genuinely three-factor.** In monthly, `quality` and `value` columns are not all-NaN, and
   the composite is not equal to the standalone momentum z-score.
3. **Weights read correctly.** Rebalance baseline / risk / attribution all consume a ticker-indexed weight
   vector that sums to the intended gross.
4. **Momentum is four-component** when commodity map + ≥ 2 revision snapshots are present.
5. **Regime persists** and is debounced by the 5-day confirmation; staleness `regime` gate is live.
6. **Weekly trades** appear only in tactical names when only the tactical sleeve has moved.
7. **One LME schema** across both writers; corroboration panel renders without fallback.
8. **No secrets** in source; `Settings()` constructs with empty keys.
9. **Docs reference only files that exist**; classifier loads YAML without the defaults warning.
10. **Test suite green**, coverage added for every P0/P1 task and the P2 sign/normalisation tasks.

---

## Notes for the agent

- The companion `bloomberg_bulk_download.py` writes `prices`, `commodity_prices`, `mid_cycle_prices`,
  `macro`, `lme_inventories`, `fundamentals` (in the **merged** schema), `revisions`, and `etf_holdings`
  directly into the `ParquetStore` layout. For the historical window it satisfies P0-4's `fundamentals`
  requirement and P1-9's LME schema. The **free-data** assembler (P0-4) is still required for the ongoing
  incremental path — Bloomberg is a seed, not the daily source.
- Do **not** "fix" the strategy. Anything tagged `DISCUSS` / `TODO(strategy-review)` is intentionally
  deferred to the next phase (strategy validity + Interactive Brokers execution framework).
- If a fix surfaces a deeper design question (e.g. `mid_cycle_ebitda` proxy in P0-4), implement the stated
  conservative version, leave the marker, and note it in the task's commit message so we can pick it up.
