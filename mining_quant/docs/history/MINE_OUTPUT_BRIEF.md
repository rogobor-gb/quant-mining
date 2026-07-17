# Project *mine* — Output Brief for the Trading-Tracker Interface

**Audience:** the coding agent working on *mine* (the running model project).
**Scope of this brief:** add an output layer to *mine* that the IB index-tracking
platform can ingest as trading input. Nothing about *mine*'s internal modelling
changes. This is purely a producer → consumer file contract.

**Status:** *mine* is the **producer**. The tracker is the **consumer**. The two
projects share nothing but files on disk.

---

## 1. The one decision that drives everything: emit WEIGHTS, not quantities

The tracking platform ingests **target weights** and derives share quantities
itself. *mine* must therefore output a vector of target weights `w_i` per symbol,
summing to 1.0. **Do not output share quantities or buy/sell deltas.**

Rationale (this is not a style preference — quantities from *mine* would be
incorrect):

- The number of shares depends on the **live net asset value** at execution time,
  which only the tracker sees via the broker.
- It depends on the **execution-time price** of each name, not the model's
  reference price.
- It depends on **integer-share rounding**, a **cash buffer β**, and **FX
  conversion** to the account base currency — all logic the tracker owns.
- The tracker computes the buy/sell differences as
  `trade_qty_i = floor(NAV·(1−β)·w_i / (fx_i · price_i)) − current_qty_i`.
  Supplying quantities would force *mine* to duplicate (and inevitably desync
  from) that logic.

**Contract:** *mine* answers the question *"what fraction of the book should each
name be?"* The tracker answers *"how many shares is that, right now, in this
account?"*

---

## 2. Daily deliverable — the trading input

One file per model run, written **once per day** before the tracker's daily run.

### File name and location

```
<MINE_OUTPUT_DIR>/targets/target_YYYYMMDD.csv
```

- `YYYYMMDD` = the **as-of date** of the weights (the date the weights are valid
  for), not the wall-clock write time.
- `<MINE_OUTPUT_DIR>` is a single configurable path. The tracker will be pointed
  at the same path. Keep it stable.

### Schema

A header comment block (lines starting with `#`) followed by a standard CSV with
a header row:

```csv
# as_of_date: 2026-06-08
# base_currency: EUR
# universe_id: MSCI_GERMANY_IT_INDIVIDUAL_COUNTRIES
# model_version: <semver or git sha>
# row_count: 42
# weight_sum: 1.000000
date,symbol,currency,exchange,weight,sector,note
2026-06-08,SAP,EUR,IBIS,0.0842,Technology,
2026-06-08,SIE,EUR,IBIS,0.0731,Industrials,
2026-06-08,ALV,EUR,IBIS,0.0689,Financials,
...
```

### Column definitions

| Column     | Required | Type    | Notes |
|------------|----------|---------|-------|
| `date`     | yes      | ISO date | Equals `as_of_date`; same on every row. |
| `symbol`   | yes      | string  | IB-resolvable ticker (the symbol the broker will qualify). |
| `currency` | **yes**  | string  | ISO 4217, e.g. `EUR`. **Mandatory on every row.** See §4. |
| `exchange` | recommended | string | IB exchange/primaryExchange, e.g. `IBIS` (XETRA). Strongly recommended; lets the tracker qualify unambiguously. |
| `weight`   | yes      | float   | Target fraction of book in `[0, 1]`. |
| `sector`   | optional | string  | Free text; passed through for reporting. |
| `note`     | optional | string  | Free text; passed through for reporting. |

### Hard rules *mine* must guarantee

The tracker will **reject the entire file** (fail-closed) if any of these fail,
so *mine* must enforce them at write time:

1. `currency` is present and non-empty on **every** row.
2. `Σ weight ∈ [0.99, 1.01]`. (Aim for exactly 1.0; the tracker normalizes inside
   tolerance but refuses outside it.)
3. No duplicate `symbol`.
4. All `weight ≥ 0` and `≤ 1`.
5. `row_count` in the header equals the number of data rows, and `weight_sum`
   matches the actual sum. (These let the tracker detect a truncated/garbled file.)
6. **Atomic write:** write to `target_YYYYMMDD.csv.tmp` then `os.replace` to the
   final name, so the tracker never reads a half-written file.

---

## 3. Periodic deliverable — for monitoring, not trading

These do **not** drive orders. They let the tracker produce a meaningful daily
report (realized tracking error of the executed book vs. the index, turnover,
model health). Emit on whatever cadence *mine* recomputes the benchmark.

### 3a. Benchmark weights

```
<MINE_OUTPUT_DIR>/benchmark/benchmark_YYYYMMDD.csv
```

Same schema as the daily target file. These are the **index** weights (the thing
*mine* is trying to track), as distinct from the **model** target weights. The
tracker computes active weights `Δw_i = w_target,i − w_benchmark,i` and realized
tracking error from these.

### 3b. Model diagnostics (one row per run, appended)

```
<MINE_OUTPUT_DIR>/diag/model_diag.csv
```

```csv
as_of_date,model_version,n_names,turnover_l1,max_weight,health_flag,note
2026-06-08,1.4.2,42,0.0617,0.0842,OK,
```

- `turnover_l1` = `½ · Σ_i |w_i(t) − w_i(t−1)|` (one-way turnover). Lets the
  tracker anticipate trading cost.
- `health_flag` ∈ {`OK`, `WARN`, `STALE`} — *mine*'s own assessment of whether
  today's weights are trustworthy. The tracker can be configured to refuse to
  trade on `STALE`.

---

## 4. Currency is mandatory — the reason

The tracking universe is German equities (EUR), but the platform must never
assign a quantity off the wrong price/currency. The tracker enforces a
**fail-closed currency gate**: it qualifies each contract with the broker and
asserts the resolved contract currency equals the `currency` you declared. A
mismatch aborts the run. The most dangerous silent failure — a ticker resolving
to a same-named US listing in USD — is exactly what this prevents, but only if
*mine* always states the intended currency. Hence: **no currency, no trade.**

---

## 5. Minimal implementation in *mine*

A single writer function at the end of the model pipeline. Sketch (PEP8, NumPy
docstring style, to match house standards):

```python
def write_daily_target(
    weights: dict[str, float],
    meta: dict[str, str],
    output_dir: Path,
) -> Path:
    """
    Write the daily target-weight file for the IB tracking platform.

    Parameters
    ----------
    weights : dict of {str: float}
        Symbol -> target weight. Must sum to 1.0 (within 1e-6 ideally).
    meta : dict of str
        Must contain: as_of_date, base_currency, universe_id, model_version,
        and a per-symbol currency/exchange/sector lookup.
    output_dir : pathlib.Path
        Root MINE_OUTPUT_DIR; the function writes to ``output_dir / 'targets'``.

    Returns
    -------
    pathlib.Path
        Path to the written file.

    Notes
    -----
    Performs an atomic write (``.tmp`` + ``os.replace``) and validates the
    five hard rules before committing. Raises ``ValueError`` on any violation
    so a bad model run never produces a tradeable file.
    """
    ...
```

---

## 6. Out of scope for this brief

- **Pulling market data from IB** to feed *mine*. If *mine* ever needs IB
  historical/snapshot data, that capture feature lives in the tracker as an
  optional, manually-triggered, throttled flatfile export — and its exact field
  set should be specified by *mine* at that point. It is **not** part of the
  Monday path; *mine* continues to source its own data via finlib.

---

## 7. Acceptance checklist for *mine*

- [ ] `target_YYYYMMDD.csv` written daily to `<MINE_OUTPUT_DIR>/targets/`.
- [ ] Every row has a non-empty ISO-4217 `currency`.
- [ ] Header block present and consistent (`row_count`, `weight_sum`).
- [ ] Weights sum to 1.0 ± 1e-6; no duplicate symbols; weights in `[0, 1]`.
- [ ] Atomic write (no partial files ever visible).
- [ ] (Periodic) `benchmark_YYYYMMDD.csv` + appended `model_diag.csv`.
- [ ] One end-to-end dry run produces a file the tracker accepts without warnings.

**The single must-have before Monday:** the daily target file with explicit
per-row currency. Everything else can follow.
