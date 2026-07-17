# Alpha-Logic Fix Brief — `mining_quant` (A1–A5)

**Audience:** an autonomous coding agent with write access to the repository.
**Goal:** correct five defects in the alpha-generation layer (NAV → scores → sleeves →
constraints) that distort the portfolio the system actually holds relative to the documented
thesis. These are *correctness* fixes to existing logic, not strategy redesign.

**Why this matters now.** A1–A3 sit directly on the path from factor score to position size. Until
they are fixed, a backtest measures something other than the strategy the manual describes — so
these must land **before** any performance measurement. A4–A5 bias the cross-sectional ranking and
should follow immediately after.

**Conventions for the agent**
- Paths are repository-relative to the package root (`src/mining_quant/...` in the live tree).
  Line numbers are from the reviewed version; **match on the quoted code, not the number.**
- Keep PEP 8 compliance and NumPy-style docstrings on every touched function.
- One commit per task, task ID in the message (e.g. `fix(A2): remove double-counted risk budget`).
- A task is done only when its acceptance criteria pass under `pytest`. Add a regression test per task.
- Where a fix forces a strategy choice (`DISCUSS`), implement the stated conservative default and
  leave a `# TODO(strategy-review)` marker; do **not** redesign the strategy.
- **Do not** weaken any hard limit or validator to make a test pass.

---

## Execution order

```
A1  Active score is a no-op            (Critical — selection signal absent)
A2  Risk budget applied twice          (Critical — portfolio ~½ intended vol)
A3  Leverage cap reversed by normalise (High — gross can exceed 1.2× after a breach)
A4  NAV reserve-life truncation + flat premiums  (Medium — biases ranking)
A5  Tactical sizing + hedge neutrality  (Medium — sizing not risk-based; hedge not neutral)
```

A1–A3 are interdependent through `rebalance_engine.run_monthly_rebalance`; implement and test them
together as a unit before moving on. After A1–A3 land, re-run the consolidation acceptance gate to
confirm nothing regressed.

---

## A1 — The active score is a mathematical no-op  ★ Critical  `DISCUSS`

**Files:** `etf_shadow/active_score.py` (whole function), `etf_shadow/shadow_portfolio.py`
(`compute_shadow_composite_score` ≈ 120–148).
**Call sites:** `execution/rebalance_engine.py:438` (`_get_active_scores`), `jobs/weekly.py:222`.

### Problem

`compute_active_score` does:

```python
active = firm_composite - shadow_composite_score   # shadow_composite_score is a SCALAR
... then re-z-scores active cross-sectionally.
```

`shadow_composite_score` is a single float — the benchmark-weighted **mean** composite
(`shadow_portfolio.py:148` returns `float(...)`). Subtracting a constant from a vector and then
z-scoring is the identity: `z(x − c) ≡ z(x)`. So `active_score ≡ firm_composite` (relabelled). The
benchmark-relative tilt the strategy claims as a return source (manual §5.2, §7) **never enters
stock selection**. The tactical sleeve blends `active_scores` with momentum believing it expresses a
benchmark-relative view; it is actually re-using the composite.

### Remediation

A benchmark-relative signal must act **per name**, using each stock's *own* benchmark weight, not a
portfolio-level scalar. Implement the active-weight tilt and choose one of two semantics (`DISCUSS` —
pick option (a) as the conservative default; mark for strategy review):

**(a) Conservative default — benchmark-underweight tilt of the composite.**
Down-weight names the benchmark already holds heavily; up-weight genuine off-benchmark ideas. Pass
the per-name shadow weight into the active-score function:

```python
def compute_active_score(firm_composite, shadow_weights, lam=1.0):
    """Tilt the composite away from heavily benchmark-weighted names.

    Parameters
    ----------
    firm_composite : pd.Series
        Cross-sectionally z-scored composite, indexed by ticker.
    shadow_weights : pd.Series
        Benchmark (ETF shadow) weight per ticker, decimal. Names absent from
        the benchmark are treated as weight 0 (maximal off-benchmark).
    lam : float
        Tilt strength. lam=0 recovers the pure composite; larger penalises
        crowded benchmark names more. # TODO(strategy-review): calibrate.

    Returns
    -------
    pd.Series
        Active score, re-z-scored cross-sectionally.
    """
    bw = shadow_weights.reindex(firm_composite.index).fillna(0.0)
    bw_z = cross_sectional_zscore(bw, winsor_threshold=3.0).fillna(0.0)
    active = firm_composite - lam * bw_z       # per-name, NOT a scalar
    if active.notna().sum() >= 5:
        active = cross_sectional_zscore(active, winsor_threshold=3.0)
    return active.rename("active_score")
```

Update both call sites to pass `shadow_weights` (the per-name Series from
`ETFShadowPortfolio.build_shadow_weights`), not the scalar. `rebalance_engine._get_active_scores`
(≈ 409–438) already builds `shadow_weights`; pass it through instead of collapsing to
`shadow_score`. In `weekly.py` (≈ 216–222) the `shadow_w` Series is already in scope.

**(b) Alternative (record only) — active weight = portfolio − benchmark (Grinold–Kahn).**
This is a position-construction concept, not a score; if pursued, it belongs in the sleeve/combine
stage, not here. Note it in the `DISCUSS` comment but do **not** implement now.

`compute_shadow_composite_score` is no longer needed for selection. Keep it (it is still a useful
*reporting* number — "how does the benchmark score on our composite") but stop feeding its scalar
output into `compute_active_score`.

### Acceptance
- A unit test with a hand-built `firm_composite` and a non-uniform `shadow_weights` asserts the
  active score is **not** equal (up to a constant) to the composite — i.e. ranking changes for names
  with different benchmark weights.
- A name absent from the benchmark (`shadow_weight = 0`) ranks strictly higher on active score than
  an otherwise-identical name with a large benchmark weight.
- `lam = 0` reproduces the composite ranking exactly (sanity anchor).

---

## A2 — Risk budget applied twice in vol-targeting  ★ Critical

**Files:** `portfolio/sleeve_constructor.py` (`scale_to_vol_target` ≈ 180–221, `combine_sleeves`
≈ 223–260), `execution/rebalance_engine.py` (≈ 224–240).

### Problem

In the monthly path:
1. `scale_to_vol_target(core, …, "core")` scales core so its standalone annualised vol equals
   `ρ_core × σ_portfolio = 0.55 × 0.15 ≈ 0.0825` (`sleeve_constructor.py:207–208`).
2. `combine_sleeves(...)` then multiplies each sleeve **again** by its capital budget `ρ_core = 0.55`
   (`sleeve_constructor.py:256–258`).

The risk fraction `ρ` is counted twice: core enters at `0.55²`, tactical at `0.35²`, hedge at
`0.10²`. The book runs at roughly **half** its intended vol, and the sleeve mix is distorted (squaring
compresses the larger sleeves more, so core's risk share falls below design). The 14–15% vol target
cannot be met.

### Remediation

Pick **one** mechanism and make `combine_sleeves` consistent with it. Preferred: keep
`scale_to_vol_target` as the single place the budget is applied, and have `combine_sleeves` sum the
already-vol-scaled sleeves with **unit** weight:

```python
def combine_sleeves(self, core, tactical, hedge):
    """Sum vol-scaled sleeves. Each sleeve has ALREADY been scaled to its
    risk budget by scale_to_vol_target; do NOT re-apply sleeve weights here.
    """
    combined: dict[str, float] = {}
    for sleeve in (core, tactical, hedge):
        for ticker, w in sleeve.items():
            combined[ticker] = combined.get(ticker, 0.0) + float(w)
    return pd.Series(combined)
```

Update the caller in `rebalance_engine.py` (≈ 238) to the new signature (drop the
`self._sleeve_weights` argument). **Guard the path where `cov_matrix is None`** (≈ 224–235): in that
fallback the sleeves are *not* vol-scaled, so summing them with unit weight would over-allocate.
In that branch only, fall back to applying the capital budgets once (the old `combine_sleeves`
behaviour) — or, cleaner, refuse to rebalance without a covariance estimate and emit an alert
(prices should always be present in practice). Implement the alert-and-skip; document it.

### Acceptance
- With a synthetic covariance matrix and known sleeve weights, the **combined** portfolio's ex-ante
  annualised vol (computed as `√(252 · wᵀΣw)` on the daily cov) is within ~10% of
  `σ_portfolio = 0.15` — not ~0.075.
- The realised risk *share* of each sleeve approximately matches `ρ_core : ρ_tactical : ρ_hedge`
  (0.55 : 0.35 : 0.10), not their squares.
- A regression test asserts `combine_sleeves` no longer multiplies by sleeve weights.

---

## A3 — `normalise_to_budget` reverses the leverage cap  ★ High  `DISCUSS`

**Files:** `portfolio/constraint_checker.py` (`check` step 4 ≈ 116–124, `normalise_to_budget`
≈ 137–167), `execution/rebalance_engine.py` (≈ 249–252).

### Problem

The monthly sequence is `check()` → `normalise_to_budget()`. `check()` step 4 scales the whole book
down if gross > 1.2× (the leverage cap). `normalise_to_budget` then rescales the **long** book to sum
to 1.0 (`constraint_checker.py:160–166`), re-inflating exactly the exposure the cap removed and
leaving shorts untouched. After a leverage breach, gross can re-exceed 1.2×. Normalisation runs last,
so it wins.

There is also an unstated target ambiguity: forcing longs to sum to 1.0 makes the book always ~100%
net long regardless of the hedge overlay. Decide explicitly what the target is.

### Remediation

1. **Order/fixed-point fix (required).** After `normalise_to_budget`, re-check the leverage cap (or,
   better, fold normalisation *into* `check` so the leverage step is the last operation and is
   idempotent). Concretely: normalise the long book to the long budget **first**, then apply the
   leverage cap on the resulting gross, and do not normalise again afterwards.
2. **Target definition (`DISCUSS` — pick the conservative default).** Default: the portfolio targets
   **100% net long + a gross-bounded hedge overlay**. That means: long book normalised to 1.0; hedge
   shorts add gross up to the 1.2× cap; if `long_gross + |short_gross| > 1.2`, scale **the shorts
   only** down to fit (shrinking the hedge first preserves the core long thesis). Implement this and
   mark `# TODO(strategy-review)` so we can reconsider whether the hedge should instead be
   dollar-neutral against a carve-out of the long book.

```python
def finalise(self, weights, commodity_map, is_hedge=None):
    """Apply caps, normalise the long book, then bound gross — in an order
    that is a fixed point (re-running does not change the result)."""
    w, violations = self.check(weights, commodity_map, is_hedge)   # caps + min size
    # normalise long book to 1.0
    long_sum = w[w > 0].sum()
    if long_sum > 0:
        w[w > 0] *= 1.0 / long_sum
    # bound gross by shrinking shorts first, then everything if still over
    gross = w.abs().sum()
    if gross > self._max_leverage:
        short_mask = w < 0
        excess = gross - self._max_leverage
        short_gross = w[short_mask].abs().sum()
        if short_gross >= excess:
            w[short_mask] *= (short_gross - excess) / short_gross
        else:
            w *= self._max_leverage / gross
        violations.append(f"Gross bounded to {self._max_leverage}×.")
    return w, violations
```

Replace the `check(...)` → `normalise_to_budget(...)` pair in `rebalance_engine.py` with a single
`finalise(...)` call.

### Acceptance
- A synthetic portfolio that breaches 1.2× gross is brought to **exactly** ≤ 1.2× after `finalise`,
  and **re-running** `finalise` on the output leaves it unchanged (idempotence / fixed point).
- Long book sums to 1.0 (±1e-9); shorts are shrunk before longs when bounding gross.
- Unit test asserts gross ≤ `max_leverage` post-finalise in the breach case.

---

## A4 — NAV reserve-life truncation + non-differentiating premiums  Medium

**Files:** `jobs/quarterly.py` (production-schedule build ≈ 116–133), `metrics/nav_model.py`
(`_compute_operational_nav` ≈ 366 exploration premium; `_compute_streaming_nav` ≈ 415–417 PE
fallback).

### Problem

1. **Reserve-life truncation.** `for yr in range(1, int(reserve_life) + 1)` truncates the fractional
   year. A 12.7-year life is modelled as 12 years; the 0.7 is dropped. The understatement is
   **correlated with reserve life**, so it biases the Quality/Value ranking toward short-life names —
   a systematic cross-sectional distortion, not just a level error.
2. **Flat exploration premium.** `nav_pre_debt *= (1 + 0.15)` applies an identical 15% uplift to every
   operational name. A constant multiplier on the NAV *level* washes out of the P/NAV cross-sectional
   ranking (it is a scalar), so it adds nothing to selection while inflating absolute NAV.
3. **Streaming PE-on-revenue.** The fallback multiplies royalty *revenue* by 30× and labels it PE.
   This conflates a revenue multiple with an earnings multiple and makes streamers ranked via the
   fallback non-comparable to those ranked via the GEO-DCF branch.

### Remediation

1. **Prorate the final year.** Model `floor(reserve_life)` full years plus a fractional final year:

```python
full_years = int(reserve_life)
for yr in range(1, full_years + 1):
    prod_rows.append({"ticker": ticker, "year": yr, "production_koz": prod_koz})
frac = reserve_life - full_years
if frac > 1e-6:
    prod_rows.append({"ticker": ticker, "year": full_years + 1,
                      "production_koz": prod_koz * frac})
```

2. **Make the premium differentiating or drop it (`DISCUSS`).** Default: tie it to the
   resource-to-reserve ratio (more upside optionality where resources exceed reserves) so it varies
   cross-sectionally; if that data is unavailable, **set it to 0.0** rather than a flat 15% that does
   nothing for ranking. Mark `# TODO(strategy-review)`.
3. **Relabel and isolate the streaming fallback.** Rename to reflect it is a revenue multiple, and add
   a clear `# TODO(strategy-review)` noting GEO-DCF and revenue-multiple NAVs are not directly
   comparable; prefer GEO-DCF whenever GEO data exists (already the case).

### Acceptance
- Two names identical except reserve life (10.0 vs 10.9 years) now produce NAVs differing by ~9%, not
  0% (proration captures the fractional year). Unit test on `_compute_operational_nav` with a one-name
  synthetic schedule.
- With `exploration_premium = 0`, NAV equals the un-premium NAV; with a resource-ratio-driven premium,
  two names with different resource/reserve ratios get different uplifts.
- No silent crash when a streamer hits the revenue-multiple branch; the branch is commented as
  non-DCF-comparable.

---

## A5 — Tactical sizing not risk-based; hedge not commodity-neutral  Medium  `DISCUSS`

**Files:** `portfolio/sleeve_constructor.py` (`build_tactical_sleeve` ≈ 98–143, `build_hedge_sleeve`
≈ 145–178).

### Problem

1. **Tactical sizing.** `weights = top.clip(lower=0.0); weights /= w_sum` sizes positions by raw
   z-score magnitude. A 2.5σ name gets ~3× the weight of a 0.8σ name purely from score scale — not an
   economically motivated sizing, and unstable (z-scores are arbitrary-scale). The core sleeve sizes
   by risk parity; tactical does not.
2. **Hedge neutrality.** `build_hedge_sleeve` shorts the bottom-N across the **whole universe**,
   ignoring the within-commodity pairing the manual specifies ("long best / short worst *within each
   commodity*", §5.1). As written the sleeve can be net-short a commodity rather than commodity-neutral.

### Remediation

1. **Risk-based tactical weights.** Pass the risk-parity weights into `build_tactical_sleeve` (as core
   already receives them) and size the selected top-N by inverse-vol / risk-parity within the sleeve,
   using the *blend* only for **selection** (which names) not **sizing** (how much). Alternatively, a
   rank- or softmax-transform of the blend decouples sizing from raw z-score scale. Default to
   risk-parity sizing for consistency with core; `# TODO(strategy-review)` the choice.
2. **Commodity-neutral hedge.** Rebuild the hedge as paired long/short **within each commodity**: for
   each commodity with ≥ 2 names, long the top-scoring and short the bottom-scoring, sized so each
   commodity's net hedge exposure ≈ 0. Only commodities with sufficient names participate. This makes
   the sleeve a within-commodity spread (its documented purpose) rather than a cross-commodity
   directional short.

```python
def build_hedge_sleeve(self, composite_scores, cycle_phase, commodity_map, ...):
    """Dollar-neutral long-best / short-worst pairs WITHIN each commodity."""
    legs = []
    by_commodity = group composite_scores by commodity_map
    for commodity, scores in by_commodity:
        if len(scores) < 2:
            continue
        legs.append((+w, scores.idxmax()))   # long best in commodity
        legs.append((-w, scores.idxmin()))   # short worst in commodity
    # size so each commodity pair nets ~0; in downcycle, allow a net-short tilt
    ...
```

Update both call sites (`rebalance_engine.py:222`, and the weekly tactical path if it builds a hedge)
to pass `commodity_map`.

### Acceptance
- Tactical weights for two selected names with z-scores 2.5 and 0.8 but equal vol are now equal (or
  vol-driven), not in a 3:1 ratio. Unit test.
- The hedge sleeve, summed by commodity, is ≈ 0 net per commodity in non-downcycle phases (unit test
  with a two-commodity synthetic universe). Cross-commodity directional exposure is eliminated outside
  the explicit downcycle tilt.

---

## Cross-cutting acceptance gate (definition of "alpha logic corrected")

After A1–A5, run the monthly `_logic` against a small synthetic seeded store and assert:

1. **Active score depends on benchmark weights** — changing a name's shadow weight changes its active
   rank (A1).
2. **Ex-ante portfolio vol ≈ target** (~15%, not ~7.5%) and sleeve risk shares match design (A2).
3. **Gross ≤ 1.2× and `finalise` is idempotent** after a synthetic leverage breach (A3).
4. **NAV ranking responds to fractional reserve life**; flat premium no longer the only differentiator
   (A4).
5. **Tactical sizing is risk-based; hedge nets ~0 per commodity** outside downcycle (A5).
6. **Test suite green**, with a new regression test per task (A1–A5).
7. Re-run the **consolidation** acceptance gate (from the prior brief) to confirm no regression in the
   staleness/weights/composite wiring.

---

## Notes for the agent

- A1, A3, A4-#2, A5 contain `DISCUSS` choices. Implement the stated conservative default, leave
  `# TODO(strategy-review)`, and note the choice in the commit message. The backtest phase will
  calibrate `lam` (A1), the hedge tilt (A3/A5), and the exploration premium (A4).
- Do **not** change factor definitions, the regime grid, or the hard-limit *values*. These fixes
  change how existing pieces compose, which is enough to make the backtest meaningful.
- Every fix here changes backtested numbers. That is expected and correct — the point is that the
  numbers will now reflect the documented strategy.
