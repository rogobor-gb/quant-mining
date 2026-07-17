# ADR-001 — Alpha-Logic Corrections and Open Strategy Questions

*Status: proposed (implement via `ALPHA_FIX_BRIEF_A1-A5.md`)*
*Date: 2026-05-30*
*Supersedes nothing. Read alongside `strategy_manual.md`.*

This record exists so that the *reasoning* behind the A1–A5 fixes is not lost. Several of these bugs
are easy to silently re-introduce because the broken code "looks plausible" (subtracting a benchmark
mean, multiplying by a risk fraction, normalising to 1.0). The intent below should be cited in code
comments at each fix site.

---

## Context

The consolidation phase made the system internally consistent (composite reflects Q+V+M, staleness
gates live, jobs mutually consistent). A subsequent audit of the alpha-generation layer (NAV →
scores → sleeves → constraints) found five defects in how correct components *compose*. The
risk-parity optimiser and the NAV DCF are individually sound; the defects are in the wiring between
them.

---

## Decisions

### D1 — Benchmark-relative tilt must act per name, not via a scalar (A1)

**Decision.** The active score subtracts a **per-name** benchmark-weight term, not the portfolio-level
mean composite. Subtracting a scalar and re-z-scoring is the identity transform and was a no-op.

**Rationale.** The strategy's edge over a passive mining ETF (manual §7) requires expressing *which*
names the benchmark over/under-weights. That information lives in the per-name shadow weights, which
were being collapsed to a single number and discarded.

**Open question (`strategy-review`).** Whether to use the composite-tilt formulation (default,
`lam`-weighted) or full active-weight (portfolio − benchmark) construction at the sleeve stage. `lam`
is uncalibrated; the backtest sets it by measuring active-return IC vs. the benchmark blend.

### D2 — The sleeve risk budget is applied exactly once (A2)

**Decision.** `scale_to_vol_target` is the single place the risk fraction `ρ_sleeve` enters.
`combine_sleeves` sums the already-scaled sleeves with unit weight.

**Rationale.** Applying `ρ` in both functions squared it, running the book at ~half its vol target and
distorting the sleeve mix. The vol-targeting equation `σ_sleeve = ρ_sleeve · σ_portfolio` is the
canonical definition (manual §5.2); it must not be re-applied as a capital budget afterwards.

**Guard.** When no covariance estimate is available, the system **alerts and skips** the rebalance
rather than combining un-scaled sleeves (which would silently over-allocate).

### D3 — Constraint application is a fixed point; gross is bounded last (A3)

**Decision.** Caps → long-book normalisation → gross bound, in that order, implemented so that
re-running the routine does not change the result (idempotence). Shorts are shrunk before longs when
bounding gross.

**Rationale.** Normalising the long book *after* the leverage cap re-inflated the exposure the cap had
removed. The target is **100% net long + a gross-bounded hedge overlay**; shrinking the hedge first
preserves the long thesis under a gross breach.

**Open question (`strategy-review`).** Whether the hedge should instead be dollar-neutral against a
carve-out of the long book rather than an additive gross overlay. Revisit after the backtest shows the
hedge's realised contribution.

### D4 — NAV inputs must differentiate names, not just shift levels (A4)

**Decision.** (a) Reserve-life schedules prorate the fractional final year instead of truncating.
(b) The exploration premium is either name-specific (resource/reserve ratio) or zero — never a flat
constant. (c) The streaming revenue-multiple fallback is labelled as such and GEO-DCF is preferred.

**Rationale.** A constant multiplier on the NAV level washes out of the P/NAV *ranking*; truncating
reserve life introduces a distortion **correlated with reserve life**, biasing selection toward
short-life names. Anything that does not vary cross-sectionally cannot add ranking signal.

### D5 — Sizing is risk-based; the hedge is commodity-neutral (A5)

**Decision.** The tactical sleeve selects names by the active/momentum blend but **sizes** them by
risk parity (consistent with core). The hedge is built as long-best/short-worst pairs **within each
commodity**, netting ~0 per commodity outside an explicit downcycle tilt.

**Rationale.** Sizing by raw z-score magnitude is unstable and not economically motivated. A hedge that
shorts the universe-wide bottom-N can be net-short a commodity, contradicting its documented purpose as
a within-commodity spread (manual §5.1).

---

## Consequences

- **All backtested numbers change.** This is intended: post-fix numbers reflect the documented
  strategy. Any pre-fix performance figures are void.
- Five `# TODO(strategy-review)` markers are introduced (`lam`, hedge tilt, exploration premium,
  tactical sizing transform, streaming comparability). These are the inputs to the walk-forward
  backtest, joined by the five consolidation-phase TODOs (mid-cycle EBITDA proxy, momentum weights,
  weekly buffer, trend-band σ, confusion matrix).
- The active-score reporting number (`compute_shadow_composite_score`) is retained for the email brief
  but no longer drives selection.

---

## Documentation updates required (fold into the fix PR)

The agent implementing A1–A5 should also make these doc edits so the manual stops describing the
broken behaviour:

1. **`strategy_manual.md` §5.2 ("How Composite Scores Become Weights").** Replace the description of
   the active score with the per-name benchmark-tilt definition (D1). State explicitly that the active
   score is *not* `composite − mean(benchmark composite)`.
2. **`strategy_manual.md` §5.2 step 3 (vol scaling).** Add one sentence: the risk fraction is applied
   once, in vol-scaling; sleeves are then summed, not re-weighted (D2).
3. **`strategy_manual.md` §5.3 (hard limits).** Note that constraint enforcement is a fixed point and
   that gross is bounded by shrinking the hedge first (D3).
4. **`strategy_manual.md` §5.1 (hedge sleeve).** Confirm the within-commodity pairing is what the code
   does (D5) — it currently *describes* this but the code did not implement it.
5. **Add a short "Known limitations / open calibration items" appendix** to `strategy_manual.md`
   listing the ten `TODO(strategy-review)` items (five from consolidation, five from this ADR) with a
   one-line description each, so the backtest phase has a single checklist. Keep it to one screen.
6. **Do not** create new top-level docs beyond this ADR. The project already has enough markdown; the
   manual + data guide + this ADR + the post-briefing is the right surface. Prefer editing the manual
   over adding files.

---

## What this ADR deliberately does NOT decide

- Factor *definitions* (Quality/Value/Momentum components and weights) — unchanged here; calibrated in
  the backtest.
- The regime grid and thresholds — unchanged; the trend-band σ is a separate backtest item.
- Whether the strategy has sufficient edge to deploy — that is the backtest's job (compute factor IC
  and breadth first; the fundamental law of active management bounds the achievable IR at
  `IC · √breadth`, and with ~34 names clustered into ~6 commodity bets the breadth is small).
