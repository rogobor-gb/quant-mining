# Development history

Internal engineering briefs from the consolidation and alpha-logic-fix
phases (May–June 2026). Kept for context on *why* the code looks the way
it does — not primary documentation. Start with `docs/strategy_manual.md`,
`docs/architecture.md`, and the top-level `README.md` instead.

- `mining_quantamental_system.md` — the original full technical spec draft.
  Superseded by `SPEC.md` + `docs/strategy_manual.md` + `docs/data_guide.md`
  as the canonical reference; kept here for the detail those don't cover.
- `20260529-CONSOLIDATION_AGENT_BRIEF.md` — the brief that drove the
  consolidation pass referenced in the main README's Status section.
- `ADR-001-alpha-logic.md` — architecture-decision record for the alpha-logic
  corrections in `20260530-ALPHA_FIX_BRIEF_A1-A5.md`.
- `20260530-ALPHA_FIX_BRIEF_A1-A5.md` — five defects fixed in the
  score → sleeve → constraint wiring.
- `BACKTESTER_MODULE_BRIEF_B1-B8.md` — design brief for
  `src/mining_quant/backtest/`.
- `MINE_OUTPUT_BRIEF.md` — the producer/consumer file contract between this
  system and the external IB index-tracking platform it feeds.

Two of these briefs originally contained real (since-rotated) API key
fragments from a documented incident; those values are redacted in place.
