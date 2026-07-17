# Mining Quantamental Investment System
### Architecture & Project Specification — v2.0

---

## Table of Contents

1. [Purpose & Scope](#1-purpose--scope)
2. [System Architecture](#2-system-architecture)
3. [Layer 1 — Value Drivers in Mining Firms](#3-layer-1--value-drivers-in-mining-firms)
4. [Layer 2 — Commodity Cycle Regime (2D)](#4-layer-2--commodity-cycle-regime-2d)
5. [Layer 3 — Firm-Level Fundamental Scoring](#5-layer-3--firm-level-fundamental-scoring)
6. [Layer 4 — NAV Model & Active Score vs. Benchmark](#6-layer-4--nav-model--active-score-vs-benchmark)
7. [Layer 5 — Portfolio Construction](#7-layer-5--portfolio-construction)
8. [Layer 6 — Automated Routine & Job Outputs](#8-layer-6--automated-routine--job-outputs)
9. [Data Sources & Point-in-Time Discipline](#9-data-sources--point-in-time-discipline)
10. [Backtest Protocol](#10-backtest-protocol)
11. [Roadmap](#11-roadmap)
12. [Appendix A — FMP Endpoint Mapping](#appendix-a--fmp-endpoint-mapping)
13. [Appendix B — Windows Task Scheduler Setup](#appendix-b--windows-task-scheduler-setup)
14. [Appendix C — Claude Cowork Output Schema](#appendix-c--claude-cowork-output-schema)

---

FRED_API_KEY=<REDACTED>
FMP_API_KEY=<REDACTED>

---

## 1. Purpose & Scope

### 1.1 Purpose

A **quantamental investment system** for developed-market (DM) mining equities. The design integrates:

- **Fundamental analysis** of mining economics: unit cost position, reserve quality, balance-sheet resilience, and capital discipline across the cycle.
- **Quantitative methods** for cross-sectional scoring, factor construction, and automated rebalancing.

The goal is to make investment judgment **scalable, consistent, and auditable** — every position is traceable to a signal, every signal to a fundamental driver, every fundamental to a data source and a publication date.

### 1.2 Investment Thesis

Mining equity returns are dominated by the **commodity cycle**. Firms are price-takers on revenue; the sources of cross-sectional differentiation are:

- **Cost position** — unit AISC vs. the global cost curve.
- **Reserve longevity and grade** — years of economic production at mid-cycle prices.
- **Balance-sheet durability** — survival through trough years.
- **Capital allocation** — discipline at peaks (avoiding value-destructive M&A and capex).

A cycle-blind quant approach will systematically misprice miners at inflection points. A fundamentals-only approach will miss relative-value opportunities. The edge lies in **cycle-aware, fundamentally grounded, quantitatively executed** selection.

### 1.3 Scope

| Dimension | Scope |
|---|---|
| **Geography** | DM (US, Canada, Australia, UK, Scandinavia, Japan); selective EM ADRs if liquid |
| **Commodities** | Copper, Gold, Iron Ore, Zinc, Nickel, Silver, Lithium, Aluminium, PGM |
| **Universe size** | 40–80 names (market cap > $500M, ADV > $5M) |
| **Benchmark** | Blended: 50% PICK + 30% XME + 20% MNRS (configurable in `portfolio_limits.yaml`) |
| **Horizon** | Core sleeve: medium-term (months); Tactical: weeks; Hedge: event-driven |

### 1.4 Objectives

1. **Alpha generation** — systematic outperformance vs. the ETF blend through stock selection and cycle tilts.
2. **Risk management** — explicit commodity-concentration, single-name, and leverage limits.
3. **Automation** — daily/weekly/monthly/quarterly pipelines with markdown reports reviewable in Claude Cowork.
4. **Transparency** — every score and trade explainable and auditable to its driver.

---

## 2. System Architecture

Six layers. The cycle regime and the NAV model are the two macro anchors; everything else is cross-sectional.

```
┌──────────────────────────────────────────────────────────────┐
│            LAYER 2 — COMMODITY CYCLE REGIME (2D)              │
│   ┌─────────────────┐          ┌──────────────────────┐       │
│   │  Price LEVEL    │    ×     │  Price TREND         │       │
│   │ (vs mid-cycle)  │          │ (smoothed momentum)  │       │
│   └─────────────────┘          └──────────────────────┘       │
│                 → Phase ∈ {Trough, Early Up, Mid Up,          │
│                            Late Up, Downcycle}                │
└──────────────────────────┬───────────────────────────────────┘
                           │ gates α, β, γ weights
             ┌─────────────┼─────────────┐
             ▼             ▼             ▼
      ┌───────────┐ ┌──────────┐ ┌──────────────┐
      │  QUALITY  │ │   VALUE  │ │   MOMENTUM   │
      │  (month)  │ │  (week)  │ │   (day/week) │
      └─────┬─────┘ └────┬─────┘ └──────┬───────┘
            │            │              │
            └────────────┼──────────────┘
                         ▼
                ┌──────────────────┐
                │ COMPOSITE SCORE  │
                │ α·Q + β·V + γ·M  │
                │ (re-z-scored)    │
                └────────┬─────────┘
                         ▼
              ┌──────────────────────────┐
              │ LAYER 4 — NAV MODEL      │
              │ Depletion DCF, ARO, tax  │
              │ Active Score vs. ETF     │
              └──────────┬───────────────┘
                         ▼
              ┌──────────────────────────┐
              │ LAYER 5 — PORTFOLIO      │
              │ Core / Tactical / Hedge  │
              │ Vol-targeted sleeves     │
              │ Hard limits, TC model    │
              └──────────────────────────┘
```

---

## 3. Layer 1 — Value Drivers in Mining Firms

The fundamental economic identity, per mine, per year:

$$
\pi_{i,t} = q_{i,t} \cdot (P_{i,t} - C_{i,t}) \cdot (1 - \tau) - \mathrm{CapEx}^{\text{growth}}_{i,t} - \Delta\mathrm{WC}_{i,t}
$$

where $q$ is production, $P$ is realised price, $C$ is AISC (which already includes sustaining capex, royalties, and site G&A), $\tau$ is the effective tax rate. **Sustaining capex sits inside AISC — do not double-count when modeling FCF.**

### 3.1 Core Metrics

| Metric | Definition | Why It Matters |
|---|---|---|
| **AISC** | All-In Sustaining Cost ($/unit produced) | Economic break-even; superior to "cash cost" for peer comparison |
| **NAV** | Depletion-DCF over reserves at mid-cycle price | Primary valuation anchor (see §6) |
| **P/NAV** | Market cap / NAV | Mining equivalent of P/Book; mean-reverts conditionally (see §3.4) |
| **EV/EBITDA (mid-cycle)** | EV / EBITDA computed at mid-cycle price | Cross-sectional rank; **never spot** |
| **Reserve Life** | P+P reserves / annual production | Asset-base longevity |
| **ND/EBITDA** | Net debt incl. streams + leases / mid-cycle EBITDA | Balance-sheet stress measure |
| **FCF Yield (spot, mid-cycle)** | Report both; divergence measures cycle position | Tells you where in the cycle you are paying |
| **ROIC − WACC** | Trailing 5-year average, cycle-normalised | Capital-allocation quality |

### 3.2 Accounting Adjustments (applied in `metrics/`)

- **Capitalise** exploration expenditure where it builds future reserves; expense it where it is maintenance.
- **Depletion-adjusted earnings** — reported depreciation often understates reserve consumption; use a reserve-weighted depletion schedule.
- **Asset Retirement Obligation (ARO)** — add present-valued reclamation liabilities to enterprise value (debt-equivalent).
- **Streaming / royalty obligations** — treat as revenue-linked debt; adjust EV and NAV accordingly.
- **Hedging positions** — strip mark-to-market gains/losses to see underlying economics.
- **Currency of cost base** — AUD/ZAR/CLP-heavy miners have cost curves that move with FX. Normalise AISC to USD at trailing 90-day average FX to avoid spot-FX noise in rankings.

### 3.3 By-Product Credit Normalisation (**critical**)

Miners report AISC using one of two conventions:

- **Co-product**: cost allocated across commodities by revenue share.
- **By-product**: by-product revenue netted against primary-commodity cost → headline AISC can be near zero or negative.

Example: a copper-gold mine with 20% gold revenue. Reported "AISC net of gold credit" of $1.50/lb Cu is *not* comparable to a pure-play copper miner's $2.80/lb AISC.

**System policy**: normalise all AISC to co-product accounting for cross-sectional ranking. Back out the by-product credit and re-allocate by revenue share. Store both `aisc_reported` and `aisc_coproduct` in the fundamentals store.

### 3.4 Streaming & Royalty Firms

Firms like Franco-Nevada (FNV), Wheaton Precious Metals (WPM), Royal Gold, and Sandstorm do **not** have operational AISC. They have:

- A contractual stream price per unit (typically 20–30% of spot).
- No exposure to cost inflation or operational risk.
- Revenue tied to underlying mine production schedules.

They must be routed through a **separate NAV model** (streaming cash-flow DCF, no operational AISC). Flag them in `universe.yaml` with `type: streaming`. Their Quality score uses counterparty-risk and portfolio-diversification metrics instead of AISC rank.

---

## 4. Layer 2 — Commodity Cycle Regime (2D)

### 4.1 Why a scalar is insufficient

A commodity cycle is, literally, cyclical. A single monotone "Cycle Score" cannot separate **Late Upcycle** (prices high, still rising) from **Downcycle** (prices high, falling): both look identical on any level-only metric. This system uses **two orthogonal dimensions**: price **level** and price **trend**.

### 4.2 Dimensions

**Level** — where are prices relative to a long-run norm?

$$
L_{c,t} = \log\!\left(\frac{P_{c,t}}{\bar{P}_c}\right)
$$

where $\bar{P}_c$ is the **mid-cycle price** for commodity $c$ (see §4.4). Classified into terciles of the trailing 15-year distribution:

- $L \le \text{P33}$ → **Low**
- $\text{P33} < L \le \text{P67}$ → **Mid**
- $L > \text{P67}$ → **High**

**Trend** — is the price rising or falling on a medium-horizon, smoothed basis?

$$
T_{c,t} = \mathrm{EMA}_{3\mathrm{m}}\!\left[\log P_{c,t} - \log P_{c,t-6\mathrm{m}}\right]
$$

Classified by sign and magnitude against the trailing 10-year standard deviation $\sigma_T$:

- $T_{c,t} < -0.5\,\sigma_T$ → **Falling**
- $|T_{c,t}| \le 0.5\,\sigma_T$ → **Flat**
- $T_{c,t} > 0.5\,\sigma_T$ → **Rising**

### 4.3 Phase Grid

A 3×3 grid collapses to five phases:

| Level \ Trend | Falling | Flat | Rising |
|---|---|---|---|
| **High** | Downcycle | Late Upcycle | Late Upcycle |
| **Mid** | Downcycle | Mid Upcycle | Mid Upcycle |
| **Low** | Trough | Trough | Early Upcycle |

This collapse is deliberate: Low+Rising = the inflection that defines Early Upcycle; High+Falling = the inflection that defines Downcycle. Five phases × three commodity baskets (precious, base, battery) = up to 15 regime contexts; in practice we use a single "portfolio regime" driven by the USD-weighted basket of Copper, Iron Ore, and Gold.

### 4.4 Mid-Cycle Price Definition

For each commodity $c$:

$$
\bar{P}_c = \max\!\Big(\,\mathrm{median}\!\left[P_{c,t-15y:t}^{\text{real}}\right],\; \mathrm{Q}_{75}\!\left[\mathrm{AISC}_c\right]\Big)
$$

- First term: trailing 15-year median of real (CPI-deflated to today) prices.
- Second term: 75th percentile of the global cost curve — a floor preventing "mid-cycle" from falling below sustaining levels.

Stored in `data/processed/mid_cycle_prices.parquet`, refreshed monthly.

### 4.5 Phase-Conditional Positioning & Factor Weights

| Phase | Characteristics | Stance | α (Q) | β (V) | γ (M) |
|---|---|---|---|---|---|
| **Trough** | Prices near AISC, distress, capex cuts | Accumulate survivors — low AISC, long reserve life, strong B/S | 0.50 | 0.35 | 0.15 |
| **Early Upcycle** | Low level + rising trend; inventories drawing | Buy high-beta, leveraged names; overweight momentum | 0.25 | 0.30 | 0.45 |
| **Mid Upcycle** | Mid level + rising trend; margin expansion | Balanced; rotate to quality FCF | 0.35 | 0.30 | 0.35 |
| **Late Upcycle** | High level + rising/flat trend; capex surge | Reduce beta; low-AISC, capital-disciplined | 0.50 | 0.20 | 0.30 |
| **Downcycle** | Mid/high level + falling trend; earnings cuts | Underweight sector; short/hedge high-cost, over-levered | 0.55 | 0.25 | 0.20 |

### 4.6 Signals That Feed the Regime (Not the Phase Label)

The **level** and **trend** are computed directly from commodity prices; they do **not** depend on other signals. The following indicators are monitored for *corroboration* and early-warning only — they are **not** used to classify the phase (that was the flaw in v1, which double-counted momentum in both cycle and factor scores).

**Daily**
- Spot prices: Cu, Au, Fe, Zn, Ni, Ag, Li, Al.
- Futures curve shape (contango/backwardation) — front vs. back contract.
- USD Index (DXY), 10-year real yield (DFII10).

**Weekly**
- LME / SHFE inventory levels (industrial metals).
- High-yield credit spreads (leading risk-appetite indicator).
- Consensus EPS revisions, 4-week window.

**Monthly**
- China NBS & Caixin Manufacturing PMI.
- Global steel output; iron-ore port inventories.
- Central-bank gold purchases (precious-metals flow).
- Baltic Dry Index.
- Updated cost-curve snapshots (Wood Mac / S&P Global annual → quarterly if available).

These feed the **corroboration report**, not the phase classifier (Section 8.4).

---

## 5. Layer 3 — Firm-Level Fundamental Scoring

Each firm receives a **Composite Score** built from three sub-scores operating at different refresh frequencies. All scores are **cross-sectionally z-scored** within the universe before combining, and the composite is **re-z-scored**.

### 5.1 Quality Score (monthly)

Structural firm quality, independent of market pricing.

| Sub-factor | Signal | Direction |
|---|---|---|
| Cost position | AISC percentile (co-product normalised) vs. universe | Lower AISC → higher |
| Reserve longevity | Reserve life (years) | Longer → higher |
| Balance sheet | Composite of ND/EBITDA, interest coverage, liquidity | Stronger → higher |
| Capital allocation | 5-year avg (ROIC − WACC) | Higher → higher |
| Earnings quality | FCF / Net Income (cash conversion) | Higher → higher |

### 5.2 Value Score (weekly)

Whether the firm is cheap vs. its own fundamentals and history. **Revisions moved to Momentum.**

| Sub-factor | Signal | Direction |
|---|---|---|
| P/NAV | Current P/NAV vs. 3-year own history percentile, **gated** (see below) | Lower percentile → higher |
| EV/EBITDA | Mid-cycle normalised, vs. peers | Lower relative → higher |
| Spot vs. mid-cycle FCF yield | Both; signal = (mid-cycle FCF yield) | Higher → higher |
| Dividend yield | Covered by mid-cycle FCF | Higher & covered → higher |

**P/NAV gating rule**: a persistent P/NAV discount is a buy signal *only if* the commodity is not in the bottom quintile of its trailing 3-year drawdown. In deep Downcycle, a discount often reflects reserve impairment, not mispricing.

### 5.3 Momentum Score (daily/weekly)

Price and fundamental trends.

| Sub-factor | Signal | Direction |
|---|---|---|
| Price momentum | 12-1 month total return (skip last month) | Positive → higher |
| Short-term reversal | 1-month return | Contrarian (negative → higher) |
| Earnings revisions | 4-week consensus EPS change (%) | Positive → higher |
| Commodity trend | Primary commodity 3-month smoothed return | Positive → higher |

### 5.4 Composite Score

$$
\mathrm{Composite}_i = \alpha \cdot z(Q_i) + \beta \cdot z(V_i) + \gamma \cdot z(M_i), \quad \text{then re-}z
$$

with $(\alpha, \beta, \gamma)$ set by the current Phase (§4.5). Coverage rule: if any factor has fewer than 70% of universe names with valid inputs, that factor is flagged and the composite is **not** published for that day — a coverage warning is written to the report.

---

## 6. Layer 4 — NAV Model & Active Score vs. Benchmark

### 6.1 NAV Formula (Depletion DCF)

For each firm $f$ with mines $\{i\}$ and $T_i$ years of reserves at mine $i$:

$$
\boxed{\;
\mathrm{NAV}_f = \sum_{i}\sum_{t=1}^{T_i} \frac{q_{i,t}\,\big(\bar{P}_{c(i)} - C_{i,t}\big)(1-\tau_f)}{(1+r)^{t}} \;+\; V^{\text{opt}}_f \;-\; \mathrm{ND}_f \;-\; \mathrm{ARO}_f \;-\; \mathrm{G\!A}^{\text{cap}}_f
\;}
$$

where:

- $q_{i,t}$ — production schedule (units/yr), honouring reserve constraints and grade decline.
- $\bar{P}_{c(i)}$ — mid-cycle price for commodity $c$ at mine $i$ (§4.4).
- $C_{i,t}$ — AISC trajectory; **sustaining capex already included**; no double-count.
- $\tau_f$ — effective jurisdictional tax rate.
- $r$ — real WACC; default 8% for producers, 10% for single-asset / developer names.
- $V^{\text{opt}}_f$ — exploration optionality premium on undeveloped resources; computed as a Black-Scholes-style real option (volatility = trailing 3-year log-price σ, time to expiry = licence life), or a crude 10–20% of base NAV where insufficient data.
- $\mathrm{ND}_f$ — net debt incl. finance leases and streaming obligations (PV of future stream payments).
- $\mathrm{ARO}_f$ — discounted asset-retirement (reclamation) obligations.
- $\mathrm{G\!A}^{\text{cap}}_f$ — corporate G&A capitalised at WACC (perpetuity approximation).

Implied fair value per share: $\mathrm{NAV}_f / \mathrm{shares}_f$.
P/NAV premium/discount: $\mathrm{Price}_f / (\mathrm{NAV}_f / \mathrm{shares}_f) - 1$.

### 6.2 Sensitivity Reporting

For each NAV output, publish sensitivity tables:

- Price: $\bar{P} \pm 15\%, \pm 30\%$.
- Discount rate: $r \in \{7\%, 8\%, 9\%, 10\%, 12\%\}$.
- AISC: $C \pm 10\%$.

Stored in `reports/monthly/{date}/nav_sensitivity.csv`.

### 6.3 ETF Shadow Portfolio & Active Score

Benchmark is the **blended ETF** (50% PICK + 30% XME + 20% MNRS, weights in `portfolio_limits.yaml`).

1. Decompose each ETF into constituent weights (issuer CSVs, monthly).
2. Compute the **weighted average composite score** of the blended benchmark: $\bar{s}_{\text{bench}} = \sum_j w_j^{\text{ETF}} \cdot s_j$.
3. For each name $i$: $\mathrm{Active}_i = s_i - \bar{s}_{\text{bench}}$.
4. Cross-sectionally z-score the Active scores for weight derivation.

Positive Active → overweight candidate; negative → underweight/avoid.

**Staleness gate**: if any ETF holdings file is > 45 days old, the shadow portfolio is flagged as stale and active-score rebalances are deferred (report-only).

---

## 7. Layer 5 — Portfolio Construction

### 7.1 Universe Definition

- Source: MSCI World Metals & Mining ∪ STOXX Global Select Metals & Mining ∪ manual DM adds.
- Liquidity filter: market cap > $500M; 60-day ADV > $5M USD.
- Geography: primary listing in DM exchange.
- Data coverage: ≥ 3 years of financial history; AISC disclosure available (or flagged as `type: streaming`).
- Target: 40–80 names. Refreshed quarterly (§8.4).

### 7.2 Three-Sleeve Structure

| Sleeve | Risk Budget | Rebalance | Characteristic |
|---|---|---|---|
| **Core** | 50–60% of portfolio vol | Monthly | Top-quartile composite score; quality-tilted long-only |
| **Tactical** | 30–40% | Weekly | Cycle-phase and commodity-trend driven; higher turnover; higher beta in Early/Mid Upcycle |
| **Hedge** | 10–20% | Weekly / event | Long-top / short-bottom composite pairs within each commodity; event overlays |

### 7.3 Sleeve Vol Targeting (**replaces v1's inverse-vol-only scheme**)

Target annualised portfolio vol $\sigma_p$ (default 14%). Allocate by sleeve:

$$
\sigma_s = \rho_s \cdot \sigma_p, \quad \rho_{\text{core}} = 0.55,\; \rho_{\text{tact}} = 0.35,\; \rho_{\text{hedge}} = 0.10
$$

(treating sleeves as approximately uncorrelated by design; the hedge sleeve is dollar-neutral, reducing cross-correlation further).

Within each sleeve:

1. Raw inverse-vol weights: $\tilde{w}_i \propto 1/\hat{\sigma}_i$ (σ from 60-day daily returns).
2. Compute sleeve raw portfolio vol $\sigma_s^{\text{raw}} = \sqrt{\tilde{w}^\top \Sigma \tilde{w}}$ using a shrunk covariance (Ledoit-Wolf).
3. Scale: $w_i = \tilde{w}_i \cdot (\sigma_s / \sigma_s^{\text{raw}})$.
4. Rescale so sleeve weight sum equals its dollar allocation.

### 7.4 Hard Risk Limits

| Limit | Value |
|---|---|
| Single-name max | 9% of NAV |
| Single-commodity max | 35% of NAV |
| Leverage (gross) | 1.2× |
| Minimum position | 0.5% (below → zeroed) |
| Active Share | target 60–75% vs. benchmark blend |
| Tracking Error | budget 6–10% annualised |

### 7.5 Transaction Cost Model (**participation-aware**)

Per-trade cost, per name $i$:

$$
c_i = \underbrace{\tfrac{1}{2} s_i}_{\text{half-spread}} + \underbrace{k \cdot \hat{\sigma}_i \cdot \sqrt{\tfrac{|\Delta w_i|\cdot\mathrm{AUM}}{\mathrm{ADV}_i}}}_{\text{impact}}
$$

with $k \approx 0.15$ for liquid equity. For ADV < $10M, apply an additional +50 bp floor. Only rebalance if signal change × expected turnover cost > rebalance buffer (5 bp of position).

### 7.6 Order Participation Cap

Max 20% of trailing 20-day ADV in a single trading day. Larger trades are scheduled over multiple days in the execution module.

---

## 8. Layer 6 — Automated Routine & Job Outputs

All jobs are Python modules under `mining_quant.jobs` and are invoked by Windows Task Scheduler (Appendix B). Every job writes:

- **Structured data** to `data/processed/…` (Parquet) and `data/snapshots/{date}/…` (CSV for audit).
- **Markdown report** to `reports/{freq}/{YYYY-MM-DD}/summary.md`, human- and LLM-readable — the Claude Cowork review artefact.
- **Audit log** entry in `data/db/mining_quant.db` with input hashes, row counts, and timings.

See Appendix C for the exact output schema.

### 8.1 Daily (05:30 local, weekdays)

| Task | Output |
|---|---|
| Pull commodity spot + curve shape (yfinance) | `data/processed/commodity_prices.parquet` |
| Pull universe OHLCV + ADV (yfinance) | `data/processed/prices.parquet` |
| Pull macro (FRED: rates, DXY, HY/IG, VIX) | `data/processed/macro.parquet` |
| Update regime (level, trend, phase) | `data/processed/regime.parquet` |
| Refresh Momentum score | `data/processed/momentum.parquet` |
| Flag large moves (> ±5%) and earnings-revision jumps | Alerts section in `summary.md` |
| Composite score (cycle-weighted) | `data/processed/composite.parquet` |

**Report**: `reports/daily/{date}/summary.md` — regime snapshot, top 10 / bottom 10 composite names, alerts, signal coverage %, data freshness matrix.

### 8.2 Weekly (Sunday 06:00 local)

| Task | Output |
|---|---|
| Full Value score refresh (P/NAV vs. history, EV/EBITDA mid-cycle) | `data/processed/value.parquet` |
| Consensus EPS 4-week revisions (FMP analyst-estimates) | `data/processed/revisions.parquet` |
| LME / SHFE inventory update (manual CSV + scraper) | `data/processed/inventories.parquet` |
| Active score vs. ETF blend | `data/processed/active_score.parquet` |
| Tactical sleeve re-weight (buffer-gated) | `reports/weekly/{date}/tactical_target.csv` |
| Hedge sleeve pair review | `reports/weekly/{date}/hedge_pairs.csv` |
| Cycle corroboration panel (inventories, PMI, credit, curve) | `reports/weekly/{date}/cycle_corroboration.md` |

**Report**: `reports/weekly/{date}/summary.md` — active-score top/bottom 15, proposed trades with TC impact, corroboration vs. regime, staleness flags.

### 8.3 Monthly (1st business day, 06:30 local)

| Task | Output |
|---|---|
| Full fundamental pull from FMP (IS/BS/CF, key-metrics, ratios, EV) | `data/processed/fundamentals.parquet` |
| Refresh Quality score (AISC, reserves, ROIC−WACC, B/S) | `data/processed/quality.parquet` |
| NAV model refresh (all non-streaming names) | `data/processed/nav.parquet` + sensitivity CSVs |
| Core sleeve rebalance | `reports/monthly/{date}/core_target.csv` |
| ETF constituent refresh (issuer CSV scrape) | `data/processed/etf_holdings.parquet` |
| Cycle phase audit (level, trend, phase confusion matrix vs. last 12 months) | `reports/monthly/{date}/regime_audit.md` |
| Performance attribution (stock selection, commodity tilt, regime timing) | `reports/monthly/{date}/attribution.csv` |
| Risk report (active share, TE realised, concentrations) | `reports/monthly/{date}/risk.md` |

**Report**: `reports/monthly/{date}/summary.md` — month's P&L decomposition, regime history, core rebalance rationale, data coverage table.

### 8.4 Quarterly (15th of first month after quarter end)

| Task | Output |
|---|---|
| Earnings-season ingestion (FMP pulls quarterly filings post-60-day lag) | |
| NAV recalibration (reserve updates, guidance changes) | `data/processed/nav.parquet` (overwrite) |
| Universe review (liquidity, M&A, delistings; add/remove list) | `reports/quarterly/{date}/universe_delta.md` |
| Signal recalibration (rolling-window backtest, factor weight grid search) | `reports/quarterly/{date}/recalibration.md` |
| Strategy review (cycle-model hit rate, alpha attribution, risk-budget utilisation) | `reports/quarterly/{date}/strategy_review.md` |
| Mid-cycle price refresh (15-year rolling real median) | `data/processed/mid_cycle_prices.parquet` |

**Report**: `reports/quarterly/{date}/summary.md` — strategy diagnostic, proposed parameter changes, PR-style review for Claude Cowork.

### 8.5 Ad-hoc: `python -m mining_quant.jobs.manual`

On-demand entry point for signal dry-runs, parameter experiments, and one-off CSV regenerations. Outputs land in `reports/adhoc/{YYYY-MM-DD-HHMM}/`.

---

## 9. Data Sources & Point-in-Time Discipline

### 9.1 Source Assignment

| Data | Primary | Secondary / Backup | Refresh |
|---|---|---|---|
| OHLCV | yfinance | FMP `/historical-price-full` | Daily |
| Market cap, ADV | yfinance | FMP `/enterprise-values` | Daily |
| Income statement | FMP `/income-statement?period=quarter` | 10-Q / 20-F / ASX manual | Quarterly (with 60d lag) |
| Balance sheet | FMP `/balance-sheet-statement?period=quarter` | Manual | Quarterly |
| Cash flow | FMP `/cash-flow-statement?period=quarter` | Manual | Quarterly |
| Key metrics (EV/EBITDA, ROIC) | FMP `/key-metrics?period=quarter` | Derived in `metrics/` | Quarterly |
| Consensus EPS, revisions | FMP `/analyst-estimates` (free-tier limited) | Manual tracking | Weekly |
| AISC, reserves, production | **Manual CSVs** from annuals/10-Ks | None | Annual (updated at earnings) |
| ETF holdings | iShares / VanEck / SPDR issuer CSVs | FMP `/etf-holder` | Monthly |
| Commodity spot | yfinance futures | World Bank Pink Sheet (monthly clean) | Daily / monthly |
| LME inventories | lme.com scrape / CSV drop | Westmetall mirror | Weekly |
| SHFE inventories | SHFE weekly PDF → scrape | SMM mirror | Weekly |
| Macro (rates, DXY, spreads, VIX) | FRED (`fredapi`) | — | Daily |
| China PMI | FRED (`CHNPMINBS`) | tradingeconomics scrape for Caixin | Monthly |
| Mid-cycle reference prices | World Bank Pink Sheet | Derived from yfinance history | Monthly |
| FX | yfinance / FRED | — | Daily |

Paid sources (S&P Global, Wood Mac, CRU) are **out of scope** for the free-tier build.

### 9.2 FMP Free Tier Budget

250 calls/day, ~30 symbols in universe. Allocation:

- **Daily**: ~30 price-history calls only. ~220 call headroom.
- **Weekly**: ~30 analyst-estimates + ~30 key-metrics = 60 calls.
- **Monthly**: full fundamental pull = ~30 symbols × 5 endpoints = 150 calls (IS, BS, CF, key-metrics, ratios). Batched in the morning over ~20 minutes with backoff.
- **Quarterly**: same as monthly plus enterprise-values and historical-rating. Spread across two days if necessary.

Exact endpoints in **Appendix A**.

### 9.3 Point-in-Time Discipline

Every fundamental record carries two dates:

- `report_date` — the fiscal period end.
- `publication_date` — when the data actually became public (report filing date).

All as-of queries filter by `publication_date ≤ as_of`, not `report_date`. Default lag when publication date is missing: **60 days for quarterlies, 90 days for annuals**.

Orchestrated via a `PITView(as_of)` helper under `utils/pit.py` — returns a frozen snapshot of all processed Parquet tables as of the given date. All backtest and attribution code must use `PITView`, never raw loaders.

### 9.4 Staleness Gates

Each processed artefact has a max age after which downstream jobs refuse to publish:

| Artefact | Max age |
|---|---|
| `prices.parquet` | 2 business days |
| `macro.parquet` | 3 business days |
| `fundamentals.parquet` | 120 days |
| `etf_holdings.parquet` | 45 days |
| `mid_cycle_prices.parquet` | 120 days |

On violation: downstream reports are written with a `STALE` banner and the portfolio rebalance is **suppressed**.

---

## 10. Backtest Protocol

### 10.1 Setup

- **Sample**: 2010-01-01 to last full month end.
- **Universe**: point-in-time; constituent membership proxied by historical ETF holdings; survivorship-corrected.
- **Rebalance dates**: Core = first business day of month; Tactical / Hedge = first business day of week.
- **Transaction costs**: model in §7.5 (participation-aware).
- **Fundamental lag**: 60 days quarterly, 90 days annual.
- **Benchmark**: ETF blend (50/30/20).

### 10.2 Validation Scheme

- Walk-forward: 36-month training / 12-month out-of-sample, stepped monthly.
- Parameter grid for $(\alpha, \beta, \gamma)$ confined to $\pm 0.10$ around the phase-conditional defaults (§4.5).
- Mid-cycle prices frozen as of the backtest date (no look-ahead).

### 10.3 Reporting

Per walk-forward slice, output:

- CAGR, realised vol, Sharpe, Calmar, max DD.
- IR vs. benchmark blend; annualised alpha; t-stat.
- Hit rate (monthly win rate vs. benchmark).
- Factor attribution via time-series regression on (MSCI World, commodity basket, USD).
- Turnover, realised TC bps, net-of-cost alpha.

Output file: `reports/backtest/{run_id}/results.md` + `metrics.csv` + `daily_pnl.parquet`.

---

## 11. Roadmap

### Phase 1 — Data Foundation (Weeks 1–3)
- [ ] FMP ingestion loader (IS, BS, CF, key-metrics, ratios, EV, analyst-estimates, ETF-holder).
- [ ] World Bank Pink Sheet ingestor (monthly commodity reference).
- [ ] PITView orchestrator + publication-date columns across all fundamentals.
- [ ] Manual AISC / reserves / production CSV backfill for ~30-name universe.
- [ ] `utils/staleness.py` gating layer.

### Phase 2 — Regime & Scoring (Weeks 4–6)
- [ ] Implement 2D regime classifier (level, trend, phase) replacing scalar version.
- [ ] Correct `cycle_params.yaml` to match §4.3/§4.5.
- [ ] Quality, Value (with P/NAV gating), Momentum (with revisions) factors.
- [ ] Composite engine with coverage-gated publishing.
- [ ] NAV model: depletion DCF + ARO + streaming treatment + by-product normalisation.

### Phase 3 — Portfolio & Execution (Weeks 7–9)
- [ ] Sleeve-vol-targeted weighting replacing naive inverse-vol.
- [ ] Participation-aware transaction cost model.
- [ ] Active-score engine against ETF blend; staleness gate.
- [ ] Rebalance engine with buffer logic; order-participation capping.

### Phase 4 — Jobs & Automation (Weeks 10–12)
- [ ] `jobs/daily.py`, `jobs/weekly.py`, `jobs/monthly.py`, `jobs/quarterly.py` entry points.
- [ ] `utils/report_writer.py` — markdown + CSV emission for Claude Cowork.
- [ ] Windows Task Scheduler deployment (Appendix B).
- [ ] Alert engine (large moves, revisions, staleness, drawdown).

### Phase 5 — Backtest & Calibration (Weeks 13–15)
- [ ] Walk-forward engine.
- [ ] Factor weight grid search (bounded).
- [ ] Strategy review / recalibration report template.
- [ ] Paper-trade parallel run for one full month before live.

### Phase 6 — Live Ops (Week 16+)
- [ ] Monitoring dashboard.
- [ ] Monthly strategy-review cadence with Claude Cowork.
- [ ] Quarterly universe refresh.

---

## Appendix A — FMP Endpoint Mapping

Base URL: `https://financialmodelingprep.com/api/v3/`. All endpoints support `?apikey={FMP_API_KEY}`.

| Need | Endpoint | Params | Cadence | Calls/run |
|---|---|---|---|---|
| Historical prices (backup) | `/historical-price-full/{symbol}` | `from`, `to` | Daily (optional) | 1/symbol |
| Income statement | `/income-statement/{symbol}` | `period=quarter`, `limit=20` | Monthly | 1/symbol |
| Balance sheet | `/balance-sheet-statement/{symbol}` | `period=quarter`, `limit=20` | Monthly | 1/symbol |
| Cash flow | `/cash-flow-statement/{symbol}` | `period=quarter`, `limit=20` | Monthly | 1/symbol |
| Key metrics | `/key-metrics/{symbol}` | `period=quarter`, `limit=20` | Monthly | 1/symbol |
| Financial ratios | `/ratios/{symbol}` | `period=quarter`, `limit=20` | Monthly | 1/symbol |
| Enterprise values | `/enterprise-values/{symbol}` | `period=quarter`, `limit=20` | Quarterly | 1/symbol |
| Analyst estimates | `/analyst-estimates/{symbol}` | `period=quarter` | Weekly | 1/symbol |
| Earnings calendar | `/earning_calendar` | `from`, `to` | Weekly | 1 |
| ETF holdings | `/etf-holder/{etf}` | — | Monthly | 1/ETF |
| Commodity prices | `/quote/{symbol}` | — | Optional daily | 1/commodity |
| FX | `/quote/{pair}` | — | Daily | 1/pair |

**Free-tier daily cap**: 250 calls. Monthly job peaks at ~150; rate-limit with 0.3s sleep between calls. All responses are persisted to `data/raw/fmp/{endpoint}/{symbol}_{YYYYMMDD}.json` for audit reproducibility.

---

## Appendix B — Windows Task Scheduler Setup

All commands below assume:
- Python venv at `%PROJECT_ROOT%\.venv`
- Project root at `%PROJECT_ROOT%`

Open PowerShell **as Administrator** and run:

  ```powershell
  # ---- Daily (weekdays 05:30) ----
  schtasks /Create /SC WEEKLY /D MON,TUE,WED,THU,FRI `
    /TN "MiningQuant\Daily" `
    /TR "cmd /c cd /d %PROJECT_ROOT% && .venv\Scripts\python.exe -m mining_quant.jobs.daily > logs\daily_%date:~-4,4%%date:~-10,2%%date:~-7,2%.log 2>&1" `
    /ST 05:30 /RL HIGHEST

  # ---- Weekly (Sunday 06:00) ----
  schtasks /Create /SC WEEKLY /D SUN `
    /TN "MiningQuant\Weekly" `
    /TR "cmd /c cd /d %PROJECT_ROOT% && .venv\Scripts\python.exe -m mining_quant.jobs.weekly > logs\weekly_%date:~-4,4%%date:~-10,2%%date:~-7,2%.log 2>&1" `
    /ST 06:00 /RL HIGHEST

  # ---- Monthly (first of month 06:30; check for business-day in-script) ----
  schtasks /Create /SC MONTHLY /D 1 `
    /TN "MiningQuant\Monthly" `
    /TR "cmd /c cd /d %PROJECT_ROOT% && .venv\Scripts\python.exe -m mining_quant.jobs.monthly > logs\monthly_%date:~-4,4%%date:~-10,2%%date:~-7,2%.log 2>&1" `
    /ST 06:30 /RL HIGHEST

  # ---- Quarterly (15th of Jan/Apr/Jul/Oct, 07:00) ----
  schtasks /Create /SC MONTHLY /M JAN,APR,JUL,OCT /D 15 `
    /TN "MiningQuant\Quarterly" `
    /TR "cmd /c cd /d %PROJECT_ROOT% && .venv\Scripts\python.exe -m mining_quant.jobs.quarterly > logs\quarterly_%date:~-4,4%%date:~-10,2%%date:~-7,2%.log 2>&1" `
    /ST 07:00 /RL HIGHEST
  ```

**Notes**:
- `/RL HIGHEST` runs the job with elevated rights (needed if any data path is in a protected directory).
- Logs land in `mining_quant/logs/`; each run also writes to the SQLite audit log.
- Each job script begins with a **business-day check** — non-business-day runs exit gracefully with a log note.
- To inspect: `schtasks /Query /TN "MiningQuant\Daily" /V /FO LIST`.
- To remove: `schtasks /Delete /TN "MiningQuant\Daily" /F`.

See `mining_quant/scheduler_setup.md` for an up-to-date copy of these commands.

---

## Appendix C — Claude Cowork Output Schema

Every scheduled job emits a **triplet** suitable for review in Claude Cowork:

```
reports/{freq}/{YYYY-MM-DD}/
├── summary.md         ← primary review artefact (LLM-readable)
├── tables/
│   ├── top_composite.csv
│   ├── bottom_composite.csv
│   ├── regime.csv
│   ├── alerts.csv
│   └── ...
└── payload.json       ← structured machine-readable snapshot
```

### C.1 `summary.md` template

```markdown
# Mining Quant — {Daily|Weekly|Monthly|Quarterly} Report
**Date**: {YYYY-MM-DD}  **Run ID**: {uuid}  **Duration**: {seconds}s

## Regime
- **Phase**: {phase}   (level: {low|mid|high}, trend: {falling|flat|rising})
- **Basket (Cu/Fe/Au) level z**: {z}
- **Basket trend (6m EMA)**: {value}
- **α, β, γ**: {α}, {β}, {γ}

## Factor Coverage
| Factor | % names covered | Status |
|---|---|---|
| Quality | {pct}% | {OK|WARN|SUPPRESSED} |
| Value   | {pct}% | {OK|WARN|SUPPRESSED} |
| Momentum| {pct}% | {OK|WARN|SUPPRESSED} |

## Top 10 Composite
| Rank | Ticker | Composite z | Active z | Commodity | Phase-adj rank |
|---|---|---|---|---|---|
| 1 | ... |

## Bottom 10 Composite
| ... |

## Alerts
- {LargeMove} FCX +6.2% on {date}
- {RevisionJump} AEM consensus EPS +8% 4w
- {StaleData} etf_holdings.parquet age = 52 days (gate = 45) → active-score rebalance suppressed

## Data Freshness
| Source | Last update | Max age | Status |
|---|---|---|---|
| prices.parquet | ... | 2d | OK |

## Proposed Trades (weekly/monthly only)
| Ticker | Current w | Target w | Δw | TC bps | Action |
|---|---|---|---|---|---|

## Notes for review
- {any human-authored context; defaults to autogenerated regime rationale}
```

### C.2 `payload.json` structure

```json
{
  "run_id": "uuid",
  "timestamp_utc": "ISO-8601",
  "frequency": "daily|weekly|monthly|quarterly",
  "regime": {
    "phase": "mid_upcycle",
    "level_bucket": "mid",
    "trend_bucket": "rising",
    "level_z": 0.42,
    "trend_value": 0.07,
    "alpha": 0.35, "beta": 0.30, "gamma": 0.35
  },
  "coverage": {"quality": 0.93, "value": 0.88, "momentum": 0.97},
  "top_composite": [{"ticker": "...", "composite_z": ..., "active_z": ...}, ...],
  "alerts": [{"type": "large_move", "ticker": "FCX", "detail": {"ret": 0.062}}, ...],
  "staleness": {"prices.parquet": {"age_days": 1, "gate": 2, "status": "OK"}, ...},
  "trades": [{"ticker": "...", "current_w": ..., "target_w": ..., "delta": ..., "tc_bps": ...}]
}
```

### C.3 Workflow with Claude Cowork

1. Scheduler runs → writes `reports/{freq}/{date}/`.
2. Open `summary.md` in Claude Cowork alongside `payload.json` and any CSVs you want to interrogate.
3. Review prompt template (kept at `mining_quant/claude_cowork/review_prompt.md`):
   > "You are reviewing the {freq} mining-quant report for {date}. Compare the regime call and the top/bottom composite against last period's report at `reports/{freq}/{prev_date}/summary.md`. Flag anything anomalous: regime flips, coverage drops, new-entrant names in top 10, proposed trades with TC > 50 bps, staleness warnings. Output a concise review in markdown with sections: Regime, Signal, Risk, Questions."

---

*Document version 2.0 — 2026-04-22*
*Changes vs. v1.0: 2D cycle regime, corrected depletion-DCF NAV, by-product / streaming normalisation, sleeve-vol targeting, participation-aware TC, PIT publication lag, FMP ingestion, backtest protocol, Windows Task Scheduler jobs with Claude-Cowork-ready outputs.*
