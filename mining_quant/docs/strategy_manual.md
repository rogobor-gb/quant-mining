# Mining Quantamental Strategy — Strategy Manual

*Version 2.0 — 2026-05-23*
*Read alongside: `mining_quantamental_system.md` (full technical spec), `add_manual_data_guide.md` (data entry).*

---

## Table of Contents

1. [What This Strategy Does and Why](#1-what-this-strategy-does-and-why)
2. [System Architecture in Plain English](#2-system-architecture-in-plain-english)
3. [The Commodity Cycle Regime](#3-the-commodity-cycle-regime)
4. [Firm-Level Scoring](#4-firm-level-scoring)
5. [Position Allocation](#5-position-allocation)
6. [Universe Management — Inclusions and Exclusions](#6-universe-management--inclusions-and-exclusions)
7. [Expected Returns and Risk](#7-expected-returns-and-risk)
8. [Handling Missing Data and Extreme Markets](#8-handling-missing-data-and-extreme-markets)
9. [Scenario Playbook](#9-scenario-playbook)
10. [Information Collection — Where and How](#10-information-collection--where-and-how)
11. [Phase 2 — LLM Annual Report Extraction](#11-phase-2--llm-annual-report-extraction)
12. [Phase 3 — Soft Information and News Intelligence](#12-phase-3--soft-information-and-news-intelligence)

---

## 1. What This Strategy Does and Why

### The Core Thesis

Mining equity returns are almost entirely determined by two things: **where commodity prices are in their cycle**, and **how efficiently a company extracts profit from those prices**. Every other factor is secondary.

The market systematically misprices miners at cycle inflection points because most participants either use backward-looking fundamentals — still applying trough-cycle EV/EBITDA multiples at the bottom — or backward-looking price momentum — chasing names that have already run. The edge lies in being **ahead of the inflection**: identifying regime changes early, owning the right companies for that phase, and rotating deliberately rather than reactively.

The system does three things simultaneously that most approaches do separately:

1. **Classifies where the commodity cycle is** and adjusts how heavily each factor type is weighted
2. **Scores each company** on quality, value, and momentum — with the weights driven by the cycle
3. **Constructs a portfolio** that respects risk budgets and transaction costs

### What This Is Not

This is not a macro hedge fund betting on commodity direction. It is a **long-biased equity selection strategy** that is always invested in mining equities (except via the hedge sleeve), but systematically shifts *which* miners it owns and *how concentrated* it is based on where the cycle sits. It can underweight the sector vs. the benchmark blend, but it does not go net-short the commodity.

---

## 2. System Architecture in Plain English

The six layers cascade top-to-bottom:

```
COMMODITY CYCLE REGIME (Layer 2)
    │
    ├─ sets α, β, γ weights for the scoring engine
    │
    ▼
FIRM SCORING: Q × α  +  V × β  +  M × γ (Layer 3)
    │
    ├─ scaled by NAV model (Layer 4)
    │   └─ gives Active Score vs. benchmark ETF blend
    │
    ▼
PORTFOLIO CONSTRUCTION (Layer 5)
    │
    ├─ Core sleeve    (monthly, quality-tilted, ~55% of risk)
    ├─ Tactical sleeve (weekly, cycle-driven, ~35% of risk)
    └─ Hedge sleeve   (weekly, long/short pairs, ~10% of risk)
    │
    ▼
AUTOMATED JOBS (Layer 6)
    daily → weekly → monthly → quarterly, all emailed
```

Every number in a portfolio decision traces back to a data source and a publication date. Nothing is estimated without a recorded justification.

---

## 3. The Commodity Cycle Regime

### Why a Single Score Fails

The most common approach to "being cycle-aware" is a single momentum indicator: buy when prices rise, sell when falling. This fails at the most important moment — **the inflection**. A name that has just turned from rising to falling looks identical to one in freefall on any level-only metric. Similarly, a name bottoming out looks the same as one in continued decline.

The system uses **two orthogonal dimensions**:

- **Level** — where prices are relative to their long-run real median (low / mid / high)
- **Trend** — whether prices are rising, flat, or falling on a 3-month smoothed 6-month-return basis

### The Five Phases

| Phase | Level | Trend | What It Means | Typical Setup |
|---|---|---|---|---|
| **Trough** | Low | Falling or flat | Prices near or below cost curves; distress visible | Survivors accumulating cash; capex cut |
| **Early Upcycle** | Low | Rising | Inventory drawdown; prices lifting off the floor | High-beta leveraged names re-rate fastest |
| **Mid Upcycle** | Mid | Rising | Margin expansion; FCF generation strong | Balanced; best absolute-return phase |
| **Late Upcycle** | High | Rising or flat | Capex surge; M&A risk; cost inflation | Reduce beta; shift to capital-disciplined operators |
| **Downcycle** | Mid/High | Falling | Earnings cuts incoming; commodity demand waning | Underweight sector; hedge high-cost over-levered names |

### How the Regime Drives Allocation

Once the phase is identified it shifts the composite score weights — how much Quality vs. Value vs. Momentum drives stock selection:

| Phase | Quality (α) | Value (β) | Momentum (γ) | Logic |
|---|---|---|---|---|
| Trough | 0.50 | 0.35 | 0.15 | Survival matters most; momentum is noise in distress |
| Early Upcycle | 0.25 | 0.30 | 0.45 | High-beta names lead; momentum predicts the next leg |
| Mid Upcycle | 0.35 | 0.30 | 0.35 | Balanced; all three factors add value |
| Late Upcycle | 0.50 | 0.20 | 0.30 | Capital discipline separates winners; value less predictive at peaks |
| Downcycle | 0.55 | 0.25 | 0.20 | Avoid the weakest balance sheets; momentum already negative everywhere |

The regime is computed once daily and stored. It changes the live weights immediately — no human intervention required.

### What the Regime Does NOT Use

The classifier uses only **commodity price level and trend** — nothing else. Inventory data, PMI, credit spreads, and Baltic Dry all go into a corroboration report. They confirm or question the regime but do not determine it. This prevents double-counting (the v1 design flaw this architecture explicitly corrects).

### Practical Trigger: When to Watch for a Phase Change

| Transition | Leading indicators to watch |
|---|---|
| Trough → Early Upcycle | LME/SHFE stocks declining; HY spreads tightening; PMI bottoming |
| Early → Mid Upcycle | EPS revision upgrades compounding; dividend resumptions; guidance beats |
| Mid → Late Upcycle | Capex announcements rising; ND/EBITDA rising despite strong earnings; M&A activity |
| Late Upcycle → Downcycle | **Most critical.** PMI rolling over; China property sector weakening; inventory builds |

A phase change triggers a tactical sleeve re-weight within the week and a prominent note in the daily report email. It does **not** trigger an immediate core rebalance — that happens at month-end.

---

## 4. Firm-Level Scoring

Each stock receives three sub-scores. All are **z-scored cross-sectionally** within the universe before combining — meaning each score is a relative rank, not an absolute level.

### 4.1 Quality Score (monthly)

Measures what a company fundamentally *is*, independent of what the market is paying for it or what commodity prices are doing now.

| Sub-factor | What is measured | Direction |
|---|---|---|
| **AISC percentile** | Cost position vs. universe (co-product normalised) | Lower cost → higher score |
| **Reserve life** | P+P reserves ÷ annual production (years) | Longer → higher |
| **Balance sheet** | ND/EBITDA, interest coverage, liquidity combined | Stronger → higher |
| **Capital allocation** | 5-year avg (ROIC − WACC), cycle-normalised | Higher → higher |
| **Earnings quality** | FCF / Net Income (cash conversion ratio) | Higher → higher |

**Key insight:** AISC is the single most predictive variable in mining. A company in the bottom quartile of the cost curve generates positive FCF at any price above its AISC floor. A top-quartile cost company is loss-making for extended periods during troughs and dilutes equity to survive. The AISC sub-factor alone explains most of the Quality score for operational miners.

**Streaming/royalty treatment:** FNV, WPM, Royal Gold, and Sandstorm have no AISC. Their Quality score uses counterparty diversification, stream portfolio grade, and implied NAV per stream. They are flagged `type: streaming` in `universe.yaml` and routed to a separate sub-model.

### 4.2 Value Score (weekly)

Measures whether the market is pricing the company cheaply relative to its fundamentals. **All value metrics use mid-cycle commodity prices, not spot** — this is the critical distinction.

| Sub-factor | What is measured |
|---|---|
| **P/NAV** | Market cap vs. NAV model output; gated by cycle position (see below) |
| **EV/EBITDA** | Normalised at mid-cycle commodity price, ranked vs. peers |
| **Mid-cycle FCF yield** | FCF at mid-cycle price ÷ market cap |
| **Dividend yield** | Dividend covered by mid-cycle FCF |

**The P/NAV gating rule:** A low P/NAV is a buy signal *only if* the commodity is not in the bottom quintile of its trailing 3-year price drawdown. In a deep trough, a NAV discount often means the market is right — the NAV model itself may be optimistic. The gate prevents being long discounted NAVs all the way to zero.

**Why mid-cycle pricing matters:** EV/EBITDA at spot prices is useless for cycle comparison. A copper miner at $5/lb copper will show a very low EV/EBITDA and look "cheap." The mid-cycle normalisation removes this illusion and makes multiples comparable through the cycle.

### 4.3 Momentum Score (daily/weekly)

Captures what is already moving — in prices, in analyst expectations, and in the commodity itself.

| Sub-factor | Time window | Direction |
|---|---|---|
| **Price momentum** | 12-month total return, skipping last month | Positive → higher |
| **Short-term reversal** | 1-month return | Contrarian: negative 1m → higher |
| **EPS revisions** | 4-week consensus EPS change | Positive revisions → higher |
| **Commodity trend** | Primary commodity 3-month smoothed return | Positive → higher |

The 12-1 construction is standard factor engineering: the 1-month skip removes short-term reversal contamination. Both effects are used separately — they are not the same signal in opposite directions.

### 4.4 Composite Score

$$\text{Composite}_i = \alpha \cdot z(Q_i) + \beta \cdot z(V_i) + \gamma \cdot z(M_i), \quad \text{then re-z-scored}$$

with weights $(\alpha, \beta, \gamma)$ set by the current phase (§4.5 of spec).

**Coverage gate:** If any factor has valid data for fewer than 70% of universe names, it is flagged `SUPPRESSED` and the composite is not published for that run. The prior run's composite is carried forward. A `COVERAGE_WARN` alert is emailed.

---

## 5. Position Allocation

### 5.1 Three-Sleeve Structure

| Sleeve | Share of risk | Rebalance | Purpose |
|---|---|---|---|
| **Core** | ~55% of portfolio vol | Monthly | High-conviction, quality-tilted; "buy good companies" |
| **Tactical** | ~35% of portfolio vol | Weekly | Express the cycle phase; higher turnover and beta in Early/Mid Upcycle |
| **Hedge** | ~10% of portfolio vol | Weekly/event | Long best / short worst within each commodity; dollar-neutral pairs |

The hedge sleeve is dollar-neutral and does not add net long exposure. Its job is to extract the score spread between top and bottom of the composite within a commodity pair without directional commodity risk.

### 5.2 How Composite Scores Become Weights

1. **Active score:** `Active_i = Composite_i − weighted_avg(Composite_ETF_blend)`. Positive means overweight candidate vs. the benchmark; negative means underweight/avoid.
2. **Raw inverse-vol weights:** Within each sleeve, start with $w_i \propto 1/\sigma_i$ where $\sigma$ is 60-day realised vol.
3. **Vol scaling:** Scale the sleeve so its aggregate volatility hits the target (e.g. Core targets ~55% of the 14% portfolio vol target = ~7.7% sleeve vol).
4. **Buffer gate:** Execute a rebalance only if the expected signal gain exceeds the estimated transaction cost by at least 5bp per position.

### 5.3 Hard Risk Limits — Non-Negotiable

| Limit | Value | What trips it |
|---|---|---|
| Single name maximum | 9% of NAV | A single name scoring strongly after a price dislocation |
| Single commodity maximum | 35% of NAV | Copper/gold concentration at a cycle peak |
| Gross leverage | 1.2× | Hedge sleeve adds gross without adding net |
| Minimum position | 0.5% | Tiny positions don't justify TC cost |
| Active share | 60–75% vs. benchmark | Below 60% = closet index; above 75% = too concentrated |
| Tracking error budget | 6–10% annualised | Tighter than typical stock-picker; looser than quant factor model |

Any violation halts the automated rebalance and generates a `HARD_LIMIT_VIOLATION` alert. The trade is suppressed until the constraint is satisfied.

### 5.4 Transaction Cost Model

**Current implementation (tiered flat-spread model):** `transaction_cost.py` uses a
three-tier liquidity model based on market capitalisation, which is more stable and
transparent than a participation-rate model for this universe (all names are DM
large/mid-cap with > $5M ADV, so market impact at sub-$100M AUM is ≤ 5 bps):

| Tier | Market Cap | Round-trip cost |
|---|---|---|
| Large | ≥ $10B | 10 bps |
| Mid | $2–10B | 18 bps |
| Small | < $2B | 28 bps |

An ADV capacity check flags any trade requiring > 5 days to complete at 20%
daily participation.  The maximum participation cap is 20% of 20-day ADV.

**Future option (√-impact formula):** The specification referenced the following
square-root market-impact formula, which will be evaluated in the strategy-validation
phase once AUM and ADV data are available:

$$c_i = \tfrac{1}{2} s_i + k \cdot \sigma_i \cdot \sqrt{\frac{|\Delta w| \cdot \text{AUM}}{\text{ADV}_i}}$$

The first term is half the bid-ask spread; the second is market impact, growing with
trade size relative to ADV.  This formula will be revisited when the fund reaches
AUM levels where impact cost becomes material relative to spread.

---

## 6. Universe Management — Inclusions and Exclusions

### Entry Criteria (all must be met)

- Primary listing on a DM exchange (US, Canada, Australia, UK, Norway, Japan)
- Market cap > $500M USD (trailing 30-day average)
- 60-day average daily value traded > $5M USD
- At least 3 years of financial history
- Either: AISC disclosure available, **or** classified as `type: streaming`
- Not under active M&A bid (add to watchlist; include only after deal close or failure)

### Exit Criteria

| Trigger | Action | Timeline |
|---|---|---|
| Market cap falls below $350M (25% buffer) | Remove at next quarterly review | Quarterly |
| ADV falls below $3.5M (30% buffer) | Remove at next quarterly review | Quarterly |
| Acquisition announced | Freeze weight; remove at deal close/failure | On event |
| Delisting or trading suspension | Remove immediately | Immediate |
| AISC disclosure ceases for 3 consecutive quarters | Downgrade to manual-estimated; flag in universe.yaml | Quarterly |
| Confirmed fraud / restatement | Remove immediately | Immediate |

### Streaming and Royalty Special Handling

FNV, WPM, Royal Gold, and similar royalty companies are included because they provide precious-metal exposure with lower cost volatility and highly predictable FCF. Their Quality score uses stream portfolio diversification, counterparty credit quality, and implied stream NAV vs. market cap. The NAV model uses a streaming-specific DCF (contractual stream payments, no depletion). They are flagged `type: streaming` in `universe.yaml`.

### Quarterly Universe Review

The quarterly job produces `universe_delta.md` with:
- Names proposed for removal (with reason)
- Names proposed for addition (with data coverage check)
- M&A and corporate action log
- Coverage check: any name missing AISC for > 2 quarters is flagged

Changes to `universe.yaml` require a deliberate manual edit — the system never auto-removes names.

---

## 7. Expected Returns and Risk

### Sources of Return

**Factor premium** — the cross-sectional spread between high-composite and low-composite names. Historically, AISC rank and reserve quality have been the most persistent premia in mining equities, particularly through trough periods.

**Cycle timing** — getting the regime transition right (especially Trough → Early Upcycle) generates the highest returns. Miners can triple from trough to cycle peak; being positioned into the inflection rather than following it matters enormously.

**Active score vs. ETF blend** — positive active scores outperform the benchmark ETF blend over time if the composite scores are predictive. The benchmark is a blended passive vehicle with no quality or cycle awareness.

### Expected Risk/Return Profile

| Metric | Target range | Notes |
|---|---|---|
| Annualised portfolio vol | ~14% | Set in portfolio_limits.yaml |
| Tracking error vs. benchmark | 6–10% | Wide enough to express views; narrow enough to stay diversified |
| Active share | 60–75% | Genuine differentiation from the ETF benchmark |
| Expected max drawdown | 30–40% in a severe downcycle | Mining equities are cyclical; large drawdowns are normal |
| Expected Sharpe ratio | 0.4–0.7 | Commodity equities are inherently noisy; realistic target |
| Expected IR vs. benchmark | 0.3–0.6 | Conservative given AISC data limitations |

*Actual backtested numbers will replace these targets after Phase 5 (walk-forward backtest) is complete.*

### Key Risks

**1. Regime misclassification risk**
If a structural demand shift permanently moves mid-cycle prices higher, the classifier may signal "High" when prices are mid-cycle for the new regime. Mitigation: mid-cycle price is updated monthly using a 15-year rolling real median + AISC floor anchor.

**2. AISC data staleness**
If a company's cost structure changes significantly between updates, the Quality score is wrong for that name. Mitigation: stale AISC triggers an alert after 120 days; the position is capped at 50% of its computed weight until fresh data arrives.

**3. Liquidity risk**
Some names trade less than $10M/day. During a downcycle, ADV can fall sharply. The participation-aware TC model limits single-day trading to 20% of ADV. In a market crisis, the hedge sleeve is the first sleeve reduced.

**4. Single-commodity concentration**
Copper and gold dominate most mining ETFs. The 35% single-commodity limit prevents the portfolio from becoming a de facto copper fund. This limit will constrain upside during a copper supercycle — that is intentional.

**5. NAV model sensitivity**
The NAV is computed at mid-cycle prices. If those prices are too high, NAV is overstated and P/NAV discounts are misleading. Sensitivity tables (±15%, ±30% on price; ±1–2% on discount rate) are published monthly.

**6. Country and political risk**
Mining assets are exposed to jurisdictions with elevated political risk (DRC, South Africa, Chile, Peru). This risk is not explicitly modelled but is partially captured in the soft information / news intelligence system (Phase 3). Names in high-risk jurisdictions with no political risk discount in their NAV are flagged in the quarterly universe review.

---

## 8. Handling Missing Data and Extreme Markets

### 8.1 Missing Fundamental Data — Decision Hierarchy

| Data item | Primary | First fallback | Second fallback | If all fail |
|---|---|---|---|---|
| AISC / reserves | Manual CSV | Last known value (with age flag) | Sector-average proxy | Quality sub-factor zeroed; alert issued |
| EV/EBITDA | FMP quarterly | Alpha Vantage OVERVIEW | yfinance `.info` | Value sub-factor uses remaining inputs only |
| Commodity prices | yfinance | FMP `/quote/` | World Bank (monthly, lagged) | Prior day carried forward ≤ 2 days; alert |
| ETF holdings | Auto-download | FMP `/etf-holder/` | Manual CSV drop | Active score deferred; `STALE` banner |
| Analyst estimates | FMP `/analyst-estimates/` | Alpha Vantage | Prior week's revision | Revision sub-factor zeroed for that name |
| LME/SHFE inventories | Scraper | Manual CSV | Not available | Removed from corroboration; no impact on scores |

### 8.2 Coverage Failures

If fewer than 70% of universe names have valid data for any factor:
- The factor is flagged `SUPPRESSED` in the report
- The composite for that run uses the prior run's composite (carried forward)
- A `COVERAGE_WARN` alert is emailed
- If suppression lasts > 5 consecutive business days, a manual data check is required

### 8.3 Extreme Returns / Market Dislocations

**Automatic response (single name moves > ±15%, commodity basket > ±5%):**
1. Flagged as `LARGE_MOVE` alert in the daily email
2. The affected name's factor scores are frozen for 3 trading days (fundamentals don't change that fast)
3. Any resulting rebalance trade is capped at 50% of its computed delta
4. The composite is re-run with and without the affected name; the difference is noted

**Requires a human decision:**
- Fundamental event (bankruptcy, fraud, merger, force majeure): remove or freeze the name manually in `universe.yaml`
- Market-structure event (margin calls, ETF rebalancing, short squeeze): maintain the freeze and wait for prices to normalise before resuming scoring

**The principle:** The system is designed to be right over weeks and months, not days. A violent short-term move almost always distorts the signals. The correct response is to wait, not to act.

### 8.4 Regime Uncertainty

- Level = Mid + Trend = Flat (most common ambiguous case): use Mid Upcycle defaults
- Phase changes on fewer than 3 consecutive days then reverts: treat as noise; hold the prior phase
- Phase changes are confirmed only after **5 consecutive business days** in the new classification to reduce whipsawing

### 8.5 Staleness Gates — What Gets Blocked

| Staleness trigger | What is suppressed |
|---|---|
| `prices.parquet` > 2 business days old | Momentum score + composite. `STALE_PRICES` in report |
| `fundamentals.parquet` > 120 days old | Quality + Value inputs carried forward. `STALE_FUNDAMENTALS` |
| `etf_holdings.parquet` > 45 days old | Active score deferred. Portfolio rebalances blocked |
| `mid_cycle_prices.parquet` > 120 days old | P/NAV gating and NAV model suppressed |

In all cases: reports are still written and emailed, with a `STALE` banner prominently at the top.

---

## 9. Scenario Playbook

### Trough (Low Level, Falling/Flat Trend)

**What is happening:** Commodity prices near or below the P75 of the global cost curve. Many companies loss-making at spot. Capex cuts announced. Some names in distress.

**System behaviour:**
- Quality weight maximum (α = 0.50): only lowest-cost, strongest-balance-sheet names score well
- Core sleeve concentrated in 10–15 names with AISC in bottom quartile, reserve life > 10 years, ND/EBITDA < 2×
- Tactical sleeve underweighted or at minimum allocation
- Hedge sleeve short any name with AISC above P75 of cost curve and ND/EBITDA > 3×

**Critical rule on P/NAV:** P/NAV discounts are often largest at troughs and look like extreme value. The gating rule prevents buying discounted NAVs when the commodity is in deep drawdown. This is where the rule matters most.

**Corroboration signals to monitor:** LME/SHFE stocks declining; HY credit spread peaks; China PMI bottoming; central bank gold buying.

---

### Early Upcycle (Low Level, Rising Trend)

**What is happening:** Commodity prices lifting off the floor. Inventories drawing. Production has been cut. High-beta leveraged names re-rate fastest from the bottom.

**System behaviour:**
- Momentum weight maximum (γ = 0.45): price momentum and EPS revisions most predictive here
- Tactical sleeve at maximum allocation; adds high-beta developers and single-asset names
- Hedge sleeve reduced or zeroed — this is not the time to be short

**Watch for:** Rising consensus EPS revisions compounding; management guidance upgrades; dividend resumptions. These are all captured in the momentum sub-factor and the FMP analyst estimates feed.

**Pitfall:** This phase ends before most people expect it to. The Late Upcycle transition often comes while headlines are still bullish. Stick to the 2D classifier output.

---

### Mid Upcycle (Mid Level, Rising Trend)

**What is happening:** Margins expanding. FCF generation strong. Best absolute-return environment for the strategy.

**System behaviour:**
- Weights balanced (α = 0.35, β = 0.30, γ = 0.35)
- Full three-sleeve deployment
- Value factor rotates toward mid-cycle EV/EBITDA and FCF yield
- Hedge sleeve identifies pairs within each commodity: long capital-disciplined operators, short M&A-hungry or cost-inflating names

**Watch for:** Signs of capex cycle beginning (project announcements, cost escalation). Baltic Dry rising fast. This is the healthiest environment but also when mistakes tend to be made by chasing late-arriving momentum.

---

### Late Upcycle (High Level, Rising/Flat Trend)

**What is happening:** Prices high, margins very wide, capex cycle in full swing. Risk of value-destructive M&A. Cost curve creeping up. Supply responding.

**System behaviour:**
- Quality weight back at maximum (α = 0.50): capital allocation quality separates winners (returning cash) from future destroyers (spending at peaks)
- Value weight lowest (β = 0.20): most names look "cheap" on spot multiples; mid-cycle normalisation reveals they are not
- Core sleeve rotated toward lowest-cost, most capital-disciplined; reduced beta
- Hedge sleeve: long low-cost disciplined names / short high-capex, high-AISC names within same commodity

**Watch for:** Net Debt/EBITDA rising despite strong earnings (capex exceeds FCF). Management guidance including large greenfield projects. Dividend cuts masked by buybacks.

---

### Downcycle (Mid/High Level, Falling Trend)

**What is happening:** Commodity prices turning down from elevated levels. Earnings cuts incoming. Inventory builds. China PMI rolling over.

**System behaviour:**
- Quality at maximum (α = 0.55): survival matters again
- Minimum sector exposure; benchmark underweight
- Tactical sleeve defensive or minimal
- Hedge sleeve at maximum: long low-AISC names / short high-AISC over-levered names — highest-value short environment

**Critical rule:** When the system moves from Late Upcycle to Downcycle, reduce the tactical sleeve within the week. Do not wait for the monthly rebalance. The weekly job executes this on a buffer-gated basis.

**Watch for:** Forced selling pressure from index rebalancing. Do not add to losing positions during forced liquidations. Monitor LME/SHFE inventory build rate as leading indicator of price direction.

---

## 10. Information Collection — Where and How

### Fully Automated (no manual action required)

| Data | Source | Frequency | What it feeds |
|---|---|---|---|
| Equity OHLCV, market cap, ADV | yfinance | Daily | Prices, momentum, vol, TC model |
| Commodity spot + futures curve shape | yfinance (futures tickers) | Daily | Regime level + trend |
| Macro (DXY, real rates, VIX, HY/IG spreads) | FRED API | Daily | Corroboration panel |
| China NBS Manufacturing PMI | FRED `CHNPMINBS` | Monthly | Corroboration panel |
| Fundamentals: IS, BS, CF, key metrics | FMP API (250 calls/day free) | Monthly | Quality + Value factors |
| Analyst estimates / EPS revisions | FMP `/analyst-estimates/` | Weekly | Momentum revisions sub-factor |
| ETF holdings (PICK, XME, MNRS) | Auto-download → FMP fallback | Monthly | Active score vs. benchmark |
| Mid-cycle reference prices | World Bank Pink Sheet API (free) | Monthly | NAV model, regime normalisation |
| FX rates (AUD, CAD, ZAR, BRL) | yfinance / FRED | Daily | AISC cost normalisation |
| Alpha Vantage OVERVIEW | Alpha Vantage (25 calls/day rotating) | Daily | EV/EBITDA for Value factor |
| LME warehouse stocks | Westmetall HTML scraper | Weekly | Corroboration panel |
| SHFE warehouse stocks | SHFE JSON API | Weekly | Corroboration panel |
| News + social media sentiment | Google News RSS + X API + Reddit | Weekly | Soft signal report (Phase 3) |

### Semi-Automated (manual fallback if automated source fails)

| Data | Automated attempt | Manual fallback location | Frequency |
|---|---|---|---|
| Caixin PMI | tradingeconomics scraper | `data/manual/caixin_pmi.csv` | Monthly, day 1 |
| LME inventories | Westmetall scraper | `data/manual/lme_inventories.csv` | Weekly |
| SHFE inventories | SHFE JSON API | `data/manual/shfe_inventories.csv` | Weekly |
| ETF holdings CSVs | Auto-download from issuer | `data/raw/etf_holdings/` (manual drop) | Monthly |

### Manual Only (no automation possible — requires human input)

| Data | Source | Frequency | Update trigger |
|---|---|---|---|
| AISC (all-in sustaining cost) | Annual reports, 10-K, AIF, ASX Annual | 2× / year | Full-year and H1 results |
| P+P Reserves | Annual report reserves statement | 2× / year | Same as AISC |
| Production guidance | Earnings release / investor presentation | 2× / year | Same as AISC |
| ARO (reclamation liabilities) | Balance sheet footnotes | Annual | Same as AISC |
| Streaming obligations | Annual report + streaming agreement | Annual | Any new stream or amendment |
| By-product credit convention | AISC reconciliation appendix | Annual | Any convention change |

### Information Quality Standards

For any manually entered data:
- Always record `publication_date` (when the filing was released), not just `report_date`. This is essential for point-in-time discipline.
- Always record `source_doc` (e.g. "2024 Annual Report p.42") for audit.
- When updating after a corporate event, delete the old row and insert a new one.

For automated data quality issues:
- Any source returning 0 or negative AISC is almost certainly a data error — flag it, do not score
- Any price series with NaN for > 2 consecutive days: do not carry forward beyond the staleness gate
- Any analyst estimate changing by > 50% in one week: flag as `REVISION_JUMP` and verify manually

---

## 11. Phase 2 — LLM Annual Report Extraction

### The Problem

AISC, reserve life, and production data can only come from annual reports. There is no free automated source. For 33 companies updated twice a year, manual extraction takes 2–3 hours per round. The accuracy of this data is the most important single determinant of the Quality factor.

### The Solution

A pipeline that:
1. **Downloads** annual report PDFs from each company's IR page
2. **Extracts** relevant pages (AISC reconciliation, reserves statement, production data)
3. **Passes** those pages to Claude API for structured data extraction
4. **Stages** the extracted JSON for human review before committing to `aisc_reserves.csv`
5. Reduces manual effort to **30 minutes of spot-checking** twice a year

### Pipeline Components

```
ir_urls.yaml
    ↓ pdf_downloader.py
data/raw/annual_reports/{ticker}_{year}.pdf
    ↓ llm_extractor.py (Claude Opus 4.7)
data/staging/aisc_extraction/{ticker}_{year}.json
    ↓ review + approve (CLI: extract_annual_data.py --review)
data/manual/aisc_reserves.csv
```

### Running the Pipeline

```bash
# Step 1: Download all annual reports for the current year
python -m mining_quant.jobs.extract_annual_data --download --year 2024

# Step 2: Run LLM extraction on all downloaded PDFs
python -m mining_quant.jobs.extract_annual_data --extract --year 2024

# Step 3: Review staged extractions and approve them
python -m mining_quant.jobs.extract_annual_data --review --year 2024

# Or run all three steps at once
python -m mining_quant.jobs.extract_annual_data --all --year 2024
```

### What Claude Extracts

From each annual report, the pipeline extracts:
- AISC reported (as disclosed, with unit and currency)
- AISC co-product normalised (where the reconciliation table allows)
- Whether by-product credit convention is used
- Total P+P reserves (with unit)
- Annual production (with unit)
- Reserve life (implied: reserves ÷ production)
- ARO / reclamation liabilities (from balance sheet footnotes)
- The page number for each extracted item (audit trail)

### Required Setup

```
ANTHROPIC_API_KEY=your_key_here   # add to .env
```

Install: `pip install anthropic pymupdf`

---

## 12. Phase 3 — Soft Information and News Intelligence

### Why Soft Information Matters for Mining

Mining equities are exposed to a category of risk that fundamentals and price signals miss entirely: **soft events that precede hard disclosures**.

- A union strike at a Chilean copper mine often appears on X.com and local Chilean news 24–48 hours before the company files a regulatory disclosure
- Local community opposition to a new mine (crucial for project permitting) is visible on social media before it appears in analyst reports
- Chinese commodity demand signals (steel mill operating rates, construction activity) are discussed by Chinese commodity market participants before official data is released
- CEO/CFO tone at investor conferences (often live-tweeted) moves stock prices immediately
- Geopolitical risk escalation in DRC, South Africa, or Peru often shows up in local news before international wires

A weekly scan of these signals provides a qualitative layer that the quantitative factors alone cannot capture.

### Architecture

```
News Collection (weekly, Sunday)
    ├─ Google News RSS (free, always on)
    │      keywords: company names + tickers + commodity names
    ├─ Company IR RSS feeds (free, always on)
    │      direct IR newsfeeds for all 33 companies
    ├─ NewsAPI.org (optional, free: 100 req/day)
    │      broader news aggregation, structured metadata
    ├─ X/Twitter API v2 (optional, $100/month Basic tier)
    │      real-time posts from mining accounts, commodity traders, journalists
    └─ Reddit API (optional, free)
           r/mining, r/gold, r/copper, r/commodities, r/wallstreetbets
               ↓
LLM Analysis (Claude Haiku for classification, Claude Sonnet for narrative)
    ├─ Relevance filter: is this item relevant to our universe or commodities?
    ├─ Signal extraction: company/commodity affected, sentiment, potential impact
    ├─ Categorisation: operational, geopolitical, macro, regulatory, M&A, demand
    └─ Weekly narrative: 500-word summary of key themes and market-moving items
               ↓
reports/weekly/{date}/soft_signals.md   (included in the weekly email)
```

### What It Provides vs. Hard Data

| Hard data (already in system) | Soft signals (Phase 3 addition) |
|---|---|
| Price momentum (what has already moved) | Early warning of events that will move prices |
| EPS revisions (analyst consensus, lagged) | Real-time analyst and market commentary |
| LME/SHFE inventories (weekly, official) | Anecdotal demand/supply signals before data |
| Quarterly fundamentals (60-day lag) | Operational issues disclosed ahead of filings |
| Regime classifier (technical, backward-looking) | Forward-looking narrative around cycle turning points |

### Required Setup

```
ANTHROPIC_API_KEY=your_key_here      # required (Anthropic API)
NEWSAPI_KEY=your_key_here            # optional (newsapi.org free tier)
TWITTER_BEARER_TOKEN=your_token_here # optional (X API Basic $100/month)
REDDIT_CLIENT_ID=your_id             # optional (Reddit API free)
REDDIT_CLIENT_SECRET=your_secret     # optional (Reddit API free)
```

See `docs/architecture.md` for detailed setup instructions for each optional source.

### Output: Weekly Soft Signal Report

The weekly email includes a `soft_signals.md` section with:

```markdown
## Soft Signal Summary — {date}

### Regime Corroboration
[LLM commentary on whether news confirms or questions the current cycle phase]

### Company Alerts
| Company | Signal type | Summary | Severity |
| FCX | Operational | Union talks at Grasberg stalled; wildcat strike risk | HIGH |

### Commodity Demand/Supply Signals
[Key themes in commodity supply/demand anecdotes from news and social media]

### Geopolitical Risk
[Country-specific mining risk signals]

### Market Sentiment Shift
[Notable sentiment changes vs. prior week]
```

---

*For technical implementation details, see the source files:*
- *Phase 2: `ingestion/pdf_downloader.py`, `ingestion/llm_extractor.py`, `jobs/extract_annual_data.py`*
- *Phase 3: `ingestion/news_collector.py`, `ingestion/soft_signal_analyzer.py`*
- *Data entry: `add_manual_data_guide.md`*
- *Full spec: `mining_quantamental_system.md`*
