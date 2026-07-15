# Data Guide — mining_quant

Reference for datasets, field schemas, folder structure, current collection
methods, and Bloomberg upgrade paths.

---

## 1. Folder structure

```
mining_quant/
├── data/
│   ├── raw/                        # Source files before processing
│   │   ├── fundamentals/           # Manually maintained CSVs (see §3)
│   │   │   ├── aisc.csv
│   │   │   ├── production.csv
│   │   │   ├── reserves.csv
│   │   │   ├── income_statement.csv
│   │   │   ├── balance_sheet.csv
│   │   │   └── cashflow.csv
│   │   ├── etf_holdings/           # iShares / VanEck CSV dumps (optional)
│   │   └── lme_inventories/        # LME warrant data CSVs (optional)
│   ├── processed/                  # Parquet artefacts written by loaders
│   │   ├── prices/                 # OHLCV per ticker (MultiIndex: date×ticker)
│   │   ├── commodity_prices/       # Commodity spot/futures prices (date×commodity)
│   │   ├── macro/                  # FRED macro series (date×series)
│   │   ├── fundamentals/           # Merged manual CSV fundamentals (long: ticker×report_date)
│   │   ├── fmp_fundamentals/       # FMP API pull (long: ticker×report_date)
│   │   ├── composite/              # Composite factor scores (ticker×date)
│   │   ├── value_scores/           # Value factor z-scores (ticker×date)
│   │   ├── portfolio_weights/      # Target weights after rebalance (ticker×date)
│   │   ├── nav/                    # NAV-per-share estimates (ticker×date)
│   │   ├── mid_cycle_prices/       # 15-yr rolling real median (commodity×date)
│   │   ├── etf_holdings/           # ETF constituent weights (ticker×date×etf)
│   │   └── revisions/              # Analyst EPS revisions (ticker×date)
│   └── db/
│       └── mining_quant.db         # SQLite audit log (every ingest run)
├── config/
│   ├── universe.yaml               # Universe definition (34 tickers)
│   ├── cycle_params.yaml           # 2D regime classifier thresholds / weights
│   └── portfolio_limits.yaml       # Hard constraint overrides
└── reports/
    ├── daily/{YYYY-MM-DD}/         # summary.md, payload.json, tables/*.csv
    ├── weekly/{YYYY-MM-DD}/
    ├── monthly/{YYYY-MM-DD}/
    └── quarterly/{YYYY-MM-DD}/
```

Each Parquet key is a versioned folder (e.g. `prices/prices_20260506_092000.parquet`).
`ParquetStore.read(key)` always returns the latest snapshot by timestamp suffix.

---

## 2. Processed Parquet datasets

### 2.1 prices

Source: `MarketDataIngestor` → yfinance  
Frequency: daily (each job run)

| Field | Type | Description |
|---|---|---|
| `ticker` (index level 0) | str | Universe ticker |
| `date` (index level 1) | datetime64 | Trading date |
| `open` | float | Adjusted open |
| `high` | float | Adjusted high |
| `low` | float | Adjusted low |
| `close` | float | Adjusted close |
| `adj_close` | float | Split/dividend-adjusted close |
| `volume` | float | Daily volume |

> Bloomberg upgrade: `BDH(ticker, {"PX_OPEN","PX_HIGH","PX_LOW","PX_LAST","EQY_DVD_ADJ_PX","PX_VOLUME"}, startDate, endDate, "CDR=5D")` — gives cleaner corporate-action handling and cross-exchange coverage.

---

### 2.2 commodity_prices

Source: `CommodityLoader` → yfinance futures  
Frequency: daily

Tickers mapped: `HG=F` (copper), `GC=F` (gold), `SI=F` (silver), `CL=F` (crude), `NG=F` (nat gas), `ALI=F` (aluminium), `LIT` (lithium ETF proxy).

| Field | Type | Description |
|---|---|---|
| `date` (index) | datetime64 | Trading date |
| `copper` | float | Spot/front-month USD/lb |
| `gold` | float | Spot/front-month USD/oz |
| `silver` | float | Spot/front-month USD/oz |
| `aluminium` | float | USD/tonne |
| `nickel` | float | USD/tonne (via `NI=F` or proxied) |
| `iron_ore` | float | USD/tonne (proxied via FMG.AX price index) |
| `crude_oil` | float | WTI USD/bbl |
| `nat_gas` | float | Henry Hub USD/MMBtu |
| `lithium` | float | LIT ETF price proxy |

> Bloomberg upgrade: `BDH("LMCADS03 COMDTY", "PX_LAST", ...)` for LME official settlement; `BDH("SGXIOS COMDTY", ...)` for SGX iron ore; `BDH("LMNIDS03 COMDTY", ...)` for LME nickel. LME data is significantly more accurate than futures roll proxies.

> **Gap today**: LME official inventories (warrants + cancelled warrants) are absent. These matter for the cycle corroboration panel. Currently the `lme_inventories/` folder is empty.

---

### 2.3 macro

Source: `MacroLoader` → FRED API  
Frequency: weekly (weekly job) + daily

| FRED series | Field name | Description |
|---|---|---|
| `CPIAUCSL` | `cpi` | US CPI, monthly, NSA |
| `DTWEXBGS` | `usd_index` | USD broad trade-weighted index |
| `VIXCLS` | `vix` | CBOE VIX |
| `BAMLH0A0HYM2` | `hy_spread` | US HY OAS (bps) |
| `BAMLC0A0CM` | `ig_spread` | US IG OAS (bps) |
| `MANEMP` | `manufacturing_emp` | US manufacturing employment |
| `DCOILWTICO` | `wti` | WTI crude daily |
| `T10Y2Y` | `yield_curve` | 10Y-2Y Treasury spread |
| `UNRATE` | `unemployment` | US unemployment rate |
| `INDPRO` | `industrial_prod` | Industrial production index |

> FRED 500 errors are transient. Re-runs usually succeed. Some series (`DTWEXBGS`, `MANEMP`) may be delayed 1 business day on FRED.

> Bloomberg upgrade: `BDH("USGG10YR Index","YLD_YTM_MID",...)`, `BDP("USCRWTIC Index","PX_LAST")` etc. Marginal gain over FRED for most macro series, but Bloomberg gives PMI (ISM, Markit, Caixin) in real-time with no publication lag.

---

### 2.4 fundamentals (manual CSVs)

Source: `FundamentalLoader` → `data/raw/fundamentals/*.csv`  
Frequency: manual update (quarterly, after company reports)

**These files must be maintained by hand.** No free API provides mining-specific AISC, reserve life, or production guidance.

#### aisc.csv

| Column | Type | Description |
|---|---|---|
| `ticker` | str | Universe ticker |
| `report_date` | date | Quarter-end or year-end date |
| `aisc_usd` | float | AISC as reported (by-product credits already deducted) USD/oz or USD/lb |
| `aisc_unit` | str | `oz` / `lb` / `t` |
| `aisc_coproduct_usd` | float | AISC under co-product allocation (preferred for cross-sectional ranking) |
| `aisc_coproduct_unit` | str | Same unit convention |
| `notes` | str | Source reference, adjustments made |

#### production.csv

| Column | Type | Description |
|---|---|---|
| `ticker` | str | |
| `report_date` | date | Period end |
| `commodity` | str | Primary commodity |
| `production_units` | str | `koz` / `klb` / `kt` / `kt_lce` |
| `production_amount` | float | Actual production for the period |
| `production_guidance_lo` | float | Full-year guidance low (optional) |
| `production_guidance_hi` | float | Full-year guidance high (optional) |

#### reserves.csv

> **Unit convention (P2-15 fix):** All reserve quantities use **million troy ounces
> (moz)** — matching the loader (`fundamental_loader.py`) and `QualityFactor` /
> `mining_metrics` column names. Fill this CSV in moz; for base-metal deposits reported
> in million tonnes, convert using the published grade (g/t × tonnes / 31.1035 = moz).

| Column | Type | Description |
|---|---|---|
| `ticker` | str | |
| `report_date` | date | Annual reserve statement date |
| `commodity` | str | |
| `proven_moz` | float | Proven reserves in **million troy ounces** (moz) |
| `probable_moz` | float | Probable reserves in **million troy ounces** (moz) |
| `resource_moz` | float | Total resource (M&I+Inferred) in million troy ounces |
| `grade_pct_or_gpt` | float | Metal grade: % for base metals, g/t for gold/silver |
| `reserve_life_years` | float | (proven_moz+probable_moz)*1000 / production_koz |

> **Bloomberg upgrade**: Bloomberg Intelligence mining templates provide standardised AISC, reserve life, and production data for many majors. `BDH(ticker, "CF_AISC_TOTAL", ...)` (custom field) — availability varies. For a comprehensive Bloomberg workflow, the `BDS()` function on custom mine-level datasets is the gold standard. The manual CSV approach remains the fallback for small-caps not covered by BI.

---

### 2.5 fmp_fundamentals → fundamentals (assembly step)

**Data flow:**
```
FMPLoader  ──► store key: fmp_fundamentals  (long format: ticker×report_date×field)
FundamentalLoader ──► store key: fundamentals  (manual CSVs: AISC, reserves, production)
                                    ↓
                        assemble_fundamentals()   [metrics/assemble.py]
                                    ↓
                        store key: fundamentals   (wide format: ticker×report_date,
                                                   financial + mining columns merged)
                                    ↓
                        assemble_mining_metrics() [metrics/assemble.py]
                                    ↓
                        store key: mining_metrics (per-ticker valuation frame)
```

FMP financials land first in `fmp_fundamentals` (long format) and are merged into
the `fundamentals` key by `assemble_fundamentals()` (called in the monthly job after
the FMP pull and manual CSV load).  Downstream consumers (`QualityFactor`,
`ValueFactor`, `RebalanceEngine`) read from the assembled `fundamentals` and
`mining_metrics` keys — never from `fmp_fundamentals` directly.

Source: `FMPLoader` → FMP API (`/income-statement`, `/balance-sheet-statement`, `/cash-flow-statement`, `/key-metrics`)  
Frequency: monthly job (~150 calls per run)  
Free tier: 250 calls/day. Budget capped at 240 (`FMP_DAILY_CALL_BUDGET`).

| Field | Type | Description |
|---|---|---|
| `ticker` | str | Universe ticker |
| `report_date` | date | Filing period end |
| `publication_date` | date | Filing date (for PIT discipline) |
| `period` | str | `Q` / `A` |
| `revenue` | float | Total revenue USD |
| `ebitda` | float | EBITDA USD |
| `net_income` | float | Net income USD |
| `total_assets` | float | |
| `total_debt` | float | Total financial debt |
| `cash` | float | Cash and equivalents |
| `net_debt` | float | Total debt − cash |
| `capex` | float | Capital expenditure (negative) |
| `free_cash_flow` | float | Operating CF − capex |
| `shares_outstanding` | float | Diluted shares |
| `pe_ratio` | float | Price/earnings |
| `ev_ebitda` | float | EV/EBITDA |
| `debt_to_equity` | float | |
| `current_ratio` | float | |
| `roe` | float | Return on equity |
| `roa` | float | Return on assets |

> **FMP free-tier limitations**: `/analyst-estimates/` (consensus EPS revisions) is a paid endpoint (returns 403). The earnings-revision momentum component falls back to zero weight automatically.

> Bloomberg upgrade: `BDH(ticker, {"SALES_REV_TURN","EBITDA","NET_INCOME","SHORT_AND_LONG_TERM_DEBT","CF_FREE_CASH_FLOW",...}, periodicity="Q")` with `BEST_EPS` for consensus estimates. Bloomberg covers ASX, TSX, LSE, and JSE tickers comprehensively; FMP has gaps on non-US exchanges.

---

### 2.6 mid_cycle_prices

Source: `WorldBankLoader` → World Bank Pink Sheet commodity price series  
Frequency: quarterly job

15-year rolling real median spot price per commodity, CPI-deflated to today's USD.
Used as the "fair value" anchor in the 2D cycle classifier.

| Field | Type | Description |
|---|---|---|
| `date` (index) | datetime64 | Monthly |
| `copper` | float | Real USD/tonne |
| `gold` | float | Real USD/oz |
| `silver` | float | Real USD/oz |
| `aluminium` | float | Real USD/tonne |
| `nickel` | float | Real USD/tonne |
| `iron_ore` | float | Real USD/dmt |
| `crude_oil` | float | Real USD/bbl |

> Bloomberg upgrade: `BDH("LMCADS03 COMDTY","PX_LAST",...)` going back 20+ years for all LME metals with consistent methodology. Marginal difference for 15-yr medians but avoids World Bank publication lag (~6 weeks).

---

### 2.7 etf_holdings

Source: `ETFHoldingsLoader` → FMP `/etf-holder/{symbol}` or iShares/VanEck CSV  
Frequency: monthly

Shadow benchmark: PICK (iShares MSCI Global Metals & Mining), XME (SPDR S&P Metals & Mining), MNRS (VanEck).

| Field | Type | Description |
|---|---|---|
| `etf` | str | `PICK` / `XME` / `MNRS` |
| `date` | date | Snapshot date |
| `ticker` | str | Constituent ticker |
| `weight` | float | Weight as decimal (0–1) |

> **Practical note**: iShares publishes holdings CSVs daily at `ishares.com/…/product/{id}/1467271812596.ajax?fileType=csv`. Drop them in `data/raw/etf_holdings/` and `ETFHoldingsLoader` will pick them up automatically.

---

### 2.8 LME inventories (currently absent)

The `data/raw/lme_inventories/` folder exists but is empty. This data feeds the `lme_inventory_signal()` function in `cycle/cycle_signals.py` and the cycle corroboration panel.

LME publishes daily inventory reports at `lme.com/market-data/reports-and-data/daily-reports`. Free download as Excel/CSV. Should be scraped or manually dropped weekly.

**Required fields**:

| Column | Type | Description |
|---|---|---|
| `date` | date | |
| `copper_kt` | float | Copper warranted stock, '000 tonnes |
| `aluminium_kt` | float | |
| `nickel_kt` | float | |
| `zinc_kt` | float | |
| `lead_kt` | float | |
| `tin_kt` | float | |

> Bloomberg upgrade: `BDH("LMZSDS03 COMDTY","OPEN_INT",...)` for LME daily stocks — institutional-grade, real-time.

---

## 3. Data collection summary

| Dataset | Source | Method | Cadence | Coverage | Gaps / Issues |
|---|---|---|---|---|---|
| Equity OHLCV | yfinance | Auto (daily job) | Daily | Good for US/ASX/TSX, moderate for LSE/JSE | WMCK.AX delisted; some non-US tickers missing |
| Commodity prices | yfinance futures | Auto (daily job) | Daily | 8 commodities | No LME official; iron_ore proxied |
| FRED macro | FRED API | Auto (weekly+daily) | Weekly | 10 series | Intermittent 500s; `DTWEXBGS`, `MANEMP` not real-time |
| FMP financials | FMP API | Auto (monthly job) | Monthly | US/NYSE well covered | Non-US tickers (ASX, TSX, LSE) hit 404 frequently |
| AISC / production | Manual CSV | Manual (quarterly) | Quarterly | User-maintained | **Must be filled in** — all CSVs are currently empty |
| Reserves | Manual CSV | Manual (annual) | Annual | User-maintained | **Must be filled in** |
| Mid-cycle prices | World Bank | Auto (quarterly job) | Quarterly | 7 commodities | 6-week publication lag |
| ETF holdings | FMP / iShares CSV | Auto + optional manual | Monthly | 3 ETFs | iShares CSV is more reliable than FMP free tier |
| LME inventories | Manual CSV | Not yet implemented | Weekly | Empty | Needed for cycle corroboration |
| Analyst estimates | FMP API | Auto (weekly job) | Weekly | US only (paid tier) | `/analyst-estimates/` returns 403 on free plan |

---

## 4. Bloomberg terminal upgrade paths

If Bloomberg terminal access is available, the highest-priority replacements are:

### Priority 1 — Replace or augment manual CSVs (highest impact)

Bloomberg Intelligence mining templates carry company-level AISC, reserve life, and production guidance for most major and mid-cap miners. This eliminates the biggest manual bottleneck.

```python
# Example BDH call for AISC (custom BI field)
import xbbg.blp as blp

tickers = ["FCX US Equity", "NEM US Equity", "BHP AU Equity", ...]
blp.bdh(tickers, ["CF_AISC_TOTAL", "CF_RESERVES_LIFE"], ...)
```

Create `src/mining_quant/ingestion/bloomberg_loader.py` to slot alongside `FundamentalLoader` — same output schema, higher fidelity.

### Priority 2 — LME inventories (real-time cycle signal)

```python
blp.bdh(["LMCADS03 COMDTY", "LMZSDS03 COMDTY", "LMNIDS03 COMDTY"],
        ["OPEN_INT"], startDate="2015-01-01")
```

Replaces the empty `data/raw/lme_inventories/` manual drop. Write to `data/processed/lme_inventories.parquet` and feed `cycle_signals.lme_inventory_signal()`.

### Priority 3 — Consensus EPS and price targets (replaces 403'd FMP endpoint)

```python
blp.bdh(tickers, ["BEST_EPS", "BEST_TARGET_PRICE", "TOT_ANALYST_REC"], ...)
```

Feeds the earnings-revision momentum component (currently zeroed out due to FMP plan limit).

### Priority 4 — Commodity price history backfill

Replace yfinance futures with `BDH("HG1 COMDTY", "PX_LAST", ...)` for clean LME front-month series with consistent roll conventions.

### Priority 5 — Non-US equity coverage

FMP has significant gaps on ASX, TSX, and LSE tickers. Bloomberg covers them uniformly.

---

## 5. Filling the manual CSVs today

If Bloomberg is not yet available, populate `data/raw/fundamentals/` from:

- **AISC**: Company quarterly/annual reports (MD&A section). World Gold Council publishes standardised gold AISC. Copper AISC from company fact sheets.
- **Production**: Company quarterly operations reports (e.g. BHP/RIO quarterly PDFs). Also available on company IR pages as Excel tables.
- **Reserves**: Annual reserve statements (published Dec/Jan each year). NI 43-101 technical reports for Canadian-listed companies.

The `FundamentalLoader` will read all populated rows on the next `python -m mining_quant.jobs.monthly --force` run.
