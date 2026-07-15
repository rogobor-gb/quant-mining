# Manual Bloomberg Terminal Extraction Guide

Reference for filling `data/raw/fundamentals/*.csv` (and the price/estimate
datasets) by hand from a Bloomberg Terminal, since `scripts/bloomberg_bulk_download.py`
(xbbg/blpapi) cannot be run programmatically here.

This mirrors the field maps already encoded in `bloomberg_bulk_download.py` so
that whatever you key in lines up with the loaders without code changes.

---

## 1. Universe — 34 names with Bloomberg tickers

`config/universe.yaml` defines 34 names. Only 23 of them have a Bloomberg
mapping in `YF_TO_BBG` today. Below is the full set with best-guess Bloomberg
references — **verify each via `<ticker> Equity` / `DES <GO>`** before pulling
history, since a few are uncertain (flagged ⚠).

| # | Internal ticker | Name | Bloomberg ref (verify) | Notes |
|---|---|---|---|---|
| 1 | FCX | Freeport-McMoRan | `FCX US Equity` | |
| 2 | SCCO | Southern Copper | `SCCO US Equity` | |
| 3 | IVN.TO | Ivanhoe Mines | `IVN CN Equity` | |
| 4 | CS.PA | "Lundin Mining (EUR listing proxy)" | ⚠ unclear | No EUR/Paris listing of Lundin Mining exists. Likely a stale placeholder — duplicate of LUN.TO. Recommend dropping or confirming with whoever set up `universe.yaml`. |
| 5 | LUN.TO | Lundin Mining | `LUN CN Equity` | |
| 6 | TECK-B.TO | Teck Resources | `TECK/B CN Equity` | Bloomberg uses `/` for share classes |
| 7 | ERO | Ero Copper | `ERO US Equity` | also dual-listed `ERO CN Equity` (TSX) |
| 8 | NEM | Newmont | `NEM US Equity` | |
| 9 | ABX.TO | Barrick Gold (TSX) | ⚠ `ABX CN Equity` or `B CN Equity` | Barrick rebranded to "Barrick Mining Corp" / ticker **B** in 2025. Check `DES` — old `ABX` may now redirect or be delisted. |
| 10 | GOLD | Barrick Gold (NYSE) | ⚠ `GOLD US Equity` or `B US Equity` | Same rename issue as #9. ABX.TO and GOLD are the *same company* — confirm you actually want both rows. |
| 11 | AEM | Agnico Eagle Mines | `AEM US Equity` | |
| 12 | WPM | Wheaton Precious Metals | `WPM US Equity` | streaming model — AISC/reserves not applicable |
| 13 | KGC | Kinross Gold | `KGC US Equity` | |
| 14 | FNV | Franco-Nevada | `FNV US Equity` | streaming model — AISC/reserves not applicable |
| 15 | NST.AX | Northern Star Resources | `NST AU Equity` | |
| 16 | EVN.AX | Evolution Mining | `EVN AU Equity` | |
| 17 | BHP.AX | BHP Group | `BHP AU Equity` | |
| 18 | RIO.AX | Rio Tinto | `RIO AU Equity` | |
| 19 | FMG.AX | Fortescue | `FMG AU Equity` | |
| 20 | HBM.TO | Hudbay Minerals | `HBM CN Equity` | |
| 21 | ZAG.TO | "Zinc One Resources (placeholder)" | ⚠ likely wrong | Zinc One Resources trades as `Z CN Equity` (TSXV), not ZAG. This entry is explicitly marked "placeholder" in `universe.yaml` — confirm/replace before pulling data. |
| 22 | VALE | Vale | `VALE US Equity` | |
| 23 | NIC.AX | Nickel Industries | `NIC AU Equity` | |
| 24 | PAAS | Pan American Silver | `PAAS US Equity` | |
| 25 | AG | First Majestic Silver | `AG US Equity` | |
| 26 | GLEN.L | Glencore | `GLEN LN Equity` | |
| 27 | AAL.L | Anglo American | `AAL LN Equity` | |
| 28 | S32.AX | South32 | `S32 AU Equity` | |
| 29 | ALB | Albemarle | `ALB US Equity` | |
| 30 | SQM | Sociedad Quimica y Minera | `SQM US Equity` | ADR — also has local `SQM/B CI Equity` |
| 31 | PLS.AX | Pilbara Minerals | `PLS AU Equity` | |
| 32 | MIN.AX | Mineral Resources | `MIN AU Equity` | |
| 33 | ANG.JO | AngloGold Ashanti | `ANG SJ Equity` | Bloomberg's JSE exchange code is `SJ`, not `JO` |
| 34 | SBSW | Sibanye Stillwater | `SBSW US Equity` | |

⚠ Items 4, 9, 10, 21 should be resolved/confirmed first — they're the ones
most likely to send you down a dead end in the terminal.

---

## 2. Per-equity fields — mapped to the existing CSV templates

For **all 34 tickers above**, the manual CSVs in `data/raw/fundamentals/`
already have one row per ticker (a few are missing — see §5). Fill in these
columns per ticker/period using the Bloomberg field (FLDS) mnemonics shown.
Use periodicity **annual (FY)** for backfill, quarterly (Q1–Q4) once caught up.

### `income_statement.csv`
Screen: **FA <GO> → IS** (Income Statement), set period to Annual/Quarterly.

| CSV column | Bloomberg field (FLDS) |
|---|---|
| revenue | `SALES_REV_TURN` |
| ebitda | `EBITDA` |
| ebit | `IS_OPER_INC` |
| net_income | `NET_INCOME` |
| dda | `CF_DEPR_AMORT` |
| eps_reported | `IS_EPS` (or `BASIC_EPS_CONT_OPS`) |
| eps_normalized | `EPS_ADJUSTED` (Bloomberg "Adjusted EPS") |

### `balance_sheet.csv`
Screen: **FA <GO> → BS** (Balance Sheet).

| CSV column | Bloomberg field (FLDS) |
|---|---|
| total_debt | `SHORT_AND_LONG_TERM_DEBT` |
| cash | `CASH_AND_MARKETABLE_SECURITIES` |
| net_debt | `NET_DEBT` (or leave blank — loader derives total_debt − cash) |
| total_assets | `BS_TOT_ASSET` |
| equity | `TOTAL_EQUITY` |
| invested_capital | `INVESTED_CAPITAL` |
| goodwill | `BS_GOODWILL` |
| reclamation_liability | No standard FLDS — search "asset retirement" in BS "Other Liabilities" detail, or pull from the 10-K/annual report notes |

### `cashflow.csv`
Screen: **FA <GO> → CF** (Cash Flow Statement).

| CSV column | Bloomberg field (FLDS) |
|---|---|
| cfo | `CF_CASH_FROM_OPER` |
| capex | `CF_CAP_EXPEND_PRPTY_ADD` |
| fcf | `CF_FREE_CASH_FLOW` (or leave blank — loader derives cfo − \|capex\|) |
| dividends_paid | `CF_DVD_PAID` |
| buybacks | `CF_ACT_REPURCH_OF_CAP_STOCK` |
| growth_capex / sustaining_capex | Not a standard FLDS field — only available if disclosed in MD&A/press release; leave blank if not split out |

### `aisc.csv`, `production.csv`, `reserves.csv`
These are mining-specific (Bloomberg Intelligence) fields with patchy
coverage. Try the **`BI MINE <GO>`** dashboard (Bloomberg Intelligence —
Metals & Mining template) first; if a field is blank there, fall back to the
company's latest annual report / press release (also accessible via
**`CO <GO>` → Filings**, or **`CN <GO>`** for news).

| CSV column | Bloomberg field (FLDS) — try BI template |
|---|---|
| aisc.aisc_usd | `CF_AISC_TOTAL` (search FLDS for "AISC") |
| reserves.reserve_life_years | `CF_RESERVES_LIFE` |
| reserves.proven_mt / probable_mt | `BI_PROVEN_RESERVES`, `BI_PROBABLE_RESERVES` |
| reserves.resource_mt | `BI_TOTAL_RESOURCES` |
| production.production_amount | `BI_ANNUAL_PRODUCTION` |

For WPM and FNV (streaming names), AISC/reserves don't apply — leave these
rows blank as already noted in `universe.yaml` (`type: streaming`).

---

## 3. The "rest of the data" — not in the manual CSVs today

These datasets aren't covered by the `data/raw/fundamentals/*.csv` templates
but are needed by the rest of the pipeline. If you want, export each to its
own CSV and we can add a small loader for it.

### Prices (`prices` dataset) — per ticker, all 34
Screen: **HP <GO>** (Historical Price) → "Export" to Excel/CSV, or `GP <GO>` for a chart with export.

Fields: `PX_OPEN`, `PX_HIGH`, `PX_LOW`, `PX_LAST`, `EQY_DVD_ADJ_PX` (adjusted close), `PX_VOLUME`

### Analyst estimates (`revisions` dataset) — per ticker, all 34
Screen: **EE <GO>** (Earnings Estimates) and **ANR <GO>** (Analyst Recommendations).

Fields: `BEST_EPS`, `BEST_TARGET_PRICE`, `TOT_ANALYST_REC`

### Shares outstanding (needed for valuation but not in any CSV yet)
Field: `BS_SH_OUT` — available on `DES <GO>` or `FA <GO> → BS`.

### Commodity prices — single series each, not per-equity
Screen: **HP <GO>** on each:

| Commodity | Bloomberg ticker |
|---|---|
| copper | `LMCADS03 COMDTY` |
| aluminium | `LMAHDS03 COMDTY` |
| nickel | `LMNIDS03 COMDTY` |
| zinc | `LMZSDS03 COMDTY` |
| gold | `GOLDS COMDTY` |
| silver | `SILV COMDTY` |
| iron ore | `SCO1 COMDTY` |
| crude oil | `CL1 COMDTY` |
| nat gas | `NG1 COMDTY` |
| lithium | `LTHCCNML INDEX` |

### LME inventories — single series each
| Metal | Bloomberg ticker |
|---|---|
| copper | `LMCATOT COMDTY` |
| aluminium | `LMAHTOT COMDTY` |
| nickel | `LMNITOT COMDTY` |
| zinc | `LMZSTOT COMDTY` |
| lead | `LMPBTOT COMDTY` |
| tin | `LMSNTOT COMDTY` |

### Macro
| Column | Bloomberg ticker |
|---|---|
| cpi | `CPI INDX Index` |
| usd_index | `DXY Curncy` |
| vix | `VIX Index` |
| hy_spread | `LF98OAS Index` |
| ig_spread | `LUACOAS Index` |
| wti | `CL1 COMDTY` |
| yield_curve | `USYC2Y10 Index` |
| industrial_prod | `IP CHNG Index` |
| ism_pmi | `NAPMPMI Index` |
| caixin_pmi | `CPMINDX Index` |

### ETF / index benchmark weights
Screen: **MEMB <GO>** on each index for current weights, or **PORT <GO>** for history.

| ETF | Bloomberg index |
|---|---|
| PICK | `MXWD0MM Index` |
| XME | `SPSIMM Index` |
| MNRS | `MVMNRSTR Index` |

---

## 4. Faster alternative — Bloomberg Excel Add-in

If the Terminal's Excel Add-in (`BBComm`/Bloomberg ribbon) is available even
without `blpapi`/`xbbg` working in Python, `=BDH(...)` and `=BDP(...)`
formulas can pull all of the above directly into a spreadsheet in bulk —
much faster than screen-by-screen extraction. Worth checking before doing
this manually for 34 names × multiple periods.

---

## 5. Tickers missing from current manual CSVs

`income_statement.csv` / `reserves.csv` etc. currently have rows for 31
names but not: **CS.PA, ABX.TO, ZAG.TO, NIC.AX** (and they include a
`WMCK.AX` row that isn't in `universe.yaml` at all). Resolve the §1 ⚠ items
first, then add/remove rows in each CSV under `data/raw/fundamentals/` to
match the final 34-name list before filling in values.
