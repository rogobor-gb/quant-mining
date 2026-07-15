# Manual Data Entry Guide
**Mining Quantamental System — data/manual/**

This guide covers everything that cannot be fully automated and requires
periodic manual input. Each section explains: what it is, how often to
update, where to find the data, and what happens if it's missing.

---

## Directory structure

```
data/manual/
├── aisc_reserves.csv          ← AISC + reserves + production (2×/year)
├── caixin_pmi.csv             ← Caixin Manufacturing PMI (monthly, if scraper fails)
├── lme_inventories.csv        ← LME warehouse stocks (weekly, if scraper fails)
├── shfe_inventories.csv       ← SHFE warehouse stocks (weekly, if scraper fails)
└── etf_holdings/              ← ETF CSV drops (monthly, if auto-download fails)
    ├── PICK_YYYYMM.csv
    ├── XME_YYYYMM.csv
    └── MNRS_YYYYMM.csv
```

---

## 1. AISC, Reserves & Production — `aisc_reserves.csv`

### What it is
All-In Sustaining Cost (AISC), P+P reserve life, and annual production
volume for each stock in the universe, taken from annual reports and
earnings releases. This is the **only data source** for these metrics —
no free automated source exists.

### How often
**Twice a year:**
- **February/March** — after full-year results (most companies report in Feb–Mar)
- **August/September** — after H1 / Q2 results (some companies update AISC guidance)

Target: all 34 stocks updated within 6 weeks of each reporting season.

### What breaks if missing
- Quality factor AISC sub-score: falls back to zero or last known value
- NAV model: uses last known AISC; a `STALE_AISC` alert appears in reports after 120 days
- By-product normalisation: cannot run without both `aisc_reported` and a flag for convention

### Where to find the data

| Company type | Source | Where exactly |
|---|---|---|
| US companies (FCX, NEM, etc.) | 10-K on SEC EDGAR | edgar.sec.gov → search ticker → Annual Reports |
| Canadian companies (ABX, AEM, etc.) | AIF / Annual MD&A on SEDAR | sedar.com or company IR website |
| Australian (RIO, BHP, S32, etc.) | Annual Report + Quarterly Production Report | Company investor-relations page |
| UK / European | Annual Report | Company investor-relations page |

**AISC is usually found in:**
- The "Cost" or "Production" section of the annual report
- The "Operations Review" section of the MD&A
- A dedicated "AISC Reconciliation" appendix (required by WGC guidelines for gold miners)

### Column definitions

| Column | Format | Example | Notes |
|---|---|---|---|
| `ticker` | Exchange:Symbol or plain | FCX | Match universe.yaml |
| `report_date` | YYYY-MM-DD | 2024-12-31 | Fiscal year-end |
| `publication_date` | YYYY-MM-DD | 2025-02-28 | When the filing was released |
| `aisc_reported` | float | 1.85 | As disclosed by the company |
| `aisc_coproduct` | float | 1.85 | Co-product normalised (same units); if pure-play enter same as reported |
| `aisc_currency` | ISO code | USD | Currency of the AISC figure |
| `production_unit` | oz / lb / mt | lb | Per the commodity convention |
| `production_volume` | float | 4200000000 | Annual production in production_unit |
| `reserve_life_yrs` | float | 19.5 | P+P reserves / annual production |
| `pp_reserves` | float | 82000000000 | Total P+P reserves in production_unit |
| `source_doc` | free text | 2024 Annual Report p.18 | Audit trail |

### By-product normalisation note
If a company reports AISC net of by-product credits (e.g. copper miner
netting gold credits), enter the **as-reported** figure in `aisc_reported`
and compute the co-product AISC manually:

```
aisc_coproduct = aisc_reported + (by-product_revenue_per_primary_unit)
```

The `by-product_revenue_per_primary_unit` = (by-product revenue / primary
production volume). This is shown in the AISC reconciliation table in the
annual report. See spec §3.3 for the full methodology.

---

## 2. Caixin Manufacturing PMI — `caixin_pmi.csv`

### What it is
China Caixin/S&P Global Manufacturing PMI — a leading indicator of Chinese
industrial demand. Distinct from the NBS PMI (which is automated via FRED).

### How often
**Monthly** — only needed if the automated scraper fails. Released on the
**1st business day of each month** at 09:45 China time (01:45 UTC).

### Where to find it
- Official release: https://www.pmi.spglobal.com/Survey/PressRelease/China
- Reuters / Bloomberg wires on the 1st business day of the month
- Also at: https://tradingeconomics.com/china/manufacturing-pmi

### What breaks if missing
The cycle corroboration panel shows `CAIXIN_PMI: MISSING`. The cycle
classifier itself is NOT affected (it uses NBS PMI from FRED). Missing
Caixin PMI only affects the informational corroboration table.

### Column definitions

| Column | Format | Example |
|---|---|---|
| `date` | YYYY-MM-DD (first of the month) | 2026-05-01 |
| `caixin_manufacturing_pmi` | float | 51.2 |
| `source` | free text | Caixin/SP Global |

---

## 3. LME Inventories — `lme_inventories.csv`

### What it is
LME warehouse stocks (metric tonnes) for the six base metals traded on
the London Metal Exchange: copper, aluminium, nickel, zinc, lead, tin.

### How often
**Weekly** — only needed if the Westmetall scraper fails. The automated
scraper runs as part of the Sunday weekly job.

### Where to find it when the scraper is down

| Source | URL | Notes |
|---|---|---|
| Westmetall (primary) | westmetall.com/en/markdaten.php?action=table&field=LME_Cu_stocks | Replace Cu with Al/Ni/Zn/Pb/Sn |
| LME official | lme.com/en/metals/non-ferrous/ | Free but requires registration |
| Kitco | kitco.com/market/ | Has LME stocks summary page |

### What breaks if missing
LME inventories feed the **cycle corroboration panel** (spec §4.6), which
is informational only. Missing data shows as empty rows in the corroboration
table and does NOT block the regime classifier or composite scores.

### Column definitions

| Column | Format | Valid values |
|---|---|---|
| `date` | YYYY-MM-DD | Any date; use the report/observation date |
| `metal` | string | copper, aluminium, nickel, zinc, lead, tin |
| `stocks_tonnes` | float | Metric tonnes |

---

## 4. SHFE Inventories — `shfe_inventories.csv`

### What it is
Shanghai Futures Exchange warehouse stocks (metric tonnes) for base metals
traded on SHFE: copper, aluminium, zinc, nickel, lead, tin.

### How often
**Weekly** — only needed if the SHFE JSON API scraper fails. Released by
SHFE each Friday after market close.

### Where to find it when the scraper is down
- SHFE English site: http://www.shfe.com.cn/en/reports/
- SMM (Shanghai Metals Market): smm.cn (some free data, registration needed)
- Investing.com commodity pages list SHFE warehouse levels weekly

### What breaks if missing
Same as LME inventories — informational corroboration only. Does not
block any classifier or scoring step.

### Column definitions
Same as `lme_inventories.csv`: `date`, `metal`, `stocks_tonnes`.

---

## 5. ETF Holdings — `data/manual/etf_holdings/`

### What it is
Monthly holdings CSVs for the three benchmark ETFs: PICK, XME, MNRS.

### How often
**Monthly** — only needed if the automated ETF downloader fails. The
downloader runs during the monthly job (first business day of each month).

### Where to download manually

| ETF | Issuer | Holdings page |
|---|---|---|
| PICK | BlackRock iShares | ishares.com → search "PICK" → Holdings tab → Download CSV |
| XME | SPDR (State Street) | ssga.com → search "XME" → Holdings → Download |
| MNRS | Sprott Asset Mgmt | sprott.com → search "SJNK" → Fund Information → Holdings |

### File naming convention
Save the file as `{ETF}_{YYYYMM}.csv` in `data/manual/etf_holdings/`, e.g.:

```
data/manual/etf_holdings/PICK_202601.csv
data/manual/etf_holdings/XME_202601.csv
data/manual/etf_holdings/MNRS_202601.csv
```

The `ETFHoldingsLoader` automatically picks up any CSV in `data/raw/etf_holdings/`
(note: copy here first, it reads from `data/raw/`, not `data/manual/`):

```
copy data\manual\etf_holdings\PICK_202601.csv data\raw\etf_holdings\PICK_202601.csv
```

### What breaks if missing
The `etf_holdings.parquet` staleness gate is **45 days**. After 45 days
without a fresh file, active-score rebalances are **suppressed** (reports
are written with a `STALE` banner but no portfolio changes are made).

---

## 6. Alpha Vantage — configuration only

Alpha Vantage is already integrated; it requires a **one-time setup**:

1. Register at: https://www.alphavantage.co/support/#api-key  (free, takes 30 seconds)
2. Copy the API key you receive
3. Add it to `data/` at the project root as `.env`:

```
ALPHA_VANTAGE_API_KEY=your_key_here
```

Or set it as a Windows environment variable:

```powershell
[System.Environment]::SetEnvironmentVariable("ALPHA_VANTAGE_API_KEY", "your_key_here", "User")
```

**Free tier limit: 25 calls per day.** The loader automatically rotates
through all 34 tickers — the full universe refreshes approximately every
1–2 days.

---

## 7. Quarterly checklist

Print and check off each quarter (Jan, Apr, Jul, Oct reporting season):

```
QUARTERLY DATA CHECKLIST — Q___  ___________

AISC / Reserves (due within 6 weeks of most companies reporting)
  [ ] Batch 1 (majors — BHP, RIO, FCX, NEM, AEM, GOLD, WPM, FNV): update aisc_reserves.csv
  [ ] Batch 2 (mid-caps): update aisc_reserves.csv
  [ ] Batch 3 (smalls / developers): update aisc_reserves.csv
  [ ] Remove any rows older than 12 months if company guidance was NOT updated
  [ ] Check any by-product credit changes (note in source_doc column)

ETF Holdings (if auto-download failed this month)
  [ ] PICK: downloaded YYYYMM.csv → copied to data/raw/etf_holdings/
  [ ] XME:  downloaded YYYYMM.csv → copied to data/raw/etf_holdings/
  [ ] MNRS: downloaded YYYYMM.csv → copied to data/raw/etf_holdings/

Universe review (quarterly job, but confirm manually)
  [ ] Any M&A in universe? Update universe.yaml (remove acquired, add successor)
  [ ] Any delistings or suspensions? Remove from universe.yaml
  [ ] Any new liquid names to add? Check market cap > $500M, ADV > $5M

Sign-off: ________________  Date: __________
```

---

## 8. LLM-assisted data extraction (Phase 2 — planned)

In Phase 2, AISC and reserve data extraction will be semi-automated using
an LLM pipeline:

1. Download annual report PDFs from company IR pages (1 script per company)
2. Pass PDFs through a Claude prompt that extracts the AISC reconciliation
   table and reserve statement
3. Human spot-checks the extracted values against the source page number
4. Approved values are written directly to `aisc_reserves.csv`

This will reduce the manual data-entry burden from ~2–3 hours twice a year
to ~30 minutes of spot-checking. Implementation target: Phase 4 (Weeks 10–12).

---

*Last updated: 2026-05-23*
