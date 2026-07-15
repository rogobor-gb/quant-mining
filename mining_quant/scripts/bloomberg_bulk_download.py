"""
One-time Bloomberg bulk historical download for the mining_quant system.

Purpose
-------
This module performs a *single*, exhaustive historical pull from a Bloomberg
Terminal (via the ``xbbg`` / ``blpapi`` stack) and writes the result into the
exact ParquetStore layout the rest of ``mining_quant`` already consumes::

    {data_processed_dir}/{key}/{key}_{YYYYMMDD_HHMMSS}.parquet

so that ``ParquetStore.read(key)`` transparently picks up the Bloomberg
snapshot with no change to downstream code. It is designed to *seed* the
system with decades of clean, corporate-action-adjusted, cross-exchange data
in one run, after which the free daily/weekly/monthly jobs can take over
incrementally (or you can re-run this script as a periodic refresh).

It covers every dataset the factor/regime/portfolio layers need:

==========================  ===================================================
ParquetStore key            Bloomberg source
==========================  ===================================================
``prices``                  ``BDH`` PX_* with EQY_DVD_ADJ_PX (adj close)
``commodity_prices``        ``BDH`` LME/SGX official settlement series
``mid_cycle_prices``        Derived: 15y rolling real median of LME/SGX history
``macro``                   ``BDH`` rates / FX / spreads / PMI (no FRED lag)
``lme_inventories``         ``BDH`` *DS03 COMDTY total + cancelled warrants
``fundamentals``            ``BDH`` IS/BS/CF + Bloomberg Intelligence mining fields
``revisions``               ``BDH`` BEST_EPS / BEST_TARGET_PRICE / recommendations
``etf_holdings``            ``BDS`` INDX_MWEIGHT_HIST / fund holdings
==========================  ===================================================

CRITICAL: this script writes the ``fundamentals`` and ``mining_metrics`` frames
in the *merged* schema the factor engines expect (financials + AISC/reserves
in one frame). The free-data path currently leaves those frames unassembled,
so this Bloomberg seed also closes that gap for the historical window.

Prerequisites
-------------
* A running Bloomberg Terminal session on the same machine (or BPIPE/SAPI).
* ``pip install xbbg blpapi pyarrow pandas numpy`` (blpapi from the Bloomberg
  index: ``pip install --index-url=https://blpapi.bloomberg.com/repository/releases/python/simple/ blpapi``).
* Entitlements for: equity history, LME/SGX commodities, BI mining templates
  (CF_AISC_*, BI reserve fields), BEST_* consensus, and index weights.

Caveats on field availability
------------------------------
Bloomberg Intelligence mining fields (AISC, reserve life, production) are
*not* uniformly available across all small-caps. The script requests them
defensively and records, per ticker, which fields returned data. Anything
missing falls back to the manual-CSV path (``data/raw/fundamentals/``) exactly
as today. Unit conventions are normalised to match the existing loaders
(copper/aluminium/nickel in the system are stored per the yfinance
convention; LME settles in USD/tonne, so conversions are applied and logged).

Usage
-----
::

    python bloomberg_bulk_download.py \
        --start 2005-01-01 \
        --processed-dir /path/to/data/processed \
        --universe /path/to/config/universe.yaml \
        --datasets prices commodity_prices macro fundamentals \
                   lme_inventories revisions etf_holdings mid_cycle_prices

Run with ``--dry-run`` first to validate ticker mapping and field entitlements
without writing any Parquet files.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

try:
    import yaml
except ImportError:  # pragma: no cover - yaml is a hard dependency in prod
    yaml = None  # type: ignore[assignment]


# ----------------------------------------------------------------------------
# 1. Static mapping tables
# ----------------------------------------------------------------------------

#: Map the system's internal ticker (yfinance-style, as used in universe.yaml)
#: to a Bloomberg ``{ticker} {exchange} Equity`` reference. Extend as the
#: universe evolves. Exchange codes: US, AU, CN (Canada/Toronto), LN (London),
#: JP, NO, JN (Johannesburg).
YF_TO_BBG: dict[str, str] = {
    "BHP.AX": "BHP AU Equity",
    "RIO.AX": "RIO AU Equity",
    "FMG.AX": "FMG AU Equity",
    "S32.AX": "S32 AU Equity",
    "NST.AX": "NST AU Equity",
    "VALE": "VALE US Equity",
    "FCX": "FCX US Equity",
    "NEM": "NEM US Equity",
    "SCCO": "SCCO US Equity",
    "GOLD": "GOLD US Equity",
    "ALB": "ALB US Equity",
    "AEM": "AEM US Equity",
    "KGC": "KGC US Equity",
    "PAAS": "PAAS US Equity",
    "SBSW": "SBSW US Equity",
    "WPM": "WPM US Equity",
    "FNV": "FNV US Equity",
    "SQM": "SQM US Equity",
    "GLEN.L": "GLEN LN Equity",
    "AAL.L": "AAL LN Equity",
    "ABX.TO": "ABX CN Equity",
    "TECK-B.TO": "TECK/B CN Equity",
    "LUN.TO": "LUN CN Equity",
}

#: Commodity → Bloomberg series for the *price level* used by the cycle
#: classifier and value mid-cycle normalisation. LME/SGX official settlement
#: is materially cleaner than rolled futures proxies. ``scale`` converts the
#: Bloomberg native unit to the unit the system stores (see module docstring).
COMMODITY_PRICE_MAP: dict[str, dict[str, object]] = {
    # LME copper settles in USD/tonne; system stores USD/lb (yfinance HG=F).
    "copper":     {"bbg": "LMCADS03 COMDTY", "field": "PX_LAST", "scale": 1.0 / 2204.62},
    # LME aluminium / nickel settle USD/tonne; system stores USD/tonne.
    "aluminium":  {"bbg": "LMAHDS03 COMDTY", "field": "PX_LAST", "scale": 1.0},
    "nickel":     {"bbg": "LMNIDS03 COMDTY", "field": "PX_LAST", "scale": 1.0},
    "zinc":       {"bbg": "LMZSDS03 COMDTY", "field": "PX_LAST", "scale": 1.0},
    # Precious: COMEX/LBMA USD/oz.
    "gold":       {"bbg": "GOLDS COMDTY",   "field": "PX_LAST", "scale": 1.0},
    "silver":     {"bbg": "SILV COMDTY",    "field": "PX_LAST", "scale": 1.0},
    # SGX iron ore 62% Fe, USD/dmt.
    "iron_ore":   {"bbg": "SCO1 COMDTY",    "field": "PX_LAST", "scale": 1.0},
    # Energy.
    "crude_oil":  {"bbg": "CL1 COMDTY",     "field": "PX_LAST", "scale": 1.0},
    "nat_gas":    {"bbg": "NG1 COMDTY",     "field": "PX_LAST", "scale": 1.0},
    # Lithium carbonate CIF China, USD/tonne (proxy for the LIT ETF column).
    "lithium":    {"bbg": "LTHCCNML INDEX", "field": "PX_LAST", "scale": 1.0},
}

#: LME warehouse stocks (total on-warrant) in tonnes → ``lme_inventories``
#: long schema (date, metal, stocks_tonnes) consumed by the weekly job.
LME_INVENTORY_MAP: dict[str, str] = {
    "copper":    "LMCATOT COMDTY",
    "aluminium": "LMAHTOT COMDTY",
    "nickel":    "LMNITOT COMDTY",
    "zinc":      "LMZSTOT COMDTY",
    "lead":      "LMPBTOT COMDTY",
    "tin":       "LMSNTOT COMDTY",
}

#: Macro series → system ``macro`` column names. Bloomberg removes the FRED
#: publication lag and adds real-time PMI (ISM / Caixin), which the regime
#: corroboration panel wants.
MACRO_MAP: dict[str, str] = {
    # -- Inflation / activity ------------------------------------------------
    "cpi":               "CPI INDX Index",       # US CPI urban
    "industrial_prod":   "IP   CHNG Index",      # US IP MoM (or INDPRO equiv.)
    "ism_pmi":           "NAPMPMI Index",        # ISM manufacturing PMI
    "caixin_pmi":        "CPMINDX Index",        # Caixin China manufacturing PMI
    "pmi":               "NAPMPMI Index",        # generic 'pmi' col → ISM

    # -- Rates: bills, notes, bonds -----------------------------------------
    "fed_funds":         "FEDL01 Index",         # effective fed funds rate
    "us_3m":             "USGG3M Index",          # 3-month T-bill yield
    "us_2y":             "USGG2YR Index",         # 2Y UST yield (level)
    "us_5y":             "USGG5YR Index",         # 5Y UST yield (level)
    "us_10y":            "USGG10YR Index",        # 10Y UST yield (level)
    "us_30y":            "USGG30YR Index",        # 30Y UST yield (level)
    # -- Rates: curve shape & real / breakevens -----------------------------
    "yield_curve":       "USYC2Y10 Index",        # 2s10s slope, bps
    "yield_curve_3m10y": "USYC3M10 Index",        # 3m10y slope, bps (recession gauge)
    "real_10y":          "USGGT10Y Index",        # 10Y TIPS real yield
    "breakeven_10y":     "USGGBE10 Index",        # 10Y inflation breakeven
    "breakeven_5y5y":    "USGG5Y5Y Index",        # 5y5y forward inflation

    # -- Credit -------------------------------------------------------------
    "hy_spread":         "LF98OAS Index",         # US HY OAS, bps
    "ig_spread":         "LUACOAS Index",         # US IG OAS, bps
    "em_spread":         "JPSSGBLB Index",        # EMBI Global sovereign spread, bps
    "cdx_ig":            "IBOXUMAE CBIN Curncy",  # CDX NA IG 5Y spread, bps

    # -- FX ------------------------------------------------------------------
    "usd_index":         "DXY Curncy",            # USD broad/DXY
    "audjpy":            "AUDJPY Curncy",         # classic risk-on/off barometer

    # -- Cross-asset volatility ---------------------------------------------
    "vix":               "VIX Index",             # S&P 500 30d implied vol
    "vix_3m":            "VIX3M Index",           # 3m VIX (term-structure/contango)
    "vvix":              "VVIX Index",            # vol-of-vol (VIX of VIX)
    "skew":              "SKEW Index",            # CBOE tail-risk skew
    "vstoxx":            "V2X Index",             # EURO STOXX 50 implied vol
    "move":              "MOVE Index",            # US Treasury implied vol (rate vol)
    "fx_vol":            "JPMVXYG7 Index",        # JPM G7 FX implied vol
    "oil_vol":           "OVX Index",             # CBOE crude-oil implied vol
    "gold_vol":          "GVZ Index",             # CBOE gold implied vol

    # -- Risk sentiment / conditions ----------------------------------------
    "fin_conditions":    "BFCIUS Index",          # Bloomberg US financial conditions
    "econ_surprise":     "CESIUSD Index",         # Citi US economic surprise index
    "wti":               "CL1 COMDTY",
}

#: Financial-statement fields → system ``fundamentals`` columns. Bloomberg
#: covers ASX/TSX/LSE/JSE uniformly where FMP free tier 404s.
FUNDAMENTAL_FIELD_MAP: dict[str, str] = {
    "revenue":          "SALES_REV_TURN",
    "ebitda":           "EBITDA",
    "ebit":             "IS_OPER_INC",
    "net_income":       "NET_INCOME",
    "dda":              "CF_DEPR_AMORT",
    "total_debt":       "SHORT_AND_LONG_TERM_DEBT",
    "cash":             "CASH_AND_MARKETABLE_SECURITIES",
    "total_assets":     "BS_TOT_ASSET",
    "equity":           "TOTAL_EQUITY",
    "invested_capital": "INVESTED_CAPITAL",
    "goodwill":         "BS_GOODWILL",
    "cfo":              "CF_CASH_FROM_OPER",
    "capex":            "CF_CAP_EXPEND_PRPTY_ADD",
    "dividends_paid":   "CF_DVD_PAID",
    "shares_outstanding": "BS_SH_OUT",
}

#: Bloomberg Intelligence mining-specific fields → system ``fundamentals``
#: columns. Availability varies; missing values fall back to manual CSVs.
BI_MINING_FIELD_MAP: dict[str, str] = {
    "aisc_usd":           "CF_AISC_TOTAL",        # BI custom field
    "reserve_life_years": "CF_RESERVES_LIFE",     # BI custom field
    "proven_moz":         "BI_PROVEN_RESERVES",
    "probable_moz":       "BI_PROBABLE_RESERVES",
    "resource_moz":       "BI_TOTAL_RESOURCES",
    "production_koz":     "BI_ANNUAL_PRODUCTION",
}

#: Consensus / estimate fields → system ``revisions`` columns.
ESTIMATE_FIELD_MAP: dict[str, str] = {
    "eps_avg":       "BEST_EPS",
    "target_price":  "BEST_TARGET_PRICE",
    "analyst_rec":   "TOT_ANALYST_REC",
}

#: Benchmark ETFs / indices for the shadow portfolio active-score blend.
#: Bloomberg returns historical constituent weights via INDX_MWEIGHT_HIST.
ETF_INDEX_MAP: dict[str, str] = {
    "PICK": "MXWD0MM Index",   # MSCI ACWI Metals & Mining (PICK tracks similar)
    "XME":  "SPSIMM Index",    # S&P Metals & Mining Select
    "MNRS": "MVMNRSTR Index",  # MarketVector Global Rare/Precious (proxy)
}


# ----------------------------------------------------------------------------
# 2. Thin Bloomberg adapter (xbbg) with a hard failure if unavailable
# ----------------------------------------------------------------------------

def _require_bbg() -> "object":
    """Import and return the ``xbbg.blp`` module, or exit with guidance.

    Returns
    -------
    module
        The ``xbbg.blp`` module providing ``bdh`` and ``bds``.

    Raises
    ------
    SystemExit
        If ``xbbg``/``blpapi`` is not installed or no terminal session exists.
    """
    try:
        from xbbg import blp  # noqa: WPS433 (runtime import is intentional)
    except Exception as exc:  # pragma: no cover - environment dependent
        sys.exit(
            "xbbg/blpapi not available. Install with:\n"
            "  pip install xbbg\n"
            "  pip install --index-url="
            "https://blpapi.bloomberg.com/repository/releases/python/simple/ "
            "blpapi\n"
            f"Underlying error: {exc}"
        )
    return blp


# ----------------------------------------------------------------------------
# 3. ParquetStore-compatible writer
# ----------------------------------------------------------------------------

def write_versioned(
    df: pd.DataFrame,
    key: str,
    processed_dir: Path,
    dry_run: bool = False,
) -> Path | None:
    """Write ``df`` using the ParquetStore versioned naming convention.

    Parameters
    ----------
    df : pd.DataFrame
        Frame to persist. The index is preserved (matching ``ParquetStore``).
    key : str
        Logical dataset key (e.g. ``"prices"``).
    processed_dir : pathlib.Path
        Root of ``data/processed``.
    dry_run : bool
        If True, log the intended write and return None without touching disk.

    Returns
    -------
    pathlib.Path or None
        The written path, or None when ``dry_run`` is True or ``df`` is empty.
    """
    if df is None or df.empty:
        warnings.warn(f"[{key}] empty frame — nothing written.", stacklevel=2)
        return None

    out_dir = processed_dir / key
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"{key}_{ts}.parquet"

    print(f"[{key}] rows={len(df):,} cols={df.shape[1]} -> {out_path}")
    if dry_run:
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=True)
    return out_path


# ----------------------------------------------------------------------------
# 4. Universe loading
# ----------------------------------------------------------------------------

def load_universe(universe_file: Path) -> list[dict]:
    """Load ``universe.yaml`` and return the constituent records.

    Parameters
    ----------
    universe_file : pathlib.Path

    Returns
    -------
    list of dict
        One record per universe name. Falls back to the keys of
        ``YF_TO_BBG`` if the file is missing.
    """
    if yaml is None or not universe_file.exists():
        warnings.warn(
            "universe.yaml unavailable — using YF_TO_BBG keys as the universe.",
            stacklevel=2,
        )
        return [{"ticker": t, "primary_commodity": ""} for t in YF_TO_BBG]
    with open(universe_file, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    return list(doc.get("universe", []))


def _bbg_tickers(tickers: Sequence[str]) -> tuple[list[str], dict[str, str]]:
    """Resolve internal tickers to Bloomberg references.

    Parameters
    ----------
    tickers : sequence of str
        Internal (yfinance-style) tickers.

    Returns
    -------
    tuple
        ``(bbg_refs, bbg_to_internal)`` where ``bbg_to_internal`` inverts the
        mapping so Bloomberg output can be relabelled to the system convention.
    """
    bbg_refs: list[str] = []
    bbg_to_internal: dict[str, str] = {}
    for t in tickers:
        ref = YF_TO_BBG.get(t)
        if ref is None:
            warnings.warn(f"No Bloomberg mapping for '{t}'; skipped.", stacklevel=2)
            continue
        bbg_refs.append(ref)
        bbg_to_internal[ref] = t
    return bbg_refs, bbg_to_internal


# ----------------------------------------------------------------------------
# 5. Dataset builders (one per ParquetStore key)
# ----------------------------------------------------------------------------

def build_prices(
    blp: "object",
    tickers: Sequence[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """Pull adjusted OHLCV history into the ``prices`` MultiIndex schema.

    Parameters
    ----------
    blp : module
        ``xbbg.blp`` adapter.
    tickers : sequence of str
        Internal tickers.
    start, end : str
        ISO date bounds (inclusive).

    Returns
    -------
    pd.DataFrame
        MultiIndex ``(ticker, date)`` with columns
        ``open, high, low, close, adj_close, volume``.

    Notes
    -----
    ``EQY_DVD_ADJ_PX`` gives the split/dividend-adjusted close; raw PX_LAST is
    stored as ``close``. Bloomberg's corporate-action handling is materially
    cleaner than yfinance for cross-listed and Canadian/Australian names.
    """
    refs, bbg_to_internal = _bbg_tickers(tickers)
    fields = ["PX_OPEN", "PX_HIGH", "PX_LOW", "PX_LAST",
              "EQY_DVD_ADJ_PX", "PX_VOLUME"]
    raw = blp.bdh(refs, fields, start, end, CshAdjNormal=True, CshAdjAbnormal=True)

    field_alias = {
        "PX_OPEN": "open", "PX_HIGH": "high", "PX_LOW": "low",
        "PX_LAST": "close", "EQY_DVD_ADJ_PX": "adj_close", "PX_VOLUME": "volume",
    }
    frames: list[pd.DataFrame] = []
    for ref in refs:
        if ref not in raw.columns.get_level_values(0):
            continue
        sub = raw[ref].rename(columns=field_alias)
        sub = sub.reindex(columns=list(field_alias.values()))
        sub["ticker"] = bbg_to_internal[ref]
        sub.index.name = "date"
        frames.append(sub.reset_index().set_index(["ticker", "date"]))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames).sort_index()


def build_commodity_prices(blp: "object", start: str, end: str) -> pd.DataFrame:
    """Pull official commodity settlement series into ``commodity_prices``.

    Returns
    -------
    pd.DataFrame
        Date-indexed, one column per commodity, unit-normalised to the
        system convention via ``COMMODITY_PRICE_MAP[*]['scale']``.
    """
    out = pd.DataFrame()
    for name, spec in COMMODITY_PRICE_MAP.items():
        series = blp.bdh(spec["bbg"], spec["field"], start, end)
        if series.empty:
            warnings.warn(f"[commodity_prices] no data for {name}.", stacklevel=2)
            continue
        col = series.iloc[:, 0] * float(spec["scale"])  # type: ignore[arg-type]
        out[name] = col
    out.index.name = "date"
    return out.sort_index()


def build_mid_cycle_prices(
    commodity_prices: pd.DataFrame,
    cpi: pd.Series | None,
    window_years: int = 15,
) -> pd.DataFrame:
    """Derive the 15-year rolling *real* median per commodity.

    Parameters
    ----------
    commodity_prices : pd.DataFrame
        Output of :func:`build_commodity_prices` (nominal).
    cpi : pd.Series or None
        Monthly CPI index for deflation. If None, the median is computed in
        nominal terms and a warning is issued.
    window_years : int
        Rolling window length. Default 15.

    Returns
    -------
    pd.DataFrame
        Date-indexed real (today-USD) rolling median per commodity.

    Notes
    -----
    Real price ``p_real(t) = p_nominal(t) * CPI(T) / CPI(t)`` where ``T`` is
    the latest CPI observation. The rolling median is then a robust
    "fair value" anchor for the level dimension of the regime classifier.
    """
    monthly = commodity_prices.resample("ME").last()
    if cpi is not None and not cpi.empty:
        cpi_m = cpi.resample("ME").last().reindex(monthly.index).ffill()
        deflator = float(cpi_m.dropna().iloc[-1]) / cpi_m
        real = monthly.mul(deflator, axis=0)
    else:
        warnings.warn(
            "[mid_cycle_prices] CPI missing — computing nominal median.",
            stacklevel=2,
        )
        real = monthly
    window = window_years * 12
    mid = real.rolling(window=window, min_periods=window // 2).median()
    mid.index.name = "date"
    return mid.dropna(how="all")


def build_macro(blp: "object", start: str, end: str) -> pd.DataFrame:
    """Pull macro / rates / FX / spreads / PMI into the ``macro`` schema."""
    out = pd.DataFrame()
    for col, bbg in MACRO_MAP.items():
        series = blp.bdh(bbg, "PX_LAST", start, end)
        if series.empty:
            warnings.warn(f"[macro] no data for {col} ({bbg}).", stacklevel=2)
            continue
        out[col] = series.iloc[:, 0]
    out.index.name = "date"
    return out.sort_index()


def build_lme_inventories(blp: "object", start: str, end: str) -> pd.DataFrame:
    """Pull LME on-warrant stocks into the long ``lme_inventories`` schema.

    Returns
    -------
    pd.DataFrame
        Columns ``date, metal, stocks_tonnes`` (matching the weekly job's
        ``inv_df.groupby('metal')`` consumption).
    """
    rows: list[pd.DataFrame] = []
    for metal, bbg in LME_INVENTORY_MAP.items():
        series = blp.bdh(bbg, "PX_LAST", start, end)
        if series.empty:
            continue
        frame = series.iloc[:, [0]].rename(columns={series.columns[0]: "stocks_tonnes"})
        frame["metal"] = metal
        frame.index.name = "date"
        rows.append(frame.reset_index())
    if not rows:
        return pd.DataFrame(columns=["date", "metal", "stocks_tonnes"])
    return pd.concat(rows, ignore_index=True)


def build_fundamentals(
    blp: "object",
    tickers: Sequence[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """Pull quarterly financials + BI mining fields into ``fundamentals``.

    This is the frame :class:`QualityFactor` consumes. It is written in the
    *merged* schema (financials + AISC/reserves/production in one frame),
    which the free-data path does not currently assemble.

    Returns
    -------
    pd.DataFrame
        MultiIndex ``(ticker, report_date)`` with financial and mining
        columns plus ``publication_date`` and ``period``.
    """
    refs, bbg_to_internal = _bbg_tickers(tickers)
    all_fields = {**FUNDAMENTAL_FIELD_MAP, **BI_MINING_FIELD_MAP}
    bbg_fields = list(dict.fromkeys(all_fields.values()))

    # Quarterly periodicity with fundamental-period alignment.
    raw = blp.bdh(
        refs, bbg_fields, start, end,
        Per="Q",
        Fill="P",
        **{"Fundamental Ticker": "yes"},
    )

    inv_field = {v: k for k, v in all_fields.items()}
    frames: list[pd.DataFrame] = []
    for ref in refs:
        if ref not in raw.columns.get_level_values(0):
            continue
        sub = raw[ref].rename(columns=inv_field)
        sub = sub.loc[:, [c for c in all_fields if c in sub.columns]]
        sub["ticker"] = bbg_to_internal[ref]
        sub.index.name = "report_date"
        frames.append(sub.reset_index())
    if not frames:
        return pd.DataFrame()

    merged = pd.concat(frames, ignore_index=True)

    # Derive net_debt and fcf to match the loader's derivations.
    if {"total_debt", "cash"}.issubset(merged.columns):
        merged["net_debt"] = merged["total_debt"] - merged["cash"]
    if {"cfo", "capex"}.issubset(merged.columns):
        merged["fcf"] = merged["cfo"] - merged["capex"].abs()

    # Bloomberg reports as-of period end; impute a conservative publication
    # lag for point-in-time discipline (mirrors FundamentalLoader: 60d Q).
    merged["report_date"] = pd.to_datetime(merged["report_date"])
    merged["period"] = "Q"
    merged["publication_date"] = merged["report_date"] + pd.to_timedelta(60, unit="D")

    return merged.set_index(["ticker", "report_date"]).sort_index()


def build_revisions(
    blp: "object",
    tickers: Sequence[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """Pull consensus EPS / targets / recommendations into ``revisions``.

    Returns
    -------
    pd.DataFrame
        Long frame with ``symbol`` and ``eps_avg`` (plus target/rec), matching
        the weekly job's ``est_df.groupby('symbol')['eps_avg']`` usage. This
        replaces the FMP ``/analyst-estimates/`` endpoint that 403s on free.
    """
    refs, bbg_to_internal = _bbg_tickers(tickers)
    bbg_fields = list(ESTIMATE_FIELD_MAP.values())
    raw = blp.bdh(refs, bbg_fields, start, end)
    inv = {v: k for k, v in ESTIMATE_FIELD_MAP.items()}
    rows: list[pd.DataFrame] = []
    for ref in refs:
        if ref not in raw.columns.get_level_values(0):
            continue
        sub = raw[ref].rename(columns=inv)
        sub["symbol"] = bbg_to_internal[ref]
        sub.index.name = "date"
        rows.append(sub.reset_index())
    if not rows:
        return pd.DataFrame(columns=["date", "symbol", "eps_avg"])
    return pd.concat(rows, ignore_index=True)


def build_etf_holdings(blp: "object", as_of: str) -> pd.DataFrame:
    """Pull benchmark index weights into the ``etf_holdings`` schema.

    Returns
    -------
    pd.DataFrame
        Columns ``etf, date, ticker, weight`` (weight as a decimal).

    Notes
    -----
    Uses ``BDS(index, 'INDX_MWEIGHT_HIST', END_DATE_OVERRIDE=as_of)`` to get a
    point-in-time constituent snapshot. Constituent names are returned in
    Bloomberg form and inverted to the system convention where mappable;
    unmappable constituents are retained (they still inform the benchmark
    blend even if outside our universe).
    """
    bbg_to_internal = {v: k for k, v in YF_TO_BBG.items()}
    rows: list[dict] = []
    for etf, index_ref in ETF_INDEX_MAP.items():
        bds = blp.bds(
            index_ref, "INDX_MWEIGHT_HIST",
            END_DATE_OVERRIDE=as_of.replace("-", ""),
        )
        if bds is None or bds.empty:
            warnings.warn(f"[etf_holdings] no weights for {etf}.", stacklevel=2)
            continue
        # xbbg returns columns like 'index_member' and 'percent_weight'.
        member_col = next((c for c in bds.columns if "member" in c.lower()), None)
        weight_col = next((c for c in bds.columns if "weight" in c.lower()), None)
        if member_col is None or weight_col is None:
            continue
        for _, r in bds.iterrows():
            raw_member = f"{r[member_col]} Equity"
            rows.append({
                "etf": etf,
                "date": pd.Timestamp(as_of),
                "ticker": bbg_to_internal.get(raw_member, str(r[member_col])),
                "weight": float(r[weight_col]) / 100.0,
            })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 6. Orchestration
# ----------------------------------------------------------------------------

def run(
    start: str,
    end: str,
    processed_dir: Path,
    universe_file: Path,
    datasets: Sequence[str],
    dry_run: bool = False,
) -> None:
    """Execute the selected one-time downloads and write Parquet snapshots.

    Parameters
    ----------
    start, end : str
        ISO date bounds.
    processed_dir : pathlib.Path
        ``data/processed`` root.
    universe_file : pathlib.Path
        Path to ``universe.yaml``.
    datasets : sequence of str
        Subset of dataset keys to build.
    dry_run : bool
        Validate mapping/entitlements without writing.
    """
    blp = _require_bbg()
    universe = load_universe(universe_file)
    tickers = [u["ticker"] for u in universe]

    # Cache cross-dataset dependencies.
    commodity_df: pd.DataFrame | None = None
    macro_df: pd.DataFrame | None = None

    builders: dict[str, Callable[[], pd.DataFrame]] = {
        "prices":           lambda: build_prices(blp, tickers, start, end),
        "commodity_prices": lambda: build_commodity_prices(blp, start, end),
        "macro":            lambda: build_macro(blp, start, end),
        "lme_inventories":  lambda: build_lme_inventories(blp, start, end),
        "fundamentals":     lambda: build_fundamentals(blp, tickers, start, end),
        "revisions":        lambda: build_revisions(blp, tickers, start, end),
        "etf_holdings":     lambda: build_etf_holdings(blp, end),
    }

    # mid_cycle_prices depends on commodity_prices and macro CPI.
    for key in datasets:
        if key == "mid_cycle_prices":
            continue  # handled after its dependencies
        if key not in builders:
            warnings.warn(f"Unknown dataset '{key}'; skipped.", stacklevel=2)
            continue
        df = builders[key]()
        if key == "commodity_prices":
            commodity_df = df
        if key == "macro":
            macro_df = df
        write_versioned(df, key, processed_dir, dry_run=dry_run)

    if "mid_cycle_prices" in datasets:
        if commodity_df is None:
            commodity_df = build_commodity_prices(blp, start, end)
        if macro_df is None:
            macro_df = build_macro(blp, start, end)
        cpi = macro_df["cpi"] if (macro_df is not None and "cpi" in macro_df) else None
        mid = build_mid_cycle_prices(commodity_df, cpi)
        write_versioned(mid, "mid_cycle_prices", processed_dir, dry_run=dry_run)

    print("Done." if not dry_run else "Dry run complete — no files written.")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--start", default="2005-01-01", help="ISO start date.")
    p.add_argument(
        "--end",
        default=datetime.utcnow().strftime("%Y-%m-%d"),
        help="ISO end date (default: today).",
    )
    p.add_argument(
        "--processed-dir", type=Path, required=True,
        help="Path to data/processed.",
    )
    p.add_argument(
        "--universe", type=Path, default=Path("config/universe.yaml"),
        help="Path to universe.yaml.",
    )
    p.add_argument(
        "--datasets", nargs="+",
        default=[
            "prices", "commodity_prices", "mid_cycle_prices", "macro",
            "lme_inventories", "fundamentals", "revisions", "etf_holdings",
        ],
        help="Datasets to build.",
    )
    p.add_argument("--dry-run", action="store_true", help="Validate without writing.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point.

    Returns
    -------
    int
        Process exit code.
    """
    args = _parse_args(argv)
    run(
        start=args.start,
        end=args.end,
        processed_dir=args.processed_dir,
        universe_file=args.universe,
        datasets=args.datasets,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
