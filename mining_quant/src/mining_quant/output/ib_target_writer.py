"""
IB tracking-platform output writer.

Produces three deliverables per run:
  targets/target_YYYYMMDD.csv      — daily trading input (weights)
  benchmark/benchmark_YYYYMMDD.csv — ETF shadow weights for TE monitoring
  diag/model_diag.csv              — appended diagnostics row (one per run)

All target/benchmark writes are atomic (.tmp + os.replace). The file contract
is defined in MINE_OUTPUT_BRIEF.md.
"""

from __future__ import annotations

import csv
import os
from datetime import date
from pathlib import Path

import pandas as pd

_UNIVERSE_ID = "GLOBAL_MINING_QUANTAMENTAL"
_BASE_CURRENCY = "USD"
_MODEL_VERSION = "0.1.0"

# (ib_symbol, trading_currency, ib_exchange, sector)
_UNIVERSE_META: dict[str, tuple[str, str, str, str]] = {
    "FCX":        ("FCX",    "USD", "SMART", "copper"),
    "SCCO":       ("SCCO",   "USD", "SMART", "copper"),
    "IVN.TO":     ("IVN",    "CAD", "TSX",   "copper"),
    "CS.PA":      ("CS",     "EUR", "SBF",   "copper"),
    "LUN.TO":     ("LUN",    "CAD", "TSX",   "copper"),
    "TECK-B.TO":  ("TECK B", "CAD", "TSX",   "copper"),
    "ERO":        ("ERO",    "USD", "SMART", "copper"),
    "NEM":        ("NEM",    "USD", "SMART", "gold"),
    "ABX.TO":     ("ABX",    "CAD", "TSX",   "gold"),
    "GOLD":       ("GOLD",   "USD", "SMART", "gold"),
    "AEM":        ("AEM",    "USD", "SMART", "gold"),
    "WPM":        ("WPM",    "USD", "SMART", "gold"),
    "KGC":        ("KGC",    "USD", "SMART", "gold"),
    "FNV":        ("FNV",    "USD", "SMART", "gold"),
    "NST.AX":     ("NST",    "AUD", "ASX",   "gold"),
    "EVN.AX":     ("EVN",    "AUD", "ASX",   "gold"),
    "BHP.AX":     ("BHP",    "AUD", "ASX",   "iron_ore"),
    "RIO.AX":     ("RIO",    "AUD", "ASX",   "iron_ore"),
    "FMG.AX":     ("FMG",    "AUD", "ASX",   "iron_ore"),
    "HBM.TO":     ("HBM",    "CAD", "TSX",   "copper"),
    "ZAG.TO":     ("ZAG",    "CAD", "TSX",   "zinc"),
    "VALE":       ("VALE",   "USD", "SMART", "iron_ore"),
    "NIC.AX":     ("NIC",    "AUD", "ASX",   "nickel"),
    "PAAS":       ("PAAS",   "USD", "SMART", "silver"),
    "AG":         ("AG",     "USD", "SMART", "silver"),
    "GLEN.L":     ("GLEN",   "GBP", "LSE",   "copper"),
    "AAL.L":      ("AAL",    "GBP", "LSE",   "copper"),
    "S32.AX":     ("S32",    "AUD", "ASX",   "aluminium"),
    "ALB":        ("ALB",    "USD", "SMART", "lithium"),
    "SQM":        ("SQM",    "USD", "SMART", "lithium"),
    "PLS.AX":     ("PLS",    "AUD", "ASX",   "lithium"),
    "MIN.AX":     ("MIN",    "AUD", "ASX",   "lithium"),
    "ANG.JO":     ("ANG",    "ZAR", "JSE",   "gold"),
    "SBSW":       ("SBSW",   "USD", "SMART", "gold"),
}

_CSV_FIELDS = ["date", "symbol", "currency", "exchange", "weight", "sector", "note"]


def _validate(weights: pd.Series) -> None:
    """
    Enforce the five hard rules from §2 of MINE_OUTPUT_BRIEF.md.

    Parameters
    ----------
    weights : pd.Series
        Ticker-indexed weight Series to validate.

    Raises
    ------
    ValueError
        On any rule violation; the caller should treat this as fatal so no
        partial/invalid file ever reaches the tracker.
    """
    w_sum = float(weights.sum())
    if not (0.99 <= w_sum <= 1.01):
        raise ValueError(f"Weight sum {w_sum:.6f} outside [0.99, 1.01]")
    if weights.index.duplicated().any():
        dupes = list(weights.index[weights.index.duplicated(keep=False)].unique())
        raise ValueError(f"Duplicate tickers: {dupes}")
    bad = weights[(weights < 0) | (weights > 1)]
    if not bad.empty:
        raise ValueError(f"Weights outside [0, 1]: {bad.to_dict()}")


def _build_rows(weights: pd.Series, as_of_date: date) -> list[dict]:
    date_str = as_of_date.isoformat()
    rows: list[dict] = []
    unknown: list[str] = []
    for ticker, w in weights.items():
        meta = _UNIVERSE_META.get(str(ticker))
        if meta is None:
            unknown.append(str(ticker))
            continue
        ib_sym, currency, exchange, sector = meta
        rows.append({
            "date": date_str,
            "symbol": ib_sym,
            "currency": currency,
            "exchange": exchange,
            "weight": f"{float(w):.8f}",
            "sector": sector,
            "note": "",
        })
    if unknown:
        raise ValueError(
            f"Tickers missing from _UNIVERSE_META (add them): {unknown}"
        )
    return rows


def _atomic_write(path: Path, tmp_path: Path, header_lines: list[str], rows: list[dict]) -> None:
    try:
        with tmp_path.open("w", newline="", encoding="utf-8") as fh:
            for line in header_lines:
                fh.write(line + "\n")
            writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def write_daily_target(
    weights: pd.Series,
    output_dir: Path,
    as_of_date: date | None = None,
    model_version: str = _MODEL_VERSION,
    health_flag: str = "OK",
    note: str = "",
) -> Path:
    """
    Write the daily target-weight file for the IB tracking platform.

    Parameters
    ----------
    weights : pd.Series
        Ticker → target weight. Must sum to 1.0 ± 0.01.
    output_dir : Path
        Root MINE_OUTPUT_DIR; the file is written to
        ``output_dir / 'targets' / 'target_YYYYMMDD.csv'``.
    as_of_date : datetime.date, optional
        As-of date for the weights. Defaults to today.
    model_version : str
        Semver or git SHA embedded in the header comment block.
    health_flag : str
        ``OK`` | ``WARN`` | ``STALE`` — mine's self-assessment of whether
        today's weights are trustworthy. The tracker can refuse to trade on
        ``STALE``.
    note : str
        Optional free-text appended as a header comment.

    Returns
    -------
    Path
        Absolute path of the committed file.

    Raises
    ------
    ValueError
        If any of the five hard rules from §2 of MINE_OUTPUT_BRIEF.md fail,
        so a bad model run never produces a tradeable file.

    Notes
    -----
    Write strategy: ``target_YYYYMMDD.csv.tmp`` is written first, then
    ``os.replace`` atomically promotes it. The tracker therefore never reads
    a half-written file.
    """
    if as_of_date is None:
        as_of_date = date.today()

    _validate(weights)
    rows = _build_rows(weights, as_of_date)

    target_dir = output_dir / "targets"
    target_dir.mkdir(parents=True, exist_ok=True)

    fname = f"target_{as_of_date.strftime('%Y%m%d')}.csv"
    final_path = target_dir / fname
    tmp_path = target_dir / (fname + ".tmp")

    w_sum = float(weights.sum())
    header_lines = [
        f"# as_of_date: {as_of_date.isoformat()}",
        f"# base_currency: {_BASE_CURRENCY}",
        f"# universe_id: {_UNIVERSE_ID}",
        f"# model_version: {model_version}",
        f"# health_flag: {health_flag}",
        f"# row_count: {len(rows)}",
        f"# weight_sum: {w_sum:.6f}",
    ]
    if note:
        header_lines.append(f"# note: {note}")

    _atomic_write(final_path, tmp_path, header_lines, rows)
    return final_path


def write_benchmark(
    weights: pd.Series,
    output_dir: Path,
    as_of_date: date | None = None,
    model_version: str = _MODEL_VERSION,
) -> Path:
    """
    Write the benchmark (ETF shadow blend) weight file.

    Parameters
    ----------
    weights : pd.Series
        Ticker → benchmark weight. Normalised to 1.0 before writing.
    output_dir : Path
        Root MINE_OUTPUT_DIR; writes to
        ``output_dir / 'benchmark' / 'benchmark_YYYYMMDD.csv'``.
    as_of_date : datetime.date, optional
        Defaults to today.
    model_version : str
        Semver or git SHA.

    Returns
    -------
    Path
        Absolute path of the committed file.
    """
    if as_of_date is None:
        as_of_date = date.today()

    w_sum = float(weights.sum())
    if w_sum > 0:
        weights = weights / w_sum

    _validate(weights)
    rows = _build_rows(weights, as_of_date)

    bm_dir = output_dir / "benchmark"
    bm_dir.mkdir(parents=True, exist_ok=True)

    fname = f"benchmark_{as_of_date.strftime('%Y%m%d')}.csv"
    final_path = bm_dir / fname
    tmp_path = bm_dir / (fname + ".tmp")

    header_lines = [
        f"# as_of_date: {as_of_date.isoformat()}",
        f"# base_currency: {_BASE_CURRENCY}",
        f"# universe_id: {_UNIVERSE_ID}",
        f"# model_version: {model_version}",
        f"# row_count: {len(rows)}",
        f"# weight_sum: {float(weights.sum()):.6f}",
    ]

    _atomic_write(final_path, tmp_path, header_lines, rows)
    return final_path


def append_model_diag(
    output_dir: Path,
    as_of_date: date,
    model_version: str,
    n_names: int,
    weights_curr: pd.Series,
    weights_prev: pd.Series | None = None,
    health_flag: str = "OK",
    note: str = "",
) -> Path:
    """
    Append one diagnostics row to the running ``diag/model_diag.csv`` log.

    Parameters
    ----------
    output_dir : Path
        Root MINE_OUTPUT_DIR; appends to ``output_dir / 'diag' / 'model_diag.csv'``.
    as_of_date : datetime.date
    model_version : str
    n_names : int
        Number of names with non-zero weight in this run.
    weights_curr : pd.Series
        Current run's weight vector.
    weights_prev : pd.Series, optional
        Prior run's weights for one-way turnover computation. ``None`` → NaN.
    health_flag : str
        ``OK`` | ``WARN`` | ``STALE``.
    note : str
        Optional free text.

    Returns
    -------
    Path
        Path to the diag file.

    Notes
    -----
    One-way turnover: ``½ · Σ_i |w_i(t) − w_i(t−1)|``
    """
    diag_dir = output_dir / "diag"
    diag_dir.mkdir(parents=True, exist_ok=True)
    diag_path = diag_dir / "model_diag.csv"

    if weights_prev is not None:
        all_tix = weights_curr.index.union(weights_prev.index)
        delta = (
            weights_curr.reindex(all_tix, fill_value=0.0)
            - weights_prev.reindex(all_tix, fill_value=0.0)
        )
        turnover_str = f"{float(0.5 * delta.abs().sum()):.6f}"
    else:
        turnover_str = ""

    max_w = float(weights_curr.max()) if not weights_curr.empty else float("nan")

    fieldnames = [
        "as_of_date", "model_version", "n_names",
        "turnover_l1", "max_weight", "health_flag", "note",
    ]
    row = {
        "as_of_date": as_of_date.isoformat(),
        "model_version": model_version,
        "n_names": n_names,
        "turnover_l1": turnover_str,
        "max_weight": f"{max_w:.6f}",
        "health_flag": health_flag,
        "note": note,
    }

    write_header = not diag_path.exists()
    with diag_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    return diag_path


def write_ib_outputs(
    weights: pd.Series,
    output_dir: Path,
    as_of_date: date | None = None,
    benchmark_weights: pd.Series | None = None,
    weights_prev: pd.Series | None = None,
    health_flag: str = "OK",
    model_version: str = _MODEL_VERSION,
    note: str = "",
) -> dict[str, Path]:
    """
    Write all IB tracking-platform output files for one model run.

    Parameters
    ----------
    weights : pd.Series
        Final target weights (ticker → float), must sum to 1.0 ± 0.01.
    output_dir : Path
        Root MINE_OUTPUT_DIR.
    as_of_date : datetime.date, optional
        Defaults to today.
    benchmark_weights : pd.Series, optional
        ETF shadow benchmark weights. Written only when provided; normalised
        to 1.0 before the hard-rule check.
    weights_prev : pd.Series, optional
        Prior run's weights used for one-way turnover in model_diag.
    health_flag : str
        ``OK`` | ``WARN`` | ``STALE``.
    model_version : str
        Semver or git SHA.
    note : str
        Embedded in the target header comment block and the diag row.

    Returns
    -------
    dict of {str: Path}
        Keys: ``'target'``, ``'diag'``, and optionally ``'benchmark'``.
    """
    if as_of_date is None:
        as_of_date = date.today()

    out: dict[str, Path] = {}

    out["target"] = write_daily_target(
        weights,
        output_dir,
        as_of_date=as_of_date,
        model_version=model_version,
        health_flag=health_flag,
        note=note,
    )

    if benchmark_weights is not None:
        out["benchmark"] = write_benchmark(
            benchmark_weights,
            output_dir,
            as_of_date=as_of_date,
            model_version=model_version,
        )

    out["diag"] = append_model_diag(
        output_dir,
        as_of_date=as_of_date,
        model_version=model_version,
        n_names=int((weights > 0).sum()),
        weights_curr=weights,
        weights_prev=weights_prev,
        health_flag=health_flag,
        note=note,
    )

    return out
