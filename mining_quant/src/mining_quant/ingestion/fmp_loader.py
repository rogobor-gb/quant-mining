"""
Financial Modeling Prep (FMP) ingestor — free-tier compatible.

Covers the fundamental data that yfinance does not serve reliably for
non-US listings (ASX, TSX, LSE, JSE): income statement, balance sheet,
cash flow, key metrics, ratios, enterprise values, analyst estimates,
and ETF holdings.

Free-tier constraints
---------------------
* 250 calls/day.
* Rate-limit with ``_SLEEP_BETWEEN_CALLS`` (default 0.3 s) for safety.
* Monthly pull peak: ~150 calls (30 symbols × 5 endpoints).

Raw JSON payloads are persisted to ``data/raw/fmp/{endpoint}/{symbol}_{YYYYMMDD}.json``
for audit reproducibility — all downstream transformations are
deterministic from the raw store.

Spec reference: mining_quantamental_system.md §9.2 and Appendix A.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal
from urllib.parse import urlencode

import pandas as pd
import requests

from mining_quant.utils.audit_log import AuditLog
from mining_quant.utils.parquet_store import ParquetStore
from mining_quant.utils.validators import validate_columns_present

from .base import BaseIngestor


_BASE_URL = "https://financialmodelingprep.com/api/v3"
_SLEEP_BETWEEN_CALLS = 0.3           # seconds
_TIMEOUT_S = 15
_MAX_RETRIES = 3
_RETRY_BACKOFF_S = 2.0

Period = Literal["quarter", "annual"]

# Endpoints we use; values are the URL path templates.
_ENDPOINTS: dict[str, str] = {
    "historical_price":     "/historical-price-full/{symbol}",
    "income_statement":     "/income-statement/{symbol}",
    "balance_sheet":        "/balance-sheet-statement/{symbol}",
    "cash_flow":            "/cash-flow-statement/{symbol}",
    "key_metrics":          "/key-metrics/{symbol}",
    "ratios":               "/ratios/{symbol}",
    "enterprise_values":    "/enterprise-values/{symbol}",
    "analyst_estimates":    "/analyst-estimates/{symbol}",
    "earning_calendar":     "/earning_calendar",
    "etf_holder":           "/etf-holder/{etf}",
    "quote":                "/quote/{symbol}",
}

_PARQUET_KEY = "fmp_fundamentals"


class FMPLoader(BaseIngestor):
    """Fetch fundamentals and related data from Financial Modeling Prep.

    Parameters
    ----------
    store : ParquetStore
    audit_log : AuditLog
    api_key : str
        FMP API key. Obtain at https://site.financialmodelingprep.com/developer.
    raw_dir : Path
        Directory where raw JSON responses are archived.
    sleep_between_calls : float
        Seconds to sleep between API calls (default 0.3).
    daily_call_budget : int
        Soft cap on calls per invocation; raises ``RuntimeError`` if exceeded.

    Notes
    -----
    FMP quarterly statements report the fiscal period end via the ``date``
    field and the actual filing date via ``acceptedDate``. The loader
    preserves both and uses ``acceptedDate`` as ``publication_date`` for
    point-in-time discipline (spec §9.3).
    """

    def __init__(
        self,
        store: ParquetStore,
        audit_log: AuditLog,
        api_key: str,
        raw_dir: Path,
        sleep_between_calls: float = _SLEEP_BETWEEN_CALLS,
        daily_call_budget: int = 250,
    ) -> None:
        super().__init__(store, audit_log)
        if not api_key:
            raise ValueError("FMP api_key is required.")
        self._api_key = api_key
        self._raw_dir = Path(raw_dir)
        self._sleep = sleep_between_calls
        self._budget = daily_call_budget
        self._calls_made = 0

    # ================================================================== public

    def fetch(
        self,
        tickers: Iterable[str] | None = None,
        endpoints: Iterable[str] | None = None,
        period: Period = "quarter",
        limit: int = 20,
        **kwargs: object,
    ) -> pd.DataFrame:
        """Pull one or more fundamental endpoints for a list of tickers.

        Parameters
        ----------
        tickers : iterable of str
            Universe symbols to fetch.
        endpoints : iterable of str
            Subset of ``_ENDPOINTS`` keys. Default: IS, BS, CF, key_metrics, ratios.
        period : {"quarter", "annual"}
        limit : int
            Max number of periods to request per call.

        Returns
        -------
        pd.DataFrame
            Long-format fundamentals with columns:
            ``ticker, endpoint, report_date, publication_date, field, value``.

        Notes
        -----
        Each (ticker, endpoint) response is archived to
        ``raw_dir/fmp/{endpoint}/{ticker}_{YYYYMMDD}.json`` before parsing.
        """
        if tickers is None:
            raise ValueError("tickers is required.")
        if endpoints is None:
            endpoints = [
                "income_statement",
                "balance_sheet",
                "cash_flow",
                "key_metrics",
                "ratios",
            ]

        frames: list[pd.DataFrame] = []
        for ticker in tickers:
            for ep in endpoints:
                payload = self._get_endpoint(
                    endpoint=ep, symbol=ticker, period=period, limit=limit,
                )
                if payload is None:
                    continue
                frame = self._payload_to_long(payload, ticker=ticker, endpoint=ep)
                if frame is not None and not frame.empty:
                    frames.append(frame)

        if not frames:
            return pd.DataFrame(
                columns=["ticker", "endpoint", "report_date",
                         "publication_date", "field", "value"]
            )
        return pd.concat(frames, ignore_index=True)

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate FMP long-format DataFrame.

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        pd.DataFrame
            Sorted by ``(ticker, endpoint, report_date)`` with dates coerced.
        """
        if df.empty:
            return df
        validate_columns_present(
            df,
            ["ticker", "endpoint", "report_date",
             "publication_date", "field", "value"],
            label="FMPLoader",
        )
        df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")
        df["publication_date"] = pd.to_datetime(
            df["publication_date"], errors="coerce"
        )
        df = df.dropna(subset=["report_date"])
        df = df.sort_values(["ticker", "endpoint", "report_date", "field"])
        return df

    def _persist(self, df: pd.DataFrame) -> Path:
        return self._store.write(df, key=_PARQUET_KEY)

    # ============================================================ endpoint API

    def fetch_etf_holders(
        self, etfs: Iterable[str]
    ) -> pd.DataFrame:
        """Pull constituent holdings for one or more ETFs.

        Parameters
        ----------
        etfs : iterable of str
            ETF tickers (e.g. ``["PICK", "XME"]``).

        Returns
        -------
        pd.DataFrame
            Columns: ``etf, date, ticker, weight``.

        Notes
        -----
        FMP does not return a snapshot date, so ``date`` is set to the
        UTC date of the pull. Use the ETF-holdings loader
        (``ETFHoldingsLoader``) as the canonical source and only fall
        back here when issuer CSVs are unavailable.
        """
        rows: list[dict[str, Any]] = []
        today = datetime.now(timezone.utc).date().isoformat()
        for etf in etfs:
            payload = self._get_endpoint(endpoint="etf_holder", etf=etf)
            if not payload:
                continue
            for row in payload:
                rows.append({
                    "etf": etf,
                    "date": today,
                    "ticker": str(row.get("asset", "")).strip(),
                    "weight": float(row.get("weightPercentage") or 0.0) / 100.0,
                })
        return pd.DataFrame(rows)

    def fetch_analyst_estimates(
        self, tickers: Iterable[str], period: Period = "quarter"
    ) -> pd.DataFrame:
        """Pull consensus EPS and revenue estimates per ticker.

        Parameters
        ----------
        tickers : iterable of str
        period : {"quarter", "annual"}

        Returns
        -------
        pd.DataFrame
            Columns include: ``ticker, date, estimated_eps_avg,
            estimated_revenue_avg, number_analysts_eps``.
        """
        rows: list[dict[str, Any]] = []
        for ticker in tickers:
            payload = self._get_endpoint(
                endpoint="analyst_estimates", symbol=ticker, period=period,
            )
            if not payload:
                continue
            for row in payload:
                rows.append({
                    "ticker": ticker,
                    "date": row.get("date"),
                    "estimated_eps_avg": row.get("estimatedEpsAvg"),
                    "estimated_revenue_avg": row.get("estimatedRevenueAvg"),
                    "number_analysts_eps": row.get("numberAnalystEstimatedEps"),
                })
        df = pd.DataFrame(rows)
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.dropna(subset=["date"])
        return df

    def fetch_historical_prices(
        self,
        tickers: Iterable[str],
        start_date: str = "2015-01-01",
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """Backup historical price puller (use yfinance as primary).

        Parameters
        ----------
        tickers : iterable of str
        start_date : str
        end_date : str or None

        Returns
        -------
        pd.DataFrame
            Long format: ``ticker, date, open, high, low, close,
            adj_close, volume``.
        """
        frames: list[pd.DataFrame] = []
        for ticker in tickers:
            payload = self._get_endpoint(
                endpoint="historical_price",
                symbol=ticker,
                **{"from": start_date, "to": end_date or ""},
            )
            if not payload or "historical" not in payload:
                continue
            sub = pd.DataFrame(payload["historical"])
            sub["ticker"] = ticker
            frames.append(sub)
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        rename = {"adjClose": "adj_close"}
        df = df.rename(columns=rename)
        keep = [c for c in ["ticker", "date", "open", "high", "low", "close",
                             "adj_close", "volume"] if c in df.columns]
        return df[keep].sort_values(["ticker", "date"])

    # ============================================================ private API

    def _get_endpoint(
        self, endpoint: str, **path_and_query: object
    ) -> Any:
        """Low-level request helper with retries, budget check, and archiving.

        Parameters
        ----------
        endpoint : str
            Key into ``_ENDPOINTS``.
        **path_and_query
            ``symbol`` / ``etf`` are URL-template parameters; all others
            become query parameters.

        Returns
        -------
        Any
            Parsed JSON. ``None`` on permanent failure.
        """
        if endpoint not in _ENDPOINTS:
            raise ValueError(f"Unknown FMP endpoint: {endpoint}")
        if self._calls_made >= self._budget:
            raise RuntimeError(
                f"FMP daily call budget exceeded ({self._budget}). "
                "Split this job across multiple days or raise the budget."
            )

        path_template = _ENDPOINTS[endpoint]
        path_params = {k: path_and_query.pop(k)
                       for k in ("symbol", "etf")
                       if k in path_and_query}
        query_params = {
            k: v for k, v in path_and_query.items() if v not in (None, "")
        }
        path = path_template.format(**path_params)
        query_params["apikey"] = self._api_key
        url = f"{_BASE_URL}{path}?{urlencode(query_params)}"

        symbol_for_archive = str(
            path_params.get("symbol") or path_params.get("etf") or "batch"
        )
        payload = self._get_with_retry(url)
        self._archive_raw(endpoint, symbol_for_archive, payload)
        self._calls_made += 1
        time.sleep(self._sleep)
        return payload

    def _get_with_retry(self, url: str) -> Any:
        """HTTP GET with exponential backoff; returns parsed JSON or None.

        Notes
        -----
        ``401``/``403`` short-circuit (plan-level block — no point retrying).
        Each plan-blocked endpoint is warned about only once per process.
        """
        import warnings

        url_path = url.split("apikey=")[0]
        last_exc: Exception | None = None
        for attempt in range(_MAX_RETRIES):
            try:
                resp = requests.get(url, timeout=_TIMEOUT_S)
                if resp.status_code in (401, 403):
                    endpoint_key = url_path.rstrip("?&")
                    if not hasattr(self, "_blocked_endpoints"):
                        self._blocked_endpoints: set[str] = set()
                    base = endpoint_key.split("/api/v3/")[-1].split("/")[0]
                    if base not in self._blocked_endpoints:
                        self._blocked_endpoints.add(base)
                        warnings.warn(
                            f"FMP endpoint '/api/v3/{base}/' returned "
                            f"{resp.status_code} (likely paid-tier only on "
                            "your plan). Skipping all calls to this endpoint.",
                            UserWarning,
                            stacklevel=3,
                        )
                    return None
                if resp.status_code == 429:
                    time.sleep(_RETRY_BACKOFF_S * (attempt + 1))
                    continue
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                last_exc = exc
                time.sleep(_RETRY_BACKOFF_S * (attempt + 1))
        warnings.warn(
            f"FMP request failed after {_MAX_RETRIES} attempts: {last_exc}. "
            f"URL (key redacted): {url_path}",
            UserWarning,
            stacklevel=3,
        )
        return None

    def _archive_raw(
        self, endpoint: str, symbol: str, payload: Any
    ) -> None:
        """Persist the raw JSON response for audit reproducibility."""
        if payload is None:
            return
        out_dir = self._raw_dir / "fmp" / endpoint
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
        out_path = out_dir / f"{symbol}_{stamp}.json"
        try:
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, sort_keys=True, default=str)
        except Exception as exc:
            import warnings
            warnings.warn(
                f"Could not archive FMP response to {out_path}: {exc}",
                UserWarning, stacklevel=3,
            )

    @staticmethod
    def _payload_to_long(
        payload: Any, ticker: str, endpoint: str
    ) -> pd.DataFrame | None:
        """Convert an FMP statement payload to long format.

        Parameters
        ----------
        payload : list of dict
            FMP returns a list of periods, each a flat dict of fields.
        ticker : str
        endpoint : str

        Returns
        -------
        pd.DataFrame or None
            ``ticker, endpoint, report_date, publication_date, field, value``.
        """
        if not payload or not isinstance(payload, list):
            return None
        rows: list[dict[str, Any]] = []
        for period_row in payload:
            if not isinstance(period_row, dict):
                continue
            report_date = period_row.get("date")
            publication_date = (
                period_row.get("acceptedDate")
                or period_row.get("fillingDate")
                or None
            )
            for field, value in period_row.items():
                if field in {"date", "acceptedDate", "fillingDate", "symbol",
                             "reportedCurrency", "cik", "link", "finalLink",
                             "calendarYear", "period"}:
                    continue
                if not isinstance(value, (int, float)) or value != value:  # NaN check
                    continue
                rows.append({
                    "ticker": ticker,
                    "endpoint": endpoint,
                    "report_date": report_date,
                    "publication_date": publication_date,
                    "field": field,
                    "value": float(value),
                })
        if not rows:
            return None
        return pd.DataFrame(rows)
