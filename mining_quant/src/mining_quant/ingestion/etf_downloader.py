"""
Automated ETF holdings downloader.

Downloads monthly holdings CSV / XLSX files from issuer websites and saves
them to ``data/raw/etf_holdings/`` in the format expected by
``ETFHoldingsLoader``.

ETFs covered
------------
PICK — iShares MSCI Global Metals & Mining Producers ETF (BlackRock)
XME  — SPDR S&P Metals & Mining ETF (State Street SSGA)
MNRS — Sprott Junior Gold Miners ETF (Sprott Asset Management)

Primary / fallback strategy per ETF
-------------------------------------
1. Direct HTTP download from issuer URL → saves as CSV/XLSX
2. FMP ``/etf-holder/{symbol}`` API → saves as normalised CSV
3. (manual drop) — ``ETFHoldingsLoader`` picks up any existing file
   under ``data/raw/etf_holdings/``

The downloader writes files named ``{ETF}_{YYYYMM}.csv`` so they integrate
with the existing ``ETFHoldingsLoader.parse_ishares_csv()`` /
``parse_vaneck_csv()`` methods.

Issuer URLs
-----------
These URLs can change when issuers redesign their websites. If a download
consistently fails with 403/404, check the issuer's fund page and update
the URL constant below, or switch to the FMP fallback.

    PICK: https://www.ishares.com/us/products/239605/
    XME : https://www.ssga.com/us/en/individual/etfs/funds/spdr-sp-metals-mining-etf-xme
    MNRS: https://www.sprott.com/investment-strategies/etfs-and-ecps/sjnk/

Dependencies
------------
``pip install openpyxl``  (required for XLSX parsing when SSGA returns Excel)

Spec reference: §6.3, §8.3, §9.1.
"""

from __future__ import annotations

import io
import time
import warnings
from datetime import date
from pathlib import Path
from typing import Final

import pandas as pd
import requests

_REQUEST_TIMEOUT_S: Final[int] = 30
_SLEEP_S: Final[float] = 2.0

_HEADERS: Final[dict[str, str]] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# Direct download URLs — update if issuers change their endpoints.
_ISSUER_URLS: Final[dict[str, str]] = {
    "PICK": (
        "https://www.ishares.com/us/products/239605/"
        "ishares-msci-global-metals-mining-producers-etf/"
        "1467271812596.ajax?fileType=csv&fileName=PICK_holdings&dataType=fund"
    ),
    "XME": (
        "https://www.ssga.com/library-content/products/fund-data/etfs/us/"
        "holdings-daily-us-en-xme.xlsx"
    ),
    "MNRS": (
        "https://www.sprott.com/globalassets/etfs/sjnk/holdings/sjnk-holdings.csv"
    ),
}

_FMP_ETF_HOLDER_URL: Final[str] = (
    "https://financialmodelingprep.com/api/v3/etf-holder/{symbol}?apikey={key}"
)


class ETFDownloader:
    """Download ETF holdings and persist as raw CSV files.

    Parameters
    ----------
    raw_dir : Path
        Project raw-data root.  Downloads are saved to ``raw_dir/etf_holdings/``.
    fmp_api_key : str
        FMP API key used for the fallback endpoint.
    etfs : list of str or None
        ETF symbols to download. Defaults to ["PICK", "XME", "MNRS"].
    """

    def __init__(
        self,
        raw_dir: Path,
        fmp_api_key: str = "",
        etfs: list[str] | None = None,
    ) -> None:
        self._raw_dir    = Path(raw_dir)
        self._fmp_key    = fmp_api_key
        self._etfs       = etfs or list(_ISSUER_URLS.keys())
        self._out_dir    = self._raw_dir / "etf_holdings"
        self._out_dir.mkdir(parents=True, exist_ok=True)

    # ================================================================= public

    def run(self) -> dict[str, Path | None]:
        """Download all configured ETFs and return a mapping of ETF → saved path.

        Returns
        -------
        dict[str, Path or None]
            ETF symbol → path of saved file, or None if all methods failed.
        """
        results: dict[str, Path | None] = {}
        for symbol in self._etfs:
            path = self._download_one(symbol)
            results[symbol] = path
            time.sleep(_SLEEP_S)
        return results

    # ================================================================ private

    def _download_one(self, symbol: str) -> Path | None:
        """Try issuer URL first, fall back to FMP.

        Parameters
        ----------
        symbol : str

        Returns
        -------
        Path or None
        """
        # Tier 1: direct issuer download
        url = _ISSUER_URLS.get(symbol)
        if url:
            path = self._try_issuer_download(symbol, url)
            if path is not None:
                return path

        # Tier 2: FMP /etf-holder/
        if self._fmp_key:
            path = self._try_fmp_download(symbol)
            if path is not None:
                return path

        warnings.warn(
            f"ETFDownloader: all download methods failed for {symbol}.",
            UserWarning, stacklevel=2,
        )
        return None

    def _try_issuer_download(self, symbol: str, url: str) -> Path | None:
        """Attempt a direct HTTP download.

        Parameters
        ----------
        symbol : str
        url : str

        Returns
        -------
        Path or None
        """
        try:
            resp = requests.get(url, headers=_HEADERS, timeout=_REQUEST_TIMEOUT_S)
            resp.raise_for_status()
        except Exception as exc:
            warnings.warn(
                f"ETFDownloader: issuer download failed for {symbol}: {exc}",
                UserWarning, stacklevel=3,
            )
            return None

        content_type = resp.headers.get("Content-Type", "")
        yyyymm = date.today().strftime("%Y%m")

        if "spreadsheetml" in content_type or url.endswith(".xlsx"):
            return self._save_xlsx_as_csv(symbol, resp.content, yyyymm)
        else:
            out_path = self._out_dir / f"{symbol}_{yyyymm}.csv"
            out_path.write_bytes(resp.content)
            return out_path

    def _save_xlsx_as_csv(
        self, symbol: str, content: bytes, yyyymm: str
    ) -> Path | None:
        """Parse XLSX bytes and save as CSV.

        Parameters
        ----------
        symbol : str
        content : bytes
        yyyymm : str

        Returns
        -------
        Path or None
        """
        try:
            df = pd.read_excel(io.BytesIO(content), engine="openpyxl")
        except ImportError:
            warnings.warn(
                "openpyxl not installed — cannot parse XLSX. "
                "Install with: pip install openpyxl",
                UserWarning, stacklevel=3,
            )
            return None
        except Exception as exc:
            warnings.warn(
                f"ETFDownloader: XLSX parse failed for {symbol}: {exc}",
                UserWarning, stacklevel=3,
            )
            return None

        out_path = self._out_dir / f"{symbol}_{yyyymm}.csv"
        df.to_csv(out_path, index=False)
        return out_path

    def _try_fmp_download(self, symbol: str) -> Path | None:
        """Use FMP /etf-holder/ as a fallback source.

        Parameters
        ----------
        symbol : str

        Returns
        -------
        Path or None
        """
        url = _FMP_ETF_HOLDER_URL.format(symbol=symbol, key=self._fmp_key)
        try:
            resp = requests.get(url, timeout=_REQUEST_TIMEOUT_S)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            warnings.warn(
                f"ETFDownloader: FMP fallback failed for {symbol}: {exc}",
                UserWarning, stacklevel=3,
            )
            return None

        if not data or not isinstance(data, list):
            return None

        df = pd.DataFrame(data)
        if df.empty:
            return None

        # Normalise to iShares-style columns for ETFHoldingsLoader compatibility.
        rename_map: dict[str, str] = {}
        for col in df.columns:
            cl = col.lower()
            if cl in ("asset", "name", "companyname"):
                rename_map[col] = "Name"
            elif cl in ("ticker", "symbol"):
                rename_map[col] = "Ticker"
            elif cl in ("weightpercentage", "weight", "weightspercentage"):
                rename_map[col] = "Weight (%)"
        df = df.rename(columns=rename_map)

        yyyymm = date.today().strftime("%Y%m")
        out_path = self._out_dir / f"{symbol}_{yyyymm}.csv"
        df.to_csv(out_path, index=False)
        return out_path
