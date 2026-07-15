"""
Annual report PDF downloader for Phase 2 LLM extraction pipeline.

Reads ``config/ir_urls.yaml`` for each company's IR page and annual report
PDF URL, then downloads and caches PDFs to ``data/raw/annual_reports/``.

Strategy
--------
1. If a direct ``annual_report_pdf`` URL is configured, download it.
2. If only ``ir_url`` is available, attempt lightweight HTML scraping to find
   a PDF link on the IR page matching patterns: "annual report", "10-K",
   "AIF", "Form 20-F", with the target year in the URL or nearby text.
3. For US companies with a ``sec_cik``, fall back to SEC EDGAR full-text
   search for the most recent 10-K / 20-F / 40-F filing.
4. If all automated methods fail, a ``MISSING`` entry is written to the
   summary report so the user knows which PDFs need manual downloading.

Output
------
``data/raw/annual_reports/{ticker}_{year}.pdf``

Dependencies
------------
``pip install beautifulsoup4 lxml``  (optional; for IR page scraping)

Spec reference: Phase 2, ``docs/strategy_manual.md`` §11.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Final

import requests
import yaml

_REQUEST_TIMEOUT_S: Final[int] = 30
_SLEEP_S: Final[float] = 2.0

_HEADERS: Final[dict[str, str]] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    ),
    "Accept": "application/pdf,text/html,*/*;q=0.8",
}

_PDF_KEYWORDS: Final[list[str]] = [
    "annual-report", "annual_report", "annualreport",
    "10-k", "10k", "20-f", "20f", "40-f", "40f",
    "aif", "annual information form",
]

_EDGAR_FORM_TYPES: Final[list[str]] = ["10-K", "20-F", "40-F"]
_EDGAR_SEARCH_URL: Final[str] = (
    "https://efts.sec.gov/LATEST/search-index?q=%22{cik}%22"
    "&dateRange=custom&startdt={year}-01-01&enddt={year}-12-31"
    "&forms={forms}"
)
_EDGAR_SUBMISSIONS_URL: Final[str] = (
    "https://data.sec.gov/submissions/CIK{cik_padded}.json"
)


class PDFDownloader:
    """Download annual report PDFs for all universe companies.

    Parameters
    ----------
    project_root : Path
        Root of the mining_quant project (contains ``config/`` and ``data/``).
    ir_config_path : Path or None
        Override path to ``ir_urls.yaml``.
    out_dir : Path or None
        Override output directory. Defaults to
        ``project_root/data/raw/annual_reports/``.
    """

    def __init__(
        self,
        project_root: Path,
        ir_config_path: Path | None = None,
        out_dir: Path | None = None,
    ) -> None:
        self._root        = Path(project_root)
        self._config_path = ir_config_path or (self._root / "config" / "ir_urls.yaml")
        self._out_dir     = out_dir or (self._root / "data" / "raw" / "annual_reports")
        self._out_dir.mkdir(parents=True, exist_ok=True)

    # ================================================================= public

    def run(
        self,
        year: int,
        tickers: list[str] | None = None,
        skip_existing: bool = True,
    ) -> dict[str, Path | None]:
        """Download annual reports for the given fiscal year.

        Parameters
        ----------
        year : int
            Fiscal year to download (e.g. 2024 downloads the report published in
            early 2025 covering the 2024 fiscal year).
        tickers : list of str or None
            Restrict to these tickers. Defaults to all entries in ir_urls.yaml.
        skip_existing : bool
            If True, skip tickers where the output PDF already exists.

        Returns
        -------
        dict[str, Path or None]
            Ticker → path of saved PDF, or None if all methods failed.
        """
        entries = self._load_config()
        if tickers:
            entries = [e for e in entries if e.get("ticker") in tickers]

        results: dict[str, Path | None] = {}
        for entry in entries:
            ticker = entry.get("ticker", "UNKNOWN")
            out_path = self._out_dir / f"{ticker.replace('/', '_')}_{year}.pdf"

            if skip_existing and out_path.exists():
                print(f"[pdf_downloader] {ticker}: already downloaded, skipping.")
                results[ticker] = out_path
                continue

            path = self._download_one(entry, year, out_path)
            results[ticker] = path
            time.sleep(_SLEEP_S)

        self._print_summary(year, results)
        return results

    # ================================================================ private

    def _load_config(self) -> list[dict]:
        with open(self._config_path, encoding="utf-8") as f:
            doc = yaml.safe_load(f)
        return doc.get("ir_entries", [])

    def _download_one(
        self, entry: dict, year: int, out_path: Path
    ) -> Path | None:
        """Attempt all download methods for one company."""
        ticker = entry.get("ticker", "?")

        # Tier 1: direct PDF URL from config
        pdf_url = entry.get("annual_report_pdf", "").strip()
        if pdf_url:
            pdf_url = pdf_url.replace("{year}", str(year))
            path = self._try_direct_download(ticker, pdf_url, out_path)
            if path:
                return path

        # Tier 2: scrape the IR page for a PDF link
        ir_url = entry.get("ir_url", "").strip()
        if ir_url:
            path = self._try_ir_page_scrape(ticker, ir_url, year, out_path)
            if path:
                return path

        # Tier 3: SEC EDGAR (US filers only)
        sec_cik = entry.get("sec_cik", "").strip()
        if sec_cik:
            path = self._try_sec_edgar(ticker, sec_cik, year, out_path)
            if path:
                return path

        warnings.warn(
            f"PDFDownloader: all methods failed for {ticker} ({year}). "
            "Download manually and place at: "
            f"{out_path}",
            UserWarning, stacklevel=3,
        )
        return None

    def _try_direct_download(
        self, ticker: str, url: str, out_path: Path
    ) -> Path | None:
        try:
            resp = requests.get(url, headers=_HEADERS, timeout=_REQUEST_TIMEOUT_S,
                                allow_redirects=True)
            resp.raise_for_status()
            ct = resp.headers.get("Content-Type", "")
            if "pdf" not in ct and not url.lower().endswith(".pdf"):
                return None
            out_path.write_bytes(resp.content)
            print(f"[pdf_downloader] {ticker}: downloaded via direct URL.")
            return out_path
        except Exception as exc:
            warnings.warn(
                f"PDFDownloader: direct download failed for {ticker}: {exc}",
                UserWarning, stacklevel=4,
            )
            return None

    def _try_ir_page_scrape(
        self, ticker: str, ir_url: str, year: int, out_path: Path
    ) -> Path | None:
        """Scrape the IR page to find an annual report PDF link."""
        try:
            from bs4 import BeautifulSoup
        except ImportError:
            return None

        try:
            resp = requests.get(ir_url, headers=_HEADERS, timeout=_REQUEST_TIMEOUT_S)
            resp.raise_for_status()
        except Exception:
            return None

        try:
            soup = BeautifulSoup(resp.text, "lxml")
        except Exception:
            soup = BeautifulSoup(resp.text, "html.parser")

        # Find all links that look like annual report PDFs.
        for a in soup.find_all("a", href=True):
            href = a["href"].lower()
            text = a.get_text(strip=True).lower()
            # Must be a PDF and mention the year or report type.
            if ".pdf" not in href and ".pdf" not in text:
                continue
            year_match = str(year) in href or str(year) in text
            keyword_match = any(kw in href or kw in text for kw in _PDF_KEYWORDS)
            if year_match and keyword_match:
                full_url = a["href"] if a["href"].startswith("http") else \
                    f"{ir_url.rstrip('/')}/{a['href'].lstrip('/')}"
                path = self._try_direct_download(ticker, full_url, out_path)
                if path:
                    return path

        return None

    def _try_sec_edgar(
        self, ticker: str, cik: str, year: int, out_path: Path
    ) -> Path | None:
        """Look up the filing via SEC EDGAR submissions API and download the primary doc."""
        cik_padded = cik.lstrip("0").zfill(10)
        url = _EDGAR_SUBMISSIONS_URL.format(cik_padded=cik_padded)
        try:
            resp = requests.get(url, headers={**_HEADERS, "Host": "data.sec.gov"},
                                timeout=_REQUEST_TIMEOUT_S)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            warnings.warn(
                f"PDFDownloader: EDGAR lookup failed for {ticker}: {exc}",
                UserWarning, stacklevel=4,
            )
            return None

        filings = data.get("filings", {}).get("recent", {})
        forms    = filings.get("form", [])
        dates    = filings.get("filingDate", [])
        acc_nums = filings.get("accessionNumber", [])
        docs     = filings.get("primaryDocument", [])

        # Find the most recent annual filing for the target year.
        for form, date_str, acc_num, doc in zip(forms, dates, acc_nums, docs):
            if form not in _EDGAR_FORM_TYPES:
                continue
            if not date_str.startswith(str(year + 1)) and \
               not date_str.startswith(str(year)):
                continue
            # Build the EDGAR viewer URL.
            acc_clean = acc_num.replace("-", "")
            base = f"https://www.sec.gov/Archives/edgar/data/{cik.lstrip('0')}/{acc_clean}/{doc}"
            path = self._try_direct_download(ticker, base, out_path)
            if path:
                print(f"[pdf_downloader] {ticker}: downloaded via SEC EDGAR.")
                return path

        return None

    @staticmethod
    def _print_summary(year: int, results: dict[str, Path | None]) -> None:
        ok      = [t for t, p in results.items() if p is not None]
        missing = [t for t, p in results.items() if p is None]
        print(f"\n[pdf_downloader] {year} download summary:")
        print(f"  Downloaded: {len(ok)} — {ok}")
        if missing:
            print(f"  MISSING ({len(missing)}): {missing}")
            print("  Place missing PDFs manually at:")
            for t in missing:
                print(f"    data/raw/annual_reports/{t.replace('/', '_')}_{year}.pdf")
