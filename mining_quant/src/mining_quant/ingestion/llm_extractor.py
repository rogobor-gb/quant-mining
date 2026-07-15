"""
LLM-powered AISC / reserves data extractor for Phase 2 pipeline.

Workflow per PDF
----------------
1. Open the PDF with PyMuPDF (``fitz``).
2. Search every page for extraction keywords (AISC, reserves, production).
3. Extract text from the relevant pages ± context window.
4. Send to Claude Opus 4.7 with a structured JSON extraction prompt.
5. Write the raw JSON response to ``data/staging/aisc_extraction/``.
6. Optionally generate a human-readable review sheet.

The prompt uses Anthropic prompt-caching on the system message (constant
across all company calls in a batch run) to reduce latency and cost.

Dependencies
------------
``pip install anthropic pymupdf``

Model choice
------------
Claude Opus 4.7 is used for extraction: annual reports contain complex
tables, footnotes, and non-standard conventions. Accuracy matters more
than speed or cost for this twice-yearly job.

Spec reference: Phase 2, ``docs/strategy_manual.md`` §11.
"""

from __future__ import annotations

import json
import re
import warnings
from datetime import date
from pathlib import Path
from typing import Any, Final

_EXTRACTION_KEYWORDS: Final[list[str]] = [
    "all-in sustaining cost", "aisc",
    "mineral reserves", "proven and probable", "p+p",
    "production guidance", "annual production",
    "asset retirement obligation", "aro", "reclamation",
    "by-product credit", "co-product",
]

_MAX_CHARS_PER_CALL: Final[int] = 80_000   # ~20k tokens, stays within context
_PAGE_CONTEXT_WINDOW: Final[int] = 3        # pages before/after keyword hit

_EXTRACTION_SCHEMA: Final[dict] = {
    "type": "object",
    "properties": {
        "ticker": {"type": "string"},
        "fiscal_year": {"type": "integer"},
        "report_date": {"type": "string", "description": "YYYY-MM-DD fiscal year end"},
        "publication_date": {"type": "string", "description": "YYYY-MM-DD filing date"},
        "aisc_reported": {
            "type": "number",
            "description": "AISC as disclosed, in the currency and unit stated"
        },
        "aisc_coproduct": {
            "type": ["number", "null"],
            "description": "Co-product normalised AISC, same units. Null if cannot be computed."
        },
        "aisc_currency": {"type": "string", "description": "e.g. USD, AUD, CAD"},
        "aisc_unit": {"type": "string", "description": "e.g. per oz, per lb, per tonne"},
        "by_product_convention": {
            "type": "boolean",
            "description": "True if reported AISC uses by-product netting"
        },
        "by_product_credit_per_unit": {
            "type": ["number", "null"],
            "description": "By-product credit per primary unit (same unit as AISC). Required when by_product_convention=true."
        },
        "production_volume": {
            "type": "number",
            "description": "Annual production in production_unit"
        },
        "production_unit": {"type": "string", "description": "oz, lb, MT, kt, etc."},
        "pp_reserves": {
            "type": ["number", "null"],
            "description": "Total P+P reserves in production_unit"
        },
        "reserve_life_yrs": {
            "type": ["number", "null"],
            "description": "Reported or implied reserve life in years"
        },
        "aro_pv": {
            "type": ["number", "null"],
            "description": "Present value of ARO / reclamation obligations in USD millions"
        },
        "streaming_obligations": {
            "type": ["string", "null"],
            "description": "Summary of streaming/royalty obligations if applicable"
        },
        "source_pages": {
            "type": "array",
            "items": {"type": "integer"},
            "description": "PDF page numbers where each key fact was found"
        },
        "confidence": {
            "type": "string",
            "enum": ["high", "medium", "low"],
            "description": "high=direct table extraction; medium=derived/estimated; low=inferred from context"
        },
        "notes": {
            "type": "string",
            "description": "Anything ambiguous, non-standard, or worth checking manually"
        },
    },
    "required": [
        "ticker", "fiscal_year", "aisc_reported", "aisc_currency",
        "aisc_unit", "by_product_convention", "production_volume",
        "production_unit", "confidence", "notes"
    ],
}

_SYSTEM_PROMPT: Final[str] = """You are a specialist mining equity analyst extracting structured data from annual reports.

Your task is to extract AISC (All-In Sustaining Cost), mineral reserves, production, and balance-sheet data and return it as a valid JSON object matching the schema provided.

Rules:
1. Extract data EXACTLY as reported — do not adjust for currency or units. Record the exact currency and unit.
2. If the company uses by-product netting (e.g. "AISC net of silver credits"), set by_product_convention=true and estimate the by-product credit per unit from the reconciliation table.
3. For co-product AISC: if the reconciliation table shows the by-product credit amount per unit, compute aisc_coproduct = aisc_reported + by_product_credit_per_unit.
4. For streaming/royalty companies (no operational AISC): set aisc_reported=null and populate streaming_obligations with a description of contractual obligations.
5. Record EVERY page number where you found each key data point in source_pages.
6. If a value is not found or ambiguous, use null and explain in notes.
7. Set confidence based on data quality: high = direct table extraction; medium = derived/calculated; low = inferred from context.

Return ONLY the JSON object. No explanation, no markdown code blocks."""


class LLMExtractor:
    """Extract mining fundamentals from annual report PDFs using Claude API.

    Parameters
    ----------
    api_key : str
        Anthropic API key.
    staging_dir : Path
        Directory where extracted JSON files are staged for review.
    model : str
        Anthropic model ID. Defaults to claude-opus-4-7 for best accuracy.
    """

    def __init__(
        self,
        api_key: str,
        staging_dir: Path,
        model: str = "claude-opus-4-7",
    ) -> None:
        self._api_key     = api_key
        self._staging_dir = Path(staging_dir)
        self._staging_dir.mkdir(parents=True, exist_ok=True)
        self._model       = model
        self._client: Any = None   # lazy initialise

    # ================================================================= public

    def extract(
        self,
        pdf_path: Path,
        ticker: str,
        year: int,
        company_notes: str = "",
    ) -> dict | None:
        """Extract structured data from one annual report PDF.

        Parameters
        ----------
        pdf_path : Path
            Path to the downloaded PDF.
        ticker : str
        year : int
            Fiscal year being extracted.
        company_notes : str
            Company-specific hints from ir_urls.yaml (``notes`` field).

        Returns
        -------
        dict or None
            Extracted data dict, or None on failure.
        """
        if not pdf_path.exists():
            warnings.warn(
                f"LLMExtractor: PDF not found for {ticker}: {pdf_path}",
                UserWarning, stacklevel=2,
            )
            return None

        try:
            text_by_page = self._extract_pdf_text(pdf_path)
        except Exception as exc:
            warnings.warn(
                f"LLMExtractor: PDF text extraction failed for {ticker}: {exc}",
                UserWarning, stacklevel=2,
            )
            return None

        relevant_text = self._find_relevant_pages(text_by_page)
        if not relevant_text.strip():
            warnings.warn(
                f"LLMExtractor: no relevant pages found in {ticker} PDF.",
                UserWarning, stacklevel=2,
            )
            return None

        result = self._call_claude(ticker, year, relevant_text, company_notes)
        if result:
            self._save_staging(ticker, year, result, pdf_path)

        return result

    # ================================================================ private

    def _extract_pdf_text(self, pdf_path: Path) -> dict[int, str]:
        """Extract text from each page using PyMuPDF.

        Returns
        -------
        dict[int, str]
            Page number (1-indexed) → page text.
        """
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise ImportError(
                "PyMuPDF not installed. Install with: pip install pymupdf"
            )

        pages: dict[int, str] = {}
        doc = fitz.open(str(pdf_path))
        for i, page in enumerate(doc, start=1):
            pages[i] = page.get_text()
        doc.close()
        return pages

    def _find_relevant_pages(self, pages: dict[int, str]) -> str:
        """Find pages containing extraction keywords and return their text.

        Returns
        -------
        str
            Concatenated text from relevant pages, capped at
            ``_MAX_CHARS_PER_CALL`` characters.
        """
        relevant_page_nums: set[int] = set()
        max_page = max(pages.keys(), default=0)

        for page_num, text in pages.items():
            text_lower = text.lower()
            if any(kw in text_lower for kw in _EXTRACTION_KEYWORDS):
                for offset in range(-_PAGE_CONTEXT_WINDOW, _PAGE_CONTEXT_WINDOW + 1):
                    candidate = page_num + offset
                    if 1 <= candidate <= max_page:
                        relevant_page_nums.add(candidate)

        chunks: list[str] = []
        total_chars = 0
        for page_num in sorted(relevant_page_nums):
            text = pages.get(page_num, "")
            if total_chars + len(text) > _MAX_CHARS_PER_CALL:
                break
            chunks.append(f"\n--- PAGE {page_num} ---\n{text}")
            total_chars += len(text)

        return "".join(chunks)

    def _call_claude(
        self,
        ticker: str,
        year: int,
        relevant_text: str,
        company_notes: str,
    ) -> dict | None:
        """Send the extracted text to Claude and parse the JSON response.

        Uses prompt caching on the system prompt to reduce cost when
        processing multiple documents in the same session.
        """
        client = self._get_client()

        user_content = (
            f"Extract data for: {ticker}, fiscal year {year}.\n"
            f"Company notes: {company_notes or 'None'}\n\n"
            f"JSON schema to populate:\n{json.dumps(_EXTRACTION_SCHEMA, indent=2)}\n\n"
            f"Annual report text (relevant pages only):\n\n{relevant_text}"
        )

        try:
            response = client.messages.create(
                model=self._model,
                max_tokens=2048,
                system=[
                    {
                        "type": "text",
                        "text": _SYSTEM_PROMPT,
                        "cache_control": {"type": "ephemeral"},  # cache the system prompt
                    }
                ],
                messages=[{"role": "user", "content": user_content}],
            )
        except Exception as exc:
            warnings.warn(
                f"LLMExtractor: Claude API call failed for {ticker}: {exc}",
                UserWarning, stacklevel=3,
            )
            return None

        raw = response.content[0].text.strip()

        # Strip markdown code fences if the model added them.
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-z]*\n?", "", raw)
            raw = re.sub(r"\n?```$", "", raw)

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            warnings.warn(
                f"LLMExtractor: JSON parse failed for {ticker}: {exc}\nRaw: {raw[:500]}",
                UserWarning, stacklevel=3,
            )
            return None

        # Stamp metadata.
        data["_extracted_at"] = date.today().isoformat()
        data["_model"]        = self._model
        data["_ticker"]       = ticker
        data["_year"]         = year

        return data

    def _save_staging(
        self, ticker: str, year: int, data: dict, pdf_path: Path
    ) -> Path:
        """Write extracted JSON to the staging directory."""
        filename = f"{ticker.replace('/', '_')}_{year}.json"
        out_path = self._staging_dir / filename
        out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(
            f"[llm_extractor] {ticker} ({year}): staged → {out_path} "
            f"[confidence={data.get('confidence', '?')}]"
        )
        return out_path

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import anthropic
            except ImportError:
                raise ImportError(
                    "anthropic not installed. Install with: pip install anthropic"
                )
            self._client = anthropic.Anthropic(api_key=self._api_key)
        return self._client

    # ================================================================= review

    def generate_review_sheet(self, year: int) -> str:
        """Generate a markdown review sheet from all staged extractions.

        Parameters
        ----------
        year : int

        Returns
        -------
        str
            Markdown text listing all staged extractions, their confidence
            levels, and any notes requiring human attention.
        """
        staging_files = sorted(self._staging_dir.glob(f"*_{year}.json"))
        if not staging_files:
            return f"No staged extractions found for {year}.\n"

        lines: list[str] = [
            f"# AISC Extraction Review — {year}",
            f"*{len(staging_files)} companies staged. Review and approve each row.*\n",
            "| Ticker | AISC | Unit | By-product | Prod. vol | Reserve life | Confidence | Notes |",
            "|---|---|---|---|---|---|---|---|",
        ]
        high_count = med_count = low_count = 0

        for path in staging_files:
            try:
                d = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue

            conf = d.get("confidence", "?")
            if conf == "high":   high_count += 1
            elif conf == "medium": med_count += 1
            else:                low_count += 1

            lines.append(
                f"| {d.get('_ticker', '?')} "
                f"| {d.get('aisc_reported', 'N/A')} {d.get('aisc_currency', '')} "
                f"| {d.get('aisc_unit', '')} "
                f"| {'yes' if d.get('by_product_convention') else 'no'} "
                f"| {d.get('production_volume', 'N/A')} {d.get('production_unit', '')} "
                f"| {d.get('reserve_life_yrs', 'N/A')} yrs "
                f"| **{conf}** "
                f"| {d.get('notes', '')[:80]} |"
            )

        lines += [
            "",
            f"**Summary:** {high_count} high / {med_count} medium / {low_count} low confidence",
            "",
            "## Action required",
            "- [ ] Verify all **low**-confidence rows against source pages",
            "- [ ] Check all rows where `by_product_convention = yes` — confirm by-product credit amount",
            "- [ ] Verify production unit matches `aisc_reserves.csv` convention",
            "- [ ] Run: `python -m mining_quant.jobs.extract_annual_data --approve --year " + str(year) + "`",
        ]
        return "\n".join(lines)
