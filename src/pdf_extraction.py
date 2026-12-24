"""Cascading PyMuPDF text extraction and defensive pre-sanction guard (FEAT-005 S1 / I1)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import pymupdf

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")
_POST_SANCTION_VETO_RE = re.compile(r"\(\s*vetad[oa]s?\s*\)|\bvetad[oa]s?\b", re.IGNORECASE)


@dataclass(frozen=True)
class PDFExtractionResult:
    """Result of extracting selectable text from a single PDF payload."""

    text: str
    has_selectable_text: bool
    page_count: int
    char_count: int


@dataclass(frozen=True)
class CascadeResult:
    """Result selected from the ordered source-tier PDF extraction cascade."""

    text: str
    source_tier: str
    page_count: int
    veto_marker_count: int


def check_post_sanction_markers(text: str) -> int:
    """Count post-sanction veto markers as a defensive anti-leakage guard."""
    if not text:
        return 0
    return len(_POST_SANCTION_VETO_RE.findall(text))


def extract_pdf_text(raw_bytes: bytes, min_chars: int = 100) -> PDFExtractionResult:
    """Extract normalized text from PDF bytes, rejecting scanned or corrupt payloads."""
    if not raw_bytes:
        return PDFExtractionResult(text="", has_selectable_text=False, page_count=0, char_count=0)

    try:
        with pymupdf.open(stream=raw_bytes, filetype="pdf") as doc:
            page_count = doc.page_count
            raw_pages = [page.get_text("text") for page in doc]
    except (RuntimeError, ValueError, OSError) as exc:
        logger.warning("Failed to parse PDF bytes (%d B): %s", len(raw_bytes), exc)
        return PDFExtractionResult(text="", has_selectable_text=False, page_count=0, char_count=0)

    normalized = _WHITESPACE_RE.sub(" ", " ".join(raw_pages)).strip()
    char_count = len(normalized)
    if char_count < min_chars:
        return PDFExtractionResult(
            text="",
            has_selectable_text=False,
            page_count=page_count,
            char_count=0,
        )

    return PDFExtractionResult(
        text=normalized,
        has_selectable_text=True,
        page_count=page_count,
        char_count=char_count,
    )


def extract_with_cascade(
    candidates: list[tuple[str, bytes]],
    min_chars: int = 100,
) -> CascadeResult | None:
    """Return the first selectable PDF text across ordered source tiers."""
    for source_tier, raw_bytes in candidates:
        extraction = extract_pdf_text(raw_bytes, min_chars=min_chars)
        if extraction.has_selectable_text:
            return CascadeResult(
                text=extraction.text,
                source_tier=source_tier,
                page_count=extraction.page_count,
                veto_marker_count=check_post_sanction_markers(extraction.text),
            )
    return None
