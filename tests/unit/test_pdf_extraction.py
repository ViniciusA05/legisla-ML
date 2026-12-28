"""Unit tests for cascading PyMuPDF extraction and pre-sanction guard (FEAT-005 S1 / I1)."""

import pymupdf
import pytest

from src.pdf_extraction import (
    CascadeResult,
    PDFExtractionResult,
    check_post_sanction_markers,
    extract_pdf_text,
    extract_with_cascade,
)


def _make_text_pdf(text: str) -> bytes:
    """Create a synthetic in-memory PDF containing selectable text."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    return doc.tobytes()


def _make_blank_pdf() -> bytes:
    """Create a synthetic in-memory PDF without selectable text."""
    doc = pymupdf.open()
    doc.new_page()
    return doc.tobytes()


def test_extract_pdf_text_selectable_and_scanned_and_invalid() -> None:
    """TC01 (I1): Distinguish selectable text PDFs from scanned, empty, and corrupt payloads."""
    statutory_text = (
        "Art. 1º Esta Medida Provisória dispõe sobre a conversão de medidas em lei "
        "no âmbito do Congresso Nacional e estabelece diretrizes de transparência normativa."
    )
    selectable_bytes = _make_text_pdf(statutory_text)
    scanned_bytes = _make_blank_pdf()

    res_ok = extract_pdf_text(selectable_bytes)
    assert isinstance(res_ok, PDFExtractionResult)
    assert res_ok.has_selectable_text is True
    assert res_ok.page_count == 1
    assert res_ok.char_count >= 100
    assert "Art. 1º" in res_ok.text

    res_scanned = extract_pdf_text(scanned_bytes)
    assert res_scanned.has_selectable_text is False
    assert res_scanned.text == ""
    assert res_scanned.page_count == 1
    assert res_scanned.char_count == 0

    res_corrupt = extract_pdf_text(b"not a pdf payload")
    assert res_corrupt.has_selectable_text is False
    assert res_corrupt.text == ""
    assert res_corrupt.page_count == 0

    res_empty = extract_pdf_text(b"")
    assert res_empty.has_selectable_text is False
    assert res_empty.text == ""
    assert res_empty.page_count == 0


def test_extract_with_cascade_skips_scanned_and_stops_at_first_valid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TC02 (I1): Fall back across tiers and stop immediately after the first selectable PDF."""
    scanned = _make_blank_pdf()
    rdf_text = (
        "Art. 1º Redação final do Projeto de Lei de Conversão encaminhada para "
        "deliberação e posterior envio ao Poder Executivo para sanção presidencial."
    )
    senado_text = (
        "Art. 1º Autógrafo alternativo do Senado Federal que não deve ser processado "
        "quando a Redação Final da Câmara já forneceu texto selecionável válido."
    )
    selectable_rdf = _make_text_pdf(rdf_text)
    selectable_senado = _make_text_pdf(senado_text)

    calls: list[bytes] = []
    original_extract = extract_pdf_text

    def spy_extract(raw_bytes: bytes, min_chars: int = 100) -> PDFExtractionResult:
        calls.append(raw_bytes)
        return original_extract(raw_bytes, min_chars=min_chars)

    monkeypatch.setattr("src.pdf_extraction.extract_pdf_text", spy_extract)

    result = extract_with_cascade(
        [
            ("camara_plv", scanned),
            ("camara_rdf", selectable_rdf),
            ("senado_autografo", selectable_senado),
        ]
    )

    assert isinstance(result, CascadeResult)
    assert result.source_tier == "camara_rdf"
    assert result.page_count == 1
    assert result.veto_marker_count == 0
    assert "Projeto de Lei de Conversão" in result.text
    assert len(calls) == 2

    assert extract_with_cascade([("camara_plv", scanned), ("camara_rdf", b"")]) is None


def test_check_post_sanction_markers_guard() -> None:
    """TC03 (I1): Detect post-sanction (VETADO) leakage while leaving clean text at zero."""
    clean_pre_sanction = (
        "Art. 1º Fica instituído programa habitacional destinado às famílias de baixa renda."
    )
    contaminated = (
        "Art. 1º Fica instituído programa habitacional. "
        "§ 6º (VETADO). Art. 2º (VETADA) a extensão prevista no caput."
    )

    assert check_post_sanction_markers(clean_pre_sanction) == 0
    assert check_post_sanction_markers(contaminated) >= 2
