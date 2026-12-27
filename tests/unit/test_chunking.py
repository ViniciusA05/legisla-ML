"""Offline unit tests for LC 95/1998 chunking, packing, corpus provenance, and census summary."""

from __future__ import annotations

import math

import pytest

from src.chunking import (
    Chunk,
    ChunkConfig,
    ChunkCorpus,
    StructuralUnit,
    build_chunk_corpus,
    cap_document_chunks,
    chunk_document,
    segment_legislative_text,
    summarize_chunking,
)
from src.legislabert import head_tail_encode
from tests.fixtures.synthetic_statutes import DeterministicMockTokenizer


class _CharBudgetMockTokenizer:
    """Character-level mock tokenizer (1 token per char) for testing single-word overflow."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(ch) for ch in str(text)]


def _norm(text: str) -> str:
    return " ".join(text.split())


def _words(prefix: str, count: int) -> str:
    return " ".join(f"{prefix}{i}" for i in range(count))


# ---------------------------------------------------------------------------
# Seam S1a: LC 95/1998 Inline Structural Segmenter (TC01-TC06)
# ---------------------------------------------------------------------------


def test_tc01_hierarchy_levels_on_whitespace_collapsed_text() -> None:
    text = (
        "Art. 1º Esta lei dispõe sobre normas gerais. "
        "§ 1º O prazo será regulamentado. "
        "I - primeiro requisito obrigatório; "
        "a) detalhamento da alínea inicial. "
        "Art. 2º Disposição final. "
        "Parágrafo único. Aplica-se de imediato."
    )
    units = segment_legislative_text(text)
    assert all(isinstance(u, StructuralUnit) for u in units)

    kinds_levels = [(u.kind, u.level) for u in units]
    assert ("artigo", 1) in kinds_levels
    assert ("paragrafo", 2) in kinds_levels
    assert ("inciso", 3) in kinds_levels
    assert ("alinea", 4) in kinds_levels
    assert sum(1 for k, _ in kinds_levels if k == "artigo") == 2
    assert sum(1 for k, _ in kinds_levels if k == "paragrafo") == 2
    assert any("Parágrafo único" in u.label for u in units if u.kind == "paragrafo")


def test_tc02_ementa_and_trailer_detection() -> None:
    for trailer_marker in ("Sala das Sessões, em 10 de maio de 2024.", "ANEXO I tabela geral."):
        text = (
            "PROJETO DE LEI DE CONVERSÃO Nº 10, DE 2024. "
            "Art. 1º Altera a política federal. "
            "Art. 2º Esta Lei entra em vigor na data de sua publicação. "
            f"{trailer_marker}"
        )
        units = segment_legislative_text(text)
        assert units[0].kind == "ementa"
        assert units[0].level == 0
        assert "PROJETO DE LEI" in units[0].text
        assert units[-1].kind == "trailer"
        assert units[-1].level == 0
        assert trailer_marker.split()[0] in units[-1].text


def test_tc03_case_sensitive_strict_grammar() -> None:
    text = (
        "Art. 1º Fica instituído o programa. "
        "Art. 2º Aplica-se conforme o disposto no art. 5º e no art. 12 desta Lei."
    )
    units = segment_legislative_text(text)
    articles = [u for u in units if u.kind == "artigo"]
    assert len(articles) == 2
    assert "art. 5º" in articles[1].text
    assert "art. 12" in articles[1].text


def test_tc04_pdf_noise_and_quoted_amendments() -> None:
    text = (
        "Câmara dos Deputados Página 1 de 4 Relator: Dep. Exemplo Parecer da Comissão Mista "
        "Art. 1º A Lei nº 9.999 passa a vigorar com a seguinte redação: "
        '"Art. 5º Novo texto alterado conforme norma anterior." '
        "Art. 2º Revogam-se as disposições em contrário."
    )
    units = segment_legislative_text(text)
    assert len(units) >= 3
    assert " ".join(u.text for u in units) == _norm(text)


def test_tc05_lossless_segmentation() -> None:
    text = (
        "  Ementa   inicial com   espaços extras. \n"
        "Art. 1º Primeiro artigo. "
        "§ 1º Parágrafo primeiro. "
        "I - Inciso romano um; "
        "a) primeira alínea; "
        "b) segunda alínea. "
        "Art. 2º Segundo artigo. "
        "Parágrafo único. Último comando. "
        "Sala das Sessões, Brasília.  "
    )
    units = segment_legislative_text(text)
    assert " ".join(u.text for u in units) == _norm(text)
    assert all(u.text for u in units)


def test_tc06_zero_capitalized_art_fallback() -> None:
    text = "Texto corrido sem nenhum marcador estrutural de artigo conforme o art. 3º citado."
    units = segment_legislative_text(text)
    assert len(units) == 1
    assert units[0].kind == "fallback"
    assert units[0].level == 0
    assert units[0].text == _norm(text)


# ---------------------------------------------------------------------------
# Seam S1b: Budgeted Packing & Census Summary (TC07-TC13)
# ---------------------------------------------------------------------------


def test_tc07_token_budget_and_zero_truncation() -> None:
    tokenizer = DeterministicMockTokenizer()
    config = ChunkConfig(strategy="structural", content_budget=510, window_overlap=64)
    articles = [f"Art. {i}º {_words(f'a{i}w', 180)}" for i in range(1, 10)]
    text = " ".join(articles)

    chunks, _ = chunk_document(text, tokenizer, config)
    assert len(chunks) >= 3
    for idx, chunk in enumerate(chunks):
        assert isinstance(chunk, Chunk)
        assert chunk.chunk_index == idx
        assert chunk.n_tokens <= config.content_budget
        _, _, _, truncated = head_tail_encode(tokenizer, chunk.text, max_length=512)
        assert truncated is False


def test_tc08_greedy_packing_consecutive_short_units() -> None:
    tokenizer = DeterministicMockTokenizer()
    config = ChunkConfig(strategy="structural", content_budget=510)
    articles = [f"Art. {i}º {_words(f's{i}w', 75)}" for i in range(1, 6)]
    text = " ".join(articles)

    chunks, fallback_used = chunk_document(text, tokenizer, config)
    assert len(chunks) == 1
    assert fallback_used is False
    assert chunks[0].text == _norm(text)


def test_tc09_recursive_expansion_of_oversize_article() -> None:
    tokenizer = DeterministicMockTokenizer()
    config = ChunkConfig(strategy="structural", content_budget=510, window_overlap=64)
    # Build one Artigo > 510 tokens composed of subunits that each fit within 510 tokens
    text = (
        f"Art. 1º {_words('cap', 120)} "
        f"§ 1º {_words('p1w', 180)} "
        f"I - {_words('i1w', 160)} "
        f"a) {_words('al1w', 140)} "
        f"b) {_words('al2w', 140)} "
        f"§ 2º {_words('p2w', 150)}"
    )
    chunks, fallback_used = chunk_document(text, tokenizer, config)
    assert len(chunks) >= 2
    assert fallback_used is False
    assert all(c.fallback_used is False for c in chunks)
    assert all(c.n_tokens <= 510 for c in chunks)
    assert " ".join(c.text for c in chunks) == _norm(text)


def test_tc10a_word_sliding_window_fallback_lossless() -> None:
    tokenizer = DeterministicMockTokenizer()
    config = ChunkConfig(strategy="structural", content_budget=100, window_overlap=20)
    leaf_words = [f"w{i}" for i in range(250)]
    text = " ".join(leaf_words)

    chunks, fallback_used = chunk_document(text, tokenizer, config)
    assert fallback_used is True
    assert len(chunks) >= 3
    assert all(c.fallback_used is True for c in chunks)
    assert all(c.n_tokens <= 100 for c in chunks)

    # Reconstruct removing declared overlap
    reconstructed = chunks[0].text.split()
    for ch in chunks[1:]:
        words = ch.text.split()
        reconstructed.extend(words[config.window_overlap :])
    assert " ".join(reconstructed) == text


def test_tc10b_single_oversize_word_splits_by_characters() -> None:
    tokenizer = _CharBudgetMockTokenizer()
    config = ChunkConfig(strategy="structural", content_budget=40, window_overlap=10)
    huge_word = "A" * 105

    chunks, fallback_used = chunk_document(huge_word, tokenizer, config)
    assert fallback_used is True
    assert len(chunks) == 3
    assert all(c.n_tokens <= 40 for c in chunks)
    assert "".join(c.text for c in chunks) == huge_word


def test_tc11_determinism_and_short_document_identity() -> None:
    tokenizer = DeterministicMockTokenizer()
    config = ChunkConfig(strategy="structural", content_budget=510, window_overlap=64)
    long_text = " ".join(f"Art. {i}º {_words(f'd{i}w', 200)}" for i in range(1, 6))

    chunks_a, fb_a = chunk_document(long_text, tokenizer, config)
    chunks_b, fb_b = chunk_document(long_text, tokenizer, config)
    assert chunks_a == chunks_b
    assert fb_a == fb_b

    short_text = f"  Art. 1º {_words('curto', 50)}  "
    short_chunks, short_fb = chunk_document(short_text, tokenizer, config)
    assert len(short_chunks) == 1
    assert short_fb is False
    assert short_chunks[0].text == _norm(short_text)


def test_tc12_fixed_window_control_strategy() -> None:
    tokenizer = DeterministicMockTokenizer()
    config = ChunkConfig(strategy="fixed_window", content_budget=120, window_overlap=24)
    text = " ".join(f"Art. {i}º {_words(f'fw{i}w', 80)}" for i in range(1, 5))

    chunks, fallback_used = chunk_document(text, tokenizer, config)
    assert fallback_used is True
    assert all(c.fallback_used is True for c in chunks)
    assert all(c.n_tokens <= 120 for c in chunks)
    assert len(chunks) >= 3

    reconstructed = chunks[0].text.split()
    for ch in chunks[1:]:
        reconstructed.extend(ch.text.split()[config.window_overlap :])
    assert " ".join(reconstructed) == _norm(text)


def test_tc13_summarize_chunking_returns_expected_schema() -> None:
    tokenizer = DeterministicMockTokenizer()
    config = ChunkConfig(
        strategy="structural", content_budget=80, window_overlap=16, max_chunks_train=3
    )
    texts = [
        f"Art. 1º {_words('short', 20)}",
        " ".join(f"Art. {i}º {_words(f'mid{i}', 60)}" for i in range(1, 6)),
        _words("plainleaf", 350),  # fallback + capped
    ]
    labels = [0, 1, 1]
    corpus = build_chunk_corpus(texts, labels, tokenizer, config, is_train=True, seed=42)
    assert isinstance(corpus, ChunkCorpus)

    summary = summarize_chunking(corpus)
    assert summary["n_docs"] == 3
    assert summary["n_chunks_total"] == len(corpus.texts)
    assert set(summary["chunks_per_doc"].keys()) == {"min", "p50", "p95", "max", "mean"}
    assert summary["tokens_per_chunk_max"] <= 80
    assert 0.0 < summary["fallback_doc_ratio"] <= 1.0
    assert summary["dropped_chunks_total"] > 0
    assert 0.0 < summary["mean_coverage_ratio"] < 1.0


# ---------------------------------------------------------------------------
# Seam S3: Split-Safe Corpus & Training Cap (TC20-TC23)
# ---------------------------------------------------------------------------


def test_tc20_build_chunk_corpus_provenance_and_inherited_labels() -> None:
    tokenizer = DeterministicMockTokenizer()
    config = ChunkConfig(strategy="structural", content_budget=60, window_overlap=10)
    docs = [
        f"Art. 1º {_words('DOCZERO', 100)}",
        f"Art. 1º {_words('DOCONE', 100)}",
        f"Art. 1º {_words('DOCTWO', 30)}",
    ]
    doc_labels = [0, 1, 0]

    corpus = build_chunk_corpus(docs, doc_labels, tokenizer, config, is_train=False, seed=42)
    sentinels = ["DOCZERO", "DOCONE", "DOCTWO"]
    for text, doc_idx, label in zip(corpus.texts, corpus.doc_index, corpus.labels):
        assert 0 <= doc_idx < len(docs)
        assert label == doc_labels[doc_idx]
        present = [s for s in sentinels if s in text]
        assert present == [sentinels[doc_idx]]

    with pytest.raises(ValueError, match="length"):
        build_chunk_corpus(docs, [0, 1], tokenizer, config, is_train=False)


def test_tc21_split_isolation_no_cross_split_leakage() -> None:
    tokenizer = DeterministicMockTokenizer()
    config = ChunkConfig(strategy="structural", content_budget=60, window_overlap=10)
    train_docs = [f"Art. 1º {_words('TRAINMARK', 90)}"]
    val_docs = [f"Art. 1º {_words('VALMARK', 90)}"]
    ho_docs = [f"Art. 1º {_words('HOMARK', 90)}"]

    tr = build_chunk_corpus(train_docs, [1], tokenizer, config, is_train=True, seed=42)
    va = build_chunk_corpus(val_docs, [0], tokenizer, config, is_train=False, seed=42)
    ho = build_chunk_corpus(ho_docs, [1], tokenizer, config, is_train=False, seed=42)

    assert all("VALMARK" not in t and "HOMARK" not in t for t in tr.texts)
    assert all("TRAINMARK" not in t and "HOMARK" not in t for t in va.texts)
    assert all("TRAINMARK" not in t and "VALMARK" not in t for t in ho.texts)


def test_tc22_deterministic_head_tail_preserving_training_cap() -> None:
    chunks = [
        Chunk(
            text=f"chunk_{i}",
            n_tokens=10,
            chunk_index=i,
            level_summary="artigo",
            fallback_used=False,
        )
        for i in range(30)
    ]
    kept_a, dropped_a, cov_a = cap_document_chunks(chunks, max_chunks=16, seed=42)
    kept_b, dropped_b, cov_b = cap_document_chunks(chunks, max_chunks=16, seed=42)
    kept_other, _, _ = cap_document_chunks(chunks, max_chunks=16, seed=99)

    assert kept_a == kept_b
    assert dropped_a == dropped_b == 14
    assert math.isclose(cov_a, 16 / 30)
    assert math.isclose(cov_b, 16 / 30)
    assert len(kept_a) == 16
    assert kept_a[0].chunk_index == 0
    assert kept_a[-1].chunk_index == 29
    orig_indices = [c.chunk_index for c in kept_a]
    assert orig_indices == sorted(orig_indices)
    assert [c.chunk_index for c in kept_a] != [c.chunk_index for c in kept_other]

    with pytest.raises(ValueError, match="max_chunks"):
        cap_document_chunks(chunks, max_chunks=1, seed=42)


def test_tc23_uncapped_validation_and_holdout_corpora() -> None:
    tokenizer = DeterministicMockTokenizer()
    config = ChunkConfig(
        strategy="structural",
        content_budget=40,
        window_overlap=8,
        max_chunks_train=4,
        max_chunks_infer=None,
    )
    docs = [f"Art. 1º {_words('longdoc', 300)}", f"Art. 1º {_words('longtwo', 250)}"]
    corpus = build_chunk_corpus(docs, [1, 0], tokenizer, config, is_train=False, seed=42)

    assert all(c > 4 for c in corpus.doc_chunk_counts)
    assert corpus.doc_dropped_counts == [0, 0]
    assert corpus.doc_coverage_ratios == [1.0, 1.0]


def test_two_pointers_sliding_window_linear_encode_calls() -> None:
    class _CountingMockTokenizer(DeterministicMockTokenizer):
        def __init__(self) -> None:
            super().__init__()
            self.encode_calls = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            self.encode_calls += 1
            return super().encode(text, add_special_tokens=add_special_tokens)

    tokenizer = _CountingMockTokenizer()
    n_words = 500
    config = ChunkConfig(strategy="fixed_window", content_budget=100, window_overlap=20)
    text = _words("tp", n_words)

    chunks, fallback_used = chunk_document(text, tokenizer, config)
    assert fallback_used is True
    assert all(c.n_tokens <= 100 for c in chunks)
    # O(n): one call per word + one verification call per emitted chunk (+1 slack)
    assert tokenizer.encode_calls <= n_words + len(chunks) + 1

    reconstructed = chunks[0].text.split()
    for ch in chunks[1:]:
        reconstructed.extend(ch.text.split()[config.window_overlap :])
    assert " ".join(reconstructed) == text


def test_sliding_window_no_duplicate_shrinking_suffix_before_long_word() -> None:
    class _WordLenMockTokenizer:
        """Counts 1 token per word unless word starts with 'LONG', encoding its suffix len."""

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            tokens: list[int] = []
            for word in str(text).split():
                count = int(word[4:]) if word.startswith("LONG") else 1
                tokens.extend([1] * count)
            return tokens

    tokenizer = _WordLenMockTokenizer()
    config = ChunkConfig(strategy="fixed_window", content_budget=10, window_overlap=8)

    # Case A: 10 1-token words + 1 9-token word (fits budget=10, larger than budget - overlap=2)
    text_a = " ".join([*(f"w{i}" for i in range(10)), "LONG9"])
    chunks_a, fb_a = chunk_document(text_a, tokenizer, config)
    assert fb_a is True
    assert len(chunks_a) == 2
    assert all(c.n_tokens <= 10 for c in chunks_a)
    assert "LONG9" in chunks_a[-1].text
    assert chunks_a[0].text != chunks_a[1].text

    # Case B: 10 1-token words + 1 oversize 15-token word (char-split fallback)
    class _CharOversizeMockTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            tokens: list[int] = []
            for word in str(text).split():
                count = len(word) if word.startswith("X") else 1
                tokens.extend([1] * count)
            return tokens

    text_b = " ".join([*(f"w{i}" for i in range(10)), "X" * 15])
    chunks_b, fb_b = chunk_document(text_b, _CharOversizeMockTokenizer(), config)
    assert fb_b is True
    assert len(chunks_b) == 3  # 1 word window + 2 char-split pieces of the 15-char word
    assert all(c.n_tokens <= 10 for c in chunks_b)
    assert chunks_b[0].text == " ".join(f"w{i}" for i in range(10))
    assert "".join(c.text for c in chunks_b[1:]) == "X" * 15


def test_chunk_census_cli_offline_smoke(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    import json

    import pandas as pd
    import transformers

    import scripts.chunk_census as census_cli

    clean_path = tmp_path / "mp_plv_clean.csv"
    feat_path = tmp_path / "mp_plv_features.csv"
    out_path = tmp_path / "census_out.json"

    rows = [
        {
            "id": 1,
            "numero": 1,
            "ano": 2020,
            "signature_date": "2020-05-01",
            "texto_original": f"Art. 1º {_words('tr', 60)}",
            "teve_veto": 0,
        },
        {
            "id": 2,
            "numero": 2,
            "ano": 2021,
            "signature_date": "2021-05-01",
            "texto_original": f"Art. 1º {_words('trb', 60)}",
            "teve_veto": 1,
        },
        {
            "id": 3,
            "numero": 3,
            "ano": 2022,
            "signature_date": "2022-05-01",
            "texto_original": f"Art. 1º {_words('va', 80)}",
            "teve_veto": 0,
        },
        {
            "id": 4,
            "numero": 4,
            "ano": 2024,
            "signature_date": "2024-05-01",
            "texto_original": f"Art. 1º {_words('ho', 80)}",
            "teve_veto": 1,
        },
    ]
    pd.DataFrame(rows).to_csv(clean_path, index=False)
    pd.DataFrame([{"id": r["id"], "n_artigos": 1} for r in rows]).to_csv(feat_path, index=False)

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *_a, **_kw: DeterministicMockTokenizer()),
    )

    rc = census_cli.main(
        [
            "--data-path",
            str(clean_path),
            "--features-path",
            str(feat_path),
            "--tokenizer-dir",
            "mock-local-tokenizer",
            "--strategy",
            "structural",
            "--max-chunks-train",
            "16",
            "--out-path",
            str(out_path),
        ]
    )
    assert rc == 0
    assert out_path.is_file()
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert set(report["splits"].keys()) == {"train", "internal_val", "holdout"}
    for split_summary in report["splits"].values():
        assert split_summary["tokens_per_chunk_max"] <= 510
