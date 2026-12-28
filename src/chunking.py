"""Deterministic LC 95/1998 inline chunking, budgeted packing, and corpus provenance (stdlib only)."""

from __future__ import annotations

import math
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

ChunkingStrategy = Literal["structural", "fixed_window"]
StructuralLevel = Literal[0, 1, 2, 3, 4]
UnitKind = Literal["ementa", "artigo", "paragrafo", "inciso", "alinea", "trailer", "fallback"]

_WHITESPACE_RE = re.compile(r"\s+")

# Case-sensitive inline LC 95/1998 boundary markers over whitespace-collapsed text.
_ARTIGO_RE = re.compile(r"(?:(?<=^)|(?<=\s))Art\.\s+\d+(?:º|°|\.)?(?:-[A-Z])?\b")
_PARAGRAFO_RE = re.compile(r"(?:(?<=^)|(?<=\s))(?:§\s*\d+(?:º|°|\.)?|Parágrafo\s+único\.?)")
_INCISO_RE = re.compile(r"(?:(?<=^)|(?<=\s))[IVXLCDM]+\s+[–—-]\s+")
_ALINEA_RE = re.compile(r"(?:(?<=^)|(?<=\s))[a-z]\)\s+")
_TRAILER_RE = re.compile(r"(?:(?<=^)|(?<=\s))(?:Sala\s+das\s+Sessões|ANEXO\b)")

_ALL_BODY_MARKERS: tuple[tuple[StructuralLevel, UnitKind, re.Pattern[str]], ...] = (
    (1, "artigo", _ARTIGO_RE),
    (2, "paragrafo", _PARAGRAFO_RE),
    (3, "inciso", _INCISO_RE),
    (4, "alinea", _ALINEA_RE),
)


@dataclass(frozen=True)
class StructuralUnit:
    """Lossless structural span emitted by the inline LC 95/1998 segmenter."""

    level: StructuralLevel
    kind: UnitKind
    label: str
    text: str


@dataclass(frozen=True)
class _ChunkAtom:
    """Internal packable span before merging into final Chunk objects."""

    text: str
    n_tokens: int
    level_summary: str
    fallback_used: bool


@dataclass(frozen=True)
class ChunkConfig:
    """Deterministic chunking and capping configuration."""

    strategy: ChunkingStrategy = "structural"
    content_budget: int = 510
    window_overlap: int = 64
    max_chunks_train: int | None = 16
    max_chunks_infer: int | None = None


@dataclass(frozen=True)
class Chunk:
    """Single encodable chunk guaranteed to fit within content_budget."""

    text: str
    n_tokens: int
    chunk_index: int
    level_summary: str
    fallback_used: bool


@dataclass(frozen=True)
class ChunkCorpus:
    """Per-split flattened chunk list with strict 1-to-1 document provenance."""

    texts: list[str]
    doc_index: list[int]
    labels: list[int]
    doc_chunk_counts: list[int]
    doc_dropped_counts: list[int]
    doc_coverage_ratios: list[float]
    fallback_doc_flags: list[bool]
    chunk_token_counts: list[int]


def _normalize_whitespace(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", str(text)).strip()


def _count_tokens(text: str, tokenizer: Any) -> int:
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


def _summarize_kinds(kinds: Sequence[str]) -> str:
    seen: list[str] = []
    for k in kinds:
        if k not in seen:
            seen.append(k)
    return "+".join(seen) if seen else "empty"


def segment_legislative_text(text: str) -> list[StructuralUnit]:
    """Segment whitespace-collapsed Portuguese statutory text into lossless LC 95/1998 units."""
    norm = _normalize_whitespace(text)
    if not norm:
        return []

    art_matches = list(_ARTIGO_RE.finditer(norm))
    if not art_matches:
        return [StructuralUnit(level=0, kind="fallback", label="", text=norm)]

    first_art_start = art_matches[0].start()
    last_art_start = art_matches[-1].start()

    # Locate optional closing block strictly after the last operative Art. marker.
    trailer_match = _TRAILER_RE.search(norm, pos=last_art_start)
    body_end = trailer_match.start() if trailer_match is not None else len(norm)

    units: list[StructuralUnit] = []
    # Leading block before the first Art. marker covers epigraph, Ementa, and any PDF header.
    ementa_text = norm[:first_art_start].strip()
    if ementa_text:
        units.append(StructuralUnit(level=0, kind="ementa", label="", text=ementa_text))

    body_text = norm[first_art_start:body_end]
    hits: list[tuple[int, StructuralLevel, UnitKind, str]] = []
    for level, kind, pattern in _ALL_BODY_MARKERS:
        for match in pattern.finditer(body_text):
            hits.append((match.start(), level, kind, match.group(0).strip()))

    # Sort by start offset; prefer coarser structural level on exact ties.
    hits.sort(key=lambda item: (item[0], item[1]))
    dedup_hits: list[tuple[int, StructuralLevel, UnitKind, str]] = []
    for hit in hits:
        if dedup_hits and hit[0] == dedup_hits[-1][0]:
            continue
        dedup_hits.append(hit)

    for idx, (start, level, kind, label) in enumerate(dedup_hits):
        end = dedup_hits[idx + 1][0] if idx + 1 < len(dedup_hits) else len(body_text)
        span_text = body_text[start:end].strip()
        if span_text:
            units.append(StructuralUnit(level=level, kind=kind, label=label, text=span_text))

    if trailer_match is not None:
        trailer_text = norm[body_end:].strip()
        if trailer_text:
            units.append(StructuralUnit(level=0, kind="trailer", label="", text=trailer_text))

    return units


def _split_oversize_word_by_chars(
    word: str,
    tokenizer: Any,
    content_budget: int,
    label_summary: str,
) -> list[_ChunkAtom]:
    """Split a single unbroken word by characters so every piece fits content_budget."""
    pieces: list[_ChunkAtom] = []
    start = 0
    n = len(word)
    while start < n:
        lo, hi = 1, n - start
        best_len = 1
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = word[start : start + mid]
            if _count_tokens(cand, tokenizer) <= content_budget:
                best_len = mid
                lo = mid + 1
            else:
                hi = mid - 1
        piece = word[start : start + best_len]
        pieces.append(
            _ChunkAtom(
                text=piece,
                n_tokens=_count_tokens(piece, tokenizer),
                level_summary=label_summary,
                fallback_used=True,
            )
        )
        start += best_len
    return pieces


def _split_word_sliding_window(
    text: str,
    tokenizer: Any,
    content_budget: int,
    window_overlap: int,
    label_summary: str = "fallback",
) -> list[_ChunkAtom]:
    """Split text via an O(n) Two Pointers word-level sliding window bounded by content_budget."""
    words = text.split()
    if not words:
        return []

    word_tokens = [_count_tokens(w, tokenizer) for w in words]
    pieces: list[_ChunkAtom] = []
    start = 0
    end = 0
    acc = 0
    n_words = len(words)

    while start < n_words:
        # Handle a single word exceeding the full content budget.
        if word_tokens[start] > content_budget:
            pieces.extend(
                _split_oversize_word_by_chars(
                    words[start], tokenizer, content_budget, label_summary
                )
            )
            start += 1
            end = start
            acc = 0
            continue

        # Advance right pointer greedily using precomputed per-word token counts (O(n) total).
        while end < n_words and acc + word_tokens[end] <= content_budget:
            acc += word_tokens[end]
            end += 1

        # Guarantee at least one word per window and verify exact joined count once (guards rare non-additivity).
        if end == start:
            end = start + 1
            acc = word_tokens[start]
        window_text = " ".join(words[start:end])
        actual_tokens = _count_tokens(window_text, tokenizer)
        while actual_tokens > content_budget and end > start + 1:
            end -= 1
            acc -= word_tokens[end]
            window_text = " ".join(words[start:end])
            actual_tokens = _count_tokens(window_text, tokenizer)

        pieces.append(
            _ChunkAtom(
                text=window_text,
                n_tokens=actual_tokens,
                level_summary=label_summary,
                fallback_used=True,
            )
        )
        if end >= n_words:
            break

        # Cap carried overlap so words[end] is guaranteed to fit in the next window
        # (or advance directly to end if words[end] itself exceeds content_budget).
        if window_overlap <= 0 or word_tokens[end] > content_budget:
            effective_overlap = 0
        else:
            effective_overlap = min(window_overlap, content_budget - word_tokens[end])

        if effective_overlap <= 0:
            next_start = end
        else:
            overlap_tokens = 0
            overlap_words = 0
            for back_idx in range(end - 1, start, -1):
                w_tok = word_tokens[back_idx]
                if overlap_tokens + w_tok > effective_overlap:
                    break
                overlap_tokens += w_tok
                overlap_words += 1
            next_start = max(start + 1, end - overlap_words)

        for drop_idx in range(start, next_start):
            acc -= word_tokens[drop_idx]
        start = next_start

    return pieces


def _group_units_by_max_level(
    units: Sequence[StructuralUnit],
    max_level: int,
) -> list[list[StructuralUnit]]:
    """Partition units into contiguous groups starting at any unit with level <= max_level."""
    groups: list[list[StructuralUnit]] = []
    for unit in units:
        if not groups or unit.level <= max_level:
            groups.append([unit])
        else:
            groups[-1].append(unit)
    return groups


def _expand_group_to_fitting_atoms(
    units: Sequence[StructuralUnit],
    tokenizer: Any,
    content_budget: int,
    window_overlap: int,
    current_max_level: int,
) -> list[_ChunkAtom]:
    """Recursively expand oversize structural groups down the LC 95/1998 hierarchy."""
    joined = " ".join(u.text for u in units)
    joined_tokens = _count_tokens(joined, tokenizer)
    if joined_tokens <= content_budget:
        return [
            _ChunkAtom(
                text=joined,
                n_tokens=joined_tokens,
                level_summary=_summarize_kinds([u.kind for u in units]),
                fallback_used=False,
            )
        ]

    # Single indivisible unit exceeds budget: fall back to word/char sliding window.
    if len(units) == 1:
        return _split_word_sliding_window(
            joined,
            tokenizer,
            content_budget,
            window_overlap,
            label_summary=units[0].kind,
        )

    # Try finer structural levels (1 -> 2 -> 3 -> 4) until the group splits into multiple subgroups.
    for next_level in range(current_max_level + 1, 5):
        subgroups = _group_units_by_max_level(units, max_level=next_level)
        if len(subgroups) > 1:
            atoms: list[_ChunkAtom] = []
            for subgroup in subgroups:
                atoms.extend(
                    _expand_group_to_fitting_atoms(
                        subgroup,
                        tokenizer,
                        content_budget,
                        window_overlap,
                        current_max_level=next_level,
                    )
                )
            return atoms

    # Every unit in the group is at the finest level present; split unit by unit.
    atoms = []
    for unit in units:
        u_tokens = _count_tokens(unit.text, tokenizer)
        if u_tokens <= content_budget:
            atoms.append(
                _ChunkAtom(
                    text=unit.text,
                    n_tokens=u_tokens,
                    level_summary=unit.kind,
                    fallback_used=False,
                )
            )
        else:
            atoms.extend(
                _split_word_sliding_window(
                    unit.text,
                    tokenizer,
                    content_budget,
                    window_overlap,
                    label_summary=unit.kind,
                )
            )
    return atoms


def _pack_atoms_greedily(
    atoms: Sequence[_ChunkAtom],
    tokenizer: Any,
    content_budget: int,
) -> list[Chunk]:
    """Greedily merge consecutive fitting atoms into chunks bounded by content_budget."""
    chunks: list[Chunk] = []
    buf_texts: list[str] = []
    buf_kinds: list[str] = []
    buf_fallback = False

    def _append(atom: _ChunkAtom) -> None:
        nonlocal buf_fallback
        buf_texts.append(atom.text)
        buf_kinds.extend(atom.level_summary.split("+"))
        if len(buf_texts) == 1:
            buf_fallback = atom.fallback_used

    def _flush() -> None:
        if not buf_texts:
            return
        text = " ".join(buf_texts)
        chunks.append(
            Chunk(
                text=text,
                n_tokens=_count_tokens(text, tokenizer),
                chunk_index=len(chunks),
                level_summary=_summarize_kinds(buf_kinds),
                fallback_used=buf_fallback,
            )
        )
        buf_texts.clear()
        buf_kinds.clear()

    for atom in atoms:
        if not buf_texts:
            _append(atom)
            continue

        # Keep fallback window chunks separate to avoid mixing overlap seams into structural chunks.
        if atom.fallback_used or buf_fallback:
            _flush()
            _append(atom)
            continue

        candidate = " ".join([*buf_texts, atom.text])
        if _count_tokens(candidate, tokenizer) <= content_budget:
            _append(atom)
        else:
            _flush()
            _append(atom)

    _flush()
    return chunks


def chunk_document(
    text: str,
    tokenizer: Any,
    config: ChunkConfig | None = None,
) -> tuple[list[Chunk], bool]:
    """Pack a single document into encodable chunks (n_tokens <= config.content_budget)."""
    cfg = config or ChunkConfig()
    if cfg.content_budget <= 0:
        raise ValueError(f"content_budget must be > 0, got {cfg.content_budget}.")
    if cfg.window_overlap < 0 or cfg.window_overlap >= cfg.content_budget:
        raise ValueError(
            f"window_overlap must satisfy 0 <= overlap < content_budget ({cfg.content_budget}), "
            f"got {cfg.window_overlap}."
        )

    norm = _normalize_whitespace(text)
    if not norm:
        return [
            Chunk(text="", n_tokens=0, chunk_index=0, level_summary="empty", fallback_used=False)
        ], False

    if cfg.strategy == "fixed_window":
        atoms = _split_word_sliding_window(
            norm,
            tokenizer,
            cfg.content_budget,
            cfg.window_overlap,
            label_summary="fixed_window",
        )
        chunks = [
            Chunk(
                text=atom.text,
                n_tokens=atom.n_tokens,
                chunk_index=i,
                level_summary=atom.level_summary,
                fallback_used=True,
            )
            for i, atom in enumerate(atoms)
        ]
        return chunks, True

    if cfg.strategy != "structural":
        raise ValueError(f"Unsupported chunking strategy: {cfg.strategy!r}.")

    units = segment_legislative_text(norm)
    total_tokens = _count_tokens(norm, tokenizer)
    if total_tokens <= cfg.content_budget:
        return (
            [
                Chunk(
                    text=norm,
                    n_tokens=total_tokens,
                    chunk_index=0,
                    level_summary=_summarize_kinds([u.kind for u in units]),
                    fallback_used=False,
                )
            ],
            False,
        )

    top_groups = _group_units_by_max_level(units, max_level=1)
    atoms: list[_ChunkAtom] = []
    for group in top_groups:
        atoms.extend(
            _expand_group_to_fitting_atoms(
                group,
                tokenizer,
                cfg.content_budget,
                cfg.window_overlap,
                current_max_level=1,
            )
        )
    chunks = _pack_atoms_greedily(atoms, tokenizer, cfg.content_budget)
    fallback_used = any(c.fallback_used for c in chunks)
    return chunks, fallback_used


def cap_document_chunks(
    chunks: Sequence[Chunk],
    max_chunks: int | None,
    seed: int,
) -> tuple[list[Chunk], int, float]:
    """Apply deterministic Head/Tail-preserving cap to a document's chunks."""
    total = len(chunks)
    if max_chunks is None or total <= max_chunks:
        return list(chunks), 0, 1.0
    if max_chunks < 2:
        raise ValueError(f"max_chunks must be >= 2 when capping is requested, got {max_chunks}.")

    rng = random.Random(seed)
    middle_indices = rng.sample(range(1, total - 1), max_chunks - 2)
    selected = sorted([0, *middle_indices, total - 1])
    retained = [chunks[idx] for idx in selected]
    n_dropped = total - len(retained)
    return retained, n_dropped, len(retained) / total


def build_chunk_corpus(
    texts: Sequence[str],
    labels: Sequence[int],
    tokenizer: Any,
    config: ChunkConfig,
    *,
    is_train: bool,
    seed: int = 42,
) -> ChunkCorpus:
    """Build a split-isolated ChunkCorpus with inherited labels and document provenance."""
    if len(texts) != len(labels):
        raise ValueError(
            f"texts and labels must have the same length (got {len(texts)} vs {len(labels)})."
        )

    cap = config.max_chunks_train if is_train else config.max_chunks_infer
    chunk_texts: list[str] = []
    doc_index: list[int] = []
    chunk_labels: list[int] = []
    doc_chunk_counts: list[int] = []
    doc_dropped_counts: list[int] = []
    doc_coverage_ratios: list[float] = []
    fallback_doc_flags: list[bool] = []
    chunk_token_counts: list[int] = []

    for d_idx, (doc_text, doc_label) in enumerate(zip(texts, labels)):
        chunks, used_fallback = chunk_document(doc_text, tokenizer, config)
        retained, n_dropped, coverage = cap_document_chunks(
            chunks, max_chunks=cap, seed=seed + d_idx * 1009
        )
        doc_chunk_counts.append(len(retained))
        doc_dropped_counts.append(n_dropped)
        doc_coverage_ratios.append(float(coverage))
        fallback_doc_flags.append(bool(used_fallback))
        for ch in retained:
            chunk_texts.append(ch.text)
            doc_index.append(d_idx)
            chunk_labels.append(int(doc_label))
            chunk_token_counts.append(int(ch.n_tokens))

    return ChunkCorpus(
        texts=chunk_texts,
        doc_index=doc_index,
        labels=chunk_labels,
        doc_chunk_counts=doc_chunk_counts,
        doc_dropped_counts=doc_dropped_counts,
        doc_coverage_ratios=doc_coverage_ratios,
        fallback_doc_flags=fallback_doc_flags,
        chunk_token_counts=chunk_token_counts,
    )


def _percentile(sorted_vals: Sequence[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_chunking(corpus: ChunkCorpus) -> dict[str, Any]:
    """Return JSON-serializable distribution stats for CPU chunk census and reports."""
    counts = sorted(corpus.doc_chunk_counts)
    n_docs = len(counts)
    mean_chunks = float(sum(counts) / n_docs) if n_docs else 0.0
    fallback_ratio = (
        float(sum(1 for flag in corpus.fallback_doc_flags if flag) / n_docs) if n_docs else 0.0
    )
    mean_coverage = float(sum(corpus.doc_coverage_ratios) / n_docs) if n_docs else 1.0
    return {
        "n_docs": n_docs,
        "n_chunks_total": len(corpus.texts),
        "chunks_per_doc": {
            "min": counts[0] if counts else 0,
            "p50": _percentile(counts, 0.50),
            "p95": _percentile(counts, 0.95),
            "max": counts[-1] if counts else 0,
            "mean": mean_chunks,
        },
        "tokens_per_chunk_max": max(corpus.chunk_token_counts) if corpus.chunk_token_counts else 0,
        "fallback_doc_ratio": fallback_ratio,
        "dropped_chunks_total": int(sum(corpus.doc_dropped_counts)),
        "mean_coverage_ratio": mean_coverage,
    }
