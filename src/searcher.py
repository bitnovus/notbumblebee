"""Tiered search against turbopuffer: BM25 → fuzzy BM25 → CLAP vector ANN."""

import json
import os
import re
from dataclasses import dataclass

import turbopuffer


@dataclass
class SearchResult:
    path: str
    transcript: str
    score: float
    span_score: float
    words: list[dict]
    duration_ms: int
    tier: str  # "exact", "fuzzy", "semantic"
    is_sentence_final: bool = False


_openai_client = None


def _get_openai_client():
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI
        _openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    return _openai_client


def _get_text_embedding(text: str) -> list[float]:
    """Get OpenAI text embedding for semantic similarity search."""
    client = _get_openai_client()
    resp = client.embeddings.create(model="text-embedding-3-large", input=[text])
    return resp.data[0].embedding


def _get_namespace():
    tpuf = turbopuffer.Turbopuffer(
        api_key=os.environ["TURBOPUFFER_API_KEY"],
        region="gcp-us-central1",
    )
    return tpuf.namespace("notbumblebee")


def _normalize(text: str) -> str:
    return re.sub(r'[^\w\s]', '', text.lower()).strip()


_FUNCTION_WORDS = {
    "i", "a", "an", "the", "to", "is", "it", "in", "of", "and", "that", "this",
    "my", "me", "we", "he", "she", "you", "its", "was", "be", "am", "are", "do",
    "but", "or", "so", "if", "at", "on", "for", "with", "as", "by", "not", "no",
}


def _content_words(text: str) -> list[str]:
    return [w for w in _normalize(text).split() if w not in _FUNCTION_WORDS]


def _contiguous_overlap(phrase: str, transcript: str) -> float:
    """1.0 if phrase words appear as contiguous subsequence in transcript, else 0.0."""
    p_words = _normalize(phrase).split()
    t_words = _normalize(transcript).split()
    if not p_words:
        return 1.0
    for start in range(len(t_words) - len(p_words) + 1):
        if t_words[start:start + len(p_words)] == p_words:
            return 1.0
    return 0.0


def _ordered_overlap(phrase: str, transcript: str) -> float:
    """Fraction of phrase words found in order (not necessarily contiguous) in transcript."""
    p_words = _normalize(phrase).split()
    t_words = _normalize(transcript).split()
    if not p_words:
        return 1.0
    t_idx = 0
    matched = 0
    for pw in p_words:
        while t_idx < len(t_words):
            if t_words[t_idx] == pw:
                matched += 1
                t_idx += 1
                break
            t_idx += 1
    return matched / len(p_words)


def _find_best_span(phrase: str, words: list[dict]) -> tuple[list[dict], str, float]:
    """Find the best contiguous span of words in the clip matching the phrase."""
    phrase_tokens = _normalize(phrase).split()
    if not phrase_tokens or not words:
        return words, phrase, 0.0

    best_score = 0.0
    best_start = 0
    best_end = len(words)

    for start in range(len(words)):
        for end in range(start + 1, min(start + len(phrase_tokens) + 3, len(words) + 1)):
            window_tokens = [_normalize(w["text"]) for w in words[start:end]]
            overlap = sum(1 for t in phrase_tokens if t in window_tokens)
            length_penalty = len(phrase_tokens) / max(len(window_tokens), 1)
            score = (overlap / max(len(phrase_tokens), 1)) * min(length_penalty, 1.0)
            if score > best_score:
                best_score = score
                best_start = start
                best_end = end

    matched_words = words[best_start:best_end]
    matched_text = " ".join(w["text"] for w in matched_words)
    return matched_words, matched_text, best_score


def _check_sentence_final(matched_words, all_words):
    return (len(all_words) > 0 and len(matched_words) > 0
            and matched_words[-1].get("end") == all_words[-1].get("end")
            and matched_words[-1].get("text") == all_words[-1].get("text"))


def _rows_to_results(rows, phrase, tier, prefer_final=False):
    """Convert turbopuffer rows to SearchResult list."""
    results = []
    for r in rows:
        d = r.model_dump()
        transcript = d.get("transcript", "")
        all_words = json.loads(d.get("words_json", "[]"))
        matched_words, matched_text, span_score = _find_best_span(phrase, all_words)
        is_final = _check_sentence_final(matched_words, all_words)

        score = d.get("$dist", 0) * (0.5 + 0.5 * span_score)
        if prefer_final and is_final:
            score *= 1.5

        results.append(SearchResult(
            path=d.get("id", ""),
            transcript=matched_text,
            score=score,
            span_score=span_score,
            words=matched_words,
            duration_ms=d.get("duration_ms", 0),
            tier=tier,
            is_sentence_final=is_final,
        ))
    return results


def search_tiered(phrase: str, limit: int = 5, prefer_final: bool = False) -> list[SearchResult]:
    """Tiered search: exact BM25 → fuzzy BM25 → text embedding semantic.

    Each tier uses different turbopuffer capabilities:
    - Tier 1 (exact): BM25 full-text search, contiguous word match
    - Tier 2 (fuzzy): BM25 + attribute filtering (word_count), relaxed overlap
    - Tier 3 (semantic): CLAP vector ANN + attribute filtering
    """
    ns = _get_namespace()
    fetch = limit * 4 if prefer_final else limit * 2
    phrase_word_count = len(phrase.split())

    # === TIER 1: Exact BM25 match ===
    bm25_raw = ns.query(
        rank_by=("transcript", "BM25", phrase),
        limit=fetch,
        include_attributes=["transcript", "words_json", "duration_ms", "word_count"],
    )

    results = _rows_to_results(bm25_raw.rows, phrase, "exact", prefer_final)
    exact = [r for r in results if _contiguous_overlap(phrase, r.transcript) >= 1.0]
    if exact:
        exact.sort(key=lambda r: r.score, reverse=True)
        return exact[:limit]

    # === TIER 2: Fuzzy BM25 + attribute filtering ===
    # Use turbopuffer attribute filters to narrow by word count
    fuzzy_raw = ns.query(
        rank_by=("transcript", "BM25", phrase),
        limit=fetch,
        filters=("word_count", "Gte", max(1, phrase_word_count - 1)),
        include_attributes=["transcript", "words_json", "duration_ms", "word_count"],
    )

    results = _rows_to_results(fuzzy_raw.rows, phrase, "fuzzy", prefer_final)
    fuzzy = [r for r in results if _ordered_overlap(phrase, r.transcript) >= 0.8]
    if fuzzy:
        fuzzy.sort(key=lambda r: r.score, reverse=True)
        return fuzzy[:limit]

    # === TIER 3: Semantic CLAP vector search + attribute filtering ===
    text_vec = _get_text_embedding(phrase)
    clap_raw = ns.query(
        rank_by=("vector", "ANN", text_vec),
        limit=fetch,
        filters=("word_count", "Gte", 1),
        include_attributes=["transcript", "words_json", "duration_ms", "word_count"],
    )

    results = _rows_to_results(clap_raw.rows, phrase, "semantic", prefer_final)
    # For semantic, accept anything with reasonable span score
    semantic = [r for r in results if r.span_score >= 0.3]
    if semantic:
        semantic.sort(key=lambda r: r.score, reverse=True)
        return semantic[:limit]

    # Nothing found at any tier
    return []
