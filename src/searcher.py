"""Hybrid search against turbopuffer: BM25 on transcripts + CLAP vector ANN."""

import json
import os
from dataclasses import dataclass

import numpy as np
import turbopuffer


@dataclass
class SearchResult:
    path: str
    transcript: str
    score: float
    span_score: float  # 0-1, how well the best word span matches the query phrase
    words: list[dict]
    duration_ms: int
    source: str  # "bm25", "clap", or "hybrid"
    is_sentence_final: bool = False  # True if matched span ends at the clip's last word


# Lazy-loaded CLAP model singleton
_clap_model = None


def _get_clap_model():
    global _clap_model
    if _clap_model is None:
        from laion_clap import CLAP_Module
        _clap_model = CLAP_Module(enable_fusion=False)
        _clap_model.load_ckpt()
    return _clap_model


def _get_text_embedding(text: str) -> list[float]:
    """Get CLAP text embedding for a search phrase."""
    model = _get_clap_model()
    emb = model.get_text_embedding([text], use_tensor=False)
    return emb[0].tolist()


def _get_namespace():
    tpuf = turbopuffer.Turbopuffer(
        api_key=os.environ["TURBOPUFFER_API_KEY"],
        region="gcp-us-central1",
    )
    return tpuf.namespace("notbumblebee")


def _reciprocal_rank_fusion(
    bm25_results: list[dict], clap_results: list[dict], k: int = 60
) -> list[dict]:
    """Combine BM25 and CLAP results using reciprocal rank fusion."""
    scores = {}
    all_items = {}

    for rank, item in enumerate(bm25_results):
        path = item["id"]
        scores[path] = scores.get(path, 0) + 1.0 / (k + rank + 1)
        all_items[path] = item

    for rank, item in enumerate(clap_results):
        path = item["id"]
        scores[path] = scores.get(path, 0) + 1.0 / (k + rank + 1)
        all_items[path] = item

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    results = []
    for path, score in ranked:
        item = all_items[path]
        item["rrf_score"] = score
        results.append(item)

    return results


def _normalize(text: str) -> str:
    """Lowercase and strip punctuation for fuzzy matching."""
    import re
    return re.sub(r'[^\w\s]', '', text.lower()).strip()


_FUNCTION_WORDS = {
    "i", "a", "an", "the", "to", "is", "it", "in", "of", "and", "that", "this",
    "my", "me", "we", "he", "she", "you", "its", "was", "be", "am", "are", "do",
    "but", "or", "so", "if", "at", "on", "for", "with", "as", "by", "not", "no",
}


def _content_words(text: str) -> list[str]:
    """Extract content words (non-function words) from text."""
    return [w for w in _normalize(text).split() if w not in _FUNCTION_WORDS]


def _find_best_span(phrase: str, words: list[dict]) -> tuple[list[dict], str, float]:
    """Find the best contiguous span of words in the clip that matches the phrase.

    Returns (matched_words, matched_text, overlap_score).
    """
    phrase_tokens = _normalize(phrase).split()
    if not phrase_tokens or not words:
        return words, phrase, 0.0

    best_score = 0.0
    best_start = 0
    best_end = len(words)

    # Try every contiguous window of words
    for start in range(len(words)):
        for end in range(start + 1, min(start + len(phrase_tokens) + 3, len(words) + 1)):
            window_tokens = [_normalize(w["text"]) for w in words[start:end]]
            # Count how many phrase tokens appear in the window
            overlap = sum(1 for t in phrase_tokens if t in window_tokens)
            # Penalize windows that are much longer than the phrase
            length_penalty = len(phrase_tokens) / max(len(window_tokens), 1)
            score = (overlap / max(len(phrase_tokens), 1)) * min(length_penalty, 1.0)

            if score > best_score:
                best_score = score
                best_start = start
                best_end = end

    matched_words = words[best_start:best_end]
    matched_text = " ".join(w["text"] for w in matched_words)
    return matched_words, matched_text, best_score


def search(phrase: str, limit: int = 5, prefer_final: bool = False) -> list[SearchResult]:
    """Hybrid search for a phrase: BM25 on transcript + CLAP vector ANN.

    If prefer_final=True, boost results where the matched span ends at the
    last word of the clip (natural sentence-ending intonation).
    """
    ns = _get_namespace()

    fetch = limit * 4 if prefer_final else limit * 2

    # BM25 search
    bm25_raw = ns.query(
        rank_by=("transcript", "BM25", phrase),
        limit=fetch,
        include_attributes=["transcript", "words_json", "duration_ms", "word_count"],
    )

    # CLAP vector search
    text_vec = _get_text_embedding(phrase)
    clap_raw = ns.query(
        rank_by=("vector", "ANN", text_vec),
        limit=fetch,
        include_attributes=["transcript", "words_json", "duration_ms", "word_count"],
    )

    # Convert to dicts for RRF
    def to_dict(row):
        d = row.model_dump()
        return {
            "id": d.get("id", ""),
            "transcript": d.get("transcript", ""),
            "words_json": d.get("words_json", "[]"),
            "duration_ms": d.get("duration_ms", 0),
            "dist": d.get("$dist", 0),
        }

    bm25_dicts = [to_dict(r) for r in bm25_raw.rows]
    clap_dicts = [to_dict(r) for r in clap_raw.rows]

    # Reciprocal rank fusion
    fused = _reciprocal_rank_fusion(bm25_dicts, clap_dicts)

    # For each result, find the best matching word span within the clip
    results = []
    for item in fused[:fetch]:
        all_words = json.loads(item.get("words_json", "[]"))
        matched_words, matched_text, span_score = _find_best_span(phrase, all_words)

        # Check if matched span ends at the clip's last word
        is_final = (len(all_words) > 0 and len(matched_words) > 0
                     and matched_words[-1].get("end") == all_words[-1].get("end")
                     and matched_words[-1].get("text") == all_words[-1].get("text"))

        score = item.get("rrf_score", 0) * (0.5 + 0.5 * span_score)
        if prefer_final and is_final:
            score *= 1.5  # boost sentence-final clips

        results.append(SearchResult(
            path=item["id"],
            transcript=matched_text,
            score=score,
            span_score=span_score,
            words=matched_words,
            duration_ms=item.get("duration_ms", 0),
            source="hybrid",
            is_sentence_final=is_final,
        ))

    # Re-sort by adjusted score and return top results
    results.sort(key=lambda r: r.score, reverse=True)
    return results[:limit]
