"""Greedy decomposition driven by what clips the dataset actually has,
prioritizing emotional-impact words for clip coverage."""

import re
import time

from .searcher import search_tiered, _normalize, _contiguous_overlap, _ordered_overlap

# Minimum span score to accept a clip match
SPAN_THRESHOLD = 0.6

# Max words to attempt in a single search window
MAX_WINDOW = 8

# Minimum ordered word overlap to accept (1.0 = every word must match)
MIN_OVERLAP = 1.0

# Function words we don't count for overlap
_FUNCTION_WORDS = {
    "i", "a", "an", "the", "to", "is", "it", "in", "of", "and", "that", "this",
    "my", "me", "we", "he", "she", "you", "its", "was", "be", "am", "are", "do",
    "but", "or", "so", "if", "at", "on", "for", "with", "as", "by", "not", "no",
}


def _content_words(text: str) -> list[str]:
    return [w for w in _normalize(text).split() if w not in _FUNCTION_WORDS]


def _ordered_overlap(phrase: str, transcript: str) -> float:
    """Check if phrase words appear as a contiguous sequence in transcript.
    Returns 1.0 if all words appear consecutively, 0.0 otherwise."""
    p_words = _normalize(phrase).split()
    t_words = _normalize(transcript).split()
    if not p_words:
        return 1.0

    # Look for p_words as a contiguous subsequence in t_words
    for start in range(len(t_words) - len(p_words) + 1):
        if t_words[start:start + len(p_words)] == p_words:
            return 1.0

    return 0.0


def _is_likely_singing(result) -> bool:
    """Reject clips that are likely singing -- very few words for their duration.
    Uses the matched word span timestamps, not the full clip duration."""
    words = result.words
    if not words or len(words) < 1:
        return False
    start = words[0].get("start", 0)
    end = words[-1].get("end", 0)
    span_sec = end - start if end > start else 0
    if span_sec <= 0:
        return False
    wps = len(words) / span_sec
    # Normal speech ~2-4 wps. Singing < 1.2 wps (drawn-out syllables).
    return wps < 1.2


def _is_too_quiet(result) -> bool:
    """Reject clips where the matched span is too quiet to be useful."""
    from .assembler import load_clip, DATASET_DIR
    try:
        audio = load_clip(result.path, result.words)
        return audio.dBFS < -30
    except Exception:
        return False


def _try_match(phrase: str, prefer_final: bool = False, allow_semantic: bool = False) -> dict | None:
    """Try to find a good clip using tiered search. Returns match dict or None.

    By default only accepts exact/fuzzy matches (Tier 1-2).
    Set allow_semantic=True to also accept CLAP vector matches (Tier 3).
    """
    results = search_tiered(phrase, limit=10 if prefer_final else 5, prefer_final=prefer_final)
    for r in results:
        if _is_likely_singing(r) or _is_too_quiet(r):
            continue
        if r.tier == "semantic" and not allow_semantic:
            continue
        return {"result": r, "overlap": 1.0 if r.tier == "exact" else 0.8}
    return None


def decompose_and_match(message: str) -> list[dict]:
    """Greedy left-to-right bin packing with emotional-impact awareness.

    1. Score each word for "emotional impact" (content words > function words)
    2. Greedily find longest clip matches, but allow single-word clips for
       high-impact words (nouns, verbs, adjectives)
    3. Batch consecutive unmatched words into TTS backfill
    """
    from .assembler import load_clip
    from .backfill import generate_backfill

    # Detect sentence tone for TTS backfill
    stripped = message.strip()
    is_question = (
        stripped.endswith("?")
        or stripped.lower().startswith(("what", "who", "why", "how", "where", "when", "is ", "are ", "do ", "can ", "could "))
    )

    words = message.split()
    n = len(words)

    # Tag which words are "high impact" (content words worth using a clip for)
    impact = []
    for w in words:
        impact.append(_normalize(w) not in _FUNCTION_WORDS)

    # Greedy left-to-right: try longest window first, shrink
    pos = 0
    clips = []

    while pos < n:
        best_match = None
        best_end = pos + 1

        # Try windows from longest to shortest (min 1 word)
        min_window = 1 if impact[pos] else 2  # allow single-word clips for impact words
        for end in range(min(pos + MAX_WINDOW, n), pos + min_window - 1, -1):
            phrase = " ".join(words[pos:end])
            is_last = (end == n)  # this window reaches the end of the message
            match = _try_match(phrase, prefer_final=is_last)
            if match:
                # For the last phrase, only accept sentence-final clips
                # so the output has natural falling intonation
                if is_last and not match["result"].is_sentence_final:
                    continue  # skip mid-sentence clips for the ending
                best_match = match
                best_end = end
                break

        if best_match:
            phrase = " ".join(words[pos:best_end])
            r = best_match["result"]
            audio = load_clip(r.path, r.words)
            tier_colors = {"exact": "\033[32m", "fuzzy": "\033[33m", "semantic": "\033[34m"}
            tc = tier_colors.get(r.tier, "\033[32m")
            final_tag = " \u23f9" if r.is_sentence_final else ""
            print(
                f"  {tc}\u2713\033[0m \"{phrase}\" "
                f"\u2192 \"{r.transcript}\" "
                f"[{r.tier}]{final_tag}"
            )
            clips.append({
                "phrase": phrase,
                "audio": audio,
                "source": r.tier,  # "exact", "fuzzy", or "semantic"
                "clip_path": r.path,
                "transcript": r.transcript,
                "score": r.score,
            })
            pos = best_end
        else:
            # No clip match. Accumulate words until next clip-matchable position.
            backfill_start = pos
            pos += 1

            while pos < n:
                # Can a multi-word or impact-word clip start here?
                min_w = 1 if impact[pos] else 2
                found = False
                for end in range(min(pos + MAX_WINDOW, n), pos + min_w - 1, -1):
                    peek = " ".join(words[pos:end])
                    if _try_match(peek):
                        found = True
                        break
                if found:
                    break
                pos += 1

            backfill_phrase = " ".join(words[backfill_start:pos])

            # Tier 3: try semantic CLAP match before TTS backfill
            is_last_segment = (pos >= n)
            semantic_match = _try_match(backfill_phrase, prefer_final=is_last_segment, allow_semantic=True)
            if semantic_match and not (is_last_segment and not semantic_match["result"].is_sentence_final):
                r = semantic_match["result"]
                audio = load_clip(r.path, r.words)
                print(
                    f"  \033[34m\u2713\033[0m \"{backfill_phrase}\" "
                    f"\u2192 \"{r.transcript}\" [{r.tier}]"
                )
                clips.append({
                    "phrase": backfill_phrase,
                    "audio": audio,
                    "source": r.tier,
                    "clip_path": r.path,
                    "transcript": r.transcript,
                    "score": r.score,
                })
            else:
                # Tier 4: TTS backfill
                tts_phrase = backfill_phrase
                if is_last_segment and is_question:
                    tts_phrase = backfill_phrase + "?"
                elif is_last_segment:
                    tts_phrase = backfill_phrase + "."
                t0 = time.time()
                audio = generate_backfill(tts_phrase)
                print(
                    f"  \033[31m\u25cb\033[0m \"{backfill_phrase}\" "
                    f"\u2192 TTS ({time.time()-t0:.1f}s)"
                )
                clips.append({
                    "phrase": backfill_phrase,
                    "audio": audio,
                    "source": "backfill",
                    "clip_path": None,
                    "transcript": backfill_phrase,
                    "score": 0,
                })

    return clips
