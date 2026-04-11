"""Semantic mode: search first, then have GPT pick the best clips from real candidates."""

import json
import os
import re
import time

from openai import OpenAI

from .assembler import load_clip
from .searcher import (
    _get_namespace,
    _get_text_embedding,
    _normalize,
    _find_best_span,
    _check_sentence_final,
    SearchResult,
)


def _search_candidates(message: str, limit: int = 30) -> list[dict]:
    """Cast a wide net: BM25 + CLAP search, return deduplicated candidates with transcripts."""
    ns = _get_namespace()

    # BM25 search on the full message
    bm25_raw = ns.query(
        rank_by=("transcript", "BM25", message),
        limit=limit,
        include_attributes=["transcript", "words_json", "duration_ms", "word_count"],
    )

    # Also BM25 on individual key phrases (split on common conjunctions)
    extra_queries = [p.strip() for p in re.split(r'\band\b|\bbut\b|\bbecause\b|,', message) if p.strip()]

    all_rows = list(bm25_raw.rows)
    for q in extra_queries:
        if q == message:
            continue
        res = ns.query(
            rank_by=("transcript", "BM25", q),
            limit=limit // 2,
            include_attributes=["transcript", "words_json", "duration_ms", "word_count"],
        )
        all_rows.extend(res.rows)

    # CLAP semantic search
    text_vec = _get_text_embedding(message)
    clap_raw = ns.query(
        rank_by=("vector", "ANN", text_vec),
        limit=limit,
        include_attributes=["transcript", "words_json", "duration_ms", "word_count"],
    )
    all_rows.extend(clap_raw.rows)

    # Deduplicate by ID, check volume
    seen = set()
    candidates = []
    for r in all_rows:
        d = r.model_dump()
        clip_id = d.get("id", "")
        if clip_id in seen:
            continue
        seen.add(clip_id)

        transcript = d.get("transcript", "").strip()
        if not transcript:
            continue

        # Quick volume check
        words_json = d.get("words_json", "[]")
        all_words = json.loads(words_json)
        try:
            audio = load_clip(clip_id, all_words)
            if audio.dBFS < -30:
                continue
        except Exception:
            continue

        candidates.append({
            "id": clip_id,
            "transcript": transcript,
            "words": all_words,
            "duration_ms": d.get("duration_ms", 0),
            "word_count": d.get("word_count", 0),
        })

    return candidates


def decompose_and_match_semantic(message: str) -> list[dict]:
    """Search first, then GPT picks the best clips from real candidates."""

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    # Step 1: Search turbopuffer for candidates
    print("  \033[36mScanning frequencies...\033[0m")
    t0 = time.time()
    candidates = _search_candidates(message, limit=30)
    print(f"  \033[32m\u2713\033[0m {len(candidates)} candidate clips ({time.time()-t0:.1f}s)\n")

    if not candidates:
        print("  \033[31m\u25cb\033[0m No clips found")
        return []

    # Step 2: Show candidates to GPT, let it pick
    print("  \033[36mChoosing best clips...\033[0m")
    t0 = time.time()

    # Build candidate list for GPT (numbered for easy reference)
    candidate_list = "\n".join(
        f'{i+1}. "{c["transcript"]}"'
        for i, c in enumerate(candidates[:40])
    )

    resp = client.chat.completions.create(
        model="gpt-5.4",
        messages=[
            {"role": "system", "content": """You are selecting movie clips for a Bumblebee-style voice that speaks through radio/movie clips.

Given a message and a list of available movie clip transcripts, pick 1-3 clips that BEST convey the intended meaning/emotion. The clips will be played in sequence.

Rules:
- Pick clips that a listener would understand as conveying the message
- Fewer clips is better (1 perfect clip > 3 mediocre ones)
- The clips don't need the exact words, just the right feeling/meaning
- Be creative: indirect expressions count (e.g. "I dare you" conveys "I'm not afraid")
- You MUST pick at least 1 clip. Always find the best available option.

Output ONLY a JSON array of clip numbers, e.g. [3] or [5, 12]"""},
            {"role": "user", "content": f'Message: "{message}"\n\nAvailable clips:\n{candidate_list}'},
        ],
        temperature=0.3,
    )

    pick_text = resp.choices[0].message.content.strip()
    if pick_text.startswith("```"):
        pick_text = pick_text.split("```")[1]
        if pick_text.startswith("json"):
            pick_text = pick_text[4:]
        pick_text = pick_text.strip()

    try:
        picks = json.loads(pick_text)
    except json.JSONDecodeError:
        picks = []

    print(f"  \033[32m\u2713\033[0m GPT picked {len(picks)} clip(s) ({time.time()-t0:.1f}s)\n")

    # Step 3: Build clips from GPT's picks
    clips = []
    for pick_num in picks:
        idx = pick_num - 1  # 1-indexed to 0-indexed
        if idx < 0 or idx >= len(candidates):
            continue

        c = candidates[idx]
        audio = load_clip(c["id"], c["words"])
        print(f"  \033[32m\u2713\033[0m \"{c['transcript']}\"")
        clips.append({
            "phrase": message,
            "audio": audio,
            "source": "exact",
            "clip_path": c["id"],
            "transcript": c["transcript"],
            "score": 1.0,
        })

    # Step 4: If GPT picked nothing, just use the first candidate
    if not clips and candidates:
        c = candidates[0]
        audio = load_clip(c["id"], c["words"])
        print(f"  \033[33m\u25cb\033[0m fallback: \"{c['transcript']}\"")
        clips.append({
            "phrase": message,
            "audio": audio,
            "source": "fuzzy",
            "clip_path": c["id"],
            "transcript": c["transcript"],
            "score": 0.5,
        })

    return clips
