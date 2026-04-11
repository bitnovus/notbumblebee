"""Semantic mode: find the best movie clips that convey the meaning,
like how Bumblebee actually speaks in the films."""

import json
import os
import re
import time

from openai import OpenAI

from .assembler import load_clip
from .backfill import generate_backfill
from .searcher import (
    search_tiered,
    _get_namespace,
    _get_text_embedding,
    _normalize,
    _find_best_span,
    _check_sentence_final,
    SearchResult,
)

SYSTEM_PROMPT = """You are helping a Bumblebee-style movie clip assembler. Bumblebee from Transformers speaks by playing movie/radio clips that convey his meaning -- not by reconstructing exact words.

Given a message, break it into 1-3 emotional beats. For each beat, suggest 5-6 alternative movie dialogue phrases that a character might say to express the same feeling. Think iconic, dramatic, emotional movie lines.

Important:
- Fewer beats is better. 1 beat for simple messages, 2-3 for complex ones.
- Each query should be a COMPLETE thought (4-8 words), not fragments
- Include both literal and creative/simplified alternatives
- Vary the phrasing: some close to original words, some shorter/simpler, some dramatic
- Think about what a movie CHARACTER would say -- short punchy lines work best
- Include common movie-dialogue versions (e.g. "get out of here" not just "get out of my house")

JSON format:
[
  {"beat": "anger", "intent": "demanding someone leave", "queries": ["get out of here", "get out of my house", "leave me alone", "I want you out of here", "don't ever come back"]}
]

Output ONLY the JSON array."""


def _search_best_clip(queries: list[str]):
    """Search with multiple query variations across all tiers, return the best clip."""
    candidates = []

    for query in queries:
        results = search_tiered(query, limit=8, prefer_final=False)
        q_words = set(_normalize(query).split())

        for r in results:
            # Check volume
            try:
                audio = load_clip(r.path, r.words)
                if audio.dBFS < -30:
                    continue
            except Exception:
                continue

            # Score by: tier quality + transcript overlap with query
            t_words = set(_normalize(r.transcript).split())
            overlap = len(q_words & t_words) / max(len(q_words), 1)

            tier_bonus = {"exact": 8.0, "fuzzy": 3.0, "semantic": 1.0}.get(r.tier, 0)
            # Prefer longer clips (more words = more satisfying, like real Bumblebee)
            word_count = len(r.transcript.split())
            length_bonus = min(word_count / 3, 2.0)
            # Penalize very short clips (< 3 words) -- they don't feel like Bumblebee
            if word_count < 3:
                length_bonus -= 1.0

            combined = overlap * 3 + tier_bonus + length_bonus + r.span_score * 2
            candidates.append((r, combined, query, audio))

    if not candidates:
        return None, None

    candidates.sort(key=lambda x: x[1], reverse=True)
    best_result, best_score, best_query, best_audio = candidates[0]
    return best_result, best_audio


def decompose_and_match_semantic(message: str) -> list[dict]:
    """Semantic decomposition: find clips that convey the meaning/emotion.
    Aims for 1-3 longer clips, like how Bumblebee actually speaks."""

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    print("  \033[36mAnalyzing intent...\033[0m")
    t0 = time.time()

    resp = client.chat.completions.create(
        model="gpt-5.4",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ],
        temperature=0.5,
    )

    text = resp.choices[0].message.content.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()

    try:
        beats = json.loads(text)
    except json.JSONDecodeError:
        beats = [{"beat": "message", "intent": message, "queries": [message]}]

    print(f"  \033[32m\u2713\033[0m {len(beats)} beat{'s' if len(beats) != 1 else ''} ({time.time()-t0:.1f}s)\n")

    for beat in beats:
        print(f"  \033[2m[{beat.get('beat', '?')}] {beat.get('intent', '?')}\033[0m")
        for q in beat.get("queries", []):
            print(f"    \033[2m\"{q}\"\033[0m")
    print()

    clips = []
    print("  \033[36mScanning frequencies...\033[0m")

    for i, beat in enumerate(beats):
        queries = beat.get("queries", [])
        intent = beat.get("intent", "")
        if intent and intent not in queries:
            queries.append(intent)

        t0 = time.time()
        best_result, best_audio = _search_best_clip(queries)
        elapsed = time.time() - t0

        if best_result and best_audio:
            tier_colors = {"exact": "\033[32m", "fuzzy": "\033[33m", "semantic": "\033[34m"}
            tc = tier_colors.get(best_result.tier, "\033[32m")
            print(
                f"  {tc}\u2713\033[0m [{beat.get('beat', '?')}] "
                f"\u2192 \"{best_result.transcript}\" "
                f"[{best_result.tier}] [{elapsed:.1f}s]"
            )
            clips.append({
                "phrase": intent,
                "audio": best_audio,
                "source": best_result.tier,
                "clip_path": best_result.path,
                "transcript": best_result.transcript,
                "score": best_result.score,
            })
        else:
            # Backfill with TTS using the first query as most natural phrasing
            fallback = queries[0] if queries else intent
            print(f"  \033[31m\u25cb\033[0m [{beat.get('beat', '?')}] \u2192 TTS [{elapsed:.1f}s]")
            t0 = time.time()
            audio = generate_backfill(fallback)
            print(f"    \033[32m\u2713\033[0m ElevenLabs TTS ({time.time()-t0:.1f}s)")
            clips.append({
                "phrase": intent,
                "audio": audio,
                "source": "backfill",
                "clip_path": None,
                "transcript": fallback,
                "score": 0,
            })

    # QA: transcribe output and verify it conveys the intended meaning
    # If a clip doesn't make sense, replace with TTS backfill
    print(f"\n  \033[36mQA check...\033[0m")
    assembled_transcripts = [c["transcript"] for c in clips]
    combined = " / ".join(assembled_transcripts)

    qa_resp = client.chat.completions.create(
        model="gpt-5.4",
        messages=[
            {"role": "system", "content": "You verify if assembled movie clips convey the intended message. For each clip, answer YES if it reasonably conveys the intended meaning, or NO if it's nonsensical or unrelated. Output ONLY a JSON array of booleans, one per clip."},
            {"role": "user", "content": f"Intended message: \"{message}\"\n\nClips found:\n" + "\n".join(f"{i+1}. [{beats[i].get('beat', '?')}] \"{c['transcript']}\"" for i, c in enumerate(clips))},
        ],
        temperature=0,
    )

    qa_text = qa_resp.choices[0].message.content.strip()
    if qa_text.startswith("```"):
        qa_text = qa_text.split("```")[1]
        if qa_text.startswith("json"):
            qa_text = qa_text[4:]
        qa_text = qa_text.strip()

    try:
        qa_results = json.loads(qa_text)
    except json.JSONDecodeError:
        qa_results = [True] * len(clips)

    for i, (ok, clip) in enumerate(zip(qa_results, clips)):
        if ok:
            print(f"  \033[32m\u2713\033[0m \"{clip['transcript']}\" makes sense")
        else:
            print(f"  \033[31m\u2717\033[0m \"{clip['transcript']}\" doesn't convey intent, replacing...")
            beat = beats[i] if i < len(beats) else {}
            fallback = beat.get("queries", [message])[0]
            t0 = time.time()
            audio = generate_backfill(fallback)
            clips[i] = {
                "phrase": clip["phrase"],
                "audio": audio,
                "source": "backfill",
                "clip_path": None,
                "transcript": fallback,
                "score": 0,
            }
            print(f"    \033[32m\u2713\033[0m TTS: \"{fallback}\" ({time.time()-t0:.1f}s)")

    return clips
