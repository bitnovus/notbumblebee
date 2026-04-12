"""Semantic mode: search first, then Claude picks the best clips from real candidates."""

import json
import os
import re
import time

import anthropic

from .assembler import load_clip


def _llm(client, system: str, user: str, model: str = "claude-sonnet-4-6") -> str:
    """Call Claude with adaptive thinking and return the text response."""
    resp = client.messages.create(
        model=model,
        max_tokens=4096,
        thinking={"type": "adaptive"},
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    # Return the last text block (thinking blocks come first)
    for block in reversed(resp.content):
        if block.type == "text":
            return block.text.strip()
    return ""


def _extract_json(text: str):
    """Extract a JSON array from text that may contain prose around it."""
    # Try code block first
    if "```" in text:
        block = text.split("```")[1]
        if block.startswith("json"):
            block = block[4:]
        block = block.strip()
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            pass

    # Try to find the LAST JSON array in the text (Claude puts final answer last)
    matches = list(re.finditer(r'\[[\d,\s]*\]', text))
    if matches:
        try:
            return json.loads(matches[-1].group())
        except json.JSONDecodeError:
            pass

    # Direct parse as last resort
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return []
from .searcher import (
    _get_namespace,
    _get_text_embedding,
    _normalize,
    _find_best_span,
    _check_sentence_final,
    SearchResult,
)



def _split_at_pauses(words: list[dict], pause_ms: int = 250) -> list[list[dict]]:
    """Split a word list into segments at natural pauses (gaps > pause_ms).

    Returns list of segments, each a list of word dicts.
    Also returns the full word list as the first segment (so GPT can pick the whole clip).
    """
    if not words:
        return []

    segments = []
    # Always include the full clip as an option
    if len(words) >= 2:
        segments.append(words)

    # Find pause points and split
    current_seg = [words[0]]
    for i in range(1, len(words)):
        prev_end = words[i-1].get("end", 0)
        prev_text = words[i-1].get("text", "")
        curr_start = words[i].get("start", 0)
        gap_ms = (curr_start - prev_end) * 1000

        # Split on time gap OR sentence-ending punctuation
        is_sentence_end = prev_text.rstrip().endswith((".", "!", "?", '."', '!"', '?"'))
        if (gap_ms > pause_ms or is_sentence_end) and len(current_seg) >= 2:
            segments.append(current_seg)
            current_seg = [words[i]]
        else:
            current_seg.append(words[i])

    if len(current_seg) >= 2:
        segments.append(current_seg)

    return segments


def _concept_decompose(message: str, client) -> list[str]:
    """Use Claude to split a message into 1-3 searchable concepts."""
    text = _llm(client,
        system="""Split this message into 2-3 search queries for a movie clip database. Each query targets a DIFFERENT aspect of the message -- the action, the subject, the emotion, etc.

ALWAYS split into at least 2 concepts, even for short messages. One concept should cover the verb/action, another should cover the key noun/subject.

Examples:
"Take us to your leaders" → ["take us there", "leader president boss"]
"Take us to the president" → ["take us there", "president white house"]
"I love you but I have to go" → ["I love you", "I have to leave"]
"We are aliens from outer space" → ["we are not from here", "aliens outer space"]
"Stop lying to me" → ["stop lying", "tell me the truth"]

Output ONLY a JSON array of strings.""",
        user=message,
    )
    concepts = _extract_json(text)
    if isinstance(concepts, list) and concepts and all(isinstance(c, str) for c in concepts):
        return concepts
    return [message]


def _hybrid_search(query: str, ns, limit: int = 30):
    """Single hybrid search: BM25 + ANN via turbopuffer multi_query with RRF."""
    text_vec = _get_text_embedding(query)
    attrs = ["transcript", "words_json", "duration_ms", "word_count"]

    response = ns.multi_query(queries=[
        {"rank_by": ("transcript", "BM25", query), "limit": limit, "include_attributes": attrs},
        {"rank_by": ("vector", "ANN", text_vec), "limit": limit, "include_attributes": attrs},
    ])

    scores = {}
    row_map = {}
    k = 60
    for rank, r in enumerate(response.results[0].rows):
        rid = r.model_dump().get("id", "")
        scores[rid] = scores.get(rid, 0) + 1.0 / (k + rank + 1)
        row_map[rid] = r
    for rank, r in enumerate(response.results[1].rows):
        rid = r.model_dump().get("id", "")
        scores[rid] = scores.get(rid, 0) + 1.0 / (k + rank + 1)
        row_map[rid] = r

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [row_map[rid] for rid, _ in ranked]


def _search_candidates(message: str, limit: int = 30, client=None, full_clips: bool = False) -> list[dict]:
    """RAG-style search: decompose into concepts, search each, merge candidates.

    If full_clips=True, skip pause segmentation and return whole clips (better for lo-fi).
    """
    ns = _get_namespace()

    # Step 1: Concept decomposition
    if client:
        concepts = _concept_decompose(message, client)
    else:
        concepts = [message]

    # Step 2: Hybrid search per concept -- interleave results to ensure each concept
    # gets fair representation in the final candidate list
    print(f"  \033[2mConcepts: {concepts}\033[0m")
    per_concept_rows = []
    for concept in concepts:
        rows = _hybrid_search(concept, ns, limit=limit)
        per_concept_rows.append(rows)

    # Interleave: take turns from each concept so both are represented
    all_rows = []
    max_len = max(len(r) for r in per_concept_rows) if per_concept_rows else 0
    for i in range(max_len):
        for rows in per_concept_rows:
            if i < len(rows):
                all_rows.append(rows[i])

    # Also search the full message for broader coverage
    if len(concepts) > 1:
        all_rows.extend(_hybrid_search(message, ns, limit=limit))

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

        words_json = d.get("words_json", "[]")
        all_words = json.loads(words_json)

        if full_clips:
            # Use the whole clip -- better for lo-fi atmospheric texture
            seg_text = transcript
            try:
                seg_audio = load_clip(clip_id, all_words)
                if seg_audio.dBFS < -35:
                    continue
            except Exception:
                continue
            candidates.append({
                "id": clip_id,
                "transcript": seg_text,
                "words": all_words,
                "duration_ms": d.get("duration_ms", 0),
                "word_count": len(all_words),
            })
        else:
            # Split clip into segments at natural pauses (>100ms gap) or sentence boundaries
            segments = _split_at_pauses(all_words, pause_ms=100)
            for seg_words in segments:
                seg_text = " ".join(w["text"] for w in seg_words).strip()
                if not seg_text or len(seg_words) < 2:
                    continue
                # Volume check on this segment
                try:
                    seg_audio = load_clip(clip_id, seg_words)
                    if seg_audio.dBFS < -35:
                        continue
                except Exception:
                    continue
                seg_key = seg_text.lower().strip()
                if seg_key not in seen:
                    seen.add(seg_key)
                    candidates.append({
                        "id": clip_id,
                        "transcript": seg_text,
                        "words": seg_words,
                        "duration_ms": d.get("duration_ms", 0),
                        "word_count": len(seg_words),
                    })

    return candidates


def _fuse_from_candidates(message: str, candidates: list[dict], client) -> list[dict] | None:
    """Last resort: ask GPT to pick 2-4 clip segments that together
    reconstruct the message, like assembling a ransom note from magazine clippings."""

    candidate_list = "\n".join(
        f'{i+1}. "{c["transcript"]}"'
        for i, c in enumerate(candidates[:60])
    )

    pick_text = _llm(client,
        system="""You are assembling a message by fusing multiple movie clip segments together, like a ransom note from movie dialogue.

Pick 2-5 clips that, when played in sequence, reconstruct the intended message as closely as possible. The clips should cover different PARTS of the message -- each clip handles a few words.

The listener should be able to understand the full message from the sequence of clips.
If this is impossible with the available clips, output [].

Output ONLY a JSON array of clip numbers in the order they should play.""",
        user=f'Message to reconstruct: "{message}"\n\nAvailable clip segments:\n{candidate_list}',
    )
    picks = _extract_json(pick_text)
    if not picks:
        return None

    clips = []
    for pick_num in picks:
        idx = pick_num - 1
        if idx < 0 or idx >= len(candidates):
            continue
        c = candidates[idx]
        audio = load_clip(c["id"], c["words"])
        print(f"  \033[36m\u2713\033[0m fuse: \"{c['transcript']}\"")
        clips.append({
            "phrase": message,
            "audio": audio,
            "source": "fuzzy",
            "clip_path": c["id"],
            "transcript": c["transcript"],
            "score": 0.5,
        })

    return clips if clips else None


def decompose_and_match_semantic(message: str, full_clips: bool = False, lofi: bool = False) -> list[dict]:
    """Search first, then GPT picks the best clips from real candidates."""

    client = anthropic.Anthropic(api_key=os.environ.get("CLAUDE_API_KEY"))

    # Step 1: Concept decomposition + hybrid search per concept
    print("  \033[36mDecomposing & scanning...\033[0m")
    t0 = time.time()
    candidates = _search_candidates(message, limit=30, client=client, full_clips=full_clips)
    print(f"  \033[32m\u2713\033[0m {len(candidates)} candidate clips ({time.time()-t0:.1f}s)\n")

    if not candidates:
        print("  \033[31m\u25cb\033[0m No clips found")
        return []

    # Step 2: Show candidates to GPT, let it pick
    # Stash candidates for API to return (and stream early via log)
    decompose_and_match_semantic._last_candidates = candidates

    # Emit candidates as a special log line for the frontend to parse
    print(f"__CANDIDATES__{json.dumps([{'transcript': c['transcript'], 'word_count': c['word_count']} for c in candidates])}")

    print(f"  \033[36mChoosing best clips from {len(candidates)} candidates...\033[0m")
    t0 = time.time()

    # Build candidate list for GPT (numbered for easy reference)
    candidate_list = "\n".join(
        f'{i+1}. "{c["transcript"]}"'
        for i, c in enumerate(candidates)
    )

    if lofi:
        pick_system = """You are selecting a movie dialogue sample to layer over a lo-fi hip hop track.

The user described a MOOD or VIBE. Pick 1 clip that would sound evocative and atmospheric as a spoken sample over chill lo-fi music. The clip should MATCH THE MOOD -- it should feel like it belongs in that emotional space.

What makes a great lo-fi dialogue sample:
- Emotional resonance with the described mood
- Poetic, reflective, or introspective phrasing
- Something that sounds like a memory surfacing
- Lines about feelings, moments, places, relationships, time passing

What to AVOID:
- Violent, aggressive, or jarring content (unless the mood calls for it)
- Generic filler dialogue with no emotional weight
- Comedy punchlines or joke setups
- Clips that clash with the mood (e.g. "kill him" for "rainy afternoon")

Pick exactly 1 clip. Output ONLY a JSON array with one number, e.g. [3]"""
    else:
        pick_system = """You are selecting movie clips for a Bumblebee-style voice that speaks through radio/movie clips.

Given a message and a list of available movie clip transcripts, pick 1-3 clips that BEST convey the intended meaning/emotion. The clips will be played in sequence.

Think like Bumblebee from Transformers -- he plays radio/movie clips that FEEL right even when the words don't literally match. The audience understands through tone, context, and creative connection.

Examples of great Bumblebee-style picks:
- "I'm not afraid of you" → "And I'm not just gonna roll over" (defiance vibe)
- "I like pancakes" → "I like ice cream a whole lot" (enjoying food vibe)
- "Get out of here" → "We command you to depart and go!" (dramatic command)
- "Take us to your leaders" → "Lead the way" (directive + authority)
- "I love you" → "You mean everything to me" (deep feeling, not exact words)

Rules:
- Pick clips that FEEL right -- thematic, emotional, or tonal match
- If the message has multiple ideas, use 2 clips to cover both. One clip per concept is ideal.
- Creative indirect connections are ENCOURAGED
- AVOID clips that negate the message ("not afraid" ≠ "we are afraid")
- You MUST pick at least 1. There is ALWAYS a best option. Never return [].
- Avoid vulgar clips unless the original message is also vulgar.
Output ONLY a JSON array of clip numbers, e.g. [3] or [5, 12]"""

    pick_text = _llm(client,
        system=pick_system,
        user=f'{"Mood/vibe" if lofi else "Message"}: "{message}"\n\nAvailable clips:\n{candidate_list}',
    )
    picks = _extract_json(pick_text)
    print(f"  \033[32m\u2713\033[0m picked {len(picks)} clip(s) ({time.time()-t0:.1f}s)\n")

    # Step 3: Build clips from GPT's picks (full clips, no trimming)
    clips = []
    for pick_num in picks:
        idx = pick_num - 1
        if idx < 0 or idx >= len(candidates):
            continue

        c = candidates[idx]
        audio = load_clip(c["id"], c["words"])  # trimmed to segment pause boundary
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
        audio = load_clip(c["id"], c["words"])  # trimmed to segment pause boundary
        print(f"  \033[33m\u25cb\033[0m fallback: \"{c['transcript']}\"")
        clips.append({
            "phrase": message,
            "audio": audio,
            "source": "fuzzy",
            "clip_path": c["id"],
            "transcript": c["transcript"],
            "score": 0.5,
        })

    # Step 5: QA -- verify the known transcripts convey the meaning (no re-transcription needed)
    if clips:
        print(f"\n  \033[36mQA check...\033[0m")
        t0 = time.time()
        combined_transcript = " / ".join(c["transcript"] for c in clips)
        print(f"  \033[2mSelected: \"{combined_transcript}\"\033[0m")

        verdict = _llm(client,
            system="You verify if selected movie clips convey the intended message for a Bumblebee-style voice. Answer YES if the clips express a similar emotion, feeling, or general idea -- even loosely. Only answer NO if the clips are completely nonsensical gibberish with zero thematic connection. Be generous -- Bumblebee communicates through vibes, not exact meaning. Output ONLY 'YES' or 'NO'.",
            user=f'Intended: "{message}"\nSelected clips: "{combined_transcript}"',
        ).upper()
        print(f"  ({time.time()-t0:.1f}s)")

        if "YES" in verdict:
            print(f"  \033[32m\u2713\033[0m QA passed")
        else:
            print(f"  \033[31m\u2717\033[0m QA failed -- re-picking...")

            # Remove bad picks from candidates and ask GPT to try again
            bad_ids = {c["clip_path"] for c in clips}
            remaining = [c for c in candidates if c["id"] not in bad_ids]

            if remaining:
                candidate_list2 = "\n".join(
                    f'{i+1}. "{c["transcript"]}"'
                    for i, c in enumerate(remaining[:30])
                )
                pick_text2 = _llm(client,
                    system=f"""You are selecting movie clips for a Bumblebee-style voice.

Previous selection was rejected because it did NOT convey the intended message: "{message}"

Pick different clips this time. Pick 1-2 that BEST convey the meaning.
Be conservative -- only pick clips that a listener would actually understand as related to the message.
If NOTHING fits well at all, output an empty array [] and we'll fuse clips word-by-word instead.
Output ONLY a JSON array of clip numbers, or [] if nothing works.""",
                    user=f'Available clips:\n{candidate_list2}',
                )
                if pick_text2.startswith("```"):
                    pick_text2 = pick_text2.split("```")[1]
                    if pick_text2.startswith("json"):
                        pick_text2 = pick_text2[4:]
                    pick_text2 = pick_text2.strip()

                picks2 = _extract_json(pick_text2)

                if not picks2:
                    # GPT says nothing works -- try fusing multiple clip segments
                    print(f"  \033[33m\u21b3\033[0m No good semantic match, trying to fuse clips...")
                    fused = _fuse_from_candidates(message, remaining, client)
                    if fused:
                        return fused

                clips = []
                for pick_num in picks2:
                    idx = pick_num - 1
                    if idx < 0 or idx >= len(remaining):
                        continue
                    c = remaining[idx]
                    audio = load_clip(c["id"], c["words"])  # trimmed to segment pause boundary
                    print(f"  \033[32m\u2713\033[0m retry: \"{c['transcript']}\"")
                    clips.append({
                        "phrase": message,
                        "audio": audio,
                        "source": "exact",
                        "clip_path": c["id"],
                        "transcript": c["transcript"],
                        "score": 1.0,
                    })

    # Absolute last resort: if everything failed, use the first candidate
    if not clips and candidates:
        c = candidates[0]
        audio = load_clip(c["id"], c["words"])
        print(f"  \033[33m\u25cb\033[0m last resort: \"{c['transcript']}\"")
        clips.append({
            "phrase": message,
            "audio": audio,
            "source": "fuzzy",
            "clip_path": c["id"],
            "transcript": c["transcript"],
            "score": 0.1,
        })

    return clips
