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


def _expand_query(message: str) -> list[str]:
    """Generate search variants: original + normalized contractions + sub-phrases."""
    variants = [message]

    # Expand common contractions/slang
    expanded = message
    for slang, formal in [
        ("outta", "out of"), ("gonna", "going to"), ("wanna", "want to"),
        ("gotta", "got to"), ("kinda", "kind of"), ("sorta", "sort of"),
        ("dunno", "don't know"), ("lemme", "let me"), ("gimme", "give me"),
    ]:
        if slang in expanded.lower():
            expanded = re.sub(re.escape(slang), formal, expanded, flags=re.IGNORECASE)
    if expanded != message:
        variants.append(expanded)

    # Sub-phrases split on conjunctions
    for v in list(variants):
        parts = [p.strip() for p in re.split(r'\band\b|\bbut\b|\bbecause\b|,', v) if p.strip()]
        for p in parts:
            if p not in variants and p != v:
                variants.append(p)

    return variants


def _search_candidates(message: str, limit: int = 30) -> list[dict]:
    """Cast a wide net: BM25 + text embedding search, return deduplicated candidates."""
    ns = _get_namespace()

    queries = _expand_query(message)

    # BM25 search on all query variants
    all_rows = []
    for q in queries:
        bm25_raw = ns.query(
            rank_by=("transcript", "BM25", q),
            limit=limit,
            include_attributes=["transcript", "words_json", "duration_ms", "word_count"],
        )
        all_rows.extend(bm25_raw.rows)

    # Text embedding semantic search
    text_vec = _get_text_embedding(message)
    semantic_raw = ns.query(
        rank_by=("vector", "ANN", text_vec),
        limit=limit,
        include_attributes=["transcript", "words_json", "duration_ms", "word_count"],
    )
    all_rows.extend(semantic_raw.rows)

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
            if audio.dBFS < -35:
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
- Avoid clips with vulgar/offensive content unless the original message is also vulgar.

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

    # Step 3: Build clips from GPT's picks, with precision trimming
    clips = []
    picked_candidates = []
    for pick_num in picks:
        idx = pick_num - 1
        if idx < 0 or idx >= len(candidates):
            continue
        picked_candidates.append(candidates[idx])

    if picked_candidates:
        # Ask GPT to trim each clip to just the meaningful words
        trim_prompt_parts = []
        for i, c in enumerate(picked_candidates):
            words_numbered = " ".join(f"[{j+1}]{w['text']}" for j, w in enumerate(c["words"]))
            trim_prompt_parts.append(f'Clip {i+1}: {words_numbered}')

        trim_resp = client.chat.completions.create(
            model="gpt-5.4",
            messages=[
                {"role": "system", "content": """You trim movie clips to their most impactful words.

Given numbered words from each clip, pick the start and end word numbers to keep.
Cut filler, preamble, and trailing words that weaken the message.
Keep the core phrase that conveys the emotion.

Output JSON array of [start, end] pairs (1-indexed, inclusive), one per clip.
Example: [[3, 8]] means keep words 3 through 8 of clip 1.
Example: [[1, 5], [2, 7]] for two clips."""},
                {"role": "user", "content": f'Message: "{message}"\n\n' + "\n".join(trim_prompt_parts)},
            ],
            temperature=0,
        )
        trim_text = trim_resp.choices[0].message.content.strip()
        if trim_text.startswith("```"):
            trim_text = trim_text.split("```")[1]
            if trim_text.startswith("json"):
                trim_text = trim_text[4:]
            trim_text = trim_text.strip()

        try:
            trim_ranges = json.loads(trim_text)
        except json.JSONDecodeError:
            trim_ranges = [[1, len(c["words"])] for c in picked_candidates]

        for i, c in enumerate(picked_candidates):
            # Apply trim
            if i < len(trim_ranges):
                start_idx = max(0, trim_ranges[i][0] - 1)  # 1-indexed to 0-indexed
                end_idx = min(len(c["words"]), trim_ranges[i][1])
                trimmed_words = c["words"][start_idx:end_idx]
            else:
                trimmed_words = c["words"]

            trimmed_text = " ".join(w["text"] for w in trimmed_words)
            audio = load_clip(c["id"], trimmed_words)

            if trimmed_text != c["transcript"]:
                print(f"  \033[32m\u2713\033[0m \"{c['transcript']}\"")
                print(f"    \033[36m\u2702\033[0m trimmed to: \"{trimmed_text}\"")
            else:
                print(f"  \033[32m\u2713\033[0m \"{trimmed_text}\"")

            clips.append({
                "phrase": message,
                "audio": audio,
                "source": "exact",
                "clip_path": c["id"],
                "transcript": trimmed_text,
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

    # Step 5: QA -- transcribe the assembled output, feed back to GPT for approval
    if clips:
        from .assembler import assemble
        from elevenlabs import ElevenLabs
        import tempfile
        from pydub import AudioSegment

        print(f"\n  \033[36mQA transcribe...\033[0m")
        t0 = time.time()
        test_audio, _ = assemble(clips, transitions=False, crossfade_ms=0)
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            test_audio.export(f.name, format="mp3")
            tmp_path = f.name

        el_client = ElevenLabs()
        with open(tmp_path, "rb") as f:
            resp = el_client.speech_to_text.convert(
                file=f, model_id="scribe_v2",
                timestamps_granularity="word", tag_audio_events=False,
            )
        os.unlink(tmp_path)
        heard = resp.text.strip() if resp.text else ""
        print(f"  \033[2mHeard: \"{heard}\"\033[0m ({time.time()-t0:.1f}s)")

        # Ask GPT: does this convey the message?
        qa_resp = client.chat.completions.create(
            model="gpt-5.4",
            messages=[
                {"role": "system", "content": "You verify if assembled movie clips convey the intended message for a Bumblebee-style voice. Answer YES if the clip expresses a similar emotion, feeling, or general idea -- it does NOT need to use the same words or even the same topic. Only answer NO if the clip is completely nonsensical or conveys the OPPOSITE meaning. Output ONLY 'YES' or 'NO'."},
                {"role": "user", "content": f'Intended: "{message}"\nActual audio transcript: "{heard}"'},
            ],
            temperature=0,
        )
        verdict = qa_resp.choices[0].message.content.strip().upper()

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
                resp2 = client.chat.completions.create(
                    model="gpt-5.4",
                    messages=[
                        {"role": "system", "content": f"""You are selecting movie clips for a Bumblebee-style voice.

Previous selection was rejected because the audio sounded like: "{heard}"
which did NOT convey the intended message: "{message}"

Pick different clips this time. Pick 1-2 that BEST convey the meaning.
Be conservative -- only pick clips that a listener would actually understand as related to the message.
If nothing fits well, pick the single least-bad option. Output ONLY a JSON array of clip numbers."""},
                        {"role": "user", "content": f'Available clips:\n{candidate_list2}'},
                    ],
                    temperature=0.5,
                )
                pick_text2 = resp2.choices[0].message.content.strip()
                if pick_text2.startswith("```"):
                    pick_text2 = pick_text2.split("```")[1]
                    if pick_text2.startswith("json"):
                        pick_text2 = pick_text2[4:]
                    pick_text2 = pick_text2.strip()

                try:
                    picks2 = json.loads(pick_text2)
                except json.JSONDecodeError:
                    picks2 = []

                clips = []
                for pick_num in picks2:
                    idx = pick_num - 1
                    if idx < 0 or idx >= len(remaining):
                        continue
                    c = remaining[idx]
                    audio = load_clip(c["id"], c["words"])
                    print(f"  \033[32m\u2713\033[0m retry: \"{c['transcript']}\"")
                    clips.append({
                        "phrase": message,
                        "audio": audio,
                        "source": "exact",
                        "clip_path": c["id"],
                        "transcript": c["transcript"],
                        "score": 1.0,
                    })

    return clips
