"""FastAPI backend for notbumblebee web UI."""

import hashlib
import json
import os
import re
import time
from pathlib import Path

import turbopuffer
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .assembler import assemble, save_output
from .decomposer import decompose_and_match
from .semantic import decompose_and_match_semantic
from .lofi import generate_lofi

app = FastAPI(title="notbumblebee")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

OUTPUT_DIR = Path(__file__).parent.parent / "output"
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"


def _get_namespace():
    tpuf = turbopuffer.Turbopuffer(
        api_key=os.environ["TURBOPUFFER_API_KEY"],
        region="gcp-us-central1",
    )
    return tpuf.namespace("notbumblebee")


@app.get("/api/suggest")
def suggest(q: str = "", limit: int = 8):
    """Suggest next words/phrases based on what the user has typed so far."""
    q = q.strip()
    if not q:
        # Return common opening phrases
        return {"suggestions": [
            "I don't know", "You have to", "I want you to",
            "Listen to me", "Trust me", "I need to",
            "What do you", "I'm not gonna",
        ]}

    ns = _get_namespace()

    # Get the last few words as search context
    words = q.split()
    # Search with the last 1-3 words to find continuations
    search_terms = " ".join(words[-3:]) if len(words) >= 3 else q

    results = ns.query(
        rank_by=("transcript", "BM25", search_terms),
        limit=30,
        include_attributes=["transcript"],
    )

    # Extract continuations from transcripts
    suggestions = []
    seen = set()
    ctx = [re.sub(r"[^a-z']", "", w.lower()) for w in words[-3:]] if len(words) >= 3 else [re.sub(r"[^a-z']", "", w.lower()) for w in words]

    for r in results.rows:
        d = r.model_dump()
        transcript = d.get("transcript", "")

        # Clean transcript words
        t_words_raw = transcript.split()
        t_words = [re.sub(r"[^a-z']", "", w.lower()) for w in t_words_raw]

        # Find where context appears
        for i in range(len(t_words) - len(ctx) + 1):
            if t_words[i:i + len(ctx)] == ctx:
                # Get next 2-4 clean words
                after = t_words_raw[i + len(ctx):i + len(ctx) + 4]
                if not after:
                    break
                cleaned = []
                for w in after:
                    cw = re.sub(r"[^a-zA-Z'\s-]", "", w).strip()
                    if cw:
                        cleaned.append(cw)
                if not cleaned:
                    break
                suggestion = " ".join(cleaned)
                if suggestion.lower() not in seen and len(suggestion) > 1:
                    seen.add(suggestion.lower())
                    suggestions.append(suggestion)
                break

        if len(suggestions) >= limit:
            break

    return {"suggestions": suggestions[:limit]}


@app.get("/api/coverage")
def coverage(q: str = ""):
    """Fast bin-packing preview using BM25 only (no CLAP) for responsiveness."""
    if not q.strip():
        return {"words": []}

    from .decomposer import _normalize, _ordered_overlap, SPAN_THRESHOLD, MIN_OVERLAP
    from .searcher import _get_namespace

    ns = _get_namespace()
    words = q.strip().split()
    n = len(words)
    _FW = {
        "i", "a", "an", "the", "to", "is", "it", "in", "of", "and", "that", "this",
        "my", "me", "we", "he", "she", "you", "its", "was", "be", "am", "are", "do",
        "but", "or", "so", "if", "at", "on", "for", "with", "as", "by", "not", "no",
    }

    result = []
    pos = 0
    while pos < n:
        found = False
        impact = _normalize(words[pos]) not in _FW
        min_window = 1 if impact else 2

        for end in range(min(pos + 8, n), pos + min_window - 1, -1):
            phrase = " ".join(words[pos:end])
            # BM25-only search (fast, no CLAP)
            res = ns.query(
                rank_by=("transcript", "BM25", phrase),
                limit=5,
                include_attributes=["transcript"],
            )
            # Check if any result contains the phrase contiguously
            matched = False
            for r in res.rows:
                transcript = r.model_dump().get("transcript", "")
                if _ordered_overlap(phrase, transcript) >= MIN_OVERLAP:
                    matched = True
                    break

            if matched:
                for w in words[pos:end]:
                    result.append({"word": w, "has_clip": True, "phrase": phrase})
                pos = end
                found = True
                break

        if not found:
            result.append({"word": words[pos], "has_clip": False, "phrase": words[pos]})
            pos += 1

    return {"words": result}


@app.post("/api/generate")
def generate(body: dict):
    """Generate assembled audio from a message, streaming log lines via SSE."""
    from starlette.responses import StreamingResponse
    import io
    import sys
    import threading
    import queue
    import traceback
    import re as _re

    message = body.get("message", "").strip()
    mode = body.get("mode", "bumblebee")
    if not message and mode not in ("lucky",):
        return JSONResponse({"error": "empty message"}, status_code=400)

    def run():
        log_q = queue.Queue()

        class QueueWriter:
            def write(self, s):
                if s.strip():
                    clean = _re.sub(r'\033\[[0-9;]*m', '', s).strip()
                    if clean:
                        log_q.put(("log", clean))
            def flush(self):
                pass

        old_stdout = sys.stdout
        sys.stdout = QueueWriter()

        def worker():
            try:
                if mode == "lofi" or mode == "lucky":
                    lofi_audio, lofi_meta = generate_lofi(
                        message=message if mode == "lofi" else None,
                        lucky=(mode == "lucky"),
                    )
                    if lofi_audio is None:
                        log_q.put(("error", "Failed to generate lo-fi track"))
                        return

                    name = hashlib.md5((message or "lucky").encode()).hexdigest()[:8]
                    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                    mp3_path = OUTPUT_DIR / f"{name}_lofi.mp3"
                    lofi_audio.export(str(mp3_path), format="mp3")

                    log_q.put(("result", {
                        "audio_url": f"/output/{mp3_path.name}",
                        "duration_ms": len(lofi_audio),
                        "clip_count": 1,
                        "total_segments": 1,
                        "timeline": [{"phrase": lofi_meta.get("clip_transcript", ""), "source": "lofi", "clip_path": lofi_meta.get("clip_path"), "transcript": lofi_meta.get("clip_transcript", ""), "start_ms": 0, "end_ms": len(lofi_audio), "score": 1.0}],
                        "transcription": lofi_meta.get("clip_transcript", ""),
                        "candidates": [],
                        "mood": lofi_meta.get("mood_prompt", ""),
                    }))
                    return

                if mode == "literal":
                    clips = decompose_and_match(message)
                else:
                    clips = decompose_and_match_semantic(message)

                if not clips:
                    log_q.put(("error", "No matching clips found. Try something more conversational!"))
                    return

                print("Assembling with ElevenLabs SFX transitions...")
                audio, timeline = assemble(clips, transitions=True, crossfade_ms=0)
                print(f"Assembled {len(audio)}ms")

                name = hashlib.md5(message.encode()).hexdigest()[:8]
                mp3_path, timeline_path = save_output(audio, timeline, name=name)
                clip_count = sum(1 for c in clips if c["source"] not in ("backfill",))

                print("Transcribing with ElevenLabs Scribe v2...")
                heard = ""
                try:
                    from elevenlabs import ElevenLabs
                    el_client = ElevenLabs()
                    with open(mp3_path, "rb") as f:
                        scribe_resp = el_client.speech_to_text.convert(
                            file=f, model_id="scribe_v2",
                            timestamps_granularity="word", tag_audio_events=False,
                        )
                    heard = scribe_resp.text.strip() if scribe_resp.text else ""
                    print(f"Heard: \"{heard}\"")
                except Exception:
                    pass

                candidates = getattr(decompose_and_match_semantic, '_last_candidates', None) or []

                log_q.put(("result", {
                    "audio_url": f"/output/{mp3_path.name}",
                    "duration_ms": len(audio),
                    "clip_count": clip_count,
                    "total_segments": len(clips),
                    "timeline": json.loads(timeline_path.read_text()),
                    "transcription": heard,
                    "candidates": [{"transcript": c["transcript"], "word_count": c["word_count"]} for c in candidates],
                }))

            except Exception as e:
                log_q.put(("error", str(e)))
            finally:
                sys.stdout = old_stdout
                log_q.put(("done", None))

        t = threading.Thread(target=worker)
        t.start()

        # Stream log lines as SSE
        while True:
            try:
                msg_type, msg_data = log_q.get(timeout=120)
            except queue.Empty:
                break

            if msg_type == "log":
                yield f"data: {json.dumps({'type': 'log', 'text': msg_data})}\n\n"
            elif msg_type == "error":
                yield f"data: {json.dumps({'type': 'error', 'text': msg_data})}\n\n"
                break
            elif msg_type == "result":
                yield f"data: {json.dumps({'type': 'result', **msg_data})}\n\n"
            elif msg_type == "done":
                break

        t.join()

    return StreamingResponse(run(), media_type="text/event-stream")


# Serve output audio files
app.mount("/output", StaticFiles(directory=str(OUTPUT_DIR)), name="output")

# Serve frontend
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
