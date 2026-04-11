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
    """Return per-word coverage info: which words have clips available."""
    if not q.strip():
        return {"words": []}

    ns = _get_namespace()
    words = q.strip().split()
    result = []

    for i, word in enumerate(words):
        # Check if this word appears in BM25 results
        res = ns.query(
            rank_by=("transcript", "BM25", word),
            limit=1,
            include_attributes=["transcript"],
        )
        has_clip = len(res.rows) > 0 and word.lower() in res.rows[0].model_dump().get("transcript", "").lower()
        result.append({"word": word, "has_clip": has_clip})

    return {"words": result}


@app.post("/api/generate")
def generate(body: dict):
    """Generate assembled audio from a message."""
    message = body.get("message", "").strip()
    if not message:
        return JSONResponse({"error": "empty message"}, status_code=400)

    # Suppress CLAP model loading output
    import io
    import sys
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()

    try:
        clips = decompose_and_match(message)
    finally:
        sys.stdout = old_stdout

    audio, timeline = assemble(clips, transitions=False, crossfade_ms=0)

    name = hashlib.md5(message.encode()).hexdigest()[:8]
    mp3_path, timeline_path = save_output(audio, timeline, name=name)

    clip_count = sum(1 for c in clips if c["source"] == "clip")

    return {
        "audio_url": f"/output/{mp3_path.name}",
        "duration_ms": len(audio),
        "clip_count": clip_count,
        "total_segments": len(clips),
        "timeline": json.loads(timeline_path.read_text()),
    }


# Serve output audio files
app.mount("/output", StaticFiles(directory=str(OUTPUT_DIR)), name="output")

# Serve frontend
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
