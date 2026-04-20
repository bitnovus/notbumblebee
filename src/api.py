"""FastAPI backend for notbumblebee web UI."""

import hashlib
import json
import time
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .assembler import assemble, save_output
from .semantic import decompose_and_match_semantic
from .lofi import generate_lofi

app = FastAPI(title="notbumblebee")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

OUTPUT_DIR = Path(__file__).parent.parent / "output"
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"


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
    if not message and mode not in ("lucky", "lofi"):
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
                    is_lucky = (mode == "lucky") or (mode == "lofi" and not message)
                    lofi_audio, lofi_meta = generate_lofi(
                        message=message if (mode == "lofi" and message) else None,
                        lucky=is_lucky,
                    )
                    if lofi_audio is None:
                        log_q.put(("error", "Failed to generate lo-fi track"))
                        return

                    name = hashlib.md5(f"{message or 'lucky'}_{time.time()}".encode()).hexdigest()[:8]
                    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                    mp3_path = OUTPUT_DIR / f"{name}_lofi.mp3"
                    lofi_audio.export(str(mp3_path), format="mp3")

                    log_q.put(("result", {
                        "audio_url": f"/output/{mp3_path.name}",
                        "duration_ms": len(lofi_audio),
                        "clip_count": 1,
                        "total_segments": 1,
                        "timeline": [{"phrase": lofi_meta.get("clip_transcript", ""), "source": "lofi", "transcript": lofi_meta.get("clip_transcript", ""), "start_ms": 0, "end_ms": len(lofi_audio), "score": 1.0}],
                        "transcription": lofi_meta.get("clip_transcript", ""),
                        "candidates": [],
                        "mood": lofi_meta.get("mood_prompt", ""),
                        "dialogue_start_ms": lofi_meta.get("dialogue_start_ms"),
                        "dialogue_duration_ms": lofi_meta.get("dialogue_duration_ms"),
                    }))
                    return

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

        # Stream log lines as SSE, with heartbeat to keep proxy alive
        idle_s = 0.0
        while True:
            try:
                msg_type, msg_data = log_q.get(timeout=10)
                idle_s = 0.0
            except queue.Empty:
                idle_s += 10
                if idle_s >= 300:
                    break
                yield ": keepalive\n\n"
                continue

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

    return StreamingResponse(
        run(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.post("/api/_upload_data")
async def upload_data(request: Request):
    """One-off endpoint to upload a tarball to /data. Gated by UPLOAD_TOKEN."""
    import os as _os
    import subprocess as _subprocess
    expected = _os.environ.get("UPLOAD_TOKEN")
    if not expected or request.headers.get("x-upload-token") != expected:
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    dest = "/data/nbb.tar"
    with open(dest, "wb") as f:
        async for chunk in request.stream():
            f.write(chunk)
    result = _subprocess.run(["tar", "-xf", dest, "-C", "/data"], capture_output=True, text=True)
    _os.remove(dest)
    listing = _subprocess.run(["ls", "-la", "/data"], capture_output=True, text=True).stdout
    return JSONResponse({"ok": result.returncode == 0, "stderr": result.stderr, "listing": listing})


# Serve output audio files
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/output", StaticFiles(directory=str(OUTPUT_DIR)), name="output")

# Serve frontend
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
