#!/usr/bin/env python3
"""Batch transcribe vox_movies clips using ElevenLabs Scribe v2."""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from elevenlabs import ElevenLabs

DATASET_DIR = Path(__file__).parent.parent / "vox_movies"
OUTPUT_FILE = Path(__file__).parent.parent / "data" / "transcripts.jsonl"
MAX_WORKERS = 20  # adjust based on ElevenLabs tier concurrency limit


def collect_wav_files():
    """Walk dataset and collect all .wav file paths, skipping macOS resource forks."""
    wavs = []
    for root, _, files in os.walk(DATASET_DIR):
        for f in files:
            if f.endswith(".wav") and not f.startswith("._"):
                wavs.append(Path(root) / f)
    wavs.sort()
    return wavs


def parse_path(wav_path: Path) -> dict:
    """Extract metadata from the wav path structure: split/speaker_id/video_id/clip."""
    rel = wav_path.relative_to(DATASET_DIR)
    parts = rel.parts  # e.g. ('voxmovies_test', 'id10189', '_U8k98LPpjg.mkv', '91_0.wav')
    split = parts[0].replace("voxmovies_", "")  # 'train' or 'test'
    speaker_id = parts[1]
    video_id = parts[2].replace(".mkv", "")
    return {"split": split, "speaker_id": speaker_id, "video_id": video_id}


def transcribe_one(client: ElevenLabs, wav_path: Path) -> dict | None:
    """Transcribe a single wav file. Returns a dict or None on failure."""
    rel_path = str(wav_path.relative_to(DATASET_DIR))
    meta = parse_path(wav_path)

    try:
        with open(wav_path, "rb") as f:
            resp = client.speech_to_text.convert(
                file=f,
                model_id="scribe_v2",
                timestamps_granularity="word",
                tag_audio_events=False,
            )

        words = []
        for w in (resp.words or []):
            if w.type == "word":
                words.append({"text": w.text, "start": w.start, "end": w.end})

        text = resp.text.strip() if resp.text else ""
        if not text:
            return None

        return {
            "path": rel_path,
            "text": text,
            "words": words,
            "word_count": len(words),
            "language": resp.language_code,
            "duration_ms": int((resp.audio_duration_secs or 0) * 1000),
            **meta,
        }
    except Exception as e:
        print(f"  FAIL {rel_path}: {e}", file=sys.stderr)
        return None


def load_already_done() -> set:
    """Load paths already transcribed so we can resume."""
    done = set()
    if OUTPUT_FILE.exists():
        with open(OUTPUT_FILE) as f:
            for line in f:
                line = line.strip()
                if line:
                    done.add(json.loads(line)["path"])
    return done


def main():
    client = ElevenLabs()  # uses ELEVENLABS_API_KEY env var

    print("Collecting wav files...")
    all_wavs = collect_wav_files()
    print(f"Found {len(all_wavs)} wav files")

    done = load_already_done()
    remaining = [w for w in all_wavs if str(w.relative_to(DATASET_DIR)) not in done]
    print(f"Already transcribed: {len(done)}, remaining: {len(remaining)}")

    if not remaining:
        print("Nothing to do!")
        return

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    completed = 0
    failed = 0
    start = time.time()

    with open(OUTPUT_FILE, "a") as out:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {
                pool.submit(transcribe_one, client, wav): wav for wav in remaining
            }
            for future in as_completed(futures):
                result = future.result()
                if result:
                    out.write(json.dumps(result) + "\n")
                    out.flush()
                    completed += 1
                else:
                    failed += 1

                total = completed + failed
                if total % 100 == 0:
                    elapsed = time.time() - start
                    rate = total / elapsed if elapsed > 0 else 0
                    eta = (len(remaining) - total) / rate if rate > 0 else 0
                    print(
                        f"  [{total}/{len(remaining)}] "
                        f"{completed} ok, {failed} failed, "
                        f"{rate:.1f}/s, ETA {eta:.0f}s"
                    )

    elapsed = time.time() - start
    print(f"\nDone in {elapsed:.1f}s: {completed} transcribed, {failed} failed")


if __name__ == "__main__":
    main()
