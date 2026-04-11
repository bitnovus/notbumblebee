#!/usr/bin/env python3
"""notbumblebee CLI -- speak through movie clips like Bumblebee."""

import hashlib
import re
import subprocess
import sys
import time
from pathlib import Path

from elevenlabs import ElevenLabs

from .assembler import assemble, save_output
from .decomposer import decompose_and_match


def _normalize(text: str) -> str:
    return re.sub(r'[^\w\s]', '', text.lower()).strip()


_FUNCTION_WORDS = {
    "i", "a", "an", "the", "to", "is", "it", "in", "of", "and", "that", "this",
    "my", "me", "we", "he", "she", "you", "its", "was", "be", "am", "are", "do",
    "but", "or", "so", "if", "at", "on", "for", "with", "as", "by", "not", "no",
}


def _content_words(text: str) -> list[str]:
    return [w for w in _normalize(text).split() if w not in _FUNCTION_WORDS]


def _transcribe_output(path: Path) -> str:
    client = ElevenLabs()
    with open(path, "rb") as f:
        resp = client.speech_to_text.convert(
            file=f, model_id="scribe_v2",
            timestamps_granularity="word", tag_audio_events=False,
        )
    return resp.text.strip() if resp.text else ""


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m src \"Your message here\"")
        sys.exit(1)

    message = " ".join(sys.argv[1:])
    print(f"\n  \033[1mnotbumblebee\033[0m")
    print(f"  \033[2m\"{message}\"\033[0m\n")

    # Step 1: Greedy bin-packing decomposition + matching
    print("  \033[36mSearching & matching...\033[0m")
    t0 = time.time()
    clips = decompose_and_match(message)
    elapsed = time.time() - t0

    clip_count = sum(1 for c in clips if c["source"] == "clip")
    print(f"\n  \033[2m{clip_count}/{len(clips)} from clips, {elapsed:.1f}s total\033[0m")

    # Step 2: Assemble
    print(f"\n  \033[36mAssembling...\033[0m")
    t0 = time.time()
    audio, timeline = assemble(clips, transitions=False, crossfade_ms=0)
    print(f"  \033[32m\u2713\033[0m {len(audio)}ms assembled ({time.time()-t0:.1f}s)")

    # Step 3: Save
    name = hashlib.md5(message.encode()).hexdigest()[:8]
    mp3_path, timeline_path = save_output(audio, timeline, name=name)

    # Step 4: Verify
    print(f"\n  \033[36mVerifying...\033[0m")
    t0 = time.time()
    transcription = _transcribe_output(mp3_path)
    print(f"  \033[2mHeard: \"{transcription}\"\033[0m  ({time.time()-t0:.1f}s)")

    target_cw = set(_content_words(message))
    heard_cw = set(_content_words(transcription))
    missing = target_cw - heard_cw
    if missing:
        print(f"  \033[33m\u26a0\033[0m Missing: {missing}")
    else:
        print(f"  \033[32m\u2713\033[0m All content words present!")

    print(f"\n  \033[1mOutput:\033[0m {mp3_path}")
    print(f"  \033[2mTimeline: {timeline_path}\033[0m\n")

    try:
        subprocess.run(["afplay", str(mp3_path)], check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("  (open the mp3 manually to listen)")


if __name__ == "__main__":
    main()
