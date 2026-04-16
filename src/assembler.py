"""Stitch matched clips + transitions into final audio output."""

import json
from dataclasses import dataclass
from pathlib import Path

from pydub import AudioSegment

from .radio_effects import (
    apply_radio_filter,
    load_sfx_library,
    normalize_volume,
    random_transition,
)

import os as _os
_PROJECT_ROOT = Path(__file__).parent.parent
DATASET_DIR = Path(_os.environ.get("VOX_MOVIES_DIR", _PROJECT_ROOT / "vox_movies"))
TRANSCRIPTS_FILE = Path(_os.environ.get("TRANSCRIPTS_FILE", _PROJECT_ROOT / "data" / "transcripts.jsonl"))
OUTPUT_DIR = _PROJECT_ROOT / "output"


@dataclass
class TimelineEntry:
    phrase: str
    source: str  # "clip" or "backfill"
    clip_path: str | None
    transcript: str | None
    start_ms: int
    end_ms: int
    score: float


_transcripts_cache = None

def _get_all_words(rel_path: str) -> list[dict]:
    """Look up the full word list for a clip from transcripts."""
    global _transcripts_cache
    if _transcripts_cache is None:
        import json
        _transcripts_cache = {}
        for line in open(TRANSCRIPTS_FILE):
            rec = json.loads(line)
            _transcripts_cache[rec["path"]] = rec.get("words", [])
    return _transcripts_cache.get(rel_path, [])


def load_clip(rel_path: str, words: list[dict] | None = None) -> AudioSegment:
    """Load a clip from the dataset, optionally trimming to word boundaries."""
    full_path = DATASET_DIR / rel_path
    # Try mp3 first (deployed), fall back to wav (local)
    if not full_path.exists():
        mp3_path = full_path.with_suffix(".mp3")
        if mp3_path.exists():
            full_path = mp3_path
    audio = AudioSegment.from_file(str(full_path))

    if words and len(words) >= 1:
        start_sec = words[0].get("start")
        end_sec = words[-1].get("end")
        if start_sec is not None and end_sec is not None:
            start_ms = max(0, int(start_sec * 1000) - 50)  # 50ms lead-in

            # Smart tail padding: generous default, constrained if next word is very close
            tail_pad = 150
            all_words = _get_all_words(rel_path)
            if all_words:
                last_matched = words[-1]
                found = False
                for w in all_words:
                    if found:
                        next_start = w.get("start", 0) * 1000
                        gap = next_start - (end_sec * 1000)
                        tail_pad = min(tail_pad, max(50, int(gap * 0.7)))
                        break
                    if w.get("end") == last_matched.get("end") and w.get("text") == last_matched.get("text"):
                        found = True

            end_ms = min(len(audio), int(end_sec * 1000) + tail_pad)
            if end_ms > start_ms:
                audio = audio[start_ms:end_ms]

    # Pad very short clips so they're perceptible
    if len(audio) < 250:
        audio = AudioSegment.silent(duration=80) + audio + AudioSegment.silent(duration=80)

    return audio


def assemble(
    clips: list[dict],
    apply_radio: bool = True,
    crossfade_ms: int = 80,
    transitions: bool = True,
) -> tuple[AudioSegment, list[TimelineEntry]]:
    """
    Assemble clips into final audio with radio transitions.

    clips: list of dicts with keys:
        - phrase: str (the search phrase)
        - audio: AudioSegment (the clip or backfill audio)
        - source: "clip" or "backfill"
        - clip_path: str | None
        - transcript: str | None
        - score: float
    """
    sfx_lib = load_sfx_library()
    timeline = []
    # Start with a small silence so the first clip doesn't get cut
    final = AudioSegment.silent(duration=100)
    position_ms = len(final)

    for i, clip in enumerate(clips):
        audio = clip["audio"]

        # Normalize volume
        audio = normalize_volume(audio)

        # Apply radio filter if requested
        if apply_radio:
            audio = apply_radio_filter(audio)

        # Use shorter crossfade for short clips to avoid eating into them
        fade = min(crossfade_ms, len(audio) // 4)

        # Add transition SFX between clips (not before first)
        if i > 0 and transitions:
            transition = random_transition(sfx_lib)
            if transition:
                print(f"  \033[2m+ ElevenLabs SFX transition\033[0m")
                # Keep transitions short but audible
                transition = transition[:300]  # max 300ms
                transition = normalize_volume(transition, target_dbfs=-22.0)  # audible
                transition = transition.fade_in(30).fade_out(80)  # smooth edges
                final += transition
                position_ms = len(final)

        # Append clip
        clip_start = position_ms
        if len(final) > fade and len(audio) > fade:
            final = final.append(audio, crossfade=fade)
        else:
            final += audio
        clip_end = len(final)

        timeline.append(TimelineEntry(
            phrase=clip["phrase"],
            source=clip["source"],
            clip_path=clip.get("clip_path"),
            transcript=clip.get("transcript"),
            start_ms=clip_start,
            end_ms=clip_end,
            score=clip.get("score", 0),
        ))
        position_ms = len(final)

    # Pad the end so MP3 encoding doesn't chop the last clip
    final += AudioSegment.silent(duration=800)

    return final, timeline


def save_output(
    audio: AudioSegment,
    timeline: list[TimelineEntry],
    name: str = "output",
) -> tuple[Path, Path]:
    """Save assembled audio and timeline to output directory."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    wav_path = OUTPUT_DIR / f"{name}.wav"
    mp3_path = OUTPUT_DIR / f"{name}.mp3"
    timeline_path = OUTPUT_DIR / f"{name}_timeline.json"

    audio.export(str(wav_path), format="wav")
    audio.export(str(mp3_path), format="mp3")

    timeline_data = [
        {
            "phrase": t.phrase,
            "source": t.source,
            "clip_path": t.clip_path,
            "transcript": t.transcript,
            "start_ms": t.start_ms,
            "end_ms": t.end_ms,
            "score": t.score,
        }
        for t in timeline
    ]
    timeline_path.write_text(json.dumps(timeline_data, indent=2))

    return mp3_path, timeline_path
