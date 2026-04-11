"""Lo-fi mode: movie dialogue as atmospheric texture over ElevenLabs generated lo-fi music."""

import json
import os
import random
import tempfile
import time
from pathlib import Path

import anthropic
from elevenlabs import ElevenLabs
from pydub import AudioSegment

from .assembler import load_clip, DATASET_DIR
from .radio_effects import load_sfx_library
from .semantic import _search_candidates, _llm, _extract_json

DATA_DIR = Path(__file__).parent.parent / "data"
SFX_DIR = DATA_DIR / "sfx_cache"


def _get_random_clip() -> dict:
    """Pick a random clip from the transcripts with decent volume."""
    transcripts = []
    for line in open(DATA_DIR / "transcripts.jsonl"):
        rec = json.loads(line.strip())
        if rec.get("text", "").strip() and rec.get("word_count", 0) >= 3:
            transcripts.append(rec)

    random.shuffle(transcripts)
    for rec in transcripts[:50]:  # try up to 50 random clips
        try:
            audio = load_clip(rec["path"], rec.get("words", []))
            if audio.dBFS > -30 and len(audio) > 500:
                return {
                    "id": rec["path"],
                    "transcript": rec["text"],
                    "words": rec.get("words", []),
                    "duration_ms": rec.get("duration_ms", 0),
                }
        except Exception:
            continue
    # Fallback: just return the first decent one
    return {
        "id": transcripts[0]["path"],
        "transcript": transcripts[0]["text"],
        "words": transcripts[0].get("words", []),
        "duration_ms": transcripts[0].get("duration_ms", 0),
    }


def _generate_music(prompt: str, duration_ms: int = 20000) -> AudioSegment:
    """Generate lo-fi instrumental via ElevenLabs Music API."""
    client = ElevenLabs()
    audio_iter = client.music.compose(
        prompt=prompt,
        music_length_ms=max(5000, duration_ms),
        force_instrumental=True,
        output_format="mp3_44100_128",
    )
    audio_bytes = b"".join(audio_iter)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        f.write(audio_bytes)
        tmp_path = f.name
    audio = AudioSegment.from_mp3(tmp_path)
    Path(tmp_path).unlink()
    return audio


def _lofi_process_dialogue(dialogue: AudioSegment) -> AudioSegment:
    """Apply lo-fi processing to dialogue: low-pass filter + reverb simulation."""
    # Warm vintage quality
    processed = dialogue.low_pass_filter(6000)

    # Reverb simulation: overlay a quieter delayed copy
    delay_ms = 180
    reverb_tail = processed - 10  # 10dB quieter
    silence_pad = AudioSegment.silent(duration=delay_ms)
    reverb_tail = silence_pad + reverb_tail

    # Match lengths
    max_len = max(len(processed), len(reverb_tail))
    processed = processed + AudioSegment.silent(duration=max_len - len(processed))
    reverb_tail = reverb_tail[:max_len]

    # Overlay reverb
    combined = processed.overlay(reverb_tail)
    return combined


def _lofi_mix(music: AudioSegment, dialogue: AudioSegment, vinyl_crackle: AudioSegment | None = None) -> AudioSegment:
    """Mix music + dialogue with ducking and vinyl crackle."""
    music_duration = len(music)
    dialogue_duration = len(dialogue)

    # Place dialogue in the middle third of the track
    dialogue_start = max(2000, (music_duration - dialogue_duration) // 2)

    # Split music into before/during/after dialogue
    before = music[:dialogue_start]
    during = music[dialogue_start:dialogue_start + dialogue_duration]
    after = music[dialogue_start + dialogue_duration:]

    # Duck music during dialogue (reduce by 4dB)
    # Smooth transition: 500ms fade down, hold, 500ms fade up
    duck_fade = 500
    if len(during) > duck_fade * 2:
        during_start = during[:duck_fade].fade(to_gain=-4, start=0, end=duck_fade)
        during_mid = during[duck_fade:-duck_fade] - 4
        during_end = during[-duck_fade:].fade(from_gain=-4, start=0, end=duck_fade)
        during = during_start + during_mid + during_end
    else:
        during = during - 4

    # Recombine music
    ducked_music = before + during + after

    # Normalize volumes
    from .radio_effects import normalize_volume
    ducked_music = normalize_volume(ducked_music, target_dbfs=-10.0)

    # Process and overlay dialogue
    processed_dialogue = _lofi_process_dialogue(dialogue)
    processed_dialogue = normalize_volume(processed_dialogue, target_dbfs=-16.0)

    # Pad dialogue to align with music
    dialogue_padded = AudioSegment.silent(duration=dialogue_start) + processed_dialogue
    dialogue_padded = dialogue_padded + AudioSegment.silent(duration=max(0, len(ducked_music) - len(dialogue_padded)))
    dialogue_padded = dialogue_padded[:len(ducked_music)]

    # Mix
    mixed = ducked_music.overlay(dialogue_padded)

    # Add vinyl crackle throughout
    if vinyl_crackle:
        crackle = vinyl_crackle
        # Loop crackle to fill duration
        while len(crackle) < len(mixed):
            crackle = crackle + vinyl_crackle
        crackle = crackle[:len(mixed)]
        crackle = normalize_volume(crackle, target_dbfs=-32.0)
        mixed = mixed.overlay(crackle)

    # Fade in/out
    mixed = mixed.fade_in(2000).fade_out(3000)

    return mixed


def generate_lofi(message: str | None = None, lucky: bool = False) -> tuple[AudioSegment, dict]:
    """Generate a lo-fi track with movie dialogue.

    If lucky=True, picks a random clip. Otherwise searches for message.
    Returns (audio, metadata).
    """
    claude = anthropic.Anthropic(api_key=os.environ.get("CLAUDE_API_KEY"))

    # Step 1: Find a movie clip
    if lucky:
        print("  \033[36mFeeling lucky... picking random clip\033[0m")
        clip = _get_random_clip()
        print(f"  \033[32m\u2713\033[0m \"{clip['transcript']}\"")
    else:
        print("  \033[36mSearching for clips...\033[0m")
        candidates = _search_candidates(message, limit=30, client=claude)
        if not candidates:
            return None, {"error": "No clips found"}

        # Claude picks the best clip
        candidate_list = "\n".join(
            f'{i+1}. "{c["transcript"]}"'
            for i, c in enumerate(candidates)
        )
        pick_text = _llm(claude,
            system="Pick 1 movie clip that best matches the mood/feeling. Output ONLY a JSON array with one number, e.g. [3]",
            user=f'Mood: "{message}"\n\nClips:\n{candidate_list}',
        )
        picks = _extract_json(pick_text)
        if picks and picks[0] - 1 < len(candidates):
            clip = candidates[picks[0] - 1]
        else:
            clip = candidates[0]
        print(f"  \033[32m\u2713\033[0m \"{clip['transcript']}\"")

    # Step 2: Claude picks a lo-fi mood from the clip
    print("  \033[36mSetting the mood...\033[0m")
    t0 = time.time()
    mood_prompt = _llm(claude,
        system="""Given a movie dialogue clip, generate a short music production prompt for a lo-fi hip hop beat that matches or complements the clip's emotional tone.

Output ONLY the music prompt, nothing else. Keep it under 30 words.
Always include: lo-fi, instrumental, chill.
Examples:
- "melancholy lo-fi hip hop, gentle piano, soft rain, warm vinyl crackle, instrumental, chill"
- "upbeat lo-fi groove, mellow guitar, jazzy chords, warm bass, instrumental, chill"
- "dark moody lo-fi beat, minor key piano, heavy drums, atmospheric, instrumental, chill\"""",
        user=f'Movie clip: "{clip["transcript"]}"',
    )
    print(f"  \033[32m\u2713\033[0m {mood_prompt} ({time.time()-t0:.1f}s)")

    # Step 3: Generate lo-fi music via ElevenLabs
    print("  \033[36mGenerating lo-fi beat (ElevenLabs Music API)...\033[0m")
    t0 = time.time()
    clip_audio = load_clip(clip["id"], clip.get("words", []))
    music_duration = max(15000, len(clip_audio) * 4)  # at least 4x the dialogue length
    music = _generate_music(mood_prompt, duration_ms=music_duration)
    print(f"  \033[32m\u2713\033[0m {len(music)}ms generated ({time.time()-t0:.1f}s)")

    # Step 4: Load vinyl crackle
    sfx_lib = load_sfx_library()
    vinyl = sfx_lib.get("static", [None])[0]

    # Step 5: Mix
    print("  \033[36mMixing lo-fi track...\033[0m")
    t0 = time.time()
    mixed = _lofi_mix(music, clip_audio, vinyl_crackle=vinyl)
    print(f"  \033[32m\u2713\033[0m {len(mixed)}ms mixed ({time.time()-t0:.1f}s)")

    metadata = {
        "clip_transcript": clip["transcript"],
        "clip_path": clip["id"],
        "mood_prompt": mood_prompt,
        "music_duration_ms": len(music),
        "total_duration_ms": len(mixed),
    }

    return mixed, metadata
