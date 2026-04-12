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

from .assembler import load_clip, assemble, DATASET_DIR
from .semantic import decompose_and_match_semantic, _llm, _extract_json

DATA_DIR = Path(__file__).parent.parent / "data"
SFX_DIR = DATA_DIR / "sfx_cache"


def _get_random_clip() -> dict:
    """Pick a random clip that conveys a clear concept or emotion."""
    claude = anthropic.Anthropic(api_key=os.environ.get("CLAUDE_API_KEY"))

    transcripts = []
    for line in open(DATA_DIR / "transcripts.jsonl"):
        rec = json.loads(line.strip())
        if rec.get("text", "").strip() and rec.get("word_count", 0) >= 5:
            transcripts.append(rec)

    # Grab a batch of random clips with decent audio
    random.shuffle(transcripts)
    candidates = []
    for rec in transcripts:
        if len(candidates) >= 10:
            break
        try:
            audio = load_clip(rec["path"], rec.get("words", []))
            if audio.dBFS > -30 and len(audio) > 500:
                candidates.append(rec)
        except Exception:
            continue

    # Claude picks the most evocative one
    candidate_list = "\n".join(
        f'{i+1}. "{c["text"]}"' for i, c in enumerate(candidates)
    )
    pick_text = _llm(claude,
        system="Pick the 1 movie clip that conveys the strongest concept, emotion, or idea -- something that would feel meaningful as a lo-fi sample. Avoid generic filler dialogue. Output ONLY a JSON array with one number, e.g. [3]",
        user=f"Clips:\n{candidate_list}",
    )
    picks = _extract_json(pick_text)
    if picks and 0 < picks[0] <= len(candidates):
        rec = candidates[picks[0] - 1]
    else:
        rec = candidates[0]

    return {
        "id": rec["path"],
        "transcript": rec["text"],
        "words": rec.get("words", []),
        "duration_ms": rec.get("duration_ms", 0),
    }


def _generate_music(mood_text: str, dialogue_ms: int) -> tuple[AudioSegment, int, str]:
    """Generate lo-fi instrumental via ElevenLabs Music API.

    1. ElevenLabs generates a composition plan (free, no credits)
    2. Claude edits the plan: removes vocals, inserts dialogue window, fixes the arc
    3. ElevenLabs composes from the edited plan

    Returns (audio, dialogue_start_ms, mood_description).
    """
    from elevenlabs.types.music_prompt import MusicPrompt
    from elevenlabs.types.song_section import SongSection

    client = ElevenLabs()
    claude = anthropic.Anthropic(api_key=os.environ.get("CLAUDE_API_KEY"))

    # Step 1: ElevenLabs generates a composition plan with musical arc (free)
    base_plan = client.music.composition_plan.create(
        prompt=f"lo-fi hip hop instrumental, chill, {mood_text}",
        music_length_ms=90000,
    )
    mood_desc = ", ".join(base_plan.positive_global_styles)

    # Serialize the plan for Claude
    plan_json = json.dumps({
        "positive_global_styles": list(base_plan.positive_global_styles),
        "negative_global_styles": list(base_plan.negative_global_styles),
        "sections": [
            {
                "section_name": s.section_name,
                "positive_local_styles": list(s.positive_local_styles),
                "negative_local_styles": list(s.negative_local_styles),
                "duration_ms": s.duration_ms,
            }
            for s in base_plan.sections
        ],
    }, indent=2)

    # Step 2: Claude edits the plan
    dialogue_section_ms = max(3000, dialogue_ms + 4000)
    edited_json = _llm(claude,
        system=f"""You are editing a music composition plan for an ElevenLabs lo-fi hip hop track.
The track will have real movie dialogue overlaid on it. Edit the plan so the music has a natural arc WITH a quiet "dialogue window" where the movie dialogue will be placed.

MUSICAL QUALITY RULES:
- positive_global_styles MUST include a specific key (e.g. "D minor", "F major", "A minor") and BPM (e.g. "75 BPM", "85 BPM" -- lo-fi is typically 60-90 BPM). This prevents dissonant chord clashes.
- Use DESCRIPTIVE style tags, not generic ones. Good: "warm rhodes piano with jazzy 7th chords", "mellow fingerpicked acoustic guitar", "dusty boom-bap drum loop with brushed snare". Bad: "piano", "guitar", "drums".
- Use negative_local_styles liberally to prevent unwanted sounds in each section.

STRUCTURE RULES:
- Any vocal sample / spoken word / whisper sections should be MOVED to the intro (before the dialogue window). They must NOT overlap with or appear after the dialogue window.
- INSERT exactly one section called "dialogue window" with duration_ms={dialogue_section_ms}. Place it EARLY -- first or second section (after a short 3-5s atmospheric intro at most).
- The dialogue window must have positive_local_styles: ["sparse ambient pads", "soft vinyl crackle", "gentle reverb atmosphere"] and negative_local_styles: ["drums", "bass", "busy", "loud", "vocals", "spoken word"]
- Arc: short atmospheric intro → dialogue window (sparse) → beat builds with more energy → development → outro winds down. The bulk of the musical journey happens AFTER the dialogue.
- Choose total duration between 60000ms and 120000ms (1-2 min). Melancholic = longer, upbeat = shorter. Each section minimum 3000ms.
- Add "instrumental" to positive_global_styles, add "singing", "vocals", "spoken word" to negative_global_styles.
- Keep all lines arrays empty (no lyrics).

Output ONLY valid JSON (no markdown, no explanation):
{{"positive_global_styles": [...], "negative_global_styles": [...], "sections": [{{"section_name": "...", "positive_local_styles": [...], "negative_local_styles": [...], "duration_ms": N}}, ...]}}""",
        user=f"Edit this plan:\n{plan_json}",
    )

    # Parse Claude's edited plan
    try:
        # Find JSON object in Claude's response
        start = edited_json.index("{")
        end = edited_json.rindex("}") + 1
        edited = json.loads(edited_json[start:end])
    except (ValueError, json.JSONDecodeError):
        # Fallback: simple 3-section plan
        edited = {
            "positive_global_styles": list(base_plan.positive_global_styles) + ["instrumental"],
            "negative_global_styles": list(base_plan.negative_global_styles) + ["vocals", "singing"],
            "sections": [
                {"section_name": "intro", "positive_local_styles": ["building", "warm", "atmospheric"],
                 "negative_local_styles": [], "duration_ms": 5000},
                {"section_name": "dialogue window", "positive_local_styles": ["sparse", "minimal", "ambient", "soft pads"],
                 "negative_local_styles": ["busy", "complex drums", "heavy bass", "loud"], "duration_ms": dialogue_section_ms},
                {"section_name": "main groove", "positive_local_styles": ["full", "warm", "rich"],
                 "negative_local_styles": [], "duration_ms": 45000},
                {"section_name": "outro", "positive_local_styles": ["fading", "warm", "closing"],
                 "negative_local_styles": [], "duration_ms": 15000},
            ],
        }

    # Build the final plan and find dialogue start
    dialogue_start = 0
    found_dialogue = False
    final_sections = []
    for s in edited["sections"]:
        dur = max(3000, s["duration_ms"])
        final_sections.append(
            SongSection(
                section_name=s["section_name"],
                positive_local_styles=s.get("positive_local_styles", []),
                negative_local_styles=s.get("negative_local_styles", []),
                duration_ms=dur,
                lines=[],
            )
        )
        if not found_dialogue and s["section_name"].lower() != "dialogue window":
            dialogue_start += dur
        elif s["section_name"].lower() == "dialogue window":
            found_dialogue = True

    # Log the arc
    for s in final_sections:
        tag = " << dialogue" if s.section_name.lower() == "dialogue window" else ""
        print(f"    {s.section_name}: {s.duration_ms/1000:.0f}s [{', '.join(s.positive_local_styles[:3])}]{tag}")

    plan = MusicPrompt(
        positive_global_styles=edited.get("positive_global_styles", list(base_plan.positive_global_styles)),
        negative_global_styles=edited.get("negative_global_styles", list(base_plan.negative_global_styles)),
        sections=final_sections,
    )

    # Step 3: Compose with flexible durations for better audio quality
    audio_iter = client.music.compose(
        composition_plan=plan,
        respect_sections_durations=False,
        output_format="mp3_44100_128",
    )
    audio_bytes = b"".join(audio_iter)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        f.write(audio_bytes)
        tmp_path = f.name
    audio = AudioSegment.from_mp3(tmp_path)
    Path(tmp_path).unlink()

    # Step 4: Detect actual dialogue window by finding the quietest region
    # The composition plan created a sparse section -- find it by volume analysis
    actual_start = _find_quiet_window(audio, dialogue_ms)
    print(f"    Detected quiet window at {actual_start/1000:.1f}s (planned {dialogue_start/1000:.1f}s)")

    return audio, actual_start, mood_desc


def _find_quiet_window(audio: AudioSegment, window_ms: int) -> int:
    """Find the quietest region in the audio that fits the dialogue.

    Scans the audio in 500ms steps, measuring average dBFS over a window.
    Returns the start offset (ms) of the quietest window.
    """
    step = 500
    best_start = 0
    best_loudness = 0  # dBFS is negative, so 0 is loudest

    # Skip first 2s and last 3s (fade in/out regions)
    scan_start = 2000
    scan_end = max(scan_start + window_ms, len(audio) - 3000 - window_ms)

    for pos in range(scan_start, scan_end, step):
        chunk = audio[pos:pos + window_ms]
        if len(chunk) < window_ms // 2:
            continue
        loudness = chunk.dBFS
        if loudness < best_loudness:
            best_loudness = loudness
            best_start = pos

    return best_start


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


def _lofi_mix(music: AudioSegment, dialogue: AudioSegment, dialogue_start: int) -> AudioSegment:
    """Mix music + dialogue. Music already has a sparse dialogue window from the composition plan.

    dialogue_start: ms offset where the dialogue window begins in the music.
    """
    from .radio_effects import normalize_volume

    # Center dialogue within the dialogue window (add 2s padding into window)
    offset = dialogue_start + 2000

    # Normalize volumes
    music = normalize_volume(music, target_dbfs=-10.0)

    # Light ducking during dialogue (-2dB) as safety net on top of the sparse section
    duck_fade = 500
    dialogue_duration = len(dialogue)
    before = music[:offset]
    during = music[offset:offset + dialogue_duration]
    after = music[offset + dialogue_duration:]
    if len(during) > duck_fade * 2:
        during_start = during[:duck_fade].fade(to_gain=-2, start=0, end=duck_fade)
        during_mid = during[duck_fade:-duck_fade] - 2
        during_end = during[-duck_fade:].fade(from_gain=-2, start=0, end=duck_fade)
        during = during_start + during_mid + during_end
    elif len(during) > 0:
        during = during - 2
    ducked_music = before + during + after

    # Process and overlay dialogue
    processed_dialogue = _lofi_process_dialogue(dialogue)
    processed_dialogue = normalize_volume(processed_dialogue, target_dbfs=-16.0)

    # Pad dialogue to align with music
    dialogue_padded = AudioSegment.silent(duration=offset) + processed_dialogue
    dialogue_padded = dialogue_padded + AudioSegment.silent(duration=max(0, len(ducked_music) - len(dialogue_padded)))
    dialogue_padded = dialogue_padded[:len(ducked_music)]

    # Mix
    mixed = ducked_music.overlay(dialogue_padded)

    # Fade in/out
    mixed = mixed.fade_in(2000).fade_out(3000)

    return mixed


def generate_lofi(message: str | None = None, lucky: bool = False) -> tuple[AudioSegment, dict]:
    """Generate a lo-fi track with movie dialogue.

    If lucky=True, picks a random clip and generates music around it.
    Otherwise runs the full Movie Speak pipeline to assemble clips,
    then wraps the assembled dialogue in generated lo-fi music.
    Returns (audio, metadata).
    """
    if lucky:
        # Lucky mode: random clip + generated music
        print("  \033[36mFeeling lucky... picking random clip\033[0m")
        clip = _get_random_clip()
        print(f"  \033[32m\u2713\033[0m \"{clip['transcript']}\"")
        dialogue_audio = load_clip(clip["id"], clip.get("words", []))
        dialogue_transcript = clip["transcript"]
    else:
        # Sing mode: run Movie Speak pipeline to assemble clips first
        print("  \033[36mRunning Movie Speak pipeline...\033[0m")
        clips = decompose_and_match_semantic(message, full_clips=True)
        if not clips:
            return None, {"error": "No clips found"}

        print("  \033[36mAssembling dialogue...\033[0m")
        t0 = time.time()
        dialogue_audio, timeline = assemble(clips, transitions=False, crossfade_ms=0)
        dialogue_transcript = " / ".join(c["transcript"] for c in clips if c.get("transcript"))
        print(f"  \033[32m\u2713\033[0m {len(dialogue_audio)}ms assembled ({time.time()-t0:.1f}s)")

    # Generate lo-fi music via ElevenLabs (composition plan + compose)
    print("  \033[36mGenerating lo-fi beat (ElevenLabs Music API)...\033[0m")
    t0 = time.time()
    mood_text = f"{dialogue_transcript}"
    if message:
        mood_text = f"{message} -- {dialogue_transcript}"
    music, dialogue_start, mood_desc = _generate_music(mood_text, dialogue_ms=len(dialogue_audio))
    print(f"  \033[32m\u2713\033[0m {mood_desc}")
    print(f"  \033[32m\u2713\033[0m {len(music)}ms generated, dialogue at {dialogue_start}ms ({time.time()-t0:.1f}s)")

    # Mix dialogue into lo-fi track
    print("  \033[36mMixing lo-fi track...\033[0m")
    t0 = time.time()
    mixed = _lofi_mix(music, dialogue_audio, dialogue_start)
    print(f"  \033[32m\u2713\033[0m {len(mixed)}ms mixed ({time.time()-t0:.1f}s)")

    metadata = {
        "clip_transcript": dialogue_transcript,
        "mood_prompt": mood_desc,
        "music_duration_ms": len(music),
        "total_duration_ms": len(mixed),
    }

    return mixed, metadata
