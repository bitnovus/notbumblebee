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
    vibes = [
        "Pick the clip with the strongest EMOTION -- love, loss, anger, joy. Something that hits hard.",
        "Pick the clip that's the most POETIC or philosophical -- something that makes you think.",
        "Pick the clip that's the most CONFIDENT or badass -- swagger, defiance, self-assurance.",
        "Pick the clip that's the most FUNNY or absurd -- unexpected, ironic, makes you smile.",
        "Pick the clip that feels most like a MEMORY -- nostalgia, reflection, a moment frozen in time.",
        "Pick the clip with the most TENSION or urgency -- something that grips you.",
    ]
    vibe = random.choice(vibes)
    pick_text = _llm(claude,
        system=f"{vibe} It should feel meaningful as a lo-fi sample. Avoid generic filler dialogue. Output ONLY a JSON array with one number, e.g. [3]",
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


def _generate_music(mood_text: str, dialogue_ms: int, skip_claude_edit: bool = False) -> tuple[AudioSegment, int, str]:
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

    # Step 1: Claude picks a lo-fi subgenre based on the dialogue
    subgenre = _llm(claude,
        system="""Pick a lo-fi subgenre and describe the sonic palette in 10-15 words. Output format: "subgenre, sonic description"

If the user specified a vibe/mood, that OVERRIDES the dialogue for subgenre selection. "midnight drive" = lo-fi drive. "rainy afternoon" = acoustic or ambient. "3am thoughts" = ambient or lo-fi soul. Trust the user's intent.

Subgenres: lo-fi hip hop, chillhop, ambient lo-fi, jazzhop, lo-fi soul, lo-fi house, acoustic lo-fi, vaporwave lo-fi, lo-fi japan, lo-fi drive

Examples:
- "lo-fi hip hop, punchy vinyl drums, warm vibraphone chords, head-nodding groove"
- "ambient lo-fi, shimmering synth pads, distant wind chimes, floating texture"
- "lo-fi soul, groovy wurlitzer licks, snappy finger drums, feel-good warmth"
- "acoustic lo-fi, sunny nylon guitar, light hand percussion, cozy afternoon"
- "lo-fi drive, steady highway drums, rolling bassline, bright synth arpeggios, 90 BPM cruise"
- "jazzhop, playful flute melody, walking upright bass, brushed snare swing"

Be creative with the sonic description -- paint a picture, don't just list instruments. Lo-fi drive should feel like MOVEMENT -- not slow downtempo.

IMPORTANT: Do NOT default to Rhodes piano. Rotate lead instruments: muted trumpet, nylon guitar, vibraphone, wurlitzer, mellotron, flute, harmonica, synth pad, marimba, kalimba, organ, electric piano. Pick something UNEXPECTED for the mood.""",
        user=f"Vibe and dialogue: \"{mood_text}\"",
    ).strip().strip('"')
    print(f"  \033[32m\u2713\033[0m Subgenre: {subgenre}")

    # ElevenLabs generates a composition plan with musical arc (free)
    # The subgenre string already contains the musical mood description
    dialogue_section_ms = max(3000, dialogue_ms + 4000)
    base_plan = client.music.composition_plan.create(
        prompt=f"{subgenre}. Instrumental only, no vocals or spoken word. "
               f"Include a quiet sparse section early in the track (around {dialogue_section_ms}ms long) "
               f"with just ambient pads and vinyl crackle -- this is where movie dialogue will be overlaid. "
               f"Build the beat after that quiet section. The track should have a journey: "
               f"atmosphere → quiet moment → beat drops → peak → fade out.",
        music_length_ms=90000,
    )
    mood_desc = ", ".join(base_plan.positive_global_styles)

    # Step 2: Edit the plan
    if skip_claude_edit:
        # Bypass Claude: mechanically inject dialogue window into ElevenLabs' plan
        print("  \033[33mSkipping Claude edit -- using ElevenLabs plan directly\033[0m")
        sections = list(base_plan.sections)
        # Filter vocals, insert dialogue window after first section
        filtered = [s for s in sections if not any(kw in s.section_name.lower() or kw in " ".join(s.positive_local_styles).lower()
                    for kw in ("vocal", "voice", "spoken", "whisper", "singing"))]
        if not filtered:
            filtered = sections
        # Shrink sections to make room for dialogue
        total = sum(s.duration_ms for s in filtered)
        shrink = max(0.7, (total - dialogue_section_ms) / total) if total > 0 else 1
        edited_sections = []
        first = filtered[0]
        intro_dur = max(3000, min(int(first.duration_ms * shrink), 5000))
        edited_sections.append({"section_name": first.section_name, "positive_local_styles": list(first.positive_local_styles),
                                "negative_local_styles": list(first.negative_local_styles), "duration_ms": intro_dur})
        edited_sections.append({"section_name": "dialogue window", "positive_local_styles": ["sparse ambient pads", "soft vinyl crackle", "gentle reverb atmosphere"],
                                "negative_local_styles": ["drums", "bass", "loud", "vocals"], "duration_ms": dialogue_section_ms})
        for s in filtered[1:]:
            edited_sections.append({"section_name": s.section_name, "positive_local_styles": list(s.positive_local_styles),
                                    "negative_local_styles": list(s.negative_local_styles), "duration_ms": max(3000, int(s.duration_ms * shrink))})
        edited = {
            "positive_global_styles": list(base_plan.positive_global_styles) + ["instrumental"],
            "negative_global_styles": list(base_plan.negative_global_styles) + ["vocals", "singing"],
            "sections": edited_sections,
        }
    else:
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

        # Claude edits the plan -- prescriptive about instruments and energy per section
        edited_json = _llm(claude,
            system=f"""Rewrite this ElevenLabs composition plan. Be PRESCRIPTIVE about what instruments play in each section.

The subgenre is: {subgenre}

RULE: Do NOT use Rhodes piano as the lead instrument unless the subgenre explicitly calls for it. Instead pick from: nylon guitar, vibraphone, wurlitzer, muted trumpet, flute, harmonica, synth pad, marimba, kalimba, organ, mellotron, electric sitar, celeste, accordion. Be SPECIFIC about the sound (e.g. "warm nylon guitar with chorus effect" not just "guitar").

Chord progression -- MATCH THE SUBGENRE, transpose to your chosen key:
- hip hop/boom-bap: Fmin9 - Bbmin7 - C7#9 - Fmin9 (minor turnaround) or Cmin9 - Bbmaj7 (simple loop)
- jazzhop: Gmin7 - C7#5 - Fmaj9 - Dmin11 (ii-V-I-vi) or Cmaj7 - Am7 - Dm7 - G7#5 (jazz turnaround)
- ambient: Cmaj7 - Em7 (simple, open) or Dm - Am - Em (modal, no 7ths)
- soul/R&B: Ebmaj9 - Abmaj13 (warm major) or Fmin9 - Dbmaj7 - Ebmaj9 - Fmin9 (cinematic)
- lo-fi house: Am - G - F - E (4-chord house) or Dm - Bb - C (driving)
- acoustic: C - Am - F - G (folk) or Em - C - G - D (open)
- vaporwave: Fmaj7 - Dm7 (dreamy) or Cmaj7 - Ebmaj7 (chromatic shift)
- lo-fi japan: Am - Em - F - C (pentatonic) or Dm - Bbmaj7 - Am (wabi-sabi)
- lo-fi drive: Dm - Am - C - G (forward motion) or Em - G - D - A (open highway)

GLOBAL STYLES (6-8 tags): key, BPM (80-95 -- lo-fi doesn't have to be slow!), chord progression name, the subgenre name, "instrumental", and 2-3 specific instruments/textures. Also "vinyl crackle" or "tape hiss".
NEGATIVE GLOBALS: "singing", "vocals", "spoken word", "melancholy", "sad", "depressing", "haunted", "moody", "dark", and 1-2 things to avoid for this subgenre. Lo-fi should feel WARM and INVITING, not brooding.

SECTIONS -- exactly 5, prescribe SPECIFIC instruments for each:

1. "intro": 1-2 instruments only. Negative: drums, bass.
2. "dialogue window" (duration_ms={dialogue_section_ms}): positive: ["sparse reverb pad", "soft vinyl crackle", "gentle atmosphere"], negative: ["drums", "bass", "melody", "loud"]
3. "groove": Beat enters. Name SPECIFIC drum sound + bass + melodic element.
4. "peak": Everything playing. Add 1-2 NEW elements on top.
5. "outro": Strip back. Name what STAYS and what DROPS.

Pick durations that feel right for the subgenre (total 70-90s). Be ORIGINAL with instrument choices. Surprise me.

Each section: 2-4 positive tags, 0-2 negative tags. Tags are SHORT (2-4 words). No sentences.
Total ~70-90s. No lyrics. Remove any vocal/spoken word sections from the original.

Output ONLY compact JSON:
{{"positive_global_styles":[...],"negative_global_styles":[...],"sections":[{{"section_name":"...","positive_local_styles":[...],"negative_local_styles":[...],"duration_ms":N}}]}}""",
            user=f"Rewrite this plan:\n{plan_json}",
        )

        # Parse Claude's edited plan
        try:
            clean = edited_json.strip()
            if "```" in clean:
                parts = clean.split("```")
                for part in parts:
                    part = part.strip()
                    if part.startswith("json"):
                        part = part[4:].strip()
                    if part.startswith("{"):
                        clean = part
                        break

            start = clean.index("{")
            end = clean.rindex("}") + 1
            raw_json = clean[start:end]

            import re as _re
            raw_json = _re.sub(r',\s*([}\]])', r'\1', raw_json)
            edited = json.loads(raw_json)

            if "sections" not in edited or not edited["sections"]:
                raise ValueError("Missing sections")
        except (ValueError, json.JSONDecodeError) as e:
            print(f"  \033[31mPlan parse failed: {e}\033[0m")
            print(f"  \033[31mRaw: {edited_json[:300]}\033[0m")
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

    # Log the full plan to stdout (captured by SSE for frontend)
    print(f"__PLAN__{json.dumps(edited, indent=2)}")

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

    # Log the arc and emit structured event for frontend
    arc_sections = []
    for s in final_sections:
        is_dialogue = s.section_name.lower() == "dialogue window"
        tag = " << dialogue" if is_dialogue else ""
        print(f"    {s.section_name}: {s.duration_ms/1000:.0f}s [{', '.join(s.positive_local_styles[:3])}]{tag}")
        arc_sections.append({
            "name": s.section_name,
            "duration_ms": s.duration_ms,
            "styles": list(s.positive_local_styles[:3]),
            "dialogue": is_dialogue,
        })
    print(f"__ARC__{json.dumps(arc_sections)}")

    plan = MusicPrompt(
        positive_global_styles=edited.get("positive_global_styles", list(base_plan.positive_global_styles)),
        negative_global_styles=edited.get("negative_global_styles", list(base_plan.negative_global_styles)),
        sections=final_sections,
    )

    # Save the plan sent to ElevenLabs
    OUTPUT_DIR = Path(__file__).parent.parent / "output"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plan_file = OUTPUT_DIR / f"plan_{int(time.time())}.txt"
    plan_file.write_text(json.dumps({
        "positive_global_styles": list(plan.positive_global_styles),
        "negative_global_styles": list(plan.negative_global_styles),
        "sections": [
            {"section_name": s.section_name, "positive_local_styles": list(s.positive_local_styles),
             "negative_local_styles": list(s.negative_local_styles), "duration_ms": s.duration_ms}
            for s in plan.sections
        ],
    }, indent=2))
    print(f"  \033[32m\u2713\033[0m Plan saved to {plan_file.name}")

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

    # Step 4: Extract BPM from the plan for beat-snapping
    import re as _re
    bpm = 80  # default lo-fi BPM
    for style in edited.get("positive_global_styles", []):
        m = _re.search(r'(\d+)\s*BPM', style, _re.IGNORECASE)
        if m:
            bpm = int(m.group(1))
            break

    # Step 5: Detect actual dialogue window and snap to nearest bar
    actual_start = _find_quiet_window(audio, dialogue_ms, bpm)
    bar_ms = (60 / bpm) * 4 * 1000
    print(f"    {bpm} BPM, bar={bar_ms:.0f}ms, dialogue at {actual_start/1000:.1f}s (planned {dialogue_start/1000:.1f}s)")

    return audio, actual_start, mood_desc


def _find_quiet_window(audio: AudioSegment, window_ms: int, bpm: int = 80) -> int:
    """Find the quietest region in the audio that fits the dialogue, snapped to a bar boundary.

    Scans the audio in 500ms steps, finds the quietest window between 5-30s,
    then snaps to the nearest downbeat (bar start) based on BPM.
    """
    step = 500
    best_start = 0
    best_loudness = 0  # dBFS is negative, so 0 is loudest

    # Scan between 5-30s -- give the intro time to breathe, but keep dialogue early
    scan_start = 5000
    scan_end = min(30000, max(scan_start + window_ms, len(audio) - 3000 - window_ms))

    for pos in range(scan_start, scan_end, step):
        chunk = audio[pos:pos + window_ms]
        if len(chunk) < window_ms // 2:
            continue
        loudness = chunk.dBFS
        if loudness < best_loudness:
            best_loudness = loudness
            best_start = pos

    # Snap to nearest bar boundary (downbeat)
    bar_ms = (60 / bpm) * 4 * 1000  # ms per bar in 4/4 time
    bar_number = round(best_start / bar_ms)
    snapped = int(bar_number * bar_ms)

    # Clamp within scan range
    snapped = max(scan_start, min(snapped, scan_end))

    return snapped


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
        print('__STAGE__{"step":1,"total":4,"name":"Finding dialogue","status":"active"}')
        print("  \033[36mFeeling lucky... picking random clip\033[0m")
        clip = _get_random_clip()
        print(f"  \033[32m\u2713\033[0m \"{clip['transcript']}\"")
        dialogue_audio = load_clip(clip["id"], clip.get("words", []))
        dialogue_transcript = clip["transcript"]
        print('__STAGE__{"step":1,"total":4,"name":"Finding dialogue","status":"done"}')
        print('__STAGE__{"step":2,"total":4,"name":"Picking dialogue","status":"skipped"}')
    else:
        print('__STAGE__{"step":1,"total":4,"name":"Searching clips","status":"active"}')
        clips = decompose_and_match_semantic(message, full_clips=True, lofi=True)
        if not clips:
            return None, {"error": "No clips found"}
        print('__STAGE__{"step":1,"total":4,"name":"Searching clips","status":"done"}')

        print('__STAGE__{"step":2,"total":4,"name":"Picking dialogue","status":"active"}')
        t0 = time.time()
        dialogue_audio, timeline = assemble(clips, transitions=False, crossfade_ms=0)
        dialogue_transcript = " / ".join(c["transcript"] for c in clips if c.get("transcript"))
        print(f"  \033[32m\u2713\033[0m {len(dialogue_audio)}ms assembled ({time.time()-t0:.1f}s)")
        print('__STAGE__{"step":2,"total":4,"name":"Picking dialogue","status":"done"}')

    # Generate lo-fi music via ElevenLabs (composition plan + compose)
    print('__STAGE__{"step":3,"total":4,"name":"Composing music","status":"active"}')
    t0 = time.time()
    mood_text = f"{dialogue_transcript}"
    if message:
        mood_text = f"{message} -- {dialogue_transcript}"
    skip_edit = os.environ.get("SKIP_CLAUDE_EDIT", "false").lower() in ("1", "true", "yes")
    music, dialogue_start, mood_desc = _generate_music(mood_text, dialogue_ms=len(dialogue_audio), skip_claude_edit=skip_edit)
    print(f"  \033[32m\u2713\033[0m {mood_desc}")
    print(f"  \033[32m\u2713\033[0m {len(music)}ms generated, dialogue at {dialogue_start}ms ({time.time()-t0:.1f}s)")

    print('__STAGE__{"step":3,"total":4,"name":"Composing music","status":"done"}')

    # Mix dialogue into lo-fi track
    print('__STAGE__{"step":4,"total":4,"name":"Mixing track","status":"active"}')
    print("  \033[36mMixing lo-fi track...\033[0m")
    t0 = time.time()
    mixed = _lofi_mix(music, dialogue_audio, dialogue_start)
    print(f"  \033[32m\u2713\033[0m {len(mixed)}ms mixed ({time.time()-t0:.1f}s)")
    print('__STAGE__{"step":4,"total":4,"name":"Mixing track","status":"done"}')

    metadata = {
        "clip_transcript": dialogue_transcript,
        "mood_prompt": mood_desc,
        "music_duration_ms": len(music),
        "total_duration_ms": len(mixed),
        "dialogue_start_ms": dialogue_start,
        "dialogue_duration_ms": len(dialogue_audio),
    }

    return mixed, metadata
