#!/usr/bin/env python3
"""Pre-generate radio transition SFX using ElevenLabs Sound Effects API."""

from pathlib import Path

from elevenlabs import ElevenLabs

SFX_DIR = Path(__file__).parent.parent / "data" / "sfx_cache"

PROMPTS = [
    ("static_short_1", "soft warm vinyl record crackle and pop", 0.5),
    ("static_short_2", "gentle lo-fi tape hiss, warm and muffled", 0.5),
    ("static_short_3", "soft analog radio static, warm and low", 0.5),
    ("dial_tune_1", "warm old radio dial turning, gentle static, muffled", 0.5),
    ("dial_tune_2", "soft analog radio frequency drift, warm hum with light crackle", 0.5),
    ("dial_tune_3", "gentle vintage radio tuning between stations, warm and mellow", 0.5),
    ("channel_surf_1", "soft radio channel change with warm vinyl crackle", 0.5),
    ("channel_surf_2", "muffled radio station switch, gentle tape wobble", 0.5),
    ("radio_hum", "low continuous radio background hum and faint static", 3.0),
    ("radio_on", "old radio warming up, gentle hum building softly", 0.5),
]


def main():
    client = ElevenLabs()
    SFX_DIR.mkdir(parents=True, exist_ok=True)

    for name, prompt, duration in PROMPTS:
        out_path = SFX_DIR / f"{name}.mp3"
        if out_path.exists():
            print(f"  skip {name} (already exists)")
            continue

        print(f"  generating {name}: {prompt} ({duration}s)")
        audio_iter = client.text_to_sound_effects.convert(
            text=prompt,
            duration_seconds=duration,
            output_format="mp3_44100_128",
        )

        audio_bytes = b"".join(audio_iter)
        out_path.write_bytes(audio_bytes)
        print(f"    saved {out_path} ({len(audio_bytes)} bytes)")

    print(f"\nDone! {len(PROMPTS)} SFX in {SFX_DIR}")


if __name__ == "__main__":
    main()
