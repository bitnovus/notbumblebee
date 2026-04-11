"""Radio-style audio effects using pydub built-in filters."""

import random
from pathlib import Path

from pydub import AudioSegment

SFX_DIR = Path(__file__).parent.parent / "data" / "sfx_cache"


def load_sfx_library() -> dict[str, list[AudioSegment]]:
    """Load pre-generated SFX from cache, grouped by type."""
    library = {"static": [], "dial": [], "channel": [], "hum": [], "on": []}

    if not SFX_DIR.exists():
        return library

    for f in SFX_DIR.iterdir():
        if not f.suffix == ".mp3":
            continue
        audio = AudioSegment.from_mp3(str(f))
        name = f.stem
        if name.startswith("static"):
            library["static"].append(audio)
        elif name.startswith("dial"):
            library["dial"].append(audio)
        elif name.startswith("channel"):
            library["channel"].append(audio)
        elif name.startswith("radio_hum"):
            library["hum"].append(audio)
        elif name.startswith("radio_on"):
            library["on"].append(audio)

    return library


def random_transition(library: dict[str, list[AudioSegment]]) -> AudioSegment | None:
    """Pick a random radio/TV channel change transition SFX."""
    candidates = library.get("static", []) + library.get("dial", []) + library.get("channel", [])
    if not candidates:
        return None
    return random.choice(candidates)


def apply_radio_filter(audio: AudioSegment) -> AudioSegment:
    """Apply AM radio bandpass filter to an audio clip."""
    return audio.high_pass_filter(300).low_pass_filter(3400)


def normalize_volume(audio: AudioSegment, target_dbfs: float = -20.0) -> AudioSegment:
    """Normalize audio to a target volume level."""
    change = target_dbfs - audio.dBFS
    return audio.apply_gain(change)
