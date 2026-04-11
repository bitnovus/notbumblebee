"""ElevenLabs TTS backfill for phrases with no good clip match."""

import tempfile
from pathlib import Path

from elevenlabs import ElevenLabs
from pydub import AudioSegment


def generate_backfill(phrase: str, output_path: Path | None = None) -> AudioSegment:
    """Generate TTS audio for a phrase using ElevenLabs, with radio-style post-processing."""
    client = ElevenLabs()

    # Generate TTS audio
    audio_iter = client.text_to_speech.convert(
        text=phrase,
        voice_id="JBFqnCBsd6RMkjVDRZzb",  # "George" -- classic male voice
        model_id="eleven_turbo_v2_5",
        output_format="mp3_44100_128",
    )

    # Collect bytes
    audio_bytes = b"".join(audio_iter)

    # Write to temp file and load as AudioSegment
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        f.write(audio_bytes)
        tmp_path = f.name

    audio = AudioSegment.from_mp3(tmp_path)
    Path(tmp_path).unlink()

    # Apply radio effect: bandpass filter to simulate AM radio
    # (volume normalization is handled by the assembler)
    audio = audio.high_pass_filter(300).low_pass_filter(3400)

    if output_path:
        audio.export(str(output_path), format="wav")

    return audio
