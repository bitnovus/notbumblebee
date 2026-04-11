# notbumblebee

Speak through movie clips. Type anything, hear it expressed through real movie dialogue -- like Bumblebee from Transformers.

Built for [ElevenLabs x turbopuffer Hack #4](https://hacks.elevenlabs.io/hackathons/3).

## How it works

1. **You type** a message ("Get out of my house and never come back")
2. **Claude** decomposes it into searchable concepts
3. **turbopuffer** finds matching clips via hybrid BM25 + text embedding ANN search
4. **Claude** picks the best clips from hundreds of candidates
5. **ElevenLabs** adds radio transition SFX and transcribes the output
6. **You hear** movie characters saying it for you ("We command you to depart and go! There's no coming back")

## Stack

- **turbopuffer** -- hybrid BM25 full-text + vector ANN search (text-embedding-3-large, 3072d)
- **ElevenLabs** -- Scribe v2 transcription, Sound Effects API for radio transitions
- **Claude Sonnet 4.6** -- concept decomposition, clip selection, QA verification
- **OpenAI** -- text-embedding-3-large for semantic similarity vectors
- **pydub** -- audio assembly

## Setup

### Prerequisites

- Python 3.13+
- API keys for: turbopuffer, ElevenLabs, Anthropic (Claude), OpenAI

### Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install turbopuffer elevenlabs anthropic openai pydub fastapi uvicorn
```

### API Keys

Create a `.env` file:

```
ELEVENLABS_API_KEY=sk_...
TURBOPUFFER_API_KEY=tpuf_...
CLAUDE_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
```

### Data Pipeline (one-time)

These scripts process the VoxMovies dataset (~10K movie audio clips):

```bash
export $(cat .env | xargs)

# 1. Transcribe all clips with ElevenLabs Scribe v2 (~5 min)
python3 scripts/transcribe.py

# 2. Generate text embeddings with OpenAI (~1 min)
python3 scripts/embed_text.py

# 3. Ingest into turbopuffer (~1 min)
python3 scripts/ingest.py

# 4. Generate radio transition SFX via ElevenLabs Sound Effects
python3 scripts/generate_sfx.py
```

### Run

**Web app:**

```bash
export $(cat .env | xargs)
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000

**CLI:**

```bash
export $(cat .env | xargs)

# Movie Speak mode (default) -- semantic clip matching
python3 -m src "I like pancakes"

# Literal mode -- exact word-by-word bin packing
python3 -m src --literal "I need to find the truth before it is too late"
```

## Modes

**Movie Speak** (default): Finds 1-3 movie clips that *convey the meaning* of your message. Uses Claude to decompose concepts, search turbopuffer, and pick the best clips. Like how Bumblebee actually speaks in the films.

**Literal**: Greedy left-to-right word matching. Tries to reconstruct your exact words from clip fragments. Falls back to ElevenLabs TTS for words not in the dataset.

## Dataset

[VoxMovies](https://arxiv.org/abs/2010.15716) -- 10,189 short movie dialogue clips from 861 speakers.

> Brown, A., Huh, J., Nagrani, A., Chung, J.S., Zisserman, A. "Playing a Part: Speaker Verification at the Movies." ICASSP 2021.
