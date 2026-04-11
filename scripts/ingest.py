#!/usr/bin/env python3
"""Ingest transcripts + CLAP embeddings into turbopuffer for hybrid search."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import turbopuffer

DATA_DIR = Path(__file__).parent.parent / "data"
TRANSCRIPTS_FILE = DATA_DIR / "transcripts.jsonl"
EMBEDDINGS_FILE = DATA_DIR / "embeddings_text.npz"
NAMESPACE = "notbumblebee"
BATCH_SIZE = 200


def load_transcripts() -> dict:
    """Load transcripts indexed by relative path."""
    transcripts = {}
    with open(TRANSCRIPTS_FILE) as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                transcripts[rec["path"]] = rec
    return transcripts


def load_embeddings() -> tuple[np.ndarray, list[str]]:
    """Load CLAP embeddings and their path index."""
    data = np.load(EMBEDDINGS_FILE, allow_pickle=True)
    return data["embeddings"], data["paths"].tolist()


def main():
    print("Loading transcripts...")
    transcripts = load_transcripts()
    print(f"  {len(transcripts)} transcripts")

    print("Loading CLAP embeddings...")
    embeddings, embed_paths = load_embeddings()
    print(f"  {embeddings.shape[0]} embeddings, {embeddings.shape[1]} dims")

    # Build path -> embedding index
    embed_index = {path: i for i, path in enumerate(embed_paths)}

    # Join transcripts with embeddings
    rows = []
    skipped = 0
    for path, t in transcripts.items():
        if path not in embed_index:
            skipped += 1
            continue

        vec = embeddings[embed_index[path]].tolist()
        rows.append({
            "id": path,
            "vector": vec,
            "transcript": t["text"],
            "speaker_id": t["speaker_id"],
            "video_id": t["video_id"],
            "split": t["split"],
            "duration_ms": t.get("duration_ms", 0),
            "word_count": t.get("word_count", 0),
            "words_json": json.dumps(t.get("words", [])),
        })

    print(f"  {len(rows)} rows to upsert ({skipped} skipped, no embedding)")

    # Connect to turbopuffer
    tpuf = turbopuffer.Turbopuffer(
        api_key=os.environ["TURBOPUFFER_API_KEY"],
        region="gcp-us-central1",
    )
    ns = tpuf.namespace(NAMESPACE)

    # Upsert in batches
    start = time.time()
    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i : i + BATCH_SIZE]
        ns.write(
            upsert_rows=batch,
            distance_metric="cosine_distance",
            schema={
                "transcript": {
                    "type": "string",
                    "full_text_search": True,
                },
            },
        )
        done = min(i + BATCH_SIZE, len(rows))
        elapsed = time.time() - start
        print(f"  [{done}/{len(rows)}] {elapsed:.1f}s")

    elapsed = time.time() - start
    print(f"\nDone in {elapsed:.1f}s: {len(rows)} rows upserted to '{NAMESPACE}'")


if __name__ == "__main__":
    main()
