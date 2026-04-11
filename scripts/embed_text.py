#!/usr/bin/env python3
"""Generate OpenAI text embeddings for all transcripts."""

import json
import os
import time
from pathlib import Path

import numpy as np
from openai import OpenAI

DATA_DIR = Path(__file__).parent.parent / "data"
TRANSCRIPTS_FILE = DATA_DIR / "transcripts.jsonl"
OUTPUT_FILE = DATA_DIR / "embeddings_text.npz"
BATCH_SIZE = 200  # OpenAI supports up to 2048 per batch


def main():
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    print("Loading transcripts...")
    records = []
    for line in open(TRANSCRIPTS_FILE):
        rec = json.loads(line.strip())
        if rec.get("text", "").strip():
            records.append(rec)
    print(f"  {len(records)} transcripts")

    paths = [r["path"] for r in records]
    texts = [r["text"] for r in records]

    all_embeddings = []
    start = time.time()

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        resp = client.embeddings.create(
            model="text-embedding-3-large",
            input=batch,
        )
        batch_embs = [e.embedding for e in resp.data]
        all_embeddings.extend(batch_embs)

        done = min(i + BATCH_SIZE, len(texts))
        elapsed = time.time() - start
        print(f"  [{done}/{len(texts)}] {elapsed:.1f}s")

    embeddings_matrix = np.array(all_embeddings, dtype=np.float32)
    print(f"  Shape: {embeddings_matrix.shape}")

    np.savez_compressed(
        OUTPUT_FILE,
        embeddings=embeddings_matrix,
        paths=np.array(paths),
    )
    print(f"  Saved to {OUTPUT_FILE} in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
