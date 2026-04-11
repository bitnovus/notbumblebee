#!/usr/bin/env python3
"""Generate CLAP audio embeddings for all wav clips in the dataset."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

DATASET_DIR = Path(__file__).parent.parent / "vox_movies"
TRANSCRIPTS_FILE = Path(__file__).parent.parent / "data" / "transcripts.jsonl"
OUTPUT_FILE = Path(__file__).parent.parent / "data" / "embeddings.npz"
BATCH_SIZE = 64


def collect_wav_files():
    """Collect all wav paths, skipping macOS resource forks."""
    wavs = []
    for root, _, files in os.walk(DATASET_DIR):
        for f in files:
            if f.endswith(".wav") and not f.startswith("._"):
                wavs.append(Path(root) / f)
    wavs.sort()
    return wavs


def main():
    from laion_clap import CLAP_Module

    print("Loading CLAP model...")
    model = CLAP_Module(enable_fusion=False)
    model.load_ckpt()  # downloads default checkpoint on first run
    print("CLAP model loaded")

    # Collect all wav files
    all_wavs = collect_wav_files()
    print(f"Found {len(all_wavs)} wav files")

    # Build relative path list for ID matching
    rel_paths = [str(w.relative_to(DATASET_DIR)) for w in all_wavs]
    abs_paths = [str(w) for w in all_wavs]

    # Process in batches
    all_embeddings = []
    start = time.time()

    for i in range(0, len(abs_paths), BATCH_SIZE):
        batch = abs_paths[i : i + BATCH_SIZE]
        embeddings = model.get_audio_embedding_from_filelist(batch, use_tensor=False)
        all_embeddings.append(embeddings)

        done = min(i + BATCH_SIZE, len(abs_paths))
        elapsed = time.time() - start
        rate = done / elapsed if elapsed > 0 else 0
        eta = (len(abs_paths) - done) / rate if rate > 0 else 0
        print(f"  [{done}/{len(abs_paths)}] {rate:.1f}/s, ETA {eta:.0f}s")

    # Stack all embeddings
    embeddings_matrix = np.vstack(all_embeddings)
    print(f"Embedding matrix shape: {embeddings_matrix.shape}")

    # Save as npz with paths as index
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_FILE,
        embeddings=embeddings_matrix,
        paths=np.array(rel_paths),
    )
    elapsed = time.time() - start
    print(f"Saved to {OUTPUT_FILE} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
