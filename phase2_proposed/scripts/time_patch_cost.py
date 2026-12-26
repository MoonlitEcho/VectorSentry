"""CLI: measures the compute cost of a patch relative to a full re-embed.

A full re-embed runs the serving encoder (all-MiniLM-L6-v2, CPU, batch 64,
"title + text" as in common.embeddings) on the document text. A patch applies
the affine ridge map of Eq. (3) to the stored vector and renormalises it. The
patch's cost depends only on the matrix shape (384 x 384), so a random map of
that shape is timed; fitting the real map does not change the arithmetic.

Takes about a minute on a laptop CPU. Uses the locally cached SciFact corpus
and model (no downloads).

Usage:
    python phase2_proposed/scripts/time_patch_cost.py
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import numpy as np  # noqa: E402
from datasets import load_dataset  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

N_DOCS, BATCH, REPEATS = 512, 64, 3


def main() -> None:
    corpus = load_dataset("BeIR/scifact", "corpus", split="corpus")
    texts = [f"{r['title']} {r['text']}".strip() for r in corpus.select(range(N_DOCS))]
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    model.encode(texts[:BATCH], batch_size=BATCH)  # warm-up

    embed_s = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        vecs = model.encode(texts, batch_size=BATCH, normalize_embeddings=True)
        embed_s.append(time.perf_counter() - t0)

    rng = np.random.default_rng(0)
    w = rng.standard_normal((vecs.shape[1], vecs.shape[1])).astype(np.float32)
    b = rng.standard_normal(vecs.shape[1]).astype(np.float32)
    patch_s = []
    for _ in range(REPEATS * 20):
        t0 = time.perf_counter()
        out = vecs @ w + b
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        patch_s.append(time.perf_counter() - t0)

    per_embed = np.median(embed_s) / N_DOCS
    per_patch = np.median(patch_s) / N_DOCS
    print(f"documents: {N_DOCS}, mean words: {np.mean([len(t.split()) for t in texts]):.0f}")
    print(f"re-embed: {per_embed * 1e3:.2f} ms/document (median of {REPEATS} runs)")
    print(f"patch:    {per_patch * 1e6:.2f} us/document (median of {REPEATS * 20} runs)")
    print(f"patch / re-embed compute ratio: {per_patch / per_embed:.1e}")


if __name__ == "__main__":
    main()
