"""Exact top-k inner-product search in memory-bounded query batches.

Several places (impression traffic, the replay canary, the replay-based
action-effect estimates) need the exact, rank-ordered top-k documents for a
set of queries. Doing it as one `queries @ docs.T` matrix is fine for a few
thousand documents but needs tens of gigabytes for a full-size corpus (15k
queries x 523k Quora documents = 31 GB of float32 scores). Batching the
queries gives exactly the same result with bounded memory.
"""

from __future__ import annotations

import numpy as np

# About 800 MB of float32 scores per batch.
_MAX_SCORES_PER_BATCH = 200_000_000


def ranked_top_k(query_embeddings: np.ndarray, doc_embeddings: np.ndarray, k: int) -> np.ndarray:
    """(n_queries, k) document indices, best first, by inner product."""
    k = min(k, doc_embeddings.shape[0])
    n = len(query_embeddings)
    out = np.empty((n, k), dtype=np.int64)
    batch = max(1, _MAX_SCORES_PER_BATCH // max(1, doc_embeddings.shape[0]))
    for start in range(0, n, batch):
        scores = query_embeddings[start : start + batch] @ doc_embeddings.T
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1)
        out[start : start + batch] = np.take_along_axis(top, order, axis=1)
    return out
