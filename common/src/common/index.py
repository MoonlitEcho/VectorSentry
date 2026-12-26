"""FAISS ANN index construction and search helpers.

Embeddings are L2-normalized at encode time (see common/embeddings.py), so
cosine similarity search reduces to inner-product search. That lets us use
FAISS's simplest exact index, IndexFlatIP, while still matching true cosine
similarity numerically -- exact search (not an approximate index like HNSW)
is deliberate here: the corpus is small enough (thousands of docs) that
exact search costs nothing, and it removes ANN approximation error as a
confound when we later attribute retrieval-quality changes to contamination.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import faiss
except ImportError as exc:  # pragma: no cover - dependency is required, not optional
    raise ImportError(
        "faiss-cpu is required (see pyproject.toml). Install with `pip install -e .`."
    ) from exc


# Default index used by build_index() when no backend is passed -- i.e. by
# every evaluation (common.metrics). Exact unless an experiment switches it
# with configure_index(), which the HNSW robustness study does: there, every
# strategy is scored on an approximate index, as a production system would be.
_SETTINGS: dict[str, Any] = {"backend": "flat", "hnsw_m": 32, "hnsw_ef_construction": 200, "hnsw_ef_search": 64}


def configure_index(backend: str = "flat", hnsw_m: int = 32, hnsw_ef_construction: int = 200,
                    hnsw_ef_search: int = 64) -> None:
    """Sets the index type build_index() builds by default ("flat" = exact,
    "hnsw" = FAISS HNSW graph with the given parameters)."""
    if backend in ("faiss", "exact"):
        backend = "flat"
    if backend not in ("flat", "hnsw"):
        raise ValueError(f"Unknown index backend {backend!r}; expected 'flat' or 'hnsw'.")
    _SETTINGS.update(backend=backend, hnsw_m=hnsw_m, hnsw_ef_construction=hnsw_ef_construction,
                     hnsw_ef_search=hnsw_ef_search)


def build_index(embeddings: np.ndarray, backend: str | None = None) -> faiss.Index:
    """Builds an inner-product FAISS index over `embeddings`: exact
    (IndexFlatIP) by default, or HNSW when configured."""
    backend = backend or _SETTINGS["backend"]
    dim = embeddings.shape[1]
    data = np.ascontiguousarray(embeddings, dtype=np.float32)
    if backend in ("flat", "faiss", "exact"):
        flat = faiss.IndexFlatIP(dim)
        flat.add(data)
        return flat
    if backend == "hnsw":
        graph = faiss.IndexHNSWFlat(dim, int(_SETTINGS["hnsw_m"]), faiss.METRIC_INNER_PRODUCT)
        graph.hnsw.efConstruction = int(_SETTINGS["hnsw_ef_construction"])
        graph.add(data)
        graph.hnsw.efSearch = int(_SETTINGS["hnsw_ef_search"])
        return graph
    raise ValueError(f"Unknown index backend {backend!r}")


def search(index: faiss.Index, query_embeddings: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Searches `index` for the top-k nearest neighbors of each query.

    Returns (scores, indices), each of shape (num_queries, k). `indices`
    are positions into whatever embedding matrix the index was built from.
    """
    scores, indices = index.search(np.ascontiguousarray(query_embeddings, dtype=np.float32), k)
    return scores, indices
