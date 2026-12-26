"""Embedding computation with on-disk caching.

Embedding the full corpus with a given model is the expensive step and is
contamination-ratio-independent -- every ratio just picks a different subset
of documents to take from generation A vs generation B. So we embed the
FULL corpus with each generation exactly once, cache the result, and let
`common.benchmark` build each ratio's mixed-generation matrix with cheap
numpy indexing instead of re-embedding. This is what makes iterating over
five contamination ratios take seconds, not five embedding passes.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from common.data import Document


def embed_texts(
    texts: list[str],
    model_name: str,
    cache_path: Path | None = None,
    batch_size: int = 64,
) -> np.ndarray:
    """Encodes a list of raw strings into a normalized embedding matrix of
    shape (len(texts), model_dim).

    Embeddings are L2-normalized at encode time (`normalize_embeddings=True`)
    so that cosine similarity search reduces to a plain inner-product search
    -- this lets `common.index` use FAISS's simplest exact index
    (IndexFlatIP) while still matching true cosine similarity numerically.
    """
    if cache_path is not None and cache_path.exists():
        return np.load(cache_path)

    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embeddings)

    return embeddings


def document_text(document: Document) -> str:
    return f"{document.title} {document.text}".strip()


def embed_documents(
    documents: list[Document],
    model_name: str,
    cache_path: Path | None = None,
    batch_size: int = 64,
) -> np.ndarray:
    """Encodes `title + text` for each document -- see `embed_texts`."""
    texts = [document_text(d) for d in documents]
    return embed_texts(texts, model_name, cache_path, batch_size)


def model_slug(model_name: str) -> str:
    return model_name.replace("/", "__").replace(" ", "_")


class EmbeddingStore:
    """Per-(dataset, model) vectors keyed by document or query ID, shared by
    every benchmark built from that dataset.

    Benchmarks are cached per (corpus sample, seed, model pair), so without
    this store every new seed or model pairing re-embedded documents that
    another benchmark had already embedded with the same model. The store
    embeds each (dataset, model, ID) once. Files are replaced atomically, so
    a process reading the store never sees a half-written file.
    """

    def __init__(self, root: Path, dataset: str, model_name: str, kind: str):
        self.dir = Path(root) / "embstore" / dataset / model_slug(model_name)
        self.kind = kind  # "docs" or "queries"
        self.model_name = model_name

    @property
    def _ids_path(self) -> Path:
        return self.dir / f"{self.kind}_ids.npy"

    @property
    def _vecs_path(self) -> Path:
        return self.dir / f"{self.kind}_vecs.npy"

    def load(self) -> tuple[np.ndarray, np.ndarray]:
        if self._ids_path.exists() and self._vecs_path.exists():
            return np.load(self._ids_path), np.load(self._vecs_path)
        return np.array([], dtype=str), np.empty((0, 0), dtype=np.float32)

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        old_ids, old_vecs = self.load()
        known = set(old_ids.tolist())
        keep = [i for i, x in enumerate(ids) if x not in known]
        if not keep:
            return
        new_ids = np.concatenate([old_ids, np.asarray([ids[i] for i in keep], dtype=str)])
        new_vecs = vectors[keep] if old_vecs.size == 0 else np.vstack([old_vecs, vectors[keep]])
        self.dir.mkdir(parents=True, exist_ok=True)
        for path, array in ((self._ids_path, new_ids), (self._vecs_path, new_vecs.astype(np.float32))):
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, array)
            for attempt in range(20):  # Windows refuses to replace a file another process is reading
                try:
                    os.replace(tmp, path)
                    break
                except PermissionError:
                    if attempt == 19:
                        raise
                    time.sleep(0.5)

    def get(self, ids: list[str], texts: list[str], batch_size: int = 64, chunk_size: int = 50_000) -> np.ndarray:
        """Vectors for `ids` (aligned), embedding only the IDs not stored yet.
        Missing IDs are embedded and saved `chunk_size` at a time, so an
        interrupted run over a large corpus resumes where it stopped."""
        stored_ids, stored_vecs = self.load()
        position = {x: i for i, x in enumerate(stored_ids.tolist())}
        missing = [i for i, x in enumerate(ids) if x not in position]
        if missing:
            for start in range(0, len(missing), chunk_size):
                chunk = missing[start : start + chunk_size]
                fresh = embed_texts([texts[i] for i in chunk], self.model_name, None, batch_size)
                self.add([ids[i] for i in chunk], fresh)
            stored_ids, stored_vecs = self.load()
            position = {x: i for i, x in enumerate(stored_ids.tolist())}
        return stored_vecs[[position[x] for x in ids]].astype(np.float32)


def embed_with_store(
    store: EmbeddingStore, ids: list[str], texts: list[str], cache_path: Path, batch_size: int = 64
) -> np.ndarray:
    """Same contract as `embed_texts` with a cache path, but fills a missing
    cache from (and into) the dataset-level EmbeddingStore."""
    if cache_path.exists():
        return np.load(cache_path)
    vectors = store.get(ids, texts, batch_size)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, vectors)
    return vectors
