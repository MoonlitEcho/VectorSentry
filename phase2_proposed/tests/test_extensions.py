"""Tests for the pieces added for the robustness experiments: batched exact
top-k, the probe-trained detection baselines, the HNSW evaluation index and
the dataset-level embedding store."""

from __future__ import annotations

import numpy as np
import pytest

from common import embeddings as emb_module
from common import topk
from common.embeddings import EmbeddingStore, embed_with_store
from common.index import build_index, configure_index
from phase2.probe_baselines import ProbeCentroid, ProbeLogReg


def _unit(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_ranked_top_k_batched_matches_single_pass(monkeypatch):
    rng = np.random.default_rng(0)
    docs, queries = _unit(rng.normal(size=(500, 16))), _unit(rng.normal(size=(37, 16)))
    expected = np.argsort(-(queries @ docs.T), axis=1)[:, :10]
    monkeypatch.setattr(topk, "_MAX_SCORES_PER_BATCH", 500 * 4)  # 4 queries per batch
    np.testing.assert_array_equal(topk.ranked_top_k(queries, docs, 10), expected)


def test_ranked_top_k_caps_k_at_corpus_size():
    rng = np.random.default_rng(1)
    out = topk.ranked_top_k(_unit(rng.normal(size=(3, 8))), _unit(rng.normal(size=(5, 8))), 10)
    assert out.shape == (3, 5)


def _two_generations(n: int = 400, d: int = 32, shift: float = 1.5, seed: int = 0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n, d))
    emb_a = _unit(base)
    offset = np.zeros(d)
    offset[0] = shift * np.sqrt(d)
    emb_b = _unit(base + offset + 0.1 * rng.normal(size=(n, d)))
    return emb_a, emb_b


@pytest.mark.parametrize("detector_cls", [ProbeLogReg, ProbeCentroid])
def test_probe_detectors_separate_two_generations(detector_cls):
    emb_a, emb_b = _two_generations()
    probe = np.arange(60)
    det = detector_cls.fit(emb_a, emb_b, probe)
    mask = np.zeros(len(emb_a), dtype=bool)
    mask[200:] = True
    stored = np.where(mask[:, None], emb_b, emb_a)
    _, flagged = det.flag(stored)
    accuracy = np.mean(flagged[60:] == mask[60:])
    assert accuracy > 0.95


def test_hnsw_index_close_to_exact_and_reset():
    rng = np.random.default_rng(2)
    docs, queries = _unit(rng.normal(size=(2000, 24))), _unit(rng.normal(size=(50, 24)))
    exact = topk.ranked_top_k(queries, docs, 10)
    configure_index("hnsw", hnsw_m=16, hnsw_ef_construction=100, hnsw_ef_search=64)
    try:
        _, approx = build_index(docs).search(queries, 10)
    finally:
        configure_index("flat")
    recall = np.mean([len(set(exact[i]) & set(approx[i])) / 10 for i in range(len(queries))])
    assert recall > 0.8
    assert build_index(docs).__class__.__name__ == "IndexFlatIP"
    with pytest.raises(ValueError):
        configure_index("ivf")


def test_embedding_store_embeds_each_id_once(tmp_path, monkeypatch):
    calls: list[list[str]] = []

    def fake_embed(texts, model_name, cache_path=None, batch_size=64):
        calls.append(list(texts))
        return np.array([[float(len(t)), 1.0] for t in texts], dtype=np.float32)

    monkeypatch.setattr(emb_module, "embed_texts", fake_embed)
    store = EmbeddingStore(tmp_path, "toy", "org/model", "docs")
    first = embed_with_store(store, ["a", "b"], ["x", "yy"], tmp_path / "c1.npy")
    second = embed_with_store(store, ["b", "c", "a"], ["yy", "zzz", "x"], tmp_path / "c2.npy")
    assert calls == [["x", "yy"], ["zzz"]]  # only the new ID is embedded the second time
    np.testing.assert_array_equal(second, np.array([[2, 1], [3, 1], [1, 1]], dtype=np.float32))
    np.testing.assert_array_equal(first, second[[2, 0]])
    # A cached file short-circuits the store entirely.
    embed_with_store(store, ["a", "b"], ["x", "yy"], tmp_path / "c1.npy")
    assert len(calls) == 2
