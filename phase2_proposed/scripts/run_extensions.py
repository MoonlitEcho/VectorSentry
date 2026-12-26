"""CLI: the robustness experiments added after the multi-dataset study.

Each one answers a question a reviewer would ask of the main study
(run_study.py):

  import-caches  Fill the dataset-level embedding store (common.embeddings.
                 EmbeddingStore) from every benchmark already cached, so new
                 seeds and model pairs only embed what is new.
  extras         Stronger baselines on an existing (pair, dataset, seed):
                   detection -- classifiers trained on the SAME probe set the
                     fingerprint uses (cross-validated logistic regression,
                     nearest class centroid);
                   repair -- re-embed flagged documents busiest-first
                     (traffic priority) with fingerprint flags and with
                     KNN-OOD flags.
                 Writes extras_detection.csv, extras_remediation.csv and
                 extras_effects.json next to the study's own CSVs.
  pairs          The full study (detection, baselines, VectorSentry with
                 ablations) plus `extras` for further encoder pairs, including
                 a same-provider version upgrade (bge-small-en -> v1.5) and
                 two encoders sharing one architecture and base model
                 (all-MiniLM-L6-v2 -> multi-qa-MiniLM-L6-cos-v1).
  probe          Probe-set size sweep: detection F1 of the fingerprint and the
                 probe classifiers, and end-to-end VectorSentry quality.
  hnsw           The baselines and VectorSentry scored on an approximate HNSW
                 index instead of exact search.
  scale          The whole Quora corpus (522,931 documents): detection,
                 repair quality on exact and HNSW search, and run time of
                 every stage.

Every step skips output files that already exist, so runs can be resumed.

Usage:
    python phase2_proposed/scripts/run_extensions.py import-caches
    python phase2_proposed/scripts/run_extensions.py extras --pairs minilm_l6__minilm_l12 --seeds 42 43 44 45 46
    python phase2_proposed/scripts/run_extensions.py pairs --pairs minilm_l6__gte_small --seeds 42 43 44
    python phase2_proposed/scripts/run_extensions.py probe --seeds 42 43 44
    python phase2_proposed/scripts/run_extensions.py hnsw --seeds 42 43 44
    python phase2_proposed/scripts/run_extensions.py scale --cache-dir C:/path/outside/onedrive
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _src in ("common/src", "phase1_baseline/src", "phase2_proposed/src"):
    sys.path.insert(0, str(_REPO_ROOT / _src))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.benchmark import Benchmark, build_benchmark, build_contaminated_ratio, mixed_embeddings  # noqa: E402
from common.config import Config, load_config  # noqa: E402
from common.embeddings import EmbeddingStore  # noqa: E402
from common.index import build_index, configure_index  # noqa: E402
from common.metrics import evaluate_retrieval  # noqa: E402
from common.patch import sample_calibration_indices  # noqa: E402
from common.seed import set_seed  # noqa: E402
from common.topk import ranked_top_k  # noqa: E402
from phase1.detection import DetectionResult, detect_knn_ood, evaluate_detection  # noqa: E402
from phase1.remediation import fifo_remediation_plan  # noqa: E402
from phase2.fingerprint import FingerprintDetector  # noqa: E402
from phase2.migrate import build_shadow_embeddings  # noqa: E402
from phase2.pipeline import build_canary, build_phase2_context, plan_remediation, remediate, traffic_with_floor  # noqa: E402
from phase2.probe_baselines import ProbeCentroid, ProbeLogReg  # noqa: E402

PAIRS = {
    "minilm_l6__minilm_l12": ("sentence-transformers/all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L12-v2"),
    "minilm_l6__bge_small_v15": ("sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"),
    "minilm_l6__gte_small": ("sentence-transformers/all-MiniLM-L6-v2", "thenlper/gte-small"),
    "minilm_l6__multiqa_minilm_l6": (
        "sentence-transformers/all-MiniLM-L6-v2", "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"),
    "bge_small_en__bge_small_v15": ("BAAI/bge-small-en", "BAAI/bge-small-en-v1.5"),
}
MAIN_PAIR = "minilm_l6__minilm_l12"
DATASETS = {"scifact": 5_000, "nfcorpus": 5_000, "fiqa": 20_000, "quora": 25_000}
RESULTS = _REPO_ROOT / "phase2_proposed" / "results"


def _load_script(relative_path: str):
    spec = importlib.util.spec_from_file_location(Path(relative_path).stem, _REPO_ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cfg_for(base: Config, pair: str, dataset: str, seed: int, max_docs: int | None = None) -> Config:
    a, b = PAIRS[pair]
    return dataclasses.replace(
        base,
        seed=seed,
        corpus=dataclasses.replace(base.corpus, name=dataset, max_docs=max_docs or DATASETS[dataset]),
        embedding_models=dataclasses.replace(base.embedding_models, generation_a=a, generation_b=b),
    )


def study_dir(pair: str, dataset: str, seed: int) -> Path:
    if pair == MAIN_PAIR:
        return RESULTS / "study" / dataset / f"seed{seed}"
    return RESULTS / "study_pairs" / pair / dataset / f"seed{seed}"


def _save(df: pd.DataFrame, path: Path, cfg: Config, pair: str) -> None:
    df.insert(0, "seed", cfg.seed)
    df.insert(0, "dataset", cfg.corpus.name)
    df.insert(0, "pair", pair)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  saved {path}", flush=True)


@dataclasses.dataclass
class Evaluator:
    """nDCG@10 of an index state on the benchmark's evaluation queries."""

    benchmark: Benchmark

    def __post_init__(self):
        b = self.benchmark
        rows = [i for i, q in enumerate(b.queries) if q.query_id in b.qrels_eval]
        self.queries = [b.queries[i] for i in rows]
        self.query_embeddings = b.query_emb_a[rows]
        self.doc_ids = [d.doc_id for d in b.documents]

    def __call__(self, embeddings: np.ndarray) -> dict[str, float]:
        b = self.benchmark
        return evaluate_retrieval(embeddings, self.doc_ids, self.queries, self.query_embeddings, b.qrels_eval,
                                  b.query_traffic)


def traffic_priority_reembed(flagged: np.ndarray, traffic: np.ndarray, budget_units: float, cost: float) -> np.ndarray:
    """Indices of the flagged documents re-embedded busiest-first until the budget runs out."""
    idx = np.flatnonzero(flagged)
    order = idx[np.argsort(-traffic[idx], kind="stable")]
    return order[: int(np.floor(budget_units / cost + 1e-9))]


def budget_units_for(cfg: Config, n_docs: int, ratio: float, level: float) -> float:
    return level * round(ratio * n_docs) * cfg.remediation.cost_full_reembed


# ---------------------------------------------------------------------------
# import-caches


def import_caches(cache_dir: Path) -> None:
    for bench_dir in sorted((cache_dir / "benchmark").glob("*_*_*")):
        dataset = bench_dir.name.rsplit("_", 2)[0]
        docs_json, queries_json = bench_dir / "documents.json", bench_dir / "queries.json"
        if not docs_json.exists() or not queries_json.exists():
            continue
        doc_ids = [d["doc_id"] for d in json.loads(docs_json.read_text(encoding="utf-8"))]
        query_ids = [q["query_id"] for q in json.loads(queries_json.read_text(encoding="utf-8"))]
        for pair_dir in sorted((bench_dir / "embeddings").glob("*__vs__*")):
            slug_a, slug_b = pair_dir.name.split("__vs__")
            for slug, fname, ids, kind in ((slug_a, "emb_a.npy", doc_ids, "docs"), (slug_b, "emb_b.npy", doc_ids, "docs"),
                                           (slug_a, "query_emb_a.npy", query_ids, "queries")):
                path = pair_dir / fname
                if path.exists():
                    vectors = np.load(path)
                    if len(vectors) == len(ids):
                        EmbeddingStore(cache_dir, dataset, slug, kind).add(ids, vectors)
            print(f"imported {bench_dir.name}/{pair_dir.name}", flush=True)


# ---------------------------------------------------------------------------
# extras


def run_extras(cfg: Config, pair: str, out_dir: Path, detection: bool = True) -> None:
    det_path, rem_path, eff_path = (out_dir / "extras_detection.csv", out_dir / "extras_remediation.csv",
                                    out_dir / "extras_effects.json")
    if (not detection or det_path.exists()) and rem_path.exists() and eff_path.exists():
        print(f"  {out_dir} extras exist, skipping", flush=True)
        return
    set_seed(cfg.seed)
    bench = build_benchmark(cfg)
    n = len(bench.documents)
    evaluate = Evaluator(bench)
    probe = sample_calibration_indices(n, cfg.remediation.calibration_sample_size, cfg.seed)
    keep = np.ones(n, dtype=bool)
    keep[probe] = False
    traffic = traffic_with_floor(bench.doc_traffic, cfg.scheduler.traffic_floor_fraction)

    fingerprint = FingerprintDetector.fit(bench.emb_a, bench.emb_b, probe, k=cfg.fingerprint.k)
    logreg = ProbeLogReg.fit(bench.emb_a, bench.emb_b, probe, seed=cfg.seed)
    centroid = ProbeCentroid.fit(bench.emb_a, bench.emb_b, probe)

    det_rows, rem_rows = [], []
    for ratio in cfg.contamination.ratios:
        contaminated = build_contaminated_ratio(cfg, bench, ratio)
        mixed = mixed_embeddings(bench, contaminated)
        timed = {}
        t0 = time.perf_counter(); fp_p, fp_f = fingerprint.flag(mixed, cfg.fingerprint.threshold); timed["fingerprint"] = (fp_p, fp_f, time.perf_counter() - t0)  # noqa: E702,E501
        t0 = time.perf_counter(); lr_p, lr_f = logreg.flag(mixed); timed["probe_logreg"] = (lr_p, lr_f, time.perf_counter() - t0)  # noqa: E702,E501
        t0 = time.perf_counter(); c_s, c_f = centroid.flag(mixed); timed["probe_centroid"] = (c_s, c_f, time.perf_counter() - t0)  # noqa: E702,E501
        t0 = time.perf_counter(); knn = detect_knn_ood(mixed, ratio=ratio, k=cfg.detection.knn_k); timed["knn_ood"] = (knn.scores, knn.predicted, time.perf_counter() - t0)  # noqa: E702,E501
        if detection:
            for method, (scores, flagged, seconds) in timed.items():
                metrics = evaluate_detection(DetectionResult(method, scores[keep], flagged[keep]), contaminated.mask[keep])
                det_rows.append({"ratio": ratio, "method": method, "seconds": seconds, **metrics})
                print(f"  ratio={ratio:.2f} {method:15s} F1={metrics['f1']:.3f} ({seconds:.2f}s)", flush=True)

        oracle = mixed.copy()
        oracle[contaminated.mask] = bench.emb_a[contaminated.mask]
        rem_rows.append({"ratio": ratio, "strategy": "no_remediation", "budget_level": 0.0, **evaluate(mixed)})
        rem_rows.append({"ratio": ratio, "strategy": "oracle_full_recovery", "budget_level": None, **evaluate(oracle)})
        for level in cfg.budget.levels:
            budget = budget_units_for(cfg, n, ratio, level)
            for strategy, flagged in (("fp_traffic_reembed", fp_f), ("knn_traffic_reembed", knn.predicted)):
                fixed = traffic_priority_reembed(flagged, traffic, budget, cfg.remediation.cost_full_reembed)
                live = mixed.copy()
                live[fixed] = bench.emb_a[fixed]
                rem_rows.append({"ratio": ratio, "strategy": strategy, "budget_level": level, "n_fixed": len(fixed),
                                 "n_fixed_contaminated": int(contaminated.mask[fixed].sum()), **evaluate(live)})
        print(f"  ratio={ratio:.2f} repair baselines done", flush=True)

    if detection:
        _save(pd.DataFrame(det_rows), det_path, cfg, pair)
    _save(pd.DataFrame(rem_rows), rem_path, cfg, pair)

    ctx = build_phase2_context(cfg, bench)
    effects = dataclasses.asdict(ctx.effects) if ctx.effects is not None else {}
    effects.update(recovery_patch_used=ctx.recovery_patch, harm_patch_used=ctx.harm_patch, n_documents=n,
                   pair=pair, dataset=cfg.corpus.name, seed=cfg.seed)
    eff_path.write_text(json.dumps(effects, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# VectorSentry with the logistic-regression provenance detector


def run_logreg_pipeline(cfg: Config, pair: str, out_dir: Path) -> None:
    """The full pipeline (MCKP + staged gate + recycling) with the probe
    logistic regression as the detector instead of the kNN vote, plus
    traffic-priority re-embedding on its flags. Added after the kNN vote
    failed on the bge-small-en -> v1.5 pair (hubness: v1 vectors occupy a
    narrow cone and dominate every neighbourhood)."""
    path = out_dir / "extras_logreg.csv"
    if path.exists():
        print(f"  {path} exists, skipping", flush=True)
        return
    set_seed(cfg.seed)
    bench = build_benchmark(cfg)
    n = len(bench.documents)
    evaluate = Evaluator(bench)
    ctx = build_phase2_context(cfg, bench)
    canary, _ = build_canary(cfg, bench)
    logreg = ProbeLogReg.fit(bench.emb_a, bench.emb_b, ctx.probe_indices, seed=cfg.seed)
    rows = []
    for ratio in cfg.contamination.ratios:
        mixed = mixed_embeddings(bench, build_contaminated_ratio(cfg, bench, ratio))
        prob, flagged = logreg.flag(mixed)
        idx = np.flatnonzero(flagged)
        for level in cfg.budget.levels:
            budget = budget_units_for(cfg, n, ratio, level)
            outcome = remediate(cfg, ctx, mixed, bench.emb_a, idx, prob[idx], budget, canary, seed=cfg.seed)
            rows.append({"ratio": ratio, "budget_level": level, "strategy": "phase2_verified_logreg",
                         "n_flagged": len(idx), "n_full_reembed": outcome.n_full_reembed, "n_patch": outcome.n_patch,
                         **evaluate(outcome.live_embeddings)})
            fixed = traffic_priority_reembed(flagged, ctx.traffic, budget, cfg.remediation.cost_full_reembed)
            live = mixed.copy()
            live[fixed] = bench.emb_a[fixed]
            rows.append({"ratio": ratio, "budget_level": level, "strategy": "logreg_traffic_reembed",
                         "n_flagged": len(idx), **evaluate(live)})
        print(f"  ratio={ratio:.2f}: logreg pipeline done ({len(idx)} flagged)", flush=True)
    _save(pd.DataFrame(rows), path, cfg, pair)


# ---------------------------------------------------------------------------
# probe-size sweep


def run_probe_sweep(base: Config, dataset: str, seed: int, sizes: list[int], e2e_sizes: list[int],
                    e2e_ratio: float, e2e_budgets: list[float]) -> None:
    out = RESULTS / "probe_sweep" / dataset / f"seed{seed}.csv"
    if out.exists():
        print(f"  {out} exists, skipping", flush=True)
        return
    cfg = cfg_for(base, MAIN_PAIR, dataset, seed)
    set_seed(seed)
    bench = build_benchmark(cfg)
    n = len(bench.documents)
    evaluate = Evaluator(bench)
    canary, _ = build_canary(cfg, bench)
    rows = []
    mixed_by_ratio = {r: (c := build_contaminated_ratio(cfg, bench, r), mixed_embeddings(bench, c))
                      for r in cfg.contamination.ratios}

    contaminated, mixed = mixed_by_ratio[e2e_ratio]
    oracle = mixed.copy()
    oracle[contaminated.mask] = bench.emb_a[contaminated.mask]
    rows.append({"kind": "reference", "ratio": e2e_ratio, "strategy": "no_remediation", **evaluate(mixed)})
    rows.append({"kind": "reference", "ratio": e2e_ratio, "strategy": "oracle_full_recovery", **evaluate(oracle)})

    for size in sizes:
        size_cfg = dataclasses.replace(cfg, remediation=dataclasses.replace(cfg.remediation, calibration_sample_size=size))
        probe = sample_calibration_indices(n, size, seed)
        keep = np.ones(n, dtype=bool)
        keep[probe] = False
        detectors = {
            "fingerprint": FingerprintDetector.fit(bench.emb_a, bench.emb_b, probe, k=cfg.fingerprint.k),
            "probe_logreg": ProbeLogReg.fit(bench.emb_a, bench.emb_b, probe, seed=seed),
            "probe_centroid": ProbeCentroid.fit(bench.emb_a, bench.emb_b, probe),
        }
        for ratio, (contaminated_r, mixed_r) in mixed_by_ratio.items():
            for method, det in detectors.items():
                scores, flagged = det.flag(mixed_r) if method != "fingerprint" else det.flag(mixed_r, cfg.fingerprint.threshold)
                metrics = evaluate_detection(DetectionResult(method, scores[keep], flagged[keep]), contaminated_r.mask[keep])
                rows.append({"kind": "detection", "probe_size": size, "ratio": ratio, "method": method, **metrics})
        if size in e2e_sizes:
            ctx = build_phase2_context(size_cfg, bench)
            p, flagged = ctx.detector.flag(mixed, cfg.fingerprint.threshold)
            idx = np.flatnonzero(flagged)
            for level in e2e_budgets:
                budget = budget_units_for(cfg, n, e2e_ratio, level)
                outcome = remediate(size_cfg, ctx, mixed, bench.emb_a, idx, p[idx], budget, canary, seed=seed)
                rows.append({"kind": "e2e", "probe_size": size, "ratio": e2e_ratio, "budget_level": level,
                             "strategy": "phase2_verified", "recovery_patch": ctx.recovery_patch,
                             "harm_patch": ctx.harm_patch, "n_full_reembed": outcome.n_full_reembed,
                             "n_patch": outcome.n_patch, **evaluate(outcome.live_embeddings)})
        f1 = np.mean([r["f1"] for r in rows if r.get("probe_size") == size and r.get("method") == "fingerprint"])
        print(f"  {dataset} seed={seed} probe={size}: fingerprint mean F1 {f1:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.insert(0, "seed", seed)
    df.insert(0, "dataset", dataset)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"  saved {out}", flush=True)


# ---------------------------------------------------------------------------
# HNSW


def hnsw_recall(bench: Benchmark, k: int = 10) -> float:
    rows = [i for i, q in enumerate(bench.queries) if q.query_id in bench.qrels_eval]
    q = bench.query_emb_a[rows]
    exact = ranked_top_k(q, bench.emb_a, k)
    _, approx = build_index(bench.emb_a).search(np.ascontiguousarray(q, dtype=np.float32), k)
    return float(np.mean([len(set(exact[i]) & set(approx[i])) / k for i in range(len(q))]))


def run_hnsw(base: Config, dataset: str, seed: int, remediation, migration) -> None:
    out_dir = RESULTS / "study_hnsw" / dataset / f"seed{seed}"
    cfg = cfg_for(base, MAIN_PAIR, dataset, seed)
    configure_index("hnsw", cfg.index.hnsw_m, cfg.index.hnsw_ef_construction, cfg.index.hnsw_ef_search)
    recall_path = out_dir / "hnsw_recall.json"
    if not recall_path.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        r = hnsw_recall(build_benchmark(cfg))
        recall_path.write_text(json.dumps({"recall_at_10_vs_exact_clean_index": r, "M": cfg.index.hnsw_m,
                                           "ef_construction": cfg.index.hnsw_ef_construction,
                                           "ef_search": cfg.index.hnsw_ef_search}, indent=2), encoding="utf-8")
        print(f"  HNSW recall@10 vs exact on the clean index: {r:.3f}", flush=True)
    for name, step in (("baseline.csv", lambda: remediation.run_remediation_sweep(cfg)),
                       ("phase2.csv", lambda: migration.run_migration_sweep(cfg))):
        path = out_dir / name
        if path.exists():
            print(f"  {path} exists, skipping", flush=True)
            continue
        set_seed(seed)
        t0 = time.time()
        df = step()
        df.insert(0, "seed", seed)
        df.insert(0, "dataset", dataset)
        df.to_csv(path, index=False)
        print(f"  saved {path} ({time.time() - t0:.0f}s)", flush=True)
    run_extras(cfg, MAIN_PAIR, out_dir, detection=False)
    configure_index("flat")


# ---------------------------------------------------------------------------
# scale


def faiss_knn_ood(mixed: np.ndarray, ratio: float, k: int, approximate: bool = False) -> DetectionResult:
    """KNN-OOD exactly as phase1.detection (cosine distance to the k-th
    neighbour, the point itself counted as neighbour 0), computed with an
    exact FAISS index because scikit-learn's brute-force search does not fit
    half a million vectors in a reasonable time. `approximate` uses an HNSW
    graph instead (the all-pairs exact search is ~1e14 operations at 523k)."""
    index = build_index(mixed, backend="hnsw" if approximate else "flat")
    sims, _ = index.search(np.ascontiguousarray(mixed, dtype=np.float32), k + 1)
    scores = 1.0 - sims[:, -1]
    n_flag = int(round(ratio * len(mixed)))
    flagged = np.zeros(len(mixed), dtype=bool)
    flagged[np.argsort(-scores)[:n_flag]] = True
    return DetectionResult("knn_ood", scores, flagged)


def run_scale(base: Config, cache_dir: Path, ratio: float, budgets: list[float], seed: int = 42,
              approximate_knn: bool = False) -> None:
    out_csv, out_json = RESULTS / "scale" / "quora_full.csv", RESULTS / "scale" / "quora_full_timings.json"
    if out_csv.exists():
        print(f"{out_csv} exists, skipping", flush=True)
        return
    cfg = cfg_for(base, MAIN_PAIR, "quora", seed, max_docs=1_000_000)
    cfg = dataclasses.replace(cfg, paths=dataclasses.replace(cfg.paths, cache_dir=str(cache_dir)),
                              contamination=dataclasses.replace(cfg.contamination, ratios=[ratio]))
    set_seed(seed)
    timings: dict[str, float] = {}

    def tick(name, fn):
        t0 = time.perf_counter()
        value = fn()
        timings[name] = time.perf_counter() - t0
        print(f"  [{name}] {timings[name]:.1f}s", flush=True)
        return value

    bench = tick("build_benchmark (embedding, traffic)", lambda: build_benchmark(cfg))
    n = len(bench.documents)
    print(f"  {n:,} documents, {len(bench.queries):,} logged queries", flush=True)
    evaluate_exact = Evaluator(bench)

    def quality(emb: np.ndarray) -> dict[str, float]:
        configure_index("flat")
        exact = evaluate_exact(emb)
        configure_index("hnsw", cfg.index.hnsw_m, cfg.index.hnsw_ef_construction, cfg.index.hnsw_ef_search)
        approx = evaluate_exact(emb)
        configure_index("flat")
        return {"ndcg@10": exact["ndcg@10"], "ndcg@10_traffic_weighted": exact["ndcg@10_traffic_weighted"],
                "ndcg@10_hnsw": approx["ndcg@10"]}

    ctx = tick("calibrate (probe adapter, fingerprint, replay effects)", lambda: build_phase2_context(cfg, bench))
    canary, _ = tick("build replay canary", lambda: build_canary(cfg, bench))
    contaminated = build_contaminated_ratio(cfg, bench, ratio)
    mixed = mixed_embeddings(bench, contaminated)
    keep = np.ones(n, dtype=bool)
    keep[ctx.probe_indices] = False

    fp_p, fp_f = tick("detect: fingerprint", lambda: ctx.detector.flag(mixed, cfg.fingerprint.threshold))
    logreg = tick("fit: probe logistic regression", lambda: ProbeLogReg.fit(bench.emb_a, bench.emb_b, ctx.probe_indices, seed))
    # Nothing below needs generation B's vectors or the cached FAISS index (0.8 GB each at this size):
    # free them, the first scale run was stopped for low system memory.
    contaminated.index = None
    bench.emb_b = None
    gc.collect()
    lr_p, lr_f = tick("detect: probe logistic regression", lambda: logreg.flag(mixed))
    if approximate_knn:
        configure_index("hnsw", cfg.index.hnsw_m, cfg.index.hnsw_ef_construction, cfg.index.hnsw_ef_search)
    knn = tick(f"detect: KNN-OOD ({'HNSW' if approximate_knn else 'exact'} FAISS)",
               lambda: faiss_knn_ood(mixed, ratio, cfg.detection.knn_k, approximate=approximate_knn))
    configure_index("flat")
    rows = []
    for method, scores, flagged in (("fingerprint", fp_p, fp_f), ("probe_logreg", lr_p, lr_f),
                                    ("knn_ood", knn.scores, knn.predicted)):
        m = evaluate_detection(DetectionResult(method, scores[keep], flagged[keep]), contaminated.mask[keep])
        rows.append({"kind": "detection", "ratio": ratio, "method": method, **m})
        print(f"  {method}: F1={m['f1']:.3f}", flush=True)

    oracle = mixed.copy()
    oracle[contaminated.mask] = bench.emb_a[contaminated.mask]
    rows.append({"kind": "repair", "ratio": ratio, "strategy": "no_remediation", "budget_level": 0.0, **quality(mixed)})
    rows.append({"kind": "repair", "ratio": ratio, "strategy": "oracle_full_recovery", **quality(oracle)})
    del oracle
    gc.collect()
    print(f"  no remediation {rows[-2]['ndcg@10']:.4f}, oracle {rows[-1]['ndcg@10']:.4f}", flush=True)
    fp_idx = np.flatnonzero(fp_f)
    for level in budgets:
        budget = budget_units_for(cfg, n, ratio, level)
        base_row = {"kind": "repair", "ratio": ratio, "budget_level": level}
        fixed, _ = fifo_remediation_plan(knn.predicted, budget, cfg.remediation.cost_full_reembed)
        live = mixed.copy(); live[fixed] = bench.emb_a[fixed]  # noqa: E702
        rows.append({**base_row, "strategy": "fifo_full_reembed", **quality(live)})
        fixed, _ = fifo_remediation_plan(knn.predicted, budget, cfg.remediation.cost_patch)
        live = mixed.copy(); live[fixed] = ctx.adapter(mixed[fixed])  # noqa: E702
        rows.append({**base_row, "strategy": "uniform_patch", **quality(live)})
        fixed = traffic_priority_reembed(fp_f, ctx.traffic, budget, cfg.remediation.cost_full_reembed)
        live = mixed.copy(); live[fixed] = bench.emb_a[fixed]  # noqa: E702
        rows.append({**base_row, "strategy": "fp_traffic_reembed", **quality(live)})
        plan = tick(f"plan (MCKP), budget {level}",
                    lambda budget=budget: plan_remediation(cfg, ctx, fp_idx, fp_p[fp_idx], budget))
        unverified = build_shadow_embeddings(mixed, bench.emb_a, ctx.adapter, fp_idx, plan.plan.actions)
        rows.append({**base_row, "strategy": "phase2_unverified", **quality(unverified)})
        outcome = tick(f"verified rollout (plan + gate + recycling), budget {level}",
                       lambda budget=budget: remediate(cfg, ctx, mixed, bench.emb_a, fp_idx, fp_p[fp_idx], budget,
                                                       canary, seed=seed))
        waves = [w for _, rep in outcome.rounds for w in rep.waves]
        rows.append({**base_row, "strategy": "phase2_verified", "n_full_reembed": outcome.n_full_reembed,
                     "n_patch": outcome.n_patch, "n_rolled_back": outcome.n_rolled_back,
                     "waves_passed": sum(w.passed for w in waves), "waves_tried": len(waves), **quality(outcome.live_embeddings)})
        print(f"  budget {level}: " + ", ".join(
            f"{r['strategy']}={r['ndcg@10']:.4f}/{r['ndcg@10_hnsw']:.4f}" for r in rows[-5:]), flush=True)
        del live, unverified, outcome
        gc.collect()
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_csv.with_suffix(".partial.csv"), index=False)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    timings.update(n_documents=n, n_logged_queries=len(bench.queries), n_eval_queries=len(evaluate_exact.queries),
                   recovery_patch=ctx.recovery_patch, harm_patch=ctx.harm_patch)
    out_json.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    print(f"saved {out_csv} and {out_json}", flush=True)


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["import-caches", "extras", "pairs", "logreg", "probe", "hnsw", "scale"])
    parser.add_argument("--config", default="phase2_proposed/configs/default.yaml")
    parser.add_argument("--pairs", nargs="+", default=[MAIN_PAIR], choices=list(PAIRS))
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--probe-sizes", nargs="+", type=int, default=[25, 50, 100, 200, 300, 500, 1000])
    parser.add_argument("--e2e-probe-sizes", nargs="+", type=int, default=[50, 100, 300, 1000])
    parser.add_argument("--cache-dir", default=None, help="scale only: cache outside the repository")
    parser.add_argument("--approx-knn", action="store_true", help="scale only: KNN-OOD baseline on an HNSW graph")
    args = parser.parse_args()
    base = load_config(_REPO_ROOT / args.config)

    if args.command == "import-caches":
        import_caches(_REPO_ROOT / base.paths.cache_dir)
    elif args.command == "extras":
        for pair in args.pairs:
            for seed in args.seeds:
                for dataset in args.datasets:
                    print(f"=== extras {pair} {dataset} seed {seed} ===", flush=True)
                    run_extras(cfg_for(base, pair, dataset, seed), pair, study_dir(pair, dataset, seed))
    elif args.command == "pairs":
        study = _load_script("phase2_proposed/scripts/run_study.py")
        detection = _load_script("phase2_proposed/scripts/run_detection.py")
        remediation = _load_script("phase1_baseline/scripts/run_remediation.py")
        migration = _load_script("phase2_proposed/scripts/run_migration.py")
        for seed in args.seeds:
            for pair in args.pairs:
                for dataset in args.datasets:
                    print(f"=== pair {pair} {dataset} seed {seed} ===", flush=True)
                    t0 = time.time()
                    cfg = cfg_for(base, pair, dataset, seed)
                    out = study_dir(pair, dataset, seed)
                    study.run_one(cfg, out, detection, remediation, migration)
                    for name in ("detection.csv", "baseline.csv", "phase2.csv"):
                        df = pd.read_csv(out / name)
                        if "pair" not in df.columns:
                            df.insert(0, "pair", pair)
                            df.to_csv(out / name, index=False)
                    run_extras(cfg, pair, out)
                    print(f"=== done in {time.time() - t0:.0f}s ===", flush=True)
    elif args.command == "logreg":
        for seed in args.seeds:
            for pair in args.pairs:
                for dataset in args.datasets:
                    print(f"=== logreg {pair} {dataset} seed {seed} ===", flush=True)
                    run_logreg_pipeline(cfg_for(base, pair, dataset, seed), pair, study_dir(pair, dataset, seed))
    elif args.command == "probe":
        for seed in args.seeds:
            for dataset in args.datasets:
                print(f"=== probe sweep {dataset} seed {seed} ===", flush=True)
                run_probe_sweep(base, dataset, seed, args.probe_sizes, args.e2e_probe_sizes, 0.2, [0.1, 0.3, 0.5])
    elif args.command == "hnsw":
        remediation = _load_script("phase1_baseline/scripts/run_remediation.py")
        migration = _load_script("phase2_proposed/scripts/run_migration.py")
        for seed in args.seeds:
            for dataset in args.datasets:
                print(f"=== hnsw {dataset} seed {seed} ===", flush=True)
                run_hnsw(base, dataset, seed, remediation, migration)
    elif args.command == "scale":
        if not args.cache_dir:
            parser.error("scale needs --cache-dir (several GB; keep it outside synced folders)")
        run_scale(base, Path(args.cache_dir), ratio=0.2, budgets=[0.1, 0.3, 1.0], approximate_knn=args.approx_knn)


if __name__ == "__main__":
    main()
