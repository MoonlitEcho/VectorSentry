# VectorSentry

**Detect, prioritize, and safely repair mixed-generation embedding contamination in vector search indexes.**

![VectorSentry Live Sentry: the whole index during a repair](docs/images/dashboard_live.png)

Retrieval systems (RAG, semantic search) break silently when one index ends up
holding embeddings from two different embedding models -- for example after a
provider quietly upgrades its model and new or re-processed documents get
vectors from the new one. Both models output vectors of the same size, so
nothing errors. But similarity scores are no longer comparable across the two
groups, and search quality quietly degrades.

VectorSentry is an autonomous pipeline that finds the contaminated documents,
decides **under a budget** which ones to fix first and how, and ships the fixes
through a verified, staged rollout that never makes search worse.

> Final-year engineering capstone and research prototype. All results come from
> reproducible **simulations** on public BEIR benchmarks (SciFact, NFCorpus,
> FiQA, Quora); see [Limitations](#limitations).

---

## Contents

- [Results at a glance](#results-at-a-glance)
- [How it works](#how-it-works)
- [Live demo](#live-demo)
- [Running on a real vector database](#running-on-a-real-vector-database)
- [Quick start](#quick-start)
- [Reproducing the results](#reproducing-the-results)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Documentation](#documentation)

---

## Results at a glance

Main study: four BEIR corpora (SciFact, NFCorpus, FiQA, Quora; 3.6k-25k
documents) indexed with `all-MiniLM-L6-v2`, with 5-50% of the vectors
overwritten by `all-MiniLM-L12-v2`; Zipf-distributed query traffic; five seeds
per corpus, so **600 matched (corpus, seed, ratio, budget) settings**.
**Phase 1** is the existing practice (outlier detectors + first-come-first-served
repair). **Phase 2** is VectorSentry. Every strategy gets the same budget.

| | Existing practice | VectorSentry |
|---|---|---|
| Detection F1 (mean over corpora) | 0.34-0.55 (KNN-OOD, *given* the true contamination rate) | **0.966-1.000** (no rate needed) |
| Settings won at matched budget | -- | **577 / 600** |
| Share of lost nDCG@10 recovered, beyond the better baseline | -- | **+40.5%** on average (p < 1e-95) |
| Harmful changes blocked by the safety gate (negative control) | none (no gate) | **94.4%** |

What a reviewer would ask next, answered by the robustness study
([`phase2_proposed/results/extensions/EXTENSIONS.md`](phase2_proposed/results/extensions/EXTENSIONS.md)):

- **Is it the classifier or the question?** The question. A cross-validated
  logistic regression trained on the same probe set scores 0.97-0.99 F1; the
  kNN fingerprint is about as good, and both are far above density detectors.
- **Against a strong heuristic** -- re-embed fingerprint-flagged documents in
  traffic order -- VectorSentry's margin shrinks to **+3.4%** of the headroom
  (365 / 600 wins). The knapsack's cheap patches pay off when the budget is
  tight (β ≤ 0.2: +8.4%, 166 / 200 wins) and add nothing when it is generous
  (β ≥ 0.5: +0.4%).
- **Probe size:** detection needs 200-300 probe documents (F1 0.98-0.99); a
  1,000-document probe fits a better patch and nearly doubles what VectorSentry
  recovers on a tight budget.
- **Other encoder pairs, HNSW search, and the full 523k-document Quora corpus:**
  see the summary file.

Full numbers, charts, and how each was produced:
[`phase2_proposed/results/study/SUMMARY.md`](phase2_proposed/results/study/SUMMARY.md) and
[`phase2_proposed/results/extensions/EXTENSIONS.md`](phase2_proposed/results/extensions/EXTENSIONS.md).

![VectorSentry against the baselines at 20% contamination](phase2_proposed/results/extensions/fig_ext_quality_r20.png)

---

## How it works

```
 stored vectors ──► 1. DETECT ──► 2. PRIORITIZE ──► 3. ROLL OUT + VERIFY ──► 4. POLISH
                    fingerprint    knapsack under    staged batches, each     replace interim
                    vs. probe      a budget          replayed against logged  patches with exact
                    batch                            searches; bad ones       re-embeds
                                                     rolled back
```

**1. Detect -- generation fingerprinting.** Existing detectors (KNN-OOD, LOF,
Isolation Forest) ask "is this vector an outlier?". But contaminated vectors
are not outliers: they form a second, equally dense population, and once
there are enough of them they look perfectly normal. VectorSentry asks
instead "which model wrote this vector?". It compares every stored vector
with a small *probe batch* of documents embedded by both models (which an
operator creates anyway to validate a new provider). The result is a
probability, and it needs no guess of how many documents are affected.
([`phase2/fingerprint.py`](phase2_proposed/src/phase2/fingerprint.py))

**2. Prioritize -- a multiple-choice knapsack.** Each suspicious document gets
exactly one action:

| Action | Cost | Effect |
|---|---|---|
| Full re-embed | 1 | exact restoration; harmless on a clean document |
| Quick patch (learned B-to-A linear adapter) | 0.1 | restores ~65% of the damage, *but harms a document that was not actually broken* |
| Defer | 0 | wait for the next round |

The benefit of each action is the expected search impact: P(broken) x the
document's search traffic (from impression logs) x the action's effect, with
the patch's effect and harm measured by replaying the query log on the probe
batch -- no relevance labels needed. An efficient-frontier greedy solves it
within 0.01% of an exact ILP solver. The result: re-embed the busiest
documents, patch a wider tier cheaply, defer the long tail.
([`phase2/scheduler.py`](phase2_proposed/src/phase2/scheduler.py),
[`phase2/calibration.py`](phase2_proposed/src/phase2/calibration.py))

**3. Roll out and verify -- a statistical canary.** Fixes are built in a
shadow copy and shipped in priority-ordered batches. Each batch is checked by
replaying 300 popular logged searches (kept separate from the evaluation
queries) and comparing with the results they returned before the incident.
A batch ships only if it is shown, with 95% confidence, not to be worse than
the best state so far by more than 1%. Rejected batches are split and
retried, and the budget of rejected patches is re-planned as exact
re-embeds. ([`phase2/migrate.py`](phase2_proposed/src/phase2/migrate.py),
[`phase2/pipeline.py`](phase2_proposed/src/phase2/pipeline.py))

**4. Polish.** Patches are an interim fix. Once the incident is resolved, the
monitor replaces them with exact re-embeds in the background, busiest first,
until search health is back to 100%.
([`phase2/live_sentry.py`](phase2_proposed/src/phase2/live_sentry.py))

---

## Live demo

An autonomous monitor watches a live index next to an untouched reference
copy. One button simulates a silent provider update on 500 documents;
everything after that -- detection, planning, verified repair, clean-up --
happens on its own.

```bash
.venv\Scripts\python.exe phase2_proposed\web_app.py      # Windows
# python phase2_proposed/web_app.py                     # macOS / Linux
```

Open **http://localhost:8600** and press **Simulate provider update**. The
first start computes the map layout (~1 minute, cached afterwards).

| Panel | What it shows |
|---|---|
| **Every document, live** | All 5,000 documents laid out by meaning; dot size = search traffic. Broken documents light up red, then turn blue (re-embedded) or orange (patched) -- the big ones first. |
| **Search health** | Share of the results 300 popular searches returned before the incident that they still get back. |
| **The incident, second by second** | Search health and suspicious-document count over time. |
| **How VectorSentry chose what to fix** | Per repair round: every suspicious document by traffic and certainty, coloured by decision; protected traffic vs. budget for VectorSentry vs. first-come-first-served. |
| **Every batch is tested** | Each rollout batch: passed and went live, or rejected and rolled back. |

Controls: **Fix budget per round** (Tight 10% / Lean 30% / Roomy 60% /
Unlimited) and **Safety check** (Balanced allows a 1% wobble, Strict none).
Tight budgets show the prioritization best; at Unlimited it can simply
re-embed everything.

![The decision: what each suspicious document gets, and how much search traffic that protects](docs/images/dashboard_decision.png)

![The safety check: rejected patches are re-planned as exact re-embeds](docs/images/dashboard_safety.png)

![After the incident: search health back to 100%](docs/images/dashboard_resolved.png)

A Streamlit version of the dashboard is kept as a fallback:
`python -m streamlit run phase2_proposed/live_sentry_dashboard.py`.

---

## Running on a real vector database

The `vectorsentry` package (in `production/`) runs the same decision logic
against a real **Qdrant** collection, with real embedding models re-embedding
real document text:

- vectors, texts and IDs are read from the database;
- the probe batch is embedded on the spot by both models;
- traffic and the safety canary come from a **query log** (JSON Lines: query,
  count, and the results it returned before the incident);
- a full re-embed calls the serving model only for fixes the rollout actually
  tries, and the cost is counted;
- every run is recorded in SQLite; **dry-run is the default**, and an applied
  run can be **rolled back exactly**;
- a **write-path guard** runs the same fingerprint on new vectors before they
  are written.

```bash
pip install -e ".[qdrant]"
python -m vectorsentry demo-setup             # demo collection: 5,000 docs, 503 silently contaminated + query log
python -m vectorsentry scan                   # detect and report
python -m vectorsentry run                    # plan only (dry-run)
python -m vectorsentry run --apply            # repair through the verified rollout
python -m vectorsentry runs                   # history
python -m vectorsentry show 3                 # one run's plan, in rollout order
python -m vectorsentry rollback 3             # restore every vector run 3 changed
python -m vectorsentry guard-check            # the write-path guard on fresh vectors
```

It uses Qdrant's embedded local mode under `.vectorsentry/` by default; pass
`--qdrant-url http://host:6333` to use a Qdrant server. Measured on the demo
collection with the real MiniLM models:

| Step | Result |
|---|---|
| Scan | 507 flagged (503 truly contaminated); search health 91.5% |
| Dry-run | Plan: re-embed 135, patch 150, protecting 91% of affected traffic; nothing changed |
| Apply (budget 150) | 145 re-embedded, 50 patched, 107 fixes rolled back by the gate; search health 91.5% -> 96.4% |
| Rollback | 195 documents restored; scan back to exactly 507 flagged and 91.5% |
| Guard | Accepted 200/200 serving-model vectors, rejected 199/200 suspect-model vectors |

The library can also be used directly:

```python
from qdrant_client import QdrantClient
from vectorsentry import QdrantStore, QueryLog, SentenceTransformerEmbedder, SentryConfig, StateStore, VectorSentry

sentry = VectorSentry(
    QdrantStore(QdrantClient(url="http://localhost:6333"), "docs"),
    SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2"),   # the model the index should use
    SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L12-v2"),  # the suspected contaminating model
    QueryLog.load("query_log.jsonl"),
    StateStore("state.db"),
    SentryConfig(budget=150),
)
report = sentry.run(apply=False)      # dry-run plan
guard = sentry.guard()                # check vectors before writing them
```

---

## Quick start

Requires Python 3.11+. Runs on a laptop CPU; no API keys or paid services.

```bash
git clone https://github.com/MoonlitEcho/VectorSentry.git
cd VectorSentry
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
pip install -e ".[dev]"
```

One editable install makes `common`, `phase1` and `phase2` importable from
anywhere (see [`pyproject.toml`](pyproject.toml)).

```bash
pytest                    # 112 fast unit tests, a few minutes, no downloads
pytest -m integration     # slower tests on real BEIR data and real models
```

The first benchmark build downloads SciFact and two small sentence-transformer
models from Hugging Face and embeds the corpus once (~15 minutes on CPU);
everything after that is cached under `.cache/`.

---

## Reproducing the results

Every experiment parameter lives in YAML
([`phase2_proposed/configs/default.yaml`](phase2_proposed/configs/default.yaml)),
not in code. Each script accepts `--config PATH`.

```bash
python common/scripts/build_benchmark.py                 # shared benchmark (one-time)

# Phase 1: existing practice
python phase1_baseline/scripts/run_detection.py          # KNN-OOD / LOF / Isolation Forest
python phase1_baseline/scripts/run_remediation.py        # FIFO re-embed, uniform patch

# Phase 2: VectorSentry
python phase2_proposed/scripts/run_detection.py          # fingerprint vs. baselines, both model pairs
python phase2_proposed/scripts/run_scheduler.py          # MCKP schedule + optimality gap vs. exact ILP
python phase2_proposed/scripts/run_migration.py          # full pipeline, ablations, safety-gate negative control
python phase2_proposed/scripts/run_comparison.py         # Phase 1 vs. Phase 2 head-to-head

# Stress tests
python phase1_baseline/scripts/run_detection.py --config phase1_baseline/configs/aniso_stress_bge.yaml
python phase2_proposed/scripts/run_scheduler.py --config phase2_proposed/configs/balanced_actions_stress_test.yaml
```

Results (CSVs and charts) are written to `phase1_baseline/results/` and
`phase2_proposed/results/`.

The multi-dataset study and the robustness experiments (all resumable):

```bash
python phase2_proposed/scripts/run_study.py --seeds 42 43 44 45 46   # 4 corpora x 5 seeds
python phase2_proposed/scripts/aggregate_study.py                    # study/SUMMARY.md

python phase2_proposed/scripts/run_extensions.py import-caches       # reuse cached embeddings
python phase2_proposed/scripts/run_extensions.py extras --seeds 42 43 44 45 46   # probe classifiers, traffic-priority re-embed
python phase2_proposed/scripts/run_extensions.py pairs --pairs minilm_l6__bge_small_v15 bge_small_en__bge_small_v15 minilm_l6__multiqa_minilm_l6
python phase2_proposed/scripts/run_extensions.py probe               # probe-set size sweep
python phase2_proposed/scripts/run_extensions.py hnsw --seeds 42     # evaluation on an HNSW index
python phase2_proposed/scripts/run_extensions.py scale --cache-dir /path/outside/synced/folders   # all 523k Quora documents
python phase2_proposed/scripts/aggregate_extensions.py               # extensions/EXTENSIONS.md and figures
```

---

## Repository layout

```
common/                    shared benchmark, data loading, embeddings, metrics, patch adapter
phase1_baseline/           existing practice: outlier detectors, FIFO / uniform-patch remediation
  scripts/ configs/ results/ tests/ dashboard.py
phase2_proposed/           VectorSentry
  src/phase2/
    fingerprint.py         generation-fingerprint detector
    calibration.py         label-free action-effect estimates (query-log replay)
    scheduler.py           multiple-choice knapsack: expected benefits, frontier greedy, exact ILP
    migrate.py             shadow build, staged rollout, canary scorers, non-inferiority gate
    pipeline.py            detect -> plan -> verified rollout -> budget recycling
    live_sentry.py         autonomous monitor engine (no UI dependency)
  web_app.py, web/         live demo: Starlette API + ECharts front end
  live_sentry_dashboard.py Streamlit fallback dashboard
  scripts/ configs/ results/ tests/
production/                package `vectorsentry`: the pipeline on a real vector database
  src/vectorsentry/
    adapters.py            VectorStore (Qdrant, in-memory) and Embedder (sentence-transformers)
    querylog.py            query log -> document traffic and the replay canary
    engine.py              calibrate -> scan -> plan -> dry-run / apply -> rollback
    state.py               SQLite run history and rollback snapshots
    guard.py               write-path guard
    cli.py                 `python -m vectorsentry ...`
  tests/
docs/images/               README screenshots
DEVLOG.md                  dated record of every design decision, finding and fix
```

Phase 1 and Phase 2 are separate folders on purpose: the capstone is reviewed
in two phases (existing methodology, then the proposed one) against one shared
benchmark.

---

## Limitations

- **Simulation, not production.** Results come from a controlled benchmark
  where ground truth is known. They are evidence for the method, not a
  measurement of any particular production system.
- **Distinguishable encoders.** Provenance detection works because the two
  generations have different geometry. It was tested on four encoder pairs,
  including a same-provider version upgrade and two fine-tunes of the same
  base model, but not on checkpoints a few training steps apart.
- **Needs a probe batch** embedded by both encoders: 200-300 documents for
  reliable detection, more for a good patch (see the probe-size sweep).
- **Assumes pre-incident search logs** for traffic and for the replay canary.
- **Fewer seeds outside the main study.** The main pair has five seeds on four
  corpora; the extra encoder pairs, the HNSW study and the full-corpus run use
  one to three.
- **Scale.** The largest run covers 523k documents on one laptop CPU. The
  `vectorsentry` package runs on Qdrant, but has not been run with millions of
  vectors or with several workers.

---

## Documentation

- [`DEVLOG.md`](DEVLOG.md) -- what was built, measured and changed, and why,
  including the bugs and dead ends found along the way.
- [`phase2_proposed/results/README.md`](phase2_proposed/results/README.md) --
  every result file and headline number.
- [`VectorSentry_Project_Handoff.md`](VectorSentry_Project_Handoff.md) --
  project context and constraints for anyone picking the work up.

## License

[MIT](LICENSE)
