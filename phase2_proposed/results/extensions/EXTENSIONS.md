# Robustness experiments: summary

Produced by `aggregate_extensions.py` from the outputs of `run_extensions.py`.

## Detection: probe-trained classifiers and more encoder pairs

F1 with probe documents excluded; mean over contamination ratios, then mean ± std over seeds. KNN-OOD, LOF and Isolation Forest are given the true contamination ratio; the three probe-based detectors are given none.

### Main pair (MiniLM-L6 → MiniLM-L12)

| Dataset | Fingerprint | Probe LogReg | Probe centroid | KNN-OOD | LOF | Isol. Forest |
|---|---|---|---|---|---|---|
| SciFact | 0.996 ± 0.002 | 0.977 ± 0.003 | 0.865 ± 0.009 | 0.545 ± 0.003 | 0.327 ± 0.007 | 0.326 ± 0.032 |
| NFCorpus | 1.000 ± 0.000 | 0.989 ± 0.007 | 0.958 ± 0.004 | 0.483 ± 0.012 | 0.283 ± 0.009 | 0.353 ± 0.018 |
| FiQA | 0.988 ± 0.002 | 0.969 ± 0.009 | 0.768 ± 0.011 | 0.389 ± 0.003 | 0.216 ± 0.003 | 0.294 ± 0.018 |
| Quora | 0.966 ± 0.004 | 0.990 ± 0.003 | 0.855 ± 0.015 | 0.341 ± 0.001 | 0.224 ± 0.001 | 0.244 ± 0.023 |

### All encoder pairs (mean over datasets and seeds; worst single setting in brackets)

| Pair | Runs | Fingerprint | Probe LogReg | Probe centroid | KNN-OOD | LOF | Isol. Forest |
|---|---|---|---|---|---|---|---|
| MiniLM-L6 → MiniLM-L12 | 20 | 0.988 [0.899] | 0.981 [0.898] | 0.861 [0.480] | 0.439 [0.243] | 0.262 [0.082] | 0.304 [0.057] |
| MiniLM-L6 → bge-small-v1.5 | 7 | 0.999 [0.987] | 1.000 [1.000] | 1.000 [1.000] | 0.010 [0.000] | 0.291 [0.000] | 0.013 [0.000] |
| MiniLM-L6 → multi-qa-MiniLM-L6 | 7 | 0.966 [0.787] | 0.997 [0.989] | 0.922 [0.434] | 0.336 [0.181] | 0.302 [0.099] | 0.248 [0.047] |
| bge-small-en → bge-small-v1.5 | 7 | 0.397 [0.000] | 0.999 [0.997] | 0.999 [0.997] | 0.954 [0.880] | 0.925 [0.744] | 0.952 [0.899] |

## Repair: stronger baselines (main pair, all datasets and seeds)

- **phase2_verified vs practice** (fifo_full_reembed, uniform_patch): 577/600 wins (23 losses), mean +40.5% of headroom (median +44.6%), worst -0.0243 nDCG@10, Wilcoxon p = 2.3e-96
- **phase2_unverified vs practice** (fifo_full_reembed, uniform_patch): 572/600 wins (28 losses), mean +41.9% of headroom (median +46.2%), worst -0.0243 nDCG@10, Wilcoxon p = 6.3e-96
- **phase2_verified vs traffic** (fp_traffic_reembed): 365/600 wins (175 losses), mean +3.4% of headroom (median +1.2%), worst -0.0126 nDCG@10, Wilcoxon p = 2.1e-25
- **phase2_unverified vs traffic** (fp_traffic_reembed): 393/600 wins (161 losses), mean +4.8% of headroom (median +1.9%), worst -0.0124 nDCG@10, Wilcoxon p = 5.5e-34
- **phase2_verified vs all** (fifo_full_reembed, uniform_patch, fp_traffic_reembed, knn_traffic_reembed): 346/600 wins (194 losses), mean +2.3% of headroom (median +0.8%), worst -0.0243 nDCG@10, Wilcoxon p = 4.2e-17
- **phase2_unverified vs all** (fifo_full_reembed, uniform_patch, fp_traffic_reembed, knn_traffic_reembed): 376/600 wins (178 losses), mean +3.7% of headroom (median +1.7%), worst -0.0243 nDCG@10, Wilcoxon p = 5.9e-26

### VectorSentry vs fingerprint + traffic-priority re-embed, by contamination ratio and budget (mean % of headroom; wins/settings)

| Ratio | β=0.1 | β=0.2 | β=0.3 | β=0.5 | β=0.75 | β=1 | All budgets |
|---|---|---|---|---|---|---|---|
| 5% | +10.9 (14/20) | +9.0 (15/20) | +4.2 (14/20) | -0.2 (9/20) | -2.3 (7/20) | -1.6 (6/20) | +3.3 (65/120) |
| 10% | +6.4 (13/20) | +5.3 (16/20) | +1.7 (16/20) | +0.7 (10/20) | +0.6 (8/20) | -0.1 (6/20) | +2.4 (69/120) |
| 20% | +7.0 (17/20) | +4.5 (15/20) | +1.7 (10/20) | +1.7 (11/20) | +1.0 (10/20) | -0.0 (7/20) | +2.7 (70/120) |
| 35% | +12.2 (18/20) | +7.1 (18/20) | +2.8 (13/20) | +1.9 (13/20) | +0.5 (8/20) | +0.1 (6/20) | +4.1 (76/120) |
| 50% | +12.6 (20/20) | +8.6 (20/20) | +3.5 (16/20) | +1.9 (13/20) | +1.2 (11/20) | +0.0 (5/20) | +4.6 (85/120) |

By dataset: FiQA +0.8% (66/150); NFCorpus +3.2% (94/150); Quora +4.2% (143/150); SciFact +5.5% (62/150)

- Tight budgets (β ≤ 0.2) vs traffic priority: 166/200 wins (34 losses), mean +8.4% of headroom (median +5.5%), worst -0.0108 nDCG@10, Wilcoxon p = 1.9e-24
- Middle budgets (β = 0.3) vs traffic priority: 69/100 wins (31 losses), mean +2.8% of headroom (median +3.0%), worst -0.0126 nDCG@10, Wilcoxon p = 4.6e-05
- Generous budgets (β ≥ 0.5) vs traffic priority: 130/300 wins (110 losses), mean +0.4% of headroom (median +0.0%), worst -0.0077 nDCG@10, Wilcoxon p = 1.5e-02

Against the best of all four baselines, by dataset: FiQA -0.9% (59/150); NFCorpus +2.7% (91/150); Quora +3.8% (138/150); SciFact +3.5% (58/150)

Traffic-weighted nDCG@10 vs traffic priority: 276/600 wins (264 losses), mean -1.8% of headroom (median +0.0%), worst -0.0517 nDCG@10, Wilcoxon p = 7.3e-01

## Repair on every encoder pair

| Pair | Runs | Mean headroom | Patch ρ / h | vs practice | vs traffic priority | vs best of all four | vs traffic, β ≤ 0.2 |
|---|---|---|---|---|---|---|---|
| MiniLM-L6 → MiniLM-L12 | 20 | 0.085 | 0.42 / 0.81 | +40.5% (577/600) | +3.4% (365/600) | +2.3% (346/600) | +8.4% (166/200) |
| MiniLM-L6 → bge-small-v1.5 | 7 | 0.104 | 0.34 / 0.92 | +63.6% (209/210) | +0.7% (92/210) | +0.7% (92/210) | +2.8% (41/70) |
| MiniLM-L6 → multi-qa-MiniLM-L6 | 7 | 0.054 | 0.27 / 0.79 | +49.8% (199/210) | -0.6% (88/210) | -1.1% (86/210) | +0.6% (39/70) |
| bge-small-en → bge-small-v1.5 | 7 | 0.085 | 0.94 / 0.16 | -28.5% (59/210) | -4.4% (7/210) | -47.9% (4/210) | -10.2% (4/70) |

Gains are mean % of headroom over the stated competitor set (wins/settings). ρ / h: the patch's recovery and harm estimated by replay on the probe set (mean over datasets and seeds).

## VectorSentry with the logistic-regression detector

Same pipeline (MCKP + staged gate), flags and probabilities from the cross-validated probe logistic regression. Competitors: practice = KNN-OOD + FIFO / uniform patch; traffic (LR) = traffic-priority re-embed on the same LR flags.

| Pair | Runs | vs practice | vs traffic (LR) | vs traffic (LR), β ≤ 0.2 | vs traffic (LR), β ≥ 0.5 | kNN-vote VectorSentry vs practice |
|---|---|---|---|---|---|---|
| MiniLM-L6 → MiniLM-L12 | 12 | +42.6% (352/360) | +5.0% (225/360) | +11.9% (101/120) | +0.5% (76/180) | +40.4% (347/360) |
| MiniLM-L6 → bge-small-v1.5 | 7 | +63.6% (210/210) | +0.8% (88/210) | +3.6% (44/70) | -0.8% (28/105) | +63.6% (209/210) |
| MiniLM-L6 → multi-qa-MiniLM-L6 | 7 | +50.4% (195/210) | -1.4% (59/210) | -1.2% (27/70) | -1.1% (20/105) | +49.8% (199/210) |
| bge-small-en → bge-small-v1.5 | 7 | +5.1% (140/210) | -7.3% (48/210) | -11.8% (20/70) | -3.7% (18/105) | -28.5% (59/210) |

## Probe-set size

Detection F1 (mean over datasets, seeds and ratios; worst setting in brackets):

| Probe size | Fingerprint | Probe LogReg | Probe centroid |
|---|---|---|---|
| 25 | 0.818 [0.322] | 0.887 [0.528] | 0.805 [0.347] |
| 50 | 0.903 [0.481] | 0.938 [0.751] | 0.838 [0.420] |
| 100 | 0.951 [0.682] | 0.957 [0.746] | 0.845 [0.403] |
| 200 | 0.978 [0.827] | 0.979 [0.901] | 0.859 [0.454] |
| 300 | 0.987 [0.899] | 0.981 [0.898] | 0.863 [0.512] |
| 500 | 0.993 [0.959] | 0.987 [0.899] | 0.863 [0.468] |
| 1000 | 0.997 [0.977] | 0.992 [0.928] | 0.861 [0.479] |

End to end at 20% contamination: share of headroom VectorSentry recovers (mean over datasets and seeds), and the replay estimates of the patch's recovery ρ and harm h:

| Probe size | β=0.1 | β=0.3 | β=0.5 | ρ | h |
|---|---|---|---|---|---|
| 50 | 14.4% | 46.1% | 66.7% | 0.03 | 1.01 |
| 100 | 14.9% | 46.3% | 69.0% | 0.15 | 0.94 |
| 300 | 20.8% | 48.2% | 72.1% | 0.43 | 0.79 |
| 1000 | 39.1% | 68.3% | 80.9% | 0.61 | 0.80 |

## Approximate search (HNSW, M=32, efConstruction=200, efSearch=64)

HNSW recall@10 against exact search on the clean index: mean 0.988 (min 0.977) over 7 runs.

- vs practice: HNSW 201/210 wins (9 losses), mean +40.1% of headroom (median +44.7%), worst -0.0024 nDCG@10, Wilcoxon p = 8.0e-36; same runs, exact search: mean +43.0%, 205/210 wins
- vs traffic: HNSW 102/210 wins (92 losses), mean +1.7% of headroom (median +0.0%), worst -0.0126 nDCG@10, Wilcoxon p = 6.6e-03; same runs, exact search: mean +3.3%, 104/210 wins
- vs all: HNSW 98/210 wins (96 losses), mean +0.3% of headroom (median +0.0%), worst -0.0126 nDCG@10, Wilcoxon p = 3.4e-02; same runs, exact search: mean +2.4%, 101/210 wins
- Gate negative control under HNSW: 35/35 harmful settings; 93.3% of harmful patches blocked; loss 0.064 unchecked vs 0.002 gated

