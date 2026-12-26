"""CLI: aggregates the robustness experiments of run_extensions.py into one
Markdown summary (phase2_proposed/results/EXTENSIONS.md), CSV tables and
figures for the paper.

Gains are measured as in aggregate_study.py: at the same (dataset, seed,
ratio, budget), VectorSentry's nDCG@10 minus the best competitor's, as a
share of that setting's headroom (oracle repair minus no repair). The
competitor set is stated for every comparison:

  practice   FIFO re-embed or uniform patch on KNN-OOD flags (the original study)
  traffic    re-embed fingerprint-flagged documents busiest-first
  all        the best of FIFO, uniform patch, traffic priority on fingerprint
             flags, and traffic priority on KNN-OOD flags

Every section is skipped when its results are missing, so the script can be
run while experiments are still going.

Usage:
    python phase2_proposed/scripts/aggregate_extensions.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

RESULTS = _REPO_ROOT / "phase2_proposed" / "results"
OUT = RESULTS / "extensions"
DATASETS = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "fiqa": "FiQA", "quora": "Quora"}
PAIRS = {
    "minilm_l6__minilm_l12": "MiniLM-L6 → MiniLM-L12",
    "minilm_l6__bge_small_v15": "MiniLM-L6 → bge-small-v1.5",
    "minilm_l6__multiqa_minilm_l6": "MiniLM-L6 → multi-qa-MiniLM-L6",
    "bge_small_en__bge_small_v15": "bge-small-en → bge-small-v1.5",
}
DET_METHODS = {"fingerprint": "Fingerprint", "probe_logreg": "Probe LogReg", "probe_centroid": "Probe centroid",
               "knn_ood": "KNN-OOD", "lof": "LOF", "isolation_forest": "Isol. Forest"}
COMPETITORS = {
    "practice": ["fifo_full_reembed", "uniform_patch"],
    "traffic": ["fp_traffic_reembed"],
    "all": ["fifo_full_reembed", "uniform_patch", "fp_traffic_reembed", "knn_traffic_reembed"],
}
# Reference categorical palette (dataviz skill), fixed order; VectorSentry always takes slot 1.
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, MUTED = "#0b0b0b", "#52514e"


def _style(ax) -> None:
    ax.grid(axis="y", color="#e4e3df", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def _read(paths: list[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in paths if p.exists()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def seed_dirs(pair: str, root: str = "study") -> list[Path]:
    if root == "study" and pair != "minilm_l6__minilm_l12":
        return sorted((RESULTS / "study_pairs" / pair).glob("*/seed*"))
    return sorted((RESULTS / root).glob("*/seed*"))


def load_repair(pair: str, root: str = "study") -> pd.DataFrame:
    """Long table of every strategy's nDCG@10 per (dataset, seed, ratio, budget)."""
    frames = []
    for d in seed_dirs(pair, root):
        parts = [p for p in (d / "baseline.csv", d / "phase2.csv", d / "extras_remediation.csv") if p.exists()]
        if len(parts) < 3:
            continue
        if (d / "extras_logreg.csv").exists():
            parts.append(d / "extras_logreg.csv")
        df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        df["dataset"], df["seed"] = d.parent.name, int(d.name[4:])
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df[df.strategy != "negative_control_patch_clean"]
    # extras_remediation repeats no_remediation/oracle; keep one copy per setting.
    return df.drop_duplicates(subset=["dataset", "seed", "ratio", "strategy", "budget_level"], keep="first")


def gains(df: pd.DataFrame, competitors: list[str], subject: str = "phase2_verified",
          metric: str = "ndcg@10") -> pd.DataFrame:
    rows = []
    for (dataset, seed, ratio), g in df.groupby(["dataset", "seed", "ratio"]):
        no_rem = g[g.strategy == "no_remediation"][metric]
        oracle = g[g.strategy == "oracle_full_recovery"][metric]
        if no_rem.empty or oracle.empty:
            continue
        headroom = oracle.iloc[0] - no_rem.iloc[0]
        by_budget = g[g.budget_level.notna() & (g.strategy != "no_remediation")]
        for level, b in by_budget.groupby("budget_level"):
            values = b.set_index("strategy")[metric]
            if subject not in values or not all(c in values for c in competitors):
                continue
            best = max(values[c] for c in competitors)
            best_name = max(competitors, key=lambda c: values[c])
            rows.append({"dataset": dataset, "seed": seed, "ratio": ratio, "budget_level": level,
                         "headroom": headroom, "value": values[subject], "best": best, "best_name": best_name,
                         "abs_gain": values[subject] - best,
                         "pct_headroom": 100 * (values[subject] - best) / headroom if headroom > 0 else 0.0})
    return pd.DataFrame(rows)


def summarize_gain(g: pd.DataFrame) -> dict:
    if g.empty:
        return {}
    wins = int((g.abs_gain > 0).sum())
    ties = int((g.abs_gain == 0).sum())
    nonzero = g[g.abs_gain != 0]
    p = wilcoxon(nonzero.value, nonzero.best, alternative="greater").pvalue if len(nonzero) > 10 else float("nan")
    return {"n": len(g), "wins": wins, "ties": ties, "losses": len(g) - wins - ties,
            "mean_pct": g.pct_headroom.mean(), "median_pct": g.pct_headroom.median(),
            "mean_abs": g.abs_gain.mean(), "worst_abs": g.abs_gain.min(), "p": p}


def fmt_gain(s: dict) -> str:
    if not s:
        return "—"
    return (f"{s['wins']}/{s['n']} wins ({s['losses']} losses), mean {s['mean_pct']:+.1f}% of headroom "
            f"(median {s['median_pct']:+.1f}%), worst {s['worst_abs']:+.4f} nDCG@10, Wilcoxon p = {s['p']:.1e}")


def pm(series: pd.Series, digits: int = 3) -> str:
    if series.empty:
        return "—"
    sd = series.std(ddof=1) if len(series) > 1 else 0.0
    return f"{series.mean():.{digits}f} ± {sd:.{digits}f}"


# ---------------------------------------------------------------------------


def detection_section(lines: list[str]) -> pd.DataFrame:
    rows = []
    for pair in PAIRS:
        for d in seed_dirs(pair):
            for name in ("detection.csv", "extras_detection.csv"):
                p = d / name
                if not p.exists():
                    continue
                df = pd.read_csv(p)
                df = df.assign(pair=pair, dataset=d.parent.name, seed=int(d.name[4:]))
                rows.append(df[["pair", "dataset", "seed", "ratio", "method", "precision", "recall", "f1"]])
    if not rows:
        return pd.DataFrame()
    det = pd.concat(rows, ignore_index=True).drop_duplicates(subset=["pair", "dataset", "seed", "ratio", "method"])
    det.to_csv(OUT / "detection_all.csv", index=False)

    lines += ["## Detection: probe-trained classifiers and more encoder pairs", "",
              "F1 with probe documents excluded; mean over contamination ratios, then mean ± std over seeds. "
              "KNN-OOD, LOF and Isolation Forest are given the true contamination ratio; the three probe-based "
              "detectors are given none.", ""]
    main = det[det.pair == "minilm_l6__minilm_l12"]
    methods = [m for m in DET_METHODS if m in main.method.unique()]
    lines += ["### Main pair (MiniLM-L6 → MiniLM-L12)", "", "| Dataset | " + " | ".join(DET_METHODS[m] for m in methods) + " |",
              "|---" * (len(methods) + 1) + "|"]
    for ds in DATASETS:
        sub = main[main.dataset == ds]
        if sub.empty:
            continue
        cells = [pm(sub[sub.method == m].groupby("seed").f1.mean()) for m in methods]
        lines.append(f"| {DATASETS[ds]} | " + " | ".join(cells) + " |")

    lines += ["", "### All encoder pairs (mean over datasets and seeds; worst single setting in brackets)", "",
              "| Pair | Runs | " + " | ".join(DET_METHODS.values()) + " |", "|---" * (len(DET_METHODS) + 2) + "|"]
    for pair, label in PAIRS.items():
        sub = det[det.pair == pair]
        if sub.empty:
            continue
        runs = sub.groupby(["dataset", "seed"]).ngroups
        cells = []
        for m in DET_METHODS:
            s = sub[sub.method == m]
            cells.append(f"{s.f1.mean():.3f} [{s.f1.min():.3f}]" if len(s) else "—")
        lines.append(f"| {label} | {runs} | " + " | ".join(cells) + " |")
    lines.append("")
    return det


def repair_section(lines: list[str]) -> None:
    df = load_repair("minilm_l6__minilm_l12")
    if df.empty or "fp_traffic_reembed" not in df.strategy.unique():
        return
    lines += ["## Repair: stronger baselines (main pair, all datasets and seeds)", ""]
    table = []
    for comp in COMPETITORS:
        for subject in ("phase2_verified", "phase2_unverified"):
            g = gains(df, COMPETITORS[comp], subject)
            s = summarize_gain(g)
            table.append({"competitors": comp, "subject": subject, **s})
            lines.append(f"- **{subject} vs {comp}** ({', '.join(COMPETITORS[comp])}): {fmt_gain(s)}")
    pd.DataFrame(table).to_csv(OUT / "repair_vs_baselines.csv", index=False)

    g = gains(df, COMPETITORS["traffic"])
    g.to_csv(OUT / "gains_vs_traffic.csv", index=False)
    lines += ["", "### VectorSentry vs fingerprint + traffic-priority re-embed, by contamination ratio and budget "
              "(mean % of headroom; wins/settings)", "",
              "| Ratio | " + " | ".join(f"β={b:g}" for b in sorted(g.budget_level.unique())) + " | All budgets |",
              "|---" * (g.budget_level.nunique() + 2) + "|"]
    for ratio, r in g.groupby("ratio"):
        cells = [f"{b.pct_headroom.mean():+.1f} ({int((b.abs_gain > 0).sum())}/{len(b)})"
                 for _, b in r.groupby("budget_level")]
        lines.append(f"| {ratio:.0%} | " + " | ".join(cells) + f" | {r.pct_headroom.mean():+.1f} "
                     f"({int((r.abs_gain > 0).sum())}/{len(r)}) |")
    lines += ["", "By dataset: " + "; ".join(
        f"{DATASETS[d]} {x.pct_headroom.mean():+.1f}% ({int((x.abs_gain > 0).sum())}/{len(x)})"
        for d, x in g.groupby("dataset")), ""]
    for label, part in (("Tight budgets (β ≤ 0.2)", g[g.budget_level <= 0.2]),
                        ("Middle budgets (β = 0.3)", g[np.isclose(g.budget_level, 0.3)]),
                        ("Generous budgets (β ≥ 0.5)", g[g.budget_level >= 0.5])):
        lines.append(f"- {label} vs traffic priority: {fmt_gain(summarize_gain(part))}")
    lines.append("")
    ga = gains(df, COMPETITORS["all"])
    lines += ["Against the best of all four baselines, by dataset: " + "; ".join(
        f"{DATASETS[d]} {x.pct_headroom.mean():+.1f}% ({int((x.abs_gain > 0).sum())}/{len(x)})"
        for d, x in ga.groupby("dataset")), ""]
    tw = gains(df, COMPETITORS["traffic"], metric="ndcg@10_traffic_weighted")
    lines += [f"Traffic-weighted nDCG@10 vs traffic priority: {fmt_gain(summarize_gain(tw))}", ""]
    plot_vs_traffic(g, OUT / "fig_ext_vs_traffic.png")
    plot_quality(df, OUT / "fig_ext_quality_r20.png")


def pairs_section(lines: list[str]) -> None:
    lines += ["## Repair on every encoder pair", "",
              "| Pair | Runs | Mean headroom | Patch ρ / h | vs practice | vs traffic priority | vs best of all four "
              "| vs traffic, β ≤ 0.2 |",
              "|---|---|---|---|---|---|---|---|"]
    rows = []
    for pair, label in PAIRS.items():
        df = load_repair(pair)
        if df.empty:
            continue
        effects = [json.loads(p.read_text()) for d in seed_dirs(pair) if (p := d / "extras_effects.json").exists()]
        rho = np.mean([e["recovery_patch_used"] for e in effects]) if effects else float("nan")
        harm = np.mean([e["harm_patch_used"] for e in effects]) if effects else float("nan")
        cells = []
        for comp in ("practice", "traffic", "all"):
            s = summarize_gain(gains(df, COMPETITORS[comp]))
            cells.append(f"{s['mean_pct']:+.1f}% ({s['wins']}/{s['n']})" if s else "—")
            rows.append({"pair": pair, "competitors": comp, **s})
        gt = gains(df, COMPETITORS["traffic"])
        s = summarize_gain(gt[gt.budget_level <= 0.2]) if not gt.empty else {}
        cells.append(f"{s['mean_pct']:+.1f}% ({s['wins']}/{s['n']})" if s else "—")
        g = gains(df, COMPETITORS["practice"])
        runs = df.groupby(["dataset", "seed"]).ngroups
        lines.append(f"| {label} | {runs} | {g.headroom.mean():.3f} | {rho:.2f} / {harm:.2f} | " + " | ".join(cells) + " |")
    pd.DataFrame(rows).to_csv(OUT / "pairs_repair.csv", index=False)
    lines += ["", "Gains are mean % of headroom over the stated competitor set (wins/settings). ρ / h: the patch's "
              "recovery and harm estimated by replay on the probe set (mean over datasets and seeds).", ""]


def logreg_section(lines: list[str]) -> None:
    """VectorSentry with the logistic-regression provenance detector."""
    header = False
    rows = []
    for pair, label in PAIRS.items():
        df = load_repair(pair)
        if df.empty or "phase2_verified_logreg" not in df.strategy.unique():
            continue
        runs = df[df.strategy == "phase2_verified_logreg"][["dataset", "seed"]].drop_duplicates()
        df = df.merge(runs, on=["dataset", "seed"])
        if not header:
            lines += ["## VectorSentry with the logistic-regression detector", "",
                      "Same pipeline (MCKP + staged gate), flags and probabilities from the cross-validated probe "
                      "logistic regression. Competitors: practice = KNN-OOD + FIFO / uniform patch; traffic (LR) = "
                      "traffic-priority re-embed on the same LR flags.", "",
                      "| Pair | Runs | vs practice | vs traffic (LR) | vs traffic (LR), β ≤ 0.2 | vs traffic (LR), β ≥ 0.5 | "
                      "kNN-vote VectorSentry vs practice |", "|---|---|---|---|---|---|---|"]
            header = True
        cells = []
        for comp, sub in ((COMPETITORS["practice"], None), (["logreg_traffic_reembed"], None),
                          (["logreg_traffic_reembed"], "tight"), (["logreg_traffic_reembed"], "generous")):
            g = gains(df, comp, subject="phase2_verified_logreg")
            if sub == "tight":
                g = g[g.budget_level <= 0.2]
            elif sub == "generous":
                g = g[g.budget_level >= 0.5]
            s = summarize_gain(g)
            cells.append(f"{s['mean_pct']:+.1f}% ({s['wins']}/{s['n']})" if s else "—")
            rows.append({"pair": pair, "competitors": "+".join(comp), "subset": sub or "all", **s})
        s = summarize_gain(gains(df, COMPETITORS["practice"]))
        cells.append(f"{s['mean_pct']:+.1f}% ({s['wins']}/{s['n']})" if s else "—")
        lines.append(f"| {label} | {len(runs)} | " + " | ".join(cells) + " |")
    if header:
        pd.DataFrame(rows).to_csv(OUT / "logreg_pipeline.csv", index=False)
        lines.append("")


def probe_section(lines: list[str]) -> None:
    df = _read(sorted((RESULTS / "probe_sweep").glob("*/seed*.csv")))
    if df.empty:
        return
    det = df[df.kind == "detection"]
    lines += ["## Probe-set size", "", "Detection F1 (mean over datasets, seeds and ratios; worst setting in brackets):", "",
              "| Probe size | " + " | ".join(DET_METHODS[m] for m in ("fingerprint", "probe_logreg", "probe_centroid")) + " |",
              "|---|---|---|---|"]
    for size, s in det.groupby("probe_size"):
        cells = [f"{s[s.method == m].f1.mean():.3f} [{s[s.method == m].f1.min():.3f}]"
                 for m in ("fingerprint", "probe_logreg", "probe_centroid")]
        lines.append(f"| {int(size)} | " + " | ".join(cells) + " |")
    e2e = df[df.kind == "e2e"].copy()
    ref = df[df.kind == "reference"].pivot_table(index=["dataset", "seed"], columns="strategy", values="ndcg@10")
    if not e2e.empty:
        e2e = e2e.join(ref, on=["dataset", "seed"])
        e2e["recovered"] = 100 * (e2e["ndcg@10"] - e2e["no_remediation"]) / (e2e["oracle_full_recovery"] - e2e["no_remediation"])
        lines += ["", "End to end at 20% contamination: share of headroom VectorSentry recovers (mean over datasets and "
                  "seeds), and the replay estimates of the patch's recovery ρ and harm h:", "",
                  "| Probe size | " + " | ".join(f"β={b:g}" for b in sorted(e2e.budget_level.unique())) + " | ρ | h |",
                  "|---" * (e2e.budget_level.nunique() + 3) + "|"]
        for size, s in e2e.groupby("probe_size"):
            cells = [f"{x.recovered.mean():.1f}%" for _, x in s.groupby("budget_level")]
            lines.append(f"| {int(size)} | " + " | ".join(cells) + f" | {s.recovery_patch.mean():.2f} | {s.harm_patch.mean():.2f} |")
        e2e.to_csv(OUT / "probe_e2e.csv", index=False)
    lines.append("")
    plot_probe(det, e2e, OUT / "fig_ext_probe.png")


def hnsw_section(lines: list[str]) -> None:
    df = load_repair("minilm_l6__minilm_l12", root="study_hnsw")
    if df.empty:
        return
    recalls = [json.loads(p.read_text())["recall_at_10_vs_exact_clean_index"]
               for p in sorted((RESULTS / "study_hnsw").glob("*/seed*/hnsw_recall.json"))]
    exact = load_repair("minilm_l6__minilm_l12")
    exact = exact.merge(df[["dataset", "seed"]].drop_duplicates(), on=["dataset", "seed"])
    lines += ["## Approximate search (HNSW, M=32, efConstruction=200, efSearch=64)", "",
              f"HNSW recall@10 against exact search on the clean index: mean {np.mean(recalls):.3f} "
              f"(min {np.min(recalls):.3f}) over {len(recalls)} runs.", ""]
    for comp in ("practice", "traffic", "all"):
        s_h, s_e = summarize_gain(gains(df, COMPETITORS[comp])), summarize_gain(gains(exact, COMPETITORS[comp]))
        lines.append(f"- vs {comp}: HNSW {fmt_gain(s_h)}; same runs, exact search: mean {s_e.get('mean_pct', float('nan')):+.1f}%, "
                     f"{s_e.get('wins', 0)}/{s_e.get('n', 0)} wins")
    control = _read(sorted((RESULTS / "study_hnsw").glob("*/seed*/phase2.csv")))
    control = control[control.strategy == "negative_control_patch_clean"]
    if not control.empty:
        harmful = control[control["ndcg@10_if_shipped_unchecked"] < control["ndcg@10_no_remediation"]]
        lines.append(f"- Gate negative control under HNSW: {len(harmful)}/{len(control)} harmful settings; "
                     f"{harmful.n_rolled_back.sum() / max(1, harmful.n_flagged.sum()):.1%} of harmful patches blocked; loss "
                     f"{(harmful['ndcg@10_no_remediation'] - harmful['ndcg@10_if_shipped_unchecked']).mean():.3f} unchecked vs "
                     f"{(harmful['ndcg@10_no_remediation'] - harmful['ndcg@10']).mean():.3f} gated")
    lines.append("")


def scale_section(lines: list[str]) -> None:
    csv, tj = RESULTS / "scale" / "quora_full.csv", RESULTS / "scale" / "quora_full_timings.json"
    if not csv.exists():
        return
    df, t = pd.read_csv(csv), json.loads(tj.read_text())
    lines += [f"## Scale: the whole Quora corpus ({t['n_documents']:,} documents, 20% contamination, seed 42)", ""]
    det = df[df.kind == "detection"]
    lines += ["Detection F1: " + ", ".join(f"{DET_METHODS[r.method]} {r.f1:.3f}" for r in det.itertuples()), ""]
    rep = df[df.kind == "repair"]
    lines += ["| Strategy | " + " | ".join(f"β={b:g} exact / HNSW" for b in sorted(rep.budget_level.dropna().unique()) if b > 0) + " |",
              "|---" * (rep.budget_level.dropna().nunique()) + "|"]
    for strategy, s in rep[rep.budget_level > 0].groupby("strategy", sort=False):
        cells = [f"{r['ndcg@10']:.4f} / {r['ndcg@10_hnsw']:.4f}" for _, r in s.sort_values("budget_level").iterrows()]
        lines.append(f"| {strategy} | " + " | ".join(cells) + " |")
    for strategy in ("no_remediation", "oracle_full_recovery"):
        r = rep[rep.strategy == strategy].iloc[0]
        lines.append(f"\n{strategy}: {r['ndcg@10']:.4f} exact / {r['ndcg@10_hnsw']:.4f} HNSW")
    lines += ["", "Run time (seconds): " + "; ".join(f"{k} {v:.1f}" for k, v in t.items()
                                                       if isinstance(v, float) and k not in ("recovery_patch", "harm_patch")), ""]


# ---------------------------------------------------------------------------
# figures


def plot_vs_traffic(g: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ratios = sorted(g.ratio.unique())
    for k, ratio in enumerate(ratios):
        m = g[g.ratio == ratio].groupby("budget_level").pct_headroom.mean()
        ax.plot(m.index, m.values, marker="o", ms=4, lw=2, color=C[k], label=f"{ratio:.0%}")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("Budget level β", fontsize=8, color=INK)
    ax.set_ylabel("Gain over traffic-priority\nre-embed (% of headroom)", fontsize=8, color=INK)
    _style(ax)
    ax.legend(title="Contamination", fontsize=7, title_fontsize=7, frameon=False, ncol=1, loc="center left",
              bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_quality(df: pd.DataFrame, out: Path, ratio: float = 0.2) -> None:
    sub = df[np.isclose(df.ratio, ratio)]
    styles = [("phase2_verified", "VectorSentry", C[0], 2.2), ("fp_traffic_reembed", "Fingerprint + traffic re-embed", C[1], 1.5),
              ("fifo_full_reembed", "KNN-OOD + FIFO re-embed", C[2], 1.5), ("uniform_patch", "KNN-OOD + uniform patch", C[3], 1.5)]
    datasets = [d for d in DATASETS if d in sub.dataset.unique()]
    fig, axes = plt.subplots(1, len(datasets), figsize=(7.16, 2.2), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        s = sub[sub.dataset == ds]
        for strategy, label, color, lw in styles:
            g = s[s.strategy == strategy].groupby("budget_level")["ndcg@10"]
            mean, sd = g.mean(), g.std(ddof=1).fillna(0)
            ax.plot(mean.index, mean.values, marker="o", ms=3, lw=lw, color=color, label=label)
            ax.fill_between(mean.index, mean - sd, mean + sd, color=color, alpha=0.12, lw=0)
        ax.axhline(s[s.strategy == "no_remediation"]["ndcg@10"].mean(), color=MUTED, ls=":", lw=1, label="No repair")
        ax.axhline(s[s.strategy == "oracle_full_recovery"]["ndcg@10"].mean(), color=INK, ls="--", lw=1, label="Oracle")
        ax.set_title(DATASETS[ds], fontsize=9, color=INK)
        ax.set_xlabel("Budget level β", fontsize=8, color=INK)
        _style(ax)
    axes[0][0].set_ylabel("nDCG@10", fontsize=8, color=INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_probe(det: pd.DataFrame, e2e: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3))
    for k, m in enumerate(("fingerprint", "probe_logreg", "probe_centroid")):
        s = det[det.method == m].groupby("probe_size").f1
        axes[0].plot(s.mean().index, s.mean().values, marker="o", ms=4, lw=2, color=C[k], label=DET_METHODS[m])
    axes[0].set_xscale("log")
    sizes = sorted(det.probe_size.unique())
    axes[0].set_xticks(sizes, [str(int(s)) for s in sizes])
    axes[0].minorticks_off()
    axes[0].set_xlabel("Probe documents |P|", fontsize=8, color=INK)
    axes[0].set_ylabel("Detection F1", fontsize=8, color=INK)
    axes[0].legend(fontsize=7, frameon=False)
    _style(axes[0])
    if not e2e.empty:
        for k, (level, s) in enumerate(e2e.groupby("budget_level")):
            m = s.groupby("probe_size").recovered.mean()
            axes[1].plot(m.index, m.values, marker="o", ms=4, lw=2, color=C[k], label=f"β = {level:g}")
        axes[1].set_xscale("log")
        sizes = sorted(e2e.probe_size.unique())
        axes[1].set_xticks(sizes, [str(int(s)) for s in sizes])
        axes[1].minorticks_off()
        axes[1].set_xlabel("Probe documents |P|", fontsize=8, color=INK)
        axes[1].set_ylabel("Headroom recovered (%)\nat 20% contamination", fontsize=8, color=INK)
        axes[1].legend(fontsize=7, frameon=False)
        _style(axes[1])
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# Robustness experiments: summary", "",
             "Produced by `aggregate_extensions.py` from the outputs of `run_extensions.py`.", ""]
    detection_section(lines)
    repair_section(lines)
    pairs_section(lines)
    logreg_section(lines)
    probe_section(lines)
    hnsw_section(lines)
    scale_section(lines)
    (OUT / "EXTENSIONS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
