"""CLI: dependency-aware significance tests for the main 600-setting study.

The 600 matched settings are not independent: the 30 (ratio, budget) settings
of one (dataset, seed) run share the corpus sample, the query popularity and
the probe set. This script treats each run as one unit. For every comparison
it averages the gain over the run's settings, then reports

  * how many of the 20 runs have a positive mean gain,
  * a one-sided Wilcoxon signed-rank test over the 20 run means,
  * a 95% bootstrap confidence interval for the mean gain that resamples
    whole runs within each dataset (10,000 resamples).

Gains are % of headroom, computed exactly as in aggregate_extensions.py.

Usage:
    python phase2_proposed/scripts/cluster_stats.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_extensions import COMPETITORS, OUT, gains, load_repair  # noqa: E402

N_BOOT = 10_000


def run_means(g: pd.DataFrame) -> pd.Series:
    return g.groupby(["dataset", "seed"]).pct_headroom.mean()


def cluster_ci(means: pd.Series, rng: np.random.Generator) -> tuple[float, float]:
    groups = [v.to_numpy() for _, v in means.groupby(level="dataset")]
    boots = np.empty(N_BOOT)
    for i in range(N_BOOT):
        boots[i] = np.concatenate([rng.choice(v, size=len(v), replace=True) for v in groups]).mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(label: str, g: pd.DataFrame, rng: np.random.Generator) -> dict:
    m = run_means(g)
    p = wilcoxon(m.to_numpy(), alternative="greater").pvalue
    lo, hi = cluster_ci(m, rng)
    return {"comparison": label, "settings": len(g), "runs": len(m), "runs_positive": int((m > 0).sum()),
            "mean_pct": g.pct_headroom.mean(), "ci_low": lo, "ci_high": hi, "wilcoxon_p_runs": p}


def main() -> None:
    rng = np.random.default_rng(0)
    df = load_repair("minilm_l6__minilm_l12")
    practice = gains(df, COMPETITORS["practice"])
    traffic = gains(df, COMPETITORS["traffic"])
    traffic_w = gains(df, COMPETITORS["traffic"], metric="ndcg@10_traffic_weighted")
    rows = [
        summarize("vs practice, all budgets", practice, rng),
        summarize("vs traffic priority, all budgets", traffic, rng),
        summarize("vs traffic priority, beta <= 0.2", traffic[traffic.budget_level <= 0.2], rng),
        summarize("vs traffic priority, beta = 0.3", traffic[np.isclose(traffic.budget_level, 0.3)], rng),
        summarize("vs traffic priority, beta >= 0.5", traffic[traffic.budget_level >= 0.5], rng),
        summarize("vs traffic priority, traffic-weighted nDCG@10", traffic_w, rng),
    ]
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "cluster_stats.csv", index=False)

    lines = ["# Dependency-aware tests (main pair, 4 datasets x 5 seeds = 20 runs)", "",
             "Each (dataset, seed) run is one unit: gains are averaged over its (ratio, budget) settings. "
             "Wilcoxon: one-sided signed-rank test over the 20 run means. CI: 95% bootstrap over runs, "
             f"resampled within each dataset ({N_BOOT:,} resamples).", "",
             "| Comparison | Settings | Runs with positive mean | Mean gain (% of headroom) | 95% CI | Wilcoxon p (runs) |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['comparison']} | {r['settings']} | {r['runs_positive']}/{r['runs']} | "
                     f"{r['mean_pct']:+.1f} | [{r['ci_low']:+.1f}, {r['ci_high']:+.1f}] | {r['wilcoxon_p_runs']:.1e} |")
    (OUT / "CLUSTER_STATS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
