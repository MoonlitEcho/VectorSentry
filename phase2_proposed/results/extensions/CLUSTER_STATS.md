# Dependency-aware tests (main pair, 4 datasets x 5 seeds = 20 runs)

Each (dataset, seed) run is one unit: gains are averaged over its (ratio, budget) settings. Wilcoxon: one-sided signed-rank test over the 20 run means. CI: 95% bootstrap over runs, resampled within each dataset (10,000 resamples).

| Comparison | Settings | Runs with positive mean | Mean gain (% of headroom) | 95% CI | Wilcoxon p (runs) |
|---|---|---|---|---|---|
| vs practice, all budgets | 600 | 20/20 | +40.5 | [+38.4, +42.5] | 9.5e-07 |
| vs traffic priority, all budgets | 600 | 17/20 | +3.4 | [+2.4, +4.5] | 1.8e-05 |
| vs traffic priority, beta <= 0.2 | 200 | 20/20 | +8.4 | [+6.5, +10.2] | 9.5e-07 |
| vs traffic priority, beta = 0.3 | 100 | 13/20 | +2.8 | [+0.3, +5.5] | 3.2e-02 |
| vs traffic priority, beta >= 0.5 | 300 | 9/20 | +0.4 | [-0.3, +1.1] | 5.4e-01 |
| vs traffic priority, traffic-weighted nDCG@10 | 600 | 12/20 | -1.8 | [-7.6, +4.1] | 5.7e-01 |
