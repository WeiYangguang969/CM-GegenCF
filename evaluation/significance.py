"""
Evaluation Metrics & Statistical Significance Testing Module.
Implements:
  - Full-Ranking Recall@K, NDCG@K, and Long-Tail Recall@K (Tail-R@20)
  - Paired Student's t-test, Wilcoxon signed-rank test, 1,000-resample Bootstrap 95% CI,
    Cohen's d effect size, and Holm-Bonferroni multiple-testing correction.
"""
import numpy as np
from scipy import stats


def compute_significance_tests(
    user_metric_proposed: np.ndarray,
    user_metric_baseline: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict:
    diff = np.asarray(user_metric_proposed, dtype=np.float64) - np.asarray(user_metric_baseline, dtype=np.float64)
    n = len(diff)
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1))
    se_diff = std_diff / np.sqrt(n) if n > 0 else 0.0

    if std_diff < 1e-15:
        t_stat, p_val_t = 0.0, 1.0
    else:
        t_stat, p_val_t = stats.ttest_rel(user_metric_proposed, user_metric_baseline)

    nonzero_diff = diff[np.abs(diff) > 1e-12]
    if len(nonzero_diff) > 10:
        try:
            w_stat, p_val_w = stats.wilcoxon(nonzero_diff)
        except Exception:
            w_stat, p_val_w = 0.0, 1.0
    else:
        w_stat, p_val_w = 0.0, 1.0

    cohens_d = mean_diff / (std_diff + 1e-12)

    # Vectorized chunked bootstrap for 95% CI
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    chunk = 100
    for start in range(0, n_bootstrap, chunk):
        end = min(n_bootstrap, start + chunk)
        idx = rng.integers(0, n, size=(end - start, n))
        boot_means[start:end] = np.mean(diff[idx], axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    return {
        "n_users": int(n),
        "proposed_mean": float(np.mean(user_metric_proposed)),
        "proposed_std": float(np.std(user_metric_proposed, ddof=1)),
        "baseline_mean": float(np.mean(user_metric_baseline)),
        "baseline_std": float(np.std(user_metric_baseline, ddof=1)),
        "mean_diff": mean_diff,
        "se_diff": float(se_diff),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "t_stat": float(t_stat),
        "p_value_ttest": float(p_val_t),
        "wilcoxon_stat": float(w_stat),
        "p_value_wilcoxon": float(p_val_w),
        "cohens_d": float(cohens_d),
    }


def holm_bonferroni_correction(p_values: list) -> list:
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = p_values[idx] * (m - rank)
        running_max = max(running_max, adj)
        adjusted[idx] = min(1.0, running_max)
    return adjusted.tolist()
