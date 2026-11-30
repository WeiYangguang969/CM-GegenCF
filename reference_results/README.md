# Recorded aggregate results

These are measured aggregate outputs from the manuscript's completed runs, copied without changing values. They are not produced by the portable synthetic smoke test. New evaluations write to `runs/` or `results/` and should retain their own data/configuration/backend provenance.

| File | Scope |
| --- | --- |
| `main_results.csv` | 80 model-dataset configurations, 16 configurations on each of five original test tasks |
| `baseline_selected_parameters.csv` | Validation-selected P3alpha, RP3beta and ChebyCF parameters |
| `dataset_statistics.csv` | Fitting graph and eligible evaluation-user counts |
| `progressive_construction.csv` | 25 recorded construction-stage rows on the five original benchmark tasks; adding stages is not complete-model ablation |
| `score_term_removals.csv` | Six full-model/direct-deletion rows on the separate Amazon-Book and Gowalla diagnostic holdouts, 2,048 users per dataset |
| `calibration_confirmation_results.csv` | 42 result rows from the separate three-dataset calibration study on Amazon-Book, Gowalla and LastFM |
| `calibration_primary_comparisons.csv` | 12 primary paired comparisons from that calibration study, with their original Holm correction |
| `calibration_secondary_comparisons.csv` | 18 secondary paired comparisons from that calibration study, with their original Holm correction |
| `matched_support_results.csv` | Original diagnostic support controls; 2,048 users per dataset |
| `support_paired_contrasts.csv` | Paired contrasts and the original multiple-comparison correction |
| `support_budget_sensitivity.csv` | Eight original diagnostic means and paired changes from M=256 |
| `efficiency_amazon_book.csv` | Three support budgets, 1,024 diagnostic users, three serial CPU repeats per budget |

The main test, support diagnostics, calibration and efficiency populations differ. Their NDCG values must not be combined as if they came from the same experiment. References to `results/...` inside these CSVs identify paths in the original experiment archive, not files bundled in this compact release. Per-user arrays and the public interaction data are deliberately not redistributed.

The construction-stage results use the original benchmark tasks. The direct score-term removals instead use the 2,048-user diagnostic holdouts and keep the original multiplier, anchors and residual fixed. The three-dataset calibration study selects configurations on tuning users and evaluates separate confirmation users; its normalized variants are mechanism comparisons and do not replace the original CM-GegenCF configuration or the main comparison table. These are distinct experimental protocols, and the calibration study is not an independent-dataset confirmation of the main table.

The `source` paths and `source_selector` strings are preserved verbatim for traceability. Older selector labels, including names containing `Innov.`, identify historical runs; they are not current innovation claims. The five added CSVs are byte-for-byte copies of completed aggregate outputs. No per-user arrays are included.

The three `calibration_selection/*.json` files preserve the frozen selections and tuning means for all nine calibrated families. In particular, LastFM selects beta=0 for normalized Top-M; other local families can select nonzero weights. These parameter records belong only to the calibration protocol above.
