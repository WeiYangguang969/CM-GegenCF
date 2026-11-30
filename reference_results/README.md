# Recorded aggregate results

These are measured aggregate outputs from the manuscript's completed runs, copied without changing values. They are not produced by the portable synthetic smoke test. New evaluations write to `runs/` or `results/` and should retain their own data/configuration/backend provenance.

| File | Scope |
| --- | --- |
| `main_results.csv` | 80 model-dataset configurations, 16 configurations on each of five original test tasks |
| `baseline_selected_parameters.csv` | Validation-selected P3alpha, RP3beta and ChebyCF parameters |
| `dataset_statistics.csv` | Fitting graph and eligible evaluation-user counts |
| `matched_support_results.csv` | Original diagnostic support controls; 2,048 users per dataset |
| `support_paired_contrasts.csv` | Paired contrasts and the original multiple-comparison correction |
| `support_budget_sensitivity.csv` | Eight original diagnostic means and paired changes from M=256 |
| `efficiency_amazon_book.csv` | Three support budgets, 1,024 diagnostic users, three serial CPU repeats per budget |

The main test, support diagnostics, calibration and efficiency populations differ. Their NDCG values must not be combined as if they came from the same experiment. References to `results/...` inside these CSVs identify paths in the original experiment archive, not files bundled in this compact release. Per-user arrays and the public interaction data are deliberately not redistributed.
