# Reproduction guide

Run commands from this release directory. `reproduce.py` is the portable entry point for the unchanged CM-GegenCF model. It provides a synthetic integration check and a fresh evaluation of the original complete-model configuration. It does not claim to rerun every historical experiment with one command.

## 1. Install and build

Use Python 3.10 or later and install the requirements described in the root README. Build the native C kernel locally:

```sh
python scripts/build_native.py
python reproduce.py help
```

`--help` works before the native library is built. Actual scoring needs the locally compiled library and NumPy/SciPy/PyYAML. The core loads `models/libfast_kernels.dll` on Windows and `models/libfast_kernels.so` on Linux. Compiler, BLAS, CPU, and thread differences can change floating-point details and runtime. Do not substitute a smaller rank to make a full benchmark appear to fit.

## 2. Synthetic smoke check

```sh
python reproduce.py smoke
# Optional persisted output in a new directory:
python reproduce.py smoke --output runs/smoke_01
```

This generates a deterministic binary graph with 64 users and 96 items, fits the real CM-GegenCF implementation with explicitly small synthetic-test ranks, scores the full catalog, masks observed items, and computes Recall/NDCG at 10 and 20. It checks finite metrics and that no observed item appears in the returned ranks. The JSON status is `passed_synthetic_smoke`. **These synthetic numbers are not paper results.** No public dataset or external baseline code is required.

## 3. Evaluate the complete original model

Prepare the dataset files following `data/README.md`. The expected file names are:

| Dataset | Fitting graph | Query history | Evaluation targets |
| --- | --- | --- | --- |
| lastfm | `lastfm_train.npz` | same training matrix | `lastfm_test.npz` |
| gowalla | `gowalla_train.npz` | same training matrix | `gowalla_test.npz` |
| yelp2018 | `yelp2018_train.npz` | same training matrix | `yelp2018_test.npz` |
| amazon-book | `amazon-book_train.npz` | same training matrix | `amazon-book_test.npz` |
| ml20m | `ml20m_fit_train.npz` | `ml20m_eval_in.npz` | `ml20m_eval_gt.npz` |

All matrices must be binary SciPy sparse NPZ files with consistent item columns. The last two matrices must share evaluation-user row identities and have no overlapping observed/target interactions. MovieLens-20M uses disjoint fitting and evaluation users; its task differs from the four shared-user datasets.

```sh
python reproduce.py model --dataset lastfm --data-dir data/npz --output runs/lastfm_01
python reproduce.py model --dataset amazon-book --data-dir data/npz --output runs/amazon_01 --batch-size 128
# Equivalent direct entry:
python scripts/run_model.py --dataset ml20m --data-dir data/npz --output runs/ml20m_01
```

An existing output directory is rejected, including an empty one. Use a new path for each run. The entry point reads the dataset's original parameters from `configs/proposed_model.yaml`, including spectral and residual ranks; the default batch size is also taken from that configuration. `--batch-size` changes batching, not the user population or candidate set. The runner refuses graphs whose dimensions would silently reduce the requested active ranks. `--config` can point to an explicitly different configuration; such a run is not the original configuration.

Every supplied evaluation row is scored against all item columns. Observed history items are masked; ties are ordered by ascending item ID. Means exclude empty-target rows. The output contains:

- `metadata.json`: configuration, data/source/kernel hashes, matrix dimensions, library versions and evaluation rules;
- `aggregate.csv`: complete-model aggregate metrics;
- `per_user.npz`: per-user metrics, valid-user mask and Top-20 item IDs;
- `completed.json`: completion status, timings and output hashes, or `failed.json` if execution fails.

These outputs belong in an ignored `runs/` directory. The recorded `reference_results/` remain unchanged. This portable evaluation uses an explicit deterministic tie rule; some historical paper rows use different native tie handling. Different BLAS/SVD implementations, batch sizes, and processed data mappings can also affect final digits. A completed new run does not itself establish exact equality to a historical table. Timings here are descriptive, not the isolated efficiency experiment reported in the paper.

## 4. Historical experiments: separate dependencies

The historical scripts supplied with this release preserve the experiment logic. Read their `--help` and prerequisites before running them. They are not all independent entry points from an empty directory.

| Experiment | Entry point | Prerequisites and scope |
| --- | --- | --- |
| P3alpha, RP3beta, ChebyCF extension | `scripts/run_cscwd_baseline_extension.py` (`prepare`, `run`, `summarize`) | Five processed datasets; configuration in `configs/cscwd_baseline_extension.json`; tests listed by its `SOURCES` constant must be present. Nine validation candidates per family; its default ChebyCF device settings may require a compatible GPU. |
| Fixed original-model interventions and M sensitivity | `scripts/run_original_design_study.py` (`prepare`, `run`, `summarize`) | Training-derived splits at the configured `split_root`, plus prior exclusion partitions and their manifest under `exclude_prior_partitions`. No original benchmark targets are used by this study. |
| Coefficient calibration | `scripts/run_cscwd_calibration.py` (`prepare`, `run`, `summarize`) | Previous validation-user exclusion IDs, freshly prepared calibration splits, and pinned official Mem-GF sources acquired separately. It evaluates a distinct protocol and must not replace the original benchmark table. |
| Norm-matched support report | `scripts/report_submission_support_controls.py` | Completed original-design study, per-user arrays, independent audit and frozen source snapshots. This is a report of existing scores, not a model-training entry point. |
| Isolated efficiency | `scripts/benchmark_submission_efficiency.py` (`prepare`, `run`, `summarize`) | A prepared training-derived split supplied by `--split`; compiled production kernel; fresh output directory. The paper uses Amazon-Book, M=64/256/512, three serial fresh-process fits, 1,024 query users, batch 16 and one thread. |
| Figure 2 | `scripts/draw_cscwd_submission_sensitivity.py` | Completed original-design per-user results, historical sensitivity means and audit. The historical drawing script requires Times New Roman; Poppler enables its optional raster preview. It is not a standalone model evaluation. |
| Mem-GF reference tracks | `scripts/verify_memgf_reference.py` | Separately obtained pinned official source revision. Pinned recurrence and direct polynomial are distinct tracks; neither is silently substituted for the other. |
| GF-CF and SVD-AE | `scripts/verify_svd_baseline_defaults.py` | The same external reference sources, PyTorch, and processed data. Official ranks can require substantial memory. |
| BernoulliNB / MultinomialNB | `scripts/run_naive_bayes_2026.py` | Official parameter-source CSV files and source manifest acquired separately, plus a training-only validation split for ML20M. The two variants are from one work. |

For examples of immutable experiment outputs, use a new path rather than overwriting a recorded directory:

```sh
python scripts/run_cscwd_baseline_extension.py prepare --output runs/baseline_extension_01
python scripts/run_cscwd_baseline_extension.py run --dataset lastfm --output runs/baseline_extension_01
# Run the other four datasets before calling summarize.
python scripts/run_cscwd_baseline_extension.py summarize --output runs/baseline_extension_01
```

The original-design and calibration protocols deliberately excluded earlier evaluated users. Simply omitting those IDs changes the study. Historical manifests may contain absolute source paths and machine-specific binary hashes; copying a frozen manifest to another machine is not a portable preparation step. Regenerate prepared splits/manifests on the new machine using the same documented seeds, identities and source data, and distinguish a newly prepared run from the historical record. Preparing prior exclusion partitions does not require rerunning the abandoned model search.

`scripts/run_paper_experiments_v2.py` is a training-only diagnostic runner, **not** the original-test main-table runner. Its broader experiment plan was not a completed all-dataset campaign. `report_*.py` scripts aggregate checked results; they do not run missing experiments. The manuscript source-package builder is likewise not an experiment runner. No data, downloaded official code, old caches, or full experiment evidence should be inferred to be present merely because a related script is included. See `THIRD_PARTY.md` and the root README for the actual included scope and external-source instructions.
