# Historical experiment workflows

These commands reproduce the recorded experiment **procedures** using separately prepared inputs. Run them from the repository root, after building the native kernel and installing `requirements-research.txt`. The source data must match the supplied benchmark identity; see `DATA.md` for the unresolved raw-to-split provenance of LastFM and MovieLens-20M. Cross-platform floating-point behavior and historical tie rules are not promised to be bitwise identical.

Use a fresh checkout or new output locations. The dated preparation directories below are dependencies encoded in the original configurations; they are newly generated locally, not evidence copied from the authors' machine. They are all ignored by Git.

## Original complete model

```bash
python reproduce.py model --dataset lastfm --data-dir data/npz --output runs/cm_lastfm
```

Repeat with `gowalla`, `yelp2018`, `amazon-book`, or `ml20m`. This is the recommended portable model entry. It evaluates the original configuration and reports its actual ranking convention. It does not generate all baseline rows of Table II.

## Preparing the diagnostic populations

The original intervention study excludes an earlier partition. Only preparation is needed; the abandoned model search does not need to run.

```bash
python scripts/run_paper_experiments_v2.py prepare --datasets amazon-book gowalla --validation-users 10000 --split-seed 20261125 --output-dir results/paper_v2_20261124
python scripts/run_paper_experiments_v2.py prepare --datasets lastfm --validation-users 256 --split-seed 20261125 --pilot --output-dir results/paper_v2_pilot_20261124
python scripts/run_structural_redesign.py prepare --output results/redesign_20261124
```

The last command creates the exclusion partitions required by `configs/original_design_study.json`. It does not select an alternative proposed model. Preserve the produced IDs, manifests and source data; never replace missing exclusion IDs with an empty set.

## Fixed-configuration interventions and support sensitivity

```bash
python scripts/run_original_design_study.py prepare --output results/original_design_20261124
python scripts/run_original_design_study.py run --dataset amazon-book --output results/original_design_20261124
python scripts/run_original_design_study.py run --dataset gowalla --output results/original_design_20261124
python scripts/run_original_design_study.py summarize --output results/original_design_20261124
```

This evaluates 17 variants per dataset on its diagnostic users, including cardinality/norm-matched controls and M sensitivity. It is separate from the original benchmark test. The full support control has different cardinality and is not a matched-support test.

## Nine-candidate baseline extension

```bash
python scripts/run_cscwd_baseline_extension.py prepare --output runs/baseline_extension
python scripts/run_cscwd_baseline_extension.py run --dataset lastfm --output runs/baseline_extension
python scripts/run_cscwd_baseline_extension.py run --dataset gowalla --output runs/baseline_extension
python scripts/run_cscwd_baseline_extension.py run --dataset yelp2018 --output runs/baseline_extension
python scripts/run_cscwd_baseline_extension.py run --dataset amazon-book --output runs/baseline_extension
python scripts/run_cscwd_baseline_extension.py run --dataset ml20m --output runs/baseline_extension
python scripts/run_cscwd_baseline_extension.py summarize --output runs/baseline_extension
```

This runs P3alpha, RP3beta and ChebyCF with nine candidates per family. The supplied configuration explicitly selects `cheby_device: cuda`; it requires compatible PyTorch/CUDA and sufficient memory. Choosing CPU in a separate configuration is a changed backend and must be recorded. It does not equalize the tuning budget of older baseline rows.

## Calibration study

After preparing both diagnostic populations above, obtain the optional pinned Mem-GF sources as documented in `THIRD_PARTY.md`:

```bash
python scripts/fetch_reference_sources.py memgf --fetch
python scripts/run_cscwd_calibration.py prepare --output runs/calibration
python scripts/run_cscwd_calibration.py run --dataset amazon-book --output runs/calibration
python scripts/run_cscwd_calibration.py run --dataset gowalla --output runs/calibration
python scripts/run_cscwd_calibration.py run --dataset lastfm --output runs/calibration
python scripts/run_cscwd_calibration.py summarize --output runs/calibration
```

Calibration uses separate fitting, tuning and confirmation populations and does not replace the original model or main-table results.

## Isolated complete-model efficiency

After preparing `results/paper_v2_20261124`:

```bash
python scripts/benchmark_submission_efficiency.py prepare --dataset amazon-book --split results/paper_v2_20261124/splits/amazon-book_seed20261125 --budgets 64 256 512 --repeats 3 --eval-limit 1024 --batch-size 16 --threads 1 --mode refit_each_repeat --output runs/efficiency_amazon
python scripts/benchmark_submission_efficiency.py run --output runs/efficiency_amazon
python scripts/benchmark_submission_efficiency.py summarize --output runs/efficiency_amazon
```

The controller runs fresh worker processes serially. Times cover the documented fit-to-first-ranking scope; process peak memory includes runtime and data overhead. These are not GPU memory measurements or cross-method speedup results. Other workloads and OS caches can affect runtime.

## Older baseline tracks

`verify_memgf_reference.py` and `verify_svd_baseline_defaults.py` accept `--source-dir`, `--data-dir`, `--datasets`, `--device`, and `--output-dir`; inspect `--help`. Fetch the pinned Mem-GF files first. Keep pinned recurrence and direct-polynomial outputs separate. Set `--rank-modes official_default` for the paper GF-CF/SVD-AE rank track; `rank48` is a diagnostic.

For the two 2026 Naive Bayes variants, fetch `naive-bayes` sources first. Prepare an ML20M training-derived split if evaluating that dataset, then pass its directory explicitly through `--ml-validation-split`. The runner supports `--phase validation`, `--phase final`, and `--phase all`; it stores the selected parameters before final evaluation. Its 36 candidates include six parameters transferred from the pinned author's result identifiers.

The older native LGCN/Turbo comparison campaign had a separate archived aggregation pipeline. That obsolete pipeline is not exposed as a new main-table command in this release. Its previously measured rows remain in `reference_results/main_results.csv`; the native numerical reference kernels remain available. The release therefore does not promise end-to-end regeneration of every one of the 160 historical main-table cells with a single command.

## Reports and figures

The preserved report/plot helpers require completed per-user run artifacts and, in some cases, historical source/audit manifests at their declared paths. A report helper is not a substitute for running its experiment. `draw_cscwd_submission_sensitivity.py` uses historical audit/mean records and Times New Roman and should only be used with the corresponding full evidence layout. The compact aggregate CSVs in `reference_results/` are sufficient to inspect the published comparison values but do not reconstruct missing per-user observations.

Optional source-oracle tests skip when their separately fetched upstream files are absent; the LastFM integration test skips when the dataset is not supplied. A skipped test is not a reproduced full-dataset result.
