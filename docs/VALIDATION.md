# Release validation — 2026-11-30

Validation used Windows x64, Python 3.10.20, MSVC, NumPy 1.26.4 and SciPy 1.12.0. See `requirements-tested.txt` for the installed package versions. These checks validate the packaged entry points; the complete five-dataset baseline campaign was not rerun for packaging.

## Checks completed

- Native C/OpenMP library: compiled from the included source and loaded in a separate Python process.
- Synthetic integration run: fitting, full-catalog scoring, observed-item masking, Top-20 ranking and finite metrics passed. Saved artifact hashes and dimensions were checked; an existing output directory was rejected.
- Bundled unit suite: `Ran 110 tests`, `OK (skipped=2)`. The two skip entries are the absent LastFM batch-consistency fixture and the optional upstream ChebyCF oracle class. Skips are not successful oracle comparisons. Invalid sparse-index fixtures are rejected before native kernel calls.
- Python sources: all 57 files parsed. All 20 argument-parser entry points accepted `--help`; local Markdown links resolved.
- Data preparation: synthetic conversion, malformed-input, overlap, overwrite and fingerprint checks passed. Public datasets are not bundled.
- Third-party source pins: all 39 recorded upstream file hashes were checked against the existing local snapshots. Network retrieval was not exercised, and the snapshots were not included in the release.
- Reference results: all seven aggregate CSVs are byte-identical to their archived outputs.

## Complete-model LastFM check

The standalone model entry point was also run on the existing supplied LastFM matrices, with the original YAML parameters and one requested thread. It scored all 1,880 user rows against 4,489 items; 1,858 rows with nonempty targets contributed to the means.

| Metric | New release run | Recorded reference |
| --- | ---: | ---: |
| Recall@10 | 0.19335000640325756 | 0.1933500064032578 |
| NDCG@10 | 0.18198139297775828 | 0.1819813929777578 |
| Recall@20 | 0.27911715044701124 | 0.2791171504470118 |
| NDCG@20 | 0.21855281821564004 | 0.2185528182156398 |

All four aggregate metrics agree within 1e-12. This verifies numerical reproduction on those inputs; it is not an independent-dataset generalization result. Input file SHA256 values match `configs/expected_data_sha256.json`.

Linux/GCC instructions are provided but were not executed during this Windows release check. macOS is not a validated build target. Optional full-data and upstream-source tests require their documented inputs.

## Manuscript evidence supplement

The later manuscript review added five aggregate CSVs (progressive construction, direct score-term removals, and calibration results/primary/secondary comparisons) and three frozen calibration-selection JSON files. Each was copied byte-for-byte from its archived result. No model code or measured values changed, and no new experiment is claimed. The population and protocol distinctions are documented in `reference_results/README.md`.
