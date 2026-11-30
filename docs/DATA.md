# Data and native-kernel setup

This release contains code and compact reference results, not the datasets or
precompiled native libraries. Obtain data under its original distribution terms.
Do not substitute a newly created split for the paper's supplied matrices while
claiming exact reproduction of its scores.

## Build the numerical kernels

Run from the repository root after installing the Python requirements:

```bash
python scripts/build_native.py
```

- **Windows x64:** install Visual Studio Build Tools with the MSVC C++ tools and
  Windows SDK. The script locates `vcvars64.bat` using `vswhere`, invokes the
  included PowerShell adapter, and builds `models/libfast_kernels.dll`.
- **Linux:** install GCC and its OpenMP runtime (for example, the distribution's
  `build-essential` package). The command uses `-O3 -std=c99 -fopenmp -shared
  -fPIC`, links `libm`, and builds `models/libfast_kernels.so`. Override the
  compiler executable with `--cc`. The Linux command is supplied for portability;
  it has not been executed in the Windows release-validation environment.
- **macOS:** not a validated build target. The build helper stops with an explicit
  explanation. Use Linux, WSL, or Windows for the supplied workflow.

The C source is unchanged. The model loads its native library at import time, so
build it **before** importing `models.proposed_model` or running model tests.
`CM_GEGENCF_KERNEL_LIBRARY` can point the model binding to an alternative local
build; some historical reference scripts still use the default library path.
Do not commit the generated `.dll`, `.so`, object files, or build directory.

## Obtain the existing splits

- **Gowalla, Yelp2018, Amazon-Book:** the prior source audit matched all six local
  edge sets to the public
  [LightGCN-PyTorch data directory](https://github.com/gusye1234/LightGCN-PyTorch/tree/master/data).
  Download the existing per-dataset `train.txt` and `test.txt` files. Each line is
  an integer user identifier followed by its item identifiers. Keep the original
  identifiers. A current upstream `master` download is not automatically the
  same snapshot as the paper; use the recorded provenance/fingerprints when
  exact identity is required.
- **LastFM:** the historical converter expects `lastfm/data1.txt` and
  `lastfm/test1.txt`, each a tab-separated `user, item, weight` triple without a
  header. It maps the union of train/test user and item IDs to sorted compact
  IDs and treats observations as binary. The public
  [HetRec 2011 release](https://grouplens.org/datasets/hetrec-2011/) is the dataset
  origin, not a verified recipe for these exact two split files. This repository
  does not establish an exact raw-to-paper LastFM split-generation recipe.
- **MovieLens-20M:** the public
  [GroupLens release](https://grouplens.org/datasets/movielens/20m/) supplies raw
  ratings. **The exact code that originally generated the supplied paper split
  from those ratings is not present.** The converter accepts an already prepared
  disjoint-user split in the layout below. It cannot convert `ratings.csv` alone
  into the reported benchmark. This is the paper's disjoint-user fold-in task,
  not a claim to reproduce the Mem-GF paper's interaction split.

The expected raw layout is:

```text
raw/
  gowalla/train.txt              gowalla/test.txt
  yelp2018/train.txt             yelp2018/test.txt
  amazon-book/train.txt          amazon-book/test.txt
  lastfm/data1.txt               lastfm/test1.txt
  processed_data/ML20M/
    train.csv
    validation_tr.csv            validation_te.csv
    test_tr.csv                  test_te.csv
    unique_sid.txt
```

MovieLens CSV files need integer `uid,sid` columns. `sid` is already a compact
item index into `unique_sid.txt`; the latter lists one distinct original item ID
per line. Train, validation and test populations must have disjoint original
`uid` values. Every target user must also appear in its observed-history CSV.

## Convert and validate

Any complete subset of the datasets is supported. Partial input groups and an
empty/unrecognized raw directory cause an error. The tool does not download data.

```bash
python scripts/prepare_data.py --raw-dir /path/to/raw --npz-dir data/npz
python scripts/check_data.py --npz-dir data/npz
```

Use a fresh output directory: conversion refuses to overwrite existing matrices
or its manifest. It checks the MovieLens original user populations, stages the
conversion through `data/preprocess.py`, validates all generated matrices, then
writes a `prepared_data_manifest.json` with input fingerprints and output checks.

The runners consume:

```text
data/npz/{lastfm,gowalla,yelp2018,amazon-book}_train.npz
data/npz/{lastfm,gowalla,yelp2018,amazon-book}_test.npz
data/npz/ml20m_fit_train.npz
data/npz/ml20m_eval_in.npz
data/npz/ml20m_eval_gt.npz
```

`ml20m_val_in.npz` and `ml20m_val_gt.npz` are also produced from the supplied raw
validation CSVs. They are optional when checking a pre-existing main-benchmark
NPZ directory, but a partial validation pair is rejected.

`check_data.py` checks sorted canonical float32 CSR storage, binary finite values,
item dimensions, history/target row agreement and history/target edge disjointness.
For shared-user tasks the fitting matrix is also the observed-history matrix.
For MovieLens, compact NPZ row indices cannot prove original user-population
disjointness; that is checked during raw conversion and recorded in its manifest.
No check of compact NPZs alone establishes that provenance.

An optional exact-byte comparison accepts a flat `filename -> sha256` mapping,
`filename -> {"sha256": ...}`, or the historical nested `verified_files` format:

```bash
python scripts/check_data.py --npz-dir data/npz --datasets gowalla \
  --sha256-manifest configs/expected_data_sha256.json
```

Hash mismatch is an error. NPZ byte equality is stricter than edge-set equality;
serialization/library differences can change compressed-file bytes. The checker
also reports a compression-independent hash of shape, CSR row pointers and item
indices. A structurally valid alternative split is not the original experiment.

## Small offline checks

The model and protocol tests build synthetic matrices; no download is needed:

```bash
python -B -m unittest discover -s tests -p test_model.py -v
python -B -m unittest discover -s tests -p test_paper_protocol.py -v
```

Build the native library first. Full experiment runs additionally require the
appropriate prepared data and declared baseline dependencies. The historical
`test_data.py` requires the actual LastFM matrices; it is not a no-data smoke test.
An optional LastFM test inside `test_model.py` skips when that training fixture is
absent. Runtime and exact floating-point values can depend on platform and BLAS.
