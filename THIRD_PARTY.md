# Third-party references and release boundaries

The root `LICENSE` is the project's existing MIT license for the CM-GegenCF
authors' own contributions. It does not relicense upstream implementations,
datasets, or downloaded materials. Method names and citations identify the
original work; a formula-equivalent implementation is not the complete official
training/evaluation program.

## Optional upstream implementations

No upstream implementation source is bundled in this release. The following
pins are used by optional reference checks or the official-recurrence baseline:

| Work | Upstream repository | Pinned commit | Local use |
|---|---|---|---|
| Mem-GF | [jindeok/Mem-GF](https://github.com/jindeok/Mem-GF) | `ef70fc4826543f84d6ca5ba2a8e8c5f0becd626e` | Official recurrence in `experiments/cscwd_baselines.py`; small numerical reference checks |
| ChebyCF | [chanwoo0806/ChebyCF](https://github.com/chanwoo0806/ChebyCF) | `6961667fa45132dfe396df8be45fa49021037a03` | Optional oracle tests for `models/chebycf_reference.py` |
| BernoulliNB / MultinomialNB (one 2026 paper) | [noah-daniels/naive_bayes_recsys](https://github.com/noah-daniels/naive_bayes_recsys) | `fc10bbc5c90b4db1a5a4744138a9d40a38b60f78` | Published parameter identifiers and optional source-equivalence check in `scripts/run_naive_bayes_2026.py` |

For Mem-GF and ChebyCF, as checked on 2026-11-30, neither the local snapshots nor
the publicly visible repository-root listings contained a license file. The local Mem-GF README
still says "Private repository for the Mem-GF Project", although its GitHub
page is public. This observation is not a complete audit of all upstream
history or a grant of redistribution permission. The pinned-commit tree pages
were not available through the browsing tool. Keep downloaded upstream sources
outside version control; review the upstream terms before reusing or
redistributing them. Any license/notice subsequently provided by the upstream
authors must accompany copies of their work.

The pinned Naive-Bayes `pyproject.toml` declares `license = "MIT"` and
`license-files = ["LICEN[CS]E*"]`. A full license text was not included in the
recorded local source manifest, so that declaration is the verified scope;
this release does not replace the upstream notice with its own license. Its
source files and published result CSVs are likewise obtained explicitly,
not bundled. The CSVs are used to reproduce six fixed parameter identifiers;
their published scores are not substituted for this project's benchmark
results. The two variants originate from the same paper,
[Theoretically Sound Item Similarity Measures for Recommender Systems](https://arxiv.org/abs/2610.34402).

The native C implementations, random-walk reference, and ChebyCF adapter in
this project are labelled implementations of the corresponding equations or
recurrences. Their original papers and implementation sources remain credited
in source docstrings and the manuscript. In particular, the ChebyCF adapter
preserves the pinned author's rounded interpolation conventions. These labels
must not be changed into claims that the upstream authors wrote or endorsed
this project's complete evaluation pipeline.

### Explicitly obtain optional reference files

From this repository's root, the standard-library helper can download the
specified source files at the fixed commits and verify their recorded SHA-256
digests:

```bash
python scripts/fetch_reference_sources.py memgf --fetch
python scripts/fetch_reference_sources.py chebycf --fetch
python scripts/fetch_reference_sources.py naive-bayes --fetch
python scripts/fetch_reference_sources.py all --check
```

`--fetch` is an explicit network action. The helper downloads but does not
import, execute, or install the upstream code. It refuses to overwrite a
mismatching existing file. `--check` is offline and writes nothing. Successful
checksum checks establish file identity, not a security or license review.

The expected ignored destinations preserve the experiment scripts' paths:

- `results/verification_20261123/sources/official_{models,utils,main}.py` and
  `official_README.md` for Mem-GF. A generated `memgf_commit.json` records the
  pin; it is not the historical full GitHub commit-API response.
- `results/redesign_20261124/sources/chebycf/` for ChebyCF, with the source
  manifest expected by the optional oracle tests.
- `results/extension_20261124/sources/naive_bayes/` for the Naive-Bayes paper,
  including `source_manifest.json`, the pinned reference source, and
  `results/{amazon_books,mind,ml25m}_final.csv`. The manifest records all 26
  source/CSV files and their SHA-256 digests. The downloader creates this
  manifest only after the files have passed their checksum checks.

The historical date in these paths is a compatibility convention. Fetching
sources does not recreate any historical experiment result or audit receipt.

## Datasets and generated outputs

Dataset access is separate from this code license. Obtain public benchmark
data from the sources documented in the data setup guide and follow their
respective terms. The LightGCN benchmark source audit used commit
`947ca2b3b1d2d3545b114145710cb06c4e57b3d2` of
[gusye1234/LightGCN-PyTorch](https://github.com/gusye1234/LightGCN-PyTorch).
Do not infer that its code license covers the original Yelp, Amazon, Gowalla,
LastFM, or MovieLens datasets.

The upload folder intentionally excludes raw/processed interaction matrices,
per-user ranks or metric arrays, downloaded reference sources, experiment
source snapshots, compiler outputs, local logs, and old paper archives.
Aggregate reference metrics and non-identifying configuration/provenance
records may be included with their evaluation protocol clearly identified.
Such summaries are recorded results, not evidence that a new run was executed.

Python libraries and compiler/runtime components retain their own licenses.
They are installed as dependencies and are not copied into this release.
