# CM-GegenCF

Reproduction code for **Query-Conditioned Path Corrections for Graph Collaborative Filtering**.

Yangguang Wei, Xingyao Yang, Muyu Xiao, and Jiong Yu  
Xinjiang Key Laboratory of Intelligent Computing and Smart Applications, School of Software, Xinjiang University.

CM-GegenCF selects intermediate items using the current query's cavity scores, applies a local path correction, and combines it with spectral context. Candidate ranking covers the full item catalog after masking the observed history.

## Quick start

Python 3.10 or 3.11 and a native compiler are required. Run commands from this directory.

```bash
python -m pip install -r requirements.txt
python scripts/build_native.py
python reproduce.py smoke
```

The smoke run uses a small synthetic graph. It exercises fitting, scoring, history masking and ranking; its scores are **not paper results**. On Windows the native build requires Visual Studio C++ Build Tools; on Linux it requires GCC and OpenMP. See [data and environment setup](docs/DATA.md).

Once the benchmark matrices have been prepared:

```bash
python scripts/check_data.py --npz-dir data/npz --datasets lastfm
python reproduce.py model --dataset lastfm --data-dir data/npz --output results/my_lastfm
```

The model command uses the original dataset configuration, evaluates every eligible user over the full catalog and writes a new result directory. It does not silently reduce rank, prune the catalog or substitute historical scores. Read [reproduction details](docs/REPRODUCE.md) for the evaluation contract and historical tie-rule differences.

## What is included

| Location | Contents |
| --- | --- |
| `models/` | CM-GegenCF, native C kernels and reference formula implementations |
| `experiments/` | Controlled interventions, split construction and evaluation helpers |
| `configs/` | Original model settings, experiment protocols and input fingerprints |
| `scripts/` | Build/data tools, original experiment runners and audit/report helpers |
| `tests/` | Small graph, numerical, split and evaluation checks |
| `reference_results/` | Previously measured aggregate paper results, kept separate from new runs |
| `docs/` | Data requirements and commands for individual experiment stages |

## Reproducing the experiments

The portable `model` command evaluates CM-GegenCF. The historical runners additionally cover the graph baselines, support controls, calibration and isolated efficiency measurements. Their prerequisites and preparation order are documented in [historical experiment workflows](docs/EXPERIMENTS.md).

This release does **not** claim that one command regenerates every historical table cell. Some historical baseline checks require separately obtained, pinned upstream source files. The exact supplied LastFM and MovieLens-20M splits must also be provided; the project does not contain a verified raw-MovieLens-to-paper-split recipe. Dataset fingerprints and aggregate reference results make those boundaries explicit. A new run on another split is not the same measurement as the paper table.

Data, per-user predictions, machine-specific binaries, local logs, manuscript drafts and third-party source snapshots are excluded from the repository. Build artifacts and experiment outputs are ignored by Git. See [third-party provenance](THIRD_PARTY.md) before using the optional upstream checks.

## Validation

For the full set of bundled tests and optional baseline adapters:

```bash
python -m pip install -r requirements-research.txt
python scripts/build_native.py
python -m unittest discover -s tests -v
```

`requirements-tested.txt` records the environment used for release validation. It is a platform-specific reference rather than a universal lockfile. Full-dataset experiments and GPU speed are hardware dependent; timings from concurrent jobs must not be treated as isolated efficiency measurements.

See the [release validation record](docs/VALIDATION.md), including a complete-model LastFM run whose four metrics agree with the recorded reference within 1e-12.

## Reference results and citation

The main comparison contains 16 configurations on five datasets. Multiple configurations can originate from one paper. Results use different historical selection budgets, so this is not a common-budget comparison. The complete scores, including unfavorable outcomes, are provided in `reference_results/`; the files are recorded results, not outputs of the synthetic smoke test.

Use [CITATION.cff](CITATION.cff) to cite the software. The accompanying manuscript is not described here as accepted or published; add its public identifier when available.

## License

The project's own code is distributed under the existing [MIT license](LICENSE). Upstream implementations and public datasets retain their own terms; the project's MIT license does not relicense them. See [THIRD_PARTY.md](THIRD_PARTY.md).

## 中文使用说明

本目录可以作为独立 GitHub 仓库上传。先安装依赖、编译 C 内核，再执行 `python reproduce.py smoke`。真实实验需要另行准备 `data/npz/` 中的数据；请按文档核对具体划分和文件指纹。`reference_results/` 保存原论文聚合结果，新运行写入被 Git 忽略的 `results/`，两者不会混用。
