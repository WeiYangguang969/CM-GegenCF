"""Replot the frozen M diagnostic using paired differences on a common scale.

No fitting, parameter selection, or new recommendation evaluation occurs here.
This is an exploratory presentation of the existing 2,048-user diagnostics.
The historical report, its figure, and all experiment artifacts stay untouched.
"""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FormatStrFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'results/original_design_20261124'
OUT = ROOT / 'results/cscwd_submission_figures_20261124'
FIG = ROOT / 'paper/figures/cscwd_submission_m_sensitivity'
DATASETS = ('amazon-book', 'gowalla')
VARIANTS = ('top64_frozen', 'top128_frozen', 'original', 'top512_frozen')
BUDGETS = (64, 128, 256, 512)
BOOTSTRAPS = 5000
SEED = 2026112402


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Provenance: bind the original independent audit, each per-user array, and
    # each displayed mean. Do not trust a newly copied, unbound CSV alone.
    global_audit = read(STUDY / 'independent_audit.json')
    assert global_audit['audit_status'].startswith('passed_all_saved')
    for rel, expected in global_audit['input_hashes'].items():
        assert digest(STUDY / rel) == expected, rel
    csv_path = ROOT / 'results/cscwd_paper_revision_20261124/m_sensitivity.csv'
    with csv_path.open(encoding='utf-8-sig', newline='') as stream:
        old = list(csv.DictReader(stream))
    assert len(old) == 8
    rows, source_hashes = [], {str(csv_path.relative_to(ROOT)): digest(csv_path)}
    source_hashes[str((STUDY / 'independent_audit.json').relative_to(ROOT))] = digest(STUDY / 'independent_audit.json')
    for ds_no, dataset in enumerate(DATASETS):
        folder = STUDY / dataset
        audit = read(folder / 'independent_audit.json')
        assert audit['audit_status'] == 'passed_saved_result_metric_and_identity_checks'
        for rel in ('per_user.npz', 'result.json'):
            target = folder / rel
            assert digest(target) == audit['provenance_and_integrity']['input_hashes'][rel]
            source_hashes[str(target.relative_to(ROOT))] = digest(target)
        result = read(folder / 'result.json')
        with np.load(folder / 'per_user.npz', allow_pickle=False) as stored:
            ids = stored['variant_ids'].astype(str).tolist()
            metric_index = result['metric_names'].index('N@20')
            vals = stored['metrics'][[ids.index(v) for v in VARIANTS], :, metric_index].astype(np.float64)
            user_ids = stored['user_ids']
            assert len(np.unique(user_ids)) == len(user_ids) == 2048
        delta = vals - vals[2:3]
        rng = np.random.default_rng(SEED + ds_no)
        sampled = np.empty((BOOTSTRAPS, len(VARIANTS)), dtype=np.float64)
        for start in range(0, BOOTSTRAPS, 100):
            stop = min(BOOTSTRAPS, start + 100)
            indices = rng.integers(0, vals.shape[1], size=(stop-start, vals.shape[1]))
            sampled[start:stop] = delta[:, indices].mean(axis=2).T
        low, high = np.quantile(sampled, [0.025, 0.975], axis=0)
        for i, (variant, budget) in enumerate(zip(VARIANTS, BUDGETS)):
            row = next(r for r in old if r['dataset'] == dataset and r['variant'] == variant)
            mean = float(vals[i].mean())
            assert abs(mean - float(row['N@20'])) < 1e-12
            rows.append({'dataset': dataset, 'M': budget, 'variant': variant,
                'users': 2048, 'absolute_ndcg20': mean, 'reference_ndcg20': float(vals[2].mean()),
                'paired_delta': float(delta[i].mean()), 'ci95_lower': float(low[i]), 'ci95_upper': float(high[i])})
    data_path = OUT / 'm_sensitivity_paired.csv'
    with data_path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    font_path = font_manager.findfont('Times New Roman', fallback_to_default=False)
    plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 9,
        'axes.titlesize': 9.5, 'axes.labelsize': 9, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
        'mathtext.fontset': 'stix', 'axes.unicode_minus': True})
    fig, axes = plt.subplots(1, 2, figsize=(6.95, 1.90), sharey=True)
    fig.subplots_adjust(left=.105, right=.99, bottom=.27, top=.77, wspace=.13)
    extent = max(max(abs(r['ci95_lower']), abs(r['ci95_upper'])) for r in rows)
    limit = float(np.ceil(extent * 1.10 / .002) * .002)
    for ax, dataset, label in zip(axes, DATASETS, ('(a) Amazon-Book', '(b) Gowalla')):
        data = [r for r in rows if r['dataset'] == dataset]
        y = np.array([r['paired_delta'] for r in data])
        error = np.array([[r['paired_delta']-r['ci95_lower'] for r in data],
                          [r['ci95_upper']-r['paired_delta'] for r in data]])
        ax.axhline(0, color='#6b747c', linewidth=.8, linestyle='--', zorder=1)
        ax.errorbar(BUDGETS, y, yerr=error, fmt='o-', color='#28618c', linewidth=1.1,
                    markersize=3.5, capsize=3, elinewidth=.9, zorder=2)
        ax.scatter([256], [0], marker='D', color='#aa5426', s=22, zorder=3)
        ax.set_xscale('log', base=2)
        ax.set_xticks(BUDGETS, [str(v) for v in BUDGETS])
        ax.set_ylim(-limit, limit)
        ax.set_yticks([-limit, -limit/2, 0, limit/2, limit])
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        ax.set_title(label, pad=5)
        ax.grid(axis='y', alpha=.18, linewidth=.6)
        ax.tick_params(length=3, width=.7)
    axes[0].set_ylabel(r'$\Delta$NDCG@20', labelpad=5)
    fig.supxlabel('Intermediate support budget M', y=.035, fontsize=9)
    fig.text(.55,.94,'Paired change from M = 256 (pointwise 95% CI)',ha='center',va='top',fontsize=9)
    for suffix in ('.pdf', '.png'):
        options = {'metadata': {'CreationDate': None, 'ModDate': None}} if suffix == '.pdf' else {'dpi': 240}
        fig.savefig(FIG.with_suffix(suffix), **options)
    plt.close(fig)
    if shutil.which('pdftoppm'):
        subprocess.run(['pdftoppm','-singlefile','-scale-to','1800','-png',str(FIG.with_suffix('.pdf')),
                        str(FIG.parent / (FIG.name + '_rendered'))],check=True,capture_output=True)
    record = {'status':'checked_frozen_means_and_generated_exploratory_paired_intervals',
        'scope':'Reanalysis of existing diagnostic users; not a new split, test, model selection, or seed-stability experiment',
        'bootstrap':{'replicates':BOOTSTRAPS,'seed':SEED,'unit':'user',
                     'interval':'pointwise paired percentile 95%; no multiplicity correction',
                     'pairing':'The same resampled users are used for all M values within each dataset'},
        'comparison_reference_M':256, 'same_ylim':[-limit,limit], 'rows':rows,
        'font':'Times New Roman', 'font_file':font_path, 'figure_inches':[6.95,1.90],
        'source_sha256':source_hashes,'script_sha256':digest(Path(__file__)),
        'outputs':{str(p.relative_to(ROOT)):digest(p) for p in [data_path,FIG.with_suffix('.pdf'),FIG.with_suffix('.png')]}}
    (OUT / 'sensitivity_manifest.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'figure':str(FIG.with_suffix('.pdf')),'rows':len(rows),'same_ylim':[-limit,limit],
        'baseline_means':{d:next(r['reference_ndcg20'] for r in rows if r['dataset']==d) for d in DATASETS}}))


if __name__ == '__main__':
    main()
