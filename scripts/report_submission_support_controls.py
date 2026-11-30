"""Expose previously evaluated norm-matched support controls; run no model.

This report preserves the original 16-comparison exploratory Holm family and
the original paired bootstrap intervals. It is not a new confirmation study.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/original_design_20261124'
DATASETS = ('amazon-book', 'gowalla')
VARIANTS = ('original', 'degree_norm_matched', 'random_norm_matched')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError('Source fingerprint changed: ' + str(path))


def csv_write(path, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Report output must be a new empty directory')
    audit = read(SOURCE / 'independent_audit.json')
    if audit['audit_status'] != 'passed_all_saved_top20_metrics_identity_provenance_and_declared_family_statistics':
        raise ValueError('Original independent audit has not passed')
    for rel, expected in audit['input_hashes'].items():
        checked(SOURCE / rel, expected)
    manifest, summary = read(SOURCE / 'manifest.json'), read(SOURCE / 'summary.json')
    if manifest['config']['exploratory']['holm_family_size'] != 16:
        raise ValueError('Original exploratory comparison family changed')
    for rel, expected in manifest['sources'].items():
        checked(ROOT / rel, expected)
        checked(SOURCE / 'sources' / rel, expected)
    source_files = [SOURCE / n for n in ('manifest.json','summary.json','independent_audit.json')]
    rows, contrasts, diagnostic_checks = [], [], {}
    for ds in DATASETS:
        directory = SOURCE / ds
        per_audit = read(directory / 'independent_audit.json')
        if per_audit['audit_status'] != 'passed_saved_result_metric_and_identity_checks':
            raise ValueError('Original dataset audit has not passed')
        for rel, expected in per_audit['provenance_and_integrity']['input_hashes'].items():
            checked(directory / rel, expected)
            source_files.append(directory / rel)
        source_files.append(directory / 'independent_audit.json')
        result, diag = read(directory / 'result.json'), read(directory / 'diagnostics.json')
        with np.load(directory / 'per_user.npz', allow_pickle=False) as raw:
            names, metrics, users = raw['variant_ids'].tolist(), raw['metrics'], raw['user_ids']
        if len(users) != 2048 or not np.array_equal(metrics.mean(axis=1), result['means']):
            raise ValueError('Stored means or population changed')
        original = diag['original']
        original_norm = np.asarray(original['local_norm'])
        comparisons = {r['contrast']: r for r in summary['exploratory'] if r['dataset'] == ds}
        audited_stats = {r['contrast']: r for r in audit['exploratory'] if r['dataset'] == ds}
        diagnostic_checks[ds] = {}
        for variant in VARIANTS:
            d = diag[variant]
            for key in ('support_counts','alpha','spectral_norm'):
                if not np.array_equal(d[key], original[key]):
                    raise ValueError('Matched-control invariant failed: ' + ds + '/' + variant + '/' + key)
            norm = np.asarray(d['local_norm'])
            relative_error = np.abs(norm-original_norm) / np.maximum(original_norm, 1e-30)
            if any(d['norm_match_failed']) or np.any(relative_error > 1e-6):
                raise ValueError('Norm matching failed: ' + ds + '/' + variant)
            means = metrics[names.index(variant)].mean(axis=0)
            counts, edges = np.asarray(d['support_counts']), np.asarray(d['support_edge_work'])
            rows.append({'dataset':ds,'variant':variant,'users':len(users),'R@20':float(means[2]),'N@20':float(means[3]),
                         'support_count_min':int(counts.min()),'support_count_max':int(counts.max()),
                         'support_edge_work_mean':float(edges.mean()),'support_edge_work_median':float(np.median(edges)),
                         'max_relative_B3_norm_error':float(relative_error.max()),'norm_matching_failures':int(sum(d['norm_match_failed'])),
                         'new_tuning_candidates':0,'frozen_original_multiplier':True,
                         'scope':'Existing diagnostic holdout; same middle-item count, not same path count'})
            diagnostic_checks[ds][variant] = {
                'support_counts_equal_to_original_per_user':True, 'alpha_equal_to_original_per_user':True,
                'spectral_norm_equal_to_original_per_user':True, 'norm_match_failed_users':0,
                'maximum_relative_B3_norm_error':float(relative_error.max()),
                'support_count_distribution':{str(int(c)):int(np.sum(counts==c)) for c in np.unique(counts)},
            }
            if variant == 'original':
                continue
            label = 'original - ' + variant
            stat, stat_audit = comparisons[label], audited_stats[label]
            delta = metrics[names.index('original'),:,3] - metrics[names.index(variant),:,3]
            if abs(float(delta.mean()) - stat['mean_delta']) > 1e-14:
                raise ValueError('Paired contrast differs from stored evidence')
            for key in ('mean_delta','paired_t_p','holm_p','ci95'):
                if not np.allclose(stat[key], stat_audit[key], rtol=1e-10, atol=1e-14):
                    raise ValueError('Statistics differ from independent audit: ' + key)
            contrasts.append({'dataset':ds,'contrast':label,'mean_delta':stat['mean_delta'],
                'ci95_low':stat['ci95'][0],'ci95_high':stat['ci95'][1], 'paired_t_p':stat['paired_t_p'],
                'holm_p_original_family16':stat['holm_p'],'bootstrap_samples':stat['n_boot'],
                'bootstrap_seed':stat['seed'], 'positive_significant':stat['positive_significant'],
                'scope':'Previously declared exploratory contrast; original family of 16 retained'})

    lookup = {(r['dataset'],r['variant']):r for r in rows}
    pvalues = {(r['dataset'],r['contrast'].split(' - ')[1]):r['holm_p_original_family16'] for r in contrasts}
    tex = [r'\begin{table}[t]\centering\footnotesize',
           r'\caption{Norm- and support-matched controls on the existing diagnostic holdout (2,048 users per dataset). $p_H$ retains the original 16-test exploratory family.}',
           r'\label{tab:cscwd-support-matched}\setlength{\tabcolsep}{3pt}',
           r'\begin{tabular}{lrrrr}\toprule',
           r'& \multicolumn{2}{c}{Amazon-Book} & \multicolumn{2}{c}{Gowalla} \\',
           r'Support & N@20 & $p_H$ & N@20 & $p_H$ \\\midrule']
    for name,label in zip(VARIANTS, ('Top-$M$','Degree (matched)','Random (matched)')):
        cells = [label]
        for ds in DATASETS:
            cells.append(f"{lookup[ds,name]['N@20']:.4f}")
            p = pvalues.get((ds,name))
            cells.append('--' if p is None else (f'{p:.5f}' if p < .001 else f'{p:.3f}'))
        tex.append(' & '.join(cells) + r' \\')
    tex += [r'\bottomrule\end{tabular}',r'\par\smallskip\begin{minipage}{\columnwidth}\footnotesize',
        r'Controls match each user\textquotesingle s support size and $\|B_3\|_2$, retaining original damping, spectral and residual terms; no coefficients are retuned. Paired 95\% CIs for Top-$M$ minus control: Amazon degree $[-.0004,.0043]$, random $[.0023,.0068]$; Gowalla degree $[.0001,.0014]$, random $[-.0003,.0012]$. Support size does not fix path or edge count.',
        r'\end{minipage}\end{table}']
    output.mkdir(parents=True, exist_ok=True)
    csv_write(output / 'matched_support_results.csv', rows)
    csv_write(output / 'paired_contrasts.csv', contrasts)
    (output / 'support_controls_table.tex').write_text('\n'.join(tex)+'\n', encoding='utf-8')
    record = {'created_utc':datetime.now(timezone.utc).isoformat(),
        'status':'passed_derived_report_from_existing_audited_per_user_results',
        'new_model_scores_computed':False, 'new_confirmation_study':False,
        'original_exploratory_holm_family_size':16,'reported_subset_contrasts':4,
        'users_per_dataset':2048,'datasets':list(DATASETS),'variants':list(VARIANTS),
        'diagnostic_checks':diagnostic_checks,
        'limitations':['Same per-user middle-item count and B3 norm, not same path or edge-work count.',
                      'Degree is a fixed degree priority within each query\'s positive-cavity pool, not a global identical support.',
                      'Random support uses one frozen user-keyed random seed; no multi-seed stability claim.',
                      'Zero new tuning budget; no independent full-model counterfactual refit.',
                      'Only Amazon versus norm-matched random is positive after the original Holm correction.',
                      'Gowalla degree pointwise bootstrap CI excludes zero but Holm16 does not; no adjusted significance claim.',
                      'Full support is excluded because cardinality cannot match; its original unnormalized contrast cannot establish direction superiority.'],
        'source_sha256':{str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in sorted(set(source_files))},
        'reporter_sha256':digest(Path(__file__)),
        'outputs':{name:digest(output/name) for name in ('matched_support_results.csv','paired_contrasts.csv','support_controls_table.tex')}}
    (output / 'report_manifest.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'output':str(output),'rows':len(rows),'contrasts':len(contrasts),
                      'manifest_sha256':digest(output/'report_manifest.json')},ensure_ascii=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/submission_support_controls_20261124')
    main(parser.parse_args().output)
