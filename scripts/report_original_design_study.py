"""Render the completed original-design study; never fit or select a model."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/original_design_20261124'
TABLES = ROOT / 'paper/tables'
LABELS = {
    'original': 'Original complete model, $M=256$',
    'degree_frozen': 'Degree support, frozen damping',
    'random_frozen': 'Random support, frozen damping',
    'degree_recompute': 'Degree support, recomputed damping',
    'random_recompute': 'Random support, recomputed damping',
    'degree_norm_matched': 'Degree support, matched local norm',
    'random_norm_matched': 'Random support, matched local norm',
    'full_frozen': 'Full support, frozen damping',
    'full_recompute': 'Full support, recomputed damping',
    'ordinary_frozen': 'Ordinary continuation, frozen damping',
    'ordinary_recompute': 'Ordinary continuation, recomputed damping',
    'no_local_frozen': 'Without local score, frozen damping',
    'no_spectral_frozen': 'Without spectral score, frozen damping',
    'no_corrections_frozen': 'Without either correction, frozen damping',
    'top64_frozen': 'Top-64 support, frozen damping',
    'top128_frozen': 'Top-128 support, frozen damping',
    'top512_frozen': 'Top-512 support, frozen damping',
}


def main():
    summary = json.loads((RESULTS / 'summary.json').read_text(encoding='utf-8'))
    means = {(r['dataset'], r['variant']): r for r in summary['means']}
    if len(means) != 34 or len(summary['primary']) != 4 or len(summary['secondary']) != 6:
        raise ValueError('Unexpected study population or hypothesis family')
    lines = [r'% Generated from results/original_design_20261124/summary.json.',
             r'\begin{table}[htbp]\centering\small',
             r'\caption{Original-design study: 2,048 previously unused validation users per dataset. All 17 fixed variants are shown; these are not benchmark test scores.}',
             r'\label{tab:original-design-results}',
             r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabular}{lrrrr}\toprule',
             r'& \multicolumn{2}{c}{Amazon-Book} & \multicolumn{2}{c}{Gowalla} \\',
             r'Variant & R@20 & N@20 & R@20 & N@20 \\\midrule']
    for key, label in LABELS.items():
        a, g = means['amazon-book', key], means['gowalla', key]
        lines.append(f"{label} & {a['R@20']:.6f} & {a['N@20']:.6f} & {g['R@20']:.6f} & {g['N@20']:.6f}" + r' \\')
    lines += [r'\bottomrule\end{tabular}', r'\par\smallskip',
              r'\begin{minipage}{\textwidth}\footnotesize',
              r'All variants retain the original fitted graph, spectral factors, residual branch, weights and training anchors. Frozen damping retains the original query value; recomputation changes that query value only. Degree and random supports select the same number of positive-cavity candidates as the original. Norm matching rescales their local score to the original per-user $\ell_2$ norm, with frozen damping. The $M$ sweep is descriptive; no variant is selected from this study.',
              r'\end{minipage}\end{table}']
    (TABLES / 'original_design_results.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    lines = [r'% Generated from the completed study.',
             r'\begin{table}[htbp]\centering\small',
             r'\caption{Prespecified NDCG@20 contrasts. Primary and secondary Holm families contain four and six tests, respectively. Positive values favor the original score.}',
             r'\label{tab:original-design-tests}',
             r'\begin{tabular}{llrr}\toprule',
             r'Dataset & Contrast & Mean difference & Holm $p$ \\\midrule']
    contrast_labels = {
        'original - degree_frozen': 'Original minus degree (primary)',
        'original - random_frozen': 'Original minus random (primary)',
        'local_increment': 'Direct local increment',
        'spectral_increment': 'Direct spectral increment',
        'ranking_interaction': 'Ranking-metric interaction',
    }
    for family in ['primary', 'secondary']:
        for row in summary[family]:
            ds = 'Amazon' if row['dataset'] == 'amazon-book' else 'Gowalla'
            p = row['holm_p']
            pstr = f'{p:.6f}' if p >= .0001 else r'$'+f'{p:.2e}'.replace('e-',r'\times10^{-')+r'}$'
            lines.append(f"{ds} & {contrast_labels[row['contrast']]} & {row['mean_delta']:+.6f} & {pstr}" + r' \\')
        if family == 'primary':
            lines.append(r'\midrule')
    lines += [r'\bottomrule\end{tabular}', r'\par\smallskip',
              r'\begin{minipage}{\textwidth}\footnotesize',
              r'All ten tests have no positive significant effect. Ranking interaction is $N_{11}-N_{10}-N_{01}+N_{00}$; frozen-damping score interaction is exactly zero by construction. Thus this metric contrast measures nonlinearity of ranking utility, not a new cross-term in the model.',
              r'\end{minipage}\end{table}']
    (TABLES / 'original_design_tests.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    lines = [r'% Generated from the completed study.',
             r'\begin{table}[htbp]\centering\small',
             r'\caption{Conditional Top-20 set preservation on 128 reserved users per dataset. Counts are sufficient-condition successes, not accuracy gains.}',
             r'\label{tab:original-certificates}',
             r'\begin{tabular}{llrrrr}\toprule',
             r'& & \multicolumn{2}{c}{Frozen damping} & \multicolumn{2}{c}{Recomputed damping} \\',
             r'Dataset & Bound & Set & Order & Set & Order \\\midrule']
    for ds in summary['certificate_summary']:
        name = 'Amazon' if ds['dataset'] == 'amazon-book' else 'Gowalla'
        for key, label in [('cheap_native', 'Cached threshold'), ('propagated_oracle', 'Two-pass oracle')]:
            f, r = ds['policies']['frozen_'+key], ds['policies']['recompute_'+key]
            lines.append(f"{name} & {label} & {f['set_certificate']} & {f['order_certificate']} & {r['set_certificate']} & {r['order_certificate']}" + r' \\')
        f, r = ds['policies']['frozen_cheap_native'], ds['policies']['recompute_cheap_native']
        lines.append(f"{name} & Actual agreement & {f['actual_same_set']} & {f['actual_same_order']} & {r['actual_same_set']} & {r['actual_same_order']}" + r' \\')
    lines += [r'\bottomrule\end{tabular}', r'\par\smallskip',
              r'\begin{minipage}{\textwidth}\footnotesize',
              r'Actual agreement compares truncated and full-support native scores. The two-pass diagnostic uses FP64 oracle cavity values and is not a measured cheap replacement. All numerical containment checks pass at the declared $10^{-5}$ tolerance; the maximum raw interval violation is $6.82\times10^{-8}$. No flagged set or order preservation is contradicted in this sample. The intervals do not include a rigorous floating-point error budget.',
              r'\end{minipage}\end{table}']
    (TABLES / 'original_design_certificates.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('Rendered 34 result rows, 10 prespecified tests, and 8 certificate policies.')


if __name__ == '__main__':
    main()
