"""Render measured CSCWD tables and a tuning-only sensitivity figure."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results/cscwd_calibration_20261124'
LABELS={
 'chebycf':'ChebyCF', 'memgf':'Mem-GF (2026, pinned code)', 'first_order':'First-order reference',
 'original':'Original complete model', 'raw_topm':'Raw Top-$M$, calibrated',
 'raw_full':'Raw full support, calibrated', 'normalized_degree':'Normalized degree support',
 'normalized_random':'Normalized random support', 'normalized_full':'Normalized full support',
 'normalized_ordinary':'Normalized ordinary continuation', 'normalized_topm':'Normalized Top-$M$ (study candidate)',
 'no_local_selected':'Candidate with local weight zero',
 'no_spectral_selected':'Candidate with spectral weight zero',
 'original_damping_selected':'Candidate with original damping'}
ORDER=['first_order','chebycf','memgf','original','raw_topm','raw_full','normalized_degree',
       'normalized_random','normalized_full','normalized_ordinary','normalized_topm',
       'no_local_selected','no_spectral_selected','original_damping_selected']
DATASETS=['amazon-book','gowalla','lastfm']


def pvalue(p):
    if p>=.0001:return f'{p:.4f}'
    mantissa,exp=f'{p:.2e}'.split('e')
    return f'${mantissa}\\times10^{{{int(exp)}}}$'


def main():
    summary=json.loads((RESULTS/'summary.json').read_text(encoding='utf-8'))
    means={(r['dataset'],r['model']):r for r in summary['means']}
    if len(means)!=42:raise ValueError('Expected all 14 confirmation variants on three datasets')
    tables=ROOT/'paper/tables'
    tables.mkdir(exist_ok=True)
    lines=[r'% Generated from the frozen CSCWD confirmation summary.',
      r'\begin{table*}[t]\centering\small',
      r'\caption{Full-catalog confirmation results on new training-derived holdouts. R and N denote Recall@20 and NDCG@20. Each selected family uses nine tuning candidates; the original and first-order rows are fixed references. These are not the historical benchmark test scores.}',
      r'\label{tab:cscwd-calibration}',r'\setlength{\tabcolsep}{5pt}',
      r'\begin{tabular}{lrrrrrr}\toprule',
      r'& \multicolumn{2}{c}{Amazon-Book} & \multicolumn{2}{c}{Gowalla} & \multicolumn{2}{c}{LastFM} \\',
      r'Model & R & N & R & N & R & N \\\midrule']
    for key in ORDER:
        values=[f"{means[d,key][m]:.6f}" for d in DATASETS for m in ['R@20','N@20']]
        lines.append(LABELS[key]+' & '+' & '.join(values)+r' \\')
        if key in ['original','normalized_topm']:lines.append(r'\midrule')
    lines += [r'\bottomrule\end{tabular}',r'\par\smallskip',r'\begin{minipage}{\textwidth}\footnotesize',
      r'Tuning/confirmation users: 1,024/2,048 on Amazon-Book and Gowalla, 384/1,024 on LastFM. The seven calibrated families use unit damping and preserve the original fitted spectral and residual components; the original-damping intervention is reported separately. The final three rows are interventions on the selected normalized Top-$M$ coefficients, without additional tuning. Equal candidate counts do not imply equal compute or exhaustive tuning. Zero local weights make support policies inactive.',
      r'\end{minipage}\end{table*}']
    (tables/'cscwd_calibration_results.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    lines=[r'% All twelve predeclared primary tests.',r'\begin{table}[t]\centering\footnotesize',
      r'\caption{Primary NDCG@20 differences: normalized Top-$M$ minus the selected comparator. Holm correction is across all 12 tests.}',
      r'\label{tab:cscwd-primary}',r'\setlength{\tabcolsep}{3pt}',
      r'\begin{tabular}{llrr}\toprule',r'Dataset & Comparator & $\Delta$N & Holm $p$ \\\midrule']
    names={'normalized_degree':'Norm. degree','normalized_random':'Norm. random',
           'normalized_full':'Norm. full','raw_topm':'Raw Top-$M$'}
    for r in summary['primary']:
        ds={'amazon-book':'Amazon','gowalla':'Gowalla','lastfm':'LastFM'}[r['dataset']]
        other=r['contrast'].split(' - ')[1]
        lines.append(f"{ds} & {names[other]} & {r['mean_delta']:+.6f} & {pvalue(r['holm_p'])}"+r' \\')
    lines += [r'\bottomrule\end{tabular}\end{table}']
    (tables/'cscwd_primary_tests.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    lines=[r'% Selected normalized TopM parameters and original local budget.',
      r'\begin{table}[t]\centering\small',
      r'\caption{Frozen normalized Top-$M$ selections. Zero local weight disables the path correction.}',
      r'\label{tab:cscwd-selection}',r'\begin{tabular}{lrrr}\toprule',
      r'Dataset & $M$ & $w_\ell$ & $w_g$ \\\midrule']
    manifest=json.loads((RESULTS/'manifest.json').read_text(encoding='utf-8'))
    for ds in DATASETS:
        row=summary['selections'][ds]['selection']['normalized_topm']
        m=manifest['datasets'][ds]['original_config']['m_keep']
        label={'amazon-book':'Amazon-Book','gowalla':'Gowalla','lastfm':'LastFM'}[ds]
        lines.append(f"{label} & {m} & {row['beta']:.3f} & {row['gamma']:.3f}"+r' \\')
    lines += [r'\bottomrule\end{tabular}\end{table}']
    (tables/'cscwd_selection.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(7,2.45),layout='constrained')
    policies={'normalized_topm':('Top-M','#126782','o'), 'normalized_degree':('Degree','#da8b00','s'),
       'normalized_random':('Random','#777777','^'),'normalized_full':('Full','#923b6c','D'),
       'normalized_ordinary':('Ordinary','#40916c','v')}
    for ax,ds in zip(axes,DATASETS):
        tune=json.loads((RESULTS/ds/'tune/result.json').read_text(encoding='utf-8'))
        for family,(label,color,marker) in policies.items():
            indices=[i for i,r in enumerate(tune['candidates']) if r['family']==family]
            betas=sorted({tune['candidates'][i]['beta'] for i in indices})
            values=[max(tune['means'][i][3] for i in indices if tune['candidates'][i]['beta']==b) for b in betas]
            ax.plot(betas,values,color=color,marker=marker,linewidth=1.1,markersize=3,label=label)
        ax.set_title({'amazon-book':'Amazon-Book','gowalla':'Gowalla','lastfm':'LastFM'}[ds])
        ax.set_xticks([0,.1,.3]);ax.set_xlabel('Normalized local weight')
        ax.set_ylabel('Tuning NDCG@20');ax.grid(axis='y',alpha=.2)
        ax.ticklabel_format(axis='y',style='plain',useOffset=False)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncols=5,frameon=False)
    dest=ROOT/'paper/figures'
    dest.mkdir(exist_ok=True)
    fig.savefig(dest/'cscwd_tuning_curves.pdf')
    fig.savefig(dest/'cscwd_tuning_curves.png',dpi=180)
    plt.close(fig)
    (tables/'cscwd_tuning_figure.tex').write_text(
      '\n'.join([r'\begin{figure*}[t]\centering',
       r'\includegraphics[width=\textwidth]{figures/cscwd_tuning_curves.pdf}',
       r'\caption{Tuning-only response to normalized local strength. Each point maximizes NDCG@20 over the three predeclared spectral weights at that local weight. Axes have dataset-specific ranges. These curves explain the frozen selections and are not confirmation results or evidence of cross-split stability.}',
       r'\label{fig:cscwd-tuning}\end{figure*}'])+'\n',encoding='utf-8')
    print('Rendered 42 confirmation rows, 12 primary tests, selections and tuning-only figure.')


if __name__=='__main__':main()
