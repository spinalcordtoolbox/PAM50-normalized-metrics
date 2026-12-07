#!/usr/bin/env python3
"""
Compare per-slice DTI metrics (FA, MD, RD, AD) between females and males for individual ROIs of the DTI normative
database (spine-generic multi-subject, PAM50 space), within C2-C5.

Context: https://github.com/spinalcordtoolbox/PAM50-normalized-metrics/issues/79

Input:
    - per-subject DTI CSVs interpolated to PAM50 space (spinal_cord_dwi/spine-generic_multi-subject/
      sub-<id>_dwi_<metric>_interpolated_to_PAM50.csv); each PAM50 slice belongs to exactly one vertebral level,
      so C2-C5 corresponds to the same set of PAM50 slices in every subject
    - participants.tsv with sex, age and institution (site)
    - optional (--csa-dir): per-subject spinal cord CSA per PAM50 slice from T2w (spinal_cord/
      spine-generic_multi-subject/sub-<id>_T2w_PAM50.csv, column MEAN(area)), using the same PAM50 slice indices

Analysis, for each metric x ROI x PAM50 slice within the selected vertebral levels:
    - descriptives per sex (n, mean, SD), M - F difference (absolute and % of F mean) and Cohen's d
    - Mann-Whitney U test (unadjusted)
    - OLS: value ~ sex + age + C(site) -> sex effect (M - F) adjusted for age and site, with 95% CI and p-value.
      Site is included because subjects were scanned at 43 sites (~5 subjects each) with different sex ratios;
      site is modelled as a fixed effect (fast enough to fit for every slice)
    - with --csa-dir: OLS value ~ sex + age + C(site) + CSA, with the CSA of the same PAM50 slice, to test whether
      the sex effect remains after accounting for cord size (females have smaller cords on average, so DTI metrics may
      be more affected by partial volume)
    - Benjamini-Hochberg FDR correction within each metric x ROI (across slices), separately for each test

Outputs (in --output-dir):
    - dti_sex_perslice_stats.csv: one row per metric x ROI x slice
    - dti_sex_perslice_summary.csv: per metric x ROI, mean Cohen's d and number/% of FDR-significant slices
    - dti_sex_perslice_<metric>.png: per ROI, (top) mean +- SD per slice for F and M and (bottom) adjusted
      sex effect (M - F, % of F mean) with 95% CI; FDR-significant slices are shaded. With --csa-dir, the
      CSA-adjusted sex effect is overlaid and its FDR-significant slices are marked with dots
    - dti_sex_perslice_<metric>_no_effect_panel.png (with --no-effect-panel-figures): top row only; with --csa-dir,
      the shaded slices are those with a significant sex effect adjusted for age, site and CSA
    - dti_sex_subjects.csv: included subjects (sex, age, site and, with --csa-dir, mean CSA)
    - via write_dti_sex_report.py (called automatically): dti_sex_results.md (Methods, Results and detailed results,
      also printed to the terminal) and dti_sex_perslice_{stats,summary}_columns.md (description of the CSV columns)

Usage:
    conda activate stats
    python code/compare_dti_sex.py \\
        --dti-dir spinal_cord_dwi/spine-generic_multi-subject \\
        --participants spinal_cord/spine-generic_multi-subject/participants.tsv \\
        --output-dir stats_dti_sex \\
        --csa-dir spinal_cord/spine-generic_multi-subject  # optional: also adjust for cord CSA
"""

import argparse
import glob
import os
import re

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

METRICS = ['FA', 'MD', 'RD', 'AD']
METRIC_UNITS = {'FA': '', 'MD': ' [×10⁻³ mm²/s]', 'RD': ' [×10⁻³ mm²/s]', 'AD': ' [×10⁻³ mm²/s]'}
# Figure-only scaling (CSVs keep the original mm²/s values)
METRIC_PLOT_SCALE = {'FA': 1, 'MD': 1000, 'RD': 1000, 'AD': 1000}
LABELS = ['white matter', 'gray matter', 'dorsal columns', 'lateral funiculi', 'ventral funiculi', '4,5', '12,13']
# Readable ROI names (without atlas label IDs) used in figure titles and the Results text
TEXT_NAMES = {'4,5': 'lateral corticospinal tracts', '12,13': 'spinal lemniscus'}
SEX_COLORS = {'F': '#d62728', 'M': '#1f77b4'}
EFFECT_COLOR = '#2ca02c'
# Figure font sizes
FONT_SIZES = {'tick': 10, 'axis_label': 12, 'panel_title': 12, 'level': 10, 'legend': 9, 'legend_small': 8,
              'suptitle': 13}
CSA_EFFECT_COLOR = '#9467bd'
SLICE_COL = 'Slice (I->S)'
VALUE_COL = 'WA()'
FNAME_RE = re.compile(r'(sub-[^_]+)_dwi_([A-Z]+)_interpolated_to_PAM50\.csv$')
SEX_TERM = 'C(sex, Treatment("F"))[T.M]'
FORMULA_ADJ = 'value ~ C(sex, Treatment("F")) + age + C(site)'
FORMULA_CSA_ADJ = FORMULA_ADJ + ' + csa'


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dti-dir', default='spinal_cord_dwi/spine-generic_multi-subject',
                        help='Directory with sub-<id>_dwi_<metric>_interpolated_to_PAM50.csv files. '
                             'Default: %(default)s')
    parser.add_argument('--participants', default='spinal_cord/spine-generic_multi-subject/participants.tsv',
                        help='participants.tsv with participant_id, sex, age and institution columns. '
                             'Default: %(default)s')
    parser.add_argument('--output-dir', default='stats_dti_sex',
                        help='Output directory for CSVs and figures. Default: %(default)s')
    parser.add_argument('--levels', nargs='+', type=int, default=[2, 3, 4, 5],
                        help='Vertebral levels to include. Default: %(default)s (C2-C5)')
    parser.add_argument('--csa-dir', default=None,
                        help='Optional directory with sub-<id>_T2w_PAM50.csv files (per-slice cord CSA in PAM50 space, '
                             'e.g. spinal_cord/spine-generic_multi-subject). If given, the sex effect is also tested '
                             'with an additional adjustment for the CSA of the same PAM50 slice.')
    parser.add_argument('--figure-title', action='store_true',
                        help='Add a title (metric and what the shading, lines and dots show) to the figures. By '
                             'default, figures have no title; the legends explain the shading, lines and dots.')
    parser.add_argument('--no-effect-panel-figures', action='store_true',
                        help='Also save the figures without the bottom (sex effect) panel, i.e. only mean ± SD per '
                             'sex with significant slices shaded, as dti_sex_perslice_<metric>_no_effect_panel.png. '
                             'With --csa-dir, the shading shows the sex effect adjusted for age, site and CSA.')
    parser.add_argument('--min-subjects', type=int, default=20,
                        help='Minimum number of subjects per sex required to test a slice. Default: %(default)s')
    return parser


def load_dti(dti_dir, levels):
    """Load per-subject DTI CSVs (selected vertebral levels only) into one long DataFrame."""
    frames = []
    for fname in sorted(glob.glob(os.path.join(dti_dir, 'sub-*_dwi_*_interpolated_to_PAM50.csv'))):
        match = FNAME_RE.search(os.path.basename(fname))
        if match is None or match.group(2) not in METRICS:
            continue
        df = pd.read_csv(fname, usecols=[SLICE_COL, 'VertLevel', 'Label', VALUE_COL])
        df = df[df['VertLevel'].isin(levels)]
        df['participant_id'], df['metric'] = match.group(1), match.group(2)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f'No DTI CSVs found in {dti_dir}')
    df = pd.concat(frames, ignore_index=True).rename(columns={SLICE_COL: 'slice', VALUE_COL: 'value'})
    return df.dropna(subset=['value'])


def load_csa(csa_dir, levels):
    """Load per-subject cord CSA per PAM50 slice (selected vertebral levels only)."""
    frames = []
    for fname in sorted(glob.glob(os.path.join(csa_dir, 'sub-*_T2w_PAM50.csv'))):
        df = pd.read_csv(fname, usecols=[SLICE_COL, 'VertLevel', 'MEAN(area)'])
        df = df[df['VertLevel'].isin(levels)]
        df['participant_id'] = os.path.basename(fname).split('_')[0]
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f'No sub-*_T2w_PAM50.csv files found in {csa_dir}')
    df = pd.concat(frames, ignore_index=True).rename(columns={SLICE_COL: 'slice', 'MEAN(area)': 'csa'})
    return df[['participant_id', 'slice', 'csa']].dropna(subset=['csa'])


def load_participants(fname):
    df = pd.read_csv(fname, sep='\t')
    df = df[['participant_id', 'sex', 'age', 'institution']].rename(columns={'institution': 'site'})
    return df[df['sex'].isin(['M', 'F'])].dropna(subset=['age'])


def cohens_d(x_m, x_f):
    """Cohen's d (M - F) with pooled SD."""
    n_m, n_f = len(x_m), len(x_f)
    pooled = np.sqrt(((n_m - 1) * np.var(x_m, ddof=1) + (n_f - 1) * np.var(x_f, ddof=1)) / (n_m + n_f - 2))
    return (np.mean(x_m) - np.mean(x_f)) / pooled


def fit_adjusted(sub, formula=FORMULA_ADJ, prefix='adj'):
    """OLS with the given formula; returns the M - F sex effect with 95% CI and p-value (and the CSA slope if
    CSA is in the model)."""
    result = smf.ols(formula, data=sub).fit()
    ci_low, ci_high = result.conf_int().loc[SEX_TERM]
    out = {f'{prefix}_sex_effect': result.params[SEX_TERM], f'{prefix}_ci_low': ci_low, f'{prefix}_ci_high': ci_high,
           f'{prefix}_p': result.pvalues[SEX_TERM]}
    if 'csa' in result.params:
        out.update({f'{prefix}_csa_slope': result.params['csa'], f'{prefix}_csa_p': result.pvalues['csa']})
    return out


def compute_perslice_stats(df, min_subjects):
    use_csa = 'csa' in df.columns
    rows = []
    for (metric, label, sl), sub in df.groupby(['metric', 'Label', 'slice'], sort=False):
        x_f = sub.loc[sub['sex'] == 'F', 'value'].to_numpy()
        x_m = sub.loc[sub['sex'] == 'M', 'value'].to_numpy()
        if min(len(x_f), len(x_m)) < min_subjects:
            continue
        mean_f = x_f.mean()
        row = {'metric': metric, 'label': label, 'slice': int(sl), 'level': int(sub['VertLevel'].iloc[0]),
               'n_F': len(x_f), 'n_M': len(x_m),
               'mean_F': mean_f, 'sd_F': x_f.std(ddof=1), 'mean_M': x_m.mean(), 'sd_M': x_m.std(ddof=1),
               'diff_M_minus_F': x_m.mean() - mean_f,
               'diff_percent': 100 * (x_m.mean() - mean_f) / mean_f,
               'cohens_d': cohens_d(x_m, x_f),
               'mannwhitney_p': stats.mannwhitneyu(x_m, x_f, alternative='two-sided').pvalue}
        row.update(fit_adjusted(sub))
        prefixes = ['adj']
        if use_csa:
            sub_csa = sub.dropna(subset=['csa'])
            row['n_csa'] = len(sub_csa)
            row.update(fit_adjusted(sub_csa, FORMULA_CSA_ADJ, prefix='csa_adj'))
            prefixes.append('csa_adj')
        for prefix in prefixes:
            for key in ['sex_effect', 'ci_low', 'ci_high']:
                row[f'{prefix}_{key}_percent'] = 100 * row[f'{prefix}_{key}'] / mean_f
        if use_csa:
            # CSA slope as % of the female mean per 10 mm² larger cord
            row['csa_adj_csa_slope_percent_per10mm2'] = 100 * 10 * row['csa_adj_csa_slope'] / mean_f
        rows.append(row)
    df_stats = pd.DataFrame(rows)

    # FDR within each metric x ROI, across slices
    for col in ['mannwhitney_p', 'adj_p'] + (['csa_adj_p', 'csa_adj_csa_p'] if use_csa else []):
        df_stats[col + '_fdr'] = df_stats.groupby(['metric', 'label'])[col].transform(
            lambda p: multipletests(p, method='fdr_bh')[1])
    df_stats['label'] = pd.Categorical(df_stats['label'], LABELS, ordered=True)
    df_stats['metric'] = pd.Categorical(df_stats['metric'], METRICS, ordered=True)
    return df_stats.sort_values(['metric', 'label', 'slice'], ascending=[True, True, False]).reset_index(drop=True)


def summarize(df_stats):
    """Per metric x ROI: mean effect sizes and number of FDR-significant slices (adjusted model)."""
    g = df_stats.groupby(['metric', 'label'], observed=True)
    summary = pd.DataFrame({
        'n_slices': g.size(),
        'mean_cohens_d': g['cohens_d'].mean(),
        'mean_diff_percent': g['diff_percent'].mean(),
        'mean_adj_sex_effect_percent': g['adj_sex_effect_percent'].mean(),
        'n_sig_slices_adj': g['adj_p_fdr'].apply(lambda p: (p < 0.05).sum()),
        'n_sig_slices_mannwhitney': g['mannwhitney_p_fdr'].apply(lambda p: (p < 0.05).sum()),
    }).reset_index()
    summary['percent_sig_slices_adj'] = 100 * summary['n_sig_slices_adj'] / summary['n_slices']
    if 'csa_adj_p_fdr' in df_stats:
        summary['mean_csa_adj_sex_effect_percent'] = g['csa_adj_sex_effect_percent'].mean().to_numpy()
        summary['n_sig_slices_csa_adj'] = g['csa_adj_p_fdr'].apply(lambda p: (p < 0.05).sum()).to_numpy()
        summary['percent_sig_slices_csa_adj'] = 100 * summary['n_sig_slices_csa_adj'] / summary['n_slices']
        # CSA slope (CSA-adjusted model): median across slices and % of slices with a significant slope
        summary['median_csa_slope_percent_per10mm2'] = g['csa_adj_csa_slope_percent_per10mm2'].median().to_numpy()
        summary['percent_slices_csa_slope_p05'] = g['csa_adj_csa_p'].apply(
            lambda p: 100 * (p < 0.05).mean()).to_numpy()
        summary['percent_slices_csa_slope_fdr05'] = g['csa_adj_csa_p_fdr'].apply(
            lambda p: 100 * (p < 0.05).mean()).to_numpy()
    return summary


def level_bounds(df_stats):
    """(level, first slice, last slice) for the vertebral levels present."""
    g = df_stats.groupby('level')['slice']
    return [(int(level), int(s.min()), int(s.max())) for level, s in g]


def shade_significant(ax, slices, significant):
    """Shade contiguous runs of significant slices."""
    for sl, sig in zip(slices, significant):
        if sig:
            ax.axvspan(sl - 0.5, sl + 0.5, color='gold', alpha=0.3, lw=0)


def effect_ylim(df_stats, pad=0.05):
    """Common y-limits for the bottom-row panels (sex effect, % of F mean) of all figures, covering the 95% CIs of
    all models."""
    cols = [c for c in df_stats.columns if c.endswith('_ci_low_percent') or c.endswith('_ci_high_percent')]
    low, high = df_stats[cols].min().min(), df_stats[cols].max().max()
    margin = pad * (high - low)
    return low - margin, high + margin


def plot_metric(df_stats, metric, out_dir, ylim_effect=None, show_effect=True, show_title=False):
    """Per-slice figure for one metric. The y-axis is shared across ROIs within each row; the bottom row uses
    ylim_effect (common across metrics) if given. With show_effect=False, only the top row (mean ± SD per sex, with
    significant slices shaded) is plotted and saved as dti_sex_perslice_<metric>_no_effect_panel.png."""
    df_m = df_stats[df_stats['metric'] == metric]
    bounds = level_bounds(df_m)
    # Shaded slices: sex effect adjusted for age and site; in the figure without the effect panel, also adjusted for
    # CSA when available (in the full figure, the CSA-adjusted significance is shown as dots in the bottom panel)
    shade_csa = not show_effect and 'csa_adj_p_fdr' in df_m
    sig_col = 'csa_adj_p_fdr' if shade_csa else 'adj_p_fdr'
    adjusted_for = 'age, site, CSA' if shade_csa else 'age, site'
    if show_effect:
        fig, axes = plt.subplots(2, len(LABELS), figsize=(3.3 * len(LABELS), 6), sharex=True, sharey='row',
                                 gridspec_kw={'height_ratios': [2, 1]})
    else:
        fig, axes = plt.subplots(1, len(LABELS), figsize=(3.3 * len(LABELS), 4), sharex=True, sharey='row',
                                 squeeze=False)
    for col, label in enumerate(LABELS):
        sub = df_m[df_m['label'] == label].sort_values('slice')
        ax_top = axes[0, col]
        ax_bot = axes[1, col] if show_effect else None
        sig = (sub[sig_col] < 0.05).to_numpy()

        for sex, color in SEX_COLORS.items():
            scale = METRIC_PLOT_SCALE[metric]
            mean, sd = sub[f'mean_{sex}'] * scale, sub[f'sd_{sex}'] * scale
            ax_top.plot(sub['slice'], mean, color=color, lw=1.2, label=f'{sex} (n≈{int(sub[f"n_{sex}"].median())})')
            ax_top.fill_between(sub['slice'], mean - sd, mean + sd, color=color, alpha=0.15, lw=0)
        has_csa = show_effect and 'csa_adj_sex_effect_percent' in sub
        if show_effect:
            ax_bot.plot(sub['slice'], sub['adj_sex_effect_percent'], color=EFFECT_COLOR, lw=1.2)
            ax_bot.fill_between(sub['slice'], sub['adj_ci_low_percent'], sub['adj_ci_high_percent'],
                                color=EFFECT_COLOR, alpha=0.25, lw=0)
            if has_csa:
                ax_bot.plot(sub['slice'], sub['csa_adj_sex_effect_percent'], color=CSA_EFFECT_COLOR, lw=1.2)
                ax_bot.fill_between(sub['slice'], sub['csa_adj_ci_low_percent'], sub['csa_adj_ci_high_percent'],
                                    color=CSA_EFFECT_COLOR, alpha=0.15, lw=0)
                sig_csa = sub[sub['csa_adj_p_fdr'] < 0.05]
                ax_bot.scatter(sig_csa['slice'], np.full(len(sig_csa), 0.04),
                               transform=ax_bot.get_xaxis_transform(), color=CSA_EFFECT_COLOR, s=3, zorder=3)
            ax_bot.axhline(0, color='black', lw=0.6)

        for ax in [a for a in (ax_top, ax_bot) if a is not None]:
            shade_significant(ax, sub['slice'], sig)
            for level, start, end in bounds:
                ax.axvline(start - 0.5, color='grey', lw=0.5, ls='--')
        for level, start, end in bounds:
            ax_top.text((start + end) / 2, 1.01, f'C{level}', transform=ax_top.get_xaxis_transform(),
                        ha='center', va='bottom', fontsize=FONT_SIZES['level'], color='grey')

        ax_top.set_title(TEXT_NAMES.get(label, label), fontsize=FONT_SIZES['panel_title'], pad=16)
        (ax_bot if show_effect else ax_top).set_xlabel('PAM50 slice', fontsize=FONT_SIZES['axis_label'])
        if col == 0:
            ax_top.set_ylabel(f'{metric}{METRIC_UNITS[metric]}\nmean ± SD', fontsize=FONT_SIZES['axis_label'])
            if show_effect:
                ax_bot.set_ylabel('M − F [% of F mean]\nadjusted, 95% CI', fontsize=FONT_SIZES['axis_label'])
            handles, _ = ax_top.get_legend_handles_labels()
            handles.append(Patch(facecolor='gold', alpha=0.3, label=f'M vs F, FDR p < 0.05\n(adjusted for {adjusted_for})'))
            ax_top.legend(handles=handles, fontsize=FONT_SIZES['legend'], loc='best')
            if has_csa:
                ax_bot.legend(handles=[
                    plt.Line2D([], [], color=EFFECT_COLOR, label='adjusted for age, site'),
                    plt.Line2D([], [], color=CSA_EFFECT_COLOR, marker='o', markersize=2,
                               label='+ CSA (dots: FDR p < 0.05)')], fontsize=FONT_SIZES['legend_small'], loc='best')
        ax_top.tick_params(labelsize=FONT_SIZES['tick'], labelleft=col == 0)
        if show_effect:
            ax_bot.tick_params(labelsize=FONT_SIZES['tick'], labelleft=col == 0)
    if show_effect and ylim_effect is not None:
        axes[1, 0].set_ylim(ylim_effect)  # shared across the row
    axes[0, 0].invert_xaxis()  # superior (C2) on the left; shared x-axis
    if show_effect:
        title = (f'{metric}: females vs males per PAM50 slice. Bottom: sex effect adjusted for age and site (green; '
                 f'shaded slices = FDR p < 0.05)')
        if 'csa_adj_sex_effect_percent' in df_m:
            title += ' and additionally for cord CSA (purple; dots = FDR p < 0.05)'
    else:
        title = (f'{metric}: females vs males per PAM50 slice (mean ± SD); shaded slices = sex effect adjusted for '
                 f'{"age, site and cord CSA" if shade_csa else "age and site"}, FDR p < 0.05')
    if show_title:
        fig.suptitle(title, fontsize=FONT_SIZES['suptitle'])
    fig.tight_layout()
    suffix = '' if show_effect else '_no_effect_panel'
    fname = os.path.join(out_dir, f'dti_sex_perslice_{metric}{suffix}.png')
    fig.savefig(fname, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {fname}')


def main():
    args = get_parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    df = load_dti(args.dti_dir, args.levels)
    participants = load_participants(args.participants)
    missing = sorted(set(df['participant_id']) - set(participants['participant_id']))
    if missing:
        print(f'WARNING: {len(missing)} subjects without sex/age in participants.tsv are excluded: {missing}')
    df = df.merge(participants, on='participant_id', how='inner')

    csa_subject = None
    if args.csa_dir:
        csa = load_csa(args.csa_dir, args.levels)
        df = df.merge(csa, on=['participant_id', 'slice'], how='left')
        n_missing = df.loc[df['csa'].isna(), 'participant_id'].nunique()
        if n_missing:
            print(f'WARNING: {n_missing} subjects have no CSA for some slices; those slices are excluded from the '
                  f'CSA-adjusted model only')
        csa_subject = (csa[csa['participant_id'].isin(df['participant_id'])].groupby('participant_id')['csa'].mean()
                       .rename('csa').reset_index().merge(participants, on='participant_id'))
        r = np.corrcoef(csa_subject['csa'], (csa_subject['sex'] == 'M').astype(float))[0, 1]
        print(f'CSA loaded for {csa_subject.shape[0]} subjects; correlation between sex (M = 1) and mean CSA: '
              f'r = {r:.2f}')

    demo = participants[participants['participant_id'].isin(df['participant_id'])]
    subjects = demo if csa_subject is None else demo.merge(csa_subject[['participant_id', 'csa']], on='participant_id',
                                                           how='left')
    fname = os.path.join(args.output_dir, 'dti_sex_subjects.csv')
    subjects.to_csv(fname, index=False)
    print(f'Saved {fname}')
    print(f'Vertebral levels: {", ".join(f"C{lvl}" for lvl in args.levels)}; '
          f'PAM50 slices: {df["slice"].min()}-{df["slice"].max()}')
    print('Demographics:')
    print(demo.groupby('sex')['age'].describe().round(1).to_string())
    print(f'Sites: {demo["site"].nunique()}; age M vs F Mann-Whitney p = '
          f'{stats.mannwhitneyu(demo.loc[demo.sex == "M", "age"], demo.loc[demo.sex == "F", "age"]).pvalue:.3f}\n')

    df_stats = compute_perslice_stats(df, args.min_subjects)
    fname = os.path.join(args.output_dir, 'dti_sex_perslice_stats.csv')
    df_stats.to_csv(fname, index=False)
    print(f'Saved {fname}')

    summary = summarize(df_stats)
    fname = os.path.join(args.output_dir, 'dti_sex_perslice_summary.csv')
    summary.to_csv(fname, index=False)
    print(f'Saved {fname}')

    print()
    print('Sex differences (M − F) per ROI; significant slices = FDR p < 0.05 (within metric x ROI):')
    with pd.option_context('display.width', 200):
        print(summary.round(2).to_string(index=False))
    print()

    for metric in METRICS:
        plot_metric(df_stats, metric, args.output_dir, ylim_effect=effect_ylim(df_stats), show_title=args.figure_title)
        if args.no_effect_panel_figures:
            plot_metric(df_stats, metric, args.output_dir, show_effect=False, show_title=args.figure_title)
    print()

    # Text outputs (Results text, CSV column descriptions) are written by a separate script, from the saved CSVs
    from write_dti_sex_report import write_report
    write_report(args.output_dir)


if __name__ == '__main__':
    main()
