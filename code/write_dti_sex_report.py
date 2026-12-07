#!/usr/bin/env python3
"""
Write the text outputs of the DTI sex comparison from the CSVs saved by compare_dti_sex.py:
    - dti_sex_results.md: Methods, Results and detailed per-metric results (also printed to the terminal)
    - dti_sex_perslice_stats_columns.md, dti_sex_perslice_summary_columns.md: description of the CSV columns

Context: https://github.com/spinalcordtoolbox/PAM50-normalized-metrics/issues/79

Input (in --results-dir, all saved by compare_dti_sex.py):
    - dti_sex_perslice_stats.csv, dti_sex_perslice_summary.csv
    - dti_sex_subjects.csv: one row per included subject (participant_id, sex, age, site and, with --csa-dir,
      mean CSA across the analyzed slices)

compare_dti_sex.py calls this script automatically at the end; run it separately to regenerate the text without
recomputing the statistics.

Usage:
    conda activate stats
    python code/write_dti_sex_report.py --results-dir stats_dti_sex
"""

import argparse
import os

import pandas as pd
from scipy import stats

from compare_dti_sex import LABELS, METRICS, TEXT_NAMES


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results-dir', required=True,
                        help='Output directory of compare_dti_sex.py, with dti_sex_perslice_stats.csv, '
                             'dti_sex_perslice_summary.csv and dti_sex_subjects.csv. The text files are written '
                             'there too.')
    return parser


def format_levels(levels):
    """[2, 3, 5] -> 'C2–C3 and C5'."""
    levels = sorted(set(int(lvl) for lvl in levels))
    runs, start = [], levels[0]
    for prev, cur in zip(levels, levels[1:] + [None]):
        if cur != prev + 1:
            runs.append(f'C{start}' if start == prev else f'C{start}–C{prev}')
            start = cur
    return runs[0] if len(runs) == 1 else ', '.join(runs[:-1]) + ' and ' + runs[-1]


def format_list(items):
    return items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' and ' + items[-1]


def format_signed(x):
    """Signed number with a typographic minus, e.g. -2.7 -> '−2.7', 2.7 -> '+2.7'."""
    return f'{x:+.1f}'.replace('-', '−')


def format_range(values):
    """Range ordered from the smallest to the largest magnitude, e.g. '−2.7 to −6.5'."""
    lo, hi = sorted([values.min(), values.max()], key=abs)
    return f'{format_signed(lo)} to {format_signed(hi)}'


def format_p(p):
    return 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'


def describe_metric(df_m, metric):
    """One short paragraph per metric: ROIs with significant (adjusted, FDR) sex differences by direction."""
    entries = {'higher': [], 'lower': []}
    not_sig = []
    for label in LABELS:
        sub = df_m[df_m['label'] == label]
        sig = sub[sub['adj_p_fdr'] < 0.05]
        if sig.empty:
            not_sig.append(TEXT_NAMES.get(label, label))
            continue
        for direction, part in [('higher', sig[sig['adj_sex_effect'] > 0]), ('lower', sig[sig['adj_sex_effect'] < 0])]:
            if not part.empty:
                pct = 100 * len(part) / len(sub)
                entries[direction].append((pct, f'{TEXT_NAMES.get(label, label)} '
                                                f'({pct:.0f}%, {format_range(part["adj_sex_effect_percent"])}%)'))

    sentences = []
    for direction in ['higher', 'lower']:
        if entries[direction]:
            # ROIs with the most significant slices first
            items = [text for _, text in sorted(entries[direction], key=lambda e: -e[0])]
            sentences.append(f'{"Higher" if direction == "higher" else "Lower"} in males in the {format_list(items)}.')
    if not_sig:
        sentences.append(f'No difference in the {format_list(not_sig)}.')
    return f'**{metric}.** ' + ' '.join(sentences)


def describe_csa_adjustment(df_stats, csa_subject):
    """Short paragraph: cord CSA by sex and how the sex effect changes after adjusting for CSA."""
    c = csa_subject.groupby('sex')['csa'].agg(['mean', 'std'])
    p_csa = stats.mannwhitneyu(csa_subject.loc[csa_subject.sex == 'M', 'csa'],
                               csa_subject.loc[csa_subject.sex == 'F', 'csa']).pvalue
    diff = 100 * (c.loc['M', 'mean'] - c.loc['F', 'mean']) / c.loc['F', 'mean']
    sentences = [
        f'Cord CSA (mean across the analyzed slices) was larger in males ({c.loc["M", "mean"]:.1f} ± '
        f'{c.loc["M", "std"]:.1f} vs {c.loc["F", "mean"]:.1f} ± {c.loc["F", "std"]:.1f} mm²; '
        f'{format_signed(diff)}%, {format_p(p_csa)}). After additionally adjusting for the CSA of each slice, the '
        f'percentage of significant slices (and mean adjusted male − female difference) changed as follows:'
    ]
    lines = []
    for metric in METRICS:
        df_m = df_stats[df_stats['metric'] == metric]
        items = []
        for label in LABELS:
            sub = df_m[df_m['label'] == label]
            before, after = (sub['adj_p_fdr'] < 0.05).mean() * 100, (sub['csa_adj_p_fdr'] < 0.05).mean() * 100
            if before == 0 and after == 0:
                continue
            items.append(f'{TEXT_NAMES.get(label, label)} {before:.0f}% → {after:.0f}% '
                         f'({format_signed(sub["adj_sex_effect_percent"].mean())}% → '
                         f'{format_signed(sub["csa_adj_sex_effect_percent"].mean())}%)')
        lines.append(f'- **{metric}:** ' + ('; '.join(items) if items else 'no significant slices in either model') + '.')
    return ' '.join(sentences) + '\n\n' + '\n'.join(lines)


def methods_paragraph(demo, levels, n_slices, use_csa):
    """Short Methods paragraph (processing steps upstream of this script are described as fixed text)."""
    rois = format_list([TEXT_NAMES.get(label, label) for label in LABELS])
    text = (
        f'DTI data from {len(demo)} healthy adults ({(demo["sex"] == "F").sum()} females, '
        f'{(demo["sex"] == "M").sum()} males) of the spine-generic multi-subject dataset, acquired at '
        f'{demo["site"].nunique()} sites, were analyzed. After motion correction and tensor fitting, FA, MD, RD and AD '
        f'were extracted per slice in native DWI space using weighted averaging within {len(LABELS)} ROIs of the PAM50 '
        f'white matter atlas ({rois}), and interpolated to PAM50 space with the Spinal Cord Toolbox (SCT). Sex '
        f'differences were assessed for each PAM50 slice within {format_levels(levels)} ({n_slices} slices) using a '
        f'linear model with sex, age and site as covariates.'
    )
    if use_csa:
        text += (
            ' To test whether the differences reflect cord size, the analysis was repeated with the spinal cord '
            'cross-sectional area (CSA, from T2w) of the same slice as an additional covariate; the association '
            'between CSA and each DTI metric was assessed with the CSA coefficient of this model.'
        )
    text += (
        ' P-values were FDR-corrected across slices within each metric and ROI. Effect sizes are reported as the '
        'adjusted male − female difference (% of the female mean) and Cohen\'s d.'
    )
    return text


def results_paragraph(df_stats, demo, csa_subject=None):
    """Short Results paragraph. Mean differences are the adjusted male − female differences averaged over all slices
    of an ROI; the two metrics with the most significant slices are described in detail, the others summarized."""
    def roi_stats(df_m, col_p='adj_p_fdr', col_eff='adj_sex_effect_percent'):
        g = df_m.groupby('label', observed=True)
        return pd.DataFrame({'pct_sig': g[col_p].apply(lambda p: 100 * (p < 0.05).mean()),
                             'mean_eff': g[col_eff].mean()})

    age = demo.groupby('sex')['age'].agg(['mean', 'std'])
    p_age = stats.mannwhitneyu(demo.loc[demo.sex == 'M', 'age'], demo.loc[demo.sex == 'F', 'age']).pvalue
    sentences = [f'Age did not differ between sexes ({age.loc["F", "mean"]:.1f} ± {age.loc["F", "std"]:.1f} vs '
                 f'{age.loc["M", "mean"]:.1f} ± {age.loc["M", "std"]:.1f} years, {format_p(p_age)}).'
                 if p_age >= 0.05 else
                 f'Age differed between sexes ({age.loc["F", "mean"]:.1f} ± {age.loc["F", "std"]:.1f} vs '
                 f'{age.loc["M", "mean"]:.1f} ± {age.loc["M", "std"]:.1f} years, {format_p(p_age)}).']

    n_sig = df_stats.groupby('metric', observed=True)['adj_p_fdr'].apply(lambda p: (p < 0.05).sum())
    headline = list(n_sig.sort_values(ascending=False).index[:2])
    others = [m for m in METRICS if m not in headline]

    for i, metric in enumerate(headline):
        rs = roi_stats(df_stats[df_stats['metric'] == metric])
        rs = rs[rs['pct_sig'] > 0].sort_values('pct_sig', ascending=False).head(3)
        if rs.empty:
            continue
        direction = 'higher' if rs['mean_eff'].mean() > 0 else 'lower'
        items = [f'{TEXT_NAMES.get(label, label)} ({format_signed(r.mean_eff)}%'
                 f'{", significant on " if (i == 0 and j == 0) else ", "}{r.pct_sig:.0f}%'
                 f'{" of slices" if (i == 0 and j == 0) else ""})'
                 for j, (label, r) in enumerate(rs.iterrows())]
        sentences.append(f'Males {"showed" if i == 0 else "also showed"} {direction} {metric}, most consistently in '
                         f'the {format_list(items)}.')

    effects = pd.concat([roi_stats(df_stats[df_stats['metric'] == m]).assign(metric=m) for m in others])
    effects = effects[effects['pct_sig'] > 0]['mean_eff']
    if not effects.empty:
        sentences.append(f'Differences in {format_list(others)} were smaller ({format_range(effects)}% in ROIs with '
                         f'significant slices).')

    null_rois = [label for label in LABELS
                 if all((df_stats[(df_stats['metric'] == m) & (df_stats['label'] == label)]['adj_p_fdr'] >= 0.05).all()
                        for m in headline)]
    if null_rois:
        sentences.append(f'The {format_list([TEXT_NAMES.get(r, r) for r in null_rois])} showed no '
                         f'{" or ".join(headline)} differences.')

    peak = df_stats.loc[df_stats['cohens_d'].abs().idxmax()]
    sentences.append(f'Effect sizes were mostly small to medium (peak |d| = {abs(peak["cohens_d"]):.2f}, '
                     f'{peak["metric"]} in the {TEXT_NAMES.get(peak["label"], peak["label"])}).')

    if csa_subject is not None:
        c = csa_subject.groupby('sex')['csa'].mean()
        p_csa = stats.mannwhitneyu(csa_subject.loc[csa_subject.sex == 'M', 'csa'],
                                   csa_subject.loc[csa_subject.sex == 'F', 'csa']).pvalue
        # Change of the mean sex effect after CSA adjustment, for metric x ROI with significant slices
        rows = []
        for m in METRICS:
            df_m = df_stats[df_stats['metric'] == m]
            before = roi_stats(df_m)
            after = roi_stats(df_m, 'csa_adj_p_fdr', 'csa_adj_sex_effect_percent')
            for label in before.index[before['pct_sig'] > 0]:
                rows.append((m, label, before.loc[label, 'mean_eff'], after.loc[label, 'mean_eff']))
        change = pd.DataFrame(rows, columns=['metric', 'label', 'before', 'after'])
        change['shrink'] = change['before'].abs() - change['after'].abs()  # > 0: effect reduced by CSA adjustment
        ex = change[change['metric'] == headline[0]].sort_values('before', key=abs, ascending=False).iloc[0]
        n_csa_sig = (df_stats['csa_adj_csa_p_fdr'] < 0.05).sum()
        reduced = change['shrink'].max()
        sentences.append(
            f'CSA was {100 * (c["M"] - c["F"]) / c["F"]:.1f}% {"larger" if c["M"] > c["F"] else "smaller"} in males '
            f'({format_p(p_csa)}). '
            + ('However, adjusting for CSA did not reduce the sex differences'
               if reduced <= 0.5 else
               f'Adjusting for CSA reduced the mean sex differences by up to {reduced:.1f} percentage points')
            + f' (e.g., {ex["metric"]} in the {TEXT_NAMES.get(ex["label"], ex["label"])} '
              f'{format_signed(ex["before"])}% → {format_signed(ex["after"])}%), and CSA itself '
            + ('was not associated with any DTI metric after FDR correction.' if n_csa_sig == 0 else
               f'was associated with the DTI metrics on {n_csa_sig} of {len(df_stats)} metric × ROI × slice '
               f'combinations after FDR correction.')
        )
    return ' '.join(sentences)


def write_results_text(df_stats, demo, levels, out_dir, csa_subject=None):
    """Methods and Results paragraphs plus detailed per-metric results, printed and saved as Markdown."""
    n_f, n_m = (demo['sex'] == 'F').sum(), (demo['sex'] == 'M').sum()
    age = demo.groupby('sex')['age'].agg(['mean', 'std'])
    p_age = stats.mannwhitneyu(demo.loc[demo.sex == 'M', 'age'], demo.loc[demo.sex == 'F', 'age']).pvalue
    peak = df_stats.loc[df_stats['cohens_d'].abs().idxmax()]
    n_sig = df_stats.groupby('metric', observed=True)[['adj_p_fdr', 'mannwhitney_p_fdr']].agg(lambda p: (p < 0.05).sum())

    paragraphs = [
        f'We included {n_f + n_m} healthy adults from {demo["site"].nunique()} sites ({n_f} females, '
        f'{age.loc["F", "mean"]:.1f} ± {age.loc["F", "std"]:.1f} years; {n_m} males, {age.loc["M", "mean"]:.1f} ± '
        f'{age.loc["M", "std"]:.1f} years; age difference {format_p(p_age)}). For each ROI, we report the percentage '
        f'of {format_levels(levels)} slices with a significant sex effect (FDR p < 0.05, adjusted for age and site) '
        f'and the range of the adjusted male − female difference (% of the female mean).'
    ]
    paragraphs += [describe_metric(df_stats[df_stats['metric'] == m], m) for m in METRICS]
    d_text = f'{abs(peak["cohens_d"]):.2f}'
    paragraphs.append(
        f'Effect sizes were mostly small to medium (peak |Cohen\'s d| = {d_text}, {peak["metric"]} in the '
        f'{TEXT_NAMES.get(peak["label"], peak["label"])}). Without adjustment for age and site (Mann–Whitney U), '
        'fewer slices were significant (' +
        ', '.join(f'{m} {n_sig.loc[m, "adj_p_fdr"]} vs {n_sig.loc[m, "mannwhitney_p_fdr"]}' for m in METRICS) +
        ' slices across ROIs, adjusted vs unadjusted).'
    )

    if csa_subject is not None:
        paragraphs.append(describe_csa_adjustment(df_stats, csa_subject))

    text = ('## Methods\n\n' + methods_paragraph(demo, levels, df_stats['slice'].nunique(), csa_subject is not None) +
            '\n\n## Results\n\n' + results_paragraph(df_stats, demo, csa_subject) +
            '\n\n## Detailed results\n\n' + '\n\n'.join(paragraphs) + '\n')
    print(text)
    fname = os.path.join(out_dir, 'dti_sex_results.md')
    with open(fname, 'w') as f:
        f.write(text)
    print(f'Saved {fname}')


ROI_DESCRIPTION = ('ROI from the PAM50 white matter atlas: white matter, gray matter, dorsal columns, lateral funiculi, '
                   'ventral funiculi, `4,5` (lateral corticospinal tracts), `12,13` (spinal lemniscus)')

# Descriptions of the columns of dti_sex_perslice_stats.csv
STATS_COLUMNS = {
    'metric': 'DTI metric: FA, MD, RD or AD',
    'label': ROI_DESCRIPTION,
    'slice': 'PAM50 slice index (inferior → superior)',
    'level': 'Vertebral level of the slice (e.g., 2 = C2)',
    'n_F': 'Number of females with a value at this slice',
    'n_M': 'Number of males with a value at this slice',
    'mean_F': 'Mean of the metric in females',
    'sd_F': 'SD of the metric in females',
    'mean_M': 'Mean of the metric in males',
    'sd_M': 'SD of the metric in males',
    'diff_M_minus_F': 'Unadjusted difference of means, `mean_M − mean_F` (metric units)',
    'diff_percent': 'Unadjusted difference as % of F mean',
    'cohens_d': "Cohen's d (M − F) with pooled SD, computed from unadjusted values",
    'mannwhitney_p': 'Two-sided Mann–Whitney U test p-value, M vs F (unadjusted)',
    'adj_sex_effect': 'Sex coefficient (M − F) of the adjusted model, i.e. difference adjusted for age and site '
                      '(metric units)',
    'adj_ci_low': 'Lower bound of the 95% CI of `adj_sex_effect`',
    'adj_ci_high': 'Upper bound of the 95% CI of `adj_sex_effect`',
    'adj_p': 'p-value of the sex coefficient in the adjusted model',
    'n_csa': 'Number of subjects with CSA at this slice (used in the CSA-adjusted model)',
    'csa_adj_sex_effect': 'Sex coefficient (M − F) of the CSA-adjusted model, i.e. difference adjusted for age, site '
                          'and CSA (metric units)',
    'csa_adj_ci_low': 'Lower bound of the 95% CI of `csa_adj_sex_effect`',
    'csa_adj_ci_high': 'Upper bound of the 95% CI of `csa_adj_sex_effect`',
    'csa_adj_p': 'p-value of the sex coefficient in the CSA-adjusted model',
    'csa_adj_csa_slope': 'CSA coefficient of the CSA-adjusted model: change in the metric per 1 mm² larger CSA, at '
                         'the same sex, age and site (metric units / mm²)',
    'csa_adj_csa_p': 'p-value of the CSA coefficient (tests the association between CSA and the metric)',
    'adj_sex_effect_percent': '`adj_sex_effect` as % of F mean',
    'adj_ci_low_percent': '`adj_ci_low` as % of F mean',
    'adj_ci_high_percent': '`adj_ci_high` as % of F mean',
    'csa_adj_sex_effect_percent': '`csa_adj_sex_effect` as % of F mean',
    'csa_adj_ci_low_percent': '`csa_adj_ci_low` as % of F mean',
    'csa_adj_ci_high_percent': '`csa_adj_ci_high` as % of F mean',
    'csa_adj_csa_slope_percent_per10mm2': 'CSA slope as % of F mean per 10 mm² larger CSA '
                                          '(`100 × 10 × csa_adj_csa_slope / mean_F`)',
    'mannwhitney_p_fdr': 'FDR-corrected `mannwhitney_p`',
    'adj_p_fdr': 'FDR-corrected `adj_p`; < 0.05 = yellow-shaded slices in the figures',
    'csa_adj_p_fdr': 'FDR-corrected `csa_adj_p`; < 0.05 = purple dots in the figures',
    'csa_adj_csa_p_fdr': 'FDR-corrected `csa_adj_csa_p`',
}

# Descriptions of the columns of dti_sex_perslice_summary.csv
SUMMARY_COLUMNS = {
    'metric': 'DTI metric: FA, MD, RD or AD',
    'label': ROI_DESCRIPTION,
    'n_slices': 'Number of PAM50 slices tested',
    'mean_cohens_d': "Mean of the per-slice Cohen's d (unadjusted)",
    'mean_diff_percent': 'Mean of the per-slice unadjusted difference (% of F mean)',
    'mean_adj_sex_effect_percent': 'Mean of the per-slice sex effect adjusted for age and site (% of F mean); the '
                                   '"mean adjusted difference" in the Results text',
    'n_sig_slices_adj': 'Number of slices with a significant sex effect in the adjusted model',
    'n_sig_slices_mannwhitney': 'Number of slices with a significant Mann–Whitney U test (unadjusted)',
    'percent_sig_slices_adj': '`n_sig_slices_adj` as % of `n_slices`; the "significant on X% of slices" in the '
                              'Results text',
    'mean_csa_adj_sex_effect_percent': 'Mean of the per-slice sex effect adjusted for age, site and CSA '
                                       '(% of F mean)',
    'n_sig_slices_csa_adj': 'Number of slices with a significant sex effect in the CSA-adjusted model',
    'percent_sig_slices_csa_adj': '`n_sig_slices_csa_adj` as % of `n_slices`',
    'median_csa_slope_percent_per10mm2': 'Median across slices of the CSA coefficient (CSA-adjusted model), as % '
                                         'of F mean per 10 mm² larger CSA',
    'percent_slices_csa_slope_p05': '% of slices where the CSA coefficient has an uncorrected p < 0.05',
    'percent_slices_csa_slope_fdr05': '% of slices where the CSA coefficient has an FDR-corrected p < 0.05',
}


def write_column_descriptions(df_stats, summary, levels, out_dir):
    """Write a Markdown description of the columns of the two output CSVs, listing only the columns present."""
    use_csa = 'csa_adj_p' in df_stats
    n_slices = df_stats['slice'].nunique()
    models = '  - *adjusted* (`adj_*`): `value ~ sex + age + C(site)`\n'
    if use_csa:
        models += ('  - *CSA-adjusted* (`csa_adj_*`): `value ~ sex + age + C(site) + csa`, where `csa` is the T2w '
                   'spinal cord CSA of the same PAM50 slice\n')
    conventions = (
        'Conventions:\n'
        '- **Units:** FA is unitless; MD, RD and AD are in mm²/s (not scaled by 1000 as in the figures)'
        f'{"; CSA is in mm²" if use_csa else ""}.\n'
        '- **Sign:** all differences and effects are males minus females (M − F). Positive = higher in males.\n'
        '- **"% of F mean":** value divided by the female mean of the same slice, × 100.\n'
        '- **Models** (ordinary least squares, fitted separately for each metric × ROI × slice):\n' + models +
        f'- **FDR:** Benjamini–Hochberg, applied across the {n_slices} slices within each metric × ROI; '
        '"significant" = FDR-corrected p < 0.05.\n'
    )
    header = 'Generated by `code/compare_dti_sex.py` (PAM50-normalized-metrics, issue #79).\n'
    outputs = [
        ('dti_sex_perslice_stats', df_stats, STATS_COLUMNS,
         f'One row per metric × ROI × PAM50 slice ({len(df_stats)} rows; {format_levels(levels)}, PAM50 slices '
         f'{df_stats["slice"].min()}–{df_stats["slice"].max()}).'),
        ('dti_sex_perslice_summary', summary, SUMMARY_COLUMNS,
         f'One row per metric × ROI ({len(summary)} rows), summarizing the {n_slices} PAM50 slices of '
         f'{format_levels(levels)} in `dti_sex_perslice_stats.csv`.'),
    ]
    for name, df, descriptions, scope in outputs:
        missing = [col for col in df.columns if col not in descriptions]
        if missing:
            print(f'WARNING: no description for columns of {name}.csv: {missing}')
        rows = '\n'.join(f'| `{col}` | {descriptions.get(col, "(no description)")} |' for col in df.columns)
        text = (f'# `{name}.csv`: column descriptions\n\n{header}{scope}\n\n{conventions}\n'
                f'| Column | Description |\n|---|---|\n{rows}\n')
        fname = os.path.join(out_dir, f'{name}_columns.md')
        with open(fname, 'w') as f:
            f.write(text)
        print(f'Saved {fname}')


def write_report(results_dir):
    """Read the CSVs saved by compare_dti_sex.py and write the column descriptions and the Results text."""
    df_stats = pd.read_csv(os.path.join(results_dir, 'dti_sex_perslice_stats.csv'))
    summary = pd.read_csv(os.path.join(results_dir, 'dti_sex_perslice_summary.csv'))
    subjects = pd.read_csv(os.path.join(results_dir, 'dti_sex_subjects.csv'))
    levels = sorted(df_stats['level'].unique())
    csa_subject = subjects if 'csa' in subjects.columns else None

    write_column_descriptions(df_stats, summary, levels, results_dir)
    print()
    write_results_text(df_stats, subjects, levels, results_dir, csa_subject)


def main():
    args = get_parser().parse_args()
    write_report(args.results_dir)


if __name__ == '__main__':
    main()
