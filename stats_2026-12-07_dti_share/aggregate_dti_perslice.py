#!/usr/bin/env python3
"""
Aggregate per-slice DTI metrics (FA, MD, RD, AD) of the spine-generic multi-subject dataset (healthy adults) in the
PAM50 template space across subjects.

The metrics were extracted in the native DWI space per slice and ROI (weighted average) and each slice was then
linearly interpolated to the PAM50 template space (sct_extract_metric -method wa -perslice 1 -normalize-PAM50 1;
see processing_scripts/process_data_spine-generic_dwi.sh). As PAM50 slice indices are shared by all subjects, values
can be aggregated across subjects slice by slice. Each PAM50 slice belongs to exactly one vertebral level.

Input:
    - per-subject CSVs: <input-dir>/sub-<id>_dwi_<metric>_interpolated_to_PAM50.csv
    - optional participants.tsv (sex, age, institution, manufacturer) added to the per-subject table

Outputs (in --output-dir):
    - dti_perslice_all_subjects.csv: long format, one row per subject x metric x ROI x PAM50 slice
        participant_id, [sex, age, institution, manufacturer,] metric, label, slice, vert_level, value
    - dti_perslice_summary_across_subjects.csv: one row per metric x ROI x PAM50 slice, statistics across subjects
        metric, label, slice, vert_level, n, mean, sd, median, q25, q75, min, max

Notes:
    - Slice: PAM50 slice index (inferior -> superior, 'Slice (I->S)' in the input CSVs)
    - vert_level: vertebral level of the PAM50 slice (1 = C1, 2 = C2, ...)
    - MD, RD, AD are in mm²/s; FA is unitless
    - Labels (PAM50 white matter atlas): white matter, gray matter, dorsal columns, lateral funiculi, ventral funiculi,
      4,5 (lateral corticospinal tracts), 12,13 (spinal lemniscus)
    - Subjects cover different extents of the cord, so n differs across slices (fewer subjects at the edges of the
      field of view); use --min-subjects to drop slices with few subjects from the summary

Usage:
    conda activate stats
    python stats_2026-12-07_dti_share/aggregate_dti_perslice.py \\
        --input-dir stats_2026-12-07_dti_share/input/perslice_PAM50 \\
        --participants spinal_cord/spine-generic_multi-subject/participants.tsv \\
        --output-dir stats_2026-12-07_dti_share/perslice

Author: Jan Valosek
"""

import argparse
import glob
import os
import re

import pandas as pd

METRICS = ['FA', 'MD', 'RD', 'AD']
LABELS = ['white matter', 'gray matter', 'dorsal columns', 'lateral funiculi', 'ventral funiculi', '4,5', '12,13']
PARTICIPANT_COLS = ['sex', 'age', 'institution', 'manufacturer']
SLICE_COL = 'Slice (I->S)'
VALUE_COL = 'WA()'
FNAME_RE = re.compile(r'(sub-[^_]+)_dwi_([A-Z]+)_interpolated_to_PAM50\.csv$')


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input-dir', default='stats_2026-12-07_dti_share/input/perslice_PAM50',
                        help='Directory with sub-<id>_dwi_<metric>_interpolated_to_PAM50.csv files. '
                             'Default: %(default)s')
    parser.add_argument('--participants', default=None,
                        help='Optional participants.tsv; if given, sex, age, institution and manufacturer are added '
                             'to dti_perslice_all_subjects.csv.')
    parser.add_argument('--output-dir', default='stats_2026-12-07_dti_share/perslice',
                        help='Output directory. Default: %(default)s')
    parser.add_argument('--min-subjects', type=int, default=1,
                        help='Minimum number of subjects for a slice to be kept in dti_perslice_summary_across_subjects.csv. '
                             'Default: %(default)s (keep all slices)')
    return parser


def load_perslice(input_dir):
    """Load all per-subject per-slice CSVs into one long DataFrame."""
    frames = []
    for fname in sorted(glob.glob(os.path.join(input_dir, 'sub-*_dwi_*_interpolated_to_PAM50.csv'))):
        match = FNAME_RE.search(os.path.basename(fname))
        if match is None or match.group(2) not in METRICS:
            print(f'Skipping {fname}')
            continue
        df = pd.read_csv(fname, usecols=[SLICE_COL, 'VertLevel', 'Label', VALUE_COL])
        df.insert(0, 'participant_id', match.group(1))
        df.insert(1, 'metric', match.group(2))
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f'No sub-*_dwi_*_interpolated_to_PAM50.csv files found in {input_dir}')
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={SLICE_COL: 'slice', 'VertLevel': 'vert_level', 'Label': 'label', VALUE_COL: 'value'})
    df = df.dropna(subset=['value'])

    # Sanity checks
    unknown = set(df['label']) - set(LABELS)
    if unknown:
        raise ValueError(f'Unexpected labels: {unknown}')
    if df.duplicated(['participant_id', 'metric', 'label', 'slice']).any():
        raise ValueError('Duplicate subject x metric x label x slice rows found.')
    n_levels_per_slice = df.groupby('slice')['vert_level'].nunique()
    if (n_levels_per_slice > 1).any():
        raise ValueError(f'PAM50 slices assigned to more than one vertebral level: '
                         f'{n_levels_per_slice[n_levels_per_slice > 1].index.tolist()}')
    return df


def summarize(df, min_subjects):
    """Statistics across subjects per metric x label x PAM50 slice."""
    grouped = df.groupby(['metric', 'label', 'slice', 'vert_level'])['value']
    summary = grouped.agg(n='count', mean='mean', sd='std', median='median',
                          q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75),
                          min='min', max='max').reset_index()
    summary = summary[summary['n'] >= min_subjects]
    return sort_rows(summary)


def sort_rows(df, sort_cols=None):
    """Sort by metric and label in the conventional order, then by the remaining sort_cols (default: slice, inferior ->
    superior, then participant_id if present)."""
    df = df.copy()
    df['metric'] = pd.Categorical(df['metric'], categories=METRICS, ordered=True)
    df['label'] = pd.Categorical(df['label'], categories=LABELS, ordered=True)
    if sort_cols is None:
        sort_cols = ['metric', 'label', 'slice'] + (['participant_id'] if 'participant_id' in df.columns else [])
    df = df.sort_values(sort_cols).reset_index(drop=True)
    df['metric'] = df['metric'].astype(str)
    df['label'] = df['label'].astype(str)
    return df


def main():
    args = get_parser().parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    df = load_perslice(args.input_dir)
    print(f'Loaded {df["participant_id"].nunique()} subjects, metrics: {sorted(df["metric"].unique())}, '
          f'{df["slice"].nunique()} PAM50 slices (vertebral levels {df["vert_level"].min()}-{df["vert_level"].max()})')

    # Per-subject long table (optionally with demographics)
    all_subjects = df[['participant_id', 'metric', 'label', 'slice', 'vert_level', 'value']]
    if args.participants:
        participants = pd.read_csv(args.participants, sep='\t', usecols=['participant_id'] + PARTICIPANT_COLS)
        missing = set(all_subjects['participant_id']) - set(participants['participant_id'])
        if missing:
            print(f'WARNING: {len(missing)} subjects not in {args.participants}: {sorted(missing)}')
        all_subjects = all_subjects.merge(participants, on='participant_id', how='left')
        all_subjects = all_subjects[['participant_id'] + PARTICIPANT_COLS +
                                    ['metric', 'label', 'slice', 'vert_level', 'value']]
    all_subjects = sort_rows(all_subjects)
    fname_all = os.path.join(args.output_dir, 'dti_perslice_all_subjects.csv')
    all_subjects.to_csv(fname_all, index=False)
    print(f'Saved {fname_all} ({len(all_subjects)} rows)')

    # Summary across subjects
    summary = summarize(df, args.min_subjects)
    fname_summary = os.path.join(args.output_dir, 'dti_perslice_summary_across_subjects.csv')
    summary.to_csv(fname_summary, index=False)
    print(f'Saved {fname_summary} ({len(summary)} rows)')


if __name__ == '__main__':
    main()
