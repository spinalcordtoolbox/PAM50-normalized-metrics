#!/usr/bin/env python3
"""
Aggregate DTI metrics (FA, MD, RD, AD) of the spine-generic multi-subject dataset (healthy adults) per vertebral level
across subjects (C2-C5 by default), computed either in the native DWI space or in the PAM50 template space.

Both inputs come from the same processing run (processing_scripts/process_data_spine-generic_dwi.sh), with metrics
extracted per slice and ROI in the native DWI space with weighted average (sct_extract_metric -method wa -perslice 1):

    --space native: per-slice values in the native DWI space
        <input-dir>/sub-<id>_dwi_<metric>_native_perslice.csv
        columns 'Slice (I->S)' (native slice), 'VertLevel' (PAM50 vertebral levels warped to the DWI), 'Label',
        'Size [vox]', 'WA()'
        Per-level value per subject: weighted average of the per-slice WA values within each vertebral level, with the
        per-slice 'Size [vox]' (sum of the atlas weights in that slice) as weights. This equals the weighted average
        over all voxels of the level, i.e. what sct_extract_metric -method wa -perlevel 1 returns.

    --space PAM50: the same per-slice values linearly interpolated to the PAM50 template space
        (sct_extract_metric ... -normalize-PAM50 1)
        <input-dir>/sub-<id>_dwi_<metric>_interpolated_to_PAM50.csv
        columns 'Slice (I->S)' (PAM50 slice), 'VertLevel' (PAM50 vertebral level), 'Label', 'WA()'
        Per-level value per subject: mean of the per-slice values over the PAM50 slices of each vertebral level (PAM50
        slices all have the same thickness and the interpolated files have no ROI size column, so slices are weighted
        equally). Each PAM50 level spans the same slices in every subject, so each level contributes equally regardless
        of the subject's native vertebral body height.

Outputs (in --output-dir):
    - dti_perlevel_<space>_all_subjects.csv: one row per subject x metric x ROI x vertebral level
        participant_id, [sex, age, institution, manufacturer,] metric, label, vert_level, n_slices, [size_vox,] value
        n_slices: number of native (native) or PAM50 (PAM50) slices in the level for that subject
        size_vox (native only): summed ROI size in voxels across these slices
    - dti_perlevel_<space>_summary_across_subjects.csv: one row per metric x ROI x vertebral level, statistics across subjects
        metric, label, vert_level, n, mean, sd, median, q25, q75, min, max

Notes:
    - vert_level: 2 = C2, 3 = C3, ...
    - MD, RD, AD are in mm²/s; FA is unitless

Usage:
    conda activate stats
    # native space
    python stats_2026-12-07_dti_share/aggregate_dti_perlevel.py --space native \\
        --input-dir stats_2026-12-07_dti_share/input/perslice_native \\
        --participants spinal_cord/spine-generic_multi-subject/participants.tsv \\
        --output-dir stats_2026-12-07_dti_share/perlevel_native
    # PAM50 space
    python stats_2026-12-07_dti_share/aggregate_dti_perlevel.py --space PAM50 \\
        --input-dir stats_2026-12-07_dti_share/input/perslice_PAM50 \\
        --participants spinal_cord/spine-generic_multi-subject/participants.tsv \\
        --output-dir stats_2026-12-07_dti_share/perlevel_PAM50

Author: Jan Valosek
"""

import argparse
import glob
import os
import re

import pandas as pd

from aggregate_dti_perslice import METRICS, LABELS, PARTICIPANT_COLS, sort_rows

SLICE_COL = 'Slice (I->S)'
SIZE_COL = 'Size [vox]'
VALUE_COL = 'WA()'
SPACES = {
    'native': {'pattern': 'sub-*_dwi_*_native_perslice.csv',
               'regex': re.compile(r'(sub-[^_]+)_dwi_([A-Z]+)_native_perslice\.csv$'),
               'input_dir': 'stats_2026-12-07_dti_share/input/perslice_native',
               'output_dir': 'stats_2026-12-07_dti_share/perlevel_native'},
    'PAM50': {'pattern': 'sub-*_dwi_*_interpolated_to_PAM50.csv',
              'regex': re.compile(r'(sub-[^_]+)_dwi_([A-Z]+)_interpolated_to_PAM50\.csv$'),
              'input_dir': 'stats_2026-12-07_dti_share/input/perslice_PAM50',
              'output_dir': 'stats_2026-12-07_dti_share/perlevel_PAM50'},
}


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--space', required=True, choices=list(SPACES),
                        help='Space of the per-slice input: native (native DWI space) or PAM50 (interpolated to PAM50).')
    parser.add_argument('--input-dir', default=None,
                        help='Directory with the per-slice CSVs. Default: input/perslice_<space> in '
                             'stats_2026-12-07_dti_share.')
    parser.add_argument('--participants', default=None,
                        help='Optional participants.tsv; if given, sex, age, institution and manufacturer are added '
                             'to dti_perlevel_<space>_all_subjects.csv.')
    parser.add_argument('--output-dir', default=None,
                        help='Output directory. Default: perlevel_<space> in stats_2026-12-07_dti_share.')
    parser.add_argument('--levels', nargs='+', type=int, default=[2, 3, 4, 5],
                        help='Vertebral levels to keep. Default: %(default)s (C2-C5)')
    return parser


def load_perslice(input_dir, space, levels):
    """Load per-subject per-slice CSVs (selected vertebral levels only) into one long DataFrame."""
    cfg = SPACES[space]
    usecols = [SLICE_COL, 'VertLevel', 'Label', VALUE_COL] + ([SIZE_COL] if space == 'native' else [])
    frames = []
    for fname in sorted(glob.glob(os.path.join(input_dir, cfg['pattern']))):
        match = cfg['regex'].search(os.path.basename(fname))
        if match is None or match.group(2) not in METRICS:
            print(f'Skipping {fname}')
            continue
        df = pd.read_csv(fname, usecols=usecols)
        df.insert(0, 'participant_id', match.group(1))
        df.insert(1, 'metric', match.group(2))
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f'No {cfg["pattern"]} files found in {input_dir}')
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={SLICE_COL: 'slice', 'VertLevel': 'vert_level', 'Label': 'label', SIZE_COL: 'size_vox',
                            VALUE_COL: 'value'})
    # Native slices outside the warped PAM50 levels have no VertLevel
    df = df.dropna(subset=['value', 'vert_level'])
    df['vert_level'] = df['vert_level'].astype(int)
    df = df[df['vert_level'].isin(levels)]
    if space == 'native':
        df = df[df['size_vox'] > 0]

    unknown = set(df['label']) - set(LABELS)
    if unknown:
        raise ValueError(f'Unexpected labels: {unknown}')
    if df.duplicated(['participant_id', 'metric', 'label', 'slice']).any():
        raise ValueError('Duplicate subject x metric x label x slice rows found.')
    return df


def per_level(df, space):
    """Per subject x metric x label x level: size-weighted (native) or plain (PAM50) mean of the per-slice values."""
    keys = ['participant_id', 'metric', 'label', 'vert_level']
    if space == 'native':
        df = df.assign(weighted=df['value'] * df['size_vox'])
        out = df.groupby(keys).agg(n_slices=('slice', 'count'), size_vox=('size_vox', 'sum'),
                                   weighted=('weighted', 'sum')).reset_index()
        out['value'] = out['weighted'] / out['size_vox']
        return out.drop(columns='weighted')
    return df.groupby(keys).agg(n_slices=('slice', 'count'), value=('value', 'mean')).reset_index()


def summarize(df):
    """Statistics across subjects per metric x label x vertebral level."""
    grouped = df.groupby(['metric', 'label', 'vert_level'])['value']
    summary = grouped.agg(n='count', mean='mean', sd='std', median='median',
                          q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75),
                          min='min', max='max').reset_index()
    return sort_rows(summary, ['metric', 'label', 'vert_level'])


def main():
    args = get_parser().parse_args()
    input_dir = args.input_dir or SPACES[args.space]['input_dir']
    output_dir = args.output_dir or SPACES[args.space]['output_dir']
    os.makedirs(output_dir, exist_ok=True)

    perlevel = per_level(load_perslice(input_dir, args.space, args.levels), args.space)
    print(f'[{args.space}] Loaded {perlevel["participant_id"].nunique()} subjects, '
          f'metrics: {sorted(perlevel["metric"].unique())}, '
          f'vertebral levels: {sorted(perlevel["vert_level"].unique().tolist())}')

    value_cols = ['metric', 'label', 'vert_level', 'n_slices'] + (['size_vox'] if args.space == 'native' else []) + \
                 ['value']
    all_subjects = perlevel[['participant_id'] + value_cols]
    if args.participants:
        participants = pd.read_csv(args.participants, sep='\t', usecols=['participant_id'] + PARTICIPANT_COLS)
        missing = set(all_subjects['participant_id']) - set(participants['participant_id'])
        if missing:
            print(f'WARNING: {len(missing)} subjects not in {args.participants}: {sorted(missing)}')
        all_subjects = all_subjects.merge(participants, on='participant_id', how='left')
        all_subjects = all_subjects[['participant_id'] + PARTICIPANT_COLS + value_cols]
    all_subjects = sort_rows(all_subjects, ['metric', 'label', 'vert_level', 'participant_id'])
    fname_all = os.path.join(output_dir, f'dti_perlevel_{args.space}_all_subjects.csv')
    all_subjects.to_csv(fname_all, index=False)
    print(f'Saved {fname_all} ({len(all_subjects)} rows)')

    summary = summarize(perlevel)
    fname_summary = os.path.join(output_dir, f'dti_perlevel_{args.space}_summary_across_subjects.csv')
    summary.to_csv(fname_summary, index=False)
    print(f'Saved {fname_summary} ({len(summary)} rows)')


if __name__ == '__main__':
    main()
