# spine-generic multi-subject: DTI metrics in PAM50 space

Diffusion tensor imaging (DTI) metrics of 202 healthy adults from the [spine-generic multi-subject](https://github.com/spine-generic/data-multi-subject) dataset, interpolated to the PAM50 template space.

## Files

One CSV per subject and metric: `sub-<id>_dwi_<metric>_interpolated_to_PAM50.csv`, with `<metric>`:

- `FA`: fractional anisotropy
- `MD`: mean diffusivity [mm²/s]
- `RD`: radial diffusivity [mm²/s]
- `AD`: axial diffusivity [mm²/s]

Labels (`Label` column): `white matter`, `gray matter`, `dorsal columns`, `lateral funiculi`, `ventral funiculi`, `4,5` (lateral corticospinal tracts), `12,13` (spinal lemniscus).

## Processing

`processing_scripts/process_data_spine-generic_dwi.sh`:

1. DWI motion correction (`sct_dmri_moco`) and DTI fitting (`sct_dmri_compute_dti`).
2. Registration of the PAM50 template and white matter atlas to the DWI (`sct_register_to_template`, then `sct_register_multimodal`).
3. DTI metric extraction in DWI native space per slice and label with weighted average (`wa`) and linear interpolation of each slice to the PAM50 space (`sct_extract_metric -method wa -perslice 1 -normalize-PAM50 1`).

## Provenance

- Results: `dwi_normative_database_2026-10-13_PAM50_interpolated_smooth_fix_wm_tracts_map_vs_wa_vs_ml/results/dwi_interpolation_to_PAM50_wa/` (the `wa` variant; the `map` and `ml` variants of the same run were not used). The `Filename` column was reduced to the file name.
- SCT version: `git-jv-test-josh-fix-8cc3512a7de43c9b03e8460c25a615629b2a62de`, metrics extracted on 2026-10-14. With a local branch merging SCT PR [#5236](https://github.com/spinalcordtoolbox/spinalcordtoolbox/pull/5236) (`-normalize-PAM50`) with PR [#5305](https://github.com/spinalcordtoolbox/spinalcordtoolbox/pull/5305) (smooth interpolation between levels), created as described in [this comment](https://github.com/spinalcordtoolbox/PAM50-normalized-metrics/pull/41#issuecomment-5782379226). Both PRs have since been merged into SCT master.
