#!/bin/bash
#
# Process T2w and DWI data from spine-generic multi-subject dataset to build a
# normative database of DTI metrics (FA, MD, RD, AD) normalized to PAM50 template space.
#
# Requires:
#   - T2w processing must run first (or be included): the T2w-to-template warp
#     (warp_template2T2w.nii.gz, warp_T2w2template.nii.gz) is used as the
#     initial transformation for DWI registration.
#   - SC segmentation and disc labels from derivatives/labels (spine-generic
#     multi-subject dataset: https://github.com/spine-generic/data-multi-subject)
#
# Usage:
#     sct_run_batch -c <PATH_TO_REPO>/etc/config_process_data_dwi.json
#
# Preprocessing configuration (fixed after validation; see previous commits for testing of different options):
#   mask method : centerline (sct_get_centerline)
#   mask size   : 35mm
#   seg method  : deepseg (sct_deepseg spinalcord) for DWI cord segmentation
#   denoising   : no denoising
#
# Example config_process_data_dwi.json:
# {
#   "path_data"   : "<PATH_TO_SPINE_GENERIC_DATASET>",
#   "path_output" : "<PATH_TO_OUTPUT>",
#   "script"      : "<PATH_TO_REPO>/processing_scripts/process_data_spine-generic_dwi.sh",
#   "jobs"        : 8
# }
#
# The following global variables are retrieved from the caller sct_run_batch:
# PATH_DATA_PROCESSED="~/data_processed"
# PATH_RESULTS="~/results"
# PATH_LOG="~/log"
# PATH_QC="~/qc"
#
# Manual segmentations or labels should be located under:
#   PATH_DATA/derivatives/labels/SUBJECT/anat/   (T2w)
#   PATH_DATA/derivatives/labels/SUBJECT/dwi/    (DWI)
#
# Output (per-subject CSVs, one per DTI metric):
#   PATH_RESULTS/dwi/sub-XXXX_dwi_FA_PAM50.csv
#   PATH_RESULTS/dwi/sub-XXXX_dwi_MD_PAM50.csv
#   PATH_RESULTS/dwi/sub-XXXX_dwi_RD_PAM50.csv
#   PATH_RESULTS/dwi/sub-XXXX_dwi_AD_PAM50.csv
#
# Requires SCT v7.3 or higher with the jv/sct_extract_metric_normalize_pam50 branch.
#
# Authors: Jan Valosek, Julien Cohen-Adad, Sandrine Bedard
# Inspired by:
#   https://github.com/valosekj/dcm-olomouc/blob/main/scripts/01_process_data.sh
#   https://github.com/spine-generic/spine-generic/blob/master/process_data.sh
#

# List of WM/GM tracts to extract metrics from
# Legend: https://spinalcordtoolbox.com/overview/concepts/pam50.html#white-and-gray-matter-atlas
# Inspired by: Valosek et al., 2021, DOI: 10.1111/ene.15027
tracts=(
   "51"      # white matter (combined)
   "52"      # gray matter (combined)
   "53"      # dorsal columns
   "54"      # lateral columns
   "55"      # ventral columns
  # "0,1"     # left and right fasciculus gracilis
  # "2,3"     # left and right fasciculus cuneatus
   "4,5"     # left and right lateral corticospinal tract
   "12,13"   # left and right spinal lemniscus (spinothalamic + spinoreticular)
  # "30,31"   # ventral gray matter horns
)

# Uncomment for full verbose
set -x

# Immediately exit if error
set -e -o pipefail

# Exit if user presses CTRL+C (Linux) or CMD+C (OSX)
trap "echo Caught Keyboard Interrupt within script. Exiting now.; exit" INT

# Print retrieved variables from sct_run_batch to the log
echo "Retrieved variables from the caller sct_run_batch:"
echo "PATH_DATA: ${PATH_DATA}"
echo "PATH_DATA_PROCESSED: ${PATH_DATA_PROCESSED}"
echo "PATH_RESULTS: ${PATH_RESULTS}"
echo "PATH_LOG: ${PATH_LOG}"
echo "PATH_QC: ${PATH_QC}"

PATH_DERIVATIVES="${PATH_DATA}/derivatives"

# Retrieve subject from sct_run_batch
SUBJECT=$1
shift

echo "SUBJECT: ${SUBJECT}"

# Define variables
# We do a substitution '/' --> '_' in case there is a subfolder 'ses-0X/'
file="${SUBJECT//[\/]/_}"

# get starting time
start=`date +%s`

# ==============================================================================
# FUNCTIONS
# ==============================================================================

# Check if manual SC segmentation exists in derivatives/labels. If yes, copy it;
# if no, run automatic segmentation.
# Sets global variable FILESEG.
segment_if_does_not_exist() {
  local file="$1"
  local contrast="$2"          # 't2', 'dwi'
  if [[ $contrast == "dwi" ]]; then
    folder_contrast="dwi"
  else
    folder_contrast="anat"
  fi
  FILESEG="${file}_label-SC_seg"
  FILESEGMANUAL="${PATH_DERIVATIVES}/labels/${SUBJECT}/${folder_contrast}/${FILESEG}.nii.gz"
  # Fallback to other naming conventions: ${file}_seg.nii.gz (dcm-olomouc, sci-olomouc) and
  # ${file}_sc_seg.nii.gz (sci-chicago)
  for suffix in seg sc_seg; do
    if [[ ! -e $FILESEGMANUAL && -e ${PATH_DERIVATIVES}/labels/${SUBJECT}/${folder_contrast}/${file}_${suffix}.nii.gz ]]; then
      FILESEGMANUAL="${PATH_DERIVATIVES}/labels/${SUBJECT}/${folder_contrast}/${file}_${suffix}.nii.gz"
    fi
  done
  # dcm-brno: DWI segmentation named after the motion-corrected DWI (${file_dwi}_seg.nii.gz, e.g.
  # sub-XX_ses-XX_acq-ZOOMit_dir-AP_dwi_moco_seg.nii.gz), made on its mean with the same preprocessing as below
  if [[ $contrast == "dwi" && ! -e $FILESEGMANUAL && -e ${PATH_DERIVATIVES}/labels/${SUBJECT}/dwi/${file_dwi}_seg.nii.gz ]]; then
    FILESEGMANUAL="${PATH_DERIVATIVES}/labels/${SUBJECT}/dwi/${file_dwi}_seg.nii.gz"
  fi
  # Define log prefix to have consistent log files for T2w and DWI files
  local log_prefix
  if [[ $contrast == "t2" ]]; then log_prefix="T2w"; else log_prefix="${contrast}"; fi
  echo
  echo "Looking for manual segmentation: $FILESEGMANUAL"
  if [[ -e $FILESEGMANUAL ]]; then
    echo "✏️ [$(date '+%Y-%m-%d %H:%M:%S')] Found! Using manual segmentation."
    echo "✏️ [$(date '+%Y-%m-%d %H:%M:%S')] ${FILESEG}.nii.gz found --> using manual segmentation" >> "${PATH_LOG}/${log_prefix}_SC_segmentations.log"
    rsync -avzh $FILESEGMANUAL ${FILESEG}.nii.gz
    sct_qc -i ${file}.nii.gz -s ${FILESEG}.nii.gz -p sct_deepseg_sc -qc ${PATH_QC} -qc-subject ${SUBJECT}
  else
    echo "🤖 [$(date '+%Y-%m-%d %H:%M:%S')] Not found. Proceeding with automatic segmentation (sct_deepseg spinalcord)."
    echo "🤖 [$(date '+%Y-%m-%d %H:%M:%S')] ${FILESEG}.nii.gz NOT found --> segmenting automatically with sct_deepseg spinalcord" >> "${PATH_LOG}/${log_prefix}_SC_segmentations.log"
    sct_deepseg spinalcord -i ${file}.nii.gz -o ${FILESEG}.nii.gz -qc ${PATH_QC} -qc-subject ${SUBJECT}
  fi
}

# Check if manual disc labels exist in derivatives/labels. If yes, use them
# directly; if no, run TotalSpineSeg (sct_deepseg spine -label-vert 0) for
# automatic disc labeling.
# Sets global variable FILELABEL (disc-label file without .nii.gz) for -ldisc.
label_if_does_not_exist() {
  local file="$1"
  FILELABEL="${file}_label-discs_dlabel"
  FILELABELMANUAL="${PATH_DERIVATIVES}/labels/${SUBJECT}/anat/${FILELABEL}.nii.gz"
  # Fallback to other naming conventions: ${file}_label-disc.nii.gz (dcm-olomouc, sci-olomouc) and
  # ${file}_discs.nii.gz (sci-chicago)
  for suffix in label-disc discs; do
    if [[ ! -e $FILELABELMANUAL && -e ${PATH_DERIVATIVES}/labels/${SUBJECT}/anat/${file}_${suffix}.nii.gz ]]; then
      FILELABELMANUAL="${PATH_DERIVATIVES}/labels/${SUBJECT}/anat/${file}_${suffix}.nii.gz"
    fi
  done
  echo "Looking for manual disc labels: $FILELABELMANUAL"
  if [[ -e $FILELABELMANUAL ]]; then
    echo "✏️ [$(date '+%Y-%m-%d %H:%M:%S')] Found! Using manual disc labels."
    echo "✏️ [$(date '+%Y-%m-%d %H:%M:%S')] ${FILELABEL}.nii.gz found --> using manual disc labels" >> "${PATH_LOG}/T2w_disc_labels.log"
    # Use the manual disc labels directly
    rsync -avzh $FILELABELMANUAL ${FILELABEL}.nii.gz
    sct_qc -i ${file}.nii.gz -s ${FILELABEL}.nii.gz -p sct_label_vertebrae -qc ${PATH_QC} -qc-subject ${SUBJECT}
  else
    echo "🤖 [$(date '+%Y-%m-%d %H:%M:%S')] Not found. Running TotalSpineSeg for disc labeling."
    echo "🤖 [$(date '+%Y-%m-%d %H:%M:%S')] ${FILELABEL}.nii.gz NOT found --> labeling with TotalSpineSeg (sct_deepseg spine)" >> "${PATH_LOG}/T2w_disc_labels.log"
    sct_deepseg spine -i ${file}.nii.gz -label-vert 0 -qc ${PATH_QC} -qc-subject ${SUBJECT}
    FILELABEL="${file}_totalspineseg_discs"
  fi
}

# ==============================================================================
# SCRIPT STARTS HERE
# ==============================================================================
sct_check_dependencies -short

cd $PATH_DATA_PROCESSED

# Select the DWI file. Some subjects (e.g., sub-ucdavis01, sub-ucdavis02, sub-ucdavis04) have multiple DWI runs
# (sub-XX_run-01_dwi, sub-XX_run-02_dwi, ...) instead of a single sub-XX_dwi. In that case, use run-01.
# Context: https://github.com/spine-generic/spine-generic/issues/290
if [[ -e ${PATH_DATA}/${SUBJECT}/dwi/${file}_dwi.nii.gz ]]; then
  file_dwi="${file}_dwi"
elif [[ -e ${PATH_DATA}/${SUBJECT}/dwi/${file}_run-01_dwi.nii.gz ]]; then
  file_dwi="${file}_run-01_dwi"
  echo "⚠️ [$(date '+%Y-%m-%d %H:%M:%S')] ${SUBJECT}: multiple DWI runs found --> using ${file_dwi}.nii.gz" >> "${PATH_LOG}/dwi_runs.log"
elif [[ -e ${PATH_DATA}/${SUBJECT}/dwi/${file}_acq-ZOOMit_dir-AP_dwi.nii.gz ]]; then
  # dcm-brno
  file_dwi="${file}_acq-ZOOMit_dir-AP_dwi"
else
  echo "${SUBJECT}: no DWI file found (neither ${file}_dwi.nii.gz, ${file}_run-01_dwi.nii.gz nor ${file}_acq-ZOOMit_dir-AP_dwi.nii.gz)" >> "${PATH_LOG}/_error_check_output_files.log"
  exit 1
fi

# Copy T2w (or T2*w, see below) and DWI source data into subject-specific subfolders
mkdir -p ${SUBJECT}/anat ${SUBJECT}/dwi
if compgen -G "${PATH_DATA}/${SUBJECT}/anat/${file}_*T2w.*" > /dev/null; then
  rsync -avzh ${PATH_DATA}/${SUBJECT}/anat/${file}_*T2w.* ${SUBJECT}/anat/
else
  rsync -avzh ${PATH_DATA}/${SUBJECT}/anat/${file}_T2starw.* ${SUBJECT}/anat/
fi
rsync -avzh ${PATH_DATA}/${SUBJECT}/dwi/${file_dwi}.* ${SUBJECT}/dwi/

# ==============================================================================
# T2w
# ==============================================================================
cd ${SUBJECT}/anat

# Select the T2w file: sub-XX_T2w, or sub-XX_acq-sag_T2w (e.g., sci-olomouc).
# Without T2w (balgrist_sci_tasci), the axial T2*w image reconstructed from the MEGRE (sub-XX_T2starw, made beforehand
# with reconstruct_megre_t2starw.sh) is used instead.
# For simplicity, the anatomical image is called T2w (file_t2, warp_template2T2w, ...) also in this case.
contrast_anat="t2"
if [[ -e ${file}_T2w.nii.gz ]]; then
  file_t2="${file}_T2w"
elif [[ -e ${file}_acq-sag_T2w.nii.gz ]]; then
  file_t2="${file}_acq-sag_T2w"
elif [[ -e ${file}_T2starw.nii.gz ]]; then
  file_t2="${file}_T2starw"
else
  echo "${SUBJECT}: no T2w file found (neither ${file}_T2w.nii.gz, ${file}_acq-sag_T2w.nii.gz nor ${file}_T2starw.nii.gz)" >> "${PATH_LOG}/_error_check_output_files.log"
  exit 1
fi
echo "👉 Processing T2w: ${file_t2}"

# Segment spinal cord
segment_if_does_not_exist ${file_t2} 't2'
file_t2_seg=$FILESEG

# Label vertebrae from manual disc labels (or automatically)
label_if_does_not_exist ${file_t2}

# Select the C2-C3 and T1-T2 intervertebral disc labels. These labels are needed for template registration.
#sct_label_utils -i ${FILELABEL}.nii.gz -keep 3,9 -o t2_labels_discs.nii.gz
## Generate a QC report to visualize the two selected labels on the anatomical image
#sct_qc -i ${file_t2}.nii.gz -s t2_labels_discs.nii.gz -p sct_label_utils -qc ${PATH_QC} -qc-subject ${SUBJECT}

# Register T2w to PAM50 template
# Step 1: centermassrot accounts for cord rotation
# Step 2: syn for small-scale deformations
# NOTE: using all discs (two-disc option is commented out above)
sct_register_to_template \
  -i ${file_t2}.nii.gz \
  -s ${file_t2_seg}.nii.gz \
  -ldisc ${FILELABEL}.nii.gz \
  -c t2 \
  -param step=1,type=seg,algo=centermassrot:step=2,type=seg,algo=syn,metric=MeanSquares,slicewise=1,smooth=0,iter=5 \
  -qc ${PATH_QC} -qc-subject ${SUBJECT}

# Rename warping fields for clarity
mv warp_template2anat.nii.gz warp_template2T2w.nii.gz
mv warp_anat2template.nii.gz warp_T2w2template.nii.gz

# ==============================================================================
# DWI
# ==============================================================================
cd ../dwi

# file_dwi is set above (sub-XX_dwi, or sub-XX_run-01_dwi for subjects with multiple DWI runs)
file_bval=${file_dwi}.bval
file_bvec=${file_dwi}.bvec

echo "👉 Processing DWI: ${file_dwi}"

# ----------
# Preprocessing
# ----------
# Separate b=0 and DWI volumes; creates *_dwi_mean.nii.gz
sct_dmri_separate_b0_and_dwi -i ${file_dwi}.nii.gz -bvec ${file_bvec}

# Create a mask around the cord to restrict motion correction and speed up processing.
sct_get_centerline -i ${file_dwi}_dwi_mean.nii.gz -c dwi -qc ${PATH_QC} -qc-subject ${SUBJECT}
centerline_for_mask="${file_dwi}_dwi_mean_centerline.nii.gz"

# Create a 35mm mask around the centerline.
sct_create_mask -i ${file_dwi}_dwi_mean.nii.gz -p centerline,${centerline_for_mask} -size 35mm

# ----------
# Motion correction
# ----------
# Context for 'metric=CC':
# https://github.com/sct-pipeline/spine-park/commit/924e332c3b4836baa087ea740a7837120d0b7cbf
# https://forum.spinalcordmri.org/t/spacing-error-when-running-sct-dmri-moco/487
# Motion correction using the mask
sct_dmri_moco -i ${file_dwi}.nii.gz -bvec ${file_bvec} -m mask_${file_dwi}_dwi_mean.nii.gz -x spline -param metric=CC
file_dwi=${file_dwi}_moco

# Rename mean DWI to the BIDS rec-average convention used by spine-generic derivatives
# (derivatives/labels uses sub-XX_rec-average_dwi_label-SC_seg.nii.gz)
mv ${file_dwi}_dwi_mean.nii.gz ${file}_rec-average_dwi.nii.gz
file_dwi_mean="${file}_rec-average_dwi"

# ----------
# Spinal cord segmentation in DWI space
# ----------
# Segment SC in mean DWI image (check for manual seg first; auto-seg uses sct_deepseg spinalcord)
segment_if_does_not_exist ${file_dwi_mean} "dwi"
file_dwi_seg=$FILESEG

# ----------
# DTI computation in native DWI space
# ----------
# Compute FA, MD, RD, AD maps from the preprocessed data.
sct_dmri_compute_dti -i ${file_dwi}.nii.gz -bvec ${file_bvec} -bval ${file_bval} -method standard -o ${file_dwi}_

# ----------
# Template registration
# ----------
# Register PAM50 template to DWI space.
# Key: use warp_template2T2w.nii.gz as -initwarp
# Three-step registration:
#   1. centermass: account for cord rotations
#   2. bsplinesyn (regularized SyN) on seg: to deal with fine cord shape adjustment
#   3. syn on image: fine-tune deformation using image intensity (metric=CC)
sct_register_multimodal \
  -i $SCT_DIR/data/PAM50/template/PAM50_t2.nii.gz \
  -iseg $SCT_DIR/data/PAM50/template/PAM50_cord.nii.gz \
  -d ${file_dwi_mean}.nii.gz \
  -dseg ${file_dwi_seg}.nii.gz \
  -param step=1,type=seg,algo=centermass:step=2,type=seg,algo=bsplinesyn,metric=MeanSquares,slicewise=1,iter=3:step=3,type=im,algo=syn,metric=CC,iter=3,slicewise=1 \
  -initwarp ../anat/warp_template2T2w.nii.gz \
  -initwarpinv ../anat/warp_T2w2template.nii.gz \
  -owarp warp_template2dwi.nii.gz \
  -owarpinv warp_dwi2template.nii.gz \
  -qc ${PATH_QC} -qc-subject ${SUBJECT}

# Warp PAM50 template and WM atlas to DWI space for QC purposes and to extract metrics in native DWI space (Method 2).
sct_warp_template \
  -d ${file_dwi_mean}.nii.gz \
  -w warp_template2dwi.nii.gz \
  -ofolder label_${file_dwi} \
  -qc ${PATH_QC} -qc-subject ${SUBJECT}
# QC: overlay PAM50 vertebral levels on mean DWI (checks registration quality)
sct_qc \
  -i ${file_dwi_mean}.nii.gz \
  -s label_${file_dwi}/template/PAM50_levels.nii.gz \
  -p sct_label_vertebrae \
  -qc ${PATH_QC} -qc-subject "PAM50_levels_dwi"

# QC: bring DWI vertebral levels into T2w space to check DWI FOV coverage
sct_register_multimodal \
  -i label_${file_dwi}/template/PAM50_levels.nii.gz \
  -d ../anat/${file_t2}.nii.gz \
  -identity 1 -x nn
rm -f warp_PAM50_levels2${file_t2}.nii.gz warp_${file_t2}2PAM50_levels.nii.gz ${file_t2}_reg.nii.gz
sct_qc \
  -i ../anat/${file_t2}.nii.gz \
  -s PAM50_levels_reg.nii.gz \
  -p sct_label_vertebrae \
  -qc ${PATH_QC} -qc-subject "PAM50_levels_DWI_to_T2w"

# ----------
# Atlas masked by the eroded cord segmentation (native DWI space)
# ----------
# Restrict all atlas ROIs to the cord interior to avoid partial volume with CSF at the cord edge.
# Done after registration: PAM50 is registered with the uneroded cord segmentation (above); only the atlas used for
# metric extraction is masked.
# Context: https://github.com/spinalcordtoolbox/spinalcordtoolbox/issues/5337
# Erode the DWI cord segmentation by 1 voxel in-plane on each axial slice.
sct_maths -i ${file_dwi_seg}.nii.gz -erode 1 -shape disk -dim 2 -o ${file_dwi_seg}_erode1.nii.gz
sct_qc -i ${file_dwi_mean}.nii.gz -s ${file_dwi_seg}_erode1.nii.gz -p sct_deepseg_sc -qc ${PATH_QC} -qc-subject ${SUBJECT}
# Multiply each warped atlas label by the eroded cord segmentation. Keeping the folder structure allows using
# the same -l/-combine calls (and label names in the output CSVs) as with the original atlas.
atlas_erode1="label_${file_dwi}/atlas_erode1"
mkdir -p ${atlas_erode1}
cp label_${file_dwi}/atlas/info_label.txt ${atlas_erode1}/
for file_atlas in label_${file_dwi}/atlas/PAM50_atlas_*.nii.gz; do
  sct_maths -i ${file_atlas} -mul ${file_dwi_seg}_erode1.nii.gz -o ${atlas_erode1}/$(basename ${file_atlas})
done

dti_metrics=(FA MD RD AD)

# =================================
# Method 1: Warp DTI metrics to PAM50
# =================================
# Warp DTI maps to PAM50 template space and extract metrics
# Steps:
#   1. sct_register_to_template (T2w to PAM50) (using all discs)
#   2. sct_register_multimodal (PAM50 to DWI; using T2w-PAM50 as init warp)
#   3. sct_apply_transfo (Warp DTI maps to PAM50) (spline interpolation)
# Note that steps 1 and 2 are done only above as even for Method 2 we need the PAM50-to-DWI warp to bring the PAM50 atlas to DWI space.

mkdir -p ${PATH_RESULTS}/dwi_PAM50_map
mkdir -p ${PATH_RESULTS}/dwi_PAM50_ml
mkdir -p ${PATH_RESULTS}/dwi_PAM50_wa

# Process DTI metrics sequentially to avoid memory issues from parallel sct_extract_metric
# (sct_run_batch already parallelizes across subjects)
for dti_metric in "${dti_metrics[@]}"; do
  # Warp DTI map to PAM50 template space using the inverse warp from registration
  sct_apply_transfo \
    -i ${file_dwi}_${dti_metric}.nii.gz \
    -d $SCT_DIR/data/PAM50/template/PAM50_t2.nii.gz \
    -w warp_dwi2template.nii.gz \
    -o ${file_dwi}_${dti_metric}_PAM50.nii.gz

  # -method map (maximum a posteriori)
  file_out_map="${PATH_RESULTS}/dwi_PAM50_map/${file}_dwi_${dti_metric}_PAM50.csv"
  echo "👉 Extracting ${dti_metric} metrics in PAM50 space -method map..."
  rm -f "${file_out_map}"
  for tract in "${tracts[@]}"; do
    sct_extract_metric \
      -i ${file_dwi}_${dti_metric}_PAM50.nii.gz \
      -f $SCT_DIR/data/PAM50/atlas \
      -l ${tract} \
      -combine 1 \
      -method map \
      -vertfile $SCT_DIR/data/PAM50/template/PAM50_levels.nii.gz \
      -perslice 1 \
      -o "${file_out_map}" \
      -append 1
  done

  # -method ml (maximum likelihood)
  file_out_ml="${PATH_RESULTS}/dwi_PAM50_ml/${file}_dwi_${dti_metric}_PAM50.csv"
  echo "👉 Extracting ${dti_metric} metrics in PAM50 space -method ml..."
  rm -f "${file_out_ml}"
  for tract in "${tracts[@]}"; do
    sct_extract_metric \
      -i ${file_dwi}_${dti_metric}_PAM50.nii.gz \
      -f $SCT_DIR/data/PAM50/atlas \
      -l ${tract} \
      -combine 1 \
      -method ml \
      -vertfile $SCT_DIR/data/PAM50/template/PAM50_levels.nii.gz \
      -perslice 1 \
      -o "${file_out_ml}" \
      -append 1
  done

  # -method wa (weighted average)
  file_out_wa="${PATH_RESULTS}/dwi_PAM50_wa/${file}_dwi_${dti_metric}_PAM50.csv"
  echo "👉 Extracting ${dti_metric} metrics in PAM50 space -method wa..."
  rm -f "${file_out_wa}"
  for tract in "${tracts[@]}"; do
    sct_extract_metric \
      -i ${file_dwi}_${dti_metric}_PAM50.nii.gz \
      -f $SCT_DIR/data/PAM50/atlas \
      -l ${tract} \
      -combine 1 \
      -method wa \
      -vertfile $SCT_DIR/data/PAM50/template/PAM50_levels.nii.gz \
      -perslice 1 \
      -o "${file_out_wa}" \
      -append 1
  done

done

# =================================
# Method 2: Interpolate DTI metrics to PAM50
# =================================
# DTI metrics are extracted in native space (using atlas warped from PAM50 to DWI) and each slice is mapped
# (using linear interpolation) to PAM50, without warping the DTI maps first.
# Uses the new sct_extract_metric -normalize-PAM50 flag (SCT's branch jv/sct_extract_metric_normalize_pam50).
mkdir -p ${PATH_RESULTS}/dwi_interpolation_to_PAM50_map
mkdir -p ${PATH_RESULTS}/dwi_interpolation_to_PAM50_ml
mkdir -p ${PATH_RESULTS}/dwi_interpolation_to_PAM50_wa
mkdir -p ${PATH_RESULTS}/dwi_interpolation_to_PAM50_wa_erode1

for dti_metric in "${dti_metrics[@]}"; do
  # -method map (maximum a posteriori)
  file_out_map="${PATH_RESULTS}/dwi_interpolation_to_PAM50_map/${file}_dwi_${dti_metric}_interpolated_to_PAM50.csv"
  echo "👉 Extracting ${dti_metric} metrics with -normalize-PAM50 -method map..."
  rm -f "${file_out_map}"
  for tract in "${tracts[@]}"; do
    sct_extract_metric \
      -i ${file_dwi}_${dti_metric}.nii.gz \
      -f label_${file_dwi}/atlas \
      -l ${tract} \
      -combine 1 \
      -method map \
      -vertfile label_${file_dwi}/template/PAM50_levels.nii.gz \
      -perslice 1 \
      -normalize-PAM50 1 \
      -o "${file_out_map}" \
      -append 1
  done

  # -method ml (maximum likelihood)
  file_out_ml="${PATH_RESULTS}/dwi_interpolation_to_PAM50_ml/${file}_dwi_${dti_metric}_interpolated_to_PAM50.csv"
  echo "👉 Extracting ${dti_metric} metrics with -normalize-PAM50 -method ml..."
  rm -f "${file_out_ml}"
  for tract in "${tracts[@]}"; do
    sct_extract_metric \
      -i ${file_dwi}_${dti_metric}.nii.gz \
      -f label_${file_dwi}/atlas \
      -l ${tract} \
      -combine 1 \
      -method ml \
      -vertfile label_${file_dwi}/template/PAM50_levels.nii.gz \
      -perslice 1 \
      -normalize-PAM50 1 \
      -o "${file_out_ml}" \
      -append 1
  done

  # -method wa (weighted average)
  file_out_wa="${PATH_RESULTS}/dwi_interpolation_to_PAM50_wa/${file}_dwi_${dti_metric}_interpolated_to_PAM50.csv"
  echo "👉 Extracting ${dti_metric} metrics with -normalize-PAM50 -method wa..."
  rm -f "${file_out_wa}"
  for tract in "${tracts[@]}"; do
    sct_extract_metric \
      -i ${file_dwi}_${dti_metric}.nii.gz \
      -f label_${file_dwi}/atlas \
      -l ${tract} \
      -combine 1 \
      -method wa \
      -vertfile label_${file_dwi}/template/PAM50_levels.nii.gz \
      -perslice 1 \
      -normalize-PAM50 1 \
      -o "${file_out_wa}" \
      -append 1
  done

  # -method wa within the atlas masked by the eroded cord segmentation (avoids CSF partial volume at the cord edge, see above)
  file_out_erode="${PATH_RESULTS}/dwi_interpolation_to_PAM50_wa_erode1/${file}_dwi_${dti_metric}_interpolated_to_PAM50.csv"
  echo "👉 Extracting ${dti_metric} metrics with -normalize-PAM50 -method wa within the eroded cord..."
  rm -f "${file_out_erode}"
  for tract in "${tracts[@]}"; do
    sct_extract_metric \
      -i ${file_dwi}_${dti_metric}.nii.gz \
      -f ${atlas_erode1} \
      -l ${tract} \
      -combine 1 \
      -method wa \
      -vertfile label_${file_dwi}/template/PAM50_levels.nii.gz \
      -perslice 1 \
      -normalize-PAM50 1 \
      -o "${file_out_erode}" \
      -append 1
  done
done

# =================================
# Extra: Extract metrics perslice in the native space as a sanity check (optional; not used for final database)
# =================================
mkdir -p ${PATH_RESULTS}/dwi_native_perslice_map
mkdir -p ${PATH_RESULTS}/dwi_native_perslice_ml
mkdir -p ${PATH_RESULTS}/dwi_native_perslice_wa
mkdir -p ${PATH_RESULTS}/dwi_native_perslice_wa_erode1

for dti_metric in "${dti_metrics[@]}"; do
  # -method map (maximum a posteriori)
  file_out_map="${PATH_RESULTS}/dwi_native_perslice_map/${file}_dwi_${dti_metric}_native_perslice.csv"
  echo "👉 Extracting ${dti_metric} metrics in native space -method map..."
  rm -f "${file_out_map}"
  for tract in "${tracts[@]}"; do
    sct_extract_metric \
      -i ${file_dwi}_${dti_metric}.nii.gz \
      -f label_${file_dwi}/atlas \
      -vertfile label_${file_dwi}/template/PAM50_levels.nii.gz \
      -l ${tract} \
      -combine 1 \
      -method map \
      -perslice 1 \
      -o "${file_out_map}" \
      -append 1
  done

  # -method ml (maximum likelihood)
  file_out_ml="${PATH_RESULTS}/dwi_native_perslice_ml/${file}_dwi_${dti_metric}_native_perslice.csv"
  echo "👉 Extracting ${dti_metric} metrics in native space -method ml..."
  rm -f "${file_out_ml}"
  for tract in "${tracts[@]}"; do
    sct_extract_metric \
      -i ${file_dwi}_${dti_metric}.nii.gz \
      -f label_${file_dwi}/atlas \
      -vertfile label_${file_dwi}/template/PAM50_levels.nii.gz \
      -l ${tract} \
      -combine 1 \
      -method ml \
      -perslice 1 \
      -o "${file_out_ml}" \
      -append 1
  done

  # -method wa (weighted average)
  file_out_wa="${PATH_RESULTS}/dwi_native_perslice_wa/${file}_dwi_${dti_metric}_native_perslice.csv"
  echo "👉 Extracting ${dti_metric} metrics in native space -method wa..."
  rm -f "${file_out_wa}"
  for tract in "${tracts[@]}"; do
    sct_extract_metric \
      -i ${file_dwi}_${dti_metric}.nii.gz \
      -f label_${file_dwi}/atlas \
      -vertfile label_${file_dwi}/template/PAM50_levels.nii.gz \
      -l ${tract} \
      -combine 1 \
      -method wa \
      -perslice 1 \
      -o "${file_out_wa}" \
      -append 1
  done

  # -method wa within the atlas masked by the eroded cord segmentation (see above)
  file_out_erode="${PATH_RESULTS}/dwi_native_perslice_wa_erode1/${file}_dwi_${dti_metric}_native_perslice.csv"
  echo "👉 Extracting ${dti_metric} metrics in native space -method wa within the eroded cord..."
  rm -f "${file_out_erode}"
  for tract in "${tracts[@]}"; do
    sct_extract_metric \
      -i ${file_dwi}_${dti_metric}.nii.gz \
      -f ${atlas_erode1} \
      -vertfile label_${file_dwi}/template/PAM50_levels.nii.gz \
      -l ${tract} \
      -combine 1 \
      -method wa \
      -perslice 1 \
      -o "${file_out_erode}" \
      -append 1
  done
done

## =================================
## Extra: Extract metrics perlevel in the native space as a sanity check (optional; not used for final database)
## =================================
#mkdir -p ${PATH_RESULTS}/dwi_native_perlevel
#
#for dti_metric in "${dti_metrics[@]}"; do
#  file_out="${PATH_RESULTS}/dwi_native_perlevel/${file}_dwi_${dti_metric}_native_perlevel.csv"
#  echo "👉 Extracting ${dti_metric} metrics in native space..."
#
#  rm -f "${file_out}"
#  for tract in "${tracts[@]}"; do
#    sct_extract_metric \
#      -i ${file_dwi}_${dti_metric}.nii.gz \
#      -f label_${file_dwi}/atlas \
#      -l ${tract} \
#      -combine 1 \
#      -method map \
#      -vert 2:6 \
#      -vertfile label_${file_dwi}/template/PAM50_levels.nii.gz \
#      -perlevel 1 \
#      -o "${file_out}" \
#      -append 1
#  done
#done

# Go back to subject folder
cd ..

echo "✅ Done: ${SUBJECT}"

# ==============================================================================
# Check output files
# ==============================================================================
FILES_TO_CHECK=(
  "anat/${file_t2}_label-SC_seg.nii.gz"
  "dwi/${file}_rec-average_dwi_label-SC_seg.nii.gz"
  "dwi/${file_dwi}_FA.nii.gz"
  "dwi/${file_dwi}_MD.nii.gz"
  "dwi/warp_template2dwi.nii.gz"
)
for file_to_check in ${FILES_TO_CHECK[@]}; do
  if [[ ! -e $file_to_check ]]; then
    echo "${SUBJECT}/${file_to_check} does not exist" >> $PATH_LOG/_error_check_output_files.log
  fi
done

# ==============================================================================
# End
# ==============================================================================
end=`date +%s`
runtime=$((end-start))
echo
echo "~~~"
echo "SCT version: `sct_version`"
echo "Ran on:      `uname -nsr`"
echo "Duration:    $(($runtime / 3600))hrs $((($runtime / 60) % 60))min $(($runtime % 60))sec"
echo "~~~"