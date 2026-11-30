#!/bin/bash
# Stage 1: image-only models on iNaturalist, 3 split settings x 3 seeds = 9 array tasks.
# Submit from the repository root:   sbatch slurm/train_inat_image.slurm
#SBATCH --job-name=pavan_inat_img
#SBATCH --partition=gpu_student
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --array=0-8
#SBATCH --output=runs/slurm/inat_img-%A_%a.out
#SBATCH --error=runs/slurm/inat_img-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
source .venv/bin/activate
# Optionally set HF_HUB_OFFLINE=1 when the backbone is cached.

SETTINGS=(random temporal spatial)
SETTING=${SETTINGS[$((SLURM_ARRAY_TASK_ID / 3))]}
SEED=$((SLURM_ARRAY_TASK_ID % 3))
echo "job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} setting=${SETTING} seed=${SEED} node=$(hostname) start=$(date)"

python train.py --config configs/inat_image.yaml --set \
    name=inat_image_${SETTING} seed=${SEED} data.splits_dir=data/inat/image_splits/${SETTING}

python extract_features.py --run runs/inat_image_${SETTING}_seed${SEED} --setting ${SETTING}
echo "end=$(date)"
