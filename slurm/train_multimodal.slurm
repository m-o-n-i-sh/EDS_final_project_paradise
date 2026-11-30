#!/bin/bash
# Stage 2b: end-to-end image + context models. Requires the stage-1 image runs
# (slurm/train_inat_image.slurm) for the same setting/seed.
# Task order puts the most important runs first: seed 0 of every variant/setting, then seeds 1, 2.
# Submit from the repository root:   sbatch slurm/train_multimodal.slurm
#   (or a subset, e.g. sbatch --array=0-14 slurm/train_multimodal.slurm for seed 0 only)
#SBATCH --job-name=pavan_mm
#SBATCH --partition=gpu_student
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=0-44
#SBATCH --output=runs/slurm/mm-%A_%a.out
#SBATCH --error=runs/slurm/mm-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
source .venv/bin/activate
# Optionally set HF_HUB_OFFLINE=1 when the backbone is cached.

# variant = "branches fusion"
VARIANTS=("none concat" "where_when concat" "weather,knowledge concat" "weather,knowledge,where_when concat" "weather,knowledge,where_when gated")
SETTINGS=(random temporal spatial)
NV=${#VARIANTS[@]}; NS=${#SETTINGS[@]}
T=${SLURM_ARRAY_TASK_ID}
SEED=$(( T / (NV * NS) ))
SETTING=${SETTINGS[$(( (T / NV) % NS ))]}
read -r BRANCHES FUSION <<< "${VARIANTS[$(( T % NV ))]}"
echo "task=${T} setting=${SETTING} branches=${BRANCHES} fusion=${FUSION} seed=${SEED} node=$(hostname) start=$(date)"

python train_multimodal.py --setting "${SETTING}" --branches "${BRANCHES}" --fusion "${FUSION}" --seed "${SEED}"
echo "end=$(date)"
