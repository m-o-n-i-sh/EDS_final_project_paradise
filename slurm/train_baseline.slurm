#!/bin/bash
# Image-only baseline, 3 seeds as a job array (one GPU slice per seed).
# Submit from the repository root:   sbatch slurm/train_baseline.slurm
#SBATCH --job-name=pavan_baseline
#SBATCH --partition=gpu_student
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-2
#SBATCH --output=runs/slurm/baseline-%A_%a.out
#SBATCH --error=runs/slurm/baseline-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
source .venv/bin/activate
# Optionally set HF_HUB_OFFLINE=1 when the backbone is cached.

echo "job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} node=$(hostname) start=$(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python train.py --config configs/baseline.yaml --set seed=${SLURM_ARRAY_TASK_ID}

echo "end=$(date)"
