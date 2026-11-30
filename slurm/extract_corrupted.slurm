#!/bin/bash
# Image-model predictions on degraded val/test photos: 9 stage-1 runs x 5 corruptions x 3 severities.
# Submit from the repository root:   sbatch slurm/extract_corrupted.slurm
#SBATCH --job-name=pavan_corrupt
#SBATCH --partition=gpu_student
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=runs/slurm/corrupt-%j.out
#SBATCH --error=runs/slurm/corrupt-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
source .venv/bin/activate
echo "node=$(hostname) start=$(date)"
for setting in random temporal spatial; do
  for seed in 0 1 2; do
    run=runs/inat_image_${setting}_seed${seed}
    for c in blur lowres dark noise jpeg; do
      for s in 1 2 3; do
        [ -f "${run}/features_${c}_s${s}.npz" ] && continue
        python extract_features.py --run "$run" --setting "$setting" --corruption "$c" --severity "$s"
      done
    done
  done
done
echo "end=$(date)"
