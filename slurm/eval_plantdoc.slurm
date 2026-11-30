#!/bin/bash
# Evaluate all baseline seeds on the PlantDoc sets (whole images, and leaf crops if prepared).
# Submit from the repository root:   sbatch slurm/eval_plantdoc.slurm
#SBATCH --job-name=pavan_eval_plantdoc
#SBATCH --partition=gpu_student
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=runs/slurm/eval_plantdoc-%j.out
#SBATCH --error=runs/slurm/eval_plantdoc-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
source .venv/bin/activate

for name in cls leaf; do
    csv=data/splits/plantdoc_${name}.csv
    [ -f "$csv" ] || continue
    echo "===== plantdoc_${name} ====="
    python evaluate.py --runs runs/effnetv2s_baseline_seed* \
        --csv "$csv" --image-root data/external --name "plantdoc_${name}"
done
