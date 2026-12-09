#!/usr/bin/env bash
#SBATCH --job-name=geodesic-validation
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=120
#SBATCH --gpus=2
#SBATCH --time=09:00:00
#SBATCH --output=slurm-%j.log
# Add your site's account/partition/constraint if required.
set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the package directory}"
srun --cpu-bind=none "${TASK_PYTHON:-python}" -u night_run.py --cpus 120 --gpus 0 1 --hours 8 --out "${NIGHT_OUT:-night_results}" "$@"
