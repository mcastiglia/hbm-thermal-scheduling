#!/bin/bash
#SBATCH --job-name=hbm-ablation
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=ablation-%j.log

# Submit from the repository root with the simulation's Python environment active.
# Example: sbatch scripts/run_ablation.slurm --epochs 1 --epoch-cycles 1000
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this runfile with sbatch from the repository root}"
if [[ ! -f scripts/run_ablation.py ]]; then
    printf 'Submit this runfile from the repository root.\n' >&2
    exit 1
fi

python_bin=${PYTHON:-build/venv/bin/python}
if [[ -z ${PYTHON:-} && ! -x $python_bin ]]; then
    python_bin=python3
fi
workers=${SLURM_CPUS_PER_TASK:-1}
output="results/ablation_results_${SLURM_JOB_ID:?}.csv"

# Each worker runs one simulation, so keep numerical libraries single-threaded.
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1

exec "$python_bin" -u scripts/run_ablation.py --output "$output" "$@" --jobs "$workers"
