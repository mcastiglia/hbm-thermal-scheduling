#!/bin/bash
#SBATCH --job-name=hbm-thermal-study
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=hbm-thermal-study-%j.log

# Submit from the repository root after building the native driver.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this file with sbatch from the repository root}"

python_bin=${PYTHON:-build/venv/bin/python}
if [[ -z ${PYTHON:-} && ! -x $python_bin ]]; then
    python_bin=python3
fi
workers=${SLURM_CPUS_PER_TASK:-1}
output="results/thermal_study_${SLURM_JOB_ID:?}"
seed=${TRACE_SEED:-1}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1

trace_count=100000
sustained_epochs=500
sustained_ticks=400000
sustained_thermal_scale=500
fixed_requests=50000
fixed_epochs=500
fixed_ticks=250000
power_args=()
case "${1:-}" in
    '') ;;
    --smoke)
        trace_count=250
        sustained_epochs=2
        sustained_ticks=1000
        sustained_thermal_scale=1
        fixed_requests=100
        fixed_epochs=20
        fixed_ticks=1000
        ;;
    --fast)
        trace_count=10000
        sustained_epochs=10
        sustained_ticks=50000
        sustained_thermal_scale=1
        fixed_requests=2000
        fixed_epochs=20
        fixed_ticks=50000
        power_args=(--power-model legacy)
        ;;
    *)
        printf 'Usage: sbatch scripts/run_thermal_study.slurm [--smoke|--fast]\n' >&2
        exit 2
        ;;
esac

"$python_bin" -u scripts/gen_traces.py --seed "$seed" --count "$trace_count" --outdir "$output/traces"
traces=("$output/traces/stream.trace" "$output/traces/gups.trace" "$output/traces/llm_kvcache.trace")
common=(--jobs "$workers" --hotspot-temp 78 "${power_args[@]}" --traces "${traces[@]}")

# Matched physical duration for temperature and sustained-bandwidth comparisons.
"$python_bin" -u scripts/run_ablation.py "${common[@]}" --mode sustained \
    --epochs "$sustained_epochs" --epoch-cycles "$sustained_ticks" \
    --thermal-scale "$sustained_thermal_scale" --output "$output/sustained.csv"
"$python_bin" -u scripts/plot_results.py "$output/sustained.csv" --output-dir "$output/sustained"

# Matched completed work for tail latency, energy per byte, and EDP.
"$python_bin" -u scripts/run_ablation.py "${common[@]}" --mode fixed-work \
    --request-limit "$fixed_requests" --epochs "$fixed_epochs" --epoch-cycles "$fixed_ticks" \
    --output "$output/fixed_work.csv"
"$python_bin" -u scripts/plot_results.py "$output/fixed_work.csv" --output-dir "$output/fixed_work"
