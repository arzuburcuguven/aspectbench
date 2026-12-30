#!/bin/bash
#SBATCH --job-name=aspect_sweep_h1
#SBATCH --output=logs/sweep_h1/%A_%a.out
#SBATCH --error=logs/sweep_h1/%A_%a.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --partition=NLPNorth
#SBATCH --nodelist=cn11
#SBATCH --gres=gpu:1
#SBATCH --array=0-4
#
# One task per model in sweep_h1/models_sweep.txt. Submit FROM ~/aspect (logs go to ./logs/sweep_h1):
#   cd ~/aspect && mkdir -p logs/sweep_h1 && sbatch sweep_h1/run_sweep_h1.sbatch
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate childes
export HF_HOME=$HOME/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
cd ~/aspect
mkdir -p logs/sweep_h1 scores_sweep_h1

for f in sweep_h1/models_sweep.txt sweep_h1/items_sweep_h1.csv score.py; do
  [ -f "$f" ] || { echo "Missing ~/aspect/$f" >&2; exit 1; }
done
mapfile -t MODELS < <(grep -v '^\s*#' sweep_h1/models_sweep.txt | grep -v '^\s*$')
if [ "$SLURM_ARRAY_TASK_ID" -ge "${#MODELS[@]}" ]; then
  echo "Task $SLURM_ARRAY_TASK_ID >= ${#MODELS[@]} models, nothing to do." >&2; exit 1
fi
M=${MODELS[$SLURM_ARRAY_TASK_ID]}
TAG=$(basename "$M")

echo "Task $SLURM_ARRAY_TASK_ID: $M"
echo "Started: $(date)  Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv

python score.py sweep_h1/items_sweep_h1.csv --model "$M" --out "scores_sweep_h1/${TAG}.csv" --batch 32

echo "Finished: $(date)"
