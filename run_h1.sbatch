#!/bin/bash
#SBATCH --job-name=aspect_h1
#SBATCH --output=logs/h1/%A_%a.out
#SBATCH --error=logs/h1/%A_%a.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --array=0-4
#
# Main H1 eval. One task per model in models_h1.txt. Submit FROM ~/aspect (logs go to ./logs/h1):
#   cd ~/aspect && mkdir -p logs/h1 && sbatch run_h1.sbatch
# Add --nodelist=... at submit time if you need a specific node.
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate childes
export HF_HOME=$HOME/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
cd ~/aspect
mkdir -p logs/h1 scores_h1

for f in models_h1.txt items_h1.csv score.py; do
  [ -f "$f" ] || { echo "Missing ~/aspect/$f" >&2; exit 1; }
done
mapfile -t MODELS < <(grep -v '^\s*#' models_h1.txt | grep -v '^\s*$')
if [ "$SLURM_ARRAY_TASK_ID" -ge "${#MODELS[@]}" ]; then
  echo "Task $SLURM_ARRAY_TASK_ID >= ${#MODELS[@]} models, nothing to do." >&2; exit 1
fi
M=${MODELS[$SLURM_ARRAY_TASK_ID]}
TAG=$(basename "$M")

echo "Task $SLURM_ARRAY_TASK_ID: $M"
echo "Started: $(date)  Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv

python score.py items_h1.csv --model "$M" --out "scores_h1/${TAG}.csv" --batch 32

echo "Finished: $(date)"
