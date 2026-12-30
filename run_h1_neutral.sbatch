#!/bin/bash
#SBATCH --job-name=aspect_h1_neutral
#SBATCH --output=logs/h1_neutral/%A_%a.out
#SBATCH --error=logs/h1_neutral/%A_%a.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --array=0-4
#
# Main H1 eval. One task per model in models_h1.txt. Submit FROM ~/aspect (logs go to ./logs/h1_neutral):
#   cd ~/aspect && mkdir -p logs/h1_neutral && sbatch run_h1.sbatch
# Add --nodelist=... at submit time if you need a specific node.
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate childes
export HF_HOME=$HOME/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
cd ~/aspect
mkdir -p logs/h1_neutral scores_h1_neutral

for f in models_h1.txt items_h1_neutral.csv score.py; do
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

python score.py items_h1_neutral.csv --model "$M" --out "scores_h1_neutral/${TAG}.csv" --batch 32

echo "Finished: $(date)"
