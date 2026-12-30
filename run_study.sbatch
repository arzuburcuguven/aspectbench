#!/bin/bash
#SBATCH --job-name=aspect_study
#SBATCH --output=logs/study/%A_%a.out
#SBATCH --error=logs/study/%A_%a.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --array=0-4
#
# Prolific-study sentences: in/for pairs (score.py) and entailment items (score_nli.py).
# One task per model in models_h1.txt. Submit FROM ~/aspect:
#   cd ~/aspect && mkdir -p logs/study && sbatch run_study.sbatch
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate childes
export HF_HOME=$HOME/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
cd ~/aspect
mkdir -p logs/study scores_study scores_nli

for f in models_h1.txt items_study.csv nli_items.csv score.py score_nli.py; do
  [ -f "$f" ] || { echo "Missing ~/aspect/$f" >&2; exit 1; }
done
mapfile -t MODELS < <(grep -v '^\s*#' models_h1.txt | grep -v '^\s*$')
if [ "$SLURM_ARRAY_TASK_ID" -ge "${#MODELS[@]}" ]; then
  echo "Task $SLURM_ARRAY_TASK_ID >= ${#MODELS[@]} models, nothing to do." >&2; exit 1
fi
M=${MODELS[$SLURM_ARRAY_TASK_ID]}
TAG=$(basename "$M")

# R1 distills open their reply with a thinking block; close it so the answer is scored right after.
PREFIX=""
case "$M" in *R1-Distill*) PREFIX='</think>\n\n' ;; esac

echo "Task $SLURM_ARRAY_TASK_ID: $M"
echo "Started: $(date)  Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv

python score.py items_study.csv --model "$M" --out "scores_study/${TAG}.csv" --batch 32
python score_nli.py nli_items.csv --model "$M" --out "scores_nli/${TAG}.csv" --assistant-prefix "$PREFIX"

echo "Finished: $(date)"
