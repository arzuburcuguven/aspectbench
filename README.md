# H1 in/for pipeline

1. **Export** from the notebook: Frames → filter Hypothesis = H1 → Python export → save as `frames_h1.py`.
2. **Items** (local or HPC):
   `python make_items.py frames_h1.py --hyp H1 --out items_h1.csv --fronted`
   Check the WARN lines (empty -ing forms, durations starting with "in").
3. **Copy to HPC**: `make_items.py score.py analyse.py models.txt run_h1.sbatch items_h1.csv`
4. **Env once**: `python -m venv ~/venvs/aspect && source ~/venvs/aspect/bin/activate && python -m pip install torch transformers accelerate pandas tabulate`
   Gated models (Llama, Gemma): accept the licence on Hugging Face, then `huggingface-cli login`.
5. **Run**: edit `--partition`, `module load` and `--array=0-(N-1)` in `run_h1.sbatch`, then
   `mkdir -p logs scores && sbatch run_h1.sbatch`
6. **Analyse**: `python analyse.py items_h1.csv scores/*.csv --out results`
   (`--metric lp_cont` uses only the critical region; Δ is the same up to tokenisation.)

Outputs: `results/h1_delta.csv` (one row per pair), `h1_summary.csv` (model × form × cond),
`h1_summary_form.csv` (model × form), `h1_frames.csv` (frame × model Δ, past only).

## Prolific study sentences

The study's sentences (100 frames, 1,600 in/for pairs, 100 entailment items) come from the study folder
`aspect_pilot/stimuli/`, so the models score exactly what participants see.

1. **Items**: `python study_items.py ../aspect_pilot/stimuli/mp_pairs.csv --out items_study.csv`
   (already done; redo only if the study sentences change). Copy `aspect_pilot/stimuli/nli_items.csv` here too.
2. **Copy to HPC**: `items_study.csv nli_items.csv score_nli.py run_study.sbatch` (plus `score.py models_h1.txt` if not there).
3. **Run**: `cd ~/aspect && mkdir -p logs/study && sbatch run_study.sbatch`
   Each model task runs `score.py` on the in/for pairs (`scores_study/`) and `score_nli.py` on the entailment items (`scores_nli/`).
4. **Analyse in/for**: `python analyse.py items_study.csv scores_study/*.csv --out results_study`
5. **Entailment**: each `scores_nli/*.csv` has, per item, log p of True / False / Unknown as the first word of the reply
   (prompt = the participants' instructions and question), the predicted answer, 3-way and yes/no correctness.
   The summary by class is at the end of the job's `.out` log.
