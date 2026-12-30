"""Do the models fail on the same frames?

Usage:
  python shared_failures.py results/h1_delta.csv --out results/shared
  python shared_failures.py results/h1_delta.csv --out results/shared --cond bare

Reads h1_delta.csv (one row per pair). Keeps past tense, non-fronted, non-fortified rows,
averages delta per frame x model (or uses one condition with --cond), and calls a frame
failed for a model when delta has the wrong sign (telic: delta <= 0, activity: delta >= 0).

Writes to --out:
  fail_matrix.csv      frame x model: 1 = failed, plus class, n_models_failed
  delta_matrix.csv     frame x model mean delta
  fail_counts.csv      how many frames are failed by 0..K models, observed vs expected if independent
  pairwise.csv         model pairs: Cohen's kappa on failures, Spearman r on delta (within class)
  fail_heatmap.png     the failure matrix, frames sorted by class and number of models failing
and prints a short summary, including the frames every model fails.
"""
import argparse, itertools, os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ap = argparse.ArgumentParser()
ap.add_argument("delta_csv")
ap.add_argument("--out", default="results/shared")
ap.add_argument("--cond", default=None, help="use one condition only (e.g. bare); default: mean over non-fronted conditions")
ap.add_argument("--frame-col", default=None, help="column naming the frame; auto-detected if omitted")
a = ap.parse_args()

d = pd.read_csv(a.delta_csv)
fcol = a.frame_col or next((c for c in ("frame", "lemma", "frame_id", "fid", "id") if c in d.columns), None)
need = {"model", "form", "group", "cond", "delta"}
if fcol is None or not need <= set(d.columns):
    sys.exit(f"Columns found: {list(d.columns)}\nNeed {sorted(need)} plus a frame column (pass --frame-col).")

d = d[(d.form == "past") & (d.group.isin(["telic", "activity"])) & ~d.cond.astype(str).str.endswith("_fr")]
if a.cond:
    d = d[d.cond == a.cond]
if d.empty:
    sys.exit(f"No rows left after filtering. Conditions available: {sorted(pd.read_csv(a.delta_csv).cond.unique())}")

delta = d.pivot_table(index=[fcol, "group"], columns="model", values="delta", aggfunc="mean")
delta = delta.dropna()  # frames scored by every model only
models = list(delta.columns)
grp = delta.index.get_level_values("group")
sign = np.where(grp == "telic", 1, -1)[:, None]
fail = (delta.values * sign <= 0).astype(int)
fail = pd.DataFrame(fail, index=delta.index, columns=models)
fail["n_models_failed"] = fail[models].sum(axis=1)

os.makedirs(a.out, exist_ok=True)
fail.sort_values(["group", "n_models_failed"], ascending=[True, False]).to_csv(f"{a.out}/fail_matrix.csv")
delta.round(4).to_csv(f"{a.out}/delta_matrix.csv")

# observed vs expected count distribution (independent errors, each model's own error rate per class)
K = len(models)
rows = []
for g in ["telic", "activity", "all"]:
    sub = fail if g == "all" else fail[fail.index.get_level_values("group") == g]
    if sub.empty:
        continue
    obs = np.bincount(sub.n_models_failed, minlength=K + 1)
    exp = np.zeros(K + 1)
    for gg, s2 in (sub.groupby(level="group") if g == "all" else [(g, sub)]):
        p = s2[models].mean().values
        dist = np.array([1.0])
        for pi in p:  # Poisson-binomial by convolution
            dist = np.convolve(dist, [1 - pi, pi])
        exp += dist * len(s2)
    for k in range(K + 1):
        rows.append({"group": g, "n_models_failed": k, "observed": int(obs[k]), "expected_if_independent": round(exp[k], 1)})
counts = pd.DataFrame(rows)
counts.to_csv(f"{a.out}/fail_counts.csv", index=False)

def kappa(x, y):
    po = (x == y).mean()
    pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return np.nan if pe == 1 else (po - pe) / (1 - pe)

pair_rows = []
for m1, m2 in itertools.combinations(models, 2):
    r = {"model_1": m1, "model_2": m2, "kappa_fail": round(kappa(fail[m1].values, fail[m2].values), 3)}
    for g in ["telic", "activity"]:
        s = delta[delta.index.get_level_values("group") == g]
        r[f"spearman_delta_{g}"] = round(spearmanr(s[m1], s[m2]).statistic, 3) if len(s) > 2 else np.nan
    pair_rows.append(r)
pairs = pd.DataFrame(pair_rows)
pairs.to_csv(f"{a.out}/pairwise.csv", index=False)

# Fleiss' kappa over all models
n = K
P = ((fail.n_models_failed ** 2 + (n - fail.n_models_failed) ** 2) - n) / (n * (n - 1))
pbar = fail[models].values.mean()
Pe = pbar ** 2 + (1 - pbar) ** 2
fleiss = (P.mean() - Pe) / (1 - Pe) if Pe < 1 else np.nan

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f2 = fail.sort_values(["group", "n_models_failed"], ascending=[False, False])
    fig, ax = plt.subplots(figsize=(1.2 * K + 3, 0.18 * len(f2) + 1.5))
    ax.imshow(f2[models].values, aspect="auto", cmap="Greys", vmin=0, vmax=1.4)
    ax.set_xticks(range(K), [m.split("/")[-1] for m in models], rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(f2)), [f"{fr} ({g[0].upper()})" for fr, g in f2.index], fontsize=6)
    ax.set_title("Failed frames (dark) per model; T = telic, A = activity", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(f"{a.out}/fail_heatmap.png", dpi=200)
except ImportError:
    print("matplotlib not installed; skipped the heatmap")

print(f"{len(fail)} frames x {K} models | condition: {a.cond or 'mean over non-fronted conditions'}")
print("\nError rate per model and class:")
print(fail.groupby(level="group")[models].mean().round(2).T.to_string())
print(f"\nFleiss' kappa on failures (all models): {fleiss:.3f}")
print("\nFrames failed by k models, observed vs expected if errors were independent:")
print(counts.pivot(index="n_models_failed", columns="group", values=["observed", "expected_if_independent"]).to_string())
allfail = fail[fail.n_models_failed == K]
print(f"\nFailed by all {K} models ({len(allfail)}):")
for g in ["telic", "activity"]:
    fr = [f for f, gg in allfail.index if gg == g]
    print(f"  {g}: {', '.join(fr) if fr else '-'}")
print("\nPairwise agreement:")
print(pairs.to_string(index=False))
print(f"\nTables and heatmap in {a.out}/")