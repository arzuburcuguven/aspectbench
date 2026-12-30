"""Analyse the H1 duration sweep. delta = lp_cont(in) - lp_cont(for).
correct = delta > 0 for accomplishments, delta < 0 for activities.

  python sweep_h1/analyse_sweep_h1.py sweep_h1/items_sweep_h1.csv final/scores_sweep_h1/*.csv --out results_sweep_h1

Writes:
  sweep_delta.csv      one row per model x frame x duration
  acc_by_unit.csv      % correct per model, class and unit
  acc_by_ratio.csv     % correct by sweep duration / the frame's own duration
  delta_by_model.png   class mean of delta by duration, band = middle 50% of the frames
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("items"); ap.add_argument("scores", nargs="+"); ap.add_argument("--out", default="results_sweep_h1")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
UNITS = ["second", "minute", "hour", "day", "week", "month", "year"]
COL = {"accomplishment": "#2B4C9B", "activity": "#C00000"}

items = pd.read_csv(a.items, keep_default_na=False)
keys = ["frame_id", "lemma", "cls", "dur", "dur_n", "dur_unit", "dur_sec", "own_dur", "own_sec"]
parts = []
for f in a.scores:
    s = pd.read_csv(f)
    d = items.merge(s[["sentence", "lp_cont"]].drop_duplicates("sentence"), on="sentence", how="left")
    if d.lp_cont.isna().any():
        raise SystemExit(f"{f}: {d.lp_cont.isna().sum()} of {len(d)} sentences have no score")
    w = d.pivot(index=keys, columns="prep", values="lp_cont").reset_index()
    w.insert(0, "model", os.path.basename(f)[:-4]); parts.append(w)
w = pd.concat(parts, ignore_index=True).rename(columns={"in": "lp_in", "for": "lp_for"})
w["delta"] = w.lp_in - w.lp_for
w["correct"] = np.where(w.cls == "accomplishment", w.delta > 0, w.delta < 0)
w.to_csv(f"{a.out}/sweep_delta.csv", index=False)

w["dur_unit"] = pd.Categorical(w.dur_unit, UNITS, ordered=True)
E = [0, 1e-3, 1e-2, .1, 1, 10, 100, 1000, np.inf]
L = ["<1/1000x", "1/1000-1/100x", "1/100-1/10x", "1/10-1x", "1-10x", "10-100x", "100-1000x", ">1000x"]
w["ratio"] = pd.cut(w.dur_sec / w.own_sec, E, labels=L, right=False)
for col, name in (("dur_unit", "unit"), ("ratio", "ratio")):
    t = (100 * w.pivot_table(index=["cls", "model"], columns=col, values="correct", observed=False)).round(1)
    t.to_csv(f"{a.out}/acc_by_{name}.csv"); print(f"\n% correct by {name}\n{t.to_string()}")

models = sorted(w.model.unique())
fig, axes = plt.subplots(len(models), 7, figsize=(13, 2.1 * len(models)), sharex="col", sharey="row", squeeze=False)
for i, m in enumerate(models):
    for j, u in enumerate(UNITS):
        ax = axes[i, j]; g = w[(w.model == m) & (w.dur_unit == u)]
        for cls, h in g.groupby("cls"):
            q = h.groupby("dur_n").delta
            ax.fill_between(q.mean().index, q.quantile(.25), q.quantile(.75), color=COL[cls], alpha=.15, lw=0)
            ax.plot(q.mean().index, q.mean(), color=COL[cls], lw=1.6, label=cls)
        ax.axhline(0, color="#555555", lw=.8); ax.spines[["top", "right"]].set_visible(False)
        if i == 0: ax.set_title(u + "s", fontsize=10)
    axes[i, 0].set_ylabel(m.replace("-Instruct", "").replace("DeepSeek-", "").replace("-2509", "") + "\nΔ", fontsize=8)
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False)
fig.suptitle("Δ = lp(in) − lp(for) by duration; above 0 = prefers in", x=.01, ha="left", fontsize=11)
fig.tight_layout(); fig.savefig(f"{a.out}/delta_by_model.png", dpi=160)
