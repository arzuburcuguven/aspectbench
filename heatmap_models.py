"""Heatmaps of in/for accuracy for all models. Same colours and layout as fig_conditions in paper_figs.py.

  python heatmap_models.py final/items_h1.csv final/scores_scale --out final/figs

  fig_heatmap_size   main text: mean accuracy per model size group
  fig_heatmap_all    appendix: every model, grouped by family
Put this next to paper_figs.py (it takes the style from there).
"""
import argparse, glob, os, re
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from paper_figs import CMAP, NORM, ink, save

ap = argparse.ArgumentParser()
ap.add_argument("items"); ap.add_argument("scores"); ap.add_argument("--out", default="figs")
ap.add_argument("--all", action="store_true", help=argparse.SUPPRESS)  # no longer needed, both are always drawn
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

CLASSES = {"activity": "Activity", "accomplishment": "Accomplishment"}   # top to bottom
FORMS = {"past": "past", "prog": "progressive"}
CONDS = [("bare", "Bare"), ("in_pp", "in-PP"), ("for_pp", "for-PP"), ("rc", "RC")]
FAMS = ["Qwen2.5", "Llama", "Apertus", "GLM-4", "R1-Distill"]
GROUPS = [("0.5–3B", 0, 4), ("7–9B", 4, 10), ("14–32B", 10, 40), ("70B", 40, 100)]

LINE = 0.25           # width of the white lines between cells, in points


def info(m):
    fam = ("R1-Distill" if "R1-Distill" in m else "Qwen2.5" if m.startswith("Qwen") else "Llama" if "Llama" in m
           else "Apertus" if "Apertus" in m else "GLM-4")
    b = float(re.search(r"(\d+\.?\d*)b(?=-|$)", m, re.I)[1])
    tuned = bool(re.search(r"Instruct|chat|R1-Distill|GLM-4-32B-0414", m))
    ver = re.search(r"Llama-(\d\.\d)", m)
    return fam, b, tuned, f"{fam}{'-' + ver[1] if ver else ''} {b:g}B" + (" it" if tuned and fam != "R1-Distill" else "")


it = pd.read_csv(a.items, keep_default_na=False)
parts = []
for f in sorted(glob.glob(os.path.join(a.scores, "*.csv"))):
    m = os.path.basename(f)[:-4]
    d = it.merge(pd.read_csv(f)[["sentence", "lp_cont"]].drop_duplicates("sentence"), on="sentence", how="left")
    if d.lp_cont.isna().any():
        raise SystemExit(f"{m}: {d.lp_cont.isna().sum()} sentences without a score")
    w = d.pivot(index=["frame_id", "cls", "form", "cond"], columns="prep", values="lp_cont").reset_index()
    w["model"] = m; w["fam"], w["size"], w["tuned"], w["label"] = info(m); parts.append(w)
w = pd.concat(parts, ignore_index=True)
w["delta"] = w["in"] - w["for"]
w["acc"] = 100.0 * np.where((w.cls == "accomplishment") & (w.form == "past"), w.delta > 0, w.delta < 0)
w["pos"] = np.where(w.cond.str.endswith("_fr"), "front", "end"); w["cond"] = w.cond.str.replace("_fr", "", regex=False)
acc = w.groupby(["model", "fam", "size", "tuned", "label", "cls", "form", "pos", "cond"]).acc.mean().reset_index()
acc.to_csv(os.path.join(a.out, "data_heatmap_all.csv"), index=False)
print(acc.model.nunique(), "models")


def draw(tab, rows, name, row_h, fs, breaks=()):
    """tab: index (row, cls, form, pos, cond) -> accuracy; breaks: rows that start a new block."""
    gap, ygap = 0.15, 0.3
    cols = [("end", c) for c, _ in CONDS] + [("front", c) for c, _ in CONDS]
    x0 = [k + (gap if k > 3 else 0) for k in range(8)]
    y0, y = [], 0.0
    for i in range(len(rows)):
        y += ygap if i in breaks else 0; y0.append(y); y += 1
    h = row_h * y                          # height of one panel in inches; 0.5 in between the two rows
    fig = plt.figure(figsize=(6.3, (2 * h + 0.5) / 0.77))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.04], wspace=0.06, hspace=0.5 / h)
    for r, cls in enumerate(CLASSES):
        for c, form in enumerate(FORMS):
            ax = fig.add_subplot(gs[r, c])
            for i, row in enumerate(rows):
                for k, (pos, cond) in enumerate(cols):
                    v = tab[(row, cls, form, pos, cond)]
                    ax.add_patch(plt.Rectangle((x0[k], y0[i]), 1, 1, fc=CMAP(NORM(v)), ec="white", lw=LINE))
                    ax.text(x0[k] + .5, y0[i] + .53, f"{v:.0f}", ha="center", va="center", fontsize=fs, color=ink(CMAP(NORM(v))))
            ax.set_xlim(0, 8 + gap); ax.set_ylim(y, 0)
            ax.set_xticks([x + .5 for x in x0], [n for _, n in CONDS] * 2, fontsize=6.5)
            ax.set_yticks([v + .5 for v in y0], rows if c == 0 else [""] * len(rows), fontsize=max(fs + .4, 6))
            ax.tick_params(length=0, pad=2)
            for s in ax.spines.values():
                s.set_visible(False)
            for x, t in ((2, "Adverbial at end"), (6 + gap, "Adverbial fronted")):
                ax.annotate(t, (x, 0), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=6.5, color="#444444")
            exp = "in" if (cls, form) == ("accomplishment", "past") else "for"
            ax.set_title(f"{CLASSES[cls]}, {FORMS[form]} (expected: $\\it{{{exp}}}$)", pad=12)
    cax = fig.add_subplot(gs[:, 2])
    cb = fig.colorbar(ScalarMappable(NORM, CMAP), cax=cax, ticks=[0, 25, 50, 75, 100])
    cb.outline.set_visible(False); cax.tick_params(length=0, labelsize=6.5); cb.set_label("Accuracy (%)", fontsize=7)
    save(fig, a.out, name)


key = ["cls", "form", "pos", "cond"]
# main text: size groups
acc["group"] = ""
for n, lo, hi in GROUPS:
    k = (acc["size"] > lo) & (acc["size"] < hi)
    acc.loc[k, "group"] = f"{n} ({acc[k].model.nunique()})"
g = acc.groupby(["group"] + key).acc.mean()
rows = [r for n, _, _ in GROUPS for r in acc.group.unique() if r.startswith(n + " ")]
avg = f"Average ({acc.model.nunique()})"                                  # mean over the models, not over the size groups
tab = {**g.to_dict(), **{(avg, *k): v for k, v in acc.groupby(key).acc.mean().items()}}
draw(tab, rows + [avg], "fig_heatmap_size", 0.165, 6.5, breaks={len(rows)})
# appendix: all models
o = acc.drop_duplicates("model").assign(f=lambda x: x.fam.map(FAMS.index)).sort_values(["f", "size", "tuned"]).reset_index(drop=True)
starts = {i for i in range(1, len(o)) if o.fam[i] != o.fam[i - 1]}
draw(acc.set_index(["label"] + key).acc.to_dict(), list(o.label), "fig_heatmap_all", 0.098, 5.4, breaks=starts)