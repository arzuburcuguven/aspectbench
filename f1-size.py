"""Macro-F1 on the in/for pairs by model size. Circle: base, triangle: instruction-tuned. Colour: family.

  python f1_size.py --data final --out final/figs

All 1,600 pairs. Expected "in": accomplishments in the past (400 pairs); expected "for": all others (1,200).
Macro-F1 = mean of F1(in) and F1(for). Writes fig_f1_size and data_f1.csv. Needs paper_figs.py and final_figs.py.
"""
import argparse, glob, os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr
from paper_figs import save
from final_figs import ordered, FAMS

COL = dict(zip(FAMS, ["#2f5f98", "#c8553d", "#3a8a57", "#8a5a9e", "#222222"]))     # Qwen2.5, Llama, Apertus, GLM-4, R1-Distill

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="final"); ap.add_argument("--out", default="final/figs")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

it = pd.read_csv(os.path.join(a.data, "items_h1.csv"), keep_default_na=False); r = {}
for f in sorted(glob.glob(os.path.join(a.data, "scores_scale", "*.csv"))):
    d = it.merge(pd.read_csv(f)[["sentence", "lp_cont"]].drop_duplicates("sentence"), on="sentence", how="left")
    w = d.pivot(index=["cls", "lemma", "form", "cond"], columns="prep", values="lp_cont").reset_index()
    assert len(w) == 1600 and w[["in", "for"]].notna().all().all(), f
    gold = (w.cls == "accomplishment") & (w.form == "past"); pred = w["in"] > w["for"]
    f1 = lambda g, p: 200 * (g & p).sum() / (g.sum() + p.sum())
    r[os.path.basename(f)[:-4]] = dict(accuracy=100 * (gold == pred).mean(), f1_in=f1(gold, pred), f1_for=f1(~gold, ~pred))
r = pd.DataFrame(r).T; r["macro_f1"] = (r.f1_in + r.f1_for) / 2
o = ordered(r.index).set_index("model").join(r); o["family"] = [FAMS[i] for i in o.fam]
o.round(1).to_csv(os.path.join(a.out, "data_f1.csv")); g = ~o.index.str.contains("R1-Distill")

base, tuned = o[~o.tuned].set_index(["family", "size"]), o[o.tuned & g].set_index(["family", "size"])
diff = (tuned.macro_f1 - base.macro_f1).dropna()
print("mean macro-F1: base %.1f, instruction-tuned %.1f, R1 distills %.1f" % (base.macro_f1.mean(), tuned.macro_f1.mean(), o[~g].macro_f1.mean()))
print("tuned minus base, %d pairs: mean %+.1f, higher after tuning in %d" % (len(diff), diff.mean(), (diff > 0).sum())); print(diff.round(1).to_string())
for n, x in (("base", o[~o.tuned]), ("tuned incl. R1", o[o.tuned]), ("all", o)):
    print("size vs macro-F1, %-15s n=%d rho=%.2f p=%.4f" % (n, len(x), *spearmanr(x["size"], x.macro_f1)))

SHIFT = {"Qwen2.5": .95, "Llama": 1.0, "Apertus": 1.07, "GLM-4": 1.07, "R1-Distill": 1.0}          # small sideways shift so that points do not overlap
X = lambda fam, s: s * SHIFT[fam] if s >= 7 else s * (1.08 if fam == "R1-Distill" else 1)
fig, ax = plt.subplots(figsize=(3.03, 2.15))
ax.axhline(50 * 2 * 1200 / (1600 + 1200), color="#9a9a9a", lw=.7, ls=(0, (4, 2)), zorder=0)      # always "for": F1(in) = 0, F1(for) = 85.7
ax.text(75, 43.6, "always $\\it{for}$", fontsize=6, ha="right", va="bottom", color="#555555")
for (fam, s), b in base.iterrows():                                                                  # thin line: same model before and after tuning
    ax.plot([X(fam, s)] * 2, [b.macro_f1, tuned.macro_f1[(fam, s)]], color=COL[fam], lw=.6, alpha=.6, zorder=1)
for t, m, sz in ((False, "o", 15), (True, "^", 19)):
    x = o[o.tuned == t]; ax.scatter([X(f, s) for f, s in zip(x.family, x["size"])], x.macro_f1, marker=m, s=sz, c=[COL[f] for f in x.family], edgecolor="white", linewidth=.35, zorder=3)
ax.set_xscale("log"); ax.set_xlim(.4, 90); ax.set_ylim(40, 78); ax.set_xticks([.5, 1, 3, 8, 14, 32, 70], ["0.5", "1", "3", "8", "14", "32", "70"]); ax.minorticks_off()
ax.tick_params(labelsize=7, length=2); ax.set_xlabel("Parameters (billions, log scale)", fontsize=7.5); ax.set_ylabel("Macro-F1 (%)", fontsize=7.5)
h = [Line2D([], [], marker="s", ls="", ms=4, color=COL[f], label=f) for f in FAMS]
fig.legend(handles=h, ncol=5, frameon=False, fontsize=6, loc="lower center", bbox_to_anchor=(.5, .95), handletextpad=0, columnspacing=.6)
fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=4, color="#666666", label="base"), Line2D([], [], marker="^", ls="", ms=4.4, color="#666666", label="instruction-tuned")],
           ncol=2, frameon=False, fontsize=6, loc="lower center", bbox_to_anchor=(.5, .885), handletextpad=0, columnspacing=1)
save(fig, a.out, "fig_f1_size")