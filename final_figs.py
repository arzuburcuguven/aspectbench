"""NLI, sweep and human figures for the paper. Style comes from paper_figs.py (keep both in h1pipe).

  python final_figs.py --data final --sweep-items sweep_h1/items_sweep_h1.csv --human results_prod.csv --out final/figs

Main text
  fig_nli                share of correct NLI answers of the chat models, per class
  fig_human              people and models (by size) on accomplishments: expected adverbial / equally natural / unexpected
Appendix
  fig_sweep_accomplishment, fig_sweep_activity   one small panel per verb: lp of the in and the for sentence
  fig_human_all          the same as fig_human for each of the 30 models
A figure is skipped if its input is not given. Settings are right below.
"""
import argparse, csv, glob, os, re
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from paper_figs import save

TAU = 0.5            # |delta| <= TAU counts as "equally natural" for a model
MIN_MINUTES = 2      # people who finish the 50 items faster than this are left out
BLUE, ORANGE, GREY = "#2f5f98", "#e08f3c", "#c4c4c4"
LINE = 0.25           # width of the white lines between bars, in points
GREEN = "#3a8a57"     # correct answers in fig_nli
FAMS = ["Qwen2.5", "Llama", "Apertus", "GLM-4", "R1-Distill"]
GROUPS = [("0.5–3B", 0, 4), ("7–9B", 4, 10), ("14–32B", 10, 40), ("70B", 40, 100)]
CONDS = [("bare", "Bare"), ("rc", "RC"), ("bare_fr", "Fronted")]          # conditions in the human study
FORMS = [("past", "Past (expected: $\\it{in}$)"), ("prog", "Progressive (expected: $\\it{for}$)")]
ANS = ["in", "eq", "for"]
EXP = {"past": ["in", "eq", "for"], "prog": ["for", "eq", "in"]}         # order of the segments: expected answer first
EXP_COL = ["#1a9850", "#d4d4d0", "#b2182b"]                               # green and red of the heatmap (paper_figs.CMAP)


def info(m):
    fam = ("R1-Distill" if "R1-Distill" in m else "Qwen2.5" if m.startswith("Qwen") else "Llama" if "Llama" in m
           else "Apertus" if "Apertus" in m else "GLM-4")
    b = float(re.search(r"(\d+\.?\d*)b(?=-|$)", m, re.I)[1])
    tuned = bool(re.search(r"Instruct|chat|R1-Distill|GLM-4-32B-0414", m))
    ver = re.search(r"Llama-(\d\.\d)", m)
    return dict(model=m, fam=FAMS.index(fam), size=b, tuned=tuned,
                label=f"{fam}{'-' + ver[1] if ver else ''} {b:g}B" + (" it" if tuned and fam != "R1-Distill" else ""))


def ordered(models):
    return pd.DataFrame([info(m) for m in models]).sort_values(["fam", "size", "tuned"]).reset_index(drop=True)


def blocks(o, gap):
    """y position per row, with a gap between families."""
    y, out = 0.0, []
    for i in range(len(o)):
        y += gap if i and o.fam[i] != o.fam[i - 1] else 0
        out.append(y); y += 1
    return out


def stack(ax, y, vals, cols, fs, low=8, h=1):
    x = 0
    for v, c in zip(vals, cols):
        ax.barh(y, v, left=x, height=h, color=c, edgecolor="white", linewidth=LINE)
        if v >= low:
            ax.text(x + v / 2, y + .03, f"{v:.0f}", ha="center", va="center", fontsize=fs, color="white" if c in EXP_COL[::2] else "#1d1d1b")
        x += v


def bare_axis(ax):
    ax.set_xlim(0, 100); ax.set_xticks([]); ax.tick_params(length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)


# ---------------------------------------------------------------- NLI
def fig_nli(folder, prompt, out):
    n = pd.concat([pd.read_csv(f, dtype={"pred": str, "expected": str}, keep_default_na=False).assign(model=os.path.basename(f)[:-4])
                   for f in sorted(glob.glob(os.path.join(folder, "*.csv")))], ignore_index=True)
    if "prompt" in n:
        n = n[n.prompt == prompt]
    n = n[n.cls != "check"]
    lab = ["True", "Unknown", "False", "none"]
    t = (100 * n.groupby(["model", "cls"]).pred.value_counts(normalize=True)).unstack(fill_value=0).reindex(columns=lab, fill_value=0)
    t.round(1).to_csv(os.path.join(out, "data_nli.csv"))
    o = ordered(n.model.unique()); y = blocks(o, 0.3)
    fig, axes = plt.subplots(1, 2, figsize=(3.03, 0.45 + 0.122 * (y[-1] + 1)), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, (c, right, title) in zip(axes, (("accomplishment", "Unknown", "Accomplishment\n(correct: Unknown)"), ("activity", "True", "Activity\n(correct: True)"))):
        for yy, m in zip(y, o.model):
            v = t.loc[(m, c), right]
            ax.barh(yy, 100, height=1, color="#ececec", edgecolor="white", linewidth=LINE)
            ax.barh(yy, v, height=1, color=GREEN, edgecolor="white", linewidth=LINE)
            inside = v >= 18
            ax.text(v - 2.5 if inside else v + 2.5, yy + .03, f"{v:.0f}", ha="right" if inside else "left", va="center",
                    fontsize=5.6, color="white" if inside else "#1d1d1b")
        bare_axis(ax); ax.set_title(title, fontsize=7, pad=3)
    axes[0].set_yticks(y, o.label, fontsize=6); axes[0].set_ylim(y[-1] + .5, -.5)
    fig.legend(handles=[Patch(color=GREEN, label="correct"), Patch(color="#ececec", label="wrong")], ncol=2, frameon=False,
               loc="lower center", bbox_to_anchor=(0.51, 0.97), fontsize=6.5, handlelength=1, handleheight=.8, columnspacing=1.2)
    save(fig, out, "fig_nli")


# ---------------------------------------------------------------- sweep, one panel per verb
def fig_sweep(folder, items, only, out):
    it = pd.read_csv(items, keep_default_na=False)
    files = [f for f in sorted(glob.glob(os.path.join(folder, "*.csv"))) if not only or only in f]
    s = pd.concat([it.merge(pd.read_csv(f)[["sentence", "lp_cont"]].drop_duplicates("sentence"), on="sentence", how="left") for f in files])
    if s.lp_cont.isna().any():
        raise SystemExit("sweep: some sentences have no score")
    s = s.groupby(["cls", "lemma", "dur_unit", "dur_sec", "own_sec", "prep"]).lp_cont.mean().reset_index()
    lo, hi = s.lp_cont.quantile([.0005, .9995]); pad = .04 * (hi - lo)
    ticks = [(1, "1s"), (60, "1m"), (3600, "1h"), (86400, "1d"), (365.25 * 86400, "1y")]
    col = {"in": "#1b7f6b", "for": "#d97706"}
    for cls in ("accomplishment", "activity"):
        d = s[s.cls == cls]; verbs = sorted(d.lemma.unique()); nr = -(-len(verbs) // 5)
        fig, axes = plt.subplots(nr, 5, figsize=(6.3, 0.83 * nr + .25), sharex=True, sharey=True, gridspec_kw={"wspace": .06, "hspace": .34})
        for ax, v in zip(axes.flat, verbs):
            g = d[d.lemma == v]
            ax.axvline(g.own_sec.iloc[0], color="#b5b5b5", lw=.7, ls=(0, (2, 1.5)), zorder=0)
            for (p, u), q in g.groupby(["prep", "dur_unit"]):
                ax.plot(q.dur_sec, q.lp_cont, color=col[p], lw=.55, solid_joinstyle="round")
            ax.set_title(v, fontsize=7, loc="left", pad=2.5, style="italic", x=.015)
        for ax in axes.flat[len(verbs):]:
            ax.set_visible(False)
        a0 = axes.flat[0]; a0.set_xscale("log"); a0.set_ylim(lo - pad, hi + pad); a0.set_yticks([-30, -20, -10])
        for ax in axes.flat:
            ax.set_xticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=5.3); ax.minorticks_off(); ax.tick_params(length=1.5, width=.5, pad=1.5, labelsize=5.3)
        fig.supylabel("log-probability of the adverbial", fontsize=7, x=.065)
        fig.legend(handles=[Line2D([], [], color=col["in"], lw=1.2, label="in"), Line2D([], [], color=col["for"], lw=1.2, label="for"),
                            Line2D([], [], color="#b5b5b5", lw=1, ls=(0, (2, 1.5)), label="duration used in the main items")],
                   ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.5, .885 + .0004 * nr), fontsize=7)
        save(fig, out, f"fig_sweep_{cls}")
    print(f"    sweep: {'mean of ' if len(files) > 1 else ''}{', '.join(os.path.basename(f)[:-4] for f in files)}")


# ---------------------------------------------------------------- people vs models
def read_people(path):
    """Raw PCIbex results -> one row per answer. in/for/eq is the option the person chose."""
    subs = []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("# Results on"):
            subs.append([])
        elif line and line[0] != "#" and subs:
            subs[-1].append(next(csv.reader([line])))
    rows, kept = [], 0
    for i, sub in enumerate(subs, 1):
        off = int(any(r[9] == "_Header_" for r in sub))              # later versions have an extra 'code' column
        t = [int(r[11]) for r in sub if r[9] == "_Trial_"]; minutes = (max(t) - min(t)) / 60000
        native = [r[10] for r in sub if r[8] == "native"]
        if minutes < MIN_MINUTES or "No" in native:
            print(f"    people: submission {i} left out ({minutes:.1f} min, native: {native})"); continue
        kept += 1
        for r in sub:
            if r[5] == "trial" and r[8] == "answer" and r[9] == "Selection":
                first = r[13 + off]; lemma, form, cond, pos = r[16 + off:20 + off]
                ch = {"E": "eq", "A": first}.get(r[10], "for" if first == "in" else "in")
                rows.append((i, lemma, form, cond.lower() + ("_fr" if pos.startswith("f") else ""), ch))
    print(f"    people: {kept} of {len(subs)} submissions used")
    return pd.DataFrame(rows, columns=["person", "lemma", "form", "cond", "ch"]), kept


def read_models(folder, items):
    it = pd.read_csv(items, keep_default_na=False)
    it = it[(it.cls == "accomplishment") & it.cond.isin([c for c, _ in CONDS])]
    out = []
    for f in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        d = it.merge(pd.read_csv(f)[["sentence", "lp_cont"]].drop_duplicates("sentence"), on="sentence", how="left")
        w = d.pivot(index=["lemma", "form", "cond"], columns="prep", values="lp_cont").reset_index()
        delta = w["in"] - w["for"]
        w["ch"] = np.where(delta > TAU, "in", np.where(delta < -TAU, "for", "eq")); w["model"] = os.path.basename(f)[:-4]
        out.append(w)
    return pd.concat(out, ignore_index=True)


def shares(d, by=()):
    k = list(by) + ["form", "cond"]
    return (100 * d.groupby(k).ch.value_counts(normalize=True)).unstack(fill_value=0).reindex(columns=ANS, fill_value=0)


def ans_legend(fig, y, x=.5):
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(EXP_COL, ("expected", "equally natural", "unexpected"))], ncol=3, frameon=False, loc="lower center",
               bbox_to_anchor=(x, y), fontsize=7, handlelength=1, handleheight=.8)


def fig_human(people, n, models, out):
    P, M = shares(people), shares(models, ["model"])
    inf = ordered(models.model.unique()).set_index("model")
    M.join(inf[["label"]]).round(1).to_csv(os.path.join(out, "data_human_models.csv")); P.round(1).to_csv(os.path.join(out, "data_human_people.csv"))
    rows = [(f"People ({n})", P)]
    for g, lo, hi in GROUPS:
        ms = inf[(inf["size"] > lo) & (inf["size"] < hi)].index
        rows.append((f"{g} ({len(ms)})", M[M.index.get_level_values("model").isin(ms)].groupby(["form", "cond"]).mean()))
    LCONDS = [("bare", "Bare"), ("rc", "RC"), ("bare_fr", "Fronted")]
    blues = ["#8db4dc", "#5b92cb", "#2b66ab", "#123a63"]                     # small to large models
    fig, axes = plt.subplots(1, 2, figsize=(3.03, 1.75), sharey=True, gridspec_kw={"wspace": .08})
    for ax, (form, _), title in zip(axes, FORMS, ("Past (expected: $\\it{in}$)", "Progressive (expected: $\\it{for}$)")):
        get = lambda T: [T.loc[(form, c)][EXP[form][0]] for c, _ in LCONDS]
        for (l, T), col, mk in zip(rows[1:], blues, "osD^"):
            ax.plot(range(3), get(T), color=col, lw=1, marker=mk, ms=3, mec="white", mew=.4, label=l)
        v = get(rows[0][1])
        ax.plot(range(3), v, color="k", lw=1.8, marker="o", ms=4.2, mec="white", mew=.4, label=rows[0][0], zorder=5)
        for x, y in enumerate(v):
            below = form == "past" and x == 0                                # the models lie just above this point
            ax.annotate(f"{y:.0f}", (x, y), xytext=(0, -5 if below else 4.5), textcoords="offset points", ha="center", va="top" if below else "bottom",
                        fontsize=6.5, fontweight="bold", zorder=6)
        ax.set_title(title, fontsize=7, pad=4); ax.set_xticks(range(3), [n for _, n in LCONDS], fontsize=6.5); ax.set_xlim(-.35, 2.35)
        ax.set_ylim(20, 102); ax.set_yticks(range(20, 101, 20)); ax.tick_params(labelsize=6.5, length=0, pad=2)
        ax.grid(axis="y", color="#e2e2e2", lw=.5); ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("Expected answer (%)", fontsize=7)
    h, l = axes[0].get_legend_handles_labels(); h, l = h[-1:] + h[:-1], l[-1:] + l[:-1]
    fig.legend(h, l, ncol=5, frameon=False, fontsize=5.8, loc="lower center", bbox_to_anchor=(.5, .97), handlelength=1.3, handletextpad=.3, columnspacing=.7)
    save(fig, out, "fig_human")
    # appendix: every model
    o = inf.reset_index(); y = [v + 1.3 for v in blocks(o, .3)]
    fig, axes = plt.subplots(1, 6, figsize=(6.3, .4 + .125 * (y[-1] + 1)), sharey=True, gridspec_kw={"wspace": .05})
    for k, (form, cond) in enumerate([(f, c) for f, _ in FORMS for c, _ in CONDS]):
        ax = axes[k]
        stack(ax, 0, P.loc[(form, cond)][EXP[form]], EXP_COL, 4.8, low=11)
        for yy, m in zip(y, o.model):
            stack(ax, yy, M.loc[(m, form, cond)][EXP[form]], EXP_COL, 4.8, low=11)
        bare_axis(ax); ax.set_title(dict(CONDS)[cond], fontsize=7, pad=2, color="#444444")
    for k, (_, t) in zip((1, 4), FORMS):
        axes[k].annotate(t, (.5, 1), xycoords="axes fraction", xytext=(0, 13), textcoords="offset points", ha="center", fontsize=8)
    axes[0].set_yticks([0] + y, [f"People ({n})"] + list(o.label), fontsize=6); axes[0].set_ylim(y[-1] + .5, -.5)
    ans_legend(fig, .94)
    save(fig, out, "fig_human_all")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="final", help="folder with items_h1.csv and the scores_* folders")
    ap.add_argument("--sweep-items", default="sweep_h1/items_sweep_h1.csv")
    ap.add_argument("--sweep-model", default="", help="draw one model only, e.g. Llama; default: mean of all sweep models")
    ap.add_argument("--human", help="raw results file from PCIbex")
    ap.add_argument("--nli", default="scores_nli_gen", help="scores_nli_gen (generated answers) or scores_nli_scale (log-probabilities)")
    ap.add_argument("--prompt", default="ours", choices=["ours", "ma"])
    ap.add_argument("--out", default="final/figs")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); D = lambda x: os.path.join(a.data, x)
    if os.path.isdir(D(a.nli)):
        fig_nli(D(a.nli), a.prompt, a.out)
    if os.path.isdir(D("scores_sweep_h1")) and os.path.exists(a.sweep_items):
        fig_sweep(D("scores_sweep_h1"), a.sweep_items, a.sweep_model, a.out)
    if a.human:
        people, n = read_people(a.human)
        fig_human(people, n, read_models(D("scores_scale"), D("items_h1.csv")), a.out)


if __name__ == "__main__":
    main()