"""Paper figures for the study items: in/for (Part 1), entailment (Part 2) and the link between them.

    python analyse.py items_study.csv scores_study/*.csv --out results_study      # if not done yet
    python paper_figs.py --delta results_study/h1_delta.csv --nli "scores_nli/*.csv" --out figs

Writes to figs/ (PDF for LaTeX, PNG to look at):
  fig_conditions     in/for accuracy per model and condition (accomplishment/activity x past/progressive)
  fig_delta_class    mean in/for preference (delta, 95% CI) per model and class, plain sentences with the
                     adverbial at the end, past vs progressive
  fig_nli_answers    share of True / Unknown / False answers per model and class
  fig_link           per frame: in/for delta (plain past) against the entailment answer (log p Unknown - log p True)
  table_link.tex     accomplishments: does a correct in/for answer go with a correct entailment answer?
  data_*.csv         the numbers behind each figure
Sizes follow the ACL template: one column = 3.03 in, two columns = 6.3 in.
Needs pandas, numpy, matplotlib, scipy.
"""
import argparse, glob, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.cm import ScalarMappable
from scipy.stats import spearmanr, fisher_exact

# ---------------------------------------------------------------- names and order (edit here)
MODELS = {  # name in the score files -> label in the figures; figures follow this order
    "Llama-3.1-8B-Instruct": "Llama-3.1-8B",
    "Qwen2.5-7B-Instruct": "Qwen2.5-7B",
    "glm-4-9b-chat-hf": "GLM-4-9B",
    "DeepSeek-R1-Distill-Qwen-7B": "DeepSeek-R1-7B",
    "Apertus-8B-Instruct-2509": "Apertus-8B",
}
CLASSES = {"activity": "Activity", "telic": "Accomplishment", }      # h1_delta.csv 'group' -> label
NLI_CLASS = {"accomplishment": "telic", "activity": "activity"}    # scores_nli 'cls' -> group
CONDS = [("bare", "Bare"), ("in_pp", "in-PP"), ("for_pp", "for-PP"), ("rc", "RC")]
FORMS = {"past": "past", "prog": "progressive"}
COL = {"telic": "#2f5f98", "activity": "#e08f3c"}                   # class colours
ANS_COL = {"True": "#e08f3c", "Unknown": "#2f5f98", "False": "#a3a3a3"}
COL_W, TEXT_W = 3.03, 6.3                                           # ACL column / text width, inches

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "TeX Gyre Termes", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})

# heatmap colour: 0 red, 50 still red, 75 grey, 100 green (interpolated in OKLab)
def _lin(c):
    c = np.asarray(c, float); return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def _gam(c):
    c = np.clip(c, 0, 1); return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
def _oklab(h):
    r, g, b = _lin([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    l, m, s = np.cbrt([0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
                       0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
                       0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b])
    return np.array([0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
                     1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
                     0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s])
def _rgb(lab):
    L, A, B = lab
    l, m, s = (L + 0.3963377774 * A + 0.2158037573 * B) ** 3, (L - 0.1055613458 * A - 0.0638541728 * B) ** 3, \
              (L - 0.0894841775 * A - 1.2914855480 * B) ** 3
    return _gam([4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
                 -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
                 -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s])
def _ramp(stops):
    labs = [_oklab(h) for _, h in stops]; out = []
    for x in np.linspace(0, 1, 256):
        i = max(k for k in range(len(stops) - 1) if stops[k][0] <= x) if x < 1 else len(stops) - 2
        t = (x - stops[i][0]) / (stops[i + 1][0] - stops[i][0])
        out.append(_rgb((1 - t) * labs[i] + t * labs[i + 1]))
    return ListedColormap(out)
CMAP = _ramp([(0.0, "#b2182b"), (0.5, "#de5b4b"), (0.75, "#e8e8e4"), (1.0, "#1a9850")])
NORM = Normalize(0, 100)
def ink(c):
    r, g, b = _lin(c[:3]); L = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if 1.05 / (L + 0.05) > (L + 0.05) / 0.0644 else "#1d1d1b"


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  {name}.pdf")


def model_order(names):
    known = [m for m in MODELS if m in set(names)]
    return known + sorted(set(names) - set(known))


# ---------------------------------------------------------------- data
def load_delta(path):
    d = pd.read_csv(path)
    d = d[d.group.isin(CLASSES)].copy()                       # fortified frames out
    d["model"] = d.model.astype(str).str.split("/").str[-1]
    d["position"] = np.where(d.cond.astype(str).str.endswith("_fr"), "front", "end")
    d["cond"] = d.cond.astype(str).str.replace(r"_fr$", "", regex=True)
    d["correct"] = d.correct.astype(float)
    return d


def load_nli(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    # read answers as text: a file whose answers are all "True" would otherwise be read as booleans
    n = pd.concat([pd.read_csv(f, dtype={"pred": str, "expected": str}) for f in files], ignore_index=True)
    n["model"] = n.model.astype(str).str.split("/").str[-1]
    n = n[n.cls.isin(NLI_CLASS)].copy()
    n["group"] = n.cls.map(NLI_CLASS)
    n["logodds_unknown"] = n.lp_Unknown - n.lp_True           # > 0: Unknown preferred over True
    return n


# ---------------------------------------------------------------- figure 1: accuracy per condition
def fig_conditions(d, out):
    models = model_order(d.model.unique())
    acc = (d.groupby(["model", "group", "form", "position", "cond"]).correct.mean() * 100).rename("acc").reset_index()
    acc.to_csv(os.path.join(out, "data_conditions.csv"), index=False)
    gap = 0.3
    edges = [0, 1, 2, 3, 4, 4 + gap, 5 + gap, 6 + gap, 7 + gap, 8 + gap]
    cols = [("end", c) for c, _ in CONDS] + [None] + [("front", c) for c, _ in CONDS]
    xc = [(edges[k] + edges[k + 1]) / 2 for k in range(len(cols))]
    fig = plt.figure(figsize=(TEXT_W, 0.95 + 2 * (0.22 * len(models) + 0.55)))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.04], wspace=0.06, hspace=0.5)
    for r, grp in enumerate(CLASSES):
        for c, form in enumerate(FORMS):
            ax = fig.add_subplot(gs[r, c])
            sub = acc[(acc.group == grp) & (acc.form == form)].set_index(["model", "position", "cond"]).acc
            M = np.array([[sub.get((m, col[0], col[1]), np.nan) if col else np.nan for col in cols] for m in models])
            ax.pcolormesh(edges, np.arange(len(models) + 1), np.ma.masked_invalid(M), cmap=CMAP, norm=NORM,
                          edgecolors="white", linewidth=1.2)
            ax.set_xlim(0, edges[-1]); ax.set_ylim(len(models), 0)
            for i in range(len(models)):
                for k in range(len(cols)):
                    if not np.isnan(M[i, k]):
                        ax.text(xc[k], i + .5, f"{M[i, k]:.0f}", ha="center", va="center", fontsize=6.5,
                                color=ink(CMAP(NORM(M[i, k]))))
            ax.set_xticks([x for x, col in zip(xc, cols) if col], [n for _, n in CONDS] * 2, fontsize=6.5)
            ax.set_yticks(np.arange(len(models)) + .5, [MODELS.get(m, m) for m in models] if c == 0 else [])
            ax.tick_params(length=0, pad=2)
            for sp in ax.spines.values():
                sp.set_visible(False)
            for x, lab in ((2, "Adverbial at end"), (6 + gap, "Adverbial fronted")):
                ax.text(x, -0.1, lab, ha="center", va="bottom", fontsize=6.5, color="#444444")
            expected = "in" if (form == "past" and grp == "telic") else "for"
            ax.set_title(f"{CLASSES[grp]}, {FORMS[form]} (expected: $\\it{{{expected}}}$)", pad=11)
    cax = fig.add_subplot(gs[:, 2])
    cb = fig.colorbar(ScalarMappable(NORM, CMAP), cax=cax, ticks=[0, 25, 50, 75, 100])
    cb.outline.set_visible(False); cax.tick_params(length=0, labelsize=6.5)
    cb.set_label("Accuracy (%)", fontsize=7)
    save(fig, out, "fig_conditions")


# ---------------------------------------------------------------- figure 2: delta by class
def fig_delta_class(d, out, cond="bare", position="end"):
    models = model_order(d.model.unique())
    s = d[(d.cond == cond) & (d.position == position)]
    g = s.groupby(["model", "group", "form"]).delta.agg(["mean", "std", "count"]).reset_index()
    g["ci"] = 1.96 * g["std"] / np.sqrt(g["count"])
    g.to_csv(os.path.join(out, "data_delta_class.csv"), index=False)
    lim = np.ceil(np.nanmax(np.abs(np.r_[g["mean"] - g.ci, g["mean"] + g.ci])) + 0.5)
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 0.3 + 0.27 * len(models) + 0.55), sharey=True)
    y = np.arange(len(models))
    for ax, form in zip(axes, FORMS):
        ax.axvline(0, color="#999999", lw=0.6, zorder=0)
        for j, (grp, mk) in enumerate((("telic", "o"), ("activity", "s"))):
            sub = g[(g.form == form) & (g.group == grp)].set_index("model").reindex(models)
            ax.errorbar(sub["mean"], y + (j - 0.5) * 0.28, xerr=sub.ci, fmt=mk, ms=3.2, color=COL[grp],
                        elinewidth=0.8, capsize=0, label=CLASSES[grp])
        ax.set_xlim(-lim, lim); ax.set_title(FORMS[form].capitalize())
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
    axes[0].set_yticks(y, [MODELS.get(m, m) for m in models]); axes[0].set_ylim(len(models) - 0.5, -0.5)
    axes[0].legend(loc="lower center", bbox_to_anchor=(1.0, 1.1), ncol=2, frameon=False, handletextpad=0.3,
                   columnspacing=1.0, borderaxespad=0)
    fig.supxlabel("$\\Delta$ = log p($\\it{in}$) $-$ log p($\\it{for}$)", fontsize=8, y=-0.08)
    save(fig, out, "fig_delta_class")


# ---------------------------------------------------------------- figure 3: entailment answers
def fig_nli_answers(n, out):
    models = model_order(n.model.unique())
    labels = ["True", "Unknown", "False"]
    sh = (n.groupby(["model", "group"]).pred.value_counts(normalize=True).unstack(fill_value=0)
            .reindex(columns=labels, fill_value=0) * 100).reset_index()
    sh.to_csv(os.path.join(out, "data_nli_answers.csv"), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 0.35 + 0.24 * len(models) + 0.5), sharey=True)
    y = np.arange(len(models))
    for ax, grp in zip(axes, CLASSES):
        sub = sh[sh.group == grp].set_index("model").reindex(models).fillna(0)
        left = np.zeros(len(models))
        for lab in labels:
            v = sub[lab].to_numpy()
            ax.barh(y, v, left=left, height=0.68, color=ANS_COL[lab], edgecolor="white", linewidth=0.6, label=lab)
            for yi, (l0, vi) in enumerate(zip(left, v)):
                if vi >= 12:
                    ax.text(l0 + vi / 2, yi, f"{vi:.0f}", ha="center", va="center", fontsize=6,
                            color=ink(matplotlib.colors.to_rgb(ANS_COL[lab])))
            left += v
        expected = "Unknown" if grp == "telic" else "True"
        ax.set_title(f"{CLASSES[grp]}\n(expected: {expected})", linespacing=1.1)
        ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100]); ax.set_xlabel("% of items")
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [MODELS.get(m, m) for m in models]); axes[0].set_ylim(len(models) - 0.5, -0.5)
    axes[0].legend(loc="lower center", bbox_to_anchor=(1.03, 1.3), ncol=3, frameon=False, handlelength=1.0,
                   handletextpad=0.3, columnspacing=1.0, borderaxespad=0)
    save(fig, out, "fig_nli_answers")


# ---------------------------------------------------------------- figure 4 + table: link
def link_data(d, n, cond="bare", position="end"):
    mp = d[(d.form == "past") & (d.cond == cond) & (d.position == position)][["model", "lemma", "group", "delta", "correct"]]
    m = mp.merge(n[["model", "lemma", "pred", "correct", "logodds_unknown"]], on=["model", "lemma"],
                 suffixes=("_mp", "_nli"))
    return m


def fig_link(m, out):
    models = model_order(m.model.unique())
    m.to_csv(os.path.join(out, "data_link.csv"), index=False)
    fig, axes = plt.subplots(1, len(models), figsize=(TEXT_W, 1.75), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    xl = np.nanmax(np.abs(m.delta)) * 1.05; yl = np.nanmax(np.abs(m.logodds_unknown)) * 1.05
    for ax, mod in zip(axes, models):
        s = m[m.model == mod]
        ax.axhline(0, color="#999999", lw=0.6, zorder=0); ax.axvline(0, color="#999999", lw=0.6, zorder=0)
        for grp, mk in (("activity", "s"), ("telic", "o")):
            t = s[s.group == grp]
            ax.scatter(t.delta, t.logodds_unknown, s=7, marker=mk, color=COL[grp], alpha=0.8, lw=0,
                       label=CLASSES[grp])
        t = s[s.group == "telic"]
        rho = spearmanr(t.delta, t.logodds_unknown)[0] if t.logodds_unknown.nunique() > 1 else np.nan
        ax.text(0.03, 0.97, f"$\\rho$ = {rho:.2f}" if np.isfinite(rho) else "$\\rho$ = n/a", transform=ax.transAxes,
                ha="left", va="top", fontsize=6.5, color=COL["telic"])
        ax.set_title(MODELS.get(mod, mod)); ax.set_xlim(-xl, xl); ax.set_ylim(-yl, yl)
        ax.set_xlabel("in/for $\\Delta$ (past)")
    axes[0].set_ylabel("log p(Unknown) $-$ log p(True)")
    axes[-1].legend(loc="lower right", bbox_to_anchor=(1.0, 1.13), ncol=2, frameon=False, handletextpad=0.2,
                    borderaxespad=0, markerscale=1.4)
    save(fig, out, "fig_link")


def table_link(m, out):
    rows = []
    for mod in model_order(m.model.unique()):
        t = m[(m.model == mod) & (m.group == "telic")]
        a = int(((t.correct_mp == 1) & (t.correct_nli == 1)).sum()); b = int(((t.correct_mp == 1) & (t.correct_nli == 0)).sum())
        c = int(((t.correct_mp == 0) & (t.correct_nli == 1)).sum()); dd = int(((t.correct_mp == 0) & (t.correct_nli == 0)).sum())
        orr = ((a + .5) * (dd + .5)) / ((b + .5) * (c + .5)); se = np.sqrt(1 / (a + .5) + 1 / (b + .5) + 1 / (c + .5) + 1 / (dd + .5))
        p = fisher_exact([[a, b], [c, dd]])[1]
        rho = spearmanr(t.delta, t.logodds_unknown) if t.logodds_unknown.nunique() > 1 else None
        rows.append(dict(model=MODELS.get(mod, mod), n=len(t), mp_acc=(a + b) / len(t), nli_acc=(a + c) / len(t),
                         nli_if_mp_right=a / (a + b) if a + b else np.nan, nli_if_mp_wrong=c / (c + dd) if c + dd else np.nan,
                         odds_ratio=orr, or_lo=np.exp(np.log(orr) - 1.96 * se), or_hi=np.exp(np.log(orr) + 1.96 * se),
                         fisher_p=p, rho=rho[0] if rho is not None else np.nan, rho_p=rho[1] if rho is not None else np.nan))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "data_table_link.csv"), index=False)
    f = lambda v, k=2: "--" if pd.isna(v) else f"{v:.{k}f}"
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Model & in/for & Entailment & \multicolumn{2}{c}{Entailment correct when in/for is} & OR [95\% CI] & $\rho$ \\",
             r"\cmidrule(lr){4-5}", r" & acc. & acc. & right & wrong & & \\", r"\midrule"]
    for r in t.itertuples():
        lines.append(f"{r.model} & {f(r.mp_acc)} & {f(r.nli_acc)} & {f(r.nli_if_mp_right)} & {f(r.nli_if_mp_wrong)} & "
                     f"{f(r.odds_ratio)} [{f(r.or_lo)}, {f(r.or_hi)}] & {f(r.rho)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "table_link.tex"), "w").write("\n".join(lines) + "\n")
    print("  table_link.tex")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", default="results_study/h1_delta.csv", help="h1_delta.csv from analyse.py")
    ap.add_argument("--nli", default="scores_nli/*.csv", help="score_nli.py outputs (glob, in quotes)")
    ap.add_argument("--out", default="figs")
    ap.add_argument("--link-cond", default="bare", choices=[c for c, _ in CONDS],
                    help="in/for condition used for the link (past, adverbial at the end)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = load_delta(a.delta)
    n = load_nli(a.nli)
    print(f"in/for: {d.model.nunique()} models, {d.lemma.nunique()} frames")
    fig_conditions(d, a.out)
    fig_delta_class(d, a.out)
    if n is None:
        print(f"No files match {a.nli}: entailment figures skipped.")
        return
    missing = sorted(set(d.model) - set(n.model))
    print(f"entailment: {n.model.nunique()} models" + (f" (no entailment scores for {', '.join(missing)})" if missing else ""))
    fig_nli_answers(n, a.out)
    m = link_data(d, n, a.link_cond)
    fig_link(m, a.out)
    t = table_link(m, a.out)
    print("\nAccomplishments, in/for (past, " + a.link_cond + ", end) vs entailment:")
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main()