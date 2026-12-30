r"""RQ2: when a model gets the in/for test right for a predicate, does it also get the entailment right?

    python rq2_link.py results_study/h1_delta.csv scores_nli/*.csv

in/for right = the model prefers the expected adverbial in the plain past sentence (no decoy, adverbial at the end).
NLI right    = the model's answer is the expected label (Unknown for accomplishments, True for activities).

For each model and class it prints:
  frames               how many predicates
  in/for right         how many of them the model gets right on in/for
  NLI right | in/for right   NLI accuracy on the predicates it gets right on in/for
  NLI right | in/for wrong   NLI accuracy on the predicates it gets wrong on in/for
  gap                  the difference; a link between the two tests shows up as a positive gap
  p                    Fisher's exact test: how likely a gap this large is if the two tests are unrelated
"all models" pools the five models. The table is also saved as rq2_link.csv, and the accomplishment rows as a
LaTeX table, rq2_link.tex, for \input in the paper: per model, in/for accuracy and NLI accuracy on the accomplishments.
"""
import argparse, glob, math
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("delta", help="h1_delta.csv from analyse.py")
ap.add_argument("nli", nargs="+", help="score_nli.py output files")
ap.add_argument("--out", default="rq2_link.csv")
ap.add_argument("--tex", default="rq2_link.tex")
a = ap.parse_args()

short = lambda m: str(m).rstrip("/").split("/")[-1]   # meta-llama/Llama-3.1-8B-Instruct -> Llama-3.1-8B-Instruct

d = pd.read_csv(a.delta)
d = d[(d["form"] == "past") & (d["cond"] == "bare") & d["cls"].isin(["accomplishment", "activity"])]
if "group" in d:
    d = d[d["group"] != "fortified"]
d = d.assign(model=d["model"].map(short), inf=d["correct"].astype(bool))[["model", "lemma", "cls", "inf"]]

files = [f for pat in a.nli for f in glob.glob(pat)] or a.nli
n = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
n = n[n["cls"].isin(["accomplishment", "activity"])]
n = n.assign(model=n["model"].map(short), nli=n["correct"].astype(bool))[["model", "lemma", "cls", "nli"]]

df = d.merge(n, on=["model", "lemma", "cls"])
print(f"{len(df)} model x predicate pairs with both scores\n")


def fisher_p(a_, b_, c_, d_):
    r1, r2, c1 = a_ + b_, c_ + d_, a_ + c_
    p = lambda x: math.comb(c1, x) * math.comb(r1 + r2 - c1, r1 - x) / math.comb(r1 + r2, r1)
    obs = p(a_)
    return min(1.0, sum(p(x) for x in range(max(0, c1 - r2), min(c1, r1) + 1) if p(x) <= obs * (1 + 1e-9)))


def pct(x):
    return f"{100 * x.mean():.0f}%" if len(x) else "-"


rows, tex_rows = [], []
for cls in ["accomplishment", "activity"]:
    sub = df[df["cls"] == cls]
    for model, g in list(sub.groupby("model")) + [("all models", sub)]:
        right, wrong = g[g["inf"]], g[~g["inf"]]
        a_, b_ = int(right["nli"].sum()), int((~right["nli"]).sum())
        c_, d_ = int(wrong["nli"].sum()), int((~wrong["nli"]).sum())
        gap = (right["nli"].mean() - wrong["nli"].mean()) if len(right) and len(wrong) else None
        tex_rows.append((cls, model, len(g), len(right), a_, len(right), c_, len(wrong),
                         fisher_p(a_, b_, c_, d_) if len(right) and len(wrong) else None))
        rows.append({"class": cls, "model": model, "frames": len(g), "in/for right": len(right),
                     "NLI right | in/for right": pct(right["nli"]), "NLI right | in/for wrong": pct(wrong["nli"]),
                     "gap": f"{100 * gap:+.0f}" if gap is not None else "-",
                     "p": f"{fisher_p(a_, b_, c_, d_):.3f}" if len(right) and len(wrong) else "-"})

out = pd.DataFrame(rows)
out.to_csv(a.out, index=False)
pd.set_option("display.width", 200)
for cls in ["accomplishment", "activity"]:
    print(out[out["class"] == cls].drop(columns="class").to_string(index=False), "\n")
SHORT = {"Apertus-8B-Instruct-2509": "Apertus", "DeepSeek-R1-Distill-Qwen-7B": "DeepSeek",
         "Llama-3.1-8B-Instruct": "Llama", "Qwen2.5-7B-Instruct": "Qwen", "glm-4-9b-chat-hf": "GLM"}
acc = df[df["cls"] == "accomplishment"]
lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
         r"Model & \textit{in}/\textit{for} accuracy & NLI accuracy \\", r"\midrule"]
for model, g in acc.groupby("model"):
    lines.append(f"{SHORT.get(model, model)} & {100 * g['inf'].mean():.0f}\\% & {100 * g['nli'].mean():.0f}\\% \\\\")
lines += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Accuracy on the 50 accomplishments. \textit{In}/\textit{for}: correct if the model prefers "
          r"\textit{in} in the plain past sentence. NLI: correct if the model answers \textit{Unknown}.}",
          r"\label{tab:rq2}", r"\end{table}"]
open(a.tex, "w").write("\n".join(lines) + "\n")
print(f"saved: {a.out} and {a.tex}")