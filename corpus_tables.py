"""Numbers for the two corpus tables in the appendix and the verb sentence in the text.

  python corpus_tables.py --data final --corpus ngrams

Needs final/items_h1.csv, final/scores_scale/*.csv, ngrams/infini_frames.csv, ngrams/infini_durations.csv
"""
import argparse, glob, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="final"); ap.add_argument("--corpus", default="ngrams")
a = ap.parse_args()

# 1) model score per item: delta = lp_cont(in) - lp_cont(for), bare conditions
it = pd.read_csv(os.path.join(a.data, "items_h1.csv"), keep_default_na=False)
it = it[it.cond.isin(["bare", "bare_fr"])]
parts = []
for f in sorted(glob.glob(os.path.join(a.data, "scores_scale", "*.csv"))):
    d = it.merge(pd.read_csv(f)[["sentence", "lp_cont"]].drop_duplicates("sentence"), on="sentence", how="left")
    w = d.pivot(index=["lemma", "cls", "form", "cond"], columns="prep", values="lp_cont")
    parts.append((w["in"] - w["for"]).reset_index(name="delta").assign(model=os.path.basename(f)))
m = pd.concat(parts); m["pos"] = m.cond.map({"bare": "end", "bare_fr": "fronted"})
print(m.model.nunique(), "models")

# 2) corpus: log(in/for) of the verb (log_ratio) and of its duration at the end and fronted
v = pd.read_csv(os.path.join(a.corpus, "infini_frames.csv"))
dur = pd.read_csv(os.path.join(a.corpus, "infini_durations.csv")); dur = dur[~dur.dur.str.startswith("TOTAL")]
v = v.merge(dur.drop(columns="in_frames"), on="dur")
v["dur_end"], v["dur_fronted"] = np.log(v.in_final / v.for_final), np.log(v.in_initial / v.for_initial)
ok = v[v.n >= 20]

print("\nVerbs with >= 20 hits")
print(ok.groupby("cls").pct_in.agg(verbs="size", median="median", mostly_in=lambda s: (s > .5).sum()))

# 3) Spearman: mean delta over the models, one point per verb, within each class
print("\nSpearman rho (p)")
g = m.groupby(["lemma", "form", "pos"]).delta.mean().reset_index().merge(ok[["lemma", "cls", "log_ratio", "dur_end", "dur_fronted"]], on="lemma")
for (form, pos, cls), x in g.groupby(["form", "pos", "cls"]):
    r1, r2 = spearmanr(x.delta, x.log_ratio), spearmanr(x.delta, x["dur_" + pos])
    print(f"{form:5s} {pos:8s} {cls:15s} n={len(x)}  verb {r1[0]:5.2f} ({r1[1]:.3f})  duration {r2[0]:5.2f} ({r2[1]:.3f})")

# 4) share of "in" per time unit
unit = lambda s: s.str.split().str[-1].str.rstrip("s")
c = dur[dur.in_frames > 0].assign(unit=lambda x: unit(x.dur)).groupby("unit")[["in_final", "for_final", "in_initial", "for_initial"]].sum()
t = pd.DataFrame({"corpus end": c.in_final / (c.in_final + c.for_final), "corpus fronted": c.in_initial / (c.in_initial + c.for_initial)})
p = m[(m.cls == "accomplishment") & (m.form == "past")].merge(v[["lemma", "dur"]], on="lemma").assign(unit=lambda x: unit(x.dur), i=lambda x: x.delta > 0)
t = t.join(p.groupby(["unit", "pos"]).i.mean().unstack().add_prefix("models "))
print("\nShare of in (%)"); print((100 * t.loc[["minute", "hour", "day", "week", "month", "year"]]).round(0).astype(int))