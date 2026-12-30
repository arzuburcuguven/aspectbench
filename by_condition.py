"""Accuracy, Fleiss' kappa and Zipf-vs-delta by condition.

Usage:  python by_condition.py results/h1_delta.csv --out results/by_condition

Reads h1_delta.csv (one row per pair: frame, model, form, group, cond, delta; fronted
conditions end in "_fr"). Fortified frames are left out. Expected answer: past telic -> "in"
(delta > 0); past activity and every progressive item -> "for" (delta < 0). A pair is wrong when
delta has the wrong sign.
Writes acc_by_condition.csv, fleiss_by_condition.csv, zipf_by_condition.csv and prints them.
"""
import argparse, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from wordfreq import zipf_frequency as zf

ap = argparse.ArgumentParser()
ap.add_argument("delta_csv"); ap.add_argument("--out", default="results/by_condition")
ap.add_argument("--frame-col", default=None)
a = ap.parse_args()
d = pd.read_csv(a.delta_csv)
fcol = a.frame_col or next((c for c in ("frame", "lemma", "frame_id", "id") if c in d.columns), None)
if fcol is None: sys.exit(f"No frame column in {list(d.columns)}; pass --frame-col")
d = d[d.group.isin(["telic", "activity"])].rename(columns={fcol: "frame"})
d["pos"] = np.where(d.cond.astype(str).str.endswith("_fr"), "front", "end")
d["cond"] = d.cond.astype(str).str.replace(r"_fr$", "", regex=True)
d["expect_in"] = (d.form == "past") & (d.group == "telic")
d["fail"] = np.where(d.expect_in, d.delta <= 0, d.delta >= 0).astype(int)
head = d.frame.astype(str).str.split().map(lambda w: w[-1] if w[0] == "get" else w[0])
d["zipf"] = head.map(lambda w: zf(w, "en"))
os.makedirs(a.out, exist_ok=True)
pd.set_option("display.width", 200)

acc = (1 - d.groupby(["form", "pos", "cond", "group"]).fail.mean()).unstack("group").round(3)
print("Accuracy by condition (mean over models):\n" + acc.to_string())
acc.to_csv(f"{a.out}/acc_by_condition.csv")

def fleiss(m):
    if m.size == 0: return np.nan
    n = m.shape[1]; k = m.sum(1); P = (k**2 + (n - k)**2 - n) / (n * (n - 1)); p = m.mean()
    Pe = p**2 + (1 - p)**2
    return (P.mean() - Pe) / (1 - Pe) if Pe < 1 else np.nan

def fmat(s):
    w = s.groupby(["frame", "expect_in", "model"]).delta.mean().unstack("model").dropna()
    sign = np.where(w.index.get_level_values("expect_in"), 1, -1)[:, None]
    return (w.values * sign <= 0).astype(int)

rows = []
for (form, pos, cond), s in d.groupby(["form", "pos", "cond"]):
    m = fmat(s)
    rows.append(dict(form=form, pos=pos, cond=cond, kappa_all=fleiss(m),
                     kappa_telic=fleiss(fmat(s[s.group == "telic"])),
                     kappa_activity=fleiss(fmat(s[s.group == "activity"])),
                     n_failed_by_all=int((m.sum(1) == m.shape[1]).sum())))
fk = pd.DataFrame(rows).round(3)
print("\nFleiss' kappa by condition (kappa_all mixes in the class difference in error rates;"
      " the within-class columns measure frame-level agreement):\n" + fk.to_string(index=False))
fk.to_csv(f"{a.out}/fleiss_by_condition.csv", index=False)

rows = []
for (form, pos, cond, group), s in d.groupby(["form", "pos", "cond", "group"]):
    m = s.groupby("frame").agg(delta=("delta", "mean"), fail=("fail", "mean"), zipf=("zipf", "first"))
    r1, r2 = spearmanr(m.zipf, m.delta), spearmanr(m.zipf, m.fail)
    rows.append(dict(form=form, pos=pos, cond=cond, group=group, n=len(m),
                     rho_delta=r1.statistic, p_delta=r1.pvalue, rho_failrate=r2.statistic, p_fail=r2.pvalue))
zr = pd.DataFrame(rows).round(3)
print("\nZipf vs mean delta and fail rate across models (Spearman, per frame):\n" + zr.to_string(index=False))
zr.to_csv(f"{a.out}/zipf_by_condition.csv", index=False)