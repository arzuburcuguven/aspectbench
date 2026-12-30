"""Δ and accuracy tables for H1.

    python analyse.py items_h1.csv scores/*.csv --out results/

Δ = lp(in) − lp(for), in nats; positive = model prefers "in".
correct = Δ > 0 where expect=in, Δ < 0 where expect=for (no prediction for degree / prog achievements).
gap  = mean Δ(accomplishments + achievements) − mean Δ(activities): the class effect, free of the overall in/for lean.
lean = midpoint of the two class means: the model's overall preference for in (>0) or for (<0).
Fortified frames (cues filled: up, all, whole, ...) are their own group: h1_acc_group.csv and the last table;
the other tables use non-fortified frames only.
"""
import argparse, os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("items")
ap.add_argument("scores", nargs="+")
ap.add_argument("--out", default="results")
ap.add_argument("--metric", default="lp", choices=["lp", "lp_cont"])
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

items = pd.read_csv(a.items, keep_default_na=False)
if "cues" not in items:
    items["cues"] = ""
# group: fortified = any explicit telicity cue (up, all, whole, ...); kept out of the telic/activity summaries
items["group"] = items.cls.map({"accomplishment": "telic", "achievement": "telic", "activity": "activity"}).fillna(items.cls)
items.loc[~items.cues.astype(str).str.strip().isin(["", "[]"]), "group"] = "fortified"
sc = pd.concat([pd.read_csv(p) for p in a.scores])
df = items.merge(sc, on="sentence", how="inner")
if df.empty:
    raise SystemExit("No sentence in the scores matches the items file.")
df["model"] = df["model"].str.split("/").str[-1]

keys = ["model", "frame_id", "lemma", "cls", "group", "form", "cond", "expect"]
w = df.pivot_table(index=keys, columns="prep", values=a.metric).reset_index()
w["delta"] = w["in"] - w["for"]
w["correct"] = float("nan")
w.loc[w.expect == "in", "correct"] = (w["delta"] > 0).astype(float)
w.loc[w.expect == "for", "correct"] = (w["delta"] < 0).astype(float)
w.to_csv(f"{a.out}/h1_delta.csv", index=False)


def summary(g):
    m = g.groupby("cls")["delta"].mean()
    tel = g[g.cls.isin(["accomplishment", "achievement"])]["delta"].mean()
    act = m.get("activity", float("nan"))
    return pd.Series({
        "n_pairs": len(g),
        "acc": g["correct"].mean(),
        "dTelic": tel, "dAct": act,
        "dAccomp": m.get("accomplishment", float("nan")), "dAchieve": m.get("achievement", float("nan")),
        "dDegree": m.get("degree", float("nan")),
        "gap": tel - act,
        "lean": (tel + act) / 2,
    })


acc_g = w.groupby(["model", "group", "form", "cond"]).agg(n_pairs=("correct", "size"), acc=("correct", "mean")).reset_index()
acc_g.to_csv(f"{a.out}/h1_acc_group.csv", index=False)
fort = w[w.group == "fortified"]
w = w[w.group != "fortified"]  # main summaries: non-fortified telic vs activity

tab = w.groupby(["model", "form", "cond"]).apply(summary, include_groups=False).reset_index()
tab.to_csv(f"{a.out}/h1_summary.csv", index=False)
byform = w.groupby(["model", "form"]).apply(summary, include_groups=False).reset_index()
byform.to_csv(f"{a.out}/h1_summary_form.csv", index=False)
frames = w[w.form == "past"].pivot_table(index=["lemma", "cls"], columns="model", values="delta", aggfunc="mean")
frames.to_csv(f"{a.out}/h1_frames.csv")

pd.set_option("display.width", 200)
fmt = lambda t: t.to_markdown(index=False, floatfmt=".2f")
print("## By model × form (all conditions)\n"); print(fmt(byform)); print()
print("## Past vs progressive gap, by condition\n")
print(tab.pivot_table(index=["model", "cond"], columns="form", values="gap").reset_index().to_markdown(index=False, floatfmt=".2f")); print()
print("## Accuracy by condition\n")
print(tab.pivot_table(index=["model", "cond"], columns="form", values="acc").reset_index().to_markdown(index=False, floatfmt=".2f")); print()
print("## Accuracy by group (telic / activity / fortified)\n")
print(acc_g.pivot_table(index=["model", "group", "cond"], columns="form", values="acc").reset_index().to_markdown(index=False, floatfmt=".2f")); print()
print(f"Fortified rows (pairs × models): {len(fort)}; only in the group table")
print(f"Files in {a.out}/: h1_delta.csv, h1_summary.csv, h1_summary_form.csv, h1_frames.csv, h1_acc_group.csv")