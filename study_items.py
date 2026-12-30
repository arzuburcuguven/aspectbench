"""Turn the Prolific study's in/for pairs into an items file for score.py and analyse.py.

    python study_items.py mp_pairs.csv --out items_study.csv

mp_pairs.csv comes from the study folder (aspect_pilot/stimuli/). Every sentence is copied
unchanged, so the models score exactly what participants see. Columns follow make_items.py:
frame_id, lemma, cls, cues, form, cond, prep, expect, crit, sentence.
"""
import argparse, csv

ap = argparse.ArgumentParser()
ap.add_argument("pairs")
ap.add_argument("--out", default="items_study.csv")
a = ap.parse_args()

COND = {"bare": "bare", "inPP": "in_pp", "forPP": "for_pp", "RC": "rc"}
rows = list(csv.DictReader(open(a.pairs, encoding="utf-8")))
order = list(dict.fromkeys(r["lemma"] for r in rows))  # frame order as in the study
out = []
for r in rows:
    fid = f"{order.index(r['lemma']):03d}_{r['lemma']}"
    fr = r["position"] == "front"
    cond = COND[r["variant"]] + ("_fr" if fr else "")
    for prep, s in (("in", r["in_sentence"]), ("for", r["for_sentence"])):
        crit = 0 if fr else s.rfind(f" {prep} {r['dur']}") + 1
        if not fr and crit == 0:
            raise SystemExit(f"duration PP not found: {s}")
        out.append(dict(frame_id=fid, lemma=r["lemma"], cls=r["cls"], cues="", form=r["tense"], cond=cond,
                        prep=prep, expect=r["expected"], crit=crit, sentence=s))
with open(a.out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print(f"{len(out)} sentences ({len(rows)} pairs, {len(order)} frames) -> {a.out}")
