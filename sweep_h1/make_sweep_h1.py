"""Duration sweep on all H1 frames: bare, past, adverbial at the end, durations in digits.

  python sweep_h1/make_sweep_h1.py items_h1.csv --out sweep_h1/items_sweep_h1.csv

Frames come from the bare past sentences in items_h1.csv; only the duration changes.
Grid: 1-60 seconds, 1-60 minutes, 1-24 hours, 1-30 days, 1-8 weeks, 1-12 months, 1-20 years (214 durations).
own_sec = the frame's own duration in items_h1.csv, in seconds.
"""
import argparse, csv

UNITS = [("second", 60, 1), ("minute", 60, 60), ("hour", 24, 3600), ("day", 30, 86400), ("week", 8, 7 * 86400),
         ("month", 12, 30.44 * 86400), ("year", 20, 365.25 * 86400)]
SEC = {u: s for u, _, s in UNITS} | {"decade": 3652.5 * 86400}
NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
       "nine": 9, "ten": 10, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}

ap = argparse.ArgumentParser()
ap.add_argument("items")
ap.add_argument("--out", default="sweep_h1/items_sweep_h1.csv")
a = ap.parse_args()

rows, frames = [], []
for r in csv.DictReader(open(a.items, encoding="utf-8")):
    if (r["cond"], r["form"], r["prep"]) != ("bare", "past", "in"):
        continue
    c = int(r["crit"])
    head, own = r["sentence"][:c].rstrip(), r["sentence"][c:].rstrip(".")[len("in "):]
    n, unit = own.split()
    own_sec = NUM[n] * SEC[unit.rstrip("s")]
    frames.append(r["cls"])
    for unit, top, sec in UNITS:
        for n in range(1, top + 1):
            dur = f"{n} {unit}" + ("" if n == 1 else "s")
            for prep in ("in", "for"):
                rows.append(dict(frame_id=r["frame_id"], lemma=r["lemma"], cls=r["cls"], form="past", cond="bare",
                                 prep=prep, dur=dur, dur_n=n, dur_unit=unit, dur_sec=n * sec, own_dur=own,
                                 own_sec=own_sec, crit=len(head) + 1, sentence=f"{head} {prep} {dur}."))
with open(a.out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} sentences, {len(frames)} frames ({frames.count('accomplishment')} accomplishments, "
      f"{frames.count('activity')} activities) -> {a.out}")
