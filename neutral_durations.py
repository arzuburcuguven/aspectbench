"""Make a copy of the notebook export with more neutral duration expressions.

Usage:
  python neutral_durations.py aspect_frames.txt aspect_frames_neutral.txt

Reads the notebook's "Frames as Python" export (FRAMES = [dict(...), ...]), changes only the
`dur` field, and writes a new file in the same format. The notebook itself is not touched.
Prints every change so you can review it.

Rules, from the duration sweep (bare frames, 5 models):
  - numbers: use "five" or "twenty" (closest to neutral); avoid "a/an" (pulls towards in),
    "two", "three" and "ten" (pull towards for), and "twenty days" (pulls towards for)
  - telic frames: the new duration is at or below the frame's original duration, because
    telic accuracy drops once the duration is far longer than the event
  - activity frames: the closest neutral duration, above or below (activities are stable
    across lengths), never seconds
Durations that are already neutral ("five ...", "twenty minutes", "twenty years") are kept.
"""
import ast, sys

src_path, out_path = sys.argv[1], sys.argv[2]

#  original duration -> (new duration for telic frames, new duration for activity frames)
DUR_MAP = {
    "a minute":           ("five minutes",   "five minutes"),
    "two minutes":        ("five minutes",   "five minutes"),
    "a few minutes":      ("five minutes",   "five minutes"),
    "ten minutes":        ("five minutes",   "five minutes"),
    "fifty minutes":      ("twenty minutes", "twenty minutes"),
    "half an hour":       ("twenty minutes", "twenty minutes"),
    "an hour":            ("twenty minutes", "twenty minutes"),
    "two hours":          ("twenty minutes", "twenty minutes"),
    "three hours":        ("twenty minutes", "five hours"),
    "eight hours":        ("five hours",     "five hours"),
    "a day":              ("five hours",     "five hours"),
    "two days":           ("five hours",     "five days"),
    "three working days": ("five hours",     "five days"),
    "a week":             ("five days",      "five days"),
    "two weeks":          ("five days",      "five days"),
    "six weeks":          ("five weeks",     "five weeks"),
    "a month":            ("five days",      "five weeks"),
    "two months":         ("five weeks",     "five weeks"),
    "six months":         ("five months",    "five months"),
    "a year":             ("five months",    "five months"),
    "two years":          ("five months",    "five years"),
    "ten years":          ("five years",     "five years"),
    "two decades":        ("twenty years",   "twenty years"),
    "many years":         ("five years",     "five years"),
}
KEEP = {"five minutes", "twenty minutes", "five hours", "five days", "five weeks", "five months",
        "five years", "twenty years"}

text = open(src_path, encoding="utf-8").read()
tree = ast.parse(text)
lst = next(n.value for n in tree.body if isinstance(n, ast.Assign))
frames = [{kw.arg: ast.literal_eval(kw.value) for kw in d.keywords} for d in lst.elts]

changed, unknown = [], []
for f in frames:
    if f.get("status") == "dropped":
        continue
    dur = (f.get("dur") or "").strip()
    if not dur or dur in KEEP:
        continue
    telic = bool(f.get("telic")) or f.get("cls") in ("accomplishment", "achievement")
    if dur not in DUR_MAP:
        unknown.append((f.get("lemma"), dur)); continue
    new = DUR_MAP[dur][0 if telic else 1]
    changed.append((f.get("lemma"), "telic" if telic else "activity", dur, new))
    f["dur"] = new

with open(out_path, "w", encoding="utf-8") as out:
    out.write("FRAMES = [\n")
    for f in frames:
        out.write("    dict(" + ", ".join(f"{k}={v!r}" for k, v in f.items()) + "),\n")
    out.write("]\n")

for lemma, grp, old, new in sorted(changed, key=lambda x: (x[1], x[2], x[0])):
    print(f"{grp:9s} {lemma:14s} {old:20s} -> {new}")
print(f"\n{len(changed)} durations changed, {len(frames)} frames written to {out_path}")
if unknown:
    print("Not in the map, left unchanged:", unknown)
