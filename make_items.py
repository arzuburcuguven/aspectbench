"""Build in/for minimal-pair items from the notebook's Python frame export.

    python make_items.py frames.py --hyp H1 --out items_h1.csv [--fronted] [--exclude-status rejected]

Reads every dict(...) in the export. For each frame it builds:
  form  = past (always), prog (if prog=True and aux + ving are filled)
  cond  = bare, in_pp, for_pp, pp (old single PP), rc
  prep  = in, for
  fronted copies (In twenty minutes, ...) with --fronted
expect: which preposition should win ("in", "for" or "" when no prediction).
"""
import argparse, ast, csv, re, sys

ap = argparse.ArgumentParser()
ap.add_argument("frames")
ap.add_argument("--hyp", default="H1", help="keep frames with this hyp code; empty string keeps all")
ap.add_argument("--out", default="items.csv")
ap.add_argument("--fronted", action="store_true", help="also add PP-fronted copies as a control")
ap.add_argument("--exclude-status", nargs="*", default=[], help="drop frames with these statuses")
a = ap.parse_args()


def read_frames(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "dict":
            d = {}
            for kw in node.keywords:
                try:
                    d[kw.arg] = ast.literal_eval(kw.value)
                except ValueError:
                    pass
            out.append(d)
    return out


def norm(s):
    return re.sub(r"\s+", " ", str(s or "")).strip()


def sent(*parts):
    s = norm(" ".join(norm(p) for p in parts if norm(p)))
    s = s.rstrip(".") + "."
    return s[0].upper() + s[1:]


# words that are lowercased after a fronted adverbial; anything else (names like "Grandma") keeps its capital
LOWER = {"the", "a", "an", "he", "she", "they", "we", "it", "you", "my", "his", "her", "their", "our", "its", "your",
         "this", "that", "these", "those"}


def lc_subj(s):
    w = s.split()
    return s[:1].lower() + s[1:] if w and w[0].lower() in LOWER else s


def expect(cls, form):
    if form == "prog":
        return "" if cls == "achievement" else "for"
    if cls in ("accomplishment", "achievement"):
        return "in"
    if cls == "activity":
        return "for"
    return ""  # degree achievements: no prediction


frames = read_frames(a.frames)
if a.hyp:
    frames = [f for f in frames if f.get("hyp", "") == a.hyp]
frames = [f for f in frames if f.get("status", "new") not in a.exclude_status]
if not frames:
    sys.exit(f"No frames for hyp={a.hyp!r} in {a.frames}")

rows, warn = [], []
for i, f in enumerate(frames):
    cls = f.get("cls") or ("accomplishment" if f.get("telic") else "activity")
    dur = norm(f.get("dur"))
    if re.match(r"^(in|for)\b", dur, re.I):
        warn.append(f"{f.get('lemma')}: dur {dur!r} starts with a preposition")
    subj, obj = norm(f.get("subj")), norm(f.get("obj"))
    conds = [("bare", obj)]
    for key, name in (("pp_in", "in_pp"), ("pp_for", "for_pp"), ("pp", "pp")):
        if norm(f.get(key)):
            conds.append((name, f"{obj} {f[key]}"))
    if norm(f.get("rc")):
        conds.append(("rc", f["rc"]))
    forms = [("past", norm(f.get("past")))]
    if f.get("prog") is True:
        if norm(f.get("aux")) and norm(f.get("ving")):
            forms.append(("prog", f"{f['aux']} {f['ving']}"))
        else:
            warn.append(f"{f.get('lemma')}: prog=True but aux/ving empty")
    fid = f"{i:03d}_{norm(f.get('lemma') or f.get('past')).replace(' ', '_')}"
    for form, verb in forms:
        for cond, middle in conds:
            variants = [("", lambda p: sent(subj, verb, middle, p, dur))]
            if a.fronted:
                variants.append(("_fr", lambda p: sent(f"{p} {dur},", lc_subj(subj), verb, middle)))
            for suf, build in variants:
                for prep in ("in", "for"):
                    s = build(prep)
                    # char index where the critical region (the duration PP) starts; 0 when fronted
                    crit = 0 if suf else s.rfind(f" {prep} {dur}") + 1
                    rows.append(dict(frame_id=fid, lemma=f.get("lemma", ""), cls=cls,
                                     cues=f.get("cues", ""), form=form, cond=cond + suf, prep=prep,
                                     expect=expect(cls, form), crit=crit, sentence=s))

with open(a.out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(f"{len(frames)} frames -> {len(rows)} sentences ({len(rows)//2} pairs) -> {a.out}")
for m in warn:
    print("WARN", m)