"""Accomplishment A/B study: 50 accomplishment frames x (past, prog) x (bare end, RC end, bare front) = 300 pairs.
Expected: "in" for past, "for" for progressive. Attention checks: 5 activity pairs (past, bare, end; expected "for").

6 lists x 50 pairs: every frame once per list, the 6 conditions rotate over the lists,
so every pair is in exactly one list. With 30 people (5 per list) each pair gets 5 judgements.
Within a list, "in" is option A in half of the pairs.

Reads either
  items_h1.csv   (h1pipe: frame_id,lemma,cls,cues,form,cond,prep,expect,crit,sentence)
  mp_pairs.csv   (aspect_pilot: pair_id,in_sentence,for_sentence,...)
so the study uses exactly the sentences the models are scored on.
Writes accomplishment_study/pcibex/items.csv  (Type = trial or check)

    python build_study.py path/to/items_h1.csv
"""
import csv, os, random, sys

SEED = 20261215
FRAMES = """amass behead build civilize concoct crate crochet decipher decode demolish devise devour diagnose
dismantle eliminate erect excavate exterminate extinguish extricate fabricate finish furnish memorize mend
obliterate patch raze reap reassemble recount remodel repair rescue retrace shred solve stack tame topple
transcribe transform unbutton undress unearth unfurl unload untangle untie write""".split()
CONDS = [("past", "bare", "end"), ("past", "RC", "end"), ("past", "bare", "front"),
         ("prog", "bare", "end"), ("prog", "RC", "end"), ("prog", "bare", "front")]
# attention checks: the past/bare/end pair of these activity frames, in every list (expected "for")
CHECK_VERBS = ["applaud", "chew", "hum", "jog", "mutter"]
H1_COND = {"bare": ("bare", "end"), "bare_fr": ("bare", "front"), "rc": ("RC", "end"),
           "rc_fr": ("RC", "front"), "in_pp": ("inPP", "end"), "in_pp_fr": ("inPP", "front"),
           "for_pp": ("forPP", "end"), "for_pp_fr": ("forPP", "front")}
HERE = os.path.dirname(os.path.abspath(__file__))


def load_pairs(path):
    """Return {"mp:verb:tense:cond:pos": {"in_sentence":..., "for_sentence":...}} from either format."""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if "pair_id" in rows[0]:
        return {r["pair_id"]: r for r in rows}
    pairs = {}
    for r in rows:                                  # items_h1.csv: one row per sentence
        cond, pos = H1_COND[r["cond"]]
        pid = f"mp:{r['lemma']}:{r['form']}:{cond}:{pos}"
        pairs.setdefault(pid, {})[f"{r['prep']}_sentence"] = r["sentence"]
    bad = [k for k, v in pairs.items() if set(v) != {"in_sentence", "for_sentence"}]
    if bad:
        raise SystemExit(f"incomplete pairs in {path}: {bad[:5]}")
    return pairs


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python build_study.py path/to/items_h1.csv")
    path = sys.argv[1]
    pairs = load_pairs(path)
    assert len(FRAMES) == 50 == len(set(FRAMES))

    rng = random.Random(SEED)
    check_ids = [f"mp:{v}:past:bare:end" for v in CHECK_VERBS]
    missing = [c for c in check_ids if c not in pairs]
    rows = []
    for li in range(6):
        lst = []
        for fi, verb in enumerate(sorted(FRAMES)):
            tense, cond, pos = CONDS[(fi + li) % 6]          # Latin square
            pid = f"mp:{verb}:{tense}:{cond}:{pos}"
            if pid not in pairs:
                missing.append(pid); continue
            lst.append((pid, verb, tense, cond, pos, pairs[pid]))
        in_first = [True] * (len(lst) // 2) + [False] * (len(lst) - len(lst) // 2)
        rng.shuffle(in_first)
        for (pid, verb, tense, cond, pos, p), a_in in zip(lst, in_first):
            a, b = (p["in_sentence"], p["for_sentence"]) if a_in else (p["for_sentence"], p["in_sentence"])
            rows.append(dict(Group=f"L{li + 1}", Type="trial", ItemID=pid,
                             Verb=verb, Tense=tense, Cond=cond, Pos=pos,
                             SentA=a, SentB=b, A_prep="in" if a_in else "for",
                             Expected="in" if tense == "past" else "for"))
        for k, pid in enumerate(check_ids):
            if pid not in pairs:
                continue
            p = pairs[pid]; a_in = (k + li) % 2 == 0
            a, b = (p["in_sentence"], p["for_sentence"]) if a_in else (p["for_sentence"], p["in_sentence"])
            rows.append(dict(Group=f"L{li + 1}", Type="check", ItemID=pid, Verb=pid.split(":")[1],
                             Tense="past", Cond="bare", Pos="end",
                             SentA=a, SentB=b, A_prep="in" if a_in else "for", Expected="for"))
    if missing:
        raise SystemExit(f"{len(set(missing))} pairs not in {path}, e.g. {sorted(set(missing))[:5]}")

    out = os.path.join(HERE, "pcibex")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "items.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # self-check: every pair once, each list = 50 frames + 5 checks
    for g in sorted({r["Group"] for r in rows}):
        L = [r for r in rows if r["Group"] == g]
        assert len({r["ItemID"] for r in L}) == len(L), g
        assert {r["ItemID"] for r in L} >= set(check_ids), g
        assert len({r["Verb"] for r in L if r["Type"] == "trial"}) == 50, g
        print(g, len(L), "items,", sum(r["Type"] == "check" for r in L), "checks,",
              sum(r["A_prep"] == "in" for r in L), "with in as A")
    covered = {r["ItemID"] for r in rows if r["Type"] == "trial"}
    assert len(covered) == 300, len(covered)
    print("ok: all 300 accomplishment pairs covered ->", os.path.join(out, "items.csv"))


if __name__ == "__main__":
    main()