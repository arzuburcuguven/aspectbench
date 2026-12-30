#!/usr/bin/env python3
"""Fill-in-the-blank version of the in/for study.

usage:  python3 fill_in/build_fill.py          (reads stimuli/mp_pairs.csv, writes fill_in/pcibex/)

Same 1,600 sentences and the same 32 Group A versions as the A/B study (a_version in mp_pairs.csv);
only the question changes. The word where the in- and for-sentence differ becomes a blank, and people
type one word into it:
    He exterminated the wasp colony ___ two hours.
    ___ two hours, he exterminated the wasp colony.
There is no A/B order any more, so a version needs one slot: 32 slots per cycle,
10 people per version = 320 people, every sentence filled in by 10 people.
No entailment part (Group B) in this version.

Writes:
  fill_in/pcibex/items.csv   one row per trial for every slot; upload as items.csv
  fill_in/pcibex/slots.csv   what each slot is, with its withsquare value
"""
import collections, csv, os, random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SEED = 20261213
BLANK = "_____"

# Check items (not analysed as data): one clear answer each, half in, half for, so the checks do not
# teach a single word.
OBVIOUS = [
    ("She put the milk ___ the fridge.", "in"),
    ("Thank you ___ your help.", "for"),
    ("He was born ___ 1990.", "in"),
    ("This present is ___ you.", "for"),
    ("The keys are ___ my bag.", "in"),
    ("We waited ___ the bus.", "for"),
]
# Instruction checks: the answer is written in the sentence.
IMC = [
    ("This question checks attention. Please type the word blue here: ___.", "blue"),
    ("To show that you are reading, please type the word apple here: ___.", "apple"),
]


def blank(in_s, for_s):
    """Replace the one word where the two sentences differ with the blank."""
    a, b = in_s.split(" "), for_s.split(" ")
    assert len(a) == len(b)
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    assert len(diff) == 1 and a[diff[0]].lower() == "in" and b[diff[0]].lower() == "for", (in_s, for_s)
    a[diff[0]] = BLANK
    return " ".join(a)


def main():
    pairs = list(csv.DictReader(open(os.path.join(ROOT, "stimuli", "mp_pairs.csv"), encoding="utf-8")))
    by_version = collections.defaultdict(list)
    for p in pairs:
        by_version[p["a_version"]].append(p)
    versions = sorted(by_version)
    assert versions == [f"A{i:02d}" for i in range(1, 33)] and all(len(v) == 50 for v in by_version.values())

    # same slot order as the A/B study with the order variants and B slots taken out
    slots = [f"A{h * 16 + v + 1:02d}" for v in range(16) for h in (0, 1)]
    assert sorted(slots) == versions

    cols = ["Group", "Version", "Task", "Label", "ItemID", "Sentence", "Expected"]
    rows = []
    for n, version in enumerate(slots, start=1):
        group = f"s{n:02d}"
        for p in by_version[version]:
            rows.append(dict(Group=group, Version=version, Task="fill", Label="fill", ItemID=p["pair_id"],
                             Sentence=blank(p["in_sentence"], p["for_sentence"]), Expected=p["expected"]))
        for i, (s, e) in enumerate(OBVIOUS):
            rows.append(dict(Group=group, Version=version, Task="fill_obvious", Label="fill",
                             ItemID=f"obv_fill:{i + 1}", Sentence=s.replace("___", BLANK), Expected=e))
        for i, (s, e) in enumerate(IMC):
            rows.append(dict(Group=group, Version=version, Task="fill_imc", Label="fill",
                             ItemID=f"imc_fill:{i + 1}", Sentence=s.replace("___", BLANK), Expected=e))

    out = os.path.join(HERE, "pcibex")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "items.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "slots.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["slot", "withsquare", "version"])
        w.writerows([f"s{n:02d}", n - 1, v] for n, v in enumerate(slots, start=1))

    # checks
    data = [r for r in rows if r["Task"] == "fill"]
    assert len(data) == 1600 and len({r["ItemID"] for r in data}) == 1600, "every sentence once"
    assert all(r["Sentence"].count(BLANK) == 1 for r in rows)
    per = collections.Counter(r["Group"] for r in rows)
    assert set(per.values()) == {58}
    for v in versions:
        rs = [r for r in data if r["Version"] == v]
        assert collections.Counter(r["ItemID"].split(":")[1] for r in rs).most_common(1)[0][1] == 1  # frame once
    print(f"{len(slots)} slots, 58 questions each (50 sentences + 6 checks + 2 attention checks); "
          f"{len(rows)} rows in fill_in/pcibex/items.csv")
    print("example:", data[0]["Sentence"], "|", data[1]["Sentence"])


if __name__ == "__main__":
    main()
