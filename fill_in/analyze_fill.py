#!/usr/bin/env python3
"""Results of the fill-in-the-blank study.

usage:  python3 fill_in/analyze_fill.py results.csv [--out fill_in/out] [--per-version 10]

results.csv is the results file from the PCIbex Farm. Typed answers are coded as
in / for / other (lower case, spaces removed). Writes to --out:
  answers.csv       one row per typed answer, with the code
  people.csv        per person: slot, checks correct, attention checks, % expected, % other, native, about
  conditions.csv    per class x tense x variant x position: % in, % for, % other, % expected
  other_words.csv   the words typed that are not in/for, with counts
  slot_fill.csv     people per version and how many are still missing
"""
import argparse, collections, csv, os

COLS = ["time", "md5", "controller", "item", "element", "type", "group", "ptype", "pname", "param", "value",
        "event_time", "SESSION_ID", "STUDY_ID", "PROLIFIC_PID", "Slot", "Version", "Task", "ItemID", "Expected",
        "RT", "Blur", "Comments"]


def code(w):
    w = w.strip().lower()
    return w if w in ("in", "for") else "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
    ap.add_argument("--per-version", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    lines = [l for l in open(a.results, encoding="utf-8") if l.strip() and not l.startswith("#")]
    rows = [dict(zip(COLS, r)) for r in csv.reader(lines)]
    answers, final = [], collections.defaultdict(dict)
    for r in rows:
        pid = r["PROLIFIC_PID"]
        if r["ptype"] == "TextInput" and r["pname"] == "answer" and r["Task"].startswith("fill"):
            answers.append(dict(pid=pid, slot=r["Slot"], version=r["Version"], task=r["Task"], item=r["ItemID"],
                                expected=r["Expected"], answer=r["value"].strip(), code=code(r["value"]),
                                rt_ms=r["RT"], blur=r["Blur"]))
        if r["Task"] == "final" and r["pname"] in ("native", "about", "comments") and r["param"] in ("Selection", "Final"):
            final[pid][r["pname"]] = r["value"]

    def write(name, recs, fields=None):
        recs = list(recs)
        with open(os.path.join(a.out, name), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields or list(recs[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(recs)

    for x in answers:
        if x["task"] == "fill":
            _, lemma, tense, variant, position = x["item"].split(":")
            x.update(lemma=lemma, tense=tense, variant=variant, position=position)
            x["correct"] = int(x["code"] == x["expected"])
        else:
            x["correct"] = int(x["answer"].lower() == x["expected"])
    write("answers.csv", answers, ["pid", "slot", "version", "task", "item", "lemma", "tense", "variant",
                                   "position", "expected", "answer", "code", "correct", "rt_ms", "blur"])

    # people
    people = []
    for pid in sorted({x["pid"] for x in answers}):
        mine = [x for x in answers if x["pid"] == pid]
        data = [x for x in mine if x["task"] == "fill"]
        people.append(dict(
            pid=pid, slot=mine[0]["slot"], version=mine[0]["version"], n=len(data),
            checks=f"{sum(x['correct'] for x in mine if x['task'] == 'fill_obvious')}/"
                   f"{sum(x['task'] == 'fill_obvious' for x in mine)}",
            attention=f"{sum(x['correct'] for x in mine if x['task'] == 'fill_imc')}/"
                      f"{sum(x['task'] == 'fill_imc' for x in mine)}",
            pct_expected=round(100 * sum(x["correct"] for x in data) / max(len(data), 1)),
            pct_other=round(100 * sum(x["code"] == "other" for x in data) / max(len(data), 1)),
            native=final[pid].get("native", ""), about=final[pid].get("about", "")))
    write("people.csv", people)

    # conditions (class of each verb from stimuli/mp_pairs.csv)
    CLS = {r["lemma"]: r["cls"] for r in csv.DictReader(open(
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "stimuli", "mp_pairs.csv"),
        encoding="utf-8"))}
    cells = collections.defaultdict(list)
    for x in answers:
        if x["task"] == "fill":
            cls = CLS[x["lemma"]]
            cells[(cls, x["tense"], x["variant"], x["position"])].append(x)
    cond = []
    for k in sorted(cells):
        xs = cells[k]
        n = len(xs)
        cond.append(dict(cls=k[0], tense=k[1], variant=k[2], position=k[3], n=n,
                         pct_in=round(100 * sum(x["code"] == "in" for x in xs) / n),
                         pct_for=round(100 * sum(x["code"] == "for" for x in xs) / n),
                         pct_other=round(100 * sum(x["code"] == "other" for x in xs) / n),
                         pct_expected=round(100 * sum(x["correct"] for x in xs) / n)))
    write("conditions.csv", cond)

    other = collections.Counter(x["answer"].lower() for x in answers if x["task"] == "fill" and x["code"] == "other")
    write("other_words.csv", [dict(word=w, n=n) for w, n in other.most_common()], ["word", "n"])

    have = collections.Counter(p["version"] for p in people)
    write("slot_fill.csv", [dict(version=f"A{i:02d}", people=have[f"A{i:02d}"],
                                 missing=max(a.per_version - have[f"A{i:02d}"], 0)) for i in range(1, 33)])

    print(f"{len(people)} people, {sum(len(c) for c in cells.values())} answers")
    for p in people:
        print(f"  {p['pid']}: {p['version']}, checks {p['checks']}, attention {p['attention']}, "
              f"expected {p['pct_expected']}%, other {p['pct_other']}%")
    print("\nclass             tense  variant position   n   in%  for%  other%")
    for c in cond:
        print(f"  {c['cls']:<16}{c['tense']:<7}{c['variant']:<8}{c['position']:<8}{c['n']:>4}{c['pct_in']:>6}"
              f"{c['pct_for']:>6}{c['pct_other']:>7}")
    print("\nmost common other words:", ", ".join(f"{w} ({n})" for w, n in other.most_common(10)) or "none")
    print(f"files in {a.out}")


if __name__ == "__main__":
    main()
