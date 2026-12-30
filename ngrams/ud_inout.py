"""Count in/for + duration PPs attached to each verb in a parsed corpus (conllu pickles or .conllu[.gz]).

A hit is: token with lemma in verbs.csv and UPOS VERB
          -> dependent whose lemma is a duration noun (DEPREL obl/nmod/advmod/npadvmod/prep)
          -> that noun has a `case` dependent "in" or "for"
          -> that noun has no det the/this/that/these/those ("in the morning")
          -> the verb has no negation (dependent not/n't/never, or Polarity=Neg)

  1) check labels:  python ud_inout.py inspect pickles/chunk_00.pkl
  2) per chunk:     python ud_inout.py count verbs.csv pickles/chunk_00.pkl --part parts/chunk_00.json
  3) merge:         python ud_inout.py merge verbs.csv parts/*.json --out ud_inout.csv
"""
import argparse, csv, gzip, io, json, math, pickle, random, sys
from collections import Counter, defaultdict

DUR_NOUNS = {"second", "minute", "hour", "day", "week", "month", "year", "decade",
             "century", "fortnight", "night", "morning", "afternoon", "evening"}
BAD_DET = {"the", "this", "that", "these", "those"}
NEG = {"not", "n't", "never", "nt"}
PREPS = ("in", "for")
OBL = ("obl", "nmod", "advmod", "npadvmod", "prep")
N_EX = 5

# token = (id, form, lemma, upos, xpos, feats, head, deprel), all strings


def feats_str(f):
    if not f:
        return ""
    return f if isinstance(f, str) else "|".join(f"{k}={v}" for k, v in f.items())


class _List(list):   # stands in for conllu TokenList / SentenceList
    pass


class _Dict(dict):   # stands in for conllu Token / Metadata
    pass


class _PlainUnpickler(pickle.Unpickler):
    """Load conllu pickles without the installed conllu version (avoids version mismatches)."""
    def find_class(self, module, name):
        if module.startswith("conllu"):
            return _List if name.endswith("List") else _Dict
        return super().find_class(module, name)


def from_pickle(path):
    with open(path, "rb") as f:
        data = _PlainUnpickler(f).load()
    if isinstance(data, dict):
        data = data.values()
    for sent in data:
        toks = [(str(t["id"]), t["form"] or "", (t["lemma"] or "").lower(), t["upos"] or "",
                 t["xpos"] or "", feats_str(t["feats"]), str(t["head"]), t["deprel"] or "")
                for t in sent if isinstance(t["id"], int)]
        meta = getattr(sent, "metadata", None) or {}
        yield toks, meta.get("text", "")


def from_conllu(path):
    op = (lambda p: io.TextIOWrapper(gzip.open(p), encoding="utf-8")) if path.endswith(".gz") else (lambda p: open(p, encoding="utf-8"))
    sent, text = [], ""
    with op(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                if sent:
                    yield sent, text
                sent, text = [], ""
            elif line.startswith("#"):
                if line.startswith("# text"):
                    text = line.split("=", 1)[1].strip()
            else:
                c = line.split("\t")
                if c[0].isdigit():
                    sent.append((c[0], c[1], c[2].lower(), c[3], c[4], c[5], c[6], c[7]))
        if sent:
            yield sent, text


def sentences(path):
    return from_pickle(path) if path.endswith(".pkl") else from_conllu(path)


def hits(sent, verbs):
    """Yield (verb_token, prep) for every accepted in/for + duration PP."""
    kids = defaultdict(list)
    for t in sent:
        kids[t[6]].append(t)
    for v in sent:
        if v[2] not in verbs or v[3] != "VERB":
            continue
        vk = kids[v[0]]
        if "Polarity=Neg" in v[5] or any(k[2] in NEG for k in vk):
            continue
        for n in vk:
            if n[2] not in DUR_NOUNS or not n[7].startswith(OBL):
                continue
            nk = kids[n[0]]
            case = [k[2] for k in nk if k[7] == "case"]
            if not case or case[0] not in PREPS:
                continue
            if any(k[7] == "det" and k[2] in BAD_DET for k in nk):
                continue
            yield v, case[0]


def cmd_inspect(a):
    shown = 0
    for sent, text in sentences(a.file):
        s = " " + " ".join(t[1].lower() for t in sent) + " "
        if " for two hours " in s or " in two hours " in s:
            print(text)
            for t in sent:
                print("\t".join((t[0], t[1], t[2], t[3], t[4], t[6], t[7])))
            print("---")
            shown += 1
            if shown >= a.n:
                return


def cmd_count(a):
    verbs = {r["lemma"] for r in csv.DictReader(open(a.verbs))}
    counts, ex, seen = Counter(), defaultdict(list), Counter()
    for i, (sent, text) in enumerate(sentences(a.file)):
        for v, prep in hits(sent, verbs):
            counts[f"{v[2]}\t{prep}\t{v[4]}"] += 1
            key = f"{v[2]}\t{prep}"
            seen[key] += 1
            s = text or " ".join(t[1] for t in sent)
            if len(ex[key]) < N_EX:
                ex[key].append(s)
            elif random.random() < N_EX / seen[key]:
                ex[key][random.randrange(N_EX)] = s
        if i % 1_000_000 == 0:
            print(f"{i} sentences", file=sys.stderr)
    json.dump({"counts": counts, "examples": ex}, open(a.part, "w"))


def cmd_merge(a):
    rows = list(csv.DictReader(open(a.verbs)))
    total, examples = Counter(), defaultdict(list)
    for p in a.parts:
        d = json.load(open(p))
        total.update(d["counts"])
        for k, v in d["examples"].items():
            examples[k].extend(v)

    out = []
    for r in rows:
        n, past = Counter(), Counter()
        for k, c in total.items():
            lem, prep, xpos = k.split("\t")
            if lem == r["lemma"]:
                n[prep] += c
                if xpos == "VBD":
                    past[prep] += c
        out.append({**r, "n_in": n["in"], "n_for": n["for"],
                    "n_in_past": past["in"], "n_for_past": past["for"],
                    "log_ratio": math.log((n["in"] + 1) / (n["for"] + 1)),
                    "low_count": n["in"] + n["for"] < 20})
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)

    with open(a.out.replace(".csv", "_examples.tsv"), "w") as f:
        f.write("lemma\tprep\tsentence\n")
        for k in sorted(examples):
            for s in random.sample(examples[k], min(N_EX, len(examples[k]))):
                f.write(f"{k}\t{s}\n")

    for cls in ("accomplishment", "activity"):
        sub = [o for o in out if o["cls"] == cls and o["fortified"] == "0" and o["in_frames"] == "1"]
        lr = sorted(o["log_ratio"] for o in sub)
        print(f"{cls}: n={len(sub)} median log_ratio={lr[len(lr)//2]:.2f} "
              f"pct_in>for={sum(x > 0 for x in lr)/len(lr):.2f} low_count={sum(o['low_count'] for o in sub)}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("inspect"); p.add_argument("file"); p.add_argument("-n", type=int, default=3)
    p = sp.add_parser("count"); p.add_argument("verbs"); p.add_argument("file"); p.add_argument("--part", required=True)
    p = sp.add_parser("merge"); p.add_argument("verbs"); p.add_argument("parts", nargs="+"); p.add_argument("--out", default="ud_inout.csv")
    a = ap.parse_args()
    {"inspect": cmd_inspect, "count": cmd_count, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()