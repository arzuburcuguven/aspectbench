"""Exact-string in/for counts per verb from infini-gram (order fixed, nothing in between).

For each verb (past form) and each object slot it counts the exact strings
    PAST [OBJ] in DUR      vs      PAST [OBJ] for DUR
summed over DURS. Object slots:
    frame : the frame's own object (e.g. "extinguished the fire in two hours")
    pron  : "it" and "them"
    bare  : no object ("extinguished in two hours", mostly passives / intransitives)

    pip install requests pandas
    python infini_exact.py verbs.csv --out infini_exact.csv
Rerunning resumes from the cache.
"""
import argparse, json, math, os, time
import pandas as pd
import requests

API = "https://api.infini-gram.io/"
DURS = ["a minute", "two minutes", "an hour", "two hours", "a day", "two days",
        "a week", "two weeks", "a month", "two months", "a year", "two years"]


class Counter:
    def __init__(self, index, cache_path, sleep):
        self.index, self.path, self.sleep = index, cache_path, sleep
        self.cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}

    def _post(self, q):
        for attempt in range(10):
            try:
                r = requests.post(API, json={"index": self.index, "query_type": "count", "query": q}, timeout=60)
                if r.status_code in (403, 429):
                    raise RuntimeError(f"rate limited ({r.status_code})")
                r.raise_for_status()
                js = r.json()
                if "error" in js:
                    return js
                time.sleep(self.sleep)
                return js
            except Exception as e:
                wait = 30 * (attempt + 1)
                print(f"  {e}; waiting {wait}s")
                time.sleep(wait)
        raise SystemExit("giving up: still rate limited. Rerun later, the cache keeps what's done.")

    def count(self, phrases):
        """Sum of exact counts of the phrases. Tries one OR query first, falls back to one query each."""
        key = " OR ".join(phrases)
        if key in self.cache:
            return self.cache[key]
        js = self._post(key)
        if "error" in js:  # OR not accepted for this many terms: count one by one
            total = 0
            for p in phrases:
                if p not in self.cache:
                    one = self._post(p)
                    if "error" in one:
                        raise SystemExit(f"API error for {p!r}: {one['error']}")
                    self.cache[p] = one.get("count", 0)
                total += self.cache[p]
        else:
            total = js.get("count", 0)
        self.cache[key] = total
        json.dump(self.cache, open(self.path, "w"))
        return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("verbs")
    ap.add_argument("--out", default="infini_exact.csv")
    ap.add_argument("--index", default="v4_dolma-v1_7_llama")
    ap.add_argument("--cache", default="infini_exact_cache.json")
    ap.add_argument("--sleep", type=float, default=1.0)
    ap.add_argument("--only", default="", help="comma-separated lemmas, e.g. disperse,furnish,stack")
    a = ap.parse_args()
    c = Counter(a.index, a.cache, a.sleep)

    # check once that OR sums the way we expect
    s1, s2 = c.count(["for two hours"]), c.count(["for two days"])
    both = c.count(["for two hours", "for two days"])
    print(f"OR check: {s1} + {s2} = {s1 + s2}, OR gave {both}")

    base_in = c.count([f"in {d}" for d in DURS])
    base_for = c.count([f"for {d}" for d in DURS])
    base_lr = math.log(base_in / base_for)
    print(f"base rate: in={base_in} for={base_for} log_ratio={base_lr:.3f}")

    verbs = pd.read_csv(a.verbs, keep_default_na=False)
    if a.only:
        keep = [x.strip() for x in a.only.split(",")]
        missing = set(keep) - set(verbs.lemma)
        if missing:
            raise SystemExit(f"not in {a.verbs}: {sorted(missing)}")
        verbs = verbs[verbs.lemma.isin(keep)]
    rows = []
    for _, v in verbs.iterrows():
        slots = {"frame": [v.obj] if v.obj else [], "pron": ["it", "them"], "bare": [""]}
        r = v.to_dict()
        for name, objs in slots.items():
            for prep in ("in", "for"):
                phrases = [" ".join(x for x in (v.past, o, prep, d) if x) for o in objs for d in DURS]
                r[f"{name}_{prep}"] = c.count(phrases) if phrases else 0
        r["n_in"] = r["frame_in"] + r["pron_in"] + r["bare_in"]
        r["n_for"] = r["frame_for"] + r["pron_for"] + r["bare_for"]
        r["pct_in"] = round(r["n_in"] / (r["n_in"] + r["n_for"]), 2) if r["n_in"] + r["n_for"] else None
        r["norm"] = math.log((r["n_in"] + 1) / (r["n_for"] + 1)) - base_lr
        r["low_count"] = r["n_in"] + r["n_for"] < 20
        rows.append(r)
        print(f"{v.past:14s} frame {r['frame_in']}/{r['frame_for']}  pron {r['pron_in']}/{r['pron_for']}  "
              f"bare {r['bare_in']}/{r['bare_for']}  pct_in={r['pct_in']}")

    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    plain = df[(df.fortified == 0) & (df.in_frames == 1)]
    for cls, s in plain.groupby("cls") if not a.only else []:
        ok = s[~s.low_count]
        print(f"{cls}: n={len(s)}, with >=20 hits={len(ok)}, "
              f"pct_in>50% among those={(ok.pct_in > .5).mean():.2f}")


if __name__ == "__main__":
    main()