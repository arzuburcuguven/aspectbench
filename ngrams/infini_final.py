"""Paper stats from infini-gram (Dolma v1.7 by default): exact strings only, so order is fixed.

1) Per frame (final_frames.csv, 100 frames): counts of
       PAST [OBJ] in DUR    vs    PAST [OBJ] for DUR
   summed over DURS, for three object slots:
       frame : the frame's own object   ("extinguished the fire in two hours")
       pron  : "it" / "them"            ("extinguished it in two hours")
       bare  : no object                ("extinguished in two hours"; mostly passives / intransitives)
   -> infini_frames.csv

2) Adverbial base rates, no verb, for every duration in DURS and in the frames:
       any     : "in D"            "for D"
       final   : "in D."           "for D."           (sentence-final)
       initial : "In D,"           "For D,"           (sentence-initial, fronted)
   -> infini_durations.csv   (one row per duration + TOTAL rows)

    python infini_final.py final_frames.csv
Rerunning resumes from the cache (infini_exact_cache.json, shared with infini_exact.py).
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
        self.prefix = "" if index == "v4_dolma-v1_7_llama" else index + "|"  # keep old cache keys valid

    def _post(self, q):
        for attempt in range(10):
            try:
                r = requests.post(API, json={"index": self.index, "query_type": "count", "query": q}, timeout=60)
                if r.status_code in (403, 429):
                    raise RuntimeError(f"rate limited ({r.status_code})")
                r.raise_for_status()
                js = r.json()
                time.sleep(self.sleep)
                return js
            except Exception as e:
                wait = 30 * (attempt + 1)
                print(f"  {e}; waiting {wait}s")
                time.sleep(wait)
        raise SystemExit("giving up: still rate limited. Rerun later, the cache keeps what's done.")

    def one(self, phrase):
        key = self.prefix + phrase
        if key not in self.cache:
            js = self._post(phrase)
            if "error" in js:
                raise SystemExit(f"API error for {phrase!r}: {js['error']}")
            self.cache[key] = js.get("count", 0)
            json.dump(self.cache, open(self.path, "w"))
        return self.cache[key]

    def total(self, phrases):
        """Sum of exact counts. One OR query if the API accepts it, else one query per phrase."""
        if len(phrases) == 1:
            return self.one(phrases[0])
        key = self.prefix + " OR ".join(phrases)
        if key not in self.cache:
            js = self._post(" OR ".join(phrases))
            if "error" in js:
                self.cache[key] = sum(self.one(p) for p in phrases)
            else:
                self.cache[key] = js.get("count", 0)
            json.dump(self.cache, open(self.path, "w"))
        return self.cache[key]


def pct(a, b):
    return round(a / (a + b), 3) if a + b else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", nargs="?", default="final_frames.csv")
    ap.add_argument("--index", default="v4_dolma-v1_7_llama")
    ap.add_argument("--cache", default="infini_exact_cache.json")
    ap.add_argument("--sleep", type=float, default=1.0)
    ap.add_argument("--out-frames", default="infini_frames.csv")
    ap.add_argument("--out-durs", default="infini_durations.csv")
    a = ap.parse_args()
    c = Counter(a.index, a.cache, a.sleep)
    frames = pd.read_csv(a.frames, keep_default_na=False)
    assert len(frames) == 100 and (frames.cls.value_counts() == 50).all(), frames.cls.value_counts()

    # ---- 2) adverbial base rates per duration (done first: few queries) ----
    frame_durs = sorted(set(frames.dur))
    all_durs = list(dict.fromkeys(DURS + frame_durs))
    rows = []
    for d in all_durs:
        cap = d[0].upper() + d[1:]
        r = {"dur": d, "in_DURS": d in DURS, "in_frames": int((frames.dur == d).sum()),
             "in_any": c.one(f"in {d}"), "for_any": c.one(f"for {d}"),
             "in_final": c.one(f"in {d}."), "for_final": c.one(f"for {d}."),
             "in_initial": c.one(f"In {d},"), "for_initial": c.one(f"For {d},")}
        for k in ("any", "final", "initial"):
            r[f"pct_in_{k}"] = pct(r[f"in_{k}"], r[f"for_{k}"])
        rows.append(r)
        print(f"{d:16s} any {r['pct_in_any']}  final {r['pct_in_final']}  initial {r['pct_in_initial']}")
    durs = pd.DataFrame(rows)
    cols = ["in_any", "for_any", "in_final", "for_final", "in_initial", "for_initial"]

    def total_row(name, sub, weights=None):
        w = weights if weights is not None else pd.Series(1, index=sub.index)
        t = {"dur": name}
        for k in cols:
            t[k] = int((sub[k] * w).sum())
        for k in ("any", "final", "initial"):
            t[f"pct_in_{k}"] = pct(t[f"in_{k}"], t[f"for_{k}"])
        return t

    totals = [total_row("TOTAL (12 DURS)", durs[durs.in_DURS]),
              total_row("TOTAL (frame durations)", durs[durs.in_frames > 0]),
              total_row("TOTAL (frame durations, weighted by #frames)", durs[durs.in_frames > 0],
                        durs.loc[durs.in_frames > 0, "in_frames"])]
    durs = pd.concat([durs, pd.DataFrame(totals)], ignore_index=True)
    durs.to_csv(a.out_durs, index=False)
    print(pd.DataFrame(totals)[["dur"] + [f"pct_in_{k}" for k in ("any", "final", "initial")]].to_string(index=False))

    # ---- 1) per frame ----
    base_lr = math.log(totals[0]["in_any"] / totals[0]["for_any"])
    out = []
    for _, v in frames.iterrows():
        slots = {"frame": [v.obj] if v.obj else [], "pron": ["it", "them"], "bare": [""]}
        r = v.to_dict()
        for name, objs in slots.items():
            for prep in ("in", "for"):
                phrases = [" ".join(x for x in (v.past, o, prep, d) if x) for o in objs for d in DURS]
                r[f"{name}_{prep}"] = c.total(phrases) if phrases else 0
        r["n_in"] = r["frame_in"] + r["pron_in"] + r["bare_in"]
        r["n_for"] = r["frame_for"] + r["pron_for"] + r["bare_for"]
        r["n"] = r["n_in"] + r["n_for"]
        r["pct_in"] = pct(r["n_in"], r["n_for"])
        r["pct_in_obj"] = pct(r["frame_in"] + r["pron_in"], r["frame_for"] + r["pron_for"])  # without bare
        r["log_ratio"] = round(math.log((r["n_in"] + 1) / (r["n_for"] + 1)), 3)
        r["norm"] = round(r["log_ratio"] - base_lr, 3)   # > 0: leans "in" more than the corpus base rate
        r["low_count"] = r["n"] < 20
        out.append(r)
        print(f"{v.lemma:12s} {v.cls[:3]}  frame {r['frame_in']}/{r['frame_for']}  pron {r['pron_in']}/{r['pron_for']}  "
              f"bare {r['bare_in']}/{r['bare_for']}  pct_in={r['pct_in']}")
    df = pd.DataFrame(out)
    df.to_csv(a.out_frames, index=False)

    print(f"\nbase rate (12 DURS, any position): log(in/for) = {base_lr:.3f}")
    for cls, s in df.groupby("cls"):
        ok = s[~s.low_count]
        print(f"{cls:15s} n={len(s)}  >=20 hits: {len(ok)}  median pct_in={ok.pct_in.median():.2f}  "
              f"pct_in>0.5: {(ok.pct_in > .5).mean():.2f}  norm>0: {(ok.norm > 0).mean():.2f}")
    print(f"-> {a.out_frames}, {a.out_durs}")


if __name__ == "__main__":
    main()
