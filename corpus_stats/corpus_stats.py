"""Corpus prior for each duration: how often "in DUR" vs "for DUR" occurs.

Sources:
  infini-gram  exact n-gram counts in an LM pretraining corpus (default: Dolma)
  ngram        Google Books Ngram, mean relative frequency over the years

Usage (from the h1pipe folder):
  python corpus_stats/corpus_stats.py
  python corpus_stats/corpus_stats.py --items items_h1.csv --source infinigram
  python corpus_stats/corpus_stats.py --source ngram

log_ratio = ln(in / for): >0 means "in DUR" is more frequent, same units and sign as your delta.
Counts are cached in corpus_stats/cache.json, so a rerun after a rate-limit error only asks for what's missing.
"""
import warnings
warnings.filterwarnings("ignore", message="urllib3 v2 only supports OpenSSL")

import argparse, json, math, time
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
SKIP = {"last two years"}  # grow up (degree), not a plain duration
IG_URL = "https://api.infini-gram.io/"
NG_URL = "https://books.google.com/ngrams/json"
HEADERS = {"User-Agent": "Mozilla/5.0 (aspect-corpus-stats)"}


def durations(items_path):
    it = pd.read_csv(items_path, keep_default_na=False)
    bare = it[(it.cond == "bare") & (it.prep == "in") & (it.form == "past")]
    durs = {s.rsplit(" in ", 1)[1].rstrip(".").strip() for s in bare.sentence if " in " in s}
    return sorted(d for d in durs if d and d not in SKIP)


def load_cache(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_cache(path, cache):
    path.write_text(json.dumps(cache, indent=1, sort_keys=True))


def ig_count(query, index, tries=7, first_wait=3):
    """One infini-gram count; waits and retries on 429 / 5xx. Returns None if it keeps failing."""
    wait = first_wait
    for _ in range(tries):
        try:
            r = requests.post(IG_URL, json={"index": index, "query_type": "count", "query": query},
                              headers=HEADERS, timeout=60)
        except requests.RequestException as e:
            print(f"    network error ({e.__class__.__name__}), retrying in {wait}s")
            time.sleep(wait); wait *= 2
            continue
        if r.status_code == 429 or r.status_code >= 500:
            print(f"    {r.status_code} for '{query}', retrying in {wait}s")
            time.sleep(wait); wait *= 2
            continue
        if not r.ok:
            print(f"    {r.status_code} for '{query}': {r.text[:200]}")
            return None
        js = r.json()
        if "error" in js:
            print(f"    API error for '{query}': {js['error']}")
            return None
        return int(js.get("count", 0))
    print(f"    gave up on '{query}' after {tries} tries")
    return None


def run_infinigram(durs, index, cache, cache_path, pause):
    key = f"ig:{index}"
    store = cache.setdefault(key, {})
    for d in durs:
        for p in ("in", "for"):
            q = f"{p} {d}"
            if q in store:
                continue
            n = ig_count(q, index)
            if n is not None:
                store[q] = n
                save_cache(cache_path, cache)
                print(f"  {q!r}: {n:,}")
            time.sleep(pause)
    return {q: store.get(q) for d in durs for q in (f"in {d}", f"for {d}")}


def run_ngram(durs, corpus, year_start, year_end, cache, cache_path, pause):
    key = f"ng:{corpus}:{year_start}-{year_end}"
    store = cache.setdefault(key, {})
    phrases = [q for d in durs for q in (f"in {d}", f"for {d}") if q not in store]
    for i in range(0, len(phrases), 10):
        chunk = phrases[i:i + 10]
        params = {"content": ",".join(chunk), "year_start": year_start, "year_end": year_end,
                  "corpus": corpus, "smoothing": 0}
        try:
            r = requests.get(NG_URL, params=params, headers=HEADERS, timeout=60)
            r.raise_for_status()
            data = r.json()
        except (requests.RequestException, ValueError) as e:
            print(f"  Ngram request failed ({e}); skipping {len(chunk)} phrases")
            time.sleep(pause)
            continue
        got = {x["ngram"]: sum(x["timeseries"]) / len(x["timeseries"]) for x in data if x.get("timeseries")}
        for q in chunk:  # phrases Ngram doesn't return have frequency 0
            store[q] = got.get(q, 0.0)
        save_cache(cache_path, cache)
        print(f"  Ngram: {len(chunk)} phrases done")
        time.sleep(pause)
    return {q: store.get(q) for d in durs for q in (f"in {d}", f"for {d}")}


def log_ratio(a, b, smooth):
    if a is None or b is None:
        return float("nan")
    if smooth:
        return math.log((a + 1) / (b + 1))
    return math.log(a / b) if a > 0 and b > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="items_h1.csv")
    ap.add_argument("--out", default=str(HERE / "duration_prior_corpus.csv"))
    ap.add_argument("--source", choices=["infinigram", "ngram", "both"], default="both")
    ap.add_argument("--index", default="v4_dolma-v1_7_llama",
                    help="infini-gram index, e.g. v4_rpj_llama_s4 (RedPajama), v4_piletrain_llama (Pile)")
    ap.add_argument("--ngram-corpus", default="en-2019")
    ap.add_argument("--years", default="2000-2019")
    ap.add_argument("--pause", type=float, default=2.0, help="seconds between requests")
    a = ap.parse_args()

    durs = durations(a.items)
    print(f"{len(durs)} durations: {durs}")
    cache_path = HERE / "cache.json"
    cache = load_cache(cache_path)
    out = pd.DataFrame({"dur": durs})

    if a.source in ("infinigram", "both"):
        print(f"\ninfini-gram ({a.index})")
        c = run_infinigram(durs, a.index, cache, cache_path, a.pause)
        out["ig_in"] = [c[f"in {d}"] for d in durs]
        out["ig_for"] = [c[f"for {d}"] for d in durs]
        out["ig_log_ratio"] = [log_ratio(c[f"in {d}"], c[f"for {d}"], smooth=True) for d in durs]

    if a.source in ("ngram", "both"):
        y0, y1 = (int(y) for y in a.years.split("-"))
        print(f"\nGoogle Books Ngram ({a.ngram_corpus}, {y0}-{y1})")
        f = run_ngram(durs, a.ngram_corpus, y0, y1, cache, cache_path, a.pause)
        out["ng_in"] = [f[f"in {d}"] for d in durs]
        out["ng_for"] = [f[f"for {d}"] for d in durs]
        out["ng_log_ratio"] = [log_ratio(f[f"in {d}"], f[f"for {d}"], smooth=False) for d in durs]

    sort_col = "ig_log_ratio" if "ig_log_ratio" in out else "ng_log_ratio"
    out = out.sort_values(sort_col, na_position="last")
    out.to_csv(a.out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\n" + out.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    cnt = [c for c in ("ig_in", "ig_for", "ng_in", "ng_for") if c in out]
    missing = out[cnt].isna().any(axis=1).sum()
    print(f"\nSaved {a.out}" + (f"  ({missing} rows incomplete: run again to fill them from where it stopped)" if missing else ""))
    if "ng_in" in out and ((out.ng_in == 0) | (out.ng_for == 0)).any():
        print("Ngram frequency 0 = phrase below Google's threshold; its ng_log_ratio is left empty.")


if __name__ == "__main__":
    main()