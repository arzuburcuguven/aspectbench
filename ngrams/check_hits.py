import sys, time, requests

API = "https://api.infini-gram.io/"
IDX = "v4_dolma-v1_7_llama"

def post(payload):
    for i in range(6):
        js = requests.post(API, json=payload).json()
        if js.get("message") == "Too Many Requests":
            time.sleep(30 * (i + 1)); continue
        time.sleep(1)
        return js
    raise SystemExit("still rate-limited, try later")

def show(q, n=5, window=8):
    r = post({"index": IDX, "query_type": "find_cnf", "query": q,
              "max_diff_tokens": window, "max_clause_freq": 500000})
    print(f"\n=== {q}")
    if "ptrs_by_shard" not in r:
        print(r); return
    print(f"cnt={r.get('cnt')} approx={r.get('approx')} "
          f"ptrs={sum(len(p) for p in r['ptrs_by_shard'])}")
    shown = 0
    for s, ptrs in enumerate(r["ptrs_by_shard"]):
        for p in ptrs:
            d = post({"index": IDX, "query_type": "get_doc_by_ptr", "query": q,
                      "s": s, "ptr": p, "max_disp_len": 60})
            if "spans" not in d:
                print(d); return
            print("".join(x[0] for x in d["spans"]).replace("\n", " "))
            print("---")
            shown += 1
            if shown >= n: return

verb = sys.argv[1]
dur = sys.argv[2] if len(sys.argv) > 2 else "an hour"
show(f"{verb} AND in {dur}")
show(f"{verb} AND for {dur}")
