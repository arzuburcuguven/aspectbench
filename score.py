"""Score every sentence in items.csv with one causal LM.

    python score.py items_h1.csv --model Qwen/Qwen2.5-7B-Instruct --out scores/qwen25_7b.csv

Writes one row per unique sentence:
  lp       sum log p(token) over the sentence (nats), first token conditioned on BOS
  lp_cont  the same sum from the preposition (in/for) to the end: the critical region
  ntok     number of scored tokens
Raw text is scored, no chat template, also for instruct models.
"""
import argparse, csv, math, os, re, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("items")
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
a = ap.parse_args()

rows = list(csv.DictReader(open(a.items, encoding="utf-8")))
# critical region: from the duration PP to the end (make_items.py stores its char index in "crit")
items = {}
for r in rows:
    s = r["sentence"]
    if r.get("crit", "") != "":
        items[s] = int(r["crit"])
    else:  # older items files: last " in|for " before the final full stop
        m = list(re.finditer(r"\s(" + r["prep"] + r")\s", s))
        items[s] = 0 if r["cond"].endswith("_fr") else (m[-1].start(1) if m else None)
sents = list(items)

dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
dtype = getattr(torch, a.dtype) if dev != "cpu" else torch.float32
tok = AutoTokenizer.from_pretrained(a.model)
kw = dict(dtype=dtype)
if "gemma-2" in a.model.lower():
    kw["attn_implementation"] = "eager"  # gemma-2 logit soft-capping
model = AutoModelForCausalLM.from_pretrained(a.model, **kw).to(dev).eval()
start_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
print(f"{a.model} on {dev} ({dtype}); {len(sents)} sentences; start token {tok.convert_ids_to_tokens(start_id)!r}", flush=True)


def encode(s):
    enc = tok(s, add_special_tokens=False, return_offsets_mapping=True)
    return [start_id] + enc["input_ids"], [(-1, -1)] + enc["offset_mapping"]


out, t0 = [], time.time()
pad = tok.pad_token_id if tok.pad_token_id is not None else start_id
for b in range(0, len(sents), a.batch):
    chunk = sents[b:b + a.batch]
    encs = [encode(s) for s in chunk]
    L = max(len(ids) for ids, _ in encs)
    ids = torch.full((len(chunk), L), pad, dtype=torch.long)
    att = torch.zeros((len(chunk), L), dtype=torch.long)
    for j, (x, _) in enumerate(encs):
        ids[j, :len(x)] = torch.tensor(x); att[j, :len(x)] = 1
    with torch.no_grad():
        logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits.float()
    lps = torch.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:].to(dev).unsqueeze(-1)).squeeze(-1).cpu()
    for j, s in enumerate(chunk):
        x, offs = encs[j]
        tl = lps[j, :len(x) - 1].tolist()          # tl[k] = log p(token k+1)
        start = items[s]
        cont = [tl[k - 1] for k in range(1, len(x)) if start is not None and offs[k][1] > start]
        out.append(dict(model=a.model, sentence=s, lp=sum(tl), lp_cont=sum(cont) if start is not None else math.nan, ntok=len(tl)))
    print(f"  {min(b + a.batch, len(sents))}/{len(sents)}  {time.time() - t0:.0f}s", flush=True)

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with open(a.out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print("wrote", a.out)
