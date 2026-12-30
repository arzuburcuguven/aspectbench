"""Score the entailment items with a chat model, using the question people see.

For each item the prompt is the participants' instructions plus Sentence 1, Sentence 2 and the
question. The script scores the log-probability of each answer, "True", "False" and "Unknown",
as the assistant's reply. Nothing is generated. The predicted answer is the most probable one.

usage:
  python score_nli.py nli_items.csv --model meta-llama/Llama-3.1-8B-Instruct --out scores_nli/Llama-3.1-8B-Instruct.csv
  python score_nli.py nli_items.csv --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --assistant-prefix "</think>\n\n" ...

Input: nli_items.csv from the study folder (the same 100 items people see) plus the 3 obvious entailment
questions from the human study, which work as sanity checks (cls = "check").
Output: one row per item with the three log-probabilities, the three probabilities
renormalised over the answers, the predicted answer, and whether it matches the expected one
(3-way, and yes/no with False and Unknown merged). A summary by class is printed at the end.
"""
import argparse, csv, math, os, sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Same wording as the participants' instructions and question (pcibex/main.js), as plain text.
INSTRUCTIONS = (
    "Each question shows two sentences. Imagine that Sentence 1 is true. Then decide, based only on "
    "Sentence 1, whether Sentence 2 is:\n"
    "True: Sentence 2 must be true.\n"
    "False: Sentence 1 rules Sentence 2 out.\n"
    "Unknown: Sentence 2 might be true, but Sentence 1 does not guarantee it."
)
QUESTION = "Based only on Sentence 1, is Sentence 2 true, false or unknown?"
ANSWER_LINE = "Answer with one word: True, False or Unknown."
LABELS = ["True", "False", "Unknown"]

# The obvious entailment questions from the human study (build_items.py, OBVIOUS_NLI).
CHECKS = [
    ("obv_nli:1", "The man was reading a newspaper.", "The man was reading a newspaper.", "True"),
    ("obv_nli:2", "Two dogs were barking.", "Some dogs were barking.", "True"),
    ("obv_nli:3", "The door was locked.", "The door was not locked.", "False"),
]


def build_prompt(tok, premise, hypothesis, prefix):
    user = f"{INSTRUCTIONS}\n\nSentence 1: {premise}\nSentence 2: {hypothesis}\n\n{QUESTION} {ANSWER_LINE}"
    text = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    return text + prefix


@torch.no_grad()
def label_logprobs(model, tok, prompt):
    """Sum of token log-probabilities of each label as the start of the reply."""
    p_ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
    out = {}
    for lab in LABELS:
        l_ids = tok(lab, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
        ids = torch.cat([p_ids, l_ids], dim=1)
        logits = model(ids).logits[0, p_ids.shape[1] - 1:-1].float()
        lp = torch.log_softmax(logits, dim=-1).gather(1, l_ids[0].unsqueeze(1)).sum().item()
        out[lab] = lp
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("items")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--assistant-prefix", default="",
                    help="text appended after the generation prompt, e.g. '</think>\\n\\n' for R1 distills")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = ap.parse_args()
    prefix = args.assistant_prefix.encode().decode("unicode_escape")

    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = getattr(torch, args.dtype) if dev != "cpu" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(dev).eval()
    print(f"{args.model} on {dev} ({dtype})", flush=True)

    rows = [dict(r) for r in csv.DictReader(open(args.items, encoding="utf-8"))]
    rows += [{"nli_id": i, "lemma": "", "cls": "check", "premise": p, "hypothesis": h, "expected": e, "b_version": ""}
             for i, p, h, e in CHECKS]

    out_rows = []
    for n, r in enumerate(rows, 1):
        lp = label_logprobs(model, tok, build_prompt(tok, r["premise"], r["hypothesis"], prefix))
        m = max(lp.values())
        z = sum(math.exp(v - m) for v in lp.values())
        pr = {k: math.exp(v - m) / z for k, v in lp.items()}
        pred = max(lp, key=lp.get)
        out_rows.append({
            "model": args.model, "nli_id": r["nli_id"], "lemma": r["lemma"], "cls": r["cls"],
            "premise": r["premise"], "hypothesis": r["hypothesis"], "expected": r["expected"],
            **{f"lp_{k}": round(v, 4) for k, v in lp.items()},
            **{f"p_{k}": round(v, 4) for k, v in pr.items()},
            "pred": pred, "correct": int(pred == r["expected"]),
            "binary_correct": int((pred == "True") == (r["expected"] == "True")),
        })
        if n % 20 == 0:
            print(f"{n}/{len(rows)}", file=sys.stderr)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    print(f"\n{args.model}")
    print(f"{'class':<15}{'n':>4}{'3-way acc':>11}{'yes/no acc':>12}{'True':>7}{'False':>7}{'Unknown':>9}{'mean p(exp)':>13}")
    for c in ("accomplishment", "activity", "check"):
        rs = [r for r in out_rows if r["cls"] == c]
        if not rs:
            continue
        k = len(rs)
        share = {lab: sum(r["pred"] == lab for r in rs) / k for lab in LABELS}
        pexp = sum(r[f"p_{r['expected']}"] for r in rs) / k
        print(f"{c:<15}{k:>4}{sum(r['correct'] for r in rs) / k:>11.2f}{sum(r['binary_correct'] for r in rs) / k:>12.2f}"
              f"{share['True']:>7.2f}{share['False']:>7.2f}{share['Unknown']:>9.2f}{pexp:>13.2f}")


if __name__ == "__main__":
    main()
