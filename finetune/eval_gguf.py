"""
Phase 5, step 2b: evaluate the GGUF model running in llama.cpp's server, on CPU.

1. Start the server in another Terminal tab (CPU only, 4 threads):
     llama-server -m finetune/cloudnest-classifier-q8_0.gguf --port 8090 -t 4 -ngl 0 -c 1024
2. Then run, from the project root:
     python finetune/eval_gguf.py              (prompt cache OFF, the safe default)
     python finetune/eval_gguf.py --cache      (prompt cache ON, to compare)

It sends the SAME prompt as in training (as token IDs, built with the model's own
tokenizer), asks for the probabilities of the next token, and scores the first
token of each label: the same method as eval_local.py --mode fast.

Outputs (finetune/results/): gguf_<name>_predictions.csv, gguf_<name>_summary.json
"""
import argparse
import json
import math
import time
from pathlib import Path

import pandas as pd
import requests
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import AutoTokenizer

ADAPTER = "Akoparna24/cloudnest-ticket-classifier-qwen3.5-0.8b-lora"   # for its tokenizer
LABELS = ["billing", "technical", "general"]
TEST_PATH = Path("evals/data/test_set.csv")
OUT_DIR = Path("finetune/results")
KAGGLE_PREDICTIONS = OUT_DIR / "finetuned_predictions.csv"
MISSING_LOGPROB = -50.0   # a label not in the top-N list is treated as very unlikely

INSTRUCTION = (
    "Classify this CloudNest customer support ticket as billing, technical or general.\n"
    "billing: payments, refunds, invoices, subscription charges, pricing\n"
    "technical: app bugs, crashes, errors, login issues, performance\n"
    "general: support hours, contact, company info, account settings, policies\n"
    "Answer with one word.\n\nTicket: "
)


def build_prompt(tokenizer, ticket: str) -> str:
    messages = [{"role": "user", "content": INSTRUCTION + ticket}]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def scores_from_response(data: dict, first_ids: list[int]):
    """Log-probability of each label's first token from a llama.cpp /completion response.
    Also returns how many labels were missing from the top-N list, and the top token."""
    probs = data.get("completion_probabilities") or data.get("probs")
    top = probs[0].get("top_logprobs", [])
    by_id = {t["id"]: t["logprob"] for t in top}
    scores = [by_id.get(i, MISSING_LOGPROB) for i in first_ids]
    missing = sum(i not in by_id for i in first_ids)
    top_token = top[0].get("token", top[0].get("id")) if top else None
    return scores, missing, top_token


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [v / s for v in e]


class GGUFClassifier:
    def __init__(self, url: str, tokenizer, cache_prompt: bool = False, n_probs: int = 50):
        self.url = url.rstrip("/") + "/completion"
        self.cache_prompt = cache_prompt
        self.n_probs = n_probs
        self.tokenizer = tokenizer
        self.first_ids = [tokenizer(l, add_special_tokens=False)["input_ids"][0] for l in LABELS]
        assert len(set(self.first_ids)) == len(LABELS), "labels must have different first tokens"
        self.session = requests.Session()

    def __call__(self, ticket: str):
        ids = self.tokenizer(build_prompt(self.tokenizer, ticket), add_special_tokens=False)["input_ids"]
        r = self.session.post(self.url, json={
            "prompt": ids, "n_predict": 1, "n_probs": self.n_probs,
            "temperature": 0, "cache_prompt": self.cache_prompt,
        }, timeout=60)
        r.raise_for_status()
        scores, missing, top_token = scores_from_response(r.json(), self.first_ids)
        probs = softmax(scores)
        best = max(range(len(LABELS)), key=lambda i: probs[i])
        return LABELS[best], probs[best], missing, top_token


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8090")
    parser.add_argument("--name", default="q8_0", help="label for the output files")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cache", action="store_true",
                        help="let the server reuse the shared start of the prompt (off by default)")
    parser.add_argument("--n-probs", type=int, default=50, help="how many top tokens to ask for")
    args = parser.parse_args()

    try:
        requests.get(args.url + "/health", timeout=5).raise_for_status()
    except Exception as e:
        raise SystemExit(f"llama-server is not reachable at {args.url} ({e}). Start it first.")

    tokenizer = AutoTokenizer.from_pretrained(ADAPTER)
    classify = GGUFClassifier(args.url, tokenizer, cache_prompt=args.cache, n_probs=args.n_probs)

    df = pd.read_csv(TEST_PATH)
    if args.limit:
        df = df.head(args.limit)
    for t in ["warm up", "I was charged twice", "app crashes"]:
        classify(t)

    print(f"Classifying {len(df)} tickets with llama.cpp ({args.name}, cache_prompt={args.cache}) ...")
    rows = []
    for i, r in enumerate(df.itertuples(index=False), start=1):
        start = time.perf_counter()
        pred, conf, missing, top_token = classify(r.text)
        ms = (time.perf_counter() - start) * 1000
        rows.append({"id": r.id, "text": r.text, "label": r.label, "difficulty": r.difficulty,
                     "source": getattr(r, "source", ""), "pred": pred,
                     "confidence": round(conf, 4), "latency_ms": round(ms, 1),
                     "labels_missing": missing, "top_token": top_token})
        if i % 50 == 0:
            print(f"  {i}/{len(df)}")
    pred_df = pd.DataFrame(rows)

    summary = {
        "model": f"GGUF {args.name} via llama.cpp server (CPU)",
        "n_tickets": len(pred_df),
        "accuracy": round(accuracy_score(pred_df.label, pred_df.pred), 4),
        "macro_f1": round(f1_score(pred_df.label, pred_df.pred, labels=LABELS, average="macro"), 4),
        "accuracy_by_difficulty": {d: round(accuracy_score(g.label, g.pred), 4) for d, g in pred_df.groupby("difficulty")},
        "accuracy_by_source": {s: round(accuracy_score(g.label, g.pred), 4) for s, g in pred_df.groupby("source")},
        "cache_prompt": args.cache,
        "tickets_with_a_label_missing": int((pred_df.labels_missing > 0).sum()),
        "cpu_latency_ms_p50": round(float(pred_df.latency_ms.quantile(0.50)), 1),
        "cpu_latency_ms_p95": round(float(pred_df.latency_ms.quantile(0.95)), 1),
        "confusion_matrix": {"labels": LABELS,
                             "matrix": confusion_matrix(pred_df.label, pred_df.pred, labels=LABELS).tolist()},
    }
    if KAGGLE_PREDICTIONS.exists():
        kaggle = pd.read_csv(KAGGLE_PREDICTIONS)[["id", "pred"]].rename(columns={"pred": "kaggle_pred"})
        both = pred_df.merge(kaggle, on="id")
        summary["same_prediction_as_kaggle"] = round(float((both.pred == both.kaggle_pred).mean()), 4)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(OUT_DIR / f"gguf_{args.name}_predictions.csv", index=False)
    (OUT_DIR / f"gguf_{args.name}_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== GGUF (llama.cpp) RESULT ===")
    for k in ["model", "cache_prompt", "tickets_with_a_label_missing", "accuracy", "macro_f1", "accuracy_by_difficulty", "accuracy_by_source",
              "cpu_latency_ms_p50", "cpu_latency_ms_p95", "same_prediction_as_kaggle"]:
        if k in summary:
            print(f"{k:28s} {summary[k]}")
    print("\nFor comparison: PyTorch CPU 1,267 ms | Claude prompt v2: 97.6%, 642 ms median")


if __name__ == "__main__":
    main()