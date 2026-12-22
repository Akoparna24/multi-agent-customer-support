"""
Phase 5, step 1: run the published fine-tuned classifier on THIS computer's CPU.

Run from the project root:
    python finetune/eval_local.py                 # all 250 test tickets
    python finetune/eval_local.py --limit 20      # quick try
    python finetune/eval_local.py --mode fast     # faster scoring method (see below)
    python finetune/eval_local.py --mode fast --model-dir finetune/merged   # test the merged folder

What it checks:
  1. The model downloads from Hugging Face and works outside Kaggle.
  2. Accuracy on the test set matches the Kaggle result (96.4%).
  3. How fast it is on a normal CPU (Claude prompt v2: 642 ms median).

Scoring modes:
  full: scores the complete label words, exactly like the Kaggle notebook
        (3 sequences per ticket). Use this to compare with Kaggle.
  fast: one forward pass per ticket, comparing only the first token of each
        label. Usually the same predictions, and faster.

Outputs (finetune/results/):
  local_cpu_<mode>_predictions.csv, local_cpu_<mode>_summary.json
"""
import argparse
import json
import platform
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "Qwen/Qwen3.5-0.8B"
ADAPTER = "Akoparna24/cloudnest-ticket-classifier-qwen3.5-0.8b-lora"
LABELS = ["billing", "technical", "general"]
TEST_PATH = Path("evals/data/test_set.csv")
OUT_DIR = Path("finetune/results")
KAGGLE_PREDICTIONS = OUT_DIR / "finetuned_predictions.csv"

# Must be IDENTICAL to the prompt used in training (Kaggle notebook, cell 4)
INSTRUCTION = (
    "Classify this CloudNest customer support ticket as billing, technical or general.\n"
    "billing: payments, refunds, invoices, subscription charges, pricing\n"
    "technical: app bugs, crashes, errors, login issues, performance\n"
    "general: support hours, contact, company info, account settings, policies\n"
    "Answer with one word.\n\nTicket: "
)


def load_model(model_dir: str = ""):
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER)
    if model_dir:   # an already-merged model folder (e.g. finetune/merged), loaded in float32
        print(f"Loading merged model from {model_dir} on CPU (float32) ...")
        try:
            model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)
        model.eval()
        return model, tokenizer
    print(f"Loading {BASE} + adapter {ADAPTER} on CPU ...")
    try:
        model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    except TypeError:  # older transformers uses torch_dtype
        model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(model, ADAPTER)
    model = model.merge_and_unload()   # fold the adapter into the model: faster inference
    model.eval()
    return model, tokenizer


def build_prompt(tokenizer, ticket: str) -> str:
    messages = [{"role": "user", "content": INSTRUCTION + ticket}]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


class Classifier:
    def __init__(self, model, tokenizer, mode: str):
        self.model, self.tokenizer, self.mode = model, tokenizer, mode
        self.label_ids = [tokenizer(l, add_special_tokens=False)["input_ids"] for l in LABELS]
        first = [ids[0] for ids in self.label_ids]
        if mode == "fast" and len(set(first)) < len(first):
            raise SystemExit("Labels share a first token, so --mode fast can't tell them apart. Use --mode full.")
        self.first_ids = first
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        self.pad_id = pad

    @torch.no_grad()
    def __call__(self, ticket: str):
        prompt_ids = self.tokenizer(build_prompt(self.tokenizer, ticket), add_special_tokens=False)["input_ids"]
        if self.mode == "fast":
            logits = self.model(input_ids=torch.tensor([prompt_ids])).logits[0, -1].float()
            scores = F.log_softmax(logits, dim=-1)[self.first_ids]
        else:  # full: same method as the Kaggle notebook
            seqs = [prompt_ids + ids for ids in self.label_ids]
            width = max(len(s) for s in seqs)
            input_ids = torch.full((len(seqs), width), self.pad_id)
            mask = torch.zeros((len(seqs), width), dtype=torch.long)
            for i, s in enumerate(seqs):
                input_ids[i, :len(s)] = torch.tensor(s)
                mask[i, :len(s)] = 1
            logprobs = F.log_softmax(self.model(input_ids=input_ids, attention_mask=mask).logits.float(), dim=-1)
            start = len(prompt_ids)
            scores = torch.tensor([
                sum(logprobs[i, start + j - 1, tok].item() for j, tok in enumerate(ids))
                for i, ids in enumerate(self.label_ids)
            ])
        probs = F.softmax(scores, dim=0)
        best = int(probs.argmax())
        return LABELS[best], float(probs[best])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "fast"], default="full")
    parser.add_argument("--limit", type=int, default=0, help="only the first N tickets")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
    parser.add_argument("--model-dir", default="",
                        help="test an already-merged model folder instead of base + adapter")
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    model, tokenizer = load_model(args.model_dir)
    classify = Classifier(model, tokenizer, args.mode)

    df = pd.read_csv(TEST_PATH)
    if args.limit:
        df = df.head(args.limit)

    for t in ["warm up", "I was charged twice", "app crashes"]:   # first calls are slower
        classify(t)

    print(f"Classifying {len(df)} tickets on CPU ({torch.get_num_threads()} threads, mode={args.mode}) ...")
    rows = []
    for i, r in enumerate(df.itertuples(index=False), start=1):
        start = time.perf_counter()
        pred, conf = classify(r.text)
        ms = (time.perf_counter() - start) * 1000
        rows.append({"id": r.id, "text": r.text, "label": r.label, "difficulty": r.difficulty,
                     "source": getattr(r, "source", ""), "pred": pred,
                     "confidence": round(conf, 4), "latency_ms": round(ms, 1)})
        if i % 25 == 0:
            print(f"  {i}/{len(df)}  (median so far {pd.Series([x['latency_ms'] for x in rows]).median():.0f} ms)")
    pred_df = pd.DataFrame(rows)

    summary = {
        "model": (f"merged folder {args.model_dir}" if args.model_dir else f"{ADAPTER} (merged)") + ", CPU",
        "machine": f"{platform.system()} {platform.machine()}, {torch.get_num_threads()} threads",
        "mode": args.mode,
        "n_tickets": len(pred_df),
        "accuracy": round(accuracy_score(pred_df.label, pred_df.pred), 4),
        "macro_f1": round(f1_score(pred_df.label, pred_df.pred, labels=LABELS, average="macro"), 4),
        "accuracy_by_difficulty": {d: round(accuracy_score(g.label, g.pred), 4) for d, g in pred_df.groupby("difficulty")},
        "accuracy_by_source": {s: round(accuracy_score(g.label, g.pred), 4) for s, g in pred_df.groupby("source")},
        "cpu_latency_ms_p50": round(float(pred_df.latency_ms.quantile(0.50)), 1),
        "cpu_latency_ms_p95": round(float(pred_df.latency_ms.quantile(0.95)), 1),
        "confusion_matrix": {"labels": LABELS,
                             "matrix": confusion_matrix(pred_df.label, pred_df.pred, labels=LABELS).tolist()},
    }

    # Same predictions as on Kaggle?
    if KAGGLE_PREDICTIONS.exists():
        kaggle = pd.read_csv(KAGGLE_PREDICTIONS)[["id", "pred"]].rename(columns={"pred": "kaggle_pred"})
        both = pred_df.merge(kaggle, on="id")
        summary["same_prediction_as_kaggle"] = round(float((both.pred == both.kaggle_pred).mean()), 4)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"local_cpu_{args.mode}" + ("_mergedfolder" if args.model_dir else "")
    pred_df.to_csv(OUT_DIR / f"{tag}_predictions.csv", index=False)
    (OUT_DIR / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== LOCAL CPU RESULT ===")
    for k in ["model", "machine", "mode", "accuracy", "macro_f1", "accuracy_by_difficulty", "accuracy_by_source",
              "cpu_latency_ms_p50", "cpu_latency_ms_p95", "same_prediction_as_kaggle"]:
        if k in summary:
            print(f"{k:28s} {summary[k]}")
    print("\nFor comparison: Kaggle GPU 96.4% | Claude prompt v2: 97.6%, 642 ms median")


if __name__ == "__main__":
    main()