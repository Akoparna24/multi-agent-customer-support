"""
Phase 5, step 3: check that src/classifier_client.py (no transformers, text prompt)
gives the SAME answers as the verified token-ID method in eval_gguf.py.

Needs llama-server running on port 8090 with the fixed GGUF. Run from the project root:
    python finetune/check_string_prompt.py

Check 1: the hand-written prompt text == tokenizer.apply_chat_template(...) for all tickets
Check 2: the server turns that text into exactly the same token IDs as the HF tokenizer
Check 3: predictions match finetune/results/gguf_q8_0_fixed_predictions.csv
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.classifier_client import INSTRUCTION, build_prompt, classify_with_finetuned  # noqa: E402

ADAPTER = "Akoparna24/cloudnest-ticket-classifier-qwen3.5-0.8b-lora"
TEST_PATH = Path("evals/data/test_set.csv")
REFERENCE = Path("finetune/results/gguf_q8_0_fixed_predictions.csv")
URL = os.getenv("CLASSIFIER_URL", "http://localhost:8090").rstrip("/")


def hf_prompt(tokenizer, ticket):
    messages = [{"role": "user", "content": INSTRUCTION + ticket}]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def main():
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER)
    df = pd.read_csv(TEST_PATH)

    # Check 1: same text
    bad_text = [r.id for r in df.itertuples() if build_prompt(r.text) != hf_prompt(tokenizer, r.text.strip())]
    print(f"Check 1  prompt text identical:     {len(df) - len(bad_text)}/{len(df)}")
    if bad_text:
        t = df[df.id == bad_text[0]].text.iloc[0]
        print("  ours:", repr(build_prompt(t)[-120:]))
        print("  HF:  ", repr(hf_prompt(tokenizer, t)[-120:]))
        raise SystemExit("Prompt template differs: send this output to fix PROMPT_TEMPLATE.")

    # Check 2: same token IDs
    bad_ids = 0
    for r in df.itertuples():
        ours = requests.post(f"{URL}/tokenize", json={"content": build_prompt(r.text), "add_special": True},
                             timeout=10).json()["tokens"]
        hf = tokenizer(hf_prompt(tokenizer, r.text.strip()), add_special_tokens=False)["input_ids"]
        bad_ids += ours != hf
    print(f"Check 2  token IDs identical:       {len(df) - bad_ids}/{len(df)}")

    # Check 3: same predictions
    ref = pd.read_csv(REFERENCE).set_index("id")
    same, times = 0, []
    for r in df.itertuples():
        start = time.perf_counter()
        label, conf = classify_with_finetuned(r.text)
        times.append((time.perf_counter() - start) * 1000)
        same += label == ref.loc[r.id, "pred"]
    print(f"Check 3  same prediction as before: {same}/{len(df)}")
    print(f"         median latency:            {pd.Series(times).median():.0f} ms")
    print("\nALL CHECKS PASSED" if not bad_text and bad_ids == 0 and same == len(df) else "\nSOME CHECKS FAILED")


if __name__ == "__main__":
    main()