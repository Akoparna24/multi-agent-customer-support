"""
Client for the fine-tuned ticket classifier (Qwen3.5-0.8B + LoRA, 8-bit GGUF),
served by llama.cpp's llama-server.

    from src.classifier_client import classify_with_finetuned
    label, confidence = classify_with_finetuned("I was charged twice")

It needs no PyTorch or transformers: the server holds the model and its tokenizer.
We build the SAME prompt text as in training, send it to /completion, ask for the
probabilities of the next token, and compare the first token of each label
(the method checked by finetune/eval_gguf.py: 96.4% on the test set).

Settings (environment variables):
    CLASSIFIER_URL      default http://localhost:8090  (in Docker Compose: http://classifier:8080)
    CLASSIFIER_TIMEOUT  seconds, default 5
"""
import math
import os
from functools import lru_cache

import requests

LABELS = ["billing", "technical", "general"]
MISSING_LOGPROB = -50.0   # a label not in the top-N list is treated as very unlikely
N_PROBS = 50

# Must be IDENTICAL to the prompt used in training (Kaggle notebook, cell 4)
INSTRUCTION = (
    "Classify this CloudNest customer support ticket as billing, technical or general.\n"
    "billing: payments, refunds, invoices, subscription charges, pricing\n"
    "technical: app bugs, crashes, errors, login issues, performance\n"
    "general: support hours, contact, company info, account settings, policies\n"
    "Answer with one word.\n\nTicket: "
)

# Qwen3.5's chat format with thinking switched off, written out by hand so the app
# doesn't need the tokenizer library. finetune/check_string_prompt.py proves that it
# matches tokenizer.apply_chat_template(..., enable_thinking=False) token for token.
PROMPT_TEMPLATE = (
    "<|im_start|>user\n{content}<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)


class ClassifierUnavailable(Exception):
    """The classifier server could not be reached or gave an unusable answer."""


def _url() -> str:
    return os.getenv("CLASSIFIER_URL", "http://localhost:8090").rstrip("/")


def _timeout() -> float:
    return float(os.getenv("CLASSIFIER_TIMEOUT", "5"))


def _clean(ticket: str) -> str:
    # A ticket must not be able to inject chat control tokens like <|im_end|>
    return ticket.replace("<|", "< |").strip()


def build_prompt(ticket: str) -> str:
    return PROMPT_TEMPLATE.format(content=INSTRUCTION + _clean(ticket))


@lru_cache(maxsize=None)
def _label_first_ids(url: str) -> tuple:
    """First token ID of each label, asked from the server once and remembered."""
    ids = []
    for label in LABELS:
        r = requests.post(f"{url}/tokenize", json={"content": label, "add_special": False},
                          timeout=_timeout())
        r.raise_for_status()
        ids.append(r.json()["tokens"][0])
    if len(set(ids)) != len(LABELS):
        raise ClassifierUnavailable("labels must have different first tokens")
    return tuple(ids)


def _softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [v / s for v in e]


def classify_with_finetuned(ticket: str) -> tuple[str, float]:
    """Return (label, confidence between 0 and 1). Raises ClassifierUnavailable on failure."""
    url = _url()
    try:
        first_ids = _label_first_ids(url)
        r = requests.post(f"{url}/completion", json={
            "prompt": build_prompt(ticket), "n_predict": 1, "n_probs": N_PROBS,
            "temperature": 0, "cache_prompt": False,
        }, timeout=_timeout())
        r.raise_for_status()
        data = r.json()
        probs = data.get("completion_probabilities") or data.get("probs")
        top = probs[0].get("top_logprobs", [])
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as e:
        raise ClassifierUnavailable(f"classifier at {url} failed: {e}") from e

    by_id = {t["id"]: t["logprob"] for t in top}
    if not any(i in by_id for i in first_ids):
        raise ClassifierUnavailable("none of the labels was among the model's top tokens")
    scores = _softmax([by_id.get(i, MISSING_LOGPROB) for i in first_ids])
    best = max(range(len(LABELS)), key=lambda i: scores[i])
    return LABELS[best], scores[best]


def is_available() -> bool:
    try:
        return requests.get(f"{_url()}/health", timeout=2).ok
    except requests.RequestException:
        return False