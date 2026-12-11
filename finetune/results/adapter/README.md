                                                                         ---
base_model: Qwen/Qwen3.5-0.8B
library_name: peft
license: apache-2.0
language:
- en
- hi
tags:
- lora
- peft
- text-classification
- customer-support
- ticket-routing
---

# CloudNest ticket classifier (Qwen3.5-0.8B + LoRA)

A LoRA adapter for [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) that routes a customer
support ticket to **billing**, **technical** or **general**. It was built as the routing step of a
[multi-agent customer support system](https://github.com/Akoparna24/multi-agent-customer-support), to replace
an LLM API call for ticket classification.

On a fixed 250-ticket test set it **matches Claude Haiku 4.5's accuracy** (96.4% vs 95.6%) and is
**noticeably better on hard tickets** (94.0% vs 88.1%), while being small enough to run on your own hardware.

> CloudNest is a fictional cloud storage company. All training and test tickets are synthetic or written
> for this project; none are real customer messages.

## Results

Same 250-ticket test set and same metrics for both models.

| Metric | Claude Haiku 4.5 (prompt) | This model |
| --- | --- | --- |
| Accuracy | 95.6% | **96.4%** |
| Macro-F1 | 0.956 | **0.964** |
| Easy tickets (183) | **98.4%** | 97.3% |
| Hard tickets (67) | 88.1% | **94.0%** |
| Rewritten, casual/angry tickets (74) | 94.6% | 94.6% |
| Median latency | 717 ms (API) | 157 ms (T4 GPU) |

Notes on reading these numbers:
- The overall difference is 2 tickets out of 250, so the fair summary is that the two models **match**.
- The gain on hard tickets (typos, Hinglish, multi-issue messages, company tie-breaker rules) is the clearer result.
- The two models make almost completely **different mistakes** (1 shared mistake out of 9), which makes them a good pair for a confidence-based fallback.
- Latency was measured on a GPU; CPU latency has not been measured yet.

## Labels

| Label | Covers |
| --- | --- |
| billing | payments, refunds, invoices, subscription charges, pricing, promo codes |
| technical | app bugs, crashes, errors, login problems, performance, pages that won't load |
| general | support hours, contact details, company information, account settings, policies |

Tie-breaker rules the model learned, for example: *paid but plan not unlocked → billing*;
*two problems in one message → the one that blocks using the product, otherwise the first mentioned*;
*changing a password by choice → general, a password problem → technical*.

## Training

| | |
| --- | --- |
| Data | 2,191 training and 244 validation tickets |
| Data source | Generated with `openai/gpt-oss-120b` and `openai/gpt-oss-20b` on Groq, 20 tickets per call, one label per call, 12 writing styles (including typos, Hinglish, very short and angry messages) |
| Cleaning | Plain-character normalisation, exact and near-duplicate removal (MiniLM embeddings, cosine > 0.92), leakage removal against the test set (cosine > 0.85; 65 tickets removed) |
| Label check | Random sample of 100 checked by hand: 0 clearly wrong, 4 borderline |
| Method | Supervised fine-tuning with LoRA; loss on the answer tokens only |
| LoRA | r = 16, alpha = 32, dropout = 0.05, all linear layers |
| Training | 2 epochs, learning rate 2e-4 (cosine, 5% warmup), effective batch size 16, fp16, max length 256 |
| Hardware | 1 × NVIDIA T4 (Kaggle), about 20 minutes |
| Final validation loss | 0.016 (still falling at the end of training) |

## How to use

The model scores each of the three labels and returns the most likely one with a confidence score.
Use exactly this prompt format, since it's the one the adapter was trained on.

```python
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "Qwen/Qwen3.5-0.8B"
ADAPTER = "Akoparna24/cloudnest-ticket-classifier-qwen3.5-0.8b-lora"
LABELS = ["billing", "technical", "general"]

tokenizer = AutoTokenizer.from_pretrained(ADAPTER)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32)
model = PeftModel.from_pretrained(model, ADAPTER).eval()

INSTRUCTION = (
    "Classify this CloudNest customer support ticket as billing, technical or general.\n"
    "billing: payments, refunds, invoices, subscription charges, pricing\n"
    "technical: app bugs, crashes, errors, login issues, performance\n"
    "general: support hours, contact, company info, account settings, policies\n"
    "Answer with one word.\n\nTicket: "
)

def build_prompt(ticket):
    messages = [{"role": "user", "content": INSTRUCTION + ticket}]
    return tokenizer.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)

label_ids = [tokenizer(l, add_special_tokens=False)["input_ids"] for l in LABELS]

@torch.no_grad()
def classify(ticket):
    prompt_ids = tokenizer(build_prompt(ticket), add_special_tokens=False)["input_ids"]
    scores = []
    for ids in label_ids:
        input_ids = torch.tensor([prompt_ids + ids])
        logprobs = F.log_softmax(model(input_ids=input_ids).logits[0].float(), dim=-1)
        start = len(prompt_ids)
        scores.append(sum(logprobs[start + j - 1, tok].item() for j, tok in enumerate(ids)))
    probs = F.softmax(torch.tensor(scores), dim=0)
    best = int(probs.argmax())
    return LABELS[best], float(probs[best])

print(classify("I paid for Pro but it still shows the free plan"))   # ('billing', 0.99...)
```

## Limitations

- **No real customer data.** Training tickets are model-generated and the test set was written for the project, so accuracy on real messages may be lower.
- **Confident mistakes.** 4 of the 9 test mistakes had confidence above 0.96, so a confidence threshold won't catch every error.
- **Known weak spots:** complaints phrased as questions ("How long will the servers be down?") are sometimes labelled general, and some company questions ("Do you have an affiliate program?") are sometimes labelled billing.
- **Fixed categories.** The model always picks one of the three labels. It can't say "none of these", so filter out non-support messages first.
- **Small test set.** With 250 tickets, differences of a few tickets aren't statistically meaningful. Results are from a single training run.
- **Domain-specific.** Trained for one fictional company's categories and rules; it isn't a general-purpose ticket classifier.

## Intended use

Routing support tickets for the CloudNest demo system, ideally together with a larger model as a fallback
when confidence is low. Not intended for decisions that affect customers without human or larger-model review.
