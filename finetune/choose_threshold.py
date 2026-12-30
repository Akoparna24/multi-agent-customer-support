"""
Phase 5, part D: choose the confidence threshold for the hybrid router.

Hybrid router:  fine-tuned model first; if its confidence < THRESHOLD -> ask Claude (prompt v2).

Needs: the classifier container running (docker compose up -d classifier) and your
ANTHROPIC_API_KEY in .env (only a few Claude calls, for low-confidence validation tickets).
Run from the project root:
    python finetune/choose_threshold.py

Steps
 1. Fine-tuned model on the VALIDATION set (244 tickets, not used for the final scores).
 2. Claude prompt v2 on the validation tickets the model is not sure about (< 0.99).
 3. Choose the threshold on validation: highest hybrid accuracy, ties -> lowest threshold
    (= fewest Claude calls).
 4. If validation is too easy to choose from (the model makes < 5 mistakes there),
    say so and ALSO estimate with cross-validation on the test set: choose the threshold
    on one half, score it on the other half, repeated 50 times. No ticket is ever scored
    by a threshold that was chosen using that same ticket.
 5. Score the router on the TEST set (fine-tuned predictions from the container +
    saved Claude prompt v2 predictions, run 1) and save a summary.

Outputs (finetune/results/): router_val_predictions.csv, router_test_predictions.csv,
                             router_summary.json
"""
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.classifier_client import classify_with_finetuned  # noqa: E402

LABELS = ["billing", "technical", "general"]
VAL_PATH = Path("finetune/data/val.jsonl")
TEST_PATH = Path("evals/data/test_set.csv")
CLAUDE_TEST = Path("evals/results/baseline_v2_20261211_224305_predictions.csv")
OUT_DIR = Path("finetune/results")
THRESHOLDS = [0.0, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99, 1.01]
CLAUDE_COST_PER_1K = 0.3175   # USD, prompt v2 (evals/results/baseline_v2_..._summary.json)
MIN_VAL_MISTAKES = 5


def claude_v2(ticket: str) -> str:
    from src.supervisor import classify_ticket_raw
    raw, _, _ = classify_ticket_raw(ticket, prompt_version="v2")
    label = raw.strip().lower()
    return label if label in LABELS else "general"   # same rule as the app


def run_finetuned(texts):
    preds, confs, ms = [], [], []
    for i, t in enumerate(texts, 1):
        start = time.perf_counter()
        p, c = classify_with_finetuned(t)
        ms.append((time.perf_counter() - start) * 1000)
        preds.append(p)
        confs.append(c)
        if i % 50 == 0:
            print(f"    {i}/{len(texts)}")
    return preds, confs, ms


def hybrid(df, t):
    """Accuracy and share sent to Claude when tickets with confidence < t go to Claude."""
    to_claude = df.ft_conf < t
    final = df.ft_pred.where(~to_claude, df.claude_pred)
    return (final == df.label).mean(), to_claude.mean()


def choose(df):
    """Highest hybrid accuracy; ties -> lowest threshold (fewest Claude calls)."""
    best_t, best_acc = None, -1.0
    for t in THRESHOLDS:
        acc, _ = hybrid(df, t)
        if acc > best_acc + 1e-12:
            best_t, best_acc = t, acc
    return best_t


def table(df, title):
    print(f"\n{title}")
    print(f"  {'threshold':>9} {'to Claude':>10} {'accuracy':>9}")
    for t in THRESHOLDS:
        acc, share = hybrid(df, t)
        name = "never" if t == 0.0 else ("always" if t > 1 else f"{t:.2f}")
        print(f"  {name:>9} {share:>9.1%} {acc:>9.1%}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1-2. Validation set
    val_file = OUT_DIR / "router_val_predictions.csv"
    if val_file.exists():
        val = pd.read_csv(val_file)
        print(f"Using saved validation predictions ({val_file}). Delete it to run again.")
    else:
        val = pd.read_json(VAL_PATH, lines=True)[["text", "label"]]
        print(f"1. Fine-tuned model on {len(val)} validation tickets ...")
        val["ft_pred"], val["ft_conf"], _ = run_finetuned(val.text.tolist())
        unsure = val.ft_conf < 0.99
        print(f"2. Claude prompt v2 on the {unsure.sum()} validation tickets with confidence < 0.99 ...")
        val["claude_pred"] = val.ft_pred   # placeholder: never used, these are never sent to Claude
        for i in val.index[unsure]:
            val.loc[i, "claude_pred"] = claude_v2(val.text[i])
            time.sleep(0.5)
        val.to_csv(val_file, index=False)

    val_mistakes = int((val.ft_pred != val.label).sum())
    table(val, f"VALIDATION ({len(val)} tickets; fine-tuned model alone makes {val_mistakes} mistakes)")
    t_val = choose(val)
    print(f"  -> chosen on validation: {t_val}")

    # Test set: fine-tuned (container) + Claude v2 run 1
    test = pd.read_csv(TEST_PATH)[["id", "text", "label", "difficulty"]]
    print(f"\n3. Fine-tuned model (container) on {len(test)} test tickets ...")
    test["ft_pred"], test["ft_conf"], test["ft_ms"] = run_finetuned(test.text.tolist())
    claude = pd.read_csv(CLAUDE_TEST)
    claude = claude[claude.run == 1][["id", "pred", "latency_ms"]].rename(
        columns={"pred": "claude_pred", "latency_ms": "claude_ms"})
    test = test.merge(claude, on="id")
    test.to_csv(OUT_DIR / "router_test_predictions.csv", index=False)

    # 4. Cross-validation on test if validation is too easy
    cv = None
    if val_mistakes < MIN_VAL_MISTAKES:
        print(f"\nValidation is too easy to choose from ({val_mistakes} mistakes < {MIN_VAL_MISTAKES}):")
        print("estimating with 2-fold cross-validation on the test set, 50 random splits ...")
        rng = random.Random(42)
        accs, shares, chosen = [], [], []
        for _ in range(50):
            ids = test.id.tolist()
            rng.shuffle(ids)
            halves = [set(ids[: len(ids) // 2]), set(ids[len(ids) // 2:])]
            for a, b in [(0, 1), (1, 0)]:
                t = choose(test[test.id.isin(halves[a])])
                acc, share = hybrid(test[test.id.isin(halves[b])], t)
                accs.append(acc); shares.append(share); chosen.append(t)
        cv = {"accuracy_mean": round(sum(accs) / len(accs), 4),
              "to_claude_mean": round(sum(shares) / len(shares), 4),
              "thresholds_chosen": pd.Series(chosen).value_counts().sort_index().to_dict()}
        print(f"  cross-validated hybrid accuracy: {cv['accuracy_mean']:.1%}, "
              f"sent to Claude: {cv['to_claude_mean']:.1%}")
        print(f"  thresholds chosen across splits: {cv['thresholds_chosen']}")

    table(test, "TEST (for information: shows every threshold)")

    # 5. Summary for the validation-chosen threshold, and the deployment choice
    t_deploy = t_val if cv is None else choose(test)
    rows = {}
    for name, t in [("finetuned_only", 0.0), ("claude_v2_only", 1.01),
                    (f"hybrid_t{t_val}_val_chosen", t_val), (f"hybrid_t{t_deploy}_deploy", t_deploy)]:
        to_claude = test.ft_conf < t
        acc, share = hybrid(test, t)
        if t > 1:   # Claude only: the model is never asked
            latency = test.claude_ms
        else:       # the router always asks the model first, then Claude if unsure
            latency = test.ft_ms + test.claude_ms.where(to_claude, 0)
        rows[name] = {"threshold": t, "accuracy": round(acc, 4), "to_claude": round(share, 4),
                      "latency_ms_p50": round(float(latency.median()), 1),
                      "latency_ms_mean": round(float(latency.mean()), 1),
                      "cost_usd_per_1k": round(share * CLAUDE_COST_PER_1K, 4)}
    summary = {"val_mistakes_finetuned": val_mistakes, "threshold_val_chosen": t_val,
               "threshold_deploy": t_deploy, "cross_validation_on_test": cv, "test": rows,
               "note": "Test latency combines the container run with Claude's saved latencies (Dec 11 run)."}
    (OUT_DIR / "router_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== ROUTER RESULT (test set) ===")
    print(f"  {'':28} {'threshold':>9} {'accuracy':>9} {'to Claude':>10} {'p50 ms':>8} {'mean ms':>8} {'$/1K':>7}")
    for name, r in rows.items():
        print(f"  {name:28} {r['threshold']:>9} {r['accuracy']:>9.1%} {r['to_claude']:>10.1%} "
              f"{r['latency_ms_p50']:>8.0f} {r['latency_ms_mean']:>8.0f} {r['cost_usd_per_1k']:>7.4f}")
    if cv:
        print(f"\n  Honest estimate for the deployed threshold (cross-validated): {cv['accuracy_mean']:.1%} accuracy, "
              f"{cv['to_claude_mean']:.1%} to Claude")


if __name__ == "__main__":
    main()