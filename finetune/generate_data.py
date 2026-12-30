"""
Phase 4, step 1a: generate labelled training tickets with free Groq models.

Run from the project root (needs GROQ_API_KEY in .env):
    python finetune/generate_data.py            # generate everything
    python finetune/generate_data.py --dry-run  # only show the plan

Output: finetune/data/train_raw.jsonl  (one ticket per line)

- Each API call asks for 20 tickets of ONE label, built from a few topics and
  writing styles, so the data is varied.
- Two Groq models take turns (each model has its own free daily limit, and two
  models write in two different styles).
- Safe to stop and restart: finished calls are skipped.
- Test-set tickets are never shown to the generator (no leakage).
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

OUT_PATH = Path("finetune/data/train_raw.jsonl")
MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
TICKETS_PER_CALL = 20
CALLS_PER_LABEL = 40          # 40 x 20 = 800 tickets per label
HARD_RULE_CALLS = 15          # extra calls for tie-breaker cases
PAUSE_SECONDS = 8             # stay under the free tokens-per-minute limit
SEED = 42

COMPANY = (
    "CloudNest is a cloud storage and file-sharing app (Android, iOS, web, desktop) "
    "based in Bengaluru, India. Plans: Free (5 GB), Basic Rs 199/month, Pro Rs 499/month, "
    "Business Rs 999/user/month. Payments by card, UPI, net banking, PayPal; EMI on annual plans. "
    "Most customers are in India."
)

RULES = """CATEGORIES
- billing: payment issues, refunds, invoices, subscription charges, pricing
- technical: app bugs, crashes, errors, login issues, performance problems
- general: working hours, contact info, company info, account settings, policies

TIE-BREAKER RULES
1. Two problems in one message: label the one blocking the customer from using the
   product; if neither blocks, label the first one mentioned.
2. Paid but a feature/plan is not unlocked: billing.
3. Password or login problems: technical. Profile/settings changes: general.
4. Price questions: billing.
5. Promo codes, coupons and discounts: billing.
6. Questions about the refund policy: billing (refunds beat "policy").
7. A page or screen that won't load is technical, even if it is the payment page.
8. Changing a password by choice (not a problem): general."""

TOPICS = {
    "billing": [
        "charged twice / duplicate charge", "refund request", "refund not received yet",
        "asking how long a refund takes", "invoice or receipt needed", "GST invoice with company details",
        "cancel subscription / stop auto-renewal", "charged after cancelling", "charged after free trial",
        "price of a plan", "difference between plans", "yearly vs monthly discount",
        "payment methods (UPI, PayPal, cards)", "EMI options", "card declined at checkout",
        "money deducted but payment shows failed", "paid but plan not upgraded",
        "bill went up / price increase", "unknown or pending charge on statement",
        "change card or payment method", "change billing date", "team seats billed wrong",
        "student or non-profit discount", "promo code or coupon not applied",
        "upgrade or downgrade mid-month charges", "currency or tax on the bill",
    ],
    "technical": [
        "can't log in / wrong password error", "OTP not received", "password reset link expired or not arriving",
        "account locked after failed logins", "2FA code rejected", "account hacked, can't get in",
        "app crashes on a specific screen", "app won't open after update", "app very slow",
        "stuck on loading screen / blank white screen", "error codes (401, 404, 500, 503)",
        "session expired / logged out repeatedly", "files not syncing between devices",
        "upload fails or stuck at 99%", "files or drafts disappeared", "notifications not working or duplicated",
        "app won't install / device not compatible", "website broken in a browser",
        "search not working", "images, video or audio not loading", "battery or storage drain",
        "export or download feature broken", "camera or permission problems", "screen flickering or UI glitches",
    ],
    "general": [
        "support hours / holiday hours", "how to contact support (phone, WhatsApp, email)",
        "office locations / where the company is based", "what the company does / who founded it",
        "support languages", "change email, name, phone or profile picture", "change app language or time zone",
        "notification or newsletter preferences", "make profile private / hide online status",
        "how to turn on two-factor authentication", "log out of all devices", "delete or deactivate account",
        "download a copy of my data", "where data is stored / privacy / data sharing",
        "GDPR or data protection questions", "minimum age to use the app", "inactive accounts policy",
        "report abuse or another user", "terms of service / community guidelines", "jobs, partnerships, media",
        "use account on multiple devices / transfer account", "give feedback or suggestions",
        "is there a mobile app or only a website", "change password by choice from settings",
    ],
}

# Tie-breaker situations with a fixed correct label
HARD_CASES = [
    ("billing", "two problems: a billing problem mentioned first plus a minor app annoyance that does not block use"),
    ("technical", "two problems: a billing complaint plus the app not opening at all (app not opening blocks use)"),
    ("general", "two problems: an account-settings request first plus a minor slowness that does not block use"),
    ("billing", "paid for or upgraded a plan but premium features or storage are still locked"),
    ("technical", "paid plan is active and features are unlocked, but those features crash"),
    ("billing", "a card declined or payment error message (sounds technical but is a payment issue)"),
    ("technical", "the payment or checkout page itself won't load or keeps spinning"),
    ("billing", "promo code, coupon or discount not working at checkout"),
    ("billing", "asking about the refund policy"),
    ("general", "how to change password from settings by choice (not a problem)"),
    ("technical", "can't log in, even though they mention billing or settings"),
    ("general", "how to turn on two-factor authentication or log out of all devices (settings how-to)"),
    ("general", "unsubscribe from newsletter or marketing emails (sounds like billing but is settings)"),
    ("general", "worried about a data leak or safety of the app (policy question, not a bug)"),
    ("billing", "very short or vague money complaint, e.g. one or two words"),
]

STYLES = {
    "easy": [
        "polite and clear, one or two sentences",
        "casual and friendly",
        "formal business customer",
        "detailed, three to four sentences with specifics (amounts, dates, device)",
        "frustrated but clear",
    ],
    "hard": [
        "very short: one to four words, no punctuation",
        "many spelling mistakes and typos",
        "Hinglish (Hindi words in Latin script mixed with English)",
        "angry, with mild swearing like wtf or damn",
        "long rambling rant where the real problem only appears at the end",
        "uses words that sound like another category but the real issue is this category",
        "all lowercase text-message style with abbreviations (u, pls, abt)",
    ],
}


def build_jobs():
    """The full, fixed list of API calls. Same seed = same plan every time."""
    rng = random.Random(SEED)
    jobs = []
    for label, topics in TOPICS.items():
        for i in range(CALLS_PER_LABEL):
            hard = i % 3 == 0          # about one call in three is "hard" styles
            jobs.append({
                "job_id": f"{label}-{i:03d}",
                "label": label,
                "topics": rng.sample(topics, 4),
                "difficulty": "hard" if hard else "easy",
                "styles": rng.sample(STYLES["hard" if hard else "easy"], 3),
            })
    for i in range(HARD_RULE_CALLS):
        label, situation = HARD_CASES[i]
        jobs.append({
            "job_id": f"rule-{i:03d}",
            "label": label,
            "topics": [situation],
            "difficulty": "hard",
            "styles": rng.sample(STYLES["hard"] + STYLES["easy"], 3),
        })
    for n, job in enumerate(jobs):
        job["model"] = MODELS[n % len(MODELS)]
    return jobs


def build_prompt(job):
    topics = "\n".join(f"- {t}" for t in job["topics"])
    styles = "\n".join(f"- {s}" for s in job["styles"])
    return f"""You write realistic customer support messages for training a ticket classifier.

COMPANY: {COMPANY}

{RULES}

Write {TICKETS_PER_CALL} different messages that a customer might send. Every message must
belong to the category "{job['label']}" according to the rules above.

Cover these situations (spread the messages across them):
{topics}

Use these writing styles (spread the messages across them):
{styles}

Requirements:
- Each message is something a real customer would type into a support chat.
- Make every message clearly different: different wording, details and lengths.
- Do not mention the category name, and do not number the messages.
- Do not copy the situation descriptions word for word.

Return only JSON in this exact format:
{{"tickets": [{{"text": "..."}}, {{"text": "..."}}]}}"""


def parse_tickets(raw: str) -> list[str]:
    """Pull the ticket texts out of the model's JSON reply."""
    start, end = raw.find("{"), raw.rfind("}")
    data = json.loads(raw[start:end + 1])
    texts = []
    for item in data.get("tickets", []):
        text = item.get("text", "") if isinstance(item, dict) else str(item)
        text = " ".join(text.split())
        if text:
            texts.append(text)
    return texts


def done_job_ids() -> set[str]:
    if not OUT_PATH.exists():
        return set()
    with OUT_PATH.open() as f:
        return {json.loads(line)["job_id"] for line in f if line.strip()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="show the plan and one prompt, then stop")
    args = parser.parse_args()

    jobs = build_jobs()
    done = done_job_ids()
    todo = [j for j in jobs if j["job_id"] not in done]
    print(f"{len(jobs)} calls planned ({len(jobs) * TICKETS_PER_CALL} tickets); "
          f"{len(done)} done, {len(todo)} to go.")

    if args.dry_run:
        print("\nExample prompt:\n" + "-" * 60 + "\n" + build_prompt(jobs[0]))
        return

    from groq import Groq
    client = Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=6)  # retries wait on 429s
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    for n, job in enumerate(todo, start=1):
        try:
            response = client.chat.completions.create(
                model=job["model"],
                messages=[{"role": "user", "content": build_prompt(job)}],
                temperature=1.0,
                reasoning_effort="low",
                response_format={"type": "json_object"},
                max_completion_tokens=3000,
            )
            texts = parse_tickets(response.choices[0].message.content)
        except Exception as e:  # keep going; a failed call can be rerun later
            print(f"[{n}/{len(todo)}] {job['job_id']} FAILED: {e}")
            time.sleep(PAUSE_SECONDS)
            continue

        with OUT_PATH.open("a") as f:
            for text in texts:
                f.write(json.dumps({
                    "job_id": job["job_id"], "text": text, "label": job["label"],
                    "difficulty": job["difficulty"], "model": job["model"],
                }, ensure_ascii=False) + "\n")
        print(f"[{n}/{len(todo)}] {job['job_id']} ({job['model']}): {len(texts)} tickets")
        time.sleep(PAUSE_SECONDS)

    left = len(jobs) - len(done_job_ids())
    print(f"\nFinished. {left} calls still missing" + (" - run again to retry them." if left else "."))


if __name__ == "__main__":
    main()