import anthropic
from rich.console import Console
from src.config import ANTHROPIC_API_KEY

console = Console()

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
MODEL = "claude-haiku-4-5"

def build_prompt(ticket: str) -> str:
    """Prompt v1: the classifier prompt the app uses. Shared with the evaluation script."""
    return f"""You are a customer support ticket classifier.

Classify the following customer ticket into exactly one of these categories:
- billing: payment issues, refunds, invoices, subscription charges, pricing
- technical: app bugs, crashes, errors, login issues, performance problems
- general: working hours, contact info, company info, account settings, policies

Customer ticket: {ticket}

Reply with ONLY one word — either 'billing', 'technical', or 'general'.
No explanation, no punctuation, just the single category word."""


def build_prompt_v2(ticket: str) -> str:
    """
    Prompt v2: v1 plus the tie-breaker rules from evals/LABELING_GUIDELINES.md.
    Used to test "why not just put the rules in the prompt?".
    The rules have NO examples on purpose: the guideline examples are almost
    identical to test tickets, so including them would leak test answers.
    """
    return f"""You are a customer support ticket classifier.

Classify the following customer ticket into exactly one of these categories:
- billing: payment issues, refunds, invoices, subscription charges, pricing
- technical: app bugs, crashes, errors, login issues, performance problems
- general: working hours, contact info, company info, account settings, policies

When a ticket could fit more than one category, apply these rules:
1. Two problems in one message: choose the one that stops the customer from using
   the product. If neither does, choose the one mentioned first.
2. The customer paid, but a plan or feature has not been unlocked: billing.
3. Password or login problems: technical. Changes to the profile or account settings: general.
4. Questions about prices: billing.
5. Promo codes, coupons and discounts: billing.
6. Questions about the refund policy: billing.
7. A page or screen that will not load is technical, even if it is the payment page.
8. Changing a password by choice (not because of a problem): general.

Customer ticket: {ticket}

Reply with ONLY one word — either 'billing', 'technical', or 'general'.
No explanation, no punctuation, just the single category word."""


PROMPTS = {"v1": build_prompt, "v2": build_prompt_v2}


def classify_ticket_raw(ticket: str, prompt_version: str = "v1") -> tuple[str, int, int]:
    """
    Same call as classify_ticket, but returns the model's raw reply plus token
    counts, without hiding invalid replies. Used by evals/run_baseline.py.
    prompt_version: "v1" (what the app uses) or "v2" (v1 + tie-breaker rules).
    """
    response = client.messages.create(
        model=MODEL,
        max_tokens=10,
        messages=[{"role": "user", "content": PROMPTS[prompt_version](ticket)}]
    )
    return (
        response.content[0].text,
        response.usage.input_tokens,
        response.usage.output_tokens,
    )


def classify_ticket(ticket: str) -> str:
    """
    Classify a support ticket into billing, technical, or general.
    Returns one of: 'billing', 'technical', 'general'
    """
    raw, _, _ = classify_ticket_raw(ticket, prompt_version="v2")
    category = raw.strip().lower()

    # Validate — default to general if unexpected response
    if category not in ["billing", "technical", "general"]:
        category = "general"

    console.print(f"Ticket classified as: {category}")
    return category

def supervisor_node(state: dict) -> dict:
    """LangGraph node — classifies ticket."""
    category = classify_ticket(state["ticket"])
    return {"category": category}