import json
from datetime import datetime
from supabase import create_client
from rich.console import Console
from src.config import SUPABASE_URL, SUPABASE_KEY

console = Console()

supabase = create_client(
    SUPABASE_URL,
    SUPABASE_KEY
)

def escalate_ticket(ticket: str, domain: str, context: list, reason: str = "") -> dict:
    """Save a ticket to Supabase for human review."""

    escalated = {
        "id":        datetime.now().strftime("%Y%m%d%H%M%S"),
        "ticket":    ticket,
        "domain":    domain,
        "reason":    reason,
        "context":   json.dumps(context),
        "status":    "pending",
        "timestamp": datetime.now().isoformat(),
    }

    supabase.table("escalated_tickets").insert(escalated).execute()
    console.print(f"Ticket escalated to Supabase — ID: {escalated['id']}")
    return escalated


def get_escalated_tickets() -> list:
    """Return all pending escalated tickets from Supabase."""
    response = supabase.table("escalated_tickets")\
        .select("*")\
        .eq("status", "pending")\
        .execute()
    return response.data


def get_ticket(ticket_id: str) -> dict | None:
    """Return one escalated ticket by ID, or None if it doesn't exist."""
    response = supabase.table("escalated_tickets")\
        .select("*")\
        .eq("id", ticket_id)\
        .execute()
    return response.data[0] if response.data else None


def resolve_ticket(ticket_id: str) -> bool:
    """Mark a ticket as resolved in Supabase."""
    supabase.table("escalated_tickets")\
        .update({"status": "resolved"})\
        .eq("id", ticket_id)\
        .execute()
    console.print(f"Ticket {ticket_id} resolved!")
    return True