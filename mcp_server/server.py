"""
MCP server for the CloudNest customer support system.

It exposes the system's abilities as MCP tools, so any MCP client can use
them: our LangGraph agents, Claude Desktop, MCP Inspector, and so on.

Run from the project root:
    python mcp_server/server.py
Then connect a client to:  http://localhost:8000/mcp

Tools
  Customer-facing:  search_knowledge_base, create_escalation, get_ticket_status
  Staff-only:       list_escalations, resolve_escalation
"""
import os
import sys
from pathlib import Path
from typing import Literal

# Make "src" importable when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import BaseModel
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from src.knowledge_base import get_weaviate_client, search_documents
from src.escalation import escalate_ticket, get_escalated_tickets, get_ticket, resolve_ticket

Domain = Literal["billing", "technical", "general"]


# ── Result shapes ─────────────────────────────────────────────────────────────
# Typed results tell MCP clients exactly what each tool returns.

class SearchResult(BaseModel):
    content: str     # the FAQ entry (question + answer)
    domain: str
    score: float     # relevance, 0-1 (higher = more relevant)


class EscalationCreated(BaseModel):
    ticket_id: str
    status: str


class TicketStatus(BaseModel):
    ticket_id: str
    domain: str
    status: str      # "pending" or "resolved"
    created: str


class PendingTicket(BaseModel):
    ticket_id: str
    domain: str
    ticket: str
    reason: str
    created: str

mcp = MCPServer(
    "cloudnest-support",
    instructions=(
        "Tools for CloudNest customer support: search the support knowledge "
        "base, escalate tickets to human staff, and check escalated tickets."
    ),
)

# One Weaviate connection, shared by all tool calls
weaviate_client = get_weaviate_client()


# ── Customer-facing tools ─────────────────────────────────────────────────────

@mcp.tool()
def search_knowledge_base(query: str, domain: Domain, limit: int = 3) -> list[SearchResult]:
    """
    Search CloudNest's support knowledge base for FAQ answers.

    Use this to find information before answering a customer.
    - query:  the customer's question, in their own words
    - domain: which knowledge base to search: billing (payments, refunds,
              plans, invoices), technical (login, errors, crashes, sync) or
              general (support hours, contact, account settings, policies)
    - limit:  how many results to return (1-10)

    Returns a list of matching FAQ entries with a relevance score (0-1).
    """
    limit = max(1, min(limit, 10))
    chunks = search_documents(weaviate_client, query, domain=domain, limit=limit)
    return [SearchResult(content=chunk["content"], domain=chunk["domain"], score=chunk["score"]) for chunk in chunks]


@mcp.tool()
def create_escalation(
    ticket: str, domain: Domain, reason: str, context: list[str] | None = None
) -> EscalationCreated:
    """
    Escalate a customer ticket to the human support team.

    Use this when the knowledge base does not answer the question
    confidently, or the customer needs a human (e.g. a refund exception).
    - ticket: the customer's full message
    - domain: billing, technical or general
    - reason: why it needs a human, in one sentence
    - context: optional knowledge-base entries already found, so staff can
               see what the agent looked at

    Returns the new ticket's ID and status.
    """
    escalated = escalate_ticket(ticket=ticket, domain=domain, context=context or [], reason=reason)
    return EscalationCreated(ticket_id=escalated["id"], status=escalated["status"])


@mcp.tool()
def get_ticket_status(ticket_id: str) -> TicketStatus:
    """
    Check the status of an escalated ticket by its ID.

    Returns the ticket's ID, domain, status (pending or resolved) and when it
    was created. Fails with an error if no ticket has that ID.
    """
    ticket = get_ticket(ticket_id)
    if ticket is None:
        raise ToolError(f"No escalated ticket with ID {ticket_id}")
    return TicketStatus(ticket_id=ticket["id"], domain=ticket["domain"],
                        status=ticket["status"], created=ticket["timestamp"])


# ── Staff-only tools ──────────────────────────────────────────────────────────
# Customer-facing agents are never given these (see Phase 3, step 3).

@mcp.tool()
def list_escalations() -> list[PendingTicket]:
    """
    [Staff only] List all pending escalated tickets, oldest first.
    """
    tickets = get_escalated_tickets()
    tickets.sort(key=lambda t: t["timestamp"])
    return [
        PendingTicket(ticket_id=ticket["id"], domain=ticket["domain"], ticket=ticket["ticket"],
                      reason=ticket["reason"] or "", created=ticket["timestamp"])
        for ticket in tickets
    ]


@mcp.tool()
def resolve_escalation(ticket_id: str) -> TicketStatus:
    """
    [Staff only] Mark an escalated ticket as resolved.
    """
    ticket = get_ticket(ticket_id)
    if ticket is None:
        raise ToolError(f"No escalated ticket with ID {ticket_id}")
    resolve_ticket(ticket_id)
    return TicketStatus(ticket_id=ticket["id"], domain=ticket["domain"],
                        status="resolved", created=ticket["timestamp"])


if __name__ == "__main__":
    # MCP_HOST: 127.0.0.1 on your Mac (only reachable from your machine),
    #           0.0.0.0 in Docker (reachable by other containers)
    mcp.run(
        transport="streamable-http",
        host=os.getenv("MCP_HOST", "127.0.0.1"),
        port=int(os.getenv("MCP_PORT", "8000")),
        stateless_http=True,
    )