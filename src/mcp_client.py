"""
MCP client: the app's one way to reach the MCP server.

Agents and the staff panel call these small functions. Each one sends a
request to the MCP server (mcp_server/server.py), which does the actual
database work in Weaviate and Supabase.

    search_knowledge_base, create_escalation   -> used by the customer agents
    list_escalations, resolve_escalation       -> used by the staff panel only
"""
import asyncio

from mcp import Client

from src.config import MCP_SERVER_URL


class MCPToolError(Exception):
    """A tool on the MCP server reported an error."""


async def _call_tool_async(name: str, arguments: dict):
    async with Client(MCP_SERVER_URL) as client:
        result = await client.call_tool(name, arguments)

    if result.is_error:
        message = result.content[0].text if result.content else "unknown error"
        raise MCPToolError(f"{name}: {message}")

    data = result.structured_content
    # Tools that return a list come back wrapped as {"result": [...]}
    if isinstance(data, dict) and list(data.keys()) == ["result"]:
        return data["result"]
    return data


def call_tool(name: str, arguments: dict):
    """Call one MCP tool and return its structured result."""
    # The MCP client is async; our agents and Streamlit pages are normal
    # (sync) code, so we run the async call to completion here.
    return asyncio.run(_call_tool_async(name, arguments))


# ── Customer-facing tools ─────────────────────────────────────────────────────

def search_knowledge_base(query: str, domain: str, limit: int = 3) -> list[dict]:
    """Closest FAQ entries for a query, each with content, domain and score."""
    return call_tool("search_knowledge_base", {"query": query, "domain": domain, "limit": limit})


def create_escalation(ticket: str, domain: str, reason: str, context: list[str] | None = None) -> dict:
    """Send a ticket to human staff. Returns ticket_id and status."""
    return call_tool("create_escalation", {
        "ticket": ticket, "domain": domain, "reason": reason, "context": context or [],
    })


# ── Staff-only tools ──────────────────────────────────────────────────────────

def list_escalations() -> list[dict]:
    """All pending escalated tickets, oldest first."""
    return call_tool("list_escalations", {})


def resolve_escalation(ticket_id: str) -> dict:
    """Mark a ticket as resolved."""
    return call_tool("resolve_escalation", {"ticket_id": ticket_id})