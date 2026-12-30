import os
from dotenv import load_dotenv

load_dotenv()
def get_secret(key: str, required: bool = True):
    """Get secret from Streamlit Cloud or local .env"""
    # Try Streamlit secrets first
    try:
        import streamlit as st
        value = st.secrets.get(key)
        if value:
            return value
    except Exception:
        pass

    # Fall back to environment variables
    value = os.getenv(key)
    if value:
        return value

    if not required:
        return None

    raise ValueError(f"Secret '{key}' not found in Streamlit secrets or .env file")


ANTHROPIC_API_KEY = get_secret("ANTHROPIC_API_KEY")
WEAVIATE_URL = get_secret("WEAVIATE_URL")
# Optional: only Weaviate Cloud needs a key. With no key, we connect to a
# local Weaviate (e.g. the "weaviate" container in docker-compose).
WEAVIATE_API_KEY = get_secret("WEAVIATE_API_KEY", required=False)
SUPABASE_URL = get_secret("SUPABASE_URL")
SUPABASE_KEY = get_secret("SUPABASE_KEY")

# Where the MCP server runs. Default: on this machine.
# In Docker Compose this is http://mcp-server:8000/mcp
MCP_SERVER_URL = get_secret("MCP_SERVER_URL", required=False) or "http://localhost:8000/mcp"