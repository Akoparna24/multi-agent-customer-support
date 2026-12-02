"""
Load the CloudNest FAQ files into Weaviate, but only if they aren't loaded yet.

Run from the project root:
    python scripts/seed_knowledge_base.py

In docker-compose this runs once as the "seed" service, after Weaviate is
ready and before the app starts. Safe to run again: if the SupportDocs
collection already has data, it does nothing (so restarts never create
duplicate chunks).
"""
import sys
from pathlib import Path

# Make "src" importable when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.knowledge_base import get_weaviate_client, create_collections, ingest_documents


def count_chunks(client) -> int:
    collection = client.collections.get("SupportDocs")
    return collection.aggregate.over_all(total_count=True).total_count


def main():
    client = get_weaviate_client()
    try:
        create_collections(client)

        existing = count_chunks(client)
        if existing > 0:
            print(f"Knowledge base already loaded ({existing} chunks) - skipping.")
            return

        ingest_documents(client)
        print(f"Knowledge base loaded: {count_chunks(client)} chunks.")
    finally:
        client.close()


if __name__ == "__main__":
    main()