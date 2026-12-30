import os
import weaviate
from weaviate.auth import AuthApiKey
from dotenv import load_dotenv
from rich.console import Console
import weaviate.classes.config as wc
from src.config import WEAVIATE_URL, WEAVIATE_API_KEY
from urllib.parse import urlparse
import time

load_dotenv()
console = Console()

from sentence_transformers import SentenceTransformer

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

def get_weaviate_client():
    """
    Connect to Weaviate.

    - API key set    -> Weaviate Cloud  (WEAVIATE_URL = your cluster URL)
    - No API key     -> local Weaviate  (WEAVIATE_URL = e.g. http://weaviate:8080
                                         in Docker, or http://localhost:8080)
    """
    if WEAVIATE_API_KEY:
        # Same values everywhere: from Streamlit secrets or .env (via src/config.py)
        cluster_url = WEAVIATE_URL.strip()
        api_key = WEAVIATE_API_KEY.strip().strip('"').strip("'")
        # Safe fingerprint (never the whole key): helps check WHICH key is in use
        console.print(f"Weaviate: {cluster_url[:20]}... key ...{api_key[-4:]} "
                      f"({len(api_key)} chars)")
        # A free cloud cluster that was idle can answer 503 for a short while
        # as it wakes up: retry for about a minute instead of crashing.
        attempts = 6
        for attempt in range(1, attempts + 1):
            try:
                client = weaviate.connect_to_weaviate_cloud(
                    cluster_url=cluster_url,
                    auth_credentials=AuthApiKey(api_key),
                )
                break
            except Exception as e:
                if attempt == attempts:
                    raise
                console.print(f"[yellow]Weaviate not ready ({type(e).__name__}), "
                              f"retrying in 10 s ({attempt}/{attempts - 1})[/yellow]")
                time.sleep(10)
        console.print("Weaviate connected!")
    else:
        url = urlparse(WEAVIATE_URL)
        client = weaviate.connect_to_local(
            host=url.hostname,
            port=url.port or 8080,
            grpc_port=50051,
        )
        console.print(f"Weaviate connected (local: {url.hostname}:{url.port or 8080})")
    return client

def create_collections(client):
    """Create single SupportDocs collection with domain field."""

    if client.collections.exists("SupportDocs"):
        console.print("SupportDocs already exists — skipping")
        return

    client.collections.create(
        name="SupportDocs",
        vector_config=wc.Configure.Vectors.self_provided(
            name="default"
        ),
        properties=[
            wc.Property(name="content",  data_type=wc.DataType.TEXT),
            wc.Property(name="source",   data_type=wc.DataType.TEXT),
            wc.Property(name="domain",   data_type=wc.DataType.TEXT),
        ]
    )
    console.print("Created collection: SupportDocs")


def ingest_documents(client):
    """Read documents from data folders and store in Weaviate."""

    collection = client.collections.get("SupportDocs")

    # Map domain to file path
    domain_files = {
        "billing": "data/billing_docs/billing_faq.txt",
        "technical": "data/tech_docs/tech_faq.txt",
        "general": "data/general_docs/general_faq.txt",
    }

    for domain, file_path in domain_files.items():
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Split by double newline into paragraphs
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]

        for paragraph in paragraphs:
            # Generate embedding
            vector = embedding_model.encode(paragraph).tolist()

            # Insert into Weaviate
            collection.data.insert(
                properties={
                    "content": paragraph,
                    "source": file_path,
                    "domain": domain,
                },
                vector={"default": vector}
            )

        console.print(f"Ingested {len(paragraphs)} chunks from {domain}")

def search_documents(client, query: str, domain: str = None, limit: int = 3) -> list[dict]:
    """Search SupportDocs collection by semantic similarity."""
    from weaviate.classes.query import Filter, MetadataQuery

    collection = client.collections.get("SupportDocs")

    # Generate query embedding
    query_vector = embedding_model.encode(query).tolist()

    # Build filter if domain specified
    filters = None
    if domain:
        filters = Filter.by_property("domain").equal(domain)

    results = collection.query.near_vector(
        near_vector=query_vector,
        limit=limit,
        filters=filters,
        return_metadata=MetadataQuery(distance=True)
    )

    formatted = []
    for obj in results.objects:
        formatted.append({
            "content": obj.properties["content"],
            "domain":  obj.properties["domain"],
            "score":   round(1 - obj.metadata.distance, 4),
        })

    return formatted