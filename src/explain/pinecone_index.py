"""Store known fraud cases in Pinecone for semantic search."""
import time

from src.config import get_setting
from src.data.pipeline import Dataset
from src.explain.cases import describe, known_fraud_rows

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
TEXT_KEY = "text"


def open_index():
    """Open the Pinecone index, creating it on first use. Existing data is never deleted."""
    from pinecone import Pinecone, ServerlessSpec

    client = Pinecone(api_key=get_setting("PINECONE_API_KEY"))
    name = get_setting("PINECONE_INDEX", "fraud-detection")
    if name not in [index["name"] for index in client.list_indexes()]:
        client.create_index(
            name=name, dimension=EMBEDDING_DIM, metric="cosine",
            spec=ServerlessSpec(
                cloud=get_setting("PINECONE_CLOUD", "aws"),
                region=get_setting("PINECONE_REGION", "us-east-1"),
            ),
        )
    for _ in range(60):
        if client.describe_index(name).status["ready"]:
            return client.Index(name)
        time.sleep(1)
    raise SystemExit(f"Pinecone index {name} was not ready after 60 seconds.")


def upsert_cases(index, embed, data: Dataset, namespace: str, batch_size: int = 100) -> int:
    """Embed and store the known fraud cases. Running it again overwrites the same ids.

    ``embed`` maps a list of texts to a list of vectors.
    """
    cases = known_fraud_rows(data)
    texts = [describe(row) for _, row in cases.iterrows()]
    ids = [f"fraud-{tx}" for tx in cases["TransactionID"]]
    for i in range(0, len(ids), batch_size):
        chunk = texts[i:i + batch_size]
        index.upsert(
            vectors=[
                {"id": id_, "values": list(map(float, vector)), "metadata": {TEXT_KEY: text}}
                for id_, vector, text in zip(ids[i:i + batch_size], embed(chunk), chunk)
            ],
            namespace=namespace,
        )
    return len(ids)
