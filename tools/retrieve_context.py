import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI
import chromadb

load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"
CHROMA_COLLECTION = "rag_documents"
CHROMA_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chromadb_data")


def get_query_embedding(query: str) -> list[float]:
    """Generate an embedding for a single query string."""
    client = OpenAI()
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=query)
    return response.data[0].embedding


def retrieve_relevant_chunks(
    query: str,
    n_results: int = 5,
    collection_name: str = CHROMA_COLLECTION,
    db_path: str = CHROMA_DB_PATH,
) -> list[dict]:
    """Query ChromaDB for chunks most relevant to the query."""
    client = chromadb.PersistentClient(path=db_path)

    try:
        collection = client.get_collection(name=collection_name)
    except Exception:
        return []

    if collection.count() == 0:
        return []

    embedding = get_query_embedding(query)
    results = collection.query(query_embeddings=[embedding], n_results=min(n_results, collection.count()))

    chunks = []
    for i in range(len(results["ids"][0])):
        chunks.append({
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i].get("source", "unknown"),
            "chunk_index": results["metadatas"][0][i].get("chunk_index", 0),
            "distance": results["distances"][0][i] if results.get("distances") else None,
        })

    return chunks


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python retrieve_context.py <query>")
        sys.exit(1)
    results = retrieve_relevant_chunks(sys.argv[1])
    print(json.dumps(results, indent=2, default=str))
