import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI
from PyPDF2 import PdfReader
import chromadb

load_dotenv()

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL = "text-embedding-3-small"
CHROMA_COLLECTION = "rag_documents"
CHROMA_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chromadb_data")


def extract_text_from_pdf(pdf_path: str) -> str:
    """Read a PDF file and return all text concatenated."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    reader = PdfReader(pdf_path)
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)

    return "\n".join(pages)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks using a sliding window."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def create_embeddings(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for a list of text chunks using OpenAI."""
    client = OpenAI()
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


def store_in_chromadb(
    chunks: list[str],
    embeddings: list[list[float]],
    source_filename: str,
    collection_name: str = CHROMA_COLLECTION,
    db_path: str = CHROMA_DB_PATH,
) -> int:
    """Store text chunks and their embeddings in ChromaDB."""
    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_or_create_collection(name=collection_name)

    ids = [f"{source_filename}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"source": source_filename, "chunk_index": i} for i in range(len(chunks))]

    collection.upsert(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
    return len(chunks)


def ingest_pdf(pdf_path: str) -> dict:
    """Full pipeline: extract text from PDF, chunk, embed, and store."""
    filename = os.path.basename(pdf_path)

    text = extract_text_from_pdf(pdf_path)
    if not text.strip():
        return {"source": filename, "total_chunks": 0, "status": "error", "message": "No text could be extracted from PDF"}

    chunks = chunk_text(text)
    embeddings = create_embeddings(chunks)
    count = store_in_chromadb(chunks, embeddings, filename)

    return {"source": filename, "total_chunks": count, "status": "success"}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest_pdf.py <path_to_pdf>")
        sys.exit(1)
    result = ingest_pdf(sys.argv[1])
    print(json.dumps(result, indent=2))
