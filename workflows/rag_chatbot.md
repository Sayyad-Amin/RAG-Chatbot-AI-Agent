# RAG Chatbot Workflow

## Objective
Allow users to upload PDF documents, ask questions about them, and receive accurate answers grounded in the document content.

## Required Inputs
- PDF file(s) uploaded by the user
- `OPENAI_API_KEY` in `.env`

## Process

### Phase 1: Document Ingestion
1. User uploads a PDF through the Streamlit sidebar
2. Save the PDF to `.tmp/uploads/`
3. Run `tools/ingest_pdf.py` with the PDF path
   - Extracts text from all pages
   - Splits text into ~1000 character chunks with 200 char overlap
   - Generates embeddings using text-embedding-3-small
   - Stores chunks + embeddings in ChromaDB (`chromadb_data/`)
4. Display confirmation with chunk count

### Phase 2: Question Answering
1. User types a question in the chat input
2. Run `tools/retrieve_context.py` with the question
   - Embeds the question using text-embedding-3-small
   - Queries ChromaDB for top 5 most similar chunks
   - Returns chunks with source metadata
3. Run `tools/generate_response.py` with the question + retrieved chunks
   - Constructs a grounded prompt with the context
   - Calls GPT-4o (temperature=0.3) for a factual answer
   - Returns the generated response
4. Display the answer in the chat interface

## Tools Used

| Tool | Purpose | Model |
|------|---------|-------|
| `tools/ingest_pdf.py` | PDF processing and embedding | text-embedding-3-small |
| `tools/retrieve_context.py` | Semantic search | text-embedding-3-small |
| `tools/generate_response.py` | Answer generation | gpt-4o |

## Configuration

| Parameter | Value |
|-----------|-------|
| Chunk size | 1000 characters |
| Chunk overlap | 200 characters |
| Embedding model | text-embedding-3-small |
| Generation model | gpt-4o |
| Top-k retrieval | 5 chunks |
| Generation temperature | 0.3 |
| ChromaDB path | `chromadb_data/` |
| Collection name | `rag_documents` |

## Edge Cases
- **Empty PDF**: `ingest_pdf.py` returns an error status; display a warning to the user
- **No documents ingested**: `retrieve_context.py` returns empty list; `generate_response.py` tells user to upload documents first
- **Very large PDF**: Chunking is O(n). Embedding API accepts batch inputs. For PDFs exceeding ~500 pages, consider sub-batching embedding calls
- **Duplicate upload**: ChromaDB IDs are based on filename + chunk index, so re-uploading the same file overwrites previous chunks (idempotent via upsert)
- **API rate limits**: Errors propagate to the UI with a clear message

## Known Limitations
- Only extracts text-based content from PDFs (no OCR for scanned documents)
- No table or image extraction
- Chunk boundaries may split mid-sentence

## Future Improvements
- Add `pdfplumber` or `pymupdf` for better text extraction quality
- Implement sentence-boundary-aware chunking
- Add OCR support via `pytesseract` for scanned PDFs
- Support multiple file formats (DOCX, TXT, HTML)
- Add a "clear all documents" button
- Show source citations with page numbers
