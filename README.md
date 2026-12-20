# Django RAG: Chat with Your Documents (Groq + Qdrant)

A Retrieval-Augmented Generation app built with **Django**. Upload PDFs/text files, then ask questions and get grounded answers with cited source passages.

## Architecture

```mermaid
flowchart LR
    A[Upload PDF/TXT/MD] --> B[Extract text]
    B --> C[Chunk with overlap]
    C --> D[Embed - fastembed BGE-small]
    D --> E[(Qdrant vector DB)]
    Q[User question] --> F[Embed query]
    F --> E
    E -->|top-k chunks| G[Prompt + context]
    G --> H[Groq LLM - Llama 3.3 70B]
    H --> I[Answer + cited sources]
```

## Tech stack

| Layer | Choice |
|---|---|
| Backend | Django 5 |
| Vector DB | Qdrant (cosine similarity, payload filtering) |
| LLM | Groq (`llama-3.3-70b-versatile`) |
| Embeddings | `BAAI/bge-small-en-v1.5` via fastembed (local, ONNX, 384-dim) |
| Parsing | pypdf |

> Groq serves LLMs but has no embeddings endpoint, so embeddings run locally with fastembed.

## Features

- Upload and index PDF, TXT and Markdown files
- Overlapping, whitespace-aware chunking
- Semantic search with Qdrant, with a payload index for per-document deletion
- Answers grounded in retrieved context with inline citations `[1]`, `[2]`
- Expandable source passages with similarity scores in the UI
- Delete a document and its vectors together
- Config via environment variables, unit tests included

## Quick start

```bash
git clone https://github.com/<your-username>/django-rag-groq-qdrant.git
cd django-rag-groq-qdrant

python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env        # add your GROQ_API_KEY
docker compose up -d        # local Qdrant on :6333
# or use Qdrant Cloud: set QDRANT_URL and QDRANT_API_KEY in .env

python manage.py migrate
python manage.py runserver
```

Open http://127.0.0.1:8000, upload a document and start asking questions.

Run tests: `python manage.py test`

## API

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/upload/` | multipart `file` → chunk, embed, index |
| POST | `/api/ask/` | `{"question": "..."}` → `{answer, sources[]}` |
| DELETE | `/api/documents/<id>/` | remove document and its vectors |

## Project structure

```
config/          Django settings and URLs
rag/services.py  RAG pipeline (extract, chunk, embed, store, retrieve, generate)
rag/views.py     JSON endpoints
rag/templates/   Chat UI
```

## Roadmap

- Streaming responses
- Hybrid search (dense + sparse) and reranking
- Conversation memory
- Per-user collections and auth
- Retrieval evaluation (hit rate / MRR)

## Resume bullets

- Built a full-stack RAG application with Django, Qdrant and Groq (Llama 3.3 70B) that answers questions over user-uploaded documents with cited sources.
- Designed an ingestion pipeline (PDF parsing, overlapping chunking, local ONNX embeddings, batched vector upserts) and semantic retrieval with cosine search and payload-filtered deletes.
- Exposed a REST-style API and a lightweight chat UI; added unit tests and Docker Compose for one-command Qdrant setup.
