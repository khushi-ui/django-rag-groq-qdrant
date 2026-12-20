"""RAG pipeline: extract -> chunk -> embed -> store (Qdrant) -> retrieve -> generate (Groq)."""
import uuid
from functools import lru_cache

from django.conf import settings
from fastembed import TextEmbedding
from groq import Groq
from pypdf import PdfReader
from qdrant_client import QdrantClient, models

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the provided context. "
    "Cite sources inline like [1], [2]. If the context does not contain the answer, "
    "say you don't know instead of guessing."
)


@lru_cache(maxsize=1)
def get_embedder():
    return TextEmbedding(model_name=settings.EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_qdrant():
    return QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY or None)


def ensure_collection():
    client = get_qdrant()
    name = settings.QDRANT_COLLECTION
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(size=settings.EMBEDDING_DIM, distance=models.Distance.COSINE),
        )
        client.create_payload_index(name, field_name="doc_id", field_schema=models.PayloadSchemaType.INTEGER)


def extract_text(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if name.endswith((".txt", ".md")):
        return uploaded_file.read().decode("utf-8", errors="ignore")
    raise ValueError("Unsupported file type. Upload a PDF, TXT or MD file.")


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks, preferring to break on whitespace."""
    text = " ".join(text.split())
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start + size // 2:
                end = space
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def ingest(document, chunks: list[str], batch_size: int = 64):
    ensure_collection()
    vectors = list(get_embedder().passage_embed(chunks))
    points = [
        models.PointStruct(
            id=str(uuid.uuid4()),
            vector=vec.tolist(),
            payload={"doc_id": document.id, "title": document.title, "chunk_index": i, "text": chunk},
        )
        for i, (chunk, vec) in enumerate(zip(chunks, vectors))
    ]
    for i in range(0, len(points), batch_size):
        get_qdrant().upsert(collection_name=settings.QDRANT_COLLECTION, points=points[i : i + batch_size])


def delete_vectors(doc_id: int):
    ensure_collection()
    get_qdrant().delete(
        collection_name=settings.QDRANT_COLLECTION,
        points_selector=models.FilterSelector(
            filter=models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])
        ),
    )


def retrieve(question: str, k: int) -> list[dict]:
    ensure_collection()
    vector = next(iter(get_embedder().query_embed(question))).tolist()
    result = get_qdrant().query_points(
        collection_name=settings.QDRANT_COLLECTION, query=vector, limit=k, with_payload=True
    )
    return [{"score": round(p.score, 3), **p.payload} for p in result.points]


def answer(question: str, k: int | None = None) -> dict:
    hits = retrieve(question, k or settings.TOP_K)
    if not hits:
        return {"answer": "No documents indexed yet. Upload one first.", "sources": []}

    context = "\n\n".join(f"[{i}] ({h['title']})\n{h['text']}" for i, h in enumerate(hits, 1))
    client = Groq(api_key=settings.GROQ_API_KEY)
    response = client.chat.completions.create(
        model=settings.GROQ_MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return {"answer": response.choices[0].message.content, "sources": hits}
