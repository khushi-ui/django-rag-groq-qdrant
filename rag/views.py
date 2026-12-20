import json

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_http_methods, require_POST

from . import services
from .models import Document


def index(request):
    return render(request, "rag/index.html", {"documents": Document.objects.all()})


@require_POST
def upload(request):
    f = request.FILES.get("file")
    if not f:
        return JsonResponse({"error": "No file provided."}, status=400)
    try:
        chunks = services.chunk_text(services.extract_text(f), settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
    except ValueError as e:
        return JsonResponse({"error": str(e)}, status=400)
    if not chunks:
        return JsonResponse({"error": "No readable text found in the file."}, status=400)

    doc = Document.objects.create(title=f.name, chunk_count=len(chunks))
    try:
        services.ingest(doc, chunks)
    except Exception as e:  # keep DB and vector store consistent
        doc.delete()
        return JsonResponse({"error": f"Indexing failed: {e}"}, status=500)
    return JsonResponse({"id": doc.id, "title": doc.title, "chunks": doc.chunk_count})


@require_POST
def ask(request):
    try:
        question = json.loads(request.body).get("question", "").strip()
    except json.JSONDecodeError:
        question = ""
    if not question:
        return JsonResponse({"error": "Question is required."}, status=400)
    try:
        return JsonResponse(services.answer(question))
    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)


@require_http_methods(["DELETE"])
def delete_document(request, doc_id):
    try:
        doc = Document.objects.get(id=doc_id)
    except Document.DoesNotExist:
        return JsonResponse({"error": "Not found."}, status=404)
    services.delete_vectors(doc.id)
    doc.delete()
    return JsonResponse({"deleted": doc_id})


def health(request):
    return JsonResponse({"status": "ok"})    
