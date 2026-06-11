"""
documents.py  –  /api/v1/documents
-----------------------------------
POST /upload   – accept PDF or DOCX, run ingestor, return chunk summary
GET  /chunks/{doc_id}  – return all chunks for a document (for debugging)
"""

import uuid
import json
from pathlib import Path
from typing import List

from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel

from app.core.config import settings
from app.services.ingestor import ingest_document

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


# ── response models ───────────────────────────────────────────────────────────

class ChunkSummary(BaseModel):
    id: int
    chapter: str
    page: int | None
    text_preview: str   # first 120 chars


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    total_chunks: int
    chapters_found: List[str]
    chunks_preview: List[ChunkSummary]


# ── helpers ───────────────────────────────────────────────────────────────────

def _chunks_path(doc_id: str) -> Path:
    return Path(settings.upload_dir) / f"{doc_id}_chunks.json"


def _save_chunks(doc_id: str, chunks: list) -> None:
    with open(_chunks_path(doc_id), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)


def load_chunks(doc_id: str) -> list:
    p = _chunks_path(doc_id)
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


# ── routes ────────────────────────────────────────────────────────────────────

@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    # Validate extension
    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".pdf", ".docx", ".doc"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF and DOCX files are supported."
        )

    # Save raw file
    doc_id = str(uuid.uuid4())[:8]
    raw_path = Path(settings.upload_dir) / f"{doc_id}{suffix}"
    content = await file.read()
    with open(raw_path, "wb") as f:
        f.write(content)

    # Ingest
    try:
        chunks = ingest_document(raw_path)
    except ValueError as e:
        raw_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(e))

    # Persist chunks for later steps
    _save_chunks(doc_id, chunks)

    # Build response
    chapters = list(dict.fromkeys(c["chapter"] for c in chunks))  # ordered unique
    preview = [
        ChunkSummary(
            id=c["id"],
            chapter=c["chapter"],
            page=c["page"],
            text_preview=c["text"][:120] + ("…" if len(c["text"]) > 120 else ""),
        )
        for c in chunks[:10]   # first 10 for preview
    ]

    return UploadResponse(
        doc_id=doc_id,
        filename=file.filename,
        total_chunks=len(chunks),
        chapters_found=chapters,
        chunks_preview=preview,
    )


@router.get("/chunks/{doc_id}")
async def get_chunks(doc_id: str):
    """Debug endpoint: returns all chunks for a document."""
    chunks = load_chunks(doc_id)
    return {"doc_id": doc_id, "total": len(chunks), "chunks": chunks}
