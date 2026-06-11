"""
embedder.py
-----------
Embeds document chunks using Gemini embedding-001 and stores
them in a FAISS FlatIP index on disk.

Per-document storage layout (keyed by doc_id):
    faiss_store/{doc_id}.index   — FAISS FlatIP index
    faiss_store/{doc_id}.json    — chunk metadata (id, text, chapter, page)

Public API:
    embed_document(doc_id, chunks)  — embed + save (skip if already cached)
    load_index(doc_id)              — returns (index, chunks)
    is_embedded(doc_id)             — True if cache exists
"""

import json
import time
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple

import faiss
from tqdm import tqdm

from app.core.config import settings

# Gemini embedding dimension
EMBEDDING_DIM = 768  # embedding-001 returns 768-dim vectors

# Batch size — stay well under free tier rate limit (100 req/min)
BATCH_SIZE = 20
BATCH_DELAY = 15  # seconds between batches

# Progress tracking — keyed by doc_id
_progress: dict = {}  # doc_id -> {"current": int, "total": int, "status": str}

def get_progress(doc_id: str) -> dict:
    return _progress.get(doc_id, {"current": 0, "total": 0, "status": "idle"})

def _set_progress(doc_id: str, current: int, total: int, status: str = "embedding"):
    _progress[doc_id] = {"current": current, "total": total, "status": status}


# ── helpers ───────────────────────────────────────────────────────────────────

def _index_path(doc_id: str) -> Path:
    return Path(settings.faiss_dir) / f"{doc_id}.index"


def _meta_path(doc_id: str) -> Path:
    return Path(settings.faiss_dir) / f"{doc_id}.json"


def is_embedded(doc_id: str) -> bool:
    return _index_path(doc_id).exists() and _meta_path(doc_id).exists()


def _embed_texts(texts: List[str], doc_id: str = "") -> np.ndarray:
    """
    Embed texts via direct HTTP call to Gemini v1beta REST API.
    This matches the approach used in Documind-AI and avoids
    langchain/google-generativeai SDK version issues.
    Returns numpy array of shape (n, EMBEDDING_DIM).
    """
    import requests

    # embedContent endpoint — one request per text
    base_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent?key={settings.google_api_key}"
    all_embeddings = []
    total_batches = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"  Embedding {len(texts)} chunks in {total_batches} batches...")

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i: i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1

        for attempt in range(4):
            try:
                if attempt > 0:
                    wait = 60 * attempt  # 60s, 120s, 180s on retries
                    print(f"  Rate limited, waiting {wait}s before retry...")
                    time.sleep(wait)
                vecs = []
                for text in batch:
                    payload = {
                        "model": "models/gemini-embedding-001",
                        "content": {"parts": [{"text": text}]},
                        "taskType": "RETRIEVAL_DOCUMENT"
                    }
                    resp = requests.post(base_url, json=payload, timeout=60)
                    resp.raise_for_status()
                    vecs.append(resp.json()["embedding"]["values"])
                    completed = i + len(vecs)
                    if doc_id:
                        _set_progress(doc_id, completed, len(texts), "embedding")
                    time.sleep(1.2)  # ~50 req/min, well under 100/min free tier limit
                all_embeddings.extend(vecs)
                print(f"  Batch {batch_num}/{total_batches} done ✓")
                break
            except Exception as e:
                if attempt < 3:
                    print(f"  Batch {batch_num} error: {e}")
                else:
                    raise RuntimeError(
                        f"Embedding failed after 3 attempts: {e}"
                    ) from e

        if i + BATCH_SIZE < len(texts):
            time.sleep(BATCH_DELAY)

    return np.array(all_embeddings, dtype=np.float32)


# ── public API ────────────────────────────────────────────────────────────────

def embed_document(doc_id: str, chunks: List[Dict[str, Any]]) -> None:
    """
    Embed all chunks and save FAISS index + metadata to disk.
    Skips if already cached.
    """
    if is_embedded(doc_id):
        print(f"  [{doc_id}] Already embedded — loading from cache.")
        return

    texts = [c["text"] for c in chunks]
    print(f"  [{doc_id}] Starting embedding ({len(texts)} chunks)...")
    _set_progress(doc_id, 0, len(texts), "starting")

    # Get embeddings
    vectors = _embed_texts(texts, doc_id)

    # Verify dimension
    global EMBEDDING_DIM
    if vectors.shape[1] != EMBEDDING_DIM:
        EMBEDDING_DIM = vectors.shape[1]

    # Normalize for cosine similarity (FlatIP on normalized = cosine)
    faiss.normalize_L2(vectors)

    # Build FAISS FlatIP index
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    # Save index
    faiss.write_index(index, str(_index_path(doc_id)))

    # Save chunk metadata alongside
    with open(_meta_path(doc_id), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"  [{doc_id}] Saved index ({index.ntotal} vectors) to {_index_path(doc_id)}")
    _set_progress(doc_id, len(chunks), len(chunks), "done")


def load_index(doc_id: str) -> Tuple[faiss.Index, List[Dict[str, Any]]]:
    """
    Load FAISS index and chunk metadata from disk.
    Raises FileNotFoundError if not yet embedded.
    """
    if not is_embedded(doc_id):
        raise FileNotFoundError(
            f"No embeddings found for doc_id='{doc_id}'. "
            "Call embed_document() first."
        )

    index = faiss.read_index(str(_index_path(doc_id)))

    with open(_meta_path(doc_id), "r", encoding="utf-8") as f:
        chunks = json.load(f)

    return index, chunks