"""
analysis.py  —  /api/v1/analysis
---------------------------------
POST /embed/{doc_id}        — embed document chunks into FAISS index
POST /analyse/{doc_id}      — run detection + scoring, return results
GET  /results/{doc_id}      — return cached results
POST /fix/{doc_id}          — generate a fix suggestion for a pair
POST /accept/{doc_id}       — accept a fix and save it to results
"""

import json
from pathlib import Path
from typing import Any, Dict, Literal

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel

from app.core.config import settings
from app.api.routes.documents import load_chunks
from app.services.embedder import embed_document, is_embedded, get_progress
from app.services.detector import detect_pairs
from app.services.scorer import score_pairs
from app.services.fixer import fix_pair, FixStrategy

router = APIRouter(prefix="/api/v1/analysis", tags=["analysis"])


# ── helpers ───────────────────────────────────────────────────────────────────

def _results_path(doc_id: str) -> Path:
    return Path(settings.faiss_dir) / f"{doc_id}_results.json"


def _fixes_path(doc_id: str) -> Path:
    return Path(settings.faiss_dir) / f"{doc_id}_fixes.json"


def _save_results(doc_id: str, results: Dict[str, Any]) -> None:
    with open(_results_path(doc_id), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def _load_results(doc_id: str) -> Dict[str, Any]:
    p = _results_path(doc_id)
    if not p.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No results found for doc_id='{doc_id}'. Run /analyse first."
        )
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_fixes(doc_id: str) -> Dict[str, Any]:
    p = _fixes_path(doc_id)
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_fixes(doc_id: str, fixes: Dict[str, Any]) -> None:
    with open(_fixes_path(doc_id), "w", encoding="utf-8") as f:
        json.dump(fixes, f, ensure_ascii=False, indent=2)


def _find_pair(results: Dict[str, Any], pair_index: int) -> Dict[str, Any]:
    """Find a pair by its index across all severity buckets."""
    all_pairs = (
        results.get("high", []) +
        results.get("medium", []) +
        results.get("low", [])
    )
    if pair_index < 0 or pair_index >= len(all_pairs):
        raise HTTPException(
            status_code=404,
            detail=f"Pair index {pair_index} not found. Total pairs: {len(all_pairs)}"
        )
    return all_pairs[pair_index]


# ── request models ────────────────────────────────────────────────────────────

class FixRequest(BaseModel):
    pair_index: int
    strategy: FixStrategy = "rewrite"


class AcceptRequest(BaseModel):
    pair_index: int
    accepted_text: str       # could be suggestion or user-edited version
    fix_strategy: str


# ── routes ────────────────────────────────────────────────────────────────────

@router.post("/embed/{doc_id}")
async def embed(doc_id: str, background_tasks: BackgroundTasks):
    """Embed document chunks in background. Safe to call multiple times."""
    if is_embedded(doc_id):
        return {
            "doc_id": doc_id,
            "status": "already_cached",
            "message": "Embeddings already exist. Call /analyse to run detection."
        }

    chunks = load_chunks(doc_id)

    def _run():
        try:
            embed_document(doc_id, chunks)
        except Exception as e:
            print(f"  Embedding error: {e}")

    background_tasks.add_task(_run)

    return {
        "doc_id": doc_id,
        "status": "embedding_started",
        "total_chunks": len(chunks),
        "message": "Embedding started in background. Poll /progress/{doc_id} to track."
    }


@router.post("/analyse/{doc_id}")
async def analyse(doc_id: str):
    """Run full repetition detection + scoring. Requires /embed first."""
    if not is_embedded(doc_id):
        raise HTTPException(
            status_code=400,
            detail=f"Document '{doc_id}' not yet embedded. Call /embed first."
        )

    try:
        pairs = detect_pairs(doc_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection error: {e}")

    results = score_pairs(pairs)
    results["doc_id"] = doc_id
    _save_results(doc_id, results)

    return {
        "doc_id": doc_id,
        "status": "done",
        "summary": results["summary"],
        "total_pairs": results["total"],
        "results": results,
    }


@router.get("/progress/{doc_id}")
async def get_embed_progress(doc_id: str):
    """Poll embedding progress — returns current/total/percentage."""
    p = get_progress(doc_id)
    total = p.get("total", 0)
    current = p.get("current", 0)
    pct = round(current / total * 100) if total > 0 else 0
    return {
        "doc_id": doc_id,
        "current": current,
        "total": total,
        "percentage": pct,
        "status": p.get("status", "idle"),
    }


@router.get("/results/{doc_id}")
async def get_results(doc_id: str):
    """Return cached analysis results with accepted fixes applied."""
    results = _load_results(doc_id)
    fixes = _load_fixes(doc_id)

    # Annotate pairs with their accepted fix if any
    for bucket in ["high", "medium", "low"]:
        for pair in results.get(bucket, []):
            pair_key = f"{pair['chunk_a']['id']}_{pair['chunk_b']['id']}"
            if pair_key in fixes:
                pair["accepted_fix"] = fixes[pair_key]

    return results


@router.post("/fix/{doc_id}")
async def request_fix(doc_id: str, body: FixRequest):
    """
    Generate a Gemini fix suggestion for a specific pair.
    pair_index is the position in the flat list (high + medium + low).
    strategy: rewrite | shorten | reference
    """
    results = _load_results(doc_id)
    pair = _find_pair(results, body.pair_index)

    try:
        fix_result = fix_pair(pair, body.strategy)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "doc_id": doc_id,
        "pair_index": body.pair_index,
        "strategy": body.strategy,
        "fix": fix_result,
    }


@router.post("/accept/{doc_id}")
async def accept_fix(doc_id: str, body: AcceptRequest):
    """
    Accept a fix (or user-edited version) and save it.
    The accepted text is stored keyed by chunk_a_id_chunk_b_id.
    """
    results = _load_results(doc_id)
    pair = _find_pair(results, body.pair_index)

    pair_key = f"{pair['chunk_a']['id']}_{pair['chunk_b']['id']}"
    fixes = _load_fixes(doc_id)
    fixes[pair_key] = {
        "accepted_text": body.accepted_text,
        "fix_strategy": body.fix_strategy,
        "chunk_b_id": pair["chunk_b"]["id"],
        "chunk_b_chapter": pair["chunk_b"]["chapter"],
        "chunk_b_page": pair["chunk_b"]["page"],
        "original_text": pair["chunk_b"]["text"],
    }
    _save_fixes(doc_id, fixes)

    # Count remaining unfixed pairs
    all_pairs = (
        results.get("high", []) +
        results.get("medium", []) +
        results.get("low", [])
    )
    remaining = len(all_pairs) - len(fixes)

    return {
        "doc_id": doc_id,
        "pair_key": pair_key,
        "status": "accepted",
        "total_pairs": len(all_pairs),
        "fixed": len(fixes),
        "remaining": remaining,
    }


@router.get("/fixes/{doc_id}")
async def get_fixes(doc_id: str):
    """Return all accepted fixes for a document."""
    fixes = _load_fixes(doc_id)
    return {
        "doc_id": doc_id,
        "total_fixes": len(fixes),
        "fixes": fixes,
    }