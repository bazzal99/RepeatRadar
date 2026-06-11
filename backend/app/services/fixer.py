"""
fixer.py
--------
Given a repeated pair, uses Gemini Flash to suggest a fix.

Three fix strategies:
    1. rewrite   — rewrite chunk_b to say the same thing differently
    2. shorten   — shorten chunk_b to a one-sentence recall with cross-reference
    3. reference — replace chunk_b with a cross-reference pointer only

The fixer does NOT automatically apply changes — it returns a suggestion
that the user can Accept / Reject / Edit in the UI.

Public API:
    fix_pair(pair, strategy, doc_id) -> FixResult
"""

import json
import re
from typing import Literal, Dict, Any

import requests

from app.core.config import settings, get_generation_key

FixStrategy = Literal["rewrite", "shorten", "reference"]

GEMINI_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"gemini-3.1-flash-lite:generateContent"
)


# ── Gemini call ───────────────────────────────────────────────────────────────

def _call_gemini(prompt: str) -> str:
    """Call Gemini Flash and return the text response."""
    url = f"{GEMINI_URL}?key={get_generation_key()}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.3,
            "maxOutputTokens": 1024,
        }
    }
    import time
    key_preview = get_generation_key()[:12]
    print(f"  Calling Gemini at: {GEMINI_URL}")
    print(f"  Using key: {key_preview}...")

    for attempt in range(3):
        resp = requests.post(url, json=payload, timeout=60)
        print(f"  Response status: {resp.status_code} (attempt {attempt+1})")
        if resp.status_code == 503:
            wait = 10 * (attempt + 1)
            print(f"  Model overloaded, retrying in {wait}s...")
            time.sleep(wait)
            continue
        if not resp.ok:
            print(f"  Error body: {resp.text[:300]}")
            resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    raise RuntimeError("Gemini model unavailable after 3 attempts. Please try again later.")


# ── Prompts ───────────────────────────────────────────────────────────────────

def _build_prompt(pair: Dict[str, Any], strategy: FixStrategy) -> str:
    chunk_a = pair["chunk_a"]
    chunk_b = pair["chunk_b"]
    sim = pair["similarity"]

    context = f"""You are helping a PhD student fix repetitions in their manuscript.

Two text chunks have been detected as repetitive (similarity: {sim:.0%}):

CHUNK A (appears in: {chunk_a['chapter']}, page {chunk_a['page']}):
\"\"\"{chunk_a['text']}\"\"\"

CHUNK B (appears in: {chunk_b['chapter']}, page {chunk_b['page']}):
\"\"\"{chunk_b['text']}\"\"\"
"""

    if strategy == "rewrite":
        instruction = """Task: Rewrite CHUNK B so it conveys the same information but uses clearly different phrasing and sentence structure from CHUNK A. The rewritten version should:
- Preserve all technical accuracy and meaning
- Use different vocabulary and sentence structure
- Be roughly the same length as the original
- Sound natural in academic writing

Return ONLY the rewritten text, nothing else."""

    elif strategy == "shorten":
        instruction = """Task: Shorten CHUNK B into a single brief recall sentence that references CHUNK A's location. The shortened version should:
- Be one sentence maximum
- Acknowledge that this was discussed earlier (e.g., "As discussed in the Introduction, ..." or "As shown in Section III, ...")
- Preserve only the most essential point
- Sound natural in academic writing

Return ONLY the shortened text, nothing else."""

    elif strategy == "reference":
        instruction = f"""Task: Replace CHUNK B with a brief cross-reference pointer to where this content already appears (CHUNK A is in {chunk_a['chapter']}). The cross-reference should:
- Be one sentence
- Point the reader to the original location
- Be natural in academic writing (e.g., "For details on this approach, see Section II.")

Return ONLY the cross-reference sentence, nothing else."""

    return context + "\n" + instruction


# ── Public API ────────────────────────────────────────────────────────────────

def fix_pair(
    pair: Dict[str, Any],
    strategy: FixStrategy = "rewrite",
) -> Dict[str, Any]:
    print(f"  fix_pair called: strategy={strategy}")
    print(f"  pair keys: {list(pair.keys())}")
    """
    Generate a fix suggestion for a repeated pair.

    Returns:
    {
        "original_text": str,      — the original chunk_b text
        "suggested_text": str,     — Gemini's suggestion
        "strategy": str,           — which strategy was used
        "chunk_b_id": int,         — chunk id to replace if accepted
        "chunk_b_chapter": str,    — for display
        "chunk_b_page": int,
    }
    """
    prompt = _build_prompt(pair, strategy)

    try:
        suggested = _call_gemini(prompt)
    except Exception as e:
        raise RuntimeError(f"Gemini fix failed: {e}") from e

    return {
        "original_text": pair["chunk_b"]["text"],
        "suggested_text": suggested,
        "strategy": strategy,
        "chunk_b_id": pair["chunk_b"]["id"],
        "chunk_b_chapter": pair["chunk_b"]["chapter"],
        "chunk_b_page": pair["chunk_b"]["page"],
        "similarity": pair["similarity"],
        "severity": pair["severity"],
    }
