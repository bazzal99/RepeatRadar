import re
"""
detector.py
-----------
Uses the FAISS index to find all similar chunk pairs above the
similarity threshold.

For each chunk, FAISS returns its top-K nearest neighbors.
We then filter by threshold and deduplicate (keep i < j only).

Returns a list of raw pairs:
[
    {
        "chunk_a": { id, text, chapter, page },
        "chunk_b": { id, text, chapter, page },
        "similarity": float  (0.0 – 1.0)
    },
    ...
]
"""

from typing import List, Dict, Any
import numpy as np
import faiss

from app.core.config import settings
from app.services.embedder import load_index


def detect_pairs(doc_id: str) -> List[Dict[str, Any]]:
    """
    Load FAISS index for doc_id and return all similar pairs
    above the similarity threshold.
    """
    index, chunks = load_index(doc_id)
    n = index.ntotal

    if n < 2:
        return []

    # Skip non-content chapters: preamble, references, acknowledgements
    SKIP_CHAPTERS = {"preamble", "references", "acknowledgement", "acknowledgements",
                     "bibliography", "appendix"}

    # Citation/reference patterns
    _CITATION_RE = re.compile(
        r"\[\d+\]\s+[A-Z]\.?\s+",  # [1] A. Author or [12] R. Garello
    )
    _JOURNAL_RE = re.compile(
        r"(IEEE|vol\.|pp\.|no\.|Conf\.|Trans\.|Lett\.|Proc\.|Commun\.)",
        re.IGNORECASE
    )

    def _is_content_chunk(c):
        chapter = c.get("chapter", "").lower()
        # Skip known non-content chapters
        if any(skip in chapter for skip in SKIP_CHAPTERS):
            return False
        text = c.get("text", "")
        if not text:
            return False
        # Skip bibliography entries: multiple [N] Author patterns
        citation_count = len(_CITATION_RE.findall(text))
        if citation_count >= 2:
            return False
        # Skip chunks dominated by journal citation keywords
        journal_count = len(_JOURNAL_RE.findall(text))
        words = len(text.split())
        if words > 0 and journal_count / words > 0.15:
            return False
        # Skip chunks that are mostly math/algorithm
        alpha_chars = sum(1 for ch in text if ch.isalpha())
        if len(text) > 0 and alpha_chars / len(text) < 0.45:
            return False
        # Skip very short chunks (likely headings or labels)
        if len(text) < 100:
            return False
        return True

    content_chunks = [c for c in chunks if _is_content_chunk(c)]
    content_ids = {c["id"] for c in content_chunks}

    if len(content_chunks) < 2:
        return []

    # Reconstruct all vectors from index
    vectors = np.zeros((n, index.d), dtype=np.float32)
    for i in range(n):
        index.reconstruct(i, vectors[i])

    # Search: for each chunk get top K neighbors
    k = min(settings.top_k + 1, n)  # +1 because chunk matches itself
    similarities, indices = index.search(vectors, k)

    # Build deduplicated pairs above threshold
    seen = set()
    pairs = []

    for i in range(n):
        # Skip preamble chunks
        if chunks[i]["id"] not in content_ids:
            continue

        for rank in range(k):
            j = int(indices[i][rank])
            sim = float(similarities[i][rank])

            # Skip self-match
            if j == i:
                continue

            # Skip preamble chunks
            if chunks[j]["id"] not in content_ids:
                continue

            # Skip below threshold
            if sim < settings.similarity_threshold:
                continue

            # Deduplicate — only keep (smaller_id, larger_id)
            pair_key = (min(i, j), max(i, j))
            if pair_key in seen:
                continue
            seen.add(pair_key)

            # Skip adjacent chunks — they share text due to overlap
            # Use chunk ids not index i,j since preamble chunks were filtered
            id_a = chunks[i]["id"]
            id_b = chunks[j]["id"]
            if abs(id_a - id_b) <= 1:
                continue

            pairs.append({
                "chunk_a": chunks[i],
                "chunk_b": chunks[j],
                "similarity": round(sim, 4),
            })

    # Sort by similarity descending (most similar first)
    pairs.sort(key=lambda x: x["similarity"], reverse=True)

    return pairs
