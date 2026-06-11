"""
scorer.py
---------
Takes raw similar pairs from detector.py and scores each one
as 🔴 HIGH / 🟡 MEDIUM / 🟢 LOW.

Scoring uses three signals:

Signal 1 — Similarity score (0.85 to 1.0)
    >= 0.95  →  +2 points  (near-identical)
    >= 0.90  →  +1 point   (very similar)
    >= 0.85  →   0 points  (similar, at threshold)

Signal 2 — Length of both chunks
    Both chunks long (>= 200 chars each)  →  +2 points
    One chunk long, one short             →  +1 point
    Both short (< 200 chars)              →   0 points

Signal 3 — Signpost keywords (intentional recall markers)
    Found in either chunk                 →  -2 points
    (these phrases signal the author knows they're recalling)

Final score → severity:
    4-5 points  →  🔴 HIGH   (fix strongly recommended)
    2-3 points  →  🟡 MEDIUM (review recommended)
    0-1 points  →  🟢 LOW    (likely intentional, shown collapsed)

Returned pair dict adds:
    "severity":     "high" | "medium" | "low"
    "severity_icon": "🔴" | "🟡" | "🟢"
    "score":        int
    "signals":      { similarity, length, signpost } for transparency
"""

import re
from typing import List, Dict, Any


# ── Signpost keywords ─────────────────────────────────────────────────────────
# These phrases indicate the author is intentionally recalling earlier content

_SIGNPOST_PATTERNS = [
    re.compile(r"\bas introduced (in|earlier|above|previously)\b", re.IGNORECASE),
    re.compile(r"\bas (discussed|mentioned|described|presented|shown|defined|stated|noted) (in|earlier|above|previously|before)\b", re.IGNORECASE),
    re.compile(r"\brecall that\b", re.IGNORECASE),
    re.compile(r"\bas (we|previously) (saw|showed|demonstrated|proved|noted)\b", re.IGNORECASE),
    re.compile(r"\bsee (section|chapter|equation|fig|table)\b", re.IGNORECASE),
    re.compile(r"\bas (in|per) (section|chapter|equation)\b", re.IGNORECASE),
    re.compile(r"\bfollowing (section|chapter)\b", re.IGNORECASE),
    re.compile(r"\bin (section|chapter|equation|fig|table)\s+[IVX\d]", re.IGNORECASE),
    re.compile(r"\bdefined (above|earlier|previously|in section)\b", re.IGNORECASE),
    re.compile(r"\bintroduced (above|earlier|previously|in section)\b", re.IGNORECASE),
    re.compile(r"\bfrom (section|chapter|equation)\b", re.IGNORECASE),
    re.compile(r"\bbuilding on\b", re.IGNORECASE),
    re.compile(r"\bextending (this|the previous|our)\b", re.IGNORECASE),
]

_LONG_CHUNK_THRESHOLD = 200  # chars


def _has_signpost(text: str) -> bool:
    return any(p.search(text) for p in _SIGNPOST_PATTERNS)


def _score_pair(pair: Dict[str, Any]) -> Dict[str, Any]:
    """Score a single pair and return enriched dict."""
    sim = pair["similarity"]
    text_a = pair["chunk_a"]["text"]
    text_b = pair["chunk_b"]["text"]
    len_a = len(text_a)
    len_b = len(text_b)

    score = 0
    signals = {}

    # Signal 1: similarity
    if sim >= 0.95:
        sig1 = 2
    elif sim >= 0.90:
        sig1 = 1
    else:
        sig1 = 0
    score += sig1
    signals["similarity"] = {"value": sim, "points": sig1}

    # Signal 2: length
    both_long = len_a >= _LONG_CHUNK_THRESHOLD and len_b >= _LONG_CHUNK_THRESHOLD
    one_long = (len_a >= _LONG_CHUNK_THRESHOLD) != (len_b >= _LONG_CHUNK_THRESHOLD)
    if both_long:
        sig2 = 2
    elif one_long:
        sig2 = 1
    else:
        sig2 = 0
    score += sig2
    signals["length"] = {
        "len_a": len_a,
        "len_b": len_b,
        "points": sig2
    }

    # Signal 3: signpost keywords (negative — intentional recall)
    has_sp_a = _has_signpost(text_a)
    has_sp_b = _has_signpost(text_b)
    if has_sp_a or has_sp_b:
        sig3 = -2
    else:
        sig3 = 0
    score += sig3
    signals["signpost"] = {
        "found_in_a": has_sp_a,
        "found_in_b": has_sp_b,
        "points": sig3
    }

    # Clamp score
    score = max(0, score)

    # Assign severity
    if score >= 4:
        severity = "high"
        icon = "🔴"
    elif score >= 2:
        severity = "medium"
        icon = "🟡"
    else:
        severity = "low"
        icon = "🟢"

    return {
        **pair,
        "score": score,
        "severity": severity,
        "severity_icon": icon,
        "signals": signals,
    }


# ── public API ────────────────────────────────────────────────────────────────

def score_pairs(pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Score all pairs and return structured result grouped by severity.

    Returns:
    {
        "total": int,
        "high": [ ...pairs... ],
        "medium": [ ...pairs... ],
        "low": [ ...pairs... ],
        "summary": { "high": int, "medium": int, "low": int }
    }
    """
    scored = [_score_pair(p) for p in pairs]

    high   = [p for p in scored if p["severity"] == "high"]
    medium = [p for p in scored if p["severity"] == "medium"]
    low    = [p for p in scored if p["severity"] == "low"]

    return {
        "total": len(scored),
        "summary": {
            "high":   len(high),
            "medium": len(medium),
            "low":    len(low),
        },
        "high":   high,
        "medium": medium,
        "low":    low,
    }
