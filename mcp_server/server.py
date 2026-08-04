"""
mcp_server/server.py
---------------------
Exposes RepeatRadar's existing duplicate-detection pipeline
(ingest -> embed -> detect -> score) as a single MCP tool, so any
MCP-compatible client (Claude Desktop, Claude Code, etc.) can call it
directly instead of going through the Streamlit UI.

No changes were made to the original backend/app services — this file
only imports and calls the public functions that already existed.

Run standalone (for local testing):
    python server.py

Claude Desktop config (claude_desktop_config.json):
    {
      "mcpServers": {
        "repeatradar": {
          "command": "python",
          "args": ["/absolute/path/to/RepeatRadar/mcp_server/server.py"],
          "env": { "GOOGLE_API_KEY": "your-gemini-api-key" }
        }
      }
    }
"""

import os
import sys
import uuid
from pathlib import Path
from typing import Any

# Claude Desktop launches this process with an arbitrary working directory
# (not necessarily this folder), which breaks the backend's relative paths
# like "uploads" and "faiss_store". Force cwd to this script's own folder
# before importing anything that reads those relative paths.
os.chdir(Path(__file__).resolve().parent)

# Make the existing RepeatRadar backend importable without modifying it.
BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.services.ingestor import ingest_document          # noqa: E402
from app.services.embedder import embed_document, is_embedded  # noqa: E402
from app.services.detector import detect_pairs             # noqa: E402
from app.services.scorer import score_pairs                # noqa: E402

from mcp.server import MCPServer  # noqa: E402

mcp = MCPServer(
    name="repeatradar",
    description="Finds and scores near-duplicate passages inside a PDF or DOCX document.",
)


def _truncate(text: str, n: int = 220) -> str:
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _shrink(pair: dict) -> dict:
    """Trim chunk text for readability in a chat response."""
    return {
        "similarity": pair["similarity"],
        "severity": pair["severity"],
        "score": pair["score"],
        "chunk_a": {
            "chapter": pair["chunk_a"].get("chapter"),
            "page": pair["chunk_a"].get("page"),
            "text": _truncate(pair["chunk_a"]["text"]),
        },
        "chunk_b": {
            "chapter": pair["chunk_b"].get("chapter"),
            "page": pair["chunk_b"].get("page"),
            "text": _truncate(pair["chunk_b"]["text"]),
        },
    }


@mcp.tool(
    name="find_duplicates",
    description=(
        "Scans a PDF or DOCX file for semantically duplicated passages "
        "(near-identical content repeated across the document) and returns "
        "them grouped by severity: high, medium, low."
    ),
)
def find_duplicates(file_path: str, doc_id: str | None = None) -> dict[str, Any]:
    """
    Run RepeatRadar's full duplicate-detection pipeline on a document.

    Args:
        file_path: Absolute path to a .pdf or .docx file.
        doc_id: Optional stable ID so repeated calls on the same file reuse
                cached embeddings instead of re-embedding. Defaults to a
                deterministic hash of the resolved file path.

    Returns:
        A JSON-serializable report: total pairs found, counts per severity,
        and the duplicate pairs themselves (chunk text truncated).
    """
    path = Path(file_path).expanduser().resolve()

    if not path.exists():
        return {"error": f"File not found: {path}"}
    if path.suffix.lower() not in (".pdf", ".docx"):
        return {"error": f"Unsupported file type: {path.suffix}. Use .pdf or .docx."}

    resolved_doc_id = doc_id or f"mcp-{uuid.uuid5(uuid.NAMESPACE_URL, str(path))}"

    if not is_embedded(resolved_doc_id):
        chunks = ingest_document(path)
        if len(chunks) < 2:
            return {"error": "Document produced fewer than 2 usable chunks."}
        embed_document(resolved_doc_id, chunks)

    pairs = detect_pairs(resolved_doc_id)
    result = score_pairs(pairs)

    return {
        "doc_id": resolved_doc_id,
        "summary": result["summary"],
        "total_pairs": result["total"],
        "high_severity": [_shrink(p) for p in result["high"]],
        "medium_severity": [_shrink(p) for p in result["medium"]],
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
