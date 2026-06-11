"""
ingestor.py
-----------
Converts an uploaded PDF or DOCX into a list of tagged chunks
using LangChain's RecursiveCharacterTextSplitter.

Each chunk is a dict:
{
    "id":        int    - unique index across the document
    "text":      str    - chunk text
    "chapter":   str    - best-effort chapter label (for display only)
    "page":      int    - approximate page number (PDF only, else None)
}

Pipeline
--------
1. Extract full raw text from PDF or DOCX
2. Strip metadata/preamble from the top if detected
3. Detect chapter boundaries for display tagging
4. Split with LangChain RecursiveCharacterTextSplitter
5. Tag each chunk with chapter + page
6. Filter short/fragment chunks
"""

import re
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings


# ── Metadata patterns (top-of-document only) ─────────────────────────────────

_METADATA_PATTERNS = [
    re.compile(r"^HAL Id:", re.IGNORECASE),
    re.compile(r"^HAL is a multi", re.IGNORECASE),
    re.compile(r"^The documents? may come from", re.IGNORECASE),
    re.compile(r"^for the deposit and dissemination", re.IGNORECASE),
    re.compile(r"^Index Terms?\s*[—:\-—]", re.IGNORECASE),
    re.compile(r"^Keywords?\s*[—:\-—]", re.IGNORECASE),
    re.compile(r"^https?://"),
    re.compile(r"^arXiv:", re.IGNORECASE),
    re.compile(r"^DOI:", re.IGNORECASE),
    re.compile(r"^Submitted (on|to)", re.IGNORECASE),
    re.compile(r"^To cite this version", re.IGNORECASE),
    re.compile(r"^Distributed under", re.IGNORECASE),
    re.compile(r"^Creative Commons", re.IGNORECASE),
    re.compile(r"^Attribution", re.IGNORECASE),
    re.compile(r"^\d{4}\s+IEEE", re.IGNORECASE),
    re.compile(r"^©\s*\d{4}"),
    re.compile(r"^Copyright\s+\d{4}", re.IGNORECASE),
    re.compile(r"^All rights reserved", re.IGNORECASE),
    re.compile(r"^Permission to (make|use|copy)", re.IGNORECASE),
    re.compile(r"^(Preprint|Accepted|Published)\s+(manuscript|version|at|in|to)", re.IGNORECASE),
    re.compile(r"^(Manuscript|Paper)\s+(ID|received|accepted)", re.IGNORECASE),
    # Author name lines and affiliations
    re.compile(r"^IMT Atlantique", re.IGNORECASE),
    re.compile(r"^(UMR|CNRS|Lab-)", re.IGNORECASE),
    re.compile(r"^[A-Z][a-z]+ [A-Z][a-z]+,\s+[A-Z]"),  # "Mohammad Bazzal, Jeremy..."
    re.compile(r"^[A-Z][a-z]+ [A-Z][a-z]+$"),             # "Catherine Douillard" alone
]

# Lines that look like author/affiliation metadata
_AFFILIATION_PATTERN = re.compile(
    r"(university|institute|department|laboratory|lab|centre|center|"
    r"inria|cnrs|ieee|acm|springer|elsevier|@|\bemail\b)",
    re.IGNORECASE
)

# Signals that real content has started — stop stripping after these
_CONTENT_START_SIGNALS = [
    re.compile(r"^abstract\b", re.IGNORECASE),
    re.compile(r"^abstract\s*[—\-]", re.IGNORECASE),  # "Abstract —This work..."
    re.compile(r"^(I|1)[\.\s]+intro", re.IGNORECASE),
    re.compile(r"^introduction\b", re.IGNORECASE),
    re.compile(r"^I\.\s+[A-Z]"),
]


def _is_metadata_line(line: str) -> bool:
    line = line.strip()
    if not line:
        return True
    for pattern in _METADATA_PATTERNS:
        if pattern.match(line):
            return True
    # Short lines (< 80 chars) with affiliation keywords
    if len(line) < 80 and _AFFILIATION_PATTERN.search(line):
        return True
    return False


def _content_starts_here(line: str) -> bool:
    line = line.strip()
    for pattern in _CONTENT_START_SIGNALS:
        if pattern.match(line):
            return True
    return False


def _strip_preamble(text: str) -> str:
    """
    Strip metadata/preamble from the top of the document.

    Strategy:
    - Scan line by line up to max_preamble_lines
    - Stop and keep everything from the first line that signals real content:
        * Matches a content-start signal (Abstract, Introduction, Index Terms)
        * Matches a chapter/section heading pattern
        * Is a long sentence (>120 chars) that is NOT a metadata line
    - If nothing is found within max_preamble_lines, return full text unchanged
    """
    lines = text.split("\n")
    max_preamble_lines = 120  # generous upper bound

    for i, line in enumerate(lines):
        if i > max_preamble_lines:
            # Nothing found — return full text unchanged
            return text

        stripped = line.strip()

        # Explicit content-start signal
        if _content_starts_here(stripped):
            return "\n".join(lines[i:])

        # Section/chapter heading
        if stripped and any(p.match(stripped) for p in _HEADING_PATTERNS):
            return "\n".join(lines[i:])

        # Long sentence = real prose (starts Capital+lowercase, not a title)
        if (len(stripped) > 60
                and not _is_metadata_line(stripped)
                and len(stripped) > 1
                and stripped[0].isupper()
                and stripped[1].islower()):
            return "\n".join(lines[i:])

    return text


# ── Chapter heading patterns ──────────────────────────────────────────────────

_HEADING_PATTERNS = [
    # IEEE style: "I. INTRODUCTION", "II. RELATED WORK"
    # Also handles spaced OCR artifacts like "I. I NTRODUCTION"
    re.compile(r"^([IVX]+\.\s+[A-Z][A-Z\s\-]{2,60})$", re.MULTILINE),
    re.compile(r"^([IVX]+\.\s+[A-Z]\s[A-Z\s\-]{2,60})$", re.MULTILINE),
    # Thesis style: "Chapter 1", "Chapter 1: Introduction"
    re.compile(r"^(chapter\s+\d+[\.\:\-]?.{0,60})$", re.IGNORECASE | re.MULTILINE),
    # Numbered: "1. Introduction", "2.1 Background", "4.2.1 Results"
    re.compile(r"^(\d+(\.\d+)*[\.\s]+[A-Z][A-Za-z\s\-]{2,60})$", re.MULTILINE),
    # ALL CAPS short line: "INTRODUCTION", "CONCLUSION", "REFERENCES"
    re.compile(r"^([A-Z][A-Z\s\-]{3,50})$", re.MULTILINE),
    # Title case standalone headings — Abstract excluded so its content is kept
    re.compile(
        r"^(Introduction|Background|Methodology|Results|Discussion|"
        r"Conclusion|References|Appendix|Acknowledgements?|Related Work|"
        r"Proposed Method|Experimental|Evaluation|Future Work)s?$",
        re.IGNORECASE | re.MULTILINE
    ),
]


def _extract_chapter_markers(text: str) -> List[Tuple[int, str]]:
    """Return sorted list of (char_offset, chapter_name) from heading matches."""
    markers = []
    seen_offsets = set()

    for pattern in _HEADING_PATTERNS:
        for match in pattern.finditer(text):
            offset = match.start()
            heading = match.group(1).strip()
            if len(heading) > 80 or len(heading) < 3:
                continue
            if offset in seen_offsets:
                continue
            seen_offsets.add(offset)
            markers.append((offset, heading))

    markers.sort(key=lambda x: x[0])
    return markers


def _chapter_at_offset(offset: int, markers: List[Tuple[int, str]]) -> str:
    """Return the chapter label most recently seen before this offset."""
    chapter = "Preamble"
    for marker_offset, marker_name in markers:
        if marker_offset <= offset:
            chapter = marker_name
        else:
            break
    return chapter


def _is_heading_line(line: str) -> bool:
    """Check if a single line matches any heading pattern."""
    line = line.strip()
    if not line or len(line) > 80:
        return False
    return any(p.match(line) for p in _HEADING_PATTERNS)


# ── PDF extraction ────────────────────────────────────────────────────────────

def _extract_pdf(filepath: Path) -> Tuple[str, List[Tuple[int, int]]]:
    """
    Extract full text from PDF page by page.
    Returns (full_text, page_offsets) where page_offsets is
    a list of (char_offset, page_number).
    """
    from pypdf import PdfReader

    reader = PdfReader(str(filepath))
    full_text = ""
    page_offsets: List[Tuple[int, int]] = []

    for page_num, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""

        # Fix hyphenated line breaks
        raw = re.sub(r"-\n", "", raw)
        # Join wrapped lines (newline + lowercase continuation)
        raw = re.sub(r"\n(?=[a-z\(\[])", " ", raw)
        # Collapse multiple spaces
        raw = re.sub(r" {2,}", " ", raw)

        page_offsets.append((len(full_text), page_num))
        full_text += raw + "\n\n"

    return full_text, page_offsets


# ── DOCX extraction ───────────────────────────────────────────────────────────

def _extract_docx(filepath: Path) -> Tuple[str, List[Tuple[int, int]]]:
    """Extract full text from DOCX paragraph by paragraph."""
    from docx import Document

    doc = Document(str(filepath))
    full_text = ""

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        full_text += text + "\n\n"

    return full_text, []  # DOCX has no page offsets at this level


# ── Page lookup ───────────────────────────────────────────────────────────────

def _page_at_offset(
    offset: int, page_offsets: List[Tuple[int, int]]
) -> Optional[int]:
    if not page_offsets:
        return None
    page = page_offsets[0][1]
    for page_offset, page_num in page_offsets:
        if page_offset <= offset:
            page = page_num
        else:
            break
    return page


# ── Fragment detection ────────────────────────────────────────────────────────

def _is_fragment(text: str) -> bool:
    """
    Return True if the chunk looks like a sentence fragment
    (starts with punctuation or a lowercase letter).
    """
    text = text.strip()
    if not text:
        return True
    # Starts with punctuation (mid-sentence cut)
    if text[0] in ".,;:)]}":
        return True
    # Starts with lowercase (continuation of previous sentence)
    if text[0].islower():
        return True
    return False


# ── Public API ────────────────────────────────────────────────────────────────

def ingest_document(filepath: Path) -> List[Dict[str, Any]]:
    """
    Main entry point.
    Returns list of chunk dicts ready for embedding.
    Raises ValueError for unsupported types or empty documents.
    """
    suffix = filepath.suffix.lower()

    if suffix == ".pdf":
        full_text, page_offsets = _extract_pdf(filepath)
    elif suffix in (".docx", ".doc"):
        full_text, page_offsets = _extract_docx(filepath)
    else:
        raise ValueError(
            f"Unsupported file type: {suffix}. Please upload PDF or DOCX."
        )

    if not full_text.strip():
        raise ValueError(
            "No text could be extracted. "
            "The document may be scanned or image-based."
        )

    # Strip metadata preamble from the top if present
    full_text = _strip_preamble(full_text)

    # Detect chapter markers for display tagging
    chapter_markers = _extract_chapter_markers(full_text)

    # LangChain splitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", " ", ""],
        length_function=len,
    )

    lc_docs = splitter.create_documents([full_text])

    # Build final chunk list
    chunks: List[Dict[str, Any]] = []
    chunk_id = 0
    char_cursor = 0

    for doc in lc_docs:
        text = doc.page_content.strip()

        # Strip heading lines that leaked into chunk content
        cleaned_lines = [
            line for line in text.split("\n")
            if not _is_heading_line(line)
        ]
        text = "\n".join(cleaned_lines).strip()

        # Skip short chunks
        if len(text) < settings.min_chunk_length:
            char_cursor += len(doc.page_content)
            continue

        # Skip fragment chunks
        if _is_fragment(text):
            char_cursor += len(doc.page_content)
            continue

        # Find approximate offset
        search_key = text[:50].replace("\n", " ")
        offset = full_text.find(text[:30], char_cursor)
        if offset == -1:
            offset = char_cursor

        chunks.append({
            "id": chunk_id,
            "text": text,
            "chapter": _chapter_at_offset(offset, chapter_markers),
            "page": _page_at_offset(offset, page_offsets),
            "char_start": offset,
        })

        chunk_id += 1
        char_cursor = max(0, offset - settings.chunk_overlap)

    if not chunks:
        raise ValueError(
            "Document parsed but produced no usable chunks. "
            "Try lowering MIN_CHUNK_LENGTH in your .env file."
        )

    return chunks
