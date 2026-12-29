"""Small local-only retriever for project runbooks and architecture notes."""
from __future__ import annotations

import re
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_FILES = (
    "README.md",
    "LIVE_SIMULATION_GUIDE.md",
    "ARCHITECTURE_AUDIT.md",
    "project_aether_backend/README.md",
    "M2-AI-ML/README.md",
)
TOKEN_RE = re.compile(r"[a-z0-9_]+", re.IGNORECASE)
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "do",
    "for", "from", "how", "i", "in", "is", "it", "of", "on", "or", "our",
    "the", "this", "to", "we", "what", "when", "which", "with", "you",
}


def _chunks(text: str, source: str, max_chars: int = 900) -> list[dict[str, str]]:
    """Split local markdown into readable sections without losing source labels."""
    result: list[dict[str, str]] = []
    for section in re.split(r"\n\s*\n", text):
        cleaned = " ".join(section.split())
        if not cleaned:
            continue
        while len(cleaned) > max_chars:
            split_at = cleaned.rfind(" ", 0, max_chars)
            if split_at < max_chars // 2:
                split_at = max_chars
            result.append({"source": source, "text": cleaned[:split_at]})
            cleaned = cleaned[split_at:].strip()
        result.append({"source": source, "text": cleaned})
    return result


def retrieve(question: str, limit: int = 4) -> list[dict[str, str]]:
    """Return the most lexically relevant passages from bundled local docs."""
    query_terms = {
        token.lower() for token in TOKEN_RE.findall(question)
        if token.lower() not in STOP_WORDS and len(token) > 1
    }
    if not query_terms:
        query_terms = {token.lower() for token in TOKEN_RE.findall(question)}

    candidates: list[dict[str, str]] = []
    for relative_path in KNOWLEDGE_FILES:
        path = REPOSITORY_ROOT / relative_path
        try:
            contents = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        candidates.extend(_chunks(contents, relative_path))

    ranked: list[tuple[float, int, dict[str, str]]] = []
    for index, chunk in enumerate(candidates):
        words = [word.lower() for word in TOKEN_RE.findall(chunk["text"])]
        if not words:
            continue
        counts: dict[str, int] = {}
        for word in words:
            counts[word] = counts.get(word, 0) + 1
        score = sum(min(counts.get(term, 0), 3) / (1 + len(words) / 100) for term in query_terms)
        if score > 0:
            ranked.append((score, index, chunk))

    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [chunk for _score, _index, chunk in ranked[:limit]]
