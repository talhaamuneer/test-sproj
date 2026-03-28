import logging
from datetime import datetime
from typing import Any, Dict
from typing import List, Tuple
import re


def simple_retrieve(chunks: List[str], query: str, top_k: int = 10) -> List[str]:
    """A very small retrieval heuristic for demonstration/testing.

    Scores chunks by number of unique query terms present (case-insensitive).
    Returns top_k chunks sorted by score desc.
    """
    if not query:
        return []

    # tokenize query: split on non-word characters
    terms = set([t.lower() for t in re.split(r"\W+", query) if t.strip()])
    if not terms:
        return []

    scored: List[Tuple[int, str]] = []
    for chunk in chunks:
        text = chunk.lower()
        score = sum(1 for t in terms if t in text)
        if score > 0:
            scored.append((score, chunk))

    # sort desc by score then preserve original order
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]


def dedupe_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out


def heuristic_verify_chunk(query: str, chunk: str) -> Tuple[bool, str]:
    """Heuristic judge: consider chunk relevant if it contains any keyword from query.

    Returns (is_relevant, justification)
    """
    terms = [t.lower() for t in re.split(r"\W+", query) if t.strip()]
    low = chunk.lower()
    for t in terms:
        if t and t in low:
            return True, f"Contains keyword '{t}'"
    return False, "No query keywords found in chunk"

def setup_logging():
    """Configure logging for the application"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
        ]
    )

def format_datetime(dt: datetime) -> str:
    """Format datetime to string"""
    return dt.isoformat() if dt else None

def sanitize_user_data(user_data: Dict[str, Any]) -> Dict[str, Any]:
    """Remove sensitive information from user data"""
    if "password_hash" in user_data:
        del user_data["password_hash"]
    if "password_reset_token" in user_data:
        del user_data["password_reset_token"]
    return user_data