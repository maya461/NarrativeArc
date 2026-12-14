"""
Step 1: Text Preprocessing
---------------------------
Loads a story (local file or Project Gutenberg URL) and splits it into
sequential chunks, each representing one point in the narrative timeline.
"""

import re
import requests


def load_text(source: str) -> str:
    """Load story text from a local file path or a URL."""
    if source.startswith("http://") or source.startswith("https://"):
        resp = requests.get(source, timeout=30)
        resp.raise_for_status()
        text = resp.text
    else:
        with open(source, "r", encoding="utf-8") as f:
            text = f.read()
    return text


def strip_gutenberg_boilerplate(text: str) -> str:
    """Remove the standard Project Gutenberg header/footer if present."""
    start_marker = re.search(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.IGNORECASE)
    end_marker = re.search(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.IGNORECASE)
    start = start_marker.end() if start_marker else 0
    end = end_marker.start() if end_marker else len(text)
    return text[start:end].strip()


def clean_text(text: str) -> str:
    """Normalize whitespace."""
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_by_words(text: str, window_size: int = 500, stride: int = 500):
    """
    Split text into sequential chunks of ~window_size words.
    A sliding window (stride < window_size) gives a smoother timeline;
    stride == window_size gives non-overlapping chunks (faster, default).
    """
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk_words = words[i:i + window_size]
        if len(chunk_words) < 20:  # drop a tiny tail chunk
            break
        chunks.append(" ".join(chunk_words))
        i += stride
    return chunks


def preprocess(source: str, window_size: int = 500, stride: int = None, is_gutenberg: bool = False):
    """Full preprocessing pipeline: load -> (strip boilerplate) -> clean -> chunk."""
    raw = load_text(source)
    if is_gutenberg:
        raw = strip_gutenberg_boilerplate(raw)
    cleaned = clean_text(raw)
    chunks = chunk_by_words(cleaned, window_size=window_size, stride=stride or window_size)
    return chunks
