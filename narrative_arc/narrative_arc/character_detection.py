"""
Step 3: Character Detection
-----------------------------
Uses spaCy's Named Entity Recognition to find PERSON entities, keeps the
most frequently mentioned names as "main characters", then attributes
each chunk's emotion score to every main character mentioned in that chunk.
"""

import re
from collections import Counter

import numpy as np

import emotion_scoring

_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        try:
            import spacy
        except ImportError as e:
            raise RuntimeError(
                "spaCy is not installed. Install it with:\n"
                "  pip install spacy && python -m spacy download en_core_web_sm"
            ) from e
        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError as e:
            raise RuntimeError(
                "spaCy model 'en_core_web_sm' not found. Install it with:\n"
                "  python -m spacy download en_core_web_sm"
            ) from e
    return _nlp


def _normalize_name(name: str) -> str:
    """Collapse 'Mr. Darcy' / 'Darcy' / 'Fitzwilliam Darcy' style variants to a surname key."""
    name = re.sub(r"^(Mr|Mrs|Ms|Miss|Dr|Lord|Lady|Sir)\.?\s+", "", name.strip())
    return name.split()[-1] if name.split() else name


def find_main_characters(chunks, top_n: int = 5):
    """Run NER over all chunks and return the top_n most-mentioned character names."""
    nlp = _get_nlp()
    counts = Counter()
    for chunk in chunks:
        doc = nlp(chunk)
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                counts[_normalize_name(ent.text)] += 1
    # drop single-mention noise
    main_chars = [name for name, c in counts.most_common(top_n) if c > 1]
    return main_chars


def character_mentions_per_chunk(chunks, characters):
    """
    For each chunk, return a boolean vector indicating which of `characters`
    are mentioned in it (simple substring match on normalized surname).
    """
    mention_matrix = np.zeros((len(chunks), len(characters)), dtype=bool)
    for i, chunk in enumerate(chunks):
        chunk_lower = chunk.lower()
        for j, name in enumerate(characters):
            if name.lower() in chunk_lower:
                mention_matrix[i, j] = True
    return mention_matrix


def character_arcs(valence_curve: np.ndarray, mention_matrix: np.ndarray, characters):
    """
    Build a per-character emotional arc: the story's valence curve restricted
    to (and only to) the chunks where that character is mentioned, then
    forward-filled across gaps so each character has a full-length curve
    for plotting / comparison.
    """
    arcs = {}
    for j, name in enumerate(characters):
        present = mention_matrix[:, j]
        arc = np.full(len(valence_curve), np.nan)
        arc[present] = valence_curve[present]
        # forward-fill, then back-fill any leading NaNs
        last = None
        for i in range(len(arc)):
            if not np.isnan(arc[i]):
                last = arc[i]
            elif last is not None:
                arc[i] = last
        first_valid = next((v for v in arc if not np.isnan(v)), 0.0)
        arc = np.where(np.isnan(arc), first_valid, arc)
        arcs[name] = arc
    return arcs


def character_emotion_arcs(chunks, characters, use_transformer=True):
    """Score sentences mentioning each character and interpolate sparse chunks.

    This is a mention-context proxy, not coreference resolution or a claim about
    a character's private emotional state.
    """
    sentence_pattern = re.compile(r"(?<=[.!?])\s+")
    arcs = {}
    coverage = {}

    for name in characters:
        name_pattern = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.IGNORECASE)
        chunk_scores = np.full(len(chunks), np.nan)
        matched_sentences = []
        matched_indices = []

        for chunk_index, chunk in enumerate(chunks):
            sentences = sentence_pattern.split(chunk)
            mentions = [sentence.strip() for sentence in sentences if name_pattern.search(sentence)]
            if mentions:
                matched_sentences.extend(mentions)
                matched_indices.extend([chunk_index] * len(mentions))

        if not matched_sentences:
            continue

        emotion_matrix, emotions = emotion_scoring.score_chunks(
            matched_sentences, use_transformer=use_transformer, verbose=False
        )
        sentence_valence = emotion_scoring.valence_curve(emotion_matrix, emotions)
        totals = np.zeros(len(chunks))
        counts = np.zeros(len(chunks))
        for chunk_index, score in zip(matched_indices, sentence_valence):
            totals[chunk_index] += score
            counts[chunk_index] += 1

        present = counts > 0
        chunk_scores[present] = totals[present] / counts[present]
        observed = np.flatnonzero(present)
        arcs[name] = np.interp(np.arange(len(chunks)), observed, chunk_scores[present])
        coverage[name] = round(float(present.mean()), 3)

    return arcs, coverage
