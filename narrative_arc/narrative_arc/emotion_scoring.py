"""
Step 2: Multi-Dimensional Emotion Scoring
-------------------------------------------
Scores each text chunk across multiple emotion dimensions using a
pretrained transformer model (context-aware — correctly handles negation,
unlike dictionary/lexicon lookup).

Primary model: j-hartmann/emotion-english-distilroberta-base
  -> 7 Ekman-style emotions: anger, disgust, fear, joy, neutral, sadness, surprise

A tiny offline fallback lexicon is included so the pipeline still runs
end-to-end without internet access / model download (useful for quick
testing); the transformer path is the one you'd report as your method.
"""

import numpy as np

EMOTIONS = ["anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral"]

_classifier = None  # lazy-loaded, cached across calls


def _get_transformer_classifier():
    global _classifier
    if _classifier is None:
        from transformers import pipeline
        _classifier = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None,          # return scores for every label, not just the top one
            truncation=True,
        )
    return _classifier


def score_chunk_transformer(chunk: str) -> dict:
    """Return a dict of {emotion: score} for one chunk using the transformer model."""
    clf = _get_transformer_classifier()
    # Model has a 512-token limit; truncation=True in the pipeline handles long chunks.
    results = clf(chunk)[0]
    return {r["label"]: r["score"] for r in results}


# ---------------------------------------------------------------------
# Offline fallback: a small hand-built valence/emotion lexicon.
# NOT the method to report — only here so the pipeline is runnable
# without downloading a model (e.g. for a quick offline smoke test).
# ---------------------------------------------------------------------
_FALLBACK_LEXICON = {
    "joy": ["happy", "joy", "delight", "smile", "laugh", "love", "wonderful", "glad", "cheerful", "triumph"],
    "sadness": ["sad", "grief", "sorrow", "cry", "tears", "mourn", "lonely", "despair", "loss", "weep"],
    "anger": ["anger", "rage", "furious", "hate", "shout", "fury", "resent", "outrage"],
    "fear": ["fear", "afraid", "terror", "scared", "dread", "panic", "anxious", "horror"],
    "surprise": ["sudden", "shock", "amazed", "astonish", "unexpected", "startled"],
    "disgust": ["disgust", "revolt", "repulsed", "vile", "loathe"],
}
_NEGATIONS = {"not", "never", "no", "n't", "cannot", "without"}


def score_chunk_fallback(chunk: str) -> dict:
    """Crude negation-aware lexicon scorer, used only when no transformer is available."""
    words = chunk.lower().split()
    scores = {e: 0.0 for e in EMOTIONS}
    for idx, w in enumerate(words):
        w_clean = w.strip(".,!?;:\"'")
        for emo, lex in _FALLBACK_LEXICON.items():
            if w_clean in lex:
                # flip the hit if one of the previous 3 words was a negation
                negated = any(n in words[max(0, idx - 3):idx] for n in _NEGATIONS)
                if negated:
                    scores["sadness"] += 0.5  # crude: negated positive -> mild negative
                else:
                    scores[emo] += 1.0
    total = sum(scores.values())
    if total == 0:
        scores["neutral"] = 1.0
        total = 1.0
    return {k: v / total for k, v in scores.items()}


def score_chunks(chunks, use_transformer: bool = True, verbose: bool = True):
    """
    Score every chunk, returning a (n_chunks, n_emotions) numpy array
    plus the ordered emotion label list.
    """
    rows = []
    for i, chunk in enumerate(chunks):
        if verbose and i % 10 == 0:
            print(f"  scoring chunk {i + 1}/{len(chunks)}")
        try:
            scores = score_chunk_transformer(chunk) if use_transformer else score_chunk_fallback(chunk)
        except Exception as e:
            if verbose:
                print(f"  [transformer unavailable: {e}] falling back to lexicon scorer")
            use_transformer = False
            scores = score_chunk_fallback(chunk)
        rows.append([scores.get(e, 0.0) for e in EMOTIONS])
    return np.array(rows), EMOTIONS


def valence_curve(emotion_matrix: np.ndarray, emotions=EMOTIONS) -> np.ndarray:
    """
    Collapse the multi-dimensional emotion matrix into a single
    valence curve (positive - negative) for archetype shape matching.
    """
    positive = {"joy", "surprise"}
    negative = {"anger", "disgust", "fear", "sadness"}
    pos_idx = [i for i, e in enumerate(emotions) if e in positive]
    neg_idx = [i for i, e in enumerate(emotions) if e in negative]
    pos = emotion_matrix[:, pos_idx].sum(axis=1)
    neg = emotion_matrix[:, neg_idx].sum(axis=1)
    return pos - neg
