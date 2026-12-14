"""Evaluation helpers for labeled emotion examples."""

import csv

import numpy as np

import emotion_scoring


GOEMOTIONS_TO_PROJECT = {
    "anger": "anger",
    "annoyance": "anger",
    "disapproval": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "nervousness": "fear",
    "joy": "joy",
    "amusement": "joy",
    "excitement": "joy",
    "gratitude": "joy",
    "love": "joy",
    "optimism": "joy",
    "pride": "joy",
    "relief": "joy",
    "sadness": "sadness",
    "disappointment": "sadness",
    "grief": "sadness",
    "remorse": "sadness",
    "surprise": "surprise",
    "realization": "surprise",
    "confusion": "surprise",
    "curiosity": "surprise",
    "neutral": "neutral",
}


def _safe_metrics(true_positive, false_positive, false_negative):
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate_labeled_csv(path, use_transformer=True, threshold=0.5):
    """Evaluate predictions against a CSV with `text` and pipe-separated `labels` columns.

    GoEmotions labels are collapsed into this project's seven labels. Unmapped
    labels are ignored; rows without any mapped labels are excluded.
    """
    texts = []
    expected = []
    skipped = 0
    with open(path, newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames or not {"text", "labels"}.issubset(reader.fieldnames):
            raise ValueError("CSV must have columns named 'text' and 'labels'.")
        for row in reader:
            text = (row.get("text") or "").strip()
            labels = {
                GOEMOTIONS_TO_PROJECT[label.strip().lower()]
                for label in (row.get("labels") or "").replace(",", "|").split("|")
                if label.strip().lower() in GOEMOTIONS_TO_PROJECT
            }
            if not text or not labels:
                skipped += 1
                continue
            texts.append(text)
            expected.append(labels)

    if not texts:
        raise ValueError("No rows with text and supported emotion labels were found.")

    scores, emotions = emotion_scoring.score_chunks(texts, use_transformer=use_transformer)
    predicted = scores >= threshold
    true_positive = np.zeros(len(emotions), dtype=int)
    false_positive = np.zeros(len(emotions), dtype=int)
    false_negative = np.zeros(len(emotions), dtype=int)
    exact_matches = 0

    for row_index, gold_labels in enumerate(expected):
        gold = np.array([emotion in gold_labels for emotion in emotions])
        guess = predicted[row_index]
        true_positive += gold & guess
        false_positive += ~gold & guess
        false_negative += gold & ~guess
        exact_matches += int(np.array_equal(gold, guess))

    per_class = {}
    confusion = {}
    included_f1 = []
    for index, emotion in enumerate(emotions):
        metrics = _safe_metrics(
            int(true_positive[index]), int(false_positive[index]), int(false_negative[index])
        )
        per_class[emotion] = metrics
        confusion[emotion] = {
            "true_positive": int(true_positive[index]),
            "false_positive": int(false_positive[index]),
            "false_negative": int(false_negative[index]),
            "true_negative": len(texts) - int(
                true_positive[index] + false_positive[index] + false_negative[index]
            ),
        }
        if true_positive[index] + false_negative[index]:
            included_f1.append(metrics["f1"])

    micro = _safe_metrics(
        int(true_positive.sum()), int(false_positive.sum()), int(false_negative.sum())
    )
    return {
        "examples": len(texts),
        "skipped_rows": skipped,
        "threshold": threshold,
        "exact_match_accuracy": exact_matches / len(texts),
        "macro_f1_present_labels": float(np.mean(included_f1)) if included_f1 else 0.0,
        "micro": micro,
        "per_class": per_class,
        "confusion": confusion,
    }