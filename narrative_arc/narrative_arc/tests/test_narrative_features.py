import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import evaluation
import shape_matching


class NarrativeFeatureTests(unittest.TestCase):
    def test_synthetic_archetypes_match_their_own_shapes(self):
        for name, curve in shape_matching.get_archetype_curves().items():
            with self.subTest(archetype=name):
                best_name, _, _ = shape_matching.match_archetype(curve)
                self.assertEqual(best_name, name)

    def test_evaluation_maps_goemotions_labels_and_computes_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "examples.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=["text", "labels"])
                writer.writeheader()
                writer.writerow({"text": "delighted", "labels": "joy|amusement"})
                writer.writerow({"text": "furious", "labels": "anger"})

            scores = np.zeros((2, len(evaluation.emotion_scoring.EMOTIONS)))
            scores[0, evaluation.emotion_scoring.EMOTIONS.index("joy")] = 0.8
            scores[1, evaluation.emotion_scoring.EMOTIONS.index("anger")] = 0.9
            with patch.object(evaluation.emotion_scoring, "score_chunks", return_value=(scores, evaluation.emotion_scoring.EMOTIONS)):
                report = evaluation.evaluate_labeled_csv(csv_path, threshold=0.3)

        self.assertEqual(report["examples"], 2)
        self.assertEqual(report["exact_match_accuracy"], 1.0)
        self.assertEqual(report["micro"]["f1"], 1.0)
        self.assertEqual(report["confusion"]["anger"]["true_positive"], 1)


if __name__ == "__main__":
    unittest.main()