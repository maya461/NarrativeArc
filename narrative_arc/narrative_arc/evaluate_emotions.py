"""Evaluate emotion predictions against a labeled CSV file."""

import argparse
import json

import evaluation


def main():
    parser = argparse.ArgumentParser(description="Evaluate NarrativeArc emotion predictions")
    parser.add_argument("--csv", required=True, help="CSV file with text and labels columns")
    parser.add_argument("--threshold", type=float, default=0.3, help="Per-label score threshold")
    parser.add_argument("--no-transformer", action="store_true", help="Use the offline fallback scorer")
    args = parser.parse_args()

    report = evaluation.evaluate_labeled_csv(
        args.csv,
        use_transformer=not args.no_transformer,
        threshold=args.threshold,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()