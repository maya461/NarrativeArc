"""
NarrativeArc — main pipeline
================================
Runs all 8 steps end-to-end on a story and saves plots + a summary.

Usage:
    python main.py --input data/sample_story.txt --output outputs/ --no-transformer
    python main.py --input https://www.gutenberg.org/cache/epub/1260/pg1260.txt \\
                    --gutenberg --output outputs/

Flags:
    --no-transformer   use the offline lexicon fallback instead of the
                        transformer emotion model (fast, no download —
                        good for a quick smoke test; NOT what you'd
                        report as your method)
    --no-characters     skip NER character-arc extraction (also useful
                        if spaCy / its model isn't installed yet)
"""

import argparse
import json
import os

import numpy as np

import preprocessing
import emotion_scoring
import character_detection
import turning_points
import shape_matching
import visualize


def analyze_chunks(chunks, use_transformer=True, do_characters=True, top_n_chars=5):
    """Analyze preprocessed chunks and return data needed by the CLI and UI."""
    if not chunks:
        raise ValueError("No story chunks were produced. Add more text or use a smaller chunk size.")

    emotion_matrix, emotions = emotion_scoring.score_chunks(
        chunks, use_transformer=use_transformer
    )
    curve = emotion_scoring.valence_curve(emotion_matrix, emotions)

    character_arcs = {}
    character_coverage = {}
    character_status = "disabled" if not do_characters else "no_characters_detected"
    if do_characters:
        try:
            characters = character_detection.find_main_characters(chunks, top_n=top_n_chars)
            character_arcs, character_coverage = character_detection.character_emotion_arcs(
                chunks, characters, use_transformer=use_transformer
            )
            character_status = "available" if character_arcs else "no_characters_detected"
        except RuntimeError as e:
            character_status = str(e)
            print(f"  [character analysis skipped: {e}]")

    smoothed = turning_points.smooth_curve(curve)
    peaks, valleys = turning_points.detect_turning_points(smoothed)
    events = turning_points.describe_turning_points(smoothed, peaks, valleys)
    best_name, best_dist, ranked = shape_matching.match_archetype(smoothed)

    return {
        "chunks": chunks,
        "emotion_matrix": emotion_matrix,
        "emotions": emotions,
        "curve": curve,
        "smoothed": smoothed,
        "peaks": peaks,
        "valleys": valleys,
        "turning_points": events,
        "best_archetype": best_name,
        "archetype_distance": best_dist,
        "archetype_ranking": ranked,
        "character_arcs": character_arcs,
        "character_coverage": character_coverage,
        "character_status": character_status,
    }


def run_pipeline(source, output_dir, is_gutenberg=False, window_size=500,
                  use_transformer=True, do_characters=True, top_n_chars=5,
                  return_analysis=False):
    os.makedirs(output_dir, exist_ok=True)

    # ---- Step 1: Preprocessing ----
    print("[1/8] Preprocessing & chunking...")
    chunks = preprocessing.preprocess(source, window_size=window_size, is_gutenberg=is_gutenberg)
    print(f"      {len(chunks)} chunks")

    print("[2/8] Scoring emotions, characters, turning points, and archetype...")
    analysis = analyze_chunks(
        chunks, use_transformer=use_transformer, do_characters=do_characters,
        top_n_chars=top_n_chars,
    )
    emotion_matrix = analysis["emotion_matrix"]
    emotions = analysis["emotions"]
    curve = analysis["curve"]
    smoothed = analysis["smoothed"]
    peaks = analysis["peaks"]
    valleys = analysis["valleys"]
    events = analysis["turning_points"]
    best_name = analysis["best_archetype"]
    best_dist = analysis["archetype_distance"]
    ranked = analysis["archetype_ranking"]
    character_arcs = analysis["character_arcs"]

    # ---- Step 8: Visualization ----
    print("[8/8] Generating plots...")
    visualize.plot_overall_arc(curve, smoothed, peaks, valleys,
                                save_path=os.path.join(output_dir, "01_overall_arc.png"))
    visualize.plot_emotion_breakdown(emotion_matrix, emotions,
                                      save_path=os.path.join(output_dir, "02_emotion_breakdown.png"))
    if character_arcs:
        visualize.plot_character_arcs(character_arcs,
                                       save_path=os.path.join(output_dir, "03_character_arcs.png"))
    archetype_curves = shape_matching.get_archetype_curves()
    visualize.plot_archetype_match(smoothed, best_name, archetype_curves[best_name],
                                    save_path=os.path.join(output_dir, "04_archetype_match.png"))

    # ---- Save summary JSON ----
    summary = {
        "n_chunks": len(chunks),
        "best_archetype": best_name,
        "archetype_distance": round(best_dist, 4),
        "archetype_ranking": [(n, round(d, 4)) for n, d in ranked],
        "turning_points": events,
        "main_characters": list(character_arcs.keys()),
        "character_mention_coverage": analysis["character_coverage"],
    }
    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone. Results saved to: {output_dir}")
    return (summary, analysis) if return_analysis else summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NarrativeArc pipeline")
    parser.add_argument("--input", required=True, help="Local file path or URL to the story text")
    parser.add_argument("--output", default="outputs", help="Directory to save plots/summary")
    parser.add_argument("--gutenberg", action="store_true", help="Strip Project Gutenberg header/footer")
    parser.add_argument("--window", type=int, default=500, help="Words per chunk")
    parser.add_argument("--no-transformer", action="store_true", help="Use offline lexicon fallback scorer")
    parser.add_argument("--no-characters", action="store_true", help="Skip character-arc extraction")
    parser.add_argument("--top-chars", type=int, default=5, help="Number of main characters to track")
    parser.add_argument("--compare", help="Optional second story path or URL to compare with the first")
    args = parser.parse_args()

    result = run_pipeline(
        source=args.input,
        output_dir=args.output,
        is_gutenberg=args.gutenberg,
        window_size=args.window,
        use_transformer=not args.no_transformer,
        do_characters=not args.no_characters,
        top_n_chars=args.top_chars,
        return_analysis=bool(args.compare),
    )
    if args.compare:
        _, first = result
        other_chunks = preprocessing.preprocess(
            args.compare, window_size=args.window, is_gutenberg=args.gutenberg
        )
        second = analyze_chunks(
            other_chunks, use_transformer=not args.no_transformer, do_characters=False
        )
        distance, _ = shape_matching.compare_stories(first["curve"], second["curve"])
        print(f"DTW distance between stories: {distance:.4f} (lower means more similar arcs)")
