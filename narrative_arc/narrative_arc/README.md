# NarrativeArc

Computational Analysis of Emotional Trajectories and Character Dynamics in Stories.

## Demo Video

[Watch the NarrativeArc demo](./DEMO.mp4)

Takes a story (novel, script, transcript) and produces:
- an overall emotional trajectory, scored on multiple emotion dimensions (not one flat score)
- per-character emotional arcs (via NER)
- automatically detected turning points (story beats)
- a best-matching narrative archetype (DTW shape comparison against Vonnegut/Reagan-style shapes)
- a set of saved plots + a `summary.json`

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

`transformers` will download the emotion model (`j-hartmann/emotion-english-distilroberta-base`,
~330MB) from Hugging Face the first time you run it — needs internet once, then it's cached locally.

## Quick test (no downloads needed)

Runs instantly using the offline lexicon fallback instead of the transformer model —
good for checking the pipeline works before downloading anything:

```bash
python main.py --input data/sample_story.txt --output outputs --window 60 --no-transformer --no-characters
```

## Full run (the actual method to report)

```bash
python main.py --input data/sample_story.txt --output outputs --window 60
```

## Browser interface

Start the local interface from this directory:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
streamlit run app.py
```

The app supports pasted or uploaded stories, two-story emotional-arc comparison,
JSON summary downloads, and labeled emotion evaluation. Story text is analyzed
locally; the transformer model must be downloaded once before its first use.

## Compare stories from the CLI

```bash
python main.py --input data/story_a.txt --compare data/story_b.txt --output outputs
```

The comparison distance is between normalized valence curves only; it does not
measure plot or semantic similarity.

## Evaluate emotion predictions

Provide a CSV with `text` and `labels` columns. Use project emotion labels or
GoEmotions labels; separate multiple labels with `|`. For example, one CSV row
could be `"I am delighted",joy|amusement`.

```bash
python evaluate_emotions.py --csv data/labeled_examples.csv
```

GoEmotions labels are collapsed into seven broad project categories, and
unmapped labels are skipped. Since GoEmotions is Reddit-based and this model
returns seven-class scores, this is a coarse diagnostic, not a direct benchmark
against the original 27-label task. Include story-domain examples in any
evaluation you report.

## Running on a real book (Project Gutenberg)

```bash
python main.py \
  --input https://www.gutenberg.org/cache/epub/1260/pg1260.txt \
  --gutenberg --output outputs/jane_eyre
```

Find book URLs by searching the title on gutenberg.org, opening the book page, and
copying the "Plain Text UTF-8" link.

## Project structure

```
preprocessing.py        Step 1 — load, clean, chunk text into a timeline
emotion_scoring.py       Step 2 — transformer-based multi-emotion scoring (+ offline fallback)
character_detection.py   Step 3 — NER main-character detection + per-character arcs
turning_points.py        Step 5 — Savitzky-Golay smoothing + scipy peak/valley detection
shape_matching.py        Steps 6–7 — DTW (implemented from scratch) + archetype matching + story comparison
visualize.py              Step 8 — all plots
main.py                   orchestrates the full 8-step pipeline, CLI entry point
app.py                    Streamlit interface for analysis, comparison, evaluation
evaluation.py             labeled-set metrics and GoEmotions category mapping
data/sample_story.txt     a short synthetic Cinderella-shaped test story
```

## Comparing two stories directly (Step 7)

```python
import preprocessing, emotion_scoring, shape_matching

chunks_a = preprocessing.preprocess("book_a.txt")
chunks_b = preprocessing.preprocess("book_b.txt")

matrix_a, emotions = emotion_scoring.score_chunks(chunks_a)
matrix_b, _ = emotion_scoring.score_chunks(chunks_b)

curve_a = emotion_scoring.valence_curve(matrix_a, emotions)
curve_b = emotion_scoring.valence_curve(matrix_b, emotions)

distance, path = shape_matching.compare_stories(curve_a, curve_b)
print("DTW distance between the two stories:", distance)
```

## Notes

- `--no-transformer` uses a small hand-built negation-aware lexicon scorer instead of the
  transformer model. It's only there so you can sanity-check the pipeline offline — **the
  transformer-based scorer is the method you'd report**, since it's what actually understands
  context and negation the way the project write-up describes.
- `--no-characters` skips NER if spaCy / its model isn't installed yet.
- Character arcs score sentences that directly mention detected names and
  interpolate between observed segments. This is a mention-context proxy, not
  coreference resolution or direct measurement of a character's internal state.
- Turning-point sensitivity is controlled by `prominence` in `turning_points.detect_turning_points()`
  — raise it to flag only bigger emotional swings, lower it to catch more/smaller ones.
- DTW is implemented from scratch in `shape_matching.py` (no external DTW package needed) —
  worth mentioning in your report as something you built rather than imported.
