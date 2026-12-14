# NarrativeArc

**NarrativeArc** is a Python and Streamlit application that analyzes emotional trajectories in stories. It estimates emotions across timeline segments, identifies emotional peaks and valleys, tracks recurring characters through named entities, matches narrative shape archetypes, and compares two stories using Dynamic Time Warping (DTW).

## Demo

[Watch the NarrativeArc demo](./DEMO.mp4)

## Features

- Upload or paste a story for analysis
- Build a multi-emotion and overall valence timeline
- Detect emotional peaks and valleys
- Estimate character mention-context arcs with spaCy NER
- Match the emotional curve against six narrative archetypes
- Compare two stories with normalized DTW distance
- Evaluate labeled emotion predictions through the app
- Download a JSON analysis summary

## Tech Stack

- Python
- Streamlit
- Hugging Face Transformers
- PyTorch
- spaCy with `en_core_web_sm`
- NumPy
- SciPy
- Matplotlib
- Pandas

## Project Structure

```text
narrative_arc/
  narrative_arc/
    app.py
    main.py
    preprocessing.py
    emotion_scoring.py
    character_detection.py
    turning_points.py
    shape_matching.py
    visualize.py
    evaluation.py
    requirements.txt
    data/
    outputs/
    tests/
DEMO.mp4
```

## Setup

Open PowerShell and change to the application directory:

```powershell
cd "narrative_arc\narrative_arc"
```

Create a virtual environment and install dependencies:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m spacy download en_core_web_sm
```

## Run the Browser App

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Run the CLI

Quick offline test:

```powershell
.\.venv\Scripts\python.exe main.py --input data\sample_story.txt --output outputs --window 60 --no-transformer --no-characters
```

Full transformer-based analysis:

```powershell
.\.venv\Scripts\python.exe main.py --input data\sample_story.txt --output outputs --window 60
```

## How It Works

1. The text is cleaned and divided into sequential chunks.
2. A pretrained DistilRoBERTa emotion model scores each chunk across anger, disgust, fear, joy, sadness, surprise, and neutral.
3. Positive and negative emotion scores are combined into a valence curve.
4. Savitzky-Golay smoothing and SciPy peak/valley detection identify candidate turning points.
5. spaCy named-entity recognition identifies recurring person names for character-arc estimation.
6. Dynamic Time Warping compares the normalized curve with reference narrative shapes or another story.

An offline lexicon fallback is available for quick testing, but the transformer is the primary scoring method.

## Limitations

- Character arcs are mention-context estimates, not coreference-based internal emotion measurements.
- Archetype matches indicate closest curve shapes, not definitive story genres or plot similarity.
- DTW story comparison compares emotional valence curves, not plot meaning or semantic similarity.
- The demo and source application are for research and demonstration purposes.
