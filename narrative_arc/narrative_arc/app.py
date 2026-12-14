"""Streamlit interface for NarrativeArc analysis and evaluation."""

import html as _html
import json
import os
import random
import re
import tempfile

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import evaluation
import main
import preprocessing
import shape_matching
import visualize

BG = "#0A0D26"
CARD = "#141935"
BORDER = "#2C3363"
CYAN = "#4CC9F0"
VIOLET = "#8C7AE6"
GOLD = "#FFD166"
RED = "#EF476F"
TEXT = "#E8EBFF"
MUTED = "#9CA3C9"
SAMPLE_PATH = os.path.join("data", "sample_story.txt")

st.set_page_config(page_title="NarrativeArc", page_icon="🌌", layout="wide")


def _starfield_css(n=70, seed=7):
    rnd = random.Random(seed)
    layers = []
    for _ in range(n):
        x, y = rnd.uniform(0, 100), rnd.uniform(0, 100)
        radius = rnd.choice([0.6, 0.8, 1.0, 1.2, 1.5])
        alpha = rnd.uniform(0.25, 0.9)
        layers.append(
            f"radial-gradient({radius}px {radius}px at {x:.1f}% {y:.1f}%, "
            f"rgba(255,255,255,{alpha:.2f}), transparent)"
        )
    return ",".join(layers)


_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600&display=swap');
html, body, .stApp, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { color: __TEXT__; background: radial-gradient(ellipse at 85% -5%, rgba(76,201,240,.16), transparent 50%), radial-gradient(ellipse at 5% 105%, rgba(140,122,230,.18), transparent 50%), #070918; }
.stApp::before { content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0; opacity: .6; background-image: __STARS__; }
.block-container { position: relative; z-index: 1; padding-top: 2rem; max-width: 1200px; }
#MainMenu, footer { visibility: hidden; }
[data-testid="stAppDeployButton"], [data-testid="stToolbar"] { display: none; }
[data-testid="stHeader"] { background: transparent; }
h1, h2, h3 { font-family: 'Fraunces', Georgia, serif !important; color: #fff; letter-spacing: 0; }
.na-hero { position: relative; overflow: hidden; padding: 32px 36px; margin-bottom: 22px; border: 1px solid __BORDER__; border-radius: 16px; background: linear-gradient(135deg, rgba(27,33,72,.85), rgba(10,13,38,.85)); }
.na-eyebrow { color: __GOLD__; font-size: 12px; font-weight: 600; text-transform: uppercase; }
.na-hero h1 { font-size: 48px; line-height: 1.08; margin: 10px 0 12px; background: linear-gradient(90deg, #fff 30%, __CYAN__); -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; }
.na-hero p { color: __MUTED__; font-size: 16px; max-width: 620px; margin: 0 0 18px; }
.na-chips { display: flex; flex-wrap: wrap; gap: 8px; }
.na-chip { font-size: 12px; padding: 6px 13px; border-radius: 999px; color: __TEXT__; border: 1px solid __BORDER__; background: rgba(76,201,240,.08); }
.na-section { margin: 26px 0 10px; }
.na-section .t { font-family: 'Fraunces', serif; font-size: 22px; font-weight: 600; color: #fff; }
.na-section .s { color: __MUTED__; font-size: 13px; margin-top: 2px; }
.na-section .bar { width: 38px; height: 3px; border-radius: 3px; margin-top: 8px; background: linear-gradient(90deg, __CYAN__, __VIOLET__); }
.na-stat { background: rgba(20,25,53,.78); border: 1px solid __BORDER__; border-radius: 12px; padding: 18px 20px; height: 100%; }
.na-stat-label { color: __MUTED__; font-size: 11px; font-weight: 600; text-transform: uppercase; }
.na-stat-value { color: #fff; font-family: 'Fraunces', serif; font-size: 25px; font-weight: 700; margin: 6px 0 2px; line-height: 1.2; overflow-wrap: anywhere; }
.na-stat-sub { color: __MUTED__; font-size: 12px; }
.na-panel { background: rgba(20,25,53,.78); border: 1px solid __BORDER__; border-radius: 12px; padding: 18px 20px; }
.na-panel h4 { margin: 0 0 12px; color: #fff; font-size: 14px; }
.na-row { margin-bottom: 11px; }
.na-row-top { display: flex; justify-content: space-between; font-size: 13px; color: __TEXT__; margin-bottom: 5px; gap: 10px; }
.na-row-top span:last-child { color: __MUTED__; white-space: nowrap; }
.na-track { height: 7px; border-radius: 7px; background: rgba(255,255,255,.07); overflow: hidden; }
.na-fill { height: 100%; border-radius: 7px; background: linear-gradient(90deg, __VIOLET__, __CYAN__); }
.na-fill.best { background: linear-gradient(90deg, __CYAN__, __GOLD__); }
.na-tp { display: flex; flex-wrap: wrap; gap: 9px; }
.na-tp-chip { font-size: 13px; padding: 7px 14px; border-radius: 999px; border: 1px solid; }
.na-peak { color: __GOLD__; border-color: rgba(255,209,102,.45); background: rgba(255,209,102,.08); }
.na-valley { color: __RED__; border-color: rgba(239,71,111,.45); background: rgba(239,71,111,.08); }
.na-step .n { width: 34px; height: 34px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-weight: 700; color: #05060F; background: linear-gradient(135deg, __CYAN__, __VIOLET__); margin-bottom: 12px; }
.na-step .h { color: #fff; font-weight: 600; margin-bottom: 4px; }
.na-step .d { color: __MUTED__; font-size: 13px; line-height: 1.5; }
.na-table-wrap { overflow-x: auto; border: 1px solid __BORDER__; border-radius: 12px; background: rgba(20,25,53,.78); }
table.na-table { width: 100%; border-collapse: collapse; font-size: 13px; }
table.na-table th { text-align: left; color: __CYAN__; font-size: 11px; text-transform: uppercase; padding: 11px 14px; border-bottom: 1px solid __BORDER__; }
table.na-table td { padding: 10px 14px; color: __TEXT__; border-bottom: 1px solid rgba(44,51,99,.55); }
table.na-table tr:last-child td { border-bottom: none; }
[data-baseweb="tab-list"] { gap: 8px; border-bottom: none !important; flex-wrap: wrap; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none !important; }
button[role="tab"] { border-radius: 999px !important; padding: 9px 18px !important; border: 1px solid __BORDER__ !important; background: rgba(20,25,53,.6) !important; }
button[role="tab"] p { color: __MUTED__ !important; }
button[role="tab"][aria-selected="true"] { background: linear-gradient(135deg, rgba(76,201,240,.25), rgba(140,122,230,.25)) !important; border-color: __CYAN__ !important; }
button[role="tab"][aria-selected="true"] p { color: #fff !important; }
[data-testid="stForm"] { background: rgba(20,25,53,.6); border: 1px solid __BORDER__; border-radius: 14px; padding: 18px; }
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p, [data-testid="stMarkdownContainer"] p { color: __TEXT__; }
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea, [data-testid="stNumberInput"] input { background: #0D1130 !important; color: __TEXT__ !important; border: 1px solid __BORDER__ !important; border-radius: 10px !important; }
[data-testid="stFileUploaderDropzone"] { background: #0D1130; border: 1.5px dashed __BORDER__; border-radius: 12px; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0E1230, #080A1F); border-right: 1px solid __BORDER__; }
[data-testid="stExpander"] { background: rgba(20,25,53,.55); border: 1px solid __BORDER__ !important; border-radius: 12px; }
button[kind="primary"], button[kind="primaryFormSubmit"] { background: linear-gradient(135deg, __CYAN__, __VIOLET__) !important; border: none !important; color: #05060F !important; font-weight: 600 !important; border-radius: 10px !important; }
button[kind="primary"] p, button[kind="primaryFormSubmit"] p { color: #05060F !important; font-weight: 600; }
[data-testid="stDownloadButton"] button { border-radius: 10px; border: 1px solid __CYAN__; background: transparent; color: __CYAN__; }
[data-testid="stImage"] img { border-radius: 12px; border: 1px solid __BORDER__; }
@media (max-width: 700px) { .block-container { padding: 1rem 1rem 2rem; } .na-hero { padding: 24px 20px; } .na-hero h1 { font-size: 38px; } .na-stat-value { font-size: 21px; } }
"""


def inject_css():
    css = _CSS.replace("__STARS__", _starfield_css())
    for token, value in {
        "__TEXT__": TEXT, "__BORDER__": BORDER, "__GOLD__": GOLD,
        "__CYAN__": CYAN, "__VIOLET__": VIOLET, "__MUTED__": MUTED,
        "__RED__": RED,
    }.items():
        css = css.replace(token, value)
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def esc(value):
    return _html.escape(str(value))


def render_html(block):
    st.markdown(" ".join(line.strip() for line in block.strip().splitlines()), unsafe_allow_html=True)


def section(title, subtitle=""):
    sub = f'<div class="s">{esc(subtitle)}</div>' if subtitle else ""
    render_html(f'<div class="na-section"><div class="t">{esc(title)}</div>{sub}<div class="bar"></div></div>')


def stat_card(label, value, accent="cyan", sub=""):
    render_html(
        f'<div class="na-stat na-{accent}"><div class="na-stat-label">{esc(label)}</div>'
        f'<div class="na-stat-value">{esc(value)}</div><div class="na-stat-sub">{esc(sub)}</div></div>'
    )


def bar_panel(title, rows):
    body = "".join(
        f'<div class="na-row"><div class="na-row-top"><span>{esc(label)}</span><span>{esc(right)}</span></div>'
        f'<div class="na-track"><div class="na-fill{" best" if best else ""}" style="width:{max(2, min(100, pct)):.1f}%"></div></div></div>'
        for label, pct, right, best in rows
    )
    render_html(f'<div class="na-panel"><h4>{esc(title)}</h4>{body}</div>')


def html_table(frame, index=False):
    frame = frame.copy()
    for column in frame.columns:
        frame[column] = frame[column].map(lambda value: f"{value:.3f}" if isinstance(value, (float, np.floating)) else value)
    table = frame.to_html(index=index, border=0, classes="na-table", escape=True)
    render_html(f'<div class="na-table-wrap">{table}</div>')


def style_fig(fig):
    fig.patch.set_facecolor(CARD)
    for axis in fig.axes:
        axis.set_facecolor(CARD)
        axis.tick_params(colors=MUTED)
        for spine in axis.spines.values():
            spine.set_color(BORDER)
        axis.xaxis.label.set_color(MUTED)
        axis.yaxis.label.set_color(MUTED)
        axis.title.set_color("#FFFFFF")
        axis.grid(True, color=BORDER, alpha=0.45, linewidth=0.6)
        axis.set_axisbelow(True)
        for line in axis.lines:
            try:
                if mcolors.to_hex(line.get_color()) == "#000000":
                    line.set_color("#5B6396")
            except (ValueError, TypeError):
                pass
        legend = axis.get_legend()
        if legend:
            legend.get_frame().set_facecolor("#0D1130")
            legend.get_frame().set_edgecolor(BORDER)
            for text in legend.get_texts():
                text.set_color(TEXT)
    fig.tight_layout()
    return fig


def show_fig(fig):
    fig = style_fig(fig)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


inject_css()
render_html(
    """
    <div class="na-hero">
      <div class="na-eyebrow">Natural Language Processing</div>
      <h1>NarrativeArc</h1>
      <p>Trace the emotional movement of a story, match its shape against classic narrative archetypes,
      and inspect the evidence behind every turning point.</p>
      <div class="na-chips"><span class="na-chip">Transformer emotions</span>
      <span class="na-chip">Character arcs</span><span class="na-chip">Turning-point detection</span>
      <span class="na-chip">DTW archetype matching</span></div>
    </div>
    """
)

with st.sidebar:
    st.markdown("### 🌌 NarrativeArc")
    st.caption("Analysis settings")
    use_transformer = st.toggle("Context-aware transformer", value=True)
    window_size = st.number_input("Words per timeline segment", min_value=100, max_value=3000, value=500, step=100)
    top_n_chars = st.number_input("Characters to track", min_value=1, max_value=12, value=5)
    if not use_transformer:
        st.caption("Offline fallback scoring is approximate and intended for quick checks.")


def prepare_analysis(text):
    clean = preprocessing.clean_text(text)
    segment_words = int(window_size)
    chunks = preprocessing.chunk_by_words(
        clean, window_size=segment_words, stride=segment_words
    )
    return main.analyze_chunks(chunks, use_transformer=use_transformer, do_characters=True, top_n_chars=int(top_n_chars))


def get_story_text(upload, text):
    if upload is not None:
        return upload.getvalue().decode("utf-8", errors="replace")
    return text.strip()


def load_sample():
    try:
        with open(SAMPLE_PATH, "r", encoding="utf-8") as handle:
            return handle.read()
    except OSError:
        return ""


def show_analysis(analysis, title):
    n_segments = len(analysis["chunks"])
    first, second, third = st.columns([2, 1, 1])
    with first:
        stat_card("Best-fit arc", analysis["best_archetype"], "gold", f"DTW distance {float(analysis['archetype_distance']):.3f}")
    with second:
        stat_card("Timeline segments", n_segments, "cyan", "equal-length slices of the story")
    with third:
        stat_card("Turning points", len(analysis["turning_points"]), "violet", "candidate story beats")

    section("Emotional arc", "Valence over narrative time, with peaks and valleys marked")
    arc_col, rank_col = st.columns([3, 2])
    with arc_col:
        show_fig(visualize.plot_overall_arc(analysis["curve"], analysis["smoothed"], analysis["peaks"], analysis["valleys"], title=f"{title}: emotional arc"))
    with rank_col:
        ranking = [(name, float(distance)) for name, distance in analysis["archetype_ranking"]]
        distances = [distance for _, distance in ranking]
        lower, upper = min(distances), max(distances)
        span = (upper - lower) or 1.0
        rows = [(name, 100 - 70 * (distance - lower) / span, f"{distance:.3f}", index == 0) for index, (name, distance) in enumerate(ranking)]
        bar_panel("Archetype match (longer bar = closer shape)", rows)

    with st.expander("Multi-emotion breakdown"):
        show_fig(visualize.plot_emotion_breakdown(analysis["emotion_matrix"], analysis["emotions"], title=f"{title}: emotion scores"))

    if analysis["turning_points"]:
        section("Turning points", "Where the emotional trajectory shifts most sharply")
        chips = []
        for point in analysis["turning_points"]:
            kind = str(point.get("type", "point")).lower()
            position = point.get("position_pct")
            if position is None and "index" in point and n_segments:
                position = 100 * point["index"] / n_segments
            css_class = "na-valley" if "valley" in kind else "na-peak"
            icon = "▼" if "valley" in kind else "▲"
            where = f" · {float(position):.0f}% through" if position is not None else ""
            chips.append(f'<span class="na-tp-chip {css_class}">{icon} {esc(kind.title())}{where}</span>')
        render_html(f'<div class="na-tp">{"".join(chips)}</div>')
        with st.expander("Turning point details"):
            html_table(pd.DataFrame(analysis["turning_points"]))

    if analysis["character_arcs"]:
        section("Character mention-context arcs", "Scores use sentences that name each character; this is not coreference resolution or a measure of private internal state.")
        left, right = st.columns([2, 3])
        with left:
            coverage = analysis["character_coverage"]
            bar_panel("Segments with direct mentions", [(name, coverage[name] * 100, f"{coverage[name] * 100:.1f}%", False) for name in analysis["character_arcs"]])
        with right:
            show_fig(visualize.plot_character_arcs(analysis["character_arcs"]))
    else:
        section("Character arcs", "Character emotion is estimated from sentences that directly mention a detected name.")
        status = analysis.get("character_status", "no_characters_detected")
        if status == "no_characters_detected":
            st.info("No recurring character names were detected. Try a longer story with characters named multiple times.")
        elif status == "disabled":
            st.info("Character analysis was disabled for this run.")
        else:
            st.warning(f"Character analysis is unavailable: {status}")

    summary = {
        "segments": n_segments,
        "best_archetype": analysis["best_archetype"],
        "archetype_distance": round(float(analysis["archetype_distance"]), 4),
        "archetype_ranking": [(name, round(float(distance), 4)) for name, distance in analysis["archetype_ranking"]],
        "turning_points": analysis["turning_points"],
        "character_mention_coverage": analysis["character_coverage"],
    }
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", title).strip("_").lower() or "story"
    st.download_button("⬇ Download analysis summary", json.dumps(summary, indent=2), file_name=f"{slug}_narrative_arc.json", mime="application/json")


def how_it_works():
    section("How it works", "Three steps from raw text to emotional fingerprint")
    steps = [
        ("1", "Add a story", "Upload a .txt file or paste text. Longer stories give smoother arcs."),
        ("2", "We score the emotion", "A transformer scores joy, sadness, fear, anger and more."),
        ("3", "Read the shape", "Inspect the arc, turning points, character mention-context and closest archetype."),
    ]
    for column, (number, heading, description) in zip(st.columns(3), steps):
        with column:
            render_html(f'<div class="na-panel na-step"><div class="n">{number}</div><div class="h">{esc(heading)}</div><div class="d">{esc(description)}</div></div>')


analyze_tab, compare_tab, evaluate_tab = st.tabs(["Analyze a story", "Compare stories", "Evaluate emotion model"])

with analyze_tab:
    with st.form("single_story_form"):
        story_name = st.text_input("Story title", value="My story")
        uploaded_story = st.file_uploader("Upload a UTF-8 text file", type=["txt"], key="single_upload")
        story_text = st.text_area("Or paste story text", height=200, key="single_text")
        use_sample = st.checkbox("Use the bundled sample story instead", value=False)
        analyze_clicked = st.form_submit_button("✦ Analyze story", type="primary")
    if analyze_clicked:
        source = load_sample() if use_sample else get_story_text(uploaded_story, story_text)
        if not source:
            st.error("Upload or paste a story first." if not use_sample else f"Sample story not found at {SAMPLE_PATH}.")
        else:
            try:
                with st.spinner("Scoring the story and charting its emotional arc..."):
                    st.session_state["single_analysis"] = prepare_analysis(source)
                st.session_state["single_title"] = story_name.strip() or "Story"
            except Exception as error:
                st.error(f"Analysis failed: {error}")
    if "single_analysis" in st.session_state:
        show_analysis(st.session_state["single_analysis"], st.session_state["single_title"])
    else:
        how_it_works()

with compare_tab:
    with st.form("compare_story_form"):
        compare_col_a, compare_col_b = st.columns(2)
        with compare_col_a:
            title_a = st.text_input("First story title", value="Story A")
            upload_a = st.file_uploader("Upload first story", type=["txt"], key="compare_upload_a")
            text_a = st.text_area("Or paste first story", height=170, key="compare_text_a")
        with compare_col_b:
            title_b = st.text_input("Second story title", value="Story B")
            upload_b = st.file_uploader("Upload second story", type=["txt"], key="compare_upload_b")
            text_b = st.text_area("Or paste second story", height=170, key="compare_text_b")
        compare_clicked = st.form_submit_button("✦ Compare emotional arcs", type="primary")
    if compare_clicked:
        source_a, source_b = get_story_text(upload_a, text_a), get_story_text(upload_b, text_b)
        if not source_a or not source_b:
            st.error("Provide text for both stories to compare their arcs.")
        else:
            try:
                with st.spinner("Analyzing both stories and aligning their emotional arcs..."):
                    result_a, result_b = prepare_analysis(source_a), prepare_analysis(source_b)
                    distance, path = shape_matching.compare_stories(result_a["curve"], result_b["curve"])
                    st.session_state["comparison"] = (result_a, result_b, distance, path, title_a, title_b)
            except Exception as error:
                st.error(f"Comparison failed: {error}")
    if "comparison" in st.session_state:
        result_a, result_b, distance, path, saved_title_a, saved_title_b = st.session_state["comparison"]
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            stat_card("DTW distance", f"{distance:.4f}", "gold", "lower = closer curve shapes")
        with col_b:
            stat_card(saved_title_a, result_a["best_archetype"], "cyan", "best-fit arc")
        with col_c:
            stat_card(saved_title_b, result_b["best_archetype"], "violet", "best-fit arc")
        section("Emotional arc comparison", "Both curves normalized and resampled to the same length")
        x = np.linspace(0, 1, 50)
        curve_a = shape_matching.normalize(np.interp(x, np.linspace(0, 1, len(result_a["curve"])), result_a["curve"]))
        curve_b = shape_matching.normalize(np.interp(x, np.linspace(0, 1, len(result_b["curve"])), result_b["curve"]))
        fig, axis = plt.subplots(figsize=(10, 4.5))
        axis.fill_between(x, curve_a, curve_b, color=VIOLET, alpha=0.12)
        axis.plot(x, curve_a, color=CYAN, linewidth=2.6, label=saved_title_a)
        axis.plot(x, curve_b, color=GOLD, linewidth=2.6, label=saved_title_b)
        axis.axhline(0, color="#5B6396", linewidth=0.8, linestyle="--")
        axis.set(xlabel="Normalized narrative position", ylabel="Normalized valence", title="Emotional arc comparison")
        axis.legend()
        show_fig(fig)
        st.caption(f"DTW aligns {len(path)} position pairs. It compares emotional-curve shape, not plot or semantic similarity.")

with evaluate_tab:
    section("Evaluate the emotion model", "Upload a labeled CSV with `text` and `labels` columns; separate labels with `|`.")
    st.caption("GoEmotions labels are collapsed into seven broad classes. This lossy mapping and Reddit-to-story domain shift limit interpretation.")
    evaluation_file = st.file_uploader("Labeled CSV", type=["csv"], key="evaluation_upload")
    threshold = st.slider("Per-label prediction threshold", min_value=0.1, max_value=0.9, value=0.3, step=0.05)
    if st.button("✦ Evaluate labeled examples", type="primary", disabled=evaluation_file is None):
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as temp_file:
                temp_file.write(evaluation_file.getvalue())
                temp_path = temp_file.name
            with st.spinner("Scoring labeled examples..."):
                st.session_state["evaluation_result"] = evaluation.evaluate_labeled_csv(temp_path, use_transformer=use_transformer, threshold=threshold)
        except Exception as error:
            st.error(f"Evaluation failed: {error}")
        finally:
            if temp_path:
                os.unlink(temp_path)
    if "evaluation_result" in st.session_state:
        result = st.session_state["evaluation_result"]
        metric_a, metric_b, metric_c = st.columns(3)
        with metric_a:
            stat_card("Labeled examples", result["examples"], "cyan")
        with metric_b:
            stat_card("Micro F1", f"{result['micro']['f1']:.3f}", "gold")
        with metric_c:
            stat_card("Macro F1", f"{result['macro_f1_present_labels']:.3f}", "violet")
        st.caption(f"Exact-match accuracy: {result['exact_match_accuracy']:.3f} · Skipped rows: {result['skipped_rows']}")
        section("Per-label metrics")
        html_table(pd.DataFrame(result["per_class"]).T, index=True)
        section("Per-label confusion counts")
        html_table(pd.DataFrame(result["confusion"]).T, index=True)