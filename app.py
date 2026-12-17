"""Moodline: a small, local-first Streamlit interface for emotion signals in text."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import joblib
import streamlit as st

from preprocessing import clean_text


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "emotion_model.joblib"
METRICS_PATH = BASE_DIR / "artifacts" / "metrics.json"
MAX_TEXT_LENGTH = 1000
SAMPLES = (
    "I got the opportunity I worked so hard for. I feel proud, excited, and grateful.",
    "I keep replaying that conversation in my head, and now I feel anxious about it.",
    "That was such a thoughtful thing to do. I really appreciate you being there.",
)

st.set_page_config(
    page_title="Moodline · Text Emotion Studio",
    page_icon="〰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
      :root {
        --ink: #1e2925;
        --muted: #727c76;
        --paper: #f4f5ef;
        --line: #dce2d9;
        --leaf: #c9f17a;
        --forest: #183c31;
      }
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      .stApp { background: var(--paper); color: var(--ink); }
      [data-testid="stHeader"] { background: transparent; }
      .block-container { max-width: 1180px; padding-top: 1.5rem; padding-bottom: 3rem; }
      [data-testid="stSidebar"] { background: #e9ede5; border-right: 1px solid var(--line); }
      [data-testid="stSidebar"] .block-container { padding-top: 1.7rem; }
      .masthead {
        display: flex; align-items: center; gap: 12px; padding: 0 0 18px;
        border-bottom: 1px solid var(--line); color: var(--forest);
        font: 500 11px 'DM Mono', monospace; letter-spacing: .12em;
      }
      .brand-mark {
        display: grid; place-items: center; width: 34px; height: 34px;
        border-radius: 50%; background: var(--forest); color: var(--leaf);
        font: 700 20px 'Manrope', sans-serif; letter-spacing: 0;
      }
      .masthead-meta { margin-left: auto; color: var(--muted); font-size: 10px; }
      .hero { padding: 34px 0 18px; max-width: 780px; }
      .eyebrow, .section-kicker {
        color: #63816d; font: 500 10px 'DM Mono', monospace;
        letter-spacing: .13em; text-transform: uppercase;
      }
      .hero h1 {
        margin: 12px 0 12px; color: var(--ink); font: 700 clamp(40px, 5.6vw, 62px)/1.02 'Manrope', sans-serif;
        letter-spacing: -.065em;
      }
      .hero h1 em { color: #4e775d; font-family: Georgia, serif; font-weight: 500; }
      .hero-copy { max-width: 620px; color: #69746e; font-size: 16px; line-height: 1.65; }
      div[data-testid="stTextArea"] textarea {
        min-height: 125px; border: 1px solid var(--line); border-radius: 10px;
        background: #fff; color: var(--ink); font-size: 16px; line-height: 1.55;
      }
      div[data-testid="stTextArea"] textarea:focus { border-color: #719477; box-shadow: 0 0 0 1px #719477; }
      div.stButton > button[kind="primary"] {
        min-height: 46px; border: 0; border-radius: 7px; background: var(--forest);
        color: white; font-weight: 600;
      }
      div.stButton > button[kind="primary"]:hover { background: #285543; border: 0; color: white; }
      div.stButton > button[kind="secondary"] {
        border-color: var(--line); background: #fbfcf8; color: #40584a; font-size: 12px;
      }
      div[data-testid="stMetric"] { padding: 14px 16px; border: 1px solid var(--line); border-radius: 9px; background: #fbfcf8; }
      div[data-testid="stMetricLabel"] { color: var(--muted); }
      div[data-testid="stMetricValue"] { color: var(--forest); font-family: 'Manrope', sans-serif; }
      .signal-chip {
        display: inline-block; margin: 4px 6px 4px 0; padding: 8px 12px;
        border: 1px solid #bad69f; border-radius: 999px; background: #edf7df;
        color: #31543d; font-size: 13px; font-weight: 600;
      }
      .result-card { padding: 20px; border: 1px solid var(--line); border-radius: 10px; background: #fbfcf8; }
      .subtle { color: var(--muted); font-size: 12px; line-height: 1.55; }
      .rule { height: 1px; margin: 26px 0; background: var(--line); }
      .footer-note { padding-top: 18px; border-top: 1px solid var(--line); color: var(--muted); font-size: 11px; }
      @media (max-width: 700px) {
        .block-container { padding-top: .8rem; }
        .hero { padding-top: 34px; }
        .masthead-meta { display: none; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the text model…")
def load_model() -> dict:
    """Load the bundled model once per Streamlit process."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"The model artifact was not found at {MODEL_PATH}.")
    model = joblib.load(MODEL_PATH)
    required_keys = {"vectorizer", "classifier", "labels"}
    if not required_keys.issubset(model):
        raise ValueError("The saved model is missing required components.")
    return model


def read_metrics() -> dict:
    """Read the evaluation summary bundled with the model."""
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def rank_emotions(model: dict, text: str) -> list[tuple[str, float]]:
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Add a few words with letters or numbers so the model has text to read.")
    features = model["vectorizer"].transform([cleaned])
    scores = model["classifier"].predict_proba(features)[0]
    return sorted(
        ((str(label), float(score)) for label, score in zip(model["labels"], scores)),
        key=lambda item: item[1],
        reverse=True,
    )


def make_csv(scores: list[tuple[str, float]], threshold: float) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(("emotion", "model_score", "above_display_threshold"))
    for label, score in scores:
        writer.writerow((label, f"{score:.6f}", score >= threshold))
    return output.getvalue().encode("utf-8-sig")


st.markdown(
    """
    <div class="masthead">
      <div class="brand-mark">m</div>
      <div>MOODLINE&nbsp; / &nbsp;TEXT EMOTION STUDIO</div>
      <div class="masthead-meta">A SMALL STUDY OF LANGUAGE &amp; FEELING</div>
    </div>
    <div class="hero">
      <div class="eyebrow">NATURAL LANGUAGE PROCESSING&nbsp; · &nbsp;MULTI-LABEL</div>
      <h1>Notice the feeling<br>inside the <em>sentence.</em></h1>
      <div class="hero-copy">Explore the emotional signals a short piece of English text may carry. One sentence can express more than one feeling.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

model_error = None
try:
    model = load_model()
except Exception as error:  # Show a useful in-app message for a missing or unreadable artifact.
    model = None
    model_error = error

metrics = read_metrics()

with st.sidebar:
    st.markdown('<div class="section-kicker">Reading the signals</div>', unsafe_allow_html=True)
    threshold = st.slider(
        "Display labels at or above this score",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        format="%.2f",
        help="This changes which labels are highlighted. The model scores are not calibrated probabilities.",
    )
    st.caption("A lower cutoff shows more candidate labels. A higher cutoff shows fewer.")
    st.markdown("---")
    st.markdown('<div class="section-kicker">About this model</div>', unsafe_allow_html=True)
    st.markdown("**TF–IDF + Logistic Regression**")
    st.caption("A lightweight, multilabel classifier trained on the simplified GoEmotions dataset.")
    final_metrics = metrics.get("final_model", {})
    micro_f1 = f"{final_metrics['micro_f1']:.3f}" if final_metrics else "—"
    macro_f1 = f"{final_metrics['macro_f1']:.3f}" if final_metrics else "—"
    st.markdown(
        f'<div class="result-card"><strong>Held-out test scores</strong><br><span class="subtle">Micro-F1&nbsp; {micro_f1} &nbsp; · &nbsp; Macro-F1&nbsp; {macro_f1}</span></div>',
        unsafe_allow_html=True,
    )
    st.caption("Held-out test split · threshold 0.50. F1 is an evaluation measure, not accuracy.")
    st.markdown("---")
    st.markdown("**28 labels** · 27 emotions and neutral")
    st.caption("The dataset contains English Reddit comments with subjective human annotations. The model can miss context, sarcasm, slang, and cultural nuance. Don't use it to judge a person's wellbeing or make high-impact decisions.")


samples = st.columns(3)
for index, sample in enumerate(SAMPLES):
    with samples[index]:
        if st.button(f"Use sample {index + 1}", key=f"sample_{index}", use_container_width=True):
            st.session_state["emotion_text"] = sample
            st.session_state.pop("emotion_analysis", None)
            st.rerun()

text = st.text_area(
    "YOUR TEXT",
    key="emotion_text",
    height=130,
    max_chars=MAX_TEXT_LENGTH,
    placeholder="Write a short sentence or comment…",
    label_visibility="collapsed",
)
st.caption(f"{len(text)} / {MAX_TEXT_LENGTH} characters")

if model_error:
    st.error(f"The model could not be loaded: {model_error}")
elif st.button("Explore emotion signals  →", type="primary", use_container_width=True):
    if not text.strip():
        st.warning("Write a sentence first, or choose one of the sample texts above.")
        st.session_state.pop("emotion_analysis", None)
    else:
        try:
            st.session_state["emotion_analysis"] = {
                "text": text,
                "scores": rank_emotions(model, text),
            }
        except ValueError as error:
            st.warning(str(error))
            st.session_state.pop("emotion_analysis", None)
        except Exception as error:
            st.error(f"The model could not analyze this text: {error}")
            st.session_state.pop("emotion_analysis", None)

analysis = st.session_state.get("emotion_analysis")
if analysis and analysis["text"] == text:
    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">Your reading</div>', unsafe_allow_html=True)
    st.subheader("Emotion signals")
    st.caption(f"Labels highlighted at a display threshold of {threshold:.0%}. The score is a model signal, not a certainty about the writer.")

    selected = [(label, score) for label, score in analysis["scores"] if score >= threshold]
    if selected:
        chips = "".join(
            f'<span class="signal-chip">{label.title()}&nbsp; · &nbsp;{score:.0%}</span>'
            for label, score in selected
        )
        st.markdown(chips, unsafe_allow_html=True)
    else:
        st.info("No label crossed this cutoff. The closest model matches are shown below.")

    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.markdown("#### Closest matches")
        st.caption("Ranked model scores · inspect the language and context yourself.")
        for label, score in analysis["scores"][:8]:
            name_col, bar_col, score_col = st.columns([1.2, 3.2, 0.55], vertical_alignment="center")
            name_col.write(label.title())
            bar_col.progress(min(max(score, 0.0), 1.0))
            score_col.caption(f"{score:.0%}")
    with right:
        st.markdown("#### Reading tip")
        st.markdown(
            '<div class="result-card"><div class="subtle">This model learned word patterns from English Reddit comments. A phrase can be playful, sarcastic, or shaped by context the model never sees. Treat the ranked labels as starting points for interpretation.</div></div>',
            unsafe_allow_html=True,
        )
        st.download_button(
            "Download all 28 scores as CSV",
            data=make_csv(analysis["scores"], threshold),
            file_name="moodline_emotion_scores.csv",
            mime="text/csv",
            use_container_width=True,
        )
elif analysis and analysis["text"] != text:
    st.caption("Your text changed. Explore the signals again to update the results.")

st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
col_a, col_b, col_c = st.columns(3)
col_a.metric("Emotion labels", "28", "27 emotions + neutral")
col_b.metric("Training examples", f"{metrics.get('train_examples', 43410):,}", "GoEmotions simplified")
col_c.metric("Evaluation split", f"{metrics.get('test_examples', 5427):,}", "Held-out examples")

with st.expander("How the project works"):
    st.markdown(
        """
        1. Text is lowercased, URLs and punctuation are removed, and repeated spaces are normalized.
        2. A TF–IDF vectorizer represents word unigrams and bigrams.
        3. One-vs-Rest Logistic Regression estimates a score for each of the 28 labels.
        4. The sidebar cutoff controls which labels are highlighted; it does not retrain the model.

        The saved model is the lightweight TF–IDF classifier. DistilBERT and score-blending comparisons are retained as research notebooks and are not used by this app.
        """
    )

st.markdown(
    '<div class="footer-note">MOODLINE · A personal NLP project &nbsp; / &nbsp; Dataset: Google Research GoEmotions &nbsp; / &nbsp; Scores are estimates, not a reading of anyone\'s true feelings.</div>',
    unsafe_allow_html=True,
)
