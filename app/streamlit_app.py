"""Streamlit demo: paste a context, question and answer, see the hallucinated
spans highlighted.

    streamlit run app/streamlit_app.py

The lexical baseline's verdict is shown beside the model's on purpose. It is
the same honesty the results tables require -- if a five-line string match
flags the same words, the demo should show that rather than imply the model
did something only a model could do.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app._loader import Bundle, analyze, default_checkpoint, find_checkpoints, load_bundle  # noqa: E402

st.set_page_config(page_title="Bangla RAG Hallucination Detector", page_icon="🔍", layout="wide")

# Compact spacing and type, so input and results fit one 1080p screen.
st.markdown(
    """<style>
    [data-testid="stHeader"] {background: transparent; height: 2.5rem}
    [data-testid="stAppDeployButton"] {display: none}
    [data-testid="stMainBlockContainer"] {padding: 1rem 2.5rem 1rem}
    [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {gap: 0.6rem}
    [data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"] {margin-bottom: 0 !important}
    [data-testid="stCaptionContainer"] p {margin-bottom: 0}
    [data-testid="stSidebarHeader"] {height: 2.5rem; padding-top: 0.5rem; margin-bottom: 0}
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: 0.6rem}
    [data-testid="stSidebar"] hr {margin: 0.4rem 0}
    h1 {font-size: 1.75rem !important; padding: 0 !important}
    h2 {font-size: 1.15rem !important; padding: 0 !important}
    h3 {font-size: 1.15rem !important; padding: 0 !important}
    [data-testid="stMetricValue"] {font-size: 1.5rem; line-height: 1.3}
    [data-testid="stMetricLabel"] p {font-size: 0.8rem}
    [data-testid="stTextArea"] textarea {font-size: 0.95rem; padding: 0.5rem 0.75rem}
    </style>""",
    unsafe_allow_html=True,
)

EXAMPLE = {
    "question": "বাংলাদেশের রাজধানী কোথায়?",
    "context": "বাংলাদেশের রাজধানী ঢাকা। এটি দেশের বৃহত্তম শহর এবং প্রধান বাণিজ্যিক কেন্দ্র।",
    "answer": "বাংলাদেশের রাজধানী চট্টগ্রাম।",
}


# Readable names for the sidebar; a run not listed here shows its folder name.
MODEL_LABELS = {
    "banglabert-full": "BanglaBERT, full fine-tuning (first run)",
    "banglabert-lora": "BanglaBERT, LoRA (first run)",
    "mmBERT-base-lora": "mmBERT, LoRA (multilingual)",
    "ModernBERT-base-full-ragtruth": "ModernBERT (English only, RAGTruth)",
}
for _seed in (42, 43, 44):
    MODEL_LABELS[f"banglabert-full-e10-s{_seed}"] = f"BanglaBERT, full fine-tuning (seed {_seed})"
    MODEL_LABELS[f"banglabert-lora-e10-s{_seed}"] = f"BanglaBERT, LoRA (seed {_seed})"


def model_label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


@st.cache_resource(show_spinner="Loading model…")
def _load(ckpt: str | None) -> Bundle:
    return load_bundle(ckpt)


def highlight(words: list[str], probs: list[float], labels: list[int]) -> str:
    parts = []
    for w, p, lab in zip(words, probs, labels):
        safe = (
            str(w).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        )
        if lab:
            alpha = 0.25 + 0.55 * min(max(p, 0.0), 1.0)
            parts.append(
                f'<span style="background:rgba(220,38,38,{alpha:.2f});'
                f'border-bottom:2px solid #dc2626;padding:1px 3px;border-radius:3px" '
                f'title="p={p:.3f}">{safe}</span>'
            )
        else:
            parts.append(f'<span title="p={p:.3f}">{safe}</span>')
    return " ".join(parts)


def show_result(b: Bundle, res: dict) -> None:
    """One model's verdict, highlighted answer and per-word table."""
    c1, c2, c3 = st.columns(3)
    c1.metric("Verdict", "Hallucinated" if res["hallucinated"] else "Grounded")
    c2.metric("Max token probability", f"{res['score']:.3f}")
    c3.metric("Latency", f"{res['latency_ms']:.0f} ms")
    st.markdown(
        f"<div style='font-size:1.2rem;line-height:1.8'>"
        f"{highlight(res['words'], res['word_probs'], res['word_labels'])}</div>",
        unsafe_allow_html=True,
    )
    if res["spans"]:
        st.caption("Flagged spans: " + " · ".join(f"“{s['text']}”" for s in res["spans"]))
    else:
        st.caption("No span exceeded the threshold.")
    f1 = ((b.metrics or {}).get("test") or {}).get("word_level", {}).get("f1")
    if f1 is not None:
        # The English model is scored on a different test set, so name it.
        data = "English RAGTruth" if "ragtruth" in b.name else "Bangla"
        st.caption(f"Word F1 on the {data} test set: {f1:.3f}")
    with st.expander("Per-word probabilities"):
        st.dataframe(
            {
                "word": res["words"],
                "p(hallucinated)": [round(p, 4) for p in res["word_probs"]],
                "flagged": res["word_labels"],
            },
            width="stretch",
        )


st.title("🔍 Bangla RAG Hallucination Detector")
st.caption(
    "Token-level detection with a small encoder. Runs locally — no API calls, no cloud inference."
)

# ---- sidebar ---------------------------------------------------------------
ckpts = find_checkpoints()
with st.sidebar:
    st.header("Model")
    choice = None
    other_choice = None
    if ckpts:
        main = default_checkpoint()
        others = [p for p in ckpts if p != main]
        st.success(f"**Main model**  \n{model_label(main.name)}")
        choice = str(main)
        if others and st.toggle("Compare another model", value=False):
            picked = st.selectbox("Other models", others, format_func=lambda p: model_label(p.name))
            other_choice = str(picked)
    else:
        st.warning("No checkpoint in outputs/checkpoints. Using the untrained backbone.")
    threshold = st.slider("Span threshold", 0.05, 0.95, 0.5, 0.05)
    show_baseline = st.checkbox("Compare with lexical baseline", value=True)

bundle = _load(choice)
other = _load(other_choice) if other_choice else None

with st.sidebar:
    st.divider()
    st.markdown(
        f"**Run:** `{bundle.name}`  \n"
        f"**Backbone:** `{bundle.backbone}`  \n"
        f"**Tuning:** {'LoRA' if bundle.is_lora else 'full'}  \n"
        f"**max_length:** {bundle.max_length}"
    )
    test = (bundle.metrics.get("test") or {}) if bundle.metrics else {}
    if test:
        w, s = test.get("word_level", {}), test.get("span_level", {})
        st.markdown(
            f"**Test word F1:** {w.get('f1', float('nan')):.3f}  \n"
            f"**Test span exact:** {s.get('exact', float('nan')):.3f}"
        )

if bundle.name == "UNTRAINED":
    st.error(
        "No trained checkpoint was found, so this is a randomly initialised "
        "classification head. **Predictions below are meaningless.** Train one with "
        "`python -m src.train --save-model`."
    )

# ---- input -----------------------------------------------------------------
left, right = st.columns(2)
with left:
    question = st.text_area("Question", EXAMPLE["question"], height=68)
    answer = st.text_area("LLM answer (checked for hallucination)", EXAMPLE["answer"], height=80)
with right:
    context = st.text_area("Retrieved context (the ground truth)", EXAMPLE["context"], height=190)

if st.button("Detect hallucinations", type="primary", width="stretch"):
    if not answer.strip():
        st.warning("Enter an answer to check.")
        st.stop()

    res = analyze(bundle, question, context, answer, threshold=threshold, with_baseline=show_baseline)

    verdict = res["hallucinated"]
    if other is None:
        st.subheader("Model")
        show_result(bundle, res)
    else:
        if "ragtruth" in other.name:
            st.warning("The comparison model was trained on English only. Its result on Bangla text is not meaningful.")
        other_res = analyze(other, question, context, answer, threshold=threshold, with_baseline=False)
        col_main, col_other = st.columns(2, gap="large", border=True)
        with col_main:
            st.subheader("Main model")
            st.markdown(f"**{model_label(bundle.name)}**")
            show_result(bundle, res)
        with col_other:
            st.subheader("Comparison model")
            st.markdown(f"**{model_label(other.name)}**")
            show_result(other, other_res)

    if show_baseline and "baseline" in res:
        b = res["baseline"]
        st.subheader(f"Lexical baseline ({b['name']})")
        st.markdown(
            f"<div style='font-size:1rem;line-height:1.7;opacity:.85'>"
            f"{highlight(res['words'], [float(x) for x in b['word_labels']], b['word_labels'])}</div>",
            unsafe_allow_html=True,
        )
        agree = b["hallucinated"] == verdict
        st.caption(
            ("Baseline agrees with the main model at example level."
             if agree else
             "Baseline **disagrees** with the main model at example level.")
            + f" Baseline flagged {sum(b['word_labels'])} of {len(res['words'])} words."
        )
