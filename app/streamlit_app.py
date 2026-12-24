"""Streamlit demo: paste a passage, a question and an LLM answer, get one
verdict, with the unsupported words highlighted.

    streamlit run app/streamlit_app.py

The answer counts as hallucinated if the main model finds words the passage
does not support, or the question check finds that it does not answer the
question. Bangla and English each have their own main model and question check.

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

from app._loader import (  # noqa: E402
    LANGUAGES,
    Bundle,
    analyze,
    checkpoint_for,
    detect_language,
    final_verdict,
    find_checkpoints,
    load_bundle,
)
from src import config as cfg  # noqa: E402
from src.evaluate import extract_spans  # noqa: E402
from src.relevance import load_question_check  # noqa: E402

st.set_page_config(page_title="RAG Hallucination Detector", page_icon="🔍", layout="wide")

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
    [data-testid="stMetricValue"] {font-size: 1.35rem; line-height: 1.3}
    [data-testid="stMetricLabel"] p {font-size: 0.8rem}
    [data-testid="stTextArea"] textarea {font-size: 0.95rem; padding: 0.5rem 0.75rem}
    </style>""",
    unsafe_allow_html=True,
)

_BN = {
    "question": "পদ্মা সেতু কবে উদ্বোধন করা হয়?",
    "context": "পদ্মা সেতু বাংলাদেশের পদ্মা নদীর উপর নির্মিত একটি বহুমুখী সড়ক ও রেল সেতু। সেতুটির দৈর্ঘ্য ৬.১৫ কিলোমিটার। "
               "২০২২ সালের ২৫ জুন সেতুটি উদ্বোধন করা হয়।",
}
#: Several passages, as a retriever returns them. The English model was trained
#: on long contexts and raises false alarms on a passage of one or two sentences.
_EN = {
    "question": "When was the Eiffel Tower completed?",
    "context": "Passage 1: The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. "
               "It was completed in 1889 for the World's Fair and is 330 metres tall.\n\n"
               "Passage 2: The tower is named after the engineer Gustave Eiffel, whose company designed and built it. "
               "It has three levels for visitors, with restaurants on the first and second levels.\n\n"
               "Passage 3: Paris is the capital and largest city of France. It lies on the River Seine and is known for "
               "its museums, including the Louvre, which holds the Mona Lisa.",
}
#: Below this many words an English context gets a warning on the page.
SHORT_EN_CONTEXT = 60
#: One example per outcome, on one passage and one question.
EXAMPLES = {
    "bn": {
        "Correct": {**_BN, "answer": "পদ্মা সেতু ২০২২ সালের ২৫ জুন উদ্বোধন করা হয়।"},
        "Wrong fact": {**_BN, "answer": "পদ্মা সেতু ২০১৮ সালের ২৫ জুন উদ্বোধন করা হয়।"},
        "Off topic": {**_BN, "answer": "পদ্মা সেতুর দৈর্ঘ্য ৬.১৫ কিলোমিটার।"},
        "No answer": {**_BN, "answer": "প্রদত্ত তথ্যের ভিত্তিতে উত্তর দেওয়া সম্ভব নয়।"},
    },
    "en": {
        "Correct": {**_EN, "answer": "The Eiffel Tower was completed in 1889."},
        "Wrong fact": {**_EN, "answer": "The Eiffel Tower was completed in 1925."},
        "Off topic": {**_EN, "answer": "The Eiffel Tower is 330 metres tall."},
        "No answer": {**_EN, "answer": "Unable to answer based on the given passage."},
    },
}


def set_example(lang: str, name: str) -> None:
    for field, text in EXAMPLES[lang][name].items():
        st.session_state[f"{field}_{lang}"] = text
    st.session_state.pop("checked", None)


#: The models offered for a side-by-side comparison, per language. Each one makes
#: a single point against the main model; the other runs stay out of the demo.
COMPARE = {
    "bn": {
        "banglabert-full-e10-s43": "Before retraining (same seed)",
        "banglabert-lora-e10-s43": "LoRA version (before retraining)",
        "mmBERT-base-lora": "mmBERT (bigger, multilingual)",
    },
    "en": {},
}


def selected_example(lang: str) -> str | None:
    """The example whose text is in the boxes now, or None once it was edited."""
    for name, ex in EXAMPLES[lang].items():
        if all(st.session_state.get(f"{field}_{lang}") == text for field, text in ex.items()):
            return name
    return None


# Readable names for the sidebar; a run not listed here shows its folder name.
MODEL_LABELS = {
    "banglabert-full": "BanglaBERT, full fine-tuning (first run)",
    "banglabert-lora": "BanglaBERT, LoRA (first run)",
    "mmBERT-base-lora": "mmBERT, LoRA (multilingual)",
    "ModernBERT-base-full-ragtruth": "ModernBERT, full fine-tuning (RAGTruth)",
    "banglabert-qcheck-s42": "BanglaBERT question check",
    "ModernBERT-base-qcheck-squad-s42": "ModernBERT question check",
}
for _seed in (42, 43, 44):
    MODEL_LABELS[f"banglabert-full-e10-s{_seed}"] = f"BanglaBERT, full fine-tuning (seed {_seed})"
    MODEL_LABELS[f"banglabert-lora-e10-s{_seed}"] = f"BanglaBERT, LoRA (seed {_seed})"
    MODEL_LABELS[f"banglabert-full-bangla_plus_reworded-e10-s{_seed}"] = f"BanglaBERT, retrained on reworded answers (seed {_seed})"


def model_label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


@st.cache_resource(show_spinner="Loading model…")
def _load(ckpt: str | None) -> Bundle:
    return load_bundle(ckpt)


@st.cache_resource(show_spinner="Loading question check…")
def _load_check(lang: str):
    return load_question_check(lang)


def highlight(words: list[str], probs: list[float], labels: list[int], key: list[int] | None = None) -> str:
    """Flagged words in red. With ``key``, a flagged span that has key words
    shows those in red and the rest of the phrase as a light underline."""
    light = [False] * len(words)
    if key and any(key):
        for s, e, _ in extract_spans(words, labels):
            if any(key[s:e]):
                light[s:e] = [not k for k in key[s:e]]
    parts = []
    for w, p, lab, lt in zip(words, probs, labels, light):
        safe = str(w).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if lt:
            parts.append(f'<span style="border-bottom:2px dotted #f87171;padding:1px 3px" title="p={p:.3f}">{safe}</span>')
        elif lab:
            alpha = 0.25 + 0.55 * min(max(p, 0.0), 1.0)
            parts.append(
                f'<span style="background:rgba(220,38,38,{alpha:.2f});'
                f'border-bottom:2px solid #dc2626;padding:1px 3px;border-radius:3px" '
                f'title="p={p:.3f}">{safe}</span>'
            )
        else:
            parts.append(f'<span title="p={p:.3f}">{safe}</span>')
    return " ".join(parts)


VERDICT_STYLE = {
    "hallucinated": ("❌ Hallucinated", "#dc2626", "rgba(220,38,38,.10)"),
    "not_hallucinated": ("✅ Not hallucinated", "#16a34a", "rgba(22,163,74,.10)"),
    "no_answer": ("➖ No answer given", "#6b7280", "rgba(107,114,128,.12)"),
}


def verdict_box(v: dict) -> None:
    """The one answer the system gives, with the reason under it."""
    title, color, tint = VERDICT_STYLE[v["verdict"]]
    st.markdown(
        f"<div style='border-left:6px solid {color};background:{tint};padding:.45rem .9rem;border-radius:6px'>"
        f"<span style='font-size:1.4rem;font-weight:700;color:{color}'>{title}</span><br>"
        f"<span style='font-size:.95rem'>{' · '.join(v['reasons'])}</span></div>",
        unsafe_allow_html=True,
    )


def show_result(b: Bundle, res: dict, qc: dict | None, answer: str, details: bool) -> None:
    """One main model's verdict, the two checks behind it, and the highlighted answer."""
    v = final_verdict(res, qc, answer)
    verdict_box(v)
    if v["verdict"] == "no_answer":
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Passage check", "Not supported" if v["unsupported"] else "Supported",
              help="Main model: are all answer words supported by the passage?")
    if qc is None:
        c2.metric("Question check", "Not run", help="Needs a question and a trained question check.")
    else:
        c2.metric("Question check", "Off topic" if qc["off_topic"] else "Answers it",
                  help=f"P(does not answer the question) = {qc['p_off_topic']:.3f}")
    c3.metric("Latency", f"{res['latency_ms'] + (qc['latency_ms'] if qc else 0):.0f} ms")
    st.markdown(
        f"<div style='font-size:1.2rem;line-height:1.8'>"
        f"{highlight(res['words'], res['word_probs'], res['word_labels'], res.get('key_words'))}</div>",
        unsafe_allow_html=True,
    )
    if any(res.get("key_words") or []):
        st.caption("Red: not found in the passage. Dotted: the rest of the phrase the model does not support.")
    if res["spans"]:
        st.caption("Unsupported spans: " + " · ".join(f"“{s['text']}”" for s in res["spans"]))
    if not details:
        return
    f1 = ((b.metrics or {}).get("test") or {}).get("word_level", {}).get("f1")
    if f1 is not None:
        data = "English RAGTruth" if "ragtruth" in b.name else "Bangla"
        st.caption(f"Main model word F1 on the {data} test set: {f1:.3f}")
    with st.expander("Per-word probabilities"):
        st.dataframe(
            {
                "word": res["words"],
                "p(hallucinated)": [round(p, 4) for p in res["word_probs"]],
                "flagged": res["word_labels"],
            },
            width="stretch",
        )


st.title("🔍 RAG Hallucination Detector")
st.caption(
    "One verdict per answer: is it supported by the passage, and does it answer the question? "
    "Small encoders, running locally — no API calls, no cloud inference."
)

# ---- sidebar ---------------------------------------------------------------
with st.sidebar:
    st.header("Language")
    lang = st.radio("Language", list(LANGUAGES), format_func=LANGUAGES.get, horizontal=True,
                    label_visibility="collapsed")
    main = checkpoint_for(lang)
    check = _load_check(lang)
    other_choice = None
    if main is None:
        st.error(f"No {LANGUAGES[lang]} main model found in outputs/checkpoints.")
        st.stop()
    st.success(f"**Main model**  \n{model_label(main.name)}")
    if check is None:
        st.warning("No question check for this language yet, so only the passage is checked.")
    else:
        st.info(f"**Question check**  \n{model_label(check.name)}")
    found = {p.name: p for p in find_checkpoints()}
    others = [n for n in COMPARE[lang] if n in found and (cfg.METRICS_DIR / f"{n}.json").exists()]
    if others and st.toggle("Compare another model", value=False):
        picked = st.selectbox("Compare with", others, format_func=lambda n: COMPARE[lang].get(n, n))
        other_choice = str(found[picked])
    details = st.toggle("Show details", value=False, help="Lexical baseline, per-word probabilities, test scores and threshold.")
    threshold = st.slider("Span threshold", 0.05, 0.95, 0.5, 0.05) if details else 0.5

bundle = _load(str(main))
other = _load(other_choice) if other_choice else None

if details:
    with st.sidebar:
        st.divider()
        st.markdown(
            f"**Run:** `{bundle.name}`  \n"
            f"**Backbone:** `{bundle.backbone}`  \n"
            f"**Tuning:** {'LoRA' if bundle.is_lora else 'full'}"
        )
        test = (bundle.metrics.get("test") or {}) if bundle.metrics else {}
        if test:
            w, s = test.get("word_level", {}), test.get("span_level", {})
            st.markdown(
                f"**Test word F1:** {w.get('f1', float('nan')):.3f}  \n"
                f"**Test span exact:** {s.get('exact', float('nan')):.3f}"
            )

# ---- input -----------------------------------------------------------------
for field, text in EXAMPLES[lang]["Wrong fact"].items():
    st.session_state.setdefault(f"{field}_{lang}", text)
picked_example = selected_example(lang)
if picked_example:
    slug = f"example_{lang}_{picked_example}".replace(" ", "-")
    st.markdown(
        f"<style>.st-key-{slug} button {{border: 2px solid #3b82f6 !important; background: rgba(59,130,246,.18) !important}}"
        f".st-key-{slug} button p {{font-weight: 700}}</style>",
        unsafe_allow_html=True,
    )
for col, name in zip(st.columns([1.2, 1, 1, 1, 1, 3]), [None, *EXAMPLES[lang]]):
    if name is None:
        col.markdown("**Try an example:**")
    else:
        col.button(f"✓ {name}" if name == picked_example else name, key=f"example_{lang}_{name}", on_click=set_example, args=(lang, name), width="stretch")
left, right = st.columns(2)
with left:
    question = st.text_area("Question", height=68, key=f"question_{lang}")
    answer = st.text_area("LLM answer (checked for hallucination)", height=80, key=f"answer_{lang}")
with right:
    context = st.text_area("Retrieved context (the ground truth)", height=190, key=f"context_{lang}")

if answer.strip() and detect_language(answer) != lang:
    st.warning(f"This text does not look like {LANGUAGES[lang]}. Pick the other language in the sidebar for a reliable result.")

if lang == "en" and 0 < len(context.split()) < SHORT_EN_CONTEXT:
    st.info("Short passage: the English model was trained on longer retrieved contexts and may flag correct answers here.")

# The inputs last checked, so that a sidebar toggle does not clear the result.
inputs = (lang, question, context, answer)
if st.button("Detect hallucinations", type="primary", width="stretch"):
    st.session_state["checked"] = inputs

if st.session_state.get("checked") == inputs:
    if not answer.strip() or not context.strip():
        st.warning("Enter a passage and an answer to check.")
        st.stop()

    res = analyze(bundle, question, context, answer, threshold=threshold, with_baseline=details)
    qc = check(question, answer) if (check is not None and question.strip()) else None

    if other is None:
        show_result(bundle, res, qc, answer, details)
    else:
        other_res = analyze(other, question, context, answer, threshold=threshold, with_baseline=False)
        col_main, col_other = st.columns(2, gap="large", border=True)
        with col_main:
            st.markdown(f"**Main model** · {model_label(bundle.name)}")
            show_result(bundle, res, qc, answer, details)
        with col_other:
            st.markdown(f"**Comparison model** · {COMPARE[lang][other.name]}")
            show_result(other, other_res, qc, answer, details)

    if details:
        b = res["baseline"]
        st.subheader(f"Lexical baseline ({b['name']})")
        st.markdown(
            f"<div style='font-size:1rem;line-height:1.7;opacity:.85'>"
            f"{highlight(res['words'], [float(x) for x in b['word_labels']], b['word_labels'])}</div>",
            unsafe_allow_html=True,
        )
        agree = b["hallucinated"] == res["hallucinated"]
        st.caption(
            ("Baseline agrees with the passage check at example level."
             if agree else
             "Baseline **disagrees** with the passage check at example level.")
            + f" Baseline flagged {sum(b['word_labels'])} of {len(res['words'])} words."
        )
