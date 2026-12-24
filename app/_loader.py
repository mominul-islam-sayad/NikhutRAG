"""Checkpoint discovery and inference, shared by the Streamlit UI and the API.

Kept out of src/ deliberately: this is deployment glue, not part of the
training pipeline. Both entry points load through here so the UI and the API
can never disagree about what the model said.

Handles both checkpoint kinds transparently -- a full fine-tune saves model
weights, a LoRA run saves an adapter that needs its base model loaded first.
"""

from __future__ import annotations

import json
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from src import config as cfg  # noqa: E402
from src import evaluate as ev  # noqa: E402
from src.baselines import LexicalOverlapBaseline  # noqa: E402
from src.data import load_tokenizer  # noqa: E402
from src.model import build_model, predict_one  # noqa: E402

DEFAULT_MAX_LENGTH = 256

#: Throwaway predictions made while loading, so the first real check is not the
#: slow one.
WARMUP_CALLS = 3


@dataclass
class Bundle:
    model: object
    tokenizer: object
    name: str
    backbone: str
    max_length: int
    is_lora: bool
    #: How answers are cut into words; must match the checkpoint's training data.
    word_scheme: str = "regex"
    device: str = "cpu"
    metrics: dict = field(default_factory=dict)


def find_checkpoints() -> list[Path]:
    root = cfg.CHECKPOINT_DIR
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and any(p.iterdir()))


def default_checkpoint() -> Path | None:
    """The configured demo checkpoint, or the first one found if it is missing."""
    found = find_checkpoints()
    preferred = [p for p in found if p.name == cfg.DEMO_CHECKPOINT]
    return (preferred or found or [None])[0]


#: The languages the final system serves: a main model and a question check each.
LANGUAGES = {"bn": "Bangla", "en": "English"}


def checkpoint_for(lang: str) -> Path | None:
    """The main model for a language, or None if it has not been trained."""
    if lang == "bn":
        return default_checkpoint()
    found = [p for p in find_checkpoints() if p.name == cfg.DEMO_CHECKPOINT_EN]
    return found[0] if found else None


def detect_language(*texts: str) -> str:
    """"bn" if the text has more Bengali than Latin letters, else "en"."""
    text = " ".join(texts)
    bengali = len(re.findall(r"[\u0980-\u09FF]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    return "bn" if bengali > latin else "en"


#: Sentences that decline to answer. Kept narrow on purpose: a fact such as
#: "the law does not mention fines" must still be checked.
_REFUSALS = [
    re.compile(unicodedata.normalize("NFC", p), re.IGNORECASE)
    for p in (
        r"\bunable to (answer|determine)\b",
        r"\b(can ?not|can't|could not|couldn't) (be )?answer(ed)?\b",
        r"\b(passages?|context|text|documents?)( provided| given)? (do|does|did)( not|n't) (provide|contain|mention|include|specify|have)\b",
        r"\b(not enough|insufficient|no) information\b.*\b(passages?|context|text|documents?|answer)\b",
        r"^i (do not|don't) know\b",
        r"উত্তর (দেওয়া|দেয়া|প্রদান করা) (সম্ভব (নয়|না|হচ্ছে না)|যাচ্ছে না|যায় না)",
        r"(অনুচ্ছেদে|প্রসঙ্গে|প্রেক্ষাপটে|কনটেক্সটে|তথ্যসূত্রে|লেখায়|পাঠ্যে).*(তথ্য নেই|উল্লেখ নেই|বলা নেই|উল্লেখ করা হয়নি|বলা হয়নি)",
        r"^আমি (এটি |এটা |উত্তরটি )?জানি না",
    )
]


def is_refusal(answer: str) -> bool:
    """True if every sentence of the answer only says it cannot answer."""
    text = unicodedata.normalize("NFC", answer).replace("’", "'")
    parts = [s.strip() for s in re.split(r"(?<=[.!?।])\s+|\n+", text) if s.strip()]
    return bool(parts) and all(any(p.search(s) for p in _REFUSALS) for s in parts)


def key_words(context: str, words: list[str], labels: list[int]) -> list[int]:
    """Within each flagged span, the words that are absent from the passage.

    For display only: the English model learned RAGTruth's phrase-long marks,
    so it flags "was completed in 1925" where only "1925" is wrong. A span
    whose words all occur in the passage has no key word and is left at 0.
    """
    absent = LexicalOverlapBaseline(mode="morph").predict_words(context, words)
    return [int(bool(lab) and bool(a) and w.lower().strip(".,;:!?") not in _FUNCTION_WORDS)
            for w, lab, a in zip(words, labels, absent)]


_FUNCTION_WORDS = set(
    "a an the and or but of to in on at by for from with as is are was were be been it its this that these those "
    "he she they his her their has have had do does did will would can could may might not also about".split()
)


def final_verdict(res: dict, qc: dict | None, answer: str = "") -> dict:
    """One verdict from both checks: hallucinated if either one fires.

    ``res`` is the main model's result (words the passage does not support),
    ``qc`` the question check's (does the answer address the question), or
    None when there is no question or no question check. An answer that only
    declines to answer makes no claim, so it is "no_answer", never
    hallucinated.
    """
    unsupported = bool(res["hallucinated"])
    off_topic = None if qc is None else bool(qc["off_topic"])
    base = {"unsupported": unsupported, "off_topic": off_topic}
    if is_refusal(answer):
        return {**base, "verdict": "no_answer", "hallucinated": False,
                "reasons": ["The LLM declined to answer, so there is no claim to check"]}
    reasons = []
    if unsupported:
        n = sum(res["word_labels"])
        key = [w.strip(".,;:!?") for w, k in zip(res["words"], res.get("key_words") or []) if k]
        if key:
            reasons.append("Not supported by the passage. Not found there: " + ", ".join(dict.fromkeys(key)))
        else:
            reasons.append(f"Not supported by the passage: {n} word{'s' if n != 1 else ''} marked in red")
    if off_topic:
        reasons.append("Does not answer the question")
    bad = bool(reasons)
    if not bad:
        reasons.append("Supported by the passage" + ("" if qc is None else " and answers the question"))
    return {**base, "verdict": "hallucinated" if bad else "not_hallucinated", "hallucinated": bad, "reasons": reasons}


def _warm_up(bundle: Bundle) -> Bundle:
    for _ in range(WARMUP_CALLS):
        analyze(
            bundle,
            question="বাংলাদেশের রাজধানী কোথায়?",
            context="বাংলাদেশের রাজধানী ঢাকা। " * 20,
            answer="বাংলাদেশের রাজধানী ঢাকা।",
        )
    return bundle


def _metrics_for(run_name: str) -> dict:
    path = cfg.METRICS_DIR / f"{run_name}.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def load_bundle(checkpoint: str | Path | None = None, device: str = "cpu") -> Bundle:
    """Load a saved run, or fall back to the untrained backbone.

    An untrained fallback is deliberate: the UI should start and say plainly
    that predictions are meaningless, rather than crash before the first run
    exists.
    """
    if checkpoint is None:
        checkpoint = default_checkpoint()

    if checkpoint is None:
        backbone = cfg.BACKBONE
        model = build_model(backbone)
        tok = AutoTokenizer.from_pretrained(backbone)
        return _warm_up(
            Bundle(
                model=model.eval().to(device),
                tokenizer=tok,
                name="UNTRAINED",
                backbone=backbone,
                max_length=DEFAULT_MAX_LENGTH,
                is_lora=False,
                device=device,
            )
        )

    path = Path(checkpoint)
    run_name = path.name
    metrics = _metrics_for(run_name)
    if not metrics:
        # Without it the word cutting and max length would be guessed, and the
        # marks would silently differ from what the model was trained to do.
        raise FileNotFoundError(f"{cfg.METRICS_DIR / (run_name + '.json')} is missing; it holds the settings {run_name} was trained with")
    backbone = metrics.get("backbone", cfg.BACKBONE)
    max_length = int(metrics.get("max_length") or DEFAULT_MAX_LENGTH)
    # Runs predating word_scheme were trained on whitespace-split answers.
    word_scheme = metrics.get("word_scheme", "whitespace")
    is_lora = (path / "adapter_config.json").exists()

    if is_lora:
        from peft import PeftModel

        base = build_model(backbone)
        model = PeftModel.from_pretrained(base, path)
    else:
        from transformers import AutoModelForTokenClassification

        model = AutoModelForTokenClassification.from_pretrained(path)

    try:
        tok = AutoTokenizer.from_pretrained(path)
    except Exception:  # noqa: BLE001
        tok = load_tokenizer(backbone)

    return _warm_up(
        Bundle(
            model=model.eval().to(device),
            tokenizer=tok,
            name=run_name,
            backbone=backbone,
            max_length=max_length,
            is_lora=is_lora,
            word_scheme=word_scheme,
            device=device,
            metrics=metrics,
        )
    )


def analyze(
    bundle: Bundle,
    question: str,
    context: str,
    answer: str,
    threshold: float = cfg.SPAN_THRESHOLD,
    with_baseline: bool = True,
) -> dict:
    """Run the model on one triple and, optionally, the lexical baseline too.

    Showing the baseline beside the model in the demo is the same discipline
    the results tables use: it makes visible how much of the verdict needed a
    model at all.
    """
    t0 = time.perf_counter()
    out = predict_one(
        bundle.model,
        bundle.tokenizer,
        question=question,
        context=context,
        answer=answer,
        device=bundle.device,
        max_length=bundle.max_length,
        threshold=threshold,
        word_scheme=bundle.word_scheme,
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    result = {
        "run": bundle.name,
        "backbone": bundle.backbone,
        "is_lora": bundle.is_lora,
        "untrained": bundle.name == "UNTRAINED",
        "hallucinated": out["hallucinated"],
        "score": out["score"],
        "words": out["words"],
        "word_probs": out["word_probs"],
        "word_labels": out["word_labels"],
        "spans": [{"start": s, "end": e, "text": t} for s, e, t in out["spans"]],
        "latency_ms": latency_ms,
        "threshold": threshold,
    }

    # Bangla marks are already word-exact; English ones are phrase-long.
    if "ragtruth" in bundle.name:
        result["key_words"] = key_words(context, out["words"], out["word_labels"])

    if with_baseline:
        bl = LexicalOverlapBaseline(mode="morph")
        preds = bl.predict_words(context, out["words"])
        result["baseline"] = {
            "name": bl.name,
            "hallucinated": bool(any(preds)),
            "score": bl.score(preds),
            "word_labels": preds,
            "spans": [t for _, _, t in ev.extract_spans(out["words"], preds)],
        }

    return result
