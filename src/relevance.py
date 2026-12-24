"""Question check: does the answer address the question?

Part of the final verdict, beside the main model. The main model marks answer
words the passage does not support, so it cannot see an answer that is true
but answers a different question. This model reads only the question and the
answer and catches that case. The demo and the API count an answer as
hallucinated if either check fires. The main models and their results are
untouched.

    $env:HF_HUB_OFFLINE=1
    .venv-dml\\Scripts\\python.exe -m src.relevance --lang bn --device dml --save-model
    .venv-dml\\Scripts\\python.exe -m src.relevance --lang en --device dml --batch-size 1 --grad-accum 8 --eval-batch-size 1 --sync-layers --save-model

Data is built with no hand labelling, on the same passage split as each main
model, so no test passage is seen in training.

bn  The Bangla dataset. Each answer is paired once with its own question (on
    topic) and once with another question, from the same passage where it has
    several, otherwise from the same domain (off topic). Each answer also gets
    a short form, the longest run of words its question does not already hold
    ("২০২২ সালের ২৫ জুন।"), paired the same two ways, so that a short correct
    answer is not taken as off topic.
en  SQuAD v1.1, which has several questions per passage, so the off-topic
    question is about the same subject. The text is the passage sentence that
    holds the answer, or the short answer alone. Plus RAGTruth's QA part, for
    long LLM-style responses: up to two per question, each paired with its own
    question and with the most similar other question. RAGTruth's official test
    set and SQuAD's dev set are the test set. RAGTruth alone was tried first:
    it has one question per passage, and the model only learned the subject.

Wrong numbers, dates and names still count as on topic: they try to answer the
question, and the main model catches them. Every text appears exactly once in
each class, so the answer alone says nothing about the label.

The auto-built pairs are easier than real use, so a word-overlap baseline is
printed beside the model, and hand-written probes are reported apart. Neither
is a paper result until the team has checked the probes.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from . import config as cfg
from .baselines import LexicalOverlapBaseline
from .data import group_split, load_dataframe, load_tokenizer
from .model import decompose_layernorms, sync_every_layer
from .train import resolve_device, set_seed

OUT_DIR = cfg.OUTPUT_DIR / "relevance"
METRICS_DIR = cfg.METRICS_DIR / "relevance"
SQUAD_DIR = cfg.DATA_DIR / "squad"
RAGTRUTH_CSV = cfg.DATA_DIR / "ragtruth.csv"
OFF_TOPIC = 1
THRESHOLD = 0.5
#: Few distinct input shapes, so DirectML reuses its memory blocks instead of
#: allocating new ones until it runs out. The mask hides the padding.
PAD_MULTIPLE = 32
#: Exit code for "epoch saved, run me again" (see --one-epoch).
MORE_EPOCHS = 3


@dataclass(frozen=True)
class Lang:
    code: str
    backbone: str
    max_length: int
    probe: Path
    tag: str = "qcheck"


LANGS = {
    "bn": Lang("bn", cfg.BACKBONE, 192, cfg.DATA_DIR / "relevance_probe.csv"),
    "en": Lang("en", "answerdotai/ModernBERT-base", 512, cfg.DATA_DIR / "relevance_probe_en.csv", "qcheck-squad"),
}


def run_name(lang: str, seed: int = 42) -> str:
    return f"{LANGS[lang].backbone.split('/')[-1]}-{LANGS[lang].tag}-s{seed}"


#: Wrong facts that still address the question. Kept as on topic, so that a
#: wrong answer and an off-topic answer stay two different verdicts.
ON_TOPIC_TYPES = ("number_error", "date_error", "entity_replacement")

#: Question words and function words carry no topic, so the baseline skips them.
STOP_WORDS = set(
    "কী কি কে কার কাকে কারা কাদের কোন কোনটি কোথায় কোথা কখন কবে কত কতটি কতজন কেন কীভাবে কিভাবে কেমন ছিল হয় হয়েছিল করা".split()
) | set(
    "what which who whom whose when where why how many much is are was were be been do does did can could should would "
    "will the a an of to in on for at by with from and or i my me you your it its this that there".split()
)

BL = LexicalOverlapBaseline(mode="morph")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def _jaccard(a: str, b: str) -> float:
    x, y = set(a.split()), set(b.split())
    return len(x & y) / max(1, len(x | y))


def _topic(text: str) -> list[str]:
    words = BL._tokens(text)
    return [w for w in words if w not in STOP_WORDS] or words


def _covered(text: str, ref: str) -> bool:
    """Every word of ``text`` also appears, give or take an ending, in ``ref``."""
    have = set(BL._tokens(ref))
    return all(BL._grounded(w, have) for w in BL._tokens(text))


#: Words that only join a clause, trimmed from both ends of a short answer so
#: that "হলো ২৫টি দপ্তর এবং" becomes "২৫টি দপ্তর".
JOINERS = set(
    "হলো হল এবং ও তা তাঁর তার তাদের তিনি এটি এই যা যে যার করা করে করেন হয় হয় হয়েছে হয়েছে ছিল ছিলেন থাকা থেকে "
    "জন্য সাথে সঙ্গে মধ্যে দিয়ে নিয়ে বলে হিসেবে এর এক একটি আর কিন্তু তবে মূলত".split()
)
_QUOTES = "'\"‘’“”"


def short_answer(question: str, answer: str, max_words: int = 8) -> str | None:
    """The longest run of answer words the question does not already hold."""
    have = set(BL._tokens(question))
    run: list[str] = []
    best: list[str] = []
    for w in answer.split():
        norm = BL._tokens(w)
        if norm and not all(BL._grounded(x, have) for x in norm):
            run.append(w)
            if len(run) > len(best):
                best = list(run)
        else:
            run = []
    best = [w.strip(_QUOTES + ",;:।.-–—") for w in best]
    while best and (not best[0] or best[0] in JOINERS):
        best.pop(0)
    while best and (not best[-1] or best[-1] in JOINERS):
        best.pop()
    if not best or len(best) > max_words:
        return None
    return " ".join(best) + "।"


def first_sentence(text: str) -> str | None:
    line = text.strip().split("\n")[0].strip()
    s = re.split(r"(?<=[.!?])\s+", line, maxsplit=1)[0]
    return s if 6 <= len(s.split()) <= 60 else None


def _pair(rows: list, pid: str, q: str, other: str, text: str, gid: str, source: str) -> None:
    rows.append({"id": f"{pid}_on", "question": q, "text": text, "label": 0, "group_id": gid, "source": source})
    rows.append({"id": f"{pid}_off", "question": other, "text": text, "label": OFF_TOPIC, "group_id": gid, "source": source})


def build_pairs_bn(df: pd.DataFrame, seed: int = cfg.SPLIT_SEED) -> tuple[pd.DataFrame, int]:
    """One on-topic and one off-topic row per answer and per short answer."""
    s = cfg.COLUMNS
    rng = np.random.default_rng(seed)
    keep = (df[s.label].astype(int) == 0) | df[s.hallucination_type].isin(ON_TOPIC_TYPES)
    df = df[keep].sort_values(s.id)
    faithful = df[df[s.label].astype(int) == 0].drop_duplicates(s.question)
    right_answer = dict(zip(faithful[s.question], faithful[s.answer]))

    # Give every question a partner: rotate within the passage when it has
    # several questions, otherwise rotate within the domain.
    partner: dict[str, tuple[str, str]] = {}
    lonely: dict[str, list[str]] = {}
    for _, g in df.groupby("group_id", sort=True):
        qs = list(dict.fromkeys(g[s.question]))
        if len(qs) == 1:
            lonely.setdefault(g[s.domain].iloc[0], []).append(qs[0])
            continue
        order = [qs[i] for i in rng.permutation(len(qs))]
        for a, b in zip(order, order[1:] + order[:1]):
            partner[a] = (b, "same_passage")
    for qs in lonely.values():
        if len(qs) < 2:
            continue
        order = [qs[i] for i in rng.permutation(len(qs))]
        for a, b in zip(order, order[1:] + order[:1]):
            partner[a] = (b, "other_passage")

    rows: list[dict] = []
    dropped = 0
    seen: set[tuple[str, str]] = set()
    for _, r in df.iterrows():
        q, a = r[s.question], r[s.answer]
        if q not in partner:
            dropped += 1
            continue
        other, source = partner[q]
        right_other = right_answer.get(other, "")
        # Two questions on one passage can share an answer; that swap would be
        # mislabelled, so the answer is left out of both classes.
        if _jaccard(q, other) > 0.7 or _jaccard(a, right_other) > 0.6:
            dropped += 1
            continue
        _pair(rows, r[s.id], q, other, a, r["group_id"], source)
        short = short_answer(q, a)
        if short and (q, short) not in seen and not _covered(short, f"{right_other} {other}"):
            seen.add((q, short))
            _pair(rows, f"{r[s.id]}_short", q, other, short, r["group_id"], "short")
    return pd.DataFrame(rows), dropped


def build_pairs_en(df: pd.DataFrame, seed: int = cfg.SPLIT_SEED, per_question: int = 2, sentences: bool = False) -> tuple[pd.DataFrame, int]:
    """RAGTruth QA: full responses and first sentences, each with two questions."""
    rng = np.random.default_rng(seed)
    df = df[df.quality == "good"].sort_values("id")
    questions = list(dict.fromkeys(df.question))
    topic = {q: set(_topic(q)) for q in questions}
    partner: dict[str, tuple[str, str]] = {}
    for q in questions:
        cands = [o for o in questions if o != q and _jaccard(q.lower(), o.lower()) <= 0.7]
        if rng.random() < 0.7:
            sims = [len(topic[q] & topic[o]) / max(1, len(topic[q] | topic[o])) + 1e-3 * rng.random() for o in cands]
            partner[q] = (cands[int(np.argmax(sims))], "similar_question")
        else:
            partner[q] = (cands[int(rng.integers(len(cands)))], "random_question")

    rows: list[dict] = []
    dropped = 0
    for cid, g in df.groupby("context_id", sort=True):
        q = g.question.iloc[0]
        other, source = partner[q]
        have = set(BL._tokens(q))
        for k, i in enumerate(rng.permutation(len(g))):
            r = g.iloc[i]
            if k < per_question:
                _pair(rows, r.id, q, other, r.answer, cid, source)
                continue
            if not sentences:
                continue
            s = first_sentence(r.answer)
            # A sentence with none of the question's topic words ("Based on the
            # passages, ...") fits any question, so it would be mislabelled.
            if s is None or not any(BL._grounded(w, set(BL._tokens(s))) for w in topic[q] & have):
                dropped += 1
                continue
            _pair(rows, f"{r.id}_first", q, other, s, cid, "first_sentence")
    return pd.DataFrame(rows), dropped


#: Question types whose short answers cannot be mistaken for one another.
_KINDS = (("when", "when|what year|what date|what month|what century|what decade"), ("number", "how many|how much|how long|how tall|how old|how far"),
          ("who", "who|whom|whose"), ("where", "where|what city|what country|what state"), ("why", "why"))


def question_kind(q: str) -> str | None:
    """The type of a question, or None when it is unclear or mixed."""
    hits = [k for k, pat in _KINDS if re.search(rf"\b({pat})\b", q.lower())]
    return hits[0] if len(hits) == 1 else None


def build_pairs_squad(file: Path, n_passages: int, val: bool | None = None, seed: int = cfg.SPLIT_SEED) -> pd.DataFrame:
    """Same-passage pairs from SQuAD: two full sentences and up to one short answer per passage.

    A sentence that also holds the other question's answer is never used. A
    short answer goes only with a question of another type ("In 1889." against
    a "who" question), because "1889" alone could answer either of two "when"
    questions. ``val`` picks one tenth of the articles (True) or the rest.
    """
    rng = np.random.default_rng(seed)
    articles = json.loads(file.read_text(encoding="utf-8"))["data"]
    if val is not None:
        held = set(rng.permutation(len(articles))[: len(articles) // 10].tolist())
        articles = [a for i, a in enumerate(articles) if (i in held) == val]
    passages = [(a["title"], k, p) for a in articles for k, p in enumerate(a["paragraphs"]) if len(p["qas"]) >= 3]
    rows: list[dict] = []
    used = 0
    for i in rng.permutation(len(passages)):
        if used == n_passages:
            break
        title, k, p = passages[i]
        text, items = p["context"], []
        bounds = [0] + [m.end() for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z\"'])", text)] + [len(text)]
        for qa in p["qas"]:
            a = qa["answers"][0]
            sent = next(text[s:e].strip() for s, e in zip(bounds, bounds[1:]) if s <= a["answer_start"] < e)
            items.append((qa["id"], qa["question"].strip(), [x["text"].lower() for x in qa["answers"]], a["text"], sent))
        order = [items[j] for j in rng.permutation(len(items))]
        gid, sents, shorts, taken = f"SQ_{title}_{k}", 0, 0, set()
        for qid, q, golds, ans, sent in order:
            others = [o for o in order if o[1] != q and _jaccard(q.lower(), o[1].lower()) <= 0.7]
            if sents < 2 and sent not in taken and 6 <= len(sent.split()) <= 45:
                ok = [o for o in others if not any(g in sent.lower() for g in o[2])]
                if ok:
                    # The hardest partner: the one that shares most words with the sentence.
                    have = set(BL._tokens(sent))
                    o = max(ok, key=lambda o: sum(BL._grounded(w, have) for w in _topic(o[1])) / len(_topic(o[1])))
                    _pair(rows, f"SQ_{qid}", q, o[1], sent, gid, "squad_sentence")
                    taken.add(sent)
                    sents += 1
                    continue
            kind = question_kind(q)
            if shorts < 1 and kind and len(ans.split()) <= 8:
                ok = [o for o in others if question_kind(o[1]) not in (None, kind) and not any(g in ans.lower() or ans.lower() in g for g in o[2])]
                if ok:
                    o = ok[int(rng.integers(len(ok)))]
                    short = ans[0].upper() + ans[1:] + ("" if ans.endswith(".") else ".")
                    _pair(rows, f"SQ_{qid}_short", q, o[1], short, gid, "squad_short")
                    shorts += 1
        used += sents + shorts > 0
    return pd.DataFrame(rows)


def source_splits(lang: str) -> dict[str, pd.DataFrame]:
    """The rows each split's pairs come from, on the main model's split."""
    if lang == "bn":
        df, _ = load_dataframe(cfg.CSV_PATH, verbose=False)
        return group_split(df, verbose=False)
    df = pd.read_csv(RAGTRUTH_CSV, dtype=str, keep_default_na=False)
    df = df[df.domain == "QA"]
    train = df[df.split_official == "train"]
    ids = sorted(train.context_id.unique())
    np.random.default_rng(cfg.SPLIT_SEED).shuffle(ids)
    val = set(ids[: len(ids) // 10])
    return {
        "train": train[~train.context_id.isin(val)],
        "val": train[train.context_id.isin(val)],
        "test": df[df.split_official == "test"],
    }


def load_pairs(lang: str, verbose: bool = True) -> dict[str, pd.DataFrame]:
    build = build_pairs_bn if lang == "bn" else build_pairs_en
    out = {}
    for name, part in source_splits(lang).items():
        out[name], dropped = build(part)
        if lang == "en":
            f, n, val = {"train": ("train", 2400, False), "val": ("train", 200, True), "test": ("dev", 400, None)}[name]
            squad = build_pairs_squad(SQUAD_DIR / f"{f}-v1.1.json", n, val)
            out[name] = pd.concat([out[name], squad], ignore_index=True)
        if verbose:
            p = out[name]
            print(f"[qcheck] {name:<5} {len(p):>5} pairs  off-topic={p.label.mean():.2f}  "
                  f"{p.groupby('source').size().to_dict()}  left out={dropped}")
    groups = {n: set(p.group_id) for n, p in out.items()}
    if groups["train"] & groups["test"] or groups["train"] & groups["val"] or groups["val"] & groups["test"]:
        raise ValueError("a passage is in more than one split")
    for n, p in out.items():
        if (p.groupby("text").label.agg(lambda x: (x == 0).sum() - (x == 1).sum()) != 0).any():
            raise ValueError(f"{n}: some texts are not balanced between the classes")
    return out


def original_answers(lang: str) -> pd.DataFrame:
    """Every test answer with its own question: all on topic, by construction.

    The share the check flags here is what it adds to the final verdict's
    false alarms on the normal test set.
    """
    s = cfg.COLUMNS
    test = source_splits(lang)["test"]
    return pd.DataFrame({"question": test[s.question].to_numpy(), "text": test[s.answer].to_numpy(), "label": 0})


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


def overlap_scores(df: pd.DataFrame) -> np.ndarray:
    """Baseline: the share of the question's topic words missing from the answer."""
    out = []
    for q, a in zip(df.question, df.text):
        have = set(BL._tokens(a))
        words = _topic(q)
        out.append(sum(not BL._grounded(w, have) for w in words) / max(1, len(words)))
    return np.array(out)


def metrics(y: np.ndarray, score: np.ndarray, t: float) -> dict:
    from sklearn.metrics import roc_auc_score

    p = score >= t
    tp, fp, fn = int((p & (y == 1)).sum()), int((p & (y == 0)).sum()), int((~p & (y == 1)).sum())
    return {
        "n": len(y),
        "accuracy": float((p == (y == 1)).mean()),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "flagged": float(p.mean()),
        "auroc": float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else None,
        "threshold": float(t),
    }


def best_threshold(y: np.ndarray, score: np.ndarray) -> float:
    return max(np.unique(score), key=lambda t: metrics(y, score, t)["accuracy"])


def _encode(tok, questions: list[str], texts: list[str], max_length: int, device):
    b = tok(questions, texts, truncation="only_second", max_length=max_length, padding=True,
            pad_to_multiple_of=PAD_MULTIPLE, return_tensors="pt")
    return {k: v.to(device) for k, v in b.items()}


@torch.no_grad()
def predict(model, tok, df: pd.DataFrame, device, max_length: int, batch_size: int = 16) -> np.ndarray:
    """P(off topic) per row, in order. Rows are batched by length."""
    model.eval()
    lengths = [len(a) + len(b) for a, b in zip(df.question, df.text)]
    order = np.argsort(lengths, kind="stable")
    out = np.empty(len(df))
    q, t = df.question.tolist(), df.text.tolist()
    for i in range(0, len(df), batch_size):
        idx = order[i : i + batch_size]
        logits = model(**_encode(tok, [q[j] for j in idx], [t[j] for j in idx], max_length, device)).logits
        out[idx] = torch.softmax(logits.float().cpu(), -1)[:, OFF_TOPIC].numpy()
    return out


def _batches(lengths: list[int], batch_size: int, rng) -> list[list[int]]:
    """Shuffled batches of similar length, so little compute goes to padding."""
    order = rng.permutation(len(lengths))
    chunk = batch_size * 50
    batches = []
    for i in range(0, len(order), chunk):
        part = sorted(order[i : i + chunk], key=lambda j: lengths[j])
        batches += [part[k : k + batch_size] for k in range(0, len(part), batch_size)]
    return [batches[i] for i in rng.permutation(len(batches))]


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


def _commit_gb() -> float:
    import psutil

    m = psutil.Process().memory_info()
    return getattr(m, "private", m.rss) / 1e9


def _save(path: Path, head: dict, model, optim=None) -> None:
    """Stream one tensor at a time, so saving needs almost no extra memory.

    Written to a temporary file then renamed, so a crash while saving keeps
    the previous one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    put = lambda x, f: torch.save(x, f, _use_new_zipfile_serialization=False)  # noqa: E731
    with open(tmp, "wb") as f:
        tensors = model.state_dict()
        put({**head, "n_model": len(tensors)}, f)
        for k, v in tensors.items():
            put((k, v.detach().cpu()), f)
        if optim is not None:
            for k, prm in model.named_parameters():
                put((k, {n: v.detach().cpu() for n, v in optim.state.get(prm, {}).items()}), f)
    tmp.replace(path)


@torch.no_grad()
def _restore(path: Path, model, optim=None) -> dict:
    """Load what _save wrote, in place; returns the head."""
    get = lambda f: torch.load(f, map_location="cpu", weights_only=False)  # noqa: E731
    with open(path, "rb") as f:
        head = get(f)
        tensors = model.state_dict()
        if head["n_model"] != len(tensors):
            raise ValueError(f"{path} does not match this model")
        for _ in range(head["n_model"]):
            k, v = get(f)
            tensors[k].copy_(v)
        if optim is not None:
            for _, prm in model.named_parameters():
                _, st = get(f)
                # AdamW keeps its step counter on the CPU.
                optim.state[prm] = {n: v if n == "step" else v.to(prm.device) for n, v in st.items()}
    return head


def train(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    lang = LANGS[args.lang]
    device = resolve_device(args.device)
    run = run_name(args.lang, args.seed) + ("-smoke" if args.limit_rows else "")
    splits = load_pairs(args.lang)
    if args.limit_rows:
        splits = {k: v.sample(min(len(v), args.limit_rows), random_state=0) for k, v in splits.items()}
    tok = load_tokenizer(lang.backbone)
    tr, va, te = splits["train"], splits["val"], splits["test"]
    lengths = [len(x) for x in tok(tr.question.tolist(), tr.text.tolist())["input_ids"]]
    print(f"[qcheck] run={run}  device={args.device}  longest train input={max(lengths)} tokens "
          f"(limit {lang.max_length}, {sum(n > lang.max_length for n in lengths)} cut)")

    model = AutoModelForSequenceClassification.from_pretrained(
        lang.backbone, num_labels=2, id2label={0: "ON_TOPIC", 1: "OFF_TOPIC"}, label2id={"ON_TOPIC": 0, "OFF_TOPIC": 1}
    )
    if args.device == "dml":
        decompose_layernorms(model)
    model.to(device)
    if args.sync_layers:
        sync_every_layer(model)

    n_batches = math.ceil(len(tr) / args.batch_size)
    steps = math.ceil(n_batches / args.grad_accum)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.TRAIN.learning_rate, weight_decay=cfg.TRAIN.weight_decay)
    sched = get_linear_schedule_with_warmup(optim, int(steps * args.epochs * cfg.TRAIN.warmup_ratio), steps * args.epochs)
    labels = torch.tensor(tr.label.to_numpy())
    q, t = tr.question.tolist(), tr.text.tolist()
    best, best_epoch, history, wall, stop = -1.0, 0, [], 0.0, False
    # Progress lives on disk: a crash costs at most one epoch.
    last, best_file = OUT_DIR / "partial" / f"{run}-last.pt", OUT_DIR / "partial" / f"{run}-best.pt"
    setup = {"rows": len(tr), "epochs": args.epochs, "batch_size": args.batch_size, "grad_accum": args.grad_accum}
    if last.exists():
        ck = _restore(last, model, optim)
        if ck["setup"] != setup:
            raise SystemExit(f"{last} belongs to a different setup ({ck['setup']}); move it away first")
        sched.load_state_dict(ck["sched"])
        best, best_epoch, history, wall, stop = (ck[k] for k in ("best", "best_epoch", "history", "wall", "stop"))
        for g, lr in zip(optim.param_groups, sched.get_last_lr()):
            g["lr"] = lr
        print(f"[qcheck] resumed after epoch {len(history)}", flush=True)
    for epoch in range(len(history) + 1, args.epochs + 1):
        if stop:
            break
        # Seeded per epoch, so a resumed run sees the same order and dropout.
        set_seed(args.seed + epoch)
        rng = np.random.default_rng([args.seed, epoch])
        t0 = time.perf_counter()
        model.train()
        running = 0.0
        batches = _batches(lengths, args.batch_size, rng)
        for i, idx in enumerate(batches):
            logits = model(**_encode(tok, [q[j] for j in idx], [t[j] for j in idx], lang.max_length, device)).logits
            loss = torch.nn.functional.cross_entropy(logits, labels[idx].to(device))
            (loss / args.grad_accum).backward()
            running += loss.item()
            if (i + 1) % args.grad_accum == 0 or i + 1 == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.TRAIN.max_grad_norm)
                optim.step()
                sched.step()
                optim.zero_grad(set_to_none=True)
            if (i + 1) % 200 == 0:
                left = (time.perf_counter() - t0) / (i + 1) * ((args.epochs - epoch + 1) * len(batches) - i - 1)
                print(f"[qcheck]   epoch {epoch} batch {i + 1}/{len(batches)}  loss={running / (i + 1):.4f}  "
                      f"at most {left / 60:.0f} min left  commit={_commit_gb():.1f}GB", flush=True)
        m = metrics(va.label.to_numpy(), predict(model, tok, va, device, lang.max_length, args.eval_batch_size), THRESHOLD)
        wall += time.perf_counter() - t0
        history.append({"epoch": epoch, "train_loss": running / len(batches), "val_accuracy": m["accuracy"], "val_auroc": m["auroc"]})
        print(f"[qcheck] epoch {epoch}  loss={running / len(batches):.4f}  val acc={m['accuracy']:.4f}  "
              f"elapsed={wall:.0f}s", flush=True)
        if m["accuracy"] > best:
            best, best_epoch = m["accuracy"], epoch
            _save(best_file, {"epoch": epoch}, model)
        elif epoch - best_epoch >= cfg.TRAIN.early_stopping_patience:
            print(f"[qcheck] early stopping (best was epoch {best_epoch})")
            stop = True
        _save(last, {"setup": setup, "sched": sched.state_dict(), "best": best, "best_epoch": best_epoch,
                     "history": history, "wall": wall, "stop": stop}, model, optim)
        if args.one_epoch:
            raise SystemExit(MORE_EPOCHS)
    _restore(best_file, model)

    t_base = best_threshold(va.label.to_numpy(), overlap_scores(va))
    result = {"run": run, "lang": args.lang, "backbone": lang.backbone, "seed": args.seed, "max_length": lang.max_length,
              "threshold": THRESHOLD, "train_seconds": wall, "best_epoch": best_epoch,
              "split_rows": {k: len(v) for k, v in splits.items()}, "history": history}
    sets = {"test": te}
    sets |= {f"test[{s}]": g for s, g in te.groupby("source")}
    if lang.probe.exists():
        sets["probe"] = pd.read_csv(lang.probe).rename(columns={"answer": "text"})
    sets["original test answers"] = original_answers(args.lang)
    print(f"\n{'set':<26}{'system':<14}{'n':>5}{'acc':>8}{'prec':>8}{'rec':>8}{'F1':>8}{'flag%':>8}{'AUROC':>8}")
    for name, d in sets.items():
        y, ps = d.label.to_numpy(), predict(model, tok, d, device, lang.max_length, args.eval_batch_size)
        both = {"word-overlap": metrics(y, overlap_scores(d), t_base), "model": metrics(y, ps, THRESHOLD)}
        result[name] = both
        for sysname, m in both.items():
            auc = f"{m['auroc']:.3f}" if m["auroc"] is not None else "n/a"
            print(f"{name:<26}{sysname:<14}{m['n']:>5}{m['accuracy']:>8.3f}{m['precision']:>8.3f}{m['recall']:>8.3f}"
                  f"{m['f1']:>8.3f}{100 * m['flagged']:>8.1f}{auc:>8}")
        if name == "probe":
            result["probe_rows"] = [
                {"kind": k, "question": qq, "answer": a, "label": int(lab), "p_off_topic": round(float(p), 4)}
                for k, qq, a, lab, p in zip(d.kind, d.question, d.text, d.label, ps)
            ]
            for r in result["probe_rows"]:
                ok = "ok   " if (r["p_off_topic"] >= THRESHOLD) == bool(r["label"]) else "WRONG"
                print(f"   {ok} {r['kind']:<14} p={r['p_off_topic']:.3f}  {r['question']} -> {r['answer']}")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / f"{run}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.save_model:
        path = OUT_DIR / run
        model.to("cpu").save_pretrained(path)
        tok.save_pretrained(path)
        (path / "qcheck.json").write_text(json.dumps(
            {"lang": args.lang, "max_length": lang.max_length, "threshold": THRESHOLD}, indent=2), encoding="utf-8")
        print(f"[qcheck] model -> {path}")
    last.unlink(missing_ok=True)
    best_file.unlink(missing_ok=True)
    return result


# --------------------------------------------------------------------------
# Inference, for the demo and the API
# --------------------------------------------------------------------------


class QuestionCheck:
    """A saved question check, on the CPU, scoring one pair at a time."""

    def __init__(self, path: Path):
        meta = json.loads((path / "qcheck.json").read_text(encoding="utf-8"))
        self.name = path.name
        self.lang = meta["lang"]
        self.max_length = meta["max_length"]
        self.threshold = meta["threshold"]
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()

    @torch.no_grad()
    def __call__(self, question: str, answer: str) -> dict:
        t0 = time.perf_counter()
        b = self.tok(question, answer, truncation="only_second", max_length=self.max_length, return_tensors="pt")
        p = float(torch.softmax(self.model(**b).logits.float(), -1)[0, OFF_TOPIC])
        return {"p_off_topic": p, "off_topic": p >= self.threshold, "latency_ms": 1000 * (time.perf_counter() - t0)}


def load_question_check(lang: str, seed: int = 42) -> QuestionCheck | None:
    path = OUT_DIR / run_name(lang, seed)
    return QuestionCheck(path) if (path / "qcheck.json").exists() else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lang", choices=sorted(LANGS), default="bn")
    p.add_argument("--device", default="cpu", help="cpu or dml")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--sync-layers", action="store_true", help="DirectML: wait after each layer (ModernBERT)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-model", action="store_true")
    p.add_argument("--one-epoch", action="store_true",
                   help=f"save and exit with code {MORE_EPOCHS} after each epoch; rerun until it exits 0 (frees GPU memory)")
    p.add_argument("--limit-rows", type=int, default=0, help="code check only, never a result")
    p.add_argument("--data-only", action="store_true", help="build and check the pairs, show examples, then stop")
    args = p.parse_args()
    if args.data_only:
        for name, d in load_pairs(args.lang).items():
            y, sc = d.label.to_numpy(), overlap_scores(d)
            print(name, "word-overlap accuracy at its best threshold:", round(metrics(y, sc, best_threshold(y, sc))["accuracy"], 3))
            if name == "train":
                for src, g in d.groupby("source"):
                    for _, r in g.sample(min(4, len(g)), random_state=1).iterrows():
                        print(f"   [{src}] label={r.label}  {r.question}  ->  {r.text[:160]}")
        return
    train(args)


if __name__ == "__main__":
    main()
