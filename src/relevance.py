"""Answer relevance: does the answer address the question?

Separate from hallucination detection. The main model checks an answer against
the retrieved context, so a true sentence about something else passes it. This
model reads only the question and the answer, and flags the ones that do not
match. The main model and its results are untouched.

    .venv-dml\\Scripts\\python.exe -m src.relevance --device dml --save-model

Data is built from the Bangla dataset with no hand labelling: each answer is
used once with its own question (on-topic) and once with another question
(off-topic). Because every answer appears exactly once per class, the answer
alone says nothing about the label. Where the passage has several questions the
other question comes from the same passage, otherwise from the same domain.

These pairs are easy -- shared words alone separate most of them -- so the
word-overlap baseline is always printed, and the hand-written probes in
data/relevance_probe.csv are reported apart. Neither is a paper result until
the harder test set has been checked by the team.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

from . import config as cfg
from .baselines import LexicalOverlapBaseline
from .data import group_split, load_dataframe, load_tokenizer
from .model import decompose_layernorms
from .train import resolve_device, set_seed

OUT_DIR = cfg.OUTPUT_DIR / "relevance"
METRICS_DIR = cfg.METRICS_DIR / "relevance"
PROBE_CSV = cfg.DATA_DIR / "relevance_probe.csv"
MAX_LENGTH = 192
OFF_TOPIC = 1

#: Wrong facts that still address the question. Kept as on-topic, so that a
#: wrong answer and an off-topic answer stay two different verdicts.
ON_TOPIC_TYPES = ("number_error", "date_error", "entity_replacement")

#: Question words carry no topic, so the baseline should not look for them.
QUESTION_WORDS = set(
    "কী কি কে কার কাকে কারা কাদের কোন কোনটি কোথায় কোথা কখন কবে কত কতটি কতজন কেন কীভাবে কিভাবে কেমন ছিল হয় হয়েছিল করা".split()
)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def _jaccard(a: str, b: str) -> float:
    x, y = set(a.split()), set(b.split())
    return len(x & y) / max(1, len(x | y))


def build_pairs(df: pd.DataFrame, seed: int = cfg.SPLIT_SEED) -> tuple[pd.DataFrame, int]:
    """One on-topic and one off-topic row per answer. Returns (pairs, dropped)."""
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

    rows, dropped = [], 0
    for _, r in df.iterrows():
        q, a = r[s.question], r[s.answer]
        if q not in partner:
            dropped += 1
            continue
        other, source = partner[q]
        # Two questions on one passage can share an answer; that swap would be
        # mislabelled, so the answer is left out of both classes.
        if _jaccard(q, other) > 0.7 or _jaccard(a, right_answer.get(other, "")) > 0.6:
            dropped += 1
            continue
        base = {"answer": a, "group_id": r["group_id"], "source": source}
        rows.append({**base, "id": f"{r[s.id]}_on", "question": q, "label": 0})
        rows.append({**base, "id": f"{r[s.id]}_off", "question": other, "label": OFF_TOPIC})
    return pd.DataFrame(rows), dropped


def load_pairs(verbose: bool = True) -> dict[str, pd.DataFrame]:
    """Pairs per split, on the same passage split as the main model."""
    df, _ = load_dataframe(cfg.CSV_PATH, verbose=False)
    splits = group_split(df, verbose=False)
    out = {}
    for name, part in splits.items():
        out[name], dropped = build_pairs(part)
        if verbose:
            p = out[name]
            print(f"[relevance] {name:<5} {len(p):>5} pairs  off-topic={p.label.mean():.2f}  "
                  f"{p.groupby('source').size().to_dict()}  answers left out={dropped}")
    groups = {n: set(p.group_id) for n, p in out.items()}
    if groups["train"] & groups["test"] or groups["train"] & groups["val"] or groups["val"] & groups["test"]:
        raise ValueError("a passage is in more than one split")
    for n, p in out.items():
        if (p.groupby("answer").label.agg(lambda x: (x == 0).sum() - (x == 1).sum()) != 0).any():
            raise ValueError(f"{n}: some answers are not balanced between the classes")
    return out


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


def overlap_scores(df: pd.DataFrame) -> np.ndarray:
    """Baseline: the share of the question's topic words missing from the answer."""
    bl = LexicalOverlapBaseline(mode="morph")
    out = []
    for q, a in zip(df.question, df.answer):
        words = [w for w in bl._tokens(q) if w not in QUESTION_WORDS] or bl._tokens(q)
        have = set(bl._tokens(a))
        out.append(sum(not bl._grounded(w, have) for w in words) / max(1, len(words)))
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
        "auroc": float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else None,
        "threshold": float(t),
    }


def best_threshold(y: np.ndarray, score: np.ndarray) -> float:
    return max(np.unique(score), key=lambda t: metrics(y, score, t)["accuracy"])


def _encode(tok, df: pd.DataFrame, idx, device):
    b = tok(df.question.iloc[idx].tolist(), df.answer.iloc[idx].tolist(), truncation=True,
            max_length=MAX_LENGTH, padding=True, return_tensors="pt")
    return {k: v.to(device) for k, v in b.items()}


@torch.no_grad()
def predict(model, tok, df: pd.DataFrame, device, batch_size: int = 16) -> np.ndarray:
    """P(off-topic) per row, in order."""
    model.eval()
    out = []
    for i in range(0, len(df), batch_size):
        logits = model(**_encode(tok, df, list(range(i, min(i + batch_size, len(df)))), device)).logits
        out.append(torch.softmax(logits.float().cpu(), -1)[:, OFF_TOPIC].numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------


def train(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = resolve_device(args.device)
    run = f"{args.backbone.split('/')[-1]}-relevance-s{args.seed}" + ("-smoke" if args.limit_rows else "")
    splits = load_pairs()
    if args.limit_rows:
        splits = {k: v.head(args.limit_rows) for k, v in splits.items()}
    tok = load_tokenizer(args.backbone)
    longest = max(len(tok(q, a)["input_ids"]) for p in splits.values() for q, a in zip(p.question, p.answer))
    print(f"[relevance] run={run}  device={args.device}  longest input={longest} tokens (limit {MAX_LENGTH})")

    model = AutoModelForSequenceClassification.from_pretrained(
        args.backbone, num_labels=2, id2label={0: "ON_TOPIC", 1: "OFF_TOPIC"}, label2id={"ON_TOPIC": 0, "OFF_TOPIC": 1}
    )
    if args.device == "dml":
        decompose_layernorms(model)
    model.to(device)

    tr, va, te = splits["train"], splits["val"], splits["test"]
    steps = math.ceil(len(tr) / args.batch_size)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.TRAIN.learning_rate, weight_decay=cfg.TRAIN.weight_decay)
    sched = get_linear_schedule_with_warmup(
        optim, int(steps * args.epochs * cfg.TRAIN.warmup_ratio), steps * args.epochs
    )
    rng = np.random.default_rng(args.seed)
    labels = torch.tensor(tr.label.to_numpy())
    best, best_epoch, best_state, history = -1.0, 0, None, []
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order, running = rng.permutation(len(tr)), 0.0
        for i in range(steps):
            idx = order[i * args.batch_size : (i + 1) * args.batch_size]
            logits = model(**_encode(tok, tr, idx, device)).logits
            loss = torch.nn.functional.cross_entropy(logits, labels[idx].to(device))
            loss.backward()
            running += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.TRAIN.max_grad_norm)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            if (i + 1) % 100 == 0:
                done = (epoch - 1) * steps + i + 1
                left = (time.perf_counter() - t0) / done * (args.epochs * steps - done)
                print(f"[relevance]   epoch {epoch} batch {i + 1}/{steps}  loss={running / (i + 1):.4f}  "
                      f"at most {left / 60:.0f} min left", flush=True)
        m = metrics(va.label.to_numpy(), predict(model, tok, va, device), 0.5)
        history.append({"epoch": epoch, "train_loss": running / steps, "val_accuracy": m["accuracy"], "val_auroc": m["auroc"]})
        print(f"[relevance] epoch {epoch}  loss={running / steps:.4f}  val acc={m['accuracy']:.4f}  "
              f"elapsed={time.perf_counter() - t0:.0f}s", flush=True)
        if m["accuracy"] > best:
            best, best_epoch = m["accuracy"], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= cfg.TRAIN.early_stopping_patience:
            print(f"[relevance] early stopping (best was epoch {best_epoch})")
            break
    wall = time.perf_counter() - t0
    model.load_state_dict(best_state)

    t_base = best_threshold(va.label.to_numpy(), overlap_scores(va))
    result = {"run": run, "backbone": args.backbone, "seed": args.seed, "train_seconds": wall, "best_epoch": best_epoch,
              "split_rows": {k: len(v) for k, v in splits.items()}, "history": history}
    sets = {"test": te}
    sets |= {f"test[{s}]": g for s, g in te.groupby("source")}
    if PROBE_CSV.exists():
        sets["probe"] = pd.read_csv(PROBE_CSV)
    print(f"\n{'set':<22}{'system':<14}{'n':>5}{'acc':>8}{'prec':>8}{'rec':>8}{'F1':>8}{'AUROC':>8}")
    for name, d in sets.items():
        y, ps = d.label.to_numpy(), predict(model, tok, d, device)
        both = {"word-overlap": metrics(y, overlap_scores(d), t_base), "model": metrics(y, ps, 0.5)}
        result[name] = both
        for sysname, m in both.items():
            auc = f"{m['auroc']:.3f}" if m["auroc"] is not None else "n/a"
            print(f"{name:<22}{sysname:<14}{m['n']:>5}{m['accuracy']:>8.3f}{m['precision']:>8.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}{auc:>8}")
        if name == "probe":
            result["probe_rows"] = [
                {"kind": k, "question": q, "answer": a, "label": int(l), "p_off_topic": round(float(p), 4)}
                for k, q, a, l, p in zip(d.kind, d.question, d.answer, d.label, ps)
            ]
            for r in result["probe_rows"]:
                ok = "ok   " if (r["p_off_topic"] >= 0.5) == bool(r["label"]) else "WRONG"
                print(f"   {ok} {r['kind']:<14} p={r['p_off_topic']:.3f}  {r['question']} -> {r['answer']}")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / f"{run}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.save_model:
        model.to("cpu").save_pretrained(OUT_DIR / run)
        tok.save_pretrained(OUT_DIR / run)
        print(f"[relevance] model -> {OUT_DIR / run}")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backbone", default=cfg.BACKBONE)
    p.add_argument("--device", default="cpu", help="cpu or dml")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-model", action="store_true")
    p.add_argument("--limit-rows", type=int, default=0, help="code check only, never a result")
    p.add_argument("--data-only", action="store_true", help="build and check the pairs, then stop")
    args = p.parse_args()
    if args.data_only:
        for name, d in load_pairs().items():
            y, sc = d.label.to_numpy(), overlap_scores(d)
            print(name, "word-overlap accuracy at its best threshold:", round(metrics(y, sc, best_threshold(y, sc))["accuracy"], 3))
        return
    train(args)


if __name__ == "__main__":
    main()
