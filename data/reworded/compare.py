"""Old and new models on the 60 long reworded answers (test passages) and the normal test set, baseline beside them.

    python data/reworded/compare.py 42        # one seed, about a minute on the CPU
"""
import json, sys
import pandas as pd
sys.path.insert(0, ".")
from src import config as cfg
from src.baselines import LexicalOverlapBaseline
from src.data import tokenize_answer
from app._loader import analyze, load_bundle

d = pd.read_csv("data/long_check_60.csv", encoding="utf-8-sig", keep_default_na=False)
gold = [json.loads(x) for x in d.gold]
lab = d.label.astype(int).tolist()

def score(name, preds):
    ex = [any(p) for p in preds]
    fa = sum(e and not l for e, l in zip(ex, lab)); hit = sum(bool(e and l) for e, l in zip(ex, lab))
    loc = sum(any(a and b for a, b in zip(g, p)) for g, p, l in zip(gold, preds, lab) if l)
    tp = sum(a and b for g, p in zip(gold, preds) for a, b in zip(g, p))
    flagged = sum(map(sum, preds)); wrong = sum(map(sum, gold))
    print(f"{name:<14} correct answers flagged {fa:>2}/30 | wrong answers caught {hit}/30 (wrong part marked {loc}/30) | word P {tp/max(1,flagged):.2f} R {tp/wrong:.2f} F1 {2*tp/(flagged+wrong):.2f}", flush=True)

bl = LexicalOverlapBaseline(mode="morph")
score("baseline", [[int(x) for x in bl.predict_words(c, tokenize_answer(a))] for c, a in zip(d.context, d.answer)])
for s in sys.argv[1:] or ["42", "43", "44"]:
    for tag, run in (("old", f"banglabert-full-e10-s{s}"), ("new", f"banglabert-full-bangla_plus_reworded-e10-s{s}")):
        if not (cfg.CHECKPOINT_DIR / run / "config.json").exists(): print(f"{tag} seed {s}: no checkpoint yet"); continue
        b = load_bundle(str(cfg.CHECKPOINT_DIR / run))
        score(f"{tag} seed {s}", [[int(x) for x in analyze(b, q, c, a, threshold=0.5, with_baseline=False)["word_labels"]] for q, c, a in zip(d.question, d.context, d.answer)])
        t = json.load(open(cfg.METRICS_DIR / f"{run}.json", encoding="utf-8"))["test"]
        e, w = t["example_level"], t["word_level"]
        print(f"{'':<14} normal test set: example P {e['precision']:.3f} R {e['recall']:.3f} F1 {e['f1']:.3f} | word F1 {w['f1']:.3f}")
