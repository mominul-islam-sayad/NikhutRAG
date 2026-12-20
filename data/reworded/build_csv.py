"""Original 4,000 rows + the reworded answers -> data/bangla_plus_reworded.csv, and prove the split did not move."""
import json, re, sys
import pandas as pd
sys.path.insert(0, ".")
from src import config as cfg
from src.data import group_split, load_dataframe
OUT = cfg.DATA_DIR / "bangla_plus_reworded.csv"
old = pd.read_csv(cfg.CSV_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig")
rows = json.load(open("data/reworded/rows.json", encoding="utf-8"))
src = old.drop_duplicates("context").set_index("context")
TYPE = {"entity": "entity_replacement", "contradiction": "contradiction", "fabricated": "fabricated_info"}
new = []
for i, r in enumerate(rows, 1):
    s = src.loc[r["context"]]
    assert s.context_id == r["context_id"] and s.domain == r["domain"]
    bad = [w for w, g in zip(r["words"], r["gold"]) if g]
    year = bool(re.fullmatch(r"[০-৯]{4}", " ".join(bad)))
    kind = "none" if not r["label"] else TYPE.get(r["kind"]) or ("date_error" if year else "number_error")
    # the span as it stands in the answer, not the words joined by spaces
    span = ""
    if bad:
        m = re.search(r"\s*".join(map(re.escape, bad)), r["answer"]); span = m.group(0)
    new.append(dict(id=f"RW_{i:04d}", domain=r["domain"], source_name=s.source_name, source_url=s.source_url, accessed_date=s.accessed_date,
        context_id=r["context_id"], context=r["context"], question=r["question"], answer=r["answer"], label=str(r["label"]), hallucination_type=kind,
        hallucinated_span=span, token_labels=json.dumps([{"token": w, "label": g} for w, g in zip(r["words"], r["gold"])], ensure_ascii=False)))
new = pd.DataFrame(new)[list(old.columns)]
pd.concat([old, new], ignore_index=True).to_csv(OUT, index=False, encoding="utf-8-sig")

a = group_split(load_dataframe(cfg.CSV_PATH, verbose=False)[0], verbose=False)
df, rep = load_dataframe(OUT, verbose=False)
b = group_split(df, verbose=False)
want = {f"RW_{i:04d}": r["split"] for i, r in enumerate(rows, 1)}
for s in ("train", "val", "test"):
    ids = set(b[s].id); was = set(a[s].id); rw = {x for x in ids if x.startswith("RW_")}
    assert ids - rw == was, f"{s}: original rows moved"
    assert all(want[x] == s for x in rw), f"{s}: new row in the wrong split"
    assert set(b[s].context) == set(a[s].context), f"{s}: passages changed"
    print(f"{s:<5} original {len(was)} (unchanged) + reworded {len(rw)} = {len(ids)} | passages {b[s].context.nunique()}")
assert list(b["test"].id) == list(a["test"].id)
print("label problems:", len(rep.label_says_hallucinated_tokens_say_clean), "span mismatches:", len(rep.span_token_mismatch))
print(new.hallucination_type.value_counts().to_dict(), "->", OUT)
