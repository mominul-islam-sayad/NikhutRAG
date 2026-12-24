"""Choose the passages for the reworded answers: training and validation splits only."""
import json, sys
sys.path.insert(0, ".")
from src.data import load_dataframe, group_split
from src import config as cfg
df, _ = load_dataframe(cfg.CSV_PATH, verbose=False)
sp = group_split(df, verbose=False)
test = set(sp["test"].context)
out = []
for split, want in (("train", 225), ("val", 25)):
    c = sp[split].drop_duplicates("context").copy()
    c["n"] = c.context.str.split().str.len()
    print(split, "passages", len(c), "| 40-95 words:", int(c.n.between(40, 95).sum()))
    c = c[c.n.between(40, 95)].sample(frac=1, random_state=11)
    c["k"] = c.groupby("domain").cumcount()          # round-robin over domains
    c = c.sort_values(["k", "domain"]).head(want)
    assert not set(c.context) & test
    out += [dict(pid=f"{split[0]}{i:03d}", split=split, domain=r.domain, context_id=r.context_id, context=r.context) for i, r in enumerate(c.itertuples())]
json.dump(out, open("data/reworded/passages.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
import collections
print(len(out), collections.Counter(x["domain"] for x in out))
print("total words to read", sum(len(x["context"].split()) for x in out))
