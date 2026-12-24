"""Check the batches: one slot each, clean word boundaries, both versions readable by the loader."""
import collections, glob, json, re, sys
sys.path.insert(0, ".")
from src.data import tokenize_answer
P = {x["pid"]: x for x in json.load(open("data/reworded/passages.json", encoding="utf-8"))}
KIND = {"n": "number_date", "e": "entity", "c": "contradiction", "f": "fabricated"}
BN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
def rows():
    for f in sorted(glob.glob("data/reworded/batch_*.txt")):
        for ln, line in enumerate(open(f, encoding="utf-8").read().strip().split("\n"), 1):
            yield f, ln, line
out, bad, seen = [], [], set()
for f, ln, line in rows():
    try:
        head, q, t = [x.strip() for x in line.split(" # ")]
        pid, k = head.split()
        pre, right, wrong, post = re.fullmatch(r"(.*)\{(.*?)\|(.*?)\}(.*)", t).groups()
        assert "{" not in pre + post and right != wrong and wrong and pid in P and k in KIND and (right or k == "f")
        assert (pid, t) not in seen; seen.add((pid, t))
        for lab, mid in ((0, right), (1, wrong)):
            p, s = (pre, post) if mid else (pre.rstrip(), "")
            a, b, c = (tokenize_answer(x) for x in (p, mid, s))
            full = p + mid + s
            assert a + b + c == tokenize_answer(full), "word boundary"
            out.append(dict(pid=pid, n=f"{f[-6:-4]}-{ln}", split=P[pid]["split"], domain=P[pid]["domain"], context_id=P[pid]["context_id"], kind=KIND[k], question=q, context=P[pid]["context"], answer=full, label=lab, words=a + b + c, gold=[0] * len(a) + [lab] * len(b) + [0] * len(c)))
        # Numbers in the correct version that the passage does not contain: read these by eye.
        nums = set(re.findall(r"\d+", (pre + right + post).translate(BN))) - set(re.findall(r"\d+", P[pid]["context"].translate(BN).replace(",", "")))
        if nums and "-q" not in sys.argv: print("  look:", pid, sorted(nums), pre[-25:], "{", right, "}")
    except Exception as e:
        bad.append((f[-12:], ln, repr(e), line[:80]))
for b in bad: print("BAD", b)
per = collections.Counter(x["pid"] for x in out)
print(f"answers {len(out)} | passages {len(per)} | not 4 per passage: {[p for p, c in per.items() if c != 4]} | bad {len(bad)}")
print("kinds", dict(collections.Counter(x["kind"] for x in out if x["label"])), "| sentences", dict(sorted(collections.Counter(x["answer"].count("।") for x in out).items())))
json.dump(out, open("data/reworded/rows.json", "w", encoding="utf-8"), ensure_ascii=False)
