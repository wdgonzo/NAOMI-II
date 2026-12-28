"""How Simple Wikipedia (CC BY-SA) opens: "A corset is a ..." - for every title that is a word of the wordnet, matched to the meaning whose definition it shares most with.   -> tmp/wiki.json {word: [meaning or "", words of the first two sentences]}"""
import json, math, re
from collections import Counter
import pyarrow.parquet as pq
from build_axes import TMP, wordnet_as_named
wn, N = wordnet_as_named(); stem = lambda w, c={}: c.setdefault(w, wn.morphy(w) or w); tok = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*").findall
known = {l.lower() for l in wn.all_lemma_names()}
def bag(s):
    b = {stem(w) for w in tok(N[s].definition().lower())}
    for h in N[s].hypernyms() + N[s].instance_hypernyms(): b |= {l.lower().replace("_", " ") for l in h.lemma_names()}
    return b
df = Counter(w for s in N for w in bag(s)); idf = lambda w: math.log(len(N) / (1 + df[w])); out = {}
t = pq.read_table("/home/claude/sources/simplewiki/simple.parquet", columns=["title", "text"]).to_pydict()
for ti, tx in zip(t["title"], t["text"]):
    w = ti.lower().replace(" ", "_")
    if w not in known or "\n" == tx[:1] or "may refer to" in tx[:200] or "can mean" in tx[:200]: continue
    s2 = " ".join(re.split(r"(?<=[^\s.]{3})[.]\s", tx[:900].split("\n")[0])[:3]); q = Counter(stem(z) for z in tok(s2.lower())); q.pop(w, None)
    S = wn.synsets(w, "n")
    if len(q) < 4 or not S: continue
    v = sorted(((sum(idf(z) for z in bag(s.name()) if z in q and idf(z) > 4), -n, s.name()) for n, s in enumerate(S)), reverse=True)
    out.setdefault(w.replace("_", " "), [v[0][2] if v[0][0] > 5 or len(S) == 1 else "", list(q)])
json.dump(out, open(TMP / "wiki.json", "w")); print(len(out), "openings,", sum(bool(v[0]) for v in out.values()), "matched"); print({w: out.get(w) for w in ("lake", "puddle", "poodle", "bank")})
