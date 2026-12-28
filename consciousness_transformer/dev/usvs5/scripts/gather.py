"""What open sources say of each word of the wordnet, kept apart by source.   python scripts/gather.py
Sources: AscentKB (Nguyen et al. 2021, CC BY 4.0: web sentences about things), ConceptNet 5.7 (Speer et al. 2017, CC BY-SA 4.0), Wiktionary by way of wiktextract (Ylonen 2022, CC BY-SA).
-> tmp/know.pkl {"ascent": {word: [(relation, what, times)]}, "net": {word: [(relation, out or in, other, weight)]}, "wik": {(word, pos): [{gloss, words, syn, ant, coord, tags}]}}"""
import gzip, json, pickle, re, sys
from collections import defaultdict
from pathlib import Path
import pyarrow.parquet as pq
from read_glosses3 import wordnet_as_named
SRC = Path("/home/claude/sources"); wn, N = wordnet_as_named()
known = {l.lower().replace("_", " ") for l in wn.all_lemma_names()}
A = defaultdict(list)
for f in sorted(SRC.glob("ascent/c*.parquet")):
    t = pq.read_table(f, columns=["arg1", "rel", "arg2", "support"]).to_pydict()
    for a, r, b, n in zip(*(t[c] for c in ("arg1", "rel", "arg2", "support"))):
        if a in known: A[a].append((r[3:], b, n))
print("ascent words", len(A), sum(map(len, A.values())), flush=True)
C = defaultdict(list)
for l in gzip.open(SRC / "conceptnet/conceptnet-assertions-5.7.0.csv.gz", "rt"):
    p = l.split("\t")
    if p[2].startswith("/c/en/") and p[3].startswith("/c/en/") and p[1] not in ("/r/ExternalURL",) and "/r/dbpedia" not in p[1]:
        d = json.loads(p[4])
        if "wordnet" in d.get("dataset", "") : continue                  # that we have ourselves
        a, b = [(q.split("/")[3].replace("_", " "), "/".join(q.split("/")[4:5])) for q in p[2:4]]
        if a[0] in known: C[a[0]].append((p[1][3:], "out", b[0], d["weight"], a[1], "wiktionary" in d.get("dataset", "")))
        if b[0] in known: C[b[0]].append((p[1][3:], "in", a[0], d["weight"], b[1], "wiktionary" in d.get("dataset", "")))
print("net words", len(C), sum(map(len, C.values())), flush=True)
W = defaultdict(list)
for l in open(SRC / "wiktionary/kaikki.org-dictionary-English.jsonl"):
    d = json.loads(l); w = d["word"].lower(); pos = {"noun": "n", "adj": "a", "verb": "v", "adv": "r"}.get(d["pos"])
    if pos and w in known:
        g = lambda o, k: [q["word"].lower() for q in o.get(k, ()) if q.get("word")]
        for s in d.get("senses", ()):
            if s.get("glosses"):
                W[w, pos].append({"gloss": s["glosses"][-1], "of": s["glosses"][0], "links": [q[0].lower() for q in s.get("links", ())], "syn": g(s, "synonyms"), "ant": g(s, "antonyms"), "coord": g(s, "coordinate_terms"), "up": g(s, "hypernyms"), "form": g(s, "form_of") + g(s, "alt_of"), "tags": s.get("tags", ())})
        if W[w, pos]: 
            for k, kk in (("ant", "antonyms"), ("coord", "coordinate_terms"), ("syn", "synonyms")):
                W[w, pos][0].setdefault("word_" + k, []).extend(g(d, kk))
print("wiktionary", len(W), sum(map(len, W.values())), flush=True)
pickle.dump({"ascent": dict(A), "net": dict(C), "wik": dict(W)}, open("../tmp/know.pkl", "wb"), protocol=4)
for w in ("queen", "waitress", "mare", "lake", "puddle"):
    print(w, "| ascent", sorted([(b, n) for r, b, n in A[w] if r == "HasProperty"], key=lambda t: -t[1])[:12], "| net", [(r, o, b) for r, o, b, *_ in sorted(C[w], key=lambda t: -t[3])[:12]], "| wik", [(s["gloss"][:80], s["ant"][:3], s["coord"][:3]) for s in W[w, "n"][:3]], W[w, "n"][0].get("word_coord", [])[:5] if W[w, "n"] else "")
