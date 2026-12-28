"""Which meaning of Wiktionary is which of the wordnet, then what its definition says, read by the project's reader.   python scripts/match_wik.py match | read K/N
Matched when each is the other's best by the rare words they share (definition, links, synonyms, the kinds above), or when the word has one meaning in both."""
import json, math, pickle, re, sys
from collections import Counter, defaultdict
from read_glosses3 import wordnet_as_named
wn, N = wordnet_as_named(); S = sorted(N); at = {s: i for i, s in enumerate(S)}; tok = re.compile(r"[^\W\d_]+").findall
stem = lambda w, c={}: c.setdefault(w, wn.morphy(w) or w)
def match():
    K = pickle.load(open("../tmp/know.pkl", "rb"))["wik"]
    bag = {}
    for s in S:
        n = N[s]; b = Counter({stem(w): 1. for w in tok(n.definition().lower())})
        for l in n.lemma_names(): b[l.lower().replace("_", " ")] += 1.
        h = n.hypernyms() + n.instance_hypernyms()
        for y in h + [z for y in h for z in y.hypernyms()]:
            for l in y.lemma_names(): b[stem(l.lower().replace("_", " "))] += .7
        for y in n.hyponyms()[:40] + n.similar_tos():
            for l in y.lemma_names(): b[l.lower().replace("_", " ")] += .3
        bag[s] = b
    df = Counter(w for b in bag.values() for w in b); idf = lambda w: math.log(len(bag) / (1 + df[w])) if w in df else 8.
    out, st = {}, Counter()
    for (w, pos), ss in K.items():
        T = [s.name() for s in wn.synsets(w.replace(" ", "_")) if (s.pos() if s.pos() != "s" else "a") == pos and s.name() in bag]
        if not T or not ss: continue
        U = []
        for n, s in enumerate(ss[:25]):
            b = Counter({stem(z): 1. for z in tok(s["gloss"].lower())})
            for z in s["links"] + s["syn"] + s["up"]: b[stem(z)] += .7
            b.pop(w, None); U.append((n, b))
        def cos(a, b):
            f = lambda c: math.sqrt(sum((v * idf(q)) ** 2 for q, v in c.items() if q != w)) or 1
            return sum(v * b[q] * idf(q) ** 2 for q, v in a.items() if q in b and q != w) / f(a) / f(b)
        M = {(t, n): cos(bag[t], b) + .03 * (T.index(t) == 0 and n == 0) for t in T for n, b in U}
        for t in T:
            n = max((M[t, n], -n) for n, _b in U); v, n = n[0], -n[1]
            back = max(T, key=lambda q: M[q, n])
            if back == t and v > .08 or len(T) == 1 and len(ss) == 1:
                out[t + "|" + w] = (n, round(v, 3)); st[pos] += 1
    print("matched", st, "of", len(S)); pickle.dump(out, open("../tmp/wikmatch.pkl", "wb"))
    for q in ("queen.n.01|queen", "queen.n.02|queen", "mare.n.01|mare", "lake.n.01|lake", "puddle.n.01|puddle", "puddle.n.02|puddle", "puddle.n.03|puddle", "waiter.n.01|waiter", "lead.n.02|lead", "tiger.n.02|tiger", "bank.n.01|bank", "bank.n.02|bank"):
        if q in out: t, w = q.split("|"); print(q, out[q], N[t].definition()[:60], "<>", K[w, "n"][out[q][0]]["gloss"][:90])
def readall(part):
    import torch
    from read_said import read, Reader, SIZE
    k, n = map(int, part.split("/")); torch.set_num_threads(1); K = pickle.load(open("../tmp/know.pkl", "rb"))["wik"]; M = pickle.load(open("../tmp/wikmatch.pkl", "rb")); rows = []
    for q, (i, v) in sorted(M.items()):
        t, w = q.split("|")
        if N[t].pos() == "n":
            g = re.split(r"(?<=[^\s.]{3})[.;]\s", re.sub(r"\([^)]*\)", "", K[w, "n"][i]["gloss"]) + " ")[0].strip()
            if 3 < len(g) < 300: rows.append(((t, w), g))
    rows = rows[k::n]; rows.sort(key=lambda r: len(r[1])); print(len(rows), flush=True); enc = Reader("en", use_parser=False)._get_encoder()
    with open(f"../tmp/rw{k}.jsonl", "w") as f:
        for a in range(0, len(rows), SIZE):
            for (t, w), words, tag, lemma, head in read(enc, rows[a:a + SIZE]):
                up, todo = set(), [N[t]]
                for y in todo:
                    for h in y.hypernyms() + y.instance_hypernyms():
                        if h.name() not in up: up.add(h.name()); up.update(l.lower() for l in h.lemma_names()); todo.append(N[h.name()])
                top = [i for i, (h, _r, _p) in head.items() if h < 0 and tag[i] in ("NOUN", "PROPN")]; c = top[:1] or [i for i in range(len(words)) if tag[i] == "NOUN" and lemma[i].lower() in up][:1]
                if not c: continue
                kids = defaultdict(list)
                for i, (h, r, _p) in head.items(): kids[h].append((i, r))
                road, todo = {c[0]: ()}, [c[0]]
                for i in todo:
                    if len(road[i]) >= 3: continue
                    for j, r in kids.get(i, ()):
                        if j not in road: road[j] = road[i] + (r + "/down",); todo.append(j)
                f.write(json.dumps({"x": t, "w": w, "kind": lemma[c[0]].lower(), "on": [[words[i].lower(), lemma[i].lower(), tag[i], " ".join(p)] for i, p in road.items() if p]}) + "\n")
if __name__ == "__main__":
    match() if sys.argv[1] == "match" else readall(sys.argv[2])
