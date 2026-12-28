"""One set of tests for any build of USVS, old or new, treated alike.

  python scripts/check_usvs3.py data/usvs [--tests DIR] [--part dev|test] [--held FILE] [--json OUT]

Closeness is the cosine with every dimension weighted by how rare it is (log of senses / holders), as in vec_check.py.
What each test is worth is said beside it: "outside" = the source of the test went into neither build (VerbNet, ratings by people, the word2vec
question list); "built in" = the relation was used to build, so a good figure shows only that it can be read off again; "held" = the links were
taken out of the wordnet before the build (``build_usvs3.py --hold``), and are asked for here.
``--part``: every outside pair belongs to one of two halves by the hash of its words. Weights were chosen on "dev"; "test" is what is reported."""
import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]


def half(*words):
    return "dev" if hashlib.md5("|".join(sorted(words)).encode()).digest()[0] % 2 else "test"


class Space:
    """The meanings of one build as rows, every dimension weighted."""

    def __init__(self, folder):
        from nsm_ct.ground.usvs import load_usvs
        u = load_usvs(folder)
        n = len(u.sense_ids)
        m = sparse.csr_matrix((u.sense_axis_val.astype(np.float64), u.sense_axis_idx, u.sense_indptr), shape=(n, len(u.axes)))
        df = np.bincount(u.sense_axis_idx, minlength=len(u.axes))
        self.u, self.w = u, np.log((n + 1) / (df + 1))
        self.m = (m @ sparse.diags(self.w)).tocsr()
        self.at = u._sense_index
        self.size = np.sqrt(np.asarray(self.m.multiply(self.m).sum(1)).ravel())
        self.unit = (sparse.diags(1 / np.maximum(self.size, 1e-9)) @ self.m).tocsr()
        self.kinds = np.array([a.startswith("anc:") for a in u.axes])

    def rows(self, senses):
        return self.unit[[self.at[s] for s in senses]]

    def close(self, a, b):
        return np.asarray(self.rows(a).multiply(self.rows(b)).sum(1)).ravel()

    def within(self, a, b):
        """How much of what b says (its values above nought) a says too."""
        A, B = self.m[[self.at[s] for s in a]], self.m[[self.at[s] for s in b]]
        B = B.multiply(B > 0)
        return np.asarray(B.multiply(A > 0).sum(1)).ravel() / np.maximum(np.asarray(B.sum(1)).ravel(), 1e-9)

    def held(self, a, b):
        """The same, by strength: a value that b has and a has only weaker counts for as much as a has of it."""
        A, B = (self.m[[self.at[s] for s in x]] for x in (a, b))
        A, B = A.multiply(A > 0).tocsr(), B.multiply(B > 0).tocsr()
        return np.asarray(A.minimum(B).sum(1)).ravel() / np.maximum(np.asarray(B.sum(1)).ravel(), 1e-9)

    def strongest(self, xs, ys):
        """Of all meanings of two words, the pair that has most to do with each other, for or against."""
        c = (self.rows(xs) @ self.rows(ys).T).toarray()
        i, j = np.unravel_index(abs(c).argmax(), c.shape)
        return float(c[i, j]), xs[i], ys[j]

    def compare(self, say, wn, T, part, S, pick, syn):
        """Whether two words exclude each other (below 0), go together, or leave each other open, seen from where they lie and nothing else."""
        files = {"adjective": "a", "noun": "n", "verb": "v"}
        ids = lambda w, tag: [s.name() for s in wn.synsets(w, tag) if s.name() in self.at]
        for word, tag in files.items():
            got = defaultdict(list)
            for f in (("train",) if part == "dev" else ("val", "test")):
                for l in (T / "AntSynNET/dataset" / f"{word}-pairs.{f}").read_text().splitlines():
                    x, y, opposite = l.split()
                    sx, sy = ids(x, tag), ids(y, tag)
                    if not sx or not sy or set(sx) & set(sy):
                        continue                        # the same meaning: nothing to ask
                    named = {q.synset().name() for s in sx for m in syn[s].lemmas() for q in m.antonyms()} & set(sy)
                    got["same" if opposite == "0" else "listed" if named else "unlisted"].append(self.strongest(sx, sy)[0])
            pool = [s for s in S if s.split(".")[-2] in ("as" if tag == "a" else tag)]
            two = self.close(pick(pool, 3000), pick(pool, 3000))
            c = {k: np.array(v) for k, v in got.items()}
            say(f"compare: {word}s, opposites listed in the wordnet ({len(c['listed'])}), below 0", round(float((c["listed"] < 0).mean()), 3))
            say(f"compare: {word}s, opposites NOT listed there ({len(c['unlisted'])}), below 0 / nothing / above", [round(float(z), 3) for z in ((c["unlisted"] < -.02).mean(), (abs(c["unlisted"]) <= .02).mean(), (c["unlisted"] > .02).mean())])
            say(f"compare: {word}s, alike in meaning ({len(c['same'])}), wrongly below 0", round(float((c["same"] < 0).mean()), 3))
            say(f"compare: {word}s, any two, wrongly below -.02", round(float((two < -.02).mean()), 3))
        # degree: words that people put in order from weak to strong (the data of Cocos and others 2018, de Melo and Bansal 2013, Wilkinson and Oates 2016)
        scale = np.array([i for i, x in enumerate(self.u.axes) if x.startswith("scale:")])
        M = sparse.csr_matrix((self.u.sense_axis_val.astype(float), self.u.sense_axis_idx, self.u.sense_indptr), shape=self.m.shape)[:, scale]
        for name in ("demelo", "wilkinson", "crowd"):
            right = wrong = tie = none = often = 0
            for f in sorted((T / "scalar-adj/globalorder/data" / name / "gold_rankings").glob("*.rankings")):
                rows = [(float(l.split("\t")[0]), w) for l in f.read_text().splitlines() if "\t" in l for w in re.split(r"[,|]+\s*", l.split("\t")[1].strip())]
                for r1, w1 in rows:
                    for r2, w2 in rows:
                        a, b = ids(w1, "a"), ids(w2, "a")
                        if r1 >= r2 or not a or not b:
                            continue
                        _c, a, b = self.strongest(a, b)
                        p, q = (M[self.at[z]].toarray().ravel() for z in (a, b))
                        k = int(np.where(p * q > 0, abs(p) + abs(q), 0).argmax())
                        if p[k] * q[k] <= 0:
                            none += 1
                        elif abs(abs(p[k]) - abs(q[k])) < 1e-3:
                            tie += 1
                        else:
                            right += abs(q[k]) > abs(p[k]); wrong += abs(q[k]) < abs(p[k])
            say(f"compare: degree, {name}: stronger lies further out / less far / as far / no common scale", [int(right), int(wrong), tie, none])
        # kinds: told "dog", asked "animal" holds; told "animal", asked "dog" is open
        N = [s for s in S if s.split(".")[-2] == "n"]
        low = [(s, h.name()) for s in pick(N, 1500) for h in syn[s].hypernyms()[:1] if h.name() in self.at]
        d, u = zip(*low)
        say("compare: told the narrower thing, the wider is in it (whole / half of it)", [round(float((self.within(d, u) > .95).mean()), 3), round(float((self.within(d, u) > .5).mean()), 3)])
        say("compare: told the wider thing, the narrower is wrongly in it (whole / half)", [round(float((self.within(u, d) > .95).mean()), 3), round(float((self.within(u, d) > .5).mean()), 3)])
        for x, y in (("dark", "bright"), ("big", "small"), ("large", "little"), ("hot", "cold"), ("warm", "cold"), ("warm", "hot"), ("cool", "cold"), ("open", "shut"), ("happy", "sad"), ("rich", "poor"), ("empty", "full"), ("alive", "dead"), ("wet", "dry"), ("clean", "dirty"), ("loud", "quiet"), ("big", "red")):
            v, p, q = self.strongest(ids(x, "a"), ids(y, "a"))
            say(f"  told {x}, asked {y} ({p}, {q})", round(v, 2))


def auc(yes, no):
    yes, no = np.asarray(yes), np.sort(no)
    return float((np.searchsorted(no, yes, "left") + np.searchsorted(no, yes, "right")).mean() / 2 / len(no))


def usual():
    """Meanings that people use: those that a word of the word store has, met more than 5 times. Kept, for it takes a while."""
    from naomi.blend import sayable
    from naomi.words import GIVEN
    said, often = sayable("en").called, GIVEN.of("en").in_text()
    return {s: [list(w) for w in ws] for s, ws in said.items() if "." in s and s.split(".")[-2] in "nvasr" and not s.startswith("fn.") and max(often.get(w, 0) for w, _t, _n in ws) > 5}


def verbnet(folder):
    """[(class, [senses])], every class and subclass with the wordnet senses that VerbNet names for its verbs."""
    from nltk.corpus import wordnet as wn
    import xml.etree.ElementTree as ET
    out = []
    for f in sorted(Path(folder).glob("*.xml")):
        top = ET.parse(f).getroot()
        for c in [top, *top.iter("VNSUBCLASS")]:
            got = set()
            for m in c.findall("./MEMBERS/MEMBER"):
                for k in re.findall(r"[^\s?]+%2:\d+:\d+", m.get("wn", "")):
                    try:
                        got.add(wn.lemma_from_key(k + "::").synset().name())
                    except Exception:           # a key of another version of the wordnet
                        pass
            if len(got) > 1:
                out.append((c.get("ID"), sorted(got)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--tests", default="/tmp/res")
    ap.add_argument("--part", default="test", choices=("dev", "test"))
    ap.add_argument("--held", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--usual", default="/tmp/w/usual.json")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    from read_glosses3 import wordnet_as_named
    wn, syn = wordnet_as_named()
    keep = Path(a.usual)
    if not keep.exists():
        keep.write_text(json.dumps(usual()))
    said = json.loads(keep.read_text())
    X, T, R = Space(a.folder), Path(a.tests), {}
    S = [s for s in said if s in X.at and s in syn]
    by = {p: [s for s in S if s.split(".")[-2] in p] for p in ("n", "v", "as", "r")}
    rng = np.random.default_rng(0)
    pick = lambda pool, n: [pool[i] for i in rng.integers(len(pool), size=n)]
    say = lambda k, v: (R.__setitem__(k, v), print(f"{k:58s} {v}", flush=True))
    nnz = np.diff(X.u.sense_indptr)[:X.u.n_base_axes and len(X.u.sense_ids)]
    say("size: dimensions", len(X.u.axes))
    say("size: values in a meaning, half have fewer / mean", [int(np.median(nnz)), round(float(nnz.mean()), 1)])

    # ---------------------------------------------------------------- outside
    V = set(by["v"])
    pairs, same = set(), defaultdict(set)
    for c, ss in verbnet(T / "vn" / "verbnet3"):
        ss = [s for s in ss if s in V]
        for s in ss:
            same[s] |= set(ss)
        if len(ss) <= 40:                       # a big class would drown the small ones
            pairs |= {(x, y) for x in ss for y in ss if x < y and half(x, y) == a.part}
    pairs = sorted(pairs)
    P1, P2 = zip(*pairs)
    known = sorted(same)
    N1, N2 = pick(known, 20000), pick(known, 20000)
    N = [(x, y) for x, y in zip(N1, N2) if y not in same[x]]
    say("outside: verbs of one VerbNet class against any two (area)", round(auc(X.close(P1, P2), X.close(*zip(*N))), 3))
    # near ones in the wordnet that VerbNet keeps apart: is it more than the wordnet's own tree?
    hard = [(x, y.name()) for x in known for h in syn[x].hypernyms() for y in h.hyponyms() if y.name() in same and y.name() not in same[x] and x < y.name()]
    far = [(x, y) for x, y in pairs if not set(syn[x].hypernyms()) & set(syn[y].hypernyms())]
    say("outside: ... whose wordnet parents differ, against any two", round(auc(X.close(*zip(*far)), X.close(*zip(*N))), 3))
    say("outside: ... against sisters that VerbNet keeps apart", round(auc(X.close(P1, P2), X.close(*zip(*hard))), 3))
    say("outside: verb pairs with nothing in common (share)", round(float((np.abs(X.close(P1, P2)) < .02).mean()), 3))

    pos = {"N": "n", "V": "v", "A": "a", "ALL": None}
    def rated(name, tag=None, tagged=False):
        rows = [l.split() for l in (T / "ewv/data/word-sim" / name).read_text().splitlines() if l.strip()]
        rows = [(x, y, float(r)) for x, y, r, *_ in rows if half(x, y) == a.part]
        first, best, gold = [], [], []
        for x, y, r in rows:
            sx, sy = ([s.name() for s in wn.synsets(w, tag) if s.name() in X.at] for w in (x, y))
            if tag is None and sx and sy:       # words rated without a part of speech
                sx = sorted(sx, key=lambda s: -max(l.count() for l in syn[s].lemmas() if l.name().lower() == x.lower()) if any(l.name().lower() == x.lower() for l in syn[s].lemmas()) else 0)
                sy = sorted(sy, key=lambda s: -max(l.count() for l in syn[s].lemmas() if l.name().lower() == y.lower()) if any(l.name().lower() == y.lower() for l in syn[s].lemmas()) else 0)
            if not sx or not sy:
                continue
            c = (X.rows(sx) @ X.rows(sy).T).toarray()
            first.append(c[0, 0]), best.append(c.max()), gold.append(r)
        return round(float(spearmanr(first, gold)[0]), 3), round(float(spearmanr(best, gold)[0]), 3), len(gold)
    for name, tag in (("EN-SimVerb-3500.txt", "v"), ("EN-SIMLEX-999.txt", None), ("EN-WS-353-SIM.txt", None), ("EN-WS-353-REL.txt", None), ("EN-MEN-TR-3k.txt", None)):
        say(f"outside: as people rate it, {name[3:-4]} (first senses, best, n)", rated(name, tag))

    # questions "man is to king as woman is to ?" of the word2vec list, family part; all of it, nothing was chosen by it
    lines = (T / "questions-words.txt").read_text().splitlines()
    fam = lines[lines.index(": family") + 1: lines.index(": gram1-adjective-to-adverb")]
    U = X.rows(S)
    nouns = [i for i, s in enumerate(S) if s.split(".")[-2] == "n"]
    Un = U[nouns]
    Sn = [S[i] for i in nouns]
    names = [{w[0] for w in said[s]} for s in Sn]
    def one(w):
        s = [x.name() for x in wn.synsets(w, "n") if x.name() in X.at]
        return s[0] if s else None
    def ask(q, skip, k=5):
        d = np.asarray(Un @ q).ravel()
        return [i for i in np.argsort(-d)[:k + 60] if not names[i] & skip][:k]
    ok = {"A-B+C": [0, 0], "only C (shortcut)": [0, 0], "only A (shortcut)": [0, 0]}
    seen, wrong = 0, []
    for l in fam:
        m, k, w, want = l.split()               # boy girl brother sister: girl - boy + brother
        z = [one(x) for x in (m, k, w)]
        if None in z or not any(want in n for n in names):
            continue
        seen += 1
        Rw = X.rows(z).toarray()
        for how, q in (("A-B+C", Rw[1] - Rw[0] + Rw[2]), ("only C (shortcut)", Rw[2]), ("only A (shortcut)", Rw[1])):
            top = ask(q, {m, k, w})
            ok[how][0] += want in names[top[0]]
            ok[how][1] += any(want in names[i] for i in top)
            if how == "A-B+C" and want not in names[top[0]]:
                wrong.append((f"{k}-{m}+{w}", want, sorted(names[top[0]])[0]))
    for how, (t1, t5) in ok.items():
        say(f"outside: family questions, {how} (first, in five) of {seen}", [round(t1 / seen, 3), round(t5 / seen, 3)])
    R["wrong"] = wrong[::max(1, len(wrong) // 12)][:12]

    # ---------------------------------------------------------------- told one, asked the other: from the two points alone
    X.compare(say, wn, T, a.part, S, pick, syn)

    # ---------------------------------------------------------------- held out
    if a.held:
        held = json.loads(Path(a.held).read_text())
        rev = {"hyp": "n v", "ant": "a s n v r", "similar": "s", "also": "a v", "ent": "v", "deriv": "n v a", "mero": "n"}
        for k, tags in rev.items():
            E = [(x, y) for x, y in held.get(k, ()) if x in X.at and y in X.at and x.split(".")[-2] in tags.split()]
            if len(E) < 25:
                continue
            for tag in (("n", "v") if k == "hyp" else ("",)):
                F = [e for e in E if not tag or e[0].split(".")[-2] == tag]
                x, y = zip(*F)
                z = [y[i] for i in rng.permutation(len(y))]
                c = X.close(x, y)
                if k == "ant":
                    say(f"held: opposites of {len(F)}: share below 0 / above any two", [round(float((c < 0).mean()), 3), round(auc(c, X.close(x, z)), 3)])
                    continue
                say(f"held: {k} {tag} ({len(F)}): area, close" + (" / within" if k == "hyp" else ""), [round(auc(c, X.close(x, z)), 3)] + ([round(auc(X.within(x, y), X.within(x, z)), 3)] if k == "hyp" else []))

    # ---------------------------------------------------------------- built in
    SS = set(S)
    A = sorted({(s, l.antonyms()[0].synset().name()) for s in S for l in syn[s].lemmas() if l.antonyms()} & {(s, t) for s in S for l in syn[s].lemmas() for t in [q.synset().name() for q in l.antonyms()] if t in SS})
    c = X.close(*zip(*A))
    say(f"built in: opposites below 0, of {len(A)} / median", [round(float((c < 0).mean()), 3), round(float(np.median(c)), 2)])
    up = {}
    def above(s):
        if s not in up:
            up[s] = {h.name(): d for h, d in syn[s]._shortest_hypernym_paths(False).items() if h.name() != s} if s.split(".")[-2] in "nv" else {}
        return up[s]
    for tag in ("n", "v"):
        hit, strong = defaultdict(lambda: [0, 0, 0]), []
        for s in pick(by[tag], 1500):
            ups = [(h, d) for h, d in above(s).items() if h in SS]
            if not ups:
                continue
            h, d = ups[rng.integers(len(ups))]
            others = [o for o in pick(by[tag], 14) if h not in above(o) and o != h]
            if len(others) < 8:
                continue
            w, c = X.within([s] + others, [h] * (len(others) + 1)), X.close([s] + others, [h] * (len(others) + 1))
            z = X.held([s] + others, [h] * (len(others) + 1))
            strong.append((z[0] > z[1:].max(), z[0], z[1:].max()))
            for key in (min(d, 4), "all"):
                hit[key][0] += 1; hit[key][1] += w[0] > w[1:].max(); hit[key][2] += c[0] > c[1:].max()
        say(f"built in: which of 15 is a .. ({'things' if tag == 'n' else 'doings'}), within / close", {str(k): [round(v[1] / v[0], 2), round(v[2] / v[0], 2), v[0]] for k, v in sorted(hit.items(), key=lambda x: str(x[0]))})
        say(f"built in: ... by strength: right / held of the right one / of the best wrong one ({tag})", [round(float(q), 3) for q in np.mean(strong, 0)])
    # sums: found again among ALL usual words of its kind, not 15
    adj, An, k2 = by["as"], X.rows(by["as"]), 300
    a1, n1 = pick(adj, k2), pick(Sn, k2)
    M = lambda L: X.m[[X.at[s] for s in L]]
    Q = (M(a1) + M(n1)).toarray()
    both = sum(adj[int(i)] == x and Sn[int(j)] == y for i, j, x, y in zip((An @ Q.T).argmax(0), (Un @ Q.T).argmax(0), a1, n1))
    say("sums: 'red ball', both first among all usual words", round(both / k2, 3))
    a2 = pick(adj, k2)
    Q = (M(a1) + M(a2) + M(n1)).toarray()
    top = np.argsort(-(An @ Q.T), axis=0)[:2].T
    say("sums: 'big red ball', all three", round(sum({x, z} == {adj[i] for i in t} and Sn[int(j)] == y for t, j, x, z, y in zip(top, (Un @ Q.T).argmax(0), a1, a2, n1)) / k2, 3))
    q = X.unit[[X.at[s] for s in S]]
    same_ = 0
    for i in range(0, len(S), 1500):
        same_ += int(((q[i:i + 1500] @ q.T) > 0.999).sum()) - len(S[i:i + 1500])
    say("usual meanings that lie on the same spot (pairs)", same_ // 2)
    for x, y in (("have.v.01", "own.v.01"), ("have.v.01", "possess.v.01"), ("have.v.01", "hold.v.02"), ("sad.a.01", "unhappy.a.01"), ("car.n.01", "truck.n.01"), ("dog.n.01", "animal.n.01"), ("dog.n.01", "pet.n.01"), ("dog.n.01", "hammer.n.02"), ("rose.n.01", "plant.n.02"), ("king.n.01", "queen.n.02"), ("buy.v.01", "sell.v.01"), ("hot.a.01", "cold.a.01")):
        say(f"  {x} {y}: close, within", [round(float(X.close([x], [y])[0]), 2), round(float(X.within([x], [y])[0]), 2)])
    if a.json:
        Path(a.json).write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
