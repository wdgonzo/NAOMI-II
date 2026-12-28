"""USVS 3, a proposal: a meaning is what it is, what its definition says of it, and where it lies between opposites.  -> data/usvs3/

  python scripts/build_usvs3.py [--out data/usvs3] [--hold FILE]     needs data/usvs3/gloss_links.json.gz (scripts/read_glosses3.py)
  python scripts/build_usvs3.py --why own.v.01 about:have.v.01       every way by which that value came about; they add up to it

A dimension is a meaning, or a pair of opposites. Four blocks:
  lex:F    the subject field of the wordnet that it is filed under, one of 45
  anc:X    it is a kind of X           about:X    X is said of it, or it is X            scale:X/Y   +1 is X, -1 is Y
On anc: everything that a thing is a kind of counts whole, however far up. The rest comes from one sum, without anything fitted by a machine:

    up    = 1 + h*KIND + h^2*KIND^2 + ...          a thing has what its kinds have, half as much with every step up
    says  = 1 + (every other link, by its weight) * up
    point = up * says                              -> on about:, and on scale: where the end poles lie at +1 and -1

Links go one way only, from what is described to what it is described with. So a new meaning changes no other point, and a new link changes only
the points that are made with the meaning it was given to, each by a sum that can be printed (``Space3.why``, ``Space3.add``).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
LINKS = ROOT / "data" / "usvs3" / "gloss_links.json.gz"

# How much a link passes on. Chosen on the "dev" half of the outside tests (scripts/check_usvs3.py), one at a time; the log is in the proposal.
WEIGHT = {
    "hyp": 0.5, "similar": 0.5,                         # going up: a kind of, near to the head of its group
    "gloss": 1.0,                                       # shared out over the words of a definition (by the root of their number)
    "deriv": 0.5, "also": 0.5, "ent": 0.6, "cause": 0.6, "attr": 0.2, "domain": 0.5, "mero": 0.4, "part_of": 0.4,
    "self": 1.0, "scale": 1.5, "anc": 0.5, "lex": 0.5,                           # how large the blocks are against about:
    "ant": 1.0,                                         # an opposite is said not to be the other
}
UP = ("hyp", "similar")
SMALL = 0.1                                            # values below this are not stored; ``why`` still adds up what was built

HOLDERS = 5                                             # a meaning is a dimension once so many points are made with it, its own included


def held(name, a, b, share=0.15):
    return hashlib.md5(f"{name}|{a}|{b}".encode()).digest()[0] < 256 * share


def wordnet(hold=False):
    """(ids, {kind: [(from, to)]}, what was held out). Every link of the wordnet by its kind."""
    from read_glosses3 import wordnet_as_named
    from nsm_ct.ground.relations import extract_synset_graph
    wordnet_as_named()
    g = extract_synset_graph()
    S, E = g.sids, {k: [(int(a), int(b)) for a, b in v] for k, v in g.edges.items()}
    out = defaultdict(list)
    if hold:
        for k in ("hyp", "similar", "also", "ant", "ent", "deriv", "mero"):
            keep = []
            for a, b in E[k]:
                (out[k].append((S[a], S[b])) if held(k, S[a], S[b]) else keep.append((a, b)))
            E[k] = keep
    E["domain"] = sorted({(i, g.sidx[d.name()]) for i, s in enumerate(g.all_ss) for d in s.topic_domains() + s.region_domains() + s.usage_domains()})
    E["part_of"] = [(b, a) for a, b in E["mero"]]
    for k in ("deriv", "also"):
        E[k] = sorted({(a, b) for a, b in E[k]} | {(b, a) for a, b in E[k]})
    met = np.array([sum(l.count() for l in s.lemmas()) for s in g.all_ss])
    E["field"] = [s.lexname() for s in g.all_ss]
    return S, E, dict(out), met


def definitions(at):
    out = {}
    with gzip.open(LINKS, "rt") as f:
        for line in f:
            d = json.loads(line)
            out[at[d["of"]]] = d["words"], [(at[t], c, who, i, w) for t, c, who, i, w in d["links"]]
    return out


def joining(lang="en"):
    """Words that only join ("or", "and"), as the language file has them; not those that also turn ("but")."""
    entries = json.loads((ROOT.parent / "quantum_parser" / "lexicons" / f"{lang}.json").read_text(encoding="utf-8"))["entries"]
    return {w for w, e in entries.items() if e.get("tag") == "CCONJ" and not any("NOT" in r["dims"] for r in e.get("readings", ()))}


def in_front(words, links, joins):
    """{place of a word with a meaning: the words that may turn it round}: those from the one before it on, that one included. Counted on the opposites of the
    wordnet, a turning word turns the next word with a meaning and none after it; one that is only joined to that ("light or air") goes with it."""
    out, last, front = {}, 0, ()
    for i in sorted({i for _t, _c, _w, i, _f in links}):
        between = words[last + 1:i] if out else ()
        if not (between and all(w in joins for w in between)):
            front = tuple(words[last:i])
        out[i], last = front, i
    return out


def turners(E, D, joins=()):
    """{word: [times in front of the opposite, times in front of something alike]}: the words that turn round what follows them, counted, not listed.
    "Unfree: NOT free" has the word in front of its own opposite (or a word of that family). In front of a meaning that is near, or a kind above, such a
    word hardly ever stands. Taken are those met 3 times or more in front of an opposite, and there at least twice as often. Works for any language with definitions."""
    fam, front = defaultdict(set), {}
    for a, b in E["deriv"]:
        fam[a].add(b)
    seen = {}
    for name, kinds in (("opposite", ("ant",)), ("alike", ("similar", "also", "hyp"))):
        seen[name] = Counter()
        for x, y in {tuple(sorted(e)) for k in kinds for e in E[k]}:
            for a, b in ((x, y), (y, x)):
                words, links = D.get(a, ((), ()))
                at = [i for t, c, _who, i, _w in links if c >= 0.5 and ({t} | fam[t]) & ({b} | fam[b])]
                if at:
                    if a not in front:
                        front[a] = in_front(words, links, joins)
                    seen[name].update({w for w in front[a][min(at)] if w.isalpha()})
    return {w: [n, seen["alike"][w]] for w, n in seen["opposite"].items() if n >= 3 and n >= 2 * seen["alike"][w]}


def poles(E, S, met):
    """[(name, {meaning: +1 or -1})]: every group of meanings that are opposites of each other is one scale. Scales are never joined. Warm/cool and hot/cold
    stay two, and because warm says "see also: hot" it lies part of the way up hot/cold: that is where degree comes from."""
    of, side, own = {}, {}, []                          # meaning -> its group; -> its side in it
    members = {}
    for a, b in sorted(set(E["ant"]), key=lambda x: (-min(met[x[0]], met[x[1]]), S[x[0]], S[x[1]])):     # the pair most used comes first
        for x in (a, b):
            if x not in of:
                of[x], side[x], members[x] = x, 1, [x]
        i, j = of[a], of[b]
        if i == j:
            if side[a] == side[b]:                      # male, female, androgynous: three that exclude each other do not lie on one line; the last pair gets its own
                own.append({a: 1, b: -1})
        else:
            turn = -side[a] * side[b]
            for x in members[j]:
                of[x], side[x] = i, side[x] * turn
            members[i] += members.pop(j)
    ends = {i: {x: side[x] for x in m} for i, m in enumerate([*members.values()])}
    ends.update({len(ends) + i: e for i, e in enumerate(own)})
    out = []
    for r, e in sorted(ends.items()):
        a = max((x for x in e if e[x] > 0), key=lambda x: (met[x], S[x]))
        b = max((x for x in e if e[x] < 0), key=lambda x: (met[x], S[x]))
        if met[b] > met[a]:
            a, b, e = b, a, {x: -s for x, s in e.items()}
        out.append((f"scale:{S[a]}/{S[b]}", e))
    return out


class Space3:
    """The links, and the points made from them."""

    def __init__(self, S, E, met, W=None, log=print):
        self.W, self.S, self.at = dict(WEIGHT, **(W or {})), list(S), {s: i for i, s in enumerate(S)}
        n = len(S)
        D = definitions(self.at)
        joins = joining()
        self.turners = turners(E, D, joins)
        log(f"words counted to turn round what follows: {len(self.turners)}")
        self._by, self.links = None, []                                  # (from, to, value, kind, where it says so)
        for k in ("hyp", "similar"):
            self.links += [(a, b, self.W[k], k, "wordnet") for a, b in E[k]]
        for k in ("deriv", "also", "ent", "cause", "attr", "domain", "mero", "part_of"):
            deg = Counter(a for a, _b in E[k])
            self.links += [(a, b, self.W[k] / deg[a] ** 0.5, k, "wordnet") for a, b in E[k]]
        for a, (words, links) in D.items():
            total, front = len({i for _t, _c, _w, i, _f in links}), in_front(words, links, joins)
            for t, c, who, i, w in links:
                turned = [w for w in front[i] if w in self.turners]
                self.links.append((a, t, (-1 if turned else 1) * self.W["gloss"] * c / total ** 0.5, "gloss", f"{who}: \"{' '.join([*turned, w])}\""))
        self.fields = list(E["field"])
        self.scales = poles(E, S, met)
        self.opposite = sorted({(a, b) for x, y in E["ant"] for a, b in ((x, y), (y, x))})
        self._make(log)

    def _m(self, keep):
        n = len(self.S)
        L = [(a, b, v) for a, b, v, k, _w in self.links if keep(k)]
        a, b, v = zip(*L)
        return sparse.csr_matrix((v, (a, b)), shape=(n, n))

    def _make(self, log):
        n = len(self.S)
        K = self._m(lambda k: k in UP)
        up = step = sparse.identity(n, format="csr")
        while step.nnz:                                 # ends by itself: nothing is a kind of itself ...
            step = (step @ K).tocsr()
            step.data[np.abs(step.data) < 1e-3] = 0     # ... or where the wordnet has a ring, once it has faded
            step.eliminate_zeros()
            up = up + step
        reach = step = sparse.identity(n, format="csr")
        H = (self._m(lambda k: k == "hyp") > 0).astype(np.float64)
        while step.nnz:                                 # everything that it is a kind of, however far up, counts whole: "is it one of those" is read off here
            step = ((step @ H) > 0).astype(np.float64)
            step = (step - step.multiply(reach > 0)).tocsr()
            step.eliminate_zeros()
            reach = reach + step
        self.kinds = reach.tocsr()
        self.up, links = up.tocsr(), (self._m(lambda k: k not in UP) @ up).tocsr()
        self.points = (self.up @ (self.W["self"] * sparse.identity(n) + links)).tocsr()
        log(f"points: {self.points.nnz / n:.1f} values each before the small ones go")
        cols = sparse.csr_matrix(([s for _n, e in self.scales for s in e.values()], ([x for _n, e in self.scales for x in e], [k for k, (_n, e) in enumerate(self.scales) for _x in e])), shape=(n, len(self.scales)))
        self.lies = (self.points @ cols).tocsr()
        a, b = zip(*self.opposite)
        self.points = (self.points - self.W["ant"] * (self.up @ sparse.csr_matrix((np.ones(len(a)), (a, b)), shape=(n, n)))).tocsr()
        log(f"scales: {len(self.scales)}")

    def stored(self):
        """(names of the dimensions, matrix)"""
        W, S = self.W, self.S
        small = lambda m: m.multiply(abs(m) >= SMALL).tocsr()
        A, K, L = small(self.points), self.kinds, small(self.lies * W["scale"])
        used = lambda m, least: np.flatnonzero(np.asarray((m != 0).sum(0)).ravel() >= least)
        a, k = used(A, HOLDERS), used(K, 2)
        names = sorted(set(self.fields))
        F = sparse.csr_matrix((np.full(len(S), W["lex"]), (np.arange(len(S)), [names.index(f) for f in self.fields])), shape=(len(S), len(names)))
        M = sparse.hstack([F, K[:, k] * W["anc"], A[:, a], L], format="csr")
        return [f"lex:{f}" for f in names] + [f"anc:{S[i]}" for i in k] + [f"about:{S[i]}" for i in a] + [n for n, _e in self.scales], M

    def add(self, links, new=()):
        """New meanings and new links, without building again. ``links``: [(from, kind, to, how sure 0..1, where it says so)], a meaning by its name; a link of kind
        "gloss" with a certainty below 0 says that it is not so; kind "ant" is an opposite. -> {meaning: {dimension: what is added to its value}}.
        By the sum in the head of this file only what is made with ``from`` can change. New links are not shared out over the old ones, or those would move."""
        for s in new:
            if s in self.at:
                raise ValueError(f"{s} has a point already; a meaning that moved is given a new name")
            self.at[s] = len(self.S)
            self.S.append(s)
        n = len(self.S)
        wide = lambda m, cols=n: sparse.csr_matrix((m.data, m.indices, np.concatenate([m.indptr, np.full(n - m.shape[0], m.indptr[-1])])), shape=(n, cols))
        fresh = [self.at[s] for s in new]
        one = sparse.csr_matrix((np.ones(len(fresh)), (fresh, fresh)), shape=(n, n))
        self.up, self.kinds, self.points = wide(self.up) + one, wide(self.kinds) + one, wide(self.points) + one * self.W["self"]
        self.lies = wide(self.lies, len(self.scales))
        change = {self.at[s]: {f"about:{s}": self.W["self"], f"anc:{s}": self.W["anc"]} for s in new}
        def put(name, rows, row, by=1.0):
            m = getattr(self, name)
            d = (rows @ row).tocsr() * by
            setattr(self, name, (m + d).tocsr())
            return d.tocoo()
        for a, kind, b, sure, where in links:
            a, b = self.at[a], self.at[b]
            v = sure * (1.0 if kind == "ant" else self.W[kind])
            if kind == "ant":
                if any({a, b} <= set(e) for _n, e in self.scales):
                    raise ValueError("these are opposites already")
                got = [("points", put("points", self.up[:, a], sparse.csr_matrix(([1.0], ([0], [b])), shape=(1, n)), -self.W["ant"] * v))]
                k, side = next(((k, e[b]) for k, (_n, e) in enumerate(self.scales) if b in e), (None, 0))
                if k is None:                           # the first opposite of that meaning: a new scale, on which it is the plus side
                    k, side = len(self.scales), 1
                    self.scales.append((f"scale:{self.S[b]}/{self.S[a]}", {b: 1}))
                    self.lies = sparse.hstack([self.lies, self.points[:, [b]].multiply(self.points[:, [b]] > 0)], format="csr")
                    got.append(("lies", sparse.coo_matrix(([x for x in self.lies[:, k].toarray().ravel() if x], (np.flatnonzero(self.lies[:, k].toarray().ravel()), np.full(self.lies[:, k].nnz, k))), shape=self.lies.shape)))
                self.scales[k][1][a] = -side
                got.append(("lies", put("lies", self.up[:, a], sparse.csr_matrix(([1.0], ([0], [k])), shape=(1, len(self.scales))), -side)))
            else:
                self.links.append((a, b, v, kind, where))
                rows = self.up[:, a]
                if kind in UP:                          # it has from now on what b has
                    got = [("points", put("points", rows, self.points[b], v)), ("lies", put("lies", rows, self.lies[b], v))]
                    put("up", rows, self.up[b], v)
                    if kind == "hyp" and a >= len(self.fields):         # a new thing is filed where its kind is
                        self.fields.append(self.fields[b])
                        change[a][f"lex:{self.fields[b]}"] = self.W["lex"]
                    if kind == "hyp":
                        more = (self.kinds[:, a] @ self.kinds[b]).tocsr()
                        more = (more - more.multiply(self.kinds > 0)).tocsr()
                        more.eliminate_zeros()
                        self.kinds = (self.kinds + more).tocsr()
                        got.append(("kinds", more.tocoo()))
                else:
                    cols = sparse.csr_matrix(([s for _n, e in self.scales for s in e.values()], ([x for _n, e in self.scales for x in e], [k for k, (_n, e) in enumerate(self.scales) for _x in e])), shape=(n, len(self.scales)))
                    got = [("points", put("points", rows, self.up[b], v)), ("lies", put("lies", rows, self.up[b] @ cols, v))]
            for name, d in got:
                for i, j, x in zip(d.row, d.col, d.data):
                    dim, size = (self.scales[j][0], self.W["scale"]) if name == "lies" else (f"{'anc' if name == 'kinds' else 'about'}:{self.S[j]}", self.W["anc"] if name == "kinds" else 1.0)
                    if x:
                        at = change.setdefault(int(i), {})
                        at[dim] = at.get(dim, 0.0) + float(x) * size
        return {self.S[i]: d for i, d in change.items()}

    def why(self, sense, dim, least=0.0):
        """Every way from the meaning to the dimension: [(value, [link, link, ...])]; the values add up to the point's."""
        kind, _, name = dim.partition(":")
        if kind == "lex":
            return [(self.W["lex"], ["filed under it in the wordnet, or its kind is"])] if self.fields[self.at[sense]] == name else []
        goal = {self.at[name]: 1.0} if kind != "scale" else dict(next(e for n, e in self.scales if n == dim))
        if self._by is None or self._by[0] != len(self.links):
            self._by = len(self.links), defaultdict(list)
            for a, b, v, k, w in self.links:
                self._by[1][a].append((b, v, k, w))
        by = self._by[1]
        ups = lambda x: [(x, 1.0, [])] + [(y, v * v2, [f"{self.S[x]} -{k} {v:.2f}-> {self.S[b]}"] + p) for b, v, k, _w in by[x] if k in UP for y, v2, p in ups(b)]
        out, start = [], ups(self.at[sense])
        if kind == "anc":
            line = min((p for x, _v, p in start if x in goal and all(" -hyp " in q for q in p)), key=len, default=None)
            return [] if line is None else [(self.W["anc"], line or ["itself"])]
        for x, v, p in start:
            if x in goal:
                out.append((v * goal[x] * (self.W["self"]), p or ["itself"]))
            if kind == "about":
                out += [(-v * self.W["ant"], p + [f"{self.S[x]} is the opposite of {self.S[b]} (wordnet)"]) for a, b in self.opposite if a == x and b in goal]
            for b, v2, k, w in by[x]:
                if k not in UP:
                    out += [(v * v2 * v3 * goal[y], p + [f"{self.S[x]} -{k} {v2:+.2f}-> {self.S[b]} ({w})"] + p3) for y, v3, p3 in ups(b) if y in goal]
        size = self.W["scale"] if kind == "scale" else 1.0
        return sorted(((round(v * size, 4), p) for v, p in out if abs(v) >= least), key=lambda x: -abs(x[0]))


def save(space, out):
    """In the form that ``nsm_ct.ground.usvs.load_usvs`` reads, with the named dimensions and closed-class words of the project as they are."""
    from nsm_ct.ground.usvs import USVS, save_usvs, _load_base
    old = _load_base(ROOT / "data" / "usvs")
    axes, M = space.stored()
    M.sort_indices()
    assert old.sense_ids == space.S
    fp = hashlib.sha256(json.dumps(axes).encode() + M.data.astype(np.float32).tobytes()).hexdigest()[:16]
    u = USVS(version="usvs3-proposal", fingerprint=fp, axes=axes, core_words=[], core_coords=np.zeros((0, len(axes)), np.float32), sense_ids=old.sense_ids,
             sense_lemmas=old.sense_lemmas, sense_indptr=M.indptr.astype(np.int64), sense_axis_idx=M.indices.astype(np.int32), sense_axis_val=M.data.astype(np.float32),
             antonyms=old.antonyms, genus=old.genus, meta={"schema": "usvs3-proposal", "weights": space.W, "small": SMALL, "counts": {"axes": len(axes), **Counter(a.split(":")[0] for a in axes)}})
    out = Path(out)
    save_usvs(u, out)
    for f in ("ext_axes.json", "from_definitions.json", "unspoken.json"):
        (out / f).write_bytes((ROOT / "data" / "usvs" / f).read_bytes())
    (out / "how.json").write_text(json.dumps({"weights": space.W, "turners": dict(sorted(space.turners.items(), key=lambda x: -x[1][0]))}, indent=0))
    return u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "usvs3"))
    ap.add_argument("--hold", default="", help="take 15%% of the wordnet's links out, for testing, and write them to this file")
    ap.add_argument("--weight", nargs="*", default=[], help="kind=number")
    ap.add_argument("--why", nargs=2)
    a = ap.parse_args()
    S, E, out, met = wordnet(bool(a.hold))
    sp = Space3(S, E, met, {k: float(v) for k, v in (w.split("=") for w in a.weight)})
    if a.why:
        for v, p in sp.why(*a.why):
            print(f"{v:+.4f}  " + "  ;  ".join(p))
        return
    if a.hold:
        Path(a.hold).write_text(json.dumps(out))
    u = save(sp, a.out)
    print(u.meta["counts"], "values", len(u.sense_axis_idx), "->", a.out)


if __name__ == "__main__":
    main()
