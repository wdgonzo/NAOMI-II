"""USVS 4, a proposal: a meaning is the sum of its parts, and the same part is the same dimension in every word.   -> data/usvs4/

  python scripts/build_usvs4.py [--out data/usvs4]        needs data/usvs3/gloss_links.json.gz
  python scripts/build_usvs4.py --why queen.n.02          its parts, each with the way that leads to it

A dimension is a meaning (or a pair of opposites, one at +1 and the other at -1). What a meaning is made of:
  what it is a kind of; what its definition says that it IS (a queen is female, sovereign, a ruler); less strongly, what the rest of the definition speaks of (a beach: sand, sea); and its relatives by word (teacher: teach).
  Each part brings its own parts along. What holds of a kind holds in full of all that is of that kind, so its own kinds do not fade: whatever "animal" is made of, "dog" is made of. By every other link, and from there on by "a kind of" too (``kind``), the parts come along weaker. A part counts once, by the shortest way to it, so every value has exactly one way that explains it.
  Of its own it has a dimension only as strong as it takes to tell it from others that are made of the same (``OWN``); a word that is not made of anything has nothing else and counts whole.

Then king - man + woman comes out at queen because "male" and "female" are one and the same dimension wherever they occur.

Which words of a definition say what a thing IS is counted, not listed: in every definition the kind that the thing belongs to is looked for; words that hardly ever stand before it ("of", "who", "that") close that part."""
from __future__ import annotations

import argparse, heapq, json, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

SET = dict(kind=0.9, is_=0.9, about=0.12, deriv=0.1, similar=0.8, cause=0.6, ent=0.4, attr=0.3, own=0.1, small=0.1, doing=0.1, said=0.4, alike=1)


def closers(E, D):
    """{word: (times before the kind, times after it)}: words that close what a definition says that a thing is."""
    up = defaultdict(set)
    for a, b in E["hyp"]:
        up[a].add(b)
    def above(x):
        out, todo = set(), [x]
        while todo:
            for y in up[todo.pop()]:
                if y not in out:
                    out.add(y), todo.append(y)
        return out
    n = defaultdict(lambda: [0, 0])
    for x, (words, links) in D.items():
        at = {i for _t, _c, _w, i, _f in links}
        kinds = above(x)
        here = [i for t, _c, _w, i, _f in links if t in kinds]
        if here:
            for i, w in enumerate(words):
                if i not in at:
                    n[w][i > min(here)] += 1
    return {w: tuple(c) for w, c in n.items() if sum(c) >= 50 and c[1] >= 4 * c[0]}


class Parts:
    def __init__(self, **kw):
        from build_usvs3 import definitions, joining, turners, wordnet, in_front
        self.set = {**SET, **kw}
        S, E, _out, met = wordnet()
        self.S, self.E, self.met = S, E, met
        self.at = {s: i for i, s in enumerate(S)}
        self.D = definitions(self.at)
        joins = joining()
        self.close, self.turn, self.front = closers(E, self.D), turners(E, self.D, joins), (lambda w, l: in_front(w, l, joins))
        self.links()

    def links(self):
        """[{part: (how much, by what, whether its own parts come along)}] of every meaning. The parts of a thing or a doing come along; a quality (male, young, hot) is a part and has none: qualities are what
        the rest is made of. What is spoken of brings its parts too, weakly. A relative by word is a part by itself."""
        s, P = self.set, [dict() for _ in self.S]
        thing = [x.split(".")[-2] in "nv" for x in self.S]
        def put(a, b, v, by, whole=False):
            if a != b and abs(v) > abs(P[a].get(b, (0,))[0]) and P[a].get(b, (0, 0, 0))[2] != 2:      # that it is a kind of it says more than that the definition names it
                P[a][b] = v, by, 2 if by == "a kind of" else int(whole and thing[a] and thing[b] or by == "much like")
        for a, b in self.E["hyp"]:
            put(a, b, s["kind"], "a kind of", True)
        for a, b in self.E["similar"]:
            if self.S[a].split(".")[-2] == "s":
                put(a, b, s["similar"], "much like")
        self.left = [1.0] * len(self.S)              # how much of each its definition leaves unsaid beyond what it says that it is
        for x, (words, links) in self.D.items():
            end = next((i for i, w in enumerate(words) if w in self.close and i > 0), len(words))
            before = self.front(words, links)
            core, more = len({i for _t, _c, _w, i, _f in links if i < end}), len({i for _t, _c, _w, i, _f in links if i >= end})
            rest = max(1, more) ** 0.5
            if thing[x] and core > 1:                # one word alone is only its kind
                self.left[x] = more / (more + core)
            for t, c, _who, i, _f in links:
                sign = -1 if sum(w in self.turn for w in before.get(i, ())) % 2 else 1
                if i < end:
                    put(x, t, sign * s["is_"] * c, "it is", sign > 0 and self.S[x].split(".")[-2] == self.S[t].split(".")[-2])
                else:
                    put(x, t, sign * s["about"] * c / rest * 2, "said of it", sign > 0)
        for k, by in (("deriv", "of the same family"), ("cause", "it causes"), ("ent", "it takes")):
            for a, b in self.E[k]:
                doing = k == "deriv" and self.S[a].split(".")[-2] == "n" and self.S[b].split(".")[-2] == "v"          # a teacher has teaching in it, with all that teaching is
                put(a, b, s["doing"] if doing else s[k], by, doing and s["doing"] >= 1)
        for a, b in self.E.get("attr", ()):
            put(a, b, s["attr"], "a quality of")
        self.P = P

    def walk(self, x, own=True):
        """{part: (value, the part before it, by what)}: the strongest way to each, from x."""
        out, todo, small = {}, [(-1.0, x, 1.0, -1, "", True, True)], self.set["small"]
        while todo:
            _size, y, v, came, by, whole, kin = heapq.heappop(todo)
            if y in out:
                continue
            out[y] = v, came, by
            for z, (w, how, on) in self.P[y].items() if whole else ():
                its = kin and on == 2                # a kind of x, of that kind's kind, ...
                u = v if its else v * w
                if z not in out and abs(u) >= small:
                    heapq.heappush(todo, (-abs(u), z, u, y, how, on, its))
        return out

    def namesakes(self, x):
        """Meanings of the same word in another part of speech."""
        if not hasattr(self, "by_word"):
            self.by_word = defaultdict(set)
            for i, n in enumerate(self.S):
                self.by_word[n.split(".")[0]].add(i)
        return [y for y in self.by_word[self.S[x].split(".")[0]] if y != x]

    def build(self, only=None):
        S, s = self.S, self.set
        # opposites share one dimension; which of them it is called after is the one more used
        # Two pairs that are made of the same two words (male and female as things, as qualities), or of words of the same two families (maleness, femaleness), are one opposition.
        axis, sign, of = list(range(len(S))), [1.0] * len(S), {}
        fam = defaultdict(set)
        for a, b in self.E["deriv"]:
            fam[a].add(b)
        for a, b in sorted({(min(p), max(p)) for p in self.E["ant"]}, key=lambda t: (-min(self.met[t[0]], self.met[t[1]]), S[t[0]], S[t[1]])):
            if a in of or b in of:
                continue
            mate = next(((p, q) for x in (*fam[a], *self.namesakes(a)) if x in of for y in (of[x],) if y in fam[b] or y in self.namesakes(b) for p, q in ((x, y),)), None)
            of[a], of[b] = b, a
            if mate:
                axis[a], sign[a], axis[b], sign[b] = axis[mate[0]], sign[mate[0]], axis[mate[1]], sign[mate[1]]
            else:
                axis[b], sign[b] = a, -1.0
        # Two that are against each other already by what they are made of (man and woman: one male, the other female) need no scale of their own: theirs is the scale that sets them apart.
        def root(i):
            v = sign[i]
            while axis[i] != i:
                i = axis[i]
                v *= sign[i]
            return i, v
        self.told = {}
        for a in sorted(x for x, y in of.items() if x < y and S[x].split(".")[-2] in "nv"):
            b, at = of[a], [{}, {}]
            for k, x in enumerate((a, b)):
                for y, (v, _came, _by) in self.walk(x).items():
                    if y not in (a, b):
                        i, w = root(y)
                        if abs(v) > abs(at[k].get(i, 0)):
                            at[k][i] = v * w
            best = min(((v * at[1][i], i) for i, v in at[0].items() if i in at[1]), default=(0, 0))
            if -best[0] >= s["said"]:
                (ra, va), i = root(a), best[1]
                if ra != i:
                    axis[ra], sign[ra] = i, va * np.sign(at[0][i])
                    self.told[S[a], S[b]] = S[i]
        flat = [root(i) for i in range(len(S))]
        axis, sign = [i for i, _ in flat], [v for _, v in flat]
        self.axis, self.sign = axis, sign
        # Opposites are alike in everything but what sets them apart. The dictionary calls a king a sovereign and a queen an aristocrat; whatever it says of the one that does not speak of the scale between them holds for the other.
        if s["alike"]:
            ways, more = {}, []
            def speaks(z, i):
                if z not in ways:
                    ways[z] = {axis[y] for y in self.walk(z)}
                return i in ways[z]
            for (x, y), _i in self.told.items():
                for a, b in ((self.at[x], self.at[y]), (self.at[y], self.at[x])):
                    has, i = self.walk(a), axis[a]
                    more += [(a, z, v) for z, (v, _c, _b) in self.walk(b).items() if z != b and abs(v) > abs(has.get(z, (0,))[0]) and not speaks(z, i)]
            for a, z, v in more:
                self.P[a][z] = v, "as its opposite is", 0          # with all that comes along: they are in the list themselves
        # the same walk as ``walk``, for all of them, in C
        import ctypes, subprocess, tempfile
        lib = Path(tempfile.gettempdir()) / "walk4.so"
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", str(lib), str(Path(__file__).with_name("walk4.c")), "-lm"], check=True)
        go = ctypes.CDLL(str(lib)).walk
        go.restype = ctypes.c_long
        arr = (lambda x, t: np.ascontiguousarray(np.asarray(x, dtype=t)))
        ptr = arr(np.cumsum([0] + [len(p) for p in self.P]), np.int32)
        to, w, on = (arr([t[i] for t in ((z, v, o) for p in self.P for z, (v, _by, o) in p.items())], ty) for i, ty in ((0, np.int32), (1, np.float32), (2, np.int8)))
        own = arr([max(s["own"], l) for l in self.left], np.float32)
        xs = arr(range(len(S)) if only is None else sorted(self.at[n] for n in only), np.int32)
        cap = 1500 * len(xs)
        optr, oc, ov = np.zeros(len(xs) + 1, np.int64), np.zeros(cap, np.int32), np.zeros(cap, np.float32)
        ref = (lambda x: x.ctypes.data_as(ctypes.c_void_p))
        axis_, sign_ = arr(axis, np.int32), arr(sign, np.float32)
        k = go(len(S), ref(ptr), ref(to), ref(w), ref(on), ref(own), ref(axis_), ref(sign_), len(xs), ref(xs), ctypes.c_float(s["small"]), ctypes.c_long(cap), ref(optr), ref(oc), ref(ov))
        if k < 0:
            raise MemoryError("more than 1500 parts a meaning")
        rows = np.repeat(xs, np.diff(optr))
        return sparse.csr_matrix((ov[:k], (rows, oc[:k])), shape=(len(S), len(S)))

    def save(self, M, out):
        """In the form that ``nsm_ct.ground.usvs.load_usvs`` reads."""
        import hashlib
        from nsm_ct.ground.usvs import USVS, _load_base, save_usvs
        old, M = _load_base(ROOT / "data" / "usvs"), M.tocsr()
        M.sort_indices()
        used = np.flatnonzero(np.bincount(M.indices, minlength=M.shape[1]))
        M = M[:len(old.sense_ids), used].tocsr()
        assert old.sense_ids == self.S[:len(old.sense_ids)]
        turned = {a for a, v in zip(self.axis, self.sign) if v < 0}
        axes = [f"scale:{self.S[i]}" if i in turned else f"part:{self.S[i]}" for i in used]
        fp = hashlib.sha256(json.dumps(axes).encode() + M.data.astype(np.float32).tobytes()).hexdigest()[:16]
        save_usvs(USVS(version="usvs4-proposal", fingerprint=fp, axes=axes, core_words=[], core_coords=np.zeros((0, len(axes)), np.float32), sense_ids=old.sense_ids, sense_lemmas=old.sense_lemmas,
                       sense_indptr=M.indptr.astype(np.int64), sense_axis_idx=M.indices.astype(np.int32), sense_axis_val=M.data.astype(np.float32), antonyms=old.antonyms, genus=old.genus,
                       meta={"schema": "usvs4-proposal", "set": self.set}), Path(out))
        for f in ("ext_axes.json", "unspoken.json"):
            (Path(out) / f).write_bytes((ROOT / "data" / "usvs" / f).read_bytes())
        (Path(out) / "from_definitions.json").write_text("{}")          # what is male or female is among the parts already; a second scale for it would count it twice

    def why(self, name):
        got = self.walk(self.at[name])
        for y, (v, came, by) in sorted(got.items(), key=lambda t: -abs(t[1][0]))[:40]:
            way = [self.S[y]]
            while came >= 0:
                way.append(f"<{by}- {self.S[came]}")
                _v, came, by = got[came]
            print(f"  {v:+.2f}  " + " ".join(way))


if __name__ == "__main__":
    t = time.time()
    p = Parts()
    print("words that close:", sorted(p.close, key=lambda w: -sum(p.close[w]))[:40])
    if "--why" in sys.argv:
        for n in sys.argv[sys.argv.index("--why") + 1:]:
            print(n), p.why(n)
        raise SystemExit
    M = p.build()
    print("built in", round(time.time() - t), "s;", M.nnz / M.shape[0], "values each")
    p.save(M, sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else ROOT / "data" / "usvs4")
