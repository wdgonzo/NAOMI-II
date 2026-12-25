"""Real words are hidden from the vocabulary and learned back from sentences with them, by plain arithmetic: how near does the point come to what they
mean? Of all meanings of its part of speech, which place has the true one, by closeness, and which the nearest of it and its hypernyms?

  python scripts/check_learning.py [--set test|dev] [--n 40] [--show] [--plain]      --plain: compared without the axes that were made from definitions

Sentences: the wordnet's own definition ("A X is ...") and its examples. The definition is not independent of the space: a few axes were made from
definitions. The examples are."""
from __future__ import annotations
import argparse, random, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import sparse
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from nltk.corpus import wordnet as wn  # noqa: E402
from naomi.memory import Memory  # noqa: E402
from naomi.reader import Reader, _sense_space  # noqa: E402
from naomi.tree import walk  # noqa: E402
from naomi.words import GIVEN, OPEN, Given, Words  # noqa: E402

WN, SHARE = dict(zip(OPEN, "nvar")), {"NOUN": 0.5, "VERB": 0.3, "ADJ": 0.2}
SAY = {"NOUN": "A {} is {}.", "VERB": "To {} is to {}.", "ADJ": "Something {} is {}."}


def axis_weight(u):
    n = len(u.sense_ids)
    return np.log((n + 1.0) / (np.bincount(u.sense_axis_idx, minlength=len(u.axes)) + 1.0)).astype(np.float32)


def choose(which, n):
    """[(word, part of speech, synset, definition as a sentence, examples, all its forms)]"""
    g, rng, out, taken = GIVEN.of("en"), random.Random(dict(test=11, dev=12)[which]), [], set()
    forms = defaultdict(set)
    for w in g.spellings():
        for xs in g.entry(w).get("l", {}).values():
            for x in xs:
                forms[x].add(w)
    for t, share in SHARE.items():
        ss = [s for s in wn.all_synsets(WN[t]) if s.examples()]
        rng.shuffle(ss)
        some = 0
        for s in ss:
            for x in s.lemmas():
                w = x.name()
                if some >= round(share * n) or w in taken or not (w.isalpha() and w.islower() and len(w) > 3 and x.count()):
                    continue
                mine = forms[w] | {w}
                uses = [e for e in s.examples() if mine & set(re.findall(r"[a-z]+", e.lower())) and len(e.split()) > 2]
                if uses and int(sum(map(ord, w)) % 2) == (which == "test"):        # the two sets share no word
                    told = re.sub(r"\([^)]*\)", "", s.definition()).split(";")[0].strip()
                    out.append((w, t, s, SAY[t].format(w, told), uses, mine))
                    taken.add(w)
                    some += 1
                    break
    return out


class Space:
    def __init__(self):
        self.u = _sense_space()
        self.weight = axis_weight(self.u)
        n = len([s for s in self.u.sense_ids if not s.startswith("fn.")])
        m = sparse.csr_matrix((self.u.sense_axis_val, self.u.sense_axis_idx, self.u.sense_indptr), shape=(len(self.u.sense_ids), len(self.u.axes)))[:n] @ sparse.diags(self.weight)
        self.m = (sparse.diags(1 / (np.sqrt(np.asarray(m.multiply(m).sum(1)).ravel()) + 1e-9)) @ m).tocsr()
        plain = (self.m @ sparse.diags(np.array([not a.startswith("prop:") for a in self.u.axes], dtype=np.float32))).tocsr()
        self.plain = (sparse.diags(1 / (np.sqrt(np.asarray(plain.multiply(plain).sum(1)).ravel()) + 1e-9)) @ plain).tocsr()     # without the axes that were made from definitions
        self.of = {t: np.array([i for i, s in enumerate(self.u.sense_ids[:n]) if s.split(".")[-2] in ("as" if p == "a" else p)]) for t, p in WN.items()}
        self.often = np.array([sum(x.count() for x in wn.synset(s).lemmas()) for s in self.u.sense_ids[:n]])

    def vector(self, point):
        v = np.zeros(len(self.weight), dtype=np.float32)
        for a, x in point.items():
            v[self.u._axis_index[a]] = x
        v *= self.weight
        return v / (np.linalg.norm(v) + 1e-9)

    def places(self, score, tag, wanted):
        """The best place of any of ``wanted`` among the meanings of the part of speech (of equals the middle one)."""
        s = score[self.of[tag]]
        out = []
        for w in wanted:
            x = score[self.u._sense_index[w]]
            out.append((s > x).sum() + ((s == x).sum() + 1) / 2)
        return min(out)


class Parts:
    """What parts of words tell, counted on the base forms of the word list: for a beginning or an end of a word, the mean point of the words that have it,
    and how alike they are; and what is left without it, if that is a word, and how alike the two are."""

    def __init__(self, space, hidden):
        self.space, g = space, GIVEN.of("en")
        self.rows, at = [], []
        for w in g.spellings():
            for t, flat in g.entry(w).get("m", {}).items():
                if w not in hidden and w.isalpha() and w.islower() and len(w) > 3:
                    at.append(space.u._sense_index[flat[0]])
                    self.rows.append((w, t))
        self.m, self.where, by = space.m[at], {r: i for i, r in enumerate(self.rows)}, defaultdict(list)
        for i, (w, t) in enumerate(self.rows):
            for k in range(2, min(6, len(w) - 1)):
                by[t, w[:k] + "-"].append(i), by[t, "-" + w[-k:]].append(i)
        self.by = {k: v for k, v in by.items() if len(v) >= 10}
        self.chance = {t: self.alike([i for i, r in enumerate(self.rows) if r[1] == t]) for t in OPEN}

    def alike(self, ix):
        v = np.asarray(self.m[ix].sum(0)).ravel()
        return (float(v @ v) - len(ix)) / (len(ix) * (len(ix) - 1))

    def told(self, w, tag):
        """(sum of points weighed, sum of weights): only what tells more than chance counts."""
        total, sure = np.zeros(self.m.shape[1]), 0.0
        for k in range(2, min(6, len(w) - 1)):
            for part, rest in ((w[:k] + "-", w[k:]), ("-" + w[-k:], w[:-k])):
                ix = self.by.get((tag, part))
                if not ix:
                    continue
                q = max(0.0, self.alike(ix) - self.chance[tag])
                total += q * np.asarray(self.m[ix].mean(0)).ravel()
                sure += q
                for t in OPEN:                  # "teach-er": teach
                    for r in (rest, rest + "e"):
                        j = self.where.get((r, t))
                        if j is not None and len(r) > 2:
                            both = [(i, self.where[x, t]) for i in ix for x in [self.rows[i][0][k:] if part[-1] == "-" else self.rows[i][0][:-k]] for x in (x, x + "e") if (x, t) in self.where and len(x) > 2]
                            if len(both) >= 5:
                                a, b = zip(*both)
                                q = max(0.0, float(np.asarray(self.m[list(a)].multiply(self.m[list(b)]).sum(1)).mean()) - self.chance[tag])
                                total += q * self.m[j].toarray().ravel()
                                sure += q
        return total, sure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="test"), ap.add_argument("--n", type=int, default=40), ap.add_argument("--plain", action="store_true"), ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    chosen, space = choose(a.set, a.n), Space()
    hidden = set().union(*(c[5] for c in chosen))
    memory = Memory()
    memory.words = Words({"en": Given("en", hide=hidden)})
    reader, parts = Reader(words=memory.words), Parts(space, hidden)
    got, right_kind = defaultdict(list), []
    for w, t, s, told, uses, forms in chosen:
        wanted = [s.name()], [s.name(), *(h.name() for h in s.hypernyms() + s.similar_tos())]
        like = memory.words.of("en").about["open"].get(t, {})
        said = {}
        for name, texts in (("definition", [told]), ("use", uses), ("both", [told, *uses])):
            points = []
            for text in texts:
                tree = reader.read(text).tree
                node = next((n for n, _d, _p in walk(tree.root) if n.token in forms), None)
                if node is None:
                    continue
                if name == "both":
                    right_kind.append(t in {t2 for t2, ss in [(node.pos, node.senses)] + [(ss[0].split(".")[-1].split(":")[0], ss) for _p, _l, ss, _f in node.also if ss] if ss})
                points.append(memory.told(tree, node))
            for p, q in points:                 # into memory, and out of it again by the way that the encoder looks words up
                if p:
                    memory.learn(w, t, "en", p, sure=q, source=s.name(), layer="long_term")
            new = [m for t2, _l, m in memory.words.new(w, "en") if t2 == t]
            said[name] = space.vector(space.u.sense_signature(new[0]) if new else like), sum(q for _p, q in points)
            memory.clear("long_term")
        p, q = parts.told(w, t)
        said["parts of the word"] = p / (np.linalg.norm(p) + 1e-9), q
        for name in ("definition", "use"):
            v = said[name][0] * said[name][1] * 0.05 + said["parts of the word"][0] * q
            said[name + " + parts"] = v, 1.0
        said["class of word only"] = space.vector(like), 1.0
        for name, (v, _q) in said.items():
            score = (space.plain if a.plain else space.m) @ v
            got[name, "true"].append(space.places(score, t, wanted[0])), got[name, "or above"].append(space.places(score, t, wanted[1]))
            if a.show and name in ("definition", "use"):
                best = space.of[t][np.argsort(-score[space.of[t]])[:3]]
                print(f"   {w} {s.name()} [{name}] place {got[name, 'true'][-1]:.0f}, {got[name, 'or above'][-1]:.0f}; nearest {[space.u.sense_ids[i] for i in best]}")
        got["most frequent", "true"].append(space.places(space.often, t, wanted[0])), got["most frequent", "or above"].append(space.places(space.often, t, wanted[1]))
        rng = np.random.default_rng(len(got["most frequent", "true"]))
        r = [space.places(rng.random(len(space.often)), t, x) for x in wanted]
        got["random", "true"].append(r[0]), got["random", "or above"].append(r[1])
    size = np.array([len(space.of[c[1]]) for c in chosen])
    print(f"{len(chosen)} words ({a.set}); its part of speech was among those handed on in {np.mean(right_kind):.2f} of {len(right_kind)} sentences")
    print(f"{'learned from':32s}  median place, share of all | in the first 10, 100, 1%   (the true meaning // it or what it is a kind of)")
    for name in dict.fromkeys(k for k, _x in got):
        print(f"{name:32s}  " + "  //  ".join(f"{np.median(x):7.0f} {np.median(x / size):.4f} | {np.mean(x <= 10):.2f} {np.mean(x <= 100):.2f} {np.mean(x <= size / 100):.2f}" for x in (np.array(got[name, k]) for k in ("true", "or above"))))


if __name__ == "__main__":
    main()
