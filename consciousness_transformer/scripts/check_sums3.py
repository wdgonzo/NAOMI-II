"""Does reckoning with meanings work: king - man + woman = queen?   python scripts/check_sums3.py FOLDER [test]

Every question is asked among all meanings of words that were met in text (and those asked about), those of the question left out. Right is any meaning of the word looked for. Beside it, what one gets without reckoning:
the nearest to c alone, and the nearest to b alone; a sum that does no better than these is no sum."""
import hashlib, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import sparse
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]


def half(*w):
    return "dev" if hashlib.md5("|".join(w).encode()).digest()[0] % 2 else "test"


class Reckon:
    def __init__(self, M, ids, weigh=True):
        from read_glosses3 import wordnet_as_named
        from naomi.words import GIVEN
        self.wn, _ = wordnet_as_named()
        often = GIVEN.of("en").in_text()
        at = {s: i for i, s in enumerate(ids)}
        df = np.bincount(M.indices, minlength=M.shape[1])
        w = np.log((len(ids) + 1) / (df + 1)) if weigh else np.ones(M.shape[1])
        self.all, self.at, self.ids = (M @ sparse.diags(w)).tocsr(), at, ids
        asked = {w for v in json.loads((ROOT / "data/usvs3/analogies.json").read_text()).values() if isinstance(v, list) for p in v for w in p.split()}
        self.pool = [s.name() for s in self.wn.all_synsets() if s.name() in at and any(l.count() or often.get(l.name(), 0) > 0 or l.name() in asked for l in s.lemmas())]
        P = self.all[[at[s] for s in self.pool]]
        self.P = (sparse.diags(1 / np.maximum(np.sqrt(np.asarray(P.multiply(P).sum(1)).ravel()), 1e-9)) @ P).tocsr()
        self.syn = {}

    def senses(self, w, pos):
        k = w, pos
        if k not in self.syn:
            self.syn[k] = [s.name() for s in self.wn.synsets(w, pos) if s.name() in self.at]
        return self.syn[k]

    def pair(self, a, b, pos):
        """Which meanings of two words are meant: among nouns the two that lie nearest in the wordnet's tree of kinds, else the first of each. This does not look at the points."""
        if pos != "nn":
            return self.senses(a, pos[0])[0], self.senses(b, pos[1])[0]
        for x in self.senses(a, "n")[:4]:                       # opposites in the wordnet belong together
            for y in self.senses(b, "n")[:4]:
                if any(z.synset().name() == y for l in self.syn_of(x).lemmas() for z in l.antonyms()):
                    return x, y
        return max(((x, y) for x in self.senses(a, "n")[:4] for y in self.senses(b, "n")[:4] if x != y), key=lambda t: self.syn_of(t[0]).path_similarity(self.syn_of(t[1])) or 0)

    def syn_of(self, name):
        if not hasattr(self, "by"):
            self.by = {s.name(): s for s in self.wn.all_synsets()}
        return self.by[name]

    def vec(self, sense):
        return self.all[self.at[sense]]

    def ask(self, qs, outs, k=5):
        """The k meanings nearest to each question, without those in ``outs``."""
        got = []
        for lo in range(0, len(qs), 64):
            c = (self.P @ sparse.vstack(qs[lo:lo + 64]).T.tocsc()).toarray()
            for j, out in enumerate(outs[lo:lo + 64]):
                top = np.argpartition(-c[:, j], k + 4)[:k + 4]
                got.append([self.pool[i] for i in top[np.argsort(-c[top, j])] if self.pool[i] not in out][:k])
        return got


POS = {"woman of man": "nn", "female animal": "nn", "young animal": "nn", "male animal": "nn", "opposite": "aa", "stronger": "aa", "who does it": "vn", "place for it": "nn", "what it makes": "nn", "makes it so": "va"}


def run(R, part, show=0):
    scales = getattr(R, "scales", None)             # -1 for a dimension with two ends, else 1
    data, out, total = json.loads((ROOT / "data/usvs3/analogies.json").read_text()), {}, defaultdict(list)
    for kind, pos in POS.items():
        pairs = [p.split() for p in data[kind]]
        pairs = [(a, b) for a, b in pairs if half(kind, a, b) == part and R.senses(a, pos[0]) and R.senses(b, pos[1])]
        got, seen, todo, meant = defaultdict(list), 0, [], {p: R.pair(*p, pos) for p in pairs}
        for a, b in pairs:
            for c, d in pairs:
                if a == c:
                    continue
                (sa, sb), (sc, _sd) = meant[a, b], meant[c, d]
                va, vb, vc = R.vec(sa), R.vec(sb), R.vec(sc)
                out_ = {sa, sb, sc}
                want = set(R.senses(d, pos[1]))
                for how, q in (("sum", vb - va + vc), ("opposite", vc if scales is None else vc.multiply(scales).tocsr()), ("c alone", vc), ("b alone", vb)):
                    todo.append((how, q, out_, want, f"{b} - {a} + {c}", d))
        for (how, _q, _o, want, text, d), t in zip(todo, R.ask([x[1] for x in todo], [x[2] for x in todo]) if todo else ()):
                    got[how].append((t[0] in want, bool(set(t) & want)))
                    if how == "sum" and seen < show and t[0] not in want:
                        seen += 1
                        print(f"    {text} = {t[:4]}, should be {d}")
        out[kind] = {h: tuple(round(float(np.mean([x[i] for x in v])), 2) for i in (0, 1)) for h, v in got.items()}
        for h, v in got.items():
            total[h].append([np.mean([x[i] for x in v]) for i in (0, 1)])
    out["all kinds alike"] = {h: tuple(np.round(np.mean(v, 0), 3)) for h, v in total.items()}
    return out


def load(folder):
    from nsm_ct.ground.usvs import load_usvs
    u = load_usvs(folder)
    return sparse.csr_matrix((u.sense_axis_val.astype(np.float64), u.sense_axis_idx, u.sense_indptr), shape=(len(u.sense_ids), len(u.axes))), list(u.sense_ids), list(u.axes)


if __name__ == "__main__":
    M, ids, axes = load(Path(sys.argv[1]))
    R = Reckon(M, ids)
    ends = np.asarray((M < 0).sum(0)).ravel() > 0
    R.scales = sparse.csr_matrix(np.where([a.startswith(("scale:", "attr:")) for a in axes] & ends, -1.0, 1.0))
    for k, v in run(R, sys.argv[2] if len(sys.argv) > 2 else "dev").items():
        print(f"{k:18s}", "  ".join(f"{h}: first {x[0]} in five {x[1]}" for h, x in v.items()))
