"""Talk to NAOMI: the net that resolves one clause at a time (naomi.clause), from English to English.

  python scripts/talk.py              (or ../talk.sh, ../talk.bat, which also set everything up)

Tell it things, then ask. A line that ends in "?" is a question and gets a reply; anything else is only taken in.
  /why      what it judged, and which facts it went to for the last reply
  /heard    all that it has been told
  /tree     how it read the last line
  /read F   reads a text file and keeps every sentence of it
  /new      starts another conversation; what it was told before is kept, today and tomorrow
  /forget   forgets all that it was told        /bye      ends"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import zlib
import warnings
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")
try:
    import numba  # noqa: F401
except ImportError:                                             # only the teacher (scripts/repair.py) needs it, and nobody is taught here
    sys.modules["numba"] = SimpleNamespace(njit=lambda *a, **k: a[0] if a and callable(a[0]) else lambda f: f)

import numpy as np  # noqa: E402
import torch  # noqa: E402

NET, ENCODES, SAYS = ROOT / "runs" / "clause_2027-01-01f", ROOT / "runs" / "trees_2027-01-01" / "best.pt", ROOT / "runs" / "decoder_2026-12-25" / "best.pt"
PLACES = "naomi_words.npz", "mind_space.npz"            # where the meanings lie: too big for GitHub, and not ours to publish. Either of them does
TAGS = "it is so", "it is not so", "it cannot be known", "that was not a yes-or-no question"


def places(net=NET) -> Path:
    """The file with the meanings that ``net`` was trained with (its words.npz names it; the older nets know the points as they came), in any of these folders"""
    with np.load(Path(net) / "words.npz") as w:
        names = (str(w["points"]),) if "points" in w.files else PLACES
    for d in (ROOT.parent, ROOT, Path.cwd(), Path.home() / "Downloads"):
        for x in names:
            if (d / x).exists():
                return d / x
    raise SystemExit(f"The file with the meanings is missing. Put {' or '.join(names)} into {ROOT.parent} and start again.")


def quiet(f, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a)


ONE_IDEA = 0.8                  # meanings that lie as near as this are one idea in another form: blue and the color blue .84; what is only alike lies farther (large and huge .78)


class Talk:
    def __init__(self, net=NET, path=None, remembers=False):
        """``remembers``: what was told in one conversation is there in the next"""
        self.remembers = remembers
        self.mix = torch.arange(64)                             # by which point each is told apart who is spoken of: any will do
        import train_clause as C
        from naomi.decoder import Decoder
        from naomi.words_near import EVEN, Near
        from shared import Kinds
        from train_thinker import Numbers
        w, z = np.load(Path(net) / "words.npz"), np.load(path or places(net))
        place, names = z["place"], z["meanings"]
        self.space = {"place": place, "near": np.broadcast_to(np.float16(1.0), place.shape), "names": [""] * place.shape[1], "qualities": int(z["qualities"]), "at": {str(s): i for i, s in enumerate(names)}}
        self.senses = [str(s) for s in w["senses"]]
        v = place[[self.space["at"][s] for s in self.senses]].astype(np.float32)
        big = torch.from_numpy((np.sign(v) * np.abs(v) ** 0.5 / EVEN).astype(np.float16)).float()
        self.near, self.basic = Near(big, torch.from_numpy(w["forms"]).float(), torch.from_numpy(w["small"]).float()), w["small"].shape[1]
        self.C, self.net, self.decoder, self.num = C, C.load(Path(net) / "clause_best.pt"), Decoder.load(str(SAYS)), Numbers()
        self.num.opposites = False
        self.size = self.near.big.norm(dim=1)
        self.axes = [a for a in self.num.usvs.axes if ":" not in a]
        links = np.load(ROOT / "runs" / "facts" / "wordnet.npz")["links"]
        self.know = C.Known({"links": links, "senses": self.senses, "is": w["is_"]}, self.near, self.basic, "cpu")
        self.kinds = Kinds(links)
        from naomi.reader import _sense_space
        self.done = {sid for (lang, _x), rs in _sense_space()._fn_index.items() if lang == "en" for pos, sid in rs if {"AUX", "VERB"} <= set(pos)}       # small words that are helpers or verbs
        self.answers = [int(i) for i in w["says"][:2]]
        self.small = self.words_of(w)
        said = Path(net) / "said.json"
        self.said = json.loads(said.read_text(encoding="utf-8")) if said.exists() else {}
        self.new()

    def words_of(self, w) -> list:
        """[(word, part of speech, its entry)] for each small word: of the entries of the language file that lie nearest, the one that people use most"""
        from naomi.words import GIVEN
        from naomi.decoder import _function_words
        from naomi.reader import _sense_space
        u, at, out = _sense_space(), {a: i for i, a in enumerate(self.axes)}, []
        have = [(x, sorted(pos), sig) for x, pos, sig in _function_words("en") if not (x.startswith("'") and "AUX" in pos)]        # "'s" of "Anna's", and not that of "it's"
        often, beside = GIVEN.of("en").in_text(), {x for x, _pos, _sig in have if "'" in x}      # "n't": what the decoder knows to say a helper with ("do not know")
        points = np.zeros((len(have), len(self.axes)), np.float32)
        for i, (_x, _pos, sig) in enumerate(have):
            for a, v in sig.items():
                if a in at:
                    points[i, at[a]] = v
        ids = {(x, tuple(sorted(pos))): sid for (lang, x), rs in u._fn_index.items() if lang == "en" for pos, sid in rs}
        for p in w["small"]:
            far = ((points - p) ** 2).sum(1) ** 0.5
            x, pos, _sig = max((have[i] for i in np.nonzero(far < far.min() + 0.02)[0]), key=lambda h: (h[0] in beside, often.get(h[0], 0)))
            out.append((x, pos[0], ids[x, tuple(pos)]))
        return out

    def new(self):
        """A new conversation. What was told in the one before is kept in the web, if it ``remembers``"""
        if getattr(self, "web", None) is None:
            from naomi.web import Web
            self.web, self.kept, self.names = Web(self.basic + self.near.big.shape[1], self.basic), {}, set()
        elif self.remembers and self.trees:
            self.keep(self.trees)
            self.web.over()
        self.trees, self.last = [], None

    def read(self, text: str) -> list:
        """The sentences of a text as trees; whoever has a name that is known is that somebody"""
        from naomi.tree import names_joined, walk
        from naomi.types import KIND_NAME
        from replies import read
        known = self.names | {n.lemma for x in self.trees for n, _d, _p in walk(x.root) if n.kind == KIND_NAME}
        out = read(text)
        for t in out:
            t.root = names_joined(t.root, known)
            known |= {n.lemma for n, _d, _p in walk(t.root) if n.kind == KIND_NAME}
        return out

    def hear(self, text: str) -> list:
        got = self.read(text)
        self.trees += got
        return got

    def keep(self, trees, at_once: int = 40) -> None:
        """Puts trees into the web; the sentence that each came from stays with it"""
        from naomi.tree import walk
        from naomi.types import KIND_NAME
        from naomi.web import NOW
        for lo in range(0, len(trees), at_once):
            part = trees[lo:lo + at_once]
            for t, x in zip(part, self.woven(part)):
                if x is not None:
                    self.kept.setdefault(self.web.add(*x, NOW, who=self.web.somebody(self.own_point(""))), t)           # whoever it talks with has no name yet
                    self.names |= {n.lemma for n, _d, _p in walk(t.root) if n.kind == KIND_NAME}

    def store(self, text: str) -> int:
        """Reads a text and keeps every sentence of it, as a conversation that is over"""
        got, n = self.read(text), len(self.web)
        self.keep(got)
        self.web.over()
        return len(self.web) - n

    def save(self, folder) -> None:
        import gzip

        from naomi.tree import tree_to_dict
        Path(folder).mkdir(parents=True, exist_ok=True)
        self.web.save(Path(folder) / "web.npz")
        with gzip.open(Path(folder) / "trees.jsonl.gz", "wt", encoding="utf-8") as f:
            f.writelines(json.dumps([i, tree_to_dict(t)], ensure_ascii=False) + "\n" for i, t in self.kept.items())

    def load(self, folder) -> None:
        import gzip

        from naomi.tree import tree_from_dict, walk
        from naomi.types import KIND_NAME
        from naomi.web import Web
        self.web = Web.load(Path(folder) / "web.npz")
        with gzip.open(Path(folder) / "trees.jsonl.gz", "rt", encoding="utf-8") as f:
            self.kept = {i: tree_from_dict(t) for i, t in map(json.loads, f)}
        self.names = {n.lemma for t in self.kept.values() for n, _d, _p in walk(t.root) if n.kind == KIND_NAME}

    @torch.no_grad()
    def laid_out(self, trees):
        """Trees, as clauses of one talk -> (Clauses, the nodes of the trees, their arrays, {who: a node that is them}, their rows, how many clauses)"""
        from clauses import Clauses, heard
        from naomi.maker import Meanings
        from naomi.objects import held
        from naomi.tree import walk
        from naomi.words_near import points
        from steps import told_plainly
        nodes = [n for t in trees for n, _d, _p in walk(t.root)]
        t = self.num.talk(trees)
        t = {k: np.array(t[k]) for k in ("row", "who", "rel", "up", "turn", "source")}
        names = {}
        for n, who in zip(nodes, t["who"][len(t["who"]) - len(nodes):]):
            names.setdefault(int(who), n)
        space = Meanings(points(torch.from_numpy(quiet(told_plainly, self.num, self.space)["place"]).float(), self.basic), self.basic, self.basic + self.space["qualities"], self.near)
        lies = self.near(space.at)[2]
        one = (lambda k: torch.from_numpy(t[k])[None])
        into = held(one("up"), one("rel"), one("turn") >= 0, one("who"), lies[one("row")], self.basic)[0]
        rows, paths, which = [[], []], {(): 0}, [[], []]
        n = heard(0, *(t[k] for k in ("turn", "up", "rel", "who", "row", "source")), np.ones(len(t["row"]), bool), (space.at[:, self.basic:] != 0).any(1).numpy(), set(torch.nonzero(into)[:, 0].tolist()), paths, rows, which)[1]
        table = [np.array(r, np.int32).reshape(-1, 9) for r in (*rows, [], [])]
        c = SimpleNamespace(space=space, lies=lies, words=torch.zeros(1, dtype=torch.long), where=torch.zeros(1, lies.shape[1]))
        D = Clauses.of({"paths": list(paths), "rows": table, "at": [np.array([0, len(r)], np.int32) for r in table], "start": np.array([n], np.int32), "fine": np.array([True]), "inner": np.zeros((0, 4), np.int32)}, c, "cpu")
        D.nodes = which
        return D, nodes, t, names, rows, n

    def own_point(self, name: str) -> torch.Tensor:
        """The point by which whoever has this name is told apart, now and in every later conversation"""
        x = torch.randn(self.near.big.shape[1], generator=torch.Generator().manual_seed(zlib.crc32(name.encode())))
        return torch.cat([torch.zeros(self.basic), x / x.norm()])

    def woven(self, trees) -> list:
        """(things, up, rel) of each tree, as the web keeps it (naomi.web), None where nothing is meant: points, and how one hangs on the other. Who is spoken of has a point of their own, and not one of this conversation alone"""
        D, _nodes, t, names, _rows, _n = self.laid_out(trees)
        before = max(t["turn"]) + 1 - len(trees)                # what comes to mind of the words themselves comes first, and is no part of it
        ids, mix, out = torch.zeros(1, dtype=torch.long), torch.arange(self.C.CODES), [None] * len(trees)
        for part in (0, 1):
            o = D.objects(part, ids, mix, lambda x, b: torch.ones_like(b, dtype=torch.bool))
            if not len(o):
                continue
            at, top = o.at[:, 0].clone(), torch.arange(len(o))
            for i in torch.nonzero(o.who >= 0)[:, 0].tolist():
                who = int(o.who[i])
                at[i] += self.own_point(names[who].lemma) - D.code[who % self.C.CODES] if who in names else 0.0
            while bool((o.up[top] >= 0).any()):
                top = torch.where(o.up[top] >= 0, o.up[top], top)
            for w in o.when[(o.when >= before) | (part == 0)].unique().tolist():                  # the last clause of a sentence is the one that all others are in
                i = torch.nonzero(top == top[o.when == w].max())[:, 0]
                new = torch.full((len(o) + 1,), -1, dtype=torch.long).index_put((i,), torch.arange(len(i)))
                out[w - before if part else -1] = at[i], new[o.up[i]], o.rel[i]                 # what is asked was said last
        return out

    def reply(self) -> str:
        """To what was said last. All that is said now is in view; of all else it sees what meets what is asked about, and with every sentence that it goes to what meets that (naomi.web)"""
        seen, now = {}, self.woven(self.trees) if self.kept else []
        edge = self.web.knots_of(now[-1][0]) if now and now[-1] is not None else []
        met = set()
        while True:
            new = {k for k in edge if k >= 0} - met
            met |= new
            more = {t for k in new for t, _i in self.web.meets(k)} - set(seen)
            if seen and not more or not new and met:
                return out
            seen |= {t: self.kept[t] for t in more}
            order = sorted(seen)
            out = self.answer([seen[t] for t in order])
            if not seen:
                return out
            went = self.last["at"]
            for t in went:
                if t < len(order):
                    self.web.go(order[t])
            edge = [k for t in went for k in (self.web.leads(order[t]) if t < len(order) else self.web.knots_of(now[t - len(order)][0]) if now[t - len(order)] is not None else [])]

    def answer(self, stored) -> str:
        """With these trees out of the web beside what is said now. Where it doubts a word of what it read, the reader gives it every other way to take that word, and it begins anew with those beside the rest"""
        from replies import otherwise
        from replies import spoken_words
        each, others, asked_for = [*stored, *self.trees], {}, []
        while True:
            out = self.thinks(each, len(stored), others, asked_for)
            if self.last["doubted"] is None:
                break
            i, at = self.last["doubted"]                        # the sentence, and the words that stand in the object
            asked_for += [(i, k) for k in at]
            others.setdefault(i, []).extend(t for k in at for t in otherwise((each[i].sentence, k)))
        self.last["asked for"] = [(each[i].sentence, spoken_words(each[i])[k][1].token) for i, k in asked_for]
        return out

    @torch.no_grad()
    def thinks(self, each, many_stored, others, asked_for) -> str:
        """``others`` {which of ``each``: other ways to take it}, ``asked_for`` [(which, the number of a word)]: these it has asked about"""
        from naomi.clause import SLOTS
        from naomi.thinker import ASKED, STORED
        from naomi.types import KIND_NAME
        from naomi.words import is_open
        from shared import shares
        from ways import word_of
        from replies import spoken_words
        trees, whose_is = [], []                                # which of ``each`` each of them is a way to take; the question is always last
        for i, x in enumerate(each):
            ways = [x, *others.get(i, ())]
            for y in ways if i < len(each) - 1 else [*ways[1:], x]:
                trees.append(y), whose_is.append(i)
        many = sum(i < many_stored for i in whose_is)
        D, nodes, t, names, rows, n = self.laid_out(trees)
        space = D.c.space
        word = word_of(D)
        asked = list(dict.fromkeys(int(word[r[4]]) for r in rows[0] if r[5] < 0 and word[r[4]] >= 0)) or [-1]
        D.stand, D.meant = self.meanings(asked, nodes, word)
        D.word = torch.from_numpy(word)

        def also(told):                                         # a word of what it read stands for all that it can mean, too
            if not bool((told >= 0).any()):
                return told
            more, meant = self.meanings([m for m in told[0].tolist() if m >= 0], nodes, word)
            D.meant = torch.where(meant != torch.arange(len(meant)), meant, D.meant)
            return more
        D.also = also
        note, ids, mix = [], torch.zeros(1, dtype=torch.long), self.mix
        find = hasattr(self.net, "seek")                        # does it know which of what it was told to go to?
        if find:
            shares(D, word, self.kinds)
            before = max(t["turn"]) + 1 - len(trees)            # what comes to mind of the words themselves comes first
            turns = torch.arange(D.asks.shape[1])
            D.stored = ((turns >= before) & (turns < before + many))[None]
            D.sentences = torch.zeros(1, len(turns), dtype=torch.bool)
            D.sentences[0, [r[6] for r in rows[1] if r[8] != STORED]] = True
        doubts = []
        wonders = find and hasattr(self.net, "doubt")
        if wonders:                                             # which object it doubts, if any
            D.doubted, D.made = [], []
        said = self.C.said(self.net, D, ids, mix, note=note, know=self.know, find=find, doubts=doubts)
        s = self.C.sayable(D, 0, mix, (self.near.big, self.near.forms, self.near.small))
        whose = sorted({r[5] for p in rows for r in p if r[5] >= 0})
        lemmas = {}
        for x in nodes:                                         # it is said with the words that were used here
            if x.senses and x.implied is None and x.kind != KIND_NAME and not is_open(x.senses):
                row = self.num.point(x)
                if word[row] >= 0:
                    lemmas[int(word[row])] = x
        self.last = {"tag": TAGS[int(note[0][0])], "facts": [(self.senses[a], k, self.senses[b]) for a, k, b in note[1][0].tolist() if a >= 0], "heard": n[1], "at": [], "thoughts": [], "again": sum(int(t[0]) for _m, t, g in doubts if g[0]), "content": all(float(m[0]) > 0 for m, _t, g in doubts if g[0])}
        if find:                                                # the sentences that it went to, as they were said
            turns = torch.nonzero(D.sentences[0])[:, 0]
            at = [int(k) - before for k in turns[note[2][0][0][:len(turns)]].tolist()]
            self.last["at"] = list(dict.fromkeys(whose_is[k] if k >= 0 else k for k in at))
            self.last["went"] = [trees[k].sentence + (" (taken another way)" if trees[k].second else "") for k in at if k >= 0]
        self.last["doubted"] = None
        if wonders:
            o, z, none = D.doubted[1:]
            words_in = self.words_in(D, trees, len(t["row"]) - len(nodes))
            fresh = {}                                          # of each object the words that it has not asked about
            for k in range(len(o)):
                n, at = words_in[k]
                if n >= 0 and not trees[n].second:
                    at = [a for a in at if (whose_is[n], a) not in asked_for]
                    if at:
                        fresh[k] = whose_is[n], at
            z = z.clone()
            z[[k for k in range(len(o)) if k not in fresh]] = -1e4
            k = int(self.net.doubt.points(z, none, o.of)[0]) if len(o) else -1
            if k in fresh:
                self.last["doubted"] = fresh[k]
                return ""
        out, called = [], {w for x in nodes if x.kind == KIND_NAME and x.pos == "PROPN" for w in x.token.split()}
        for y, going in said:
            if going[0]:
                thinks = bool(self.C.thought(self.net, y)[0])
                tree = self.tree_of(y[0, :SLOTS], s, [names[w] for w in whose], lemmas)
                if tree is not None:
                    text = self.decoder.say(tree, "en")[0].text
                    words = [w[:1].upper() + w[1:] if w.split("'")[0] in called or w == "i" else w for w in text.split()]
                    if len(words) > 1 and any(n.pos == "INTJ" for n in tree.root.children) and words[0] in ("yes", "no"):
                        words[0] += ","
                    text = " ".join(words)
                    text = text[:1].upper() + text[1:] + "."
                    self.last["thoughts"].append(text) if thinks else out.append(text)
        return " ".join(out) or "..."

    def words_in(self, D, trees, before) -> list:
        """For each object that it looked at when it doubted: (which of ``trees`` it is in, -1 for none, [the numbers of the words that stand in it]). ``before``: so many nodes are of what is stored of the words themselves"""
        from naomi.tree import walk
        where = [(i, n) for i, x in enumerate(trees) for n, _d, _p in walk(x.root)]
        out = []
        for part, rows, mine, part_of in D.made[:2]:            # the question, and all else
            things = [[] for _ in range(int(mine.max()) + 1 if len(mine) else 0)]
            for r, m in zip(rows.tolist(), mine.tolist()):
                things[m].append(D.nodes[part][r] - before)
            for g in [*things, *([D.nodes[part][rows[r]] - before] for r in part_of.tolist())]:
                g = [where[x] for x in g if x >= 0]
                out.append((g[0][0] if g else -1, sorted({m.token_index for _i, n in g for m in (n, *n.folded) if m.token_index is not None and m.implied is None})))
        return out

    def meanings(self, asked, nodes, word):
        """The words asked about stand for all that they can mean: gold is a metal, whatever else it is. -> (where the crawl starts, for each meaning the one it is read with)"""
        at, meant, out = {s: i for i, s in enumerate(self.senses)}, torch.arange(len(self.senses)), list(asked)
        for x in nodes:
            if x.senses and not x.senses[0].startswith("fn."):
                m = int(word[self.num.point(x)])
                if m in asked:
                    for s in x.senses:
                        k = at.get(s, -1)
                        if k >= 0 and k not in out:
                            out.append(k)
                            meant[k] = m
        for m in asked:                                         # and whatever lies right beside it: what is known of the one is known of the other
            if m >= 0:
                for k in torch.nonzero(self.near.big @ self.near.big[m] > ONE_IDEA * self.size[m] * self.size)[:, 0].tolist():
                    if k not in out:
                        out.append(k)
                        meant[k] = m
        return torch.tensor([out]), meant

    def tree_of(self, y, s, whose, lemmas):
        """One sentence, as the net put it together, as a tree of words"""
        from naomi.folding import BESIDE, unfold
        from naomi.tree import Tree
        from words_said import key
        items = {}
        for r in range(len(y)):
            if float((y[r, 0] ** 2).sum()) < 1e-6:
                continue
            slot = (r,) if r else ()
            if float((y[r, 0, self.basic:] ** 2).sum()) < 0.1:  # a small word, by itself
                items[slot] = [(2, int(((self.near.small - y[r, 0, :self.basic]) ** 2).sum(1).argmin()))]
            else:
                items[slot] = [w for p, w in unfold(y[r, 0] @ self.net.turn[1], self.net.turn, s, 6) if p == (1,)]
            if float((y[r, 1] ** 2).sum()) > 0.02:
                for p, w in unfold(y[r, 1], self.net.turn, s):
                    items.setdefault(slot + p, []).append(w)
        made = {}
        for p in sorted(items, key=len):
            q = p
            while q and q[-1] == BESIDE:
                q = q[:-1]
            n = self.node(items[p], q[-1] if q else 0, whose, lemmas)
            up = q[:-1]
            while up and up not in made:                        # what it hangs on was not read: it hangs on what that hangs on
                up = up[:-1]
            made[p] = n
            if p and up in made:
                made[up].children.append(n)
        for n in made.values():                                 # "tell" and "say" are one meaning: which it is, by what hangs on it, as in the replies that it practised
            word = n.pos == "VERB" and n.senses and (self.said.get(n.senses[0] + "|" + key(n)) or self.said.get(n.senses[0]))
            if word:
                n.token = n.lemma = word
        for n in made.values():                                 # the plain present is no form of its own to the net: who does something does it now
            if n.pos == "AUX" and any(c.rel == "OBJECT" and c.pos == "NOUN" for c in n.children) and n.senses[0] in self.done:
                n.pos = "VERB"                                  # "has" is what she does here, and no helper
            if n.pos == "VERB" and not n.form and any(c.rel == "SUBJECT" for c in n.children):
                n.form = {"NOW": 0.5}
        return Tree("", made[()]) if () in made else None

    def node(self, what, rel, whose, lemmas):
        from naomi.blend import sayable
        from naomi.mind import RELATIONS
        from naomi.types import KIND_NAME, KIND_WORD, REL_ROOT, Node
        name, tags = RELATIONS[rel - 1] if rel else REL_ROOT, {"n": "NOUN", "v": "VERB", "a": "ADJ", "s": "ADJ", "r": "ADV"}
        means, forms, small, who = ([k for kind, k in what if kind == i] for i in range(4))

        def word(m, rel, form=None):
            sense = self.senses[m]
            if m in lemmas:
                x = lemmas[m]
                return Node(rel=rel, token=x.lemma, token_index=None, lemma=x.lemma, pos=x.pos, kind=x.kind, senses=list(x.senses), form=form or {})
            pos = tags.get(sense.split(".")[-2], "NOUN")
            lemma = max(sayable("en").called.get(sense) or [(sense.split(".")[0], "", 0)], key=lambda x: x[2])[0]
            return Node(rel=rel, token=lemma, token_index=None, lemma=lemma, pos=pos, kind=KIND_WORD, senses=[sense], form=form or {})
        aside = [m for m in means if m in self.answers]
        means = sorted((m for m in means if m not in self.answers), key=lambda m: "vnasr".find(self.senses[m].split(".")[-2]))
        if who:
            x = whose[who[0]]
            n = Node(rel=name, token=x.token, token_index=None, lemma=x.lemma, pos=x.pos, kind=x.kind, senses=list(x.senses))
        elif small:
            w, pos, sense = self.small[small[0]]
            n = Node(rel=name, token=w, token_index=None, lemma=w, pos=pos, kind=KIND_WORD, senses=[sense])
        elif means:
            f = self.near.forms[forms[0]].tolist() if forms else []
            n = word(means.pop(0), name, {a: v for a, v in zip(self.axes, f) if v})
        elif aside:
            n = word(aside.pop(0), name)
            n.pos = "INTJ"
        else:
            n = Node(rel=name, token="", token_index=None, lemma="", pos="X", kind=KIND_NAME)
        for m in means:
            pos = self.senses[m].split(".")[-2]
            n.children.append(word(m, "DESCRIPTION" if pos in "as" else "MODIFICATION" if pos == "n" else "SPECIFICATION"))
        for m in aside:
            x = word(m, "MODIFICATION")
            x.pos = "INTJ"
            n.children.append(x)
        return n


def shown(n, deep=0) -> str:
    return "  " * deep + f"{n.rel.lower()}: {n.token or '(' + str(n.implied) + ')'}" + "".join("\n" + shown(c, deep + 1) for c in n.children)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", default=str(NET)), ap.add_argument("--words", default="", help="the file with the meanings"), ap.add_argument("--memory", default=str(ROOT / "memory"), help="where the web is kept from one day to the next")
    a = ap.parse_args()
    print("Loading, half a minute or so ...", flush=True)
    t = Talk(a.net, a.words or None, remembers=True)
    t.hear("Hello.")
    t.trees = []
    if (Path(a.memory) / "web.npz").is_file():
        t.load(a.memory)
        print(f"It remembers {len(t.web)} sentences from before (/forget takes them away).")
    print('Tell it things, then ask something that ends in "?". /why /heard /tree /read FILE /new /forget /bye\n')
    lines, last = [], []
    while True:
        try:
            line = input("you    > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if line == "/bye":
            break
        if line.startswith("/read"):
            f = Path(line[5:].strip().strip('"')).expanduser()
            print(f"         {t.store(f.read_text(encoding='utf-8'))} sentences read; {len(t.web)} in the web" if f.is_file() else "         /read and the name of a text file")
        elif line.split(" ")[0] == "/new":
            t.new()
            t.save(a.memory)
            lines, last = [], []
            print("(a new conversation; what you told it before is kept)")
            line = line[len("/new"):].strip()                   # what is said right behind it is the first of it
        elif line == "/forget":
            t.web, t.trees = None, []
            t.new()
            t.save(a.memory)
            lines, last = [], []
            print("(all that it was told is forgotten)")
        elif line == "/heard":
            print("\n".join("         " + x for x in lines) or "         nothing yet")
        elif line == "/tree":
            print("\n".join(shown(x.root, 5) for x in last))
        elif line == "/why":
            if t.last:
                print(f"         it judged: {t.last['tag']}\n         facts it went to: {' > '.join([t.last['facts'][0][0]] + [x[2] for x in t.last['facts']]) if t.last['facts'] else 'none'}", *(f"\n         it went to: {x}" for x in t.last.get("went", ())), *(f"\n         it doubted the word '{w}' in: {x}" for x, w in t.last.get("asked for", ())), *(f"\n         it thought: {x}" for x in t.last["thoughts"]), f"\n         said it again: {t.last['again']} times" if t.last["again"] else "", "" if t.last["content"] else "\n         it doubts what it said", sep="")
        for line in line.split(" / ") if line and not line.startswith("/") else ():             # several lines at once
            before = len(t.trees)
            try:
                last = t.hear(line)
                if not last:
                    print("NAOMI  > (I could not read that)")
                elif line.endswith("?"):
                    try:
                        print("NAOMI  >", t.reply())
                    finally:
                        t.trees.pop()                           # the question is not something it was told; what was said before it on the same line is
                    if len(last) > 1:
                        lines.append(line)
                else:
                    lines.append(line)
                    print("         (heard)")
            except Exception as e:                              # one line that goes wrong does not end the conversation
                del t.trees[before:]
                print(f"NAOMI  > (something went wrong with that: {type(e).__name__}: {e})")

    t.new()
    t.save(a.memory)

if __name__ == "__main__":
    main()
