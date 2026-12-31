"""One decoder for every language: a meaning tree -> the sentences that say it, each with a weight. The encoder (``naomi.trees``) backwards.

The network knows no language. It is given what the language's own files say: its grammar table and how usual each order is (counted), and
for each node of the tree the forms that the word can take, with what each form says ("walked": past, "roja": feminine). It answers
three things for a node: on which side of its head it stands and how near to it; which of its forms it takes; and, for a somebody that the
form of a verb implies, whether it is said at all ("quiero", "I want"). A sentence is put together from these; no next word is ever guessed.

Its last layers begin at nothing, so an untrained network says exactly what the counts say, and training moves it from there.

Words come from the files read backwards: a meaning -> the words of the language that have it (the wordnet, or for a function word the entries
whose point lies near), a base form -> its forms (``lexicons/<lang>_paradigms.json.gz``). A base form that was never counted takes the endings
that base forms with its ending take. All are kept, with weights.
"""
from __future__ import annotations

import gzip
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blend import Apart, spelled_out
from .reader import CT_DIR, FN_PREFIX, _WN_POS, _form_points, _sense_space
from .tree import walk
from .trees import FACTS, FORCES, GRADED, PRONOUN, R_JOINED, R_MODIFIES, R_SPECIFIES, R_SUBJECT, RELATIONS, TAG_ID, TAGS, VERBAL, REPO, _as_helper, counted_name, grammar_table, language, meaning_of, order_facts
from .types import KIND_NAME, Node, Tree

# What a form can say, in the terms of Universal Dependencies.
SAYS = ([("Person", k) for k in "123"] + [("Number", k) for k in ("Sing", "Plur", "Dual")] + [("Gender", k) for k in ("Masc", "Fem", "Neut", "Com")]
        + [("Case", k) for k in ("Nom", "Acc", "Dat", "Gen", "Loc", "Abl", "Ins", "Ess", "Ine", "Ill", "Ela", "All", "Ade", "Par", "Voc", "Erg", "Abs", "Com")]
        + [("VerbForm", k) for k in ("Fin", "Inf", "Part", "Ger", "Conv", "Vnoun")] + [("Mood", k) for k in ("Ind", "Imp", "Sub", "Cnd", "Opt")]
        + [("Tense", k) for k in ("Past", "Pres", "Fut", "Imp")] + [("Degree", k) for k in ("Cmp", "Sup")] + [("Definite", k) for k in ("Def", "Ind")] + [("Poss", "Yes")])
SAYS_ID = {f"{k}={v}": i for i, (k, v) in enumerate(SAYS)}
FINITE, PARTICIPLE, DEGREES = SAYS_ID["VerbForm=Fin"], SAYS_ID["VerbForm=Part"], [SAYS_ID["Degree=Cmp"], SAYS_ID["Degree=Sup"]]
MEANT = [i for i, (k, _v) in enumerate(SAYS) if k in ("Person", "Number", "Gender")]        # of a pronoun these are its meaning, not its form
FORM_DIMS = sorted({d for p in _form_points().values() for d in p})
OF_DIM = np.zeros((len(SAYS), len(FORM_DIMS)), dtype=np.float32)                            # what a form says -> the USVS dimensions it lies on
for _v, _p in _form_points().items():
    for _k, _on in ((SAYS_ID.get("Tense=" + _v), _p), (SAYS_ID.get("Number=" + _v), _p)):
        for _d, _w in (_on.items() if _k is not None else ()):
            OF_DIM[_k, FORM_DIMS.index(_d)] = _w
SAID = len(FORM_DIMS) + len(DEGREES) + len(FORCES)
WIDTH = len(TAGS) + len(RELATIONS) + FACTS + 5 + SAID + 2 * len(SAYS) + 3
MOST = 24                       # forms of one word that the network looks at
CLOSED = [TAG_ID[t] for t in ("DET", "PRON", "AUX", "ADP", "CCONJ", "SCONJ", "PART")]


def said_by(says: np.ndarray, tag: int) -> np.ndarray:
    """What a form says on the USVS dimensions, as ``reader.form_of`` has it: number for a noun, time for a finite verb."""
    if tag == TAG_ID["NOUN"]:
        return says @ OF_DIM * (OF_DIM[SAYS_ID["Number=Plur"]] > 0)
    if TAGS[tag] in VERBAL:
        fin, part = says[..., [FINITE]], says[..., [PARTICIPLE]]
        # what it says where it is a finite verb: "saved" is more often a participle, and is past all the same; "saving" is never one
        return np.minimum(fin / SELDOM, 1.0) * ((says * TIME / np.maximum(fin + part, SELDOM)).clip(max=1.0) @ OF_DIM)
    return np.zeros((*says.shape[:-1], len(FORM_DIMS)), dtype=np.float32)


SELDOM = 0.1                    # a form that is a finite verb less often than this hardly counts as one
TIME = np.array([k == "Tense" for k, _v in SAYS], dtype=np.float32)


FEW = 2.0                       # how many times having met a form what others so made say is worth


# --------------------------------------------------------------------------- words: the files backwards
@dataclass
class Forms:
    """The forms one word can take: spelling, how often it was met, what it says."""
    words: List[str]
    count: np.ndarray           # [forms]
    says: np.ndarray            # [forms, SAYS]


def paradigms_of(files, tag_of=None) -> Dict[str, Dict[str, list]]:
    """part of speech -> base form -> [[spelling, count, {what it says: share}]], counted from annotated sentences."""
    from . import treebank as TB
    table = TB.load_table()
    met = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for sents in files:
        for s in sents:
            for t in s.toks:
                c = met[TB.tag_of(t, table)][t.lemma.lower()][t.form.lower()]
                c[""] += 1
                for kv in t.feats.split("|"):
                    k, _, vs = kv.partition("=")
                    for v in vs.split(","):
                        if f"{k}={v}" in SAYS_ID:
                            c[f"{k}={v}"] += 1
    return {tag: {lemma: [[w, c[""], {k: round(n / c[""], 2) for k, n in c.items() if k}] for w, c in ws.items()] for lemma, ws in sorted(ls.items())} for tag, ls in met.items()
            if tag in TAG_ID and tag != "PUNCT"}


class Paradigms:
    def __init__(self, words: Dict[str, Dict[str, list]]):
        self.words, self.known, self._endings, self.asked = words, {}, {}, {}
        self.base: Dict[Tuple[str, str], List[Tuple[str, int]]] = defaultdict(list)      # (part of speech, spelling) -> its base forms
        for tag, ls in words.items():
            for lemma, ws in ls.items():
                for w, n, _s in ws:
                    self.base[tag, w].append((lemma, n))

    @staticmethod
    def _as(rows) -> Forms:
        says = np.zeros((len(rows), len(SAYS)), dtype=np.float32)
        for i, (_w, _n, s) in enumerate(rows):
            for k, v in s.items():
                says[i, SAYS_ID[k]] = v
        return Forms([r[0] for r in rows], np.array([r[1] for r in rows], dtype=np.float32), says)

    def endings(self, tag: str) -> dict:
        """end of a base form -> what takes its place in the other forms: [(cut off, put on, how many words, what it says)], counted."""
        if tag not in self._endings:
            by = defaultdict(lambda: defaultdict(lambda: [0, 0, Counter()]))
            for lemma, ws in self.words.get(tag, {}).items():
                for w, n, s in ws:
                    k = next((i for i, (a, b) in enumerate(zip(lemma, w)) if a != b), min(len(lemma), len(w)))
                    if k < 2:
                        continue
                    for m in range(max(k - 3, 1), k + 1):
                        r = by[lemma[m:]][len(lemma) - k, w[k:]]
                        r[0] += 1
                        r[1] += min(n, 5)
                        r[2].update({f: v for f, v in s.items()})
            self._endings[tag] = {end: [(cut, put, n, {f: round(v / k, 2) for f, v in s.items()}) for (cut, put), (k, n, s) in rs.items() if k >= 2] for end, rs in by.items()}
        return self._endings[tag]

    def forms(self, tag: str, lemma: str) -> Optional[Forms]:
        """The forms of a base form: those met, and with little weight those that base forms with the same ending have."""
        if (tag, lemma) not in self.known:
            rows = {w: [w, float(n), s] for w, n, s in self.words.get(tag, {}).get(lemma, ())}
            if TAG_ID[tag] not in CLOSED and tag not in ("PROPN", "NUM", "SYM", "X", "INTJ"):
                ends = self.endings(tag)
                end = next((lemma[m:] for m in range(1, len(lemma) + 1) if sum(r[2] for r in ends.get(lemma[m:], ())) >= 20), None)
                rules = ends.get(end, [])
                total = sum(r[2] for r in rules) + 1e-9
                for cut, put, n, s in rules:
                    w = lemma[:len(lemma) - cut] + put
                    if w not in rows:
                        rows[w] = [w, 0.5 * n / total, s]
                    elif rows[w][1] >= 1:       # met a few times only: what others so made say counts too ("chased" was only met as a participle)
                        k = rows[w][1]
                        rows[w] = [w, k, {f: (k * rows[w][2].get(f, 0.0) + FEW * s.get(f, 0.0)) / (k + FEW) for f in {**rows[w][2], **s}}]
            self.known[tag, lemma] = self._as(list(rows.values())) if rows else None
        return self.known[tag, lemma]


@lru_cache(maxsize=None)
def _wordnet_of(lang: str) -> str:
    """Which wordnet has this language's words (its meanings are the same points: they are the same synsets)."""
    from nsm_ct.corpus_text import _wordnet_name
    return _wordnet_name(lang)


@lru_cache(maxsize=None)
def paradigms(lang: str) -> Paradigms:
    with gzip.open(REPO / "quantum_parser" / "lexicons" / f"{lang}_paradigms.json.gz", "rt", encoding="utf-8") as f:
        return Paradigms(json.load(f)["words"])


@lru_cache(maxsize=None)
def _function_words(lang: str) -> List[Tuple[str, frozenset, Dict[str, float]]]:
    """(word, its parts of speech, its point) for every entry of the language file that is spoken: those in brackets are not."""
    u = _sense_space()
    return [(w, frozenset(pos), u.sense_signature(sid)) for (l, w), rs in u._fn_index.items() if l == lang and "(" not in w for pos, sid in rs]


def _point(lang: str, word: str) -> Dict[str, float]:
    return next((sig for w, _pos, sig in _function_words(lang) if w == word), {})


def _apart(a: Dict[str, float], b: Dict[str, float]) -> float:
    return sum((a.get(k, 0.0) - b.get(k, 0.0)) ** 2 for k in {*a, *b})


def _within(a: Node, b: Node) -> bool:
    """Whether a function word says nothing that another in the same place does not say as well, and more ("no" beside "nunca", "ne" beside "pas")."""
    if a is b or (a.rel, a.pos) != (b.rel, b.pos) or not all(len(n.senses) == 1 and n.senses[0].startswith(FN_PREFIX) for n in (a, b)):
        return False
    p, q = (_sense_space().sense_signature(n.senses[0]) for n in (a, b))
    return p != q and all(0 < v <= q.get(k, 0.0) for k, v in p.items())


def _alike(a: Dict[str, float], b: Dict[str, float]) -> float:
    return sum(v * b.get(k, 0.0) for k, v in a.items()) / math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()) + 1e-9)


HALF = 0.5
NEAR_POINT = 0.05               # squared distance at which a point counts e times less


class Lexicon:
    """What a node can be called in a language."""

    def __init__(self, lang: str):
        self.lang, self.p = lang, paradigms(lang)

    def by_point(self, point: Dict[str, float], tag: str) -> Forms:
        """Function words, by how near their point lies to this one. One that points elsewhere (less alike than HALF) would say something else ("no" for "to").
        Which class such a word is put in is each language's own custom ("not" is a particle, "pas" an adverb): a word of another class is taken if it is clearly nearer."""
        rows, near = [], [(w, pos, sig) for w, pos, sig in _function_words(self.lang) if _alike(point, sig) > HALF or point == sig]
        far = {x: min((_apart(point, sig) for _w, pos, sig in near if x is None or x in pos), default=99.0) for x in (tag, None)}
        for w, pos, sig in near if far[tag] > far[None] + NEAR_POINT else [x for x in near if tag in x[1]]:
            for tag in [tag if tag in pos else min(pos)]:
                met = [(n, f) for lemma, n in self.p.base.get((tag, w), ()) for f in [self.p.forms(tag, lemma)]]
                says = np.mean([f.says[f.words.index(w)] for _n, f in met], axis=0) if met else np.zeros(len(SAYS), dtype=np.float32)
                rows.append((w, (sum(n for n, _f in met) + 0.5) * math.exp(-min(_apart(point, sig) / NEAR_POINT, 50)), says))
        rows = sorted(rows, key=lambda r: -r[1])
        return Forms([r[0] for r in rows], np.array([r[1] for r in rows], dtype=np.float32), np.array([r[2] for r in rows], dtype=np.float32).reshape(len(rows), len(SAYS)))

    def bases(self, senses: Sequence[str], tag: str) -> Dict[str, float]:
        """base form -> weight, for a word of an open class: the words that the language's wordnet has for these meanings, the first meanings most."""
        from nltk.corpus import wordnet as wn
        out: Dict[str, float] = {}
        for k, s in enumerate(x for x in senses if not x.startswith(FN_PREFIX)):
            for i, l in enumerate(wn.synset(s).lemma_names(_wordnet_of(self.lang))):
                l = l.lower().replace("_", " ")
                f = self.p.words.get(tag, {}).get(l)
                out[l] = out.get(l, 0.0) + (1 + math.log1p(sum(n for _w, n, _s in f) if f else 0)) / (1 + k) / (1 + i)
        total = sum(out.values()) or 1.0
        return {l: v / total for l, v in sorted(out.items(), key=lambda x: -x[1])}

    def own(self, tag: str, lemma: str, words: Sequence[str]) -> np.ndarray:
        """How much of the use of each spelling is this word's: "there" is hardly ever a way to write "they"."""
        met = [dict(self.p.base.get((tag, w), ())) for w in words]
        return np.array([(m.get(lemma, 0) + 0.01) / (sum(m.values()) + 0.01) if m else 1.0 for m in met], dtype=np.float32)

    def forms(self, n: Node, of: str) -> Forms:
        """All that the node can be called. ``of``: the language it was read in; its base form counts only there."""
        tag = n.originally or n.pos
        if n.kind == KIND_NAME:
            return Forms([n.token], np.ones(1, dtype=np.float32), np.zeros((1, len(SAYS)), dtype=np.float32))
        ours = [s for s in n.senses if s.startswith(FN_PREFIX)]
        if of == self.lang and n.lemma and n.implied is None:
            met = self.p.base.get((tag, n.token), ()) if ours else [(n.lemma, 1)]
            bases = {lemma: k / sum(m for _l, m in met) for lemma, k in sorted(met, key=lambda x: -x[1])}
        elif ours:
            f = self.by_point(_sense_space().sense_signature(ours[0]), tag)
            if len(f.words):
                return f
            bases = self.bases(n.senses, tag)
        else:
            bases = self.bases(n.senses, tag)
        got = [(v, f) for l, v in list(bases.items())[:MOST] for f in [self.p.forms(tag, l)] if f is not None]
        if not got:                             # nothing is known of it: it is said as it is
            words = list(bases)[:1] or [n.token if of == self.lang else "" if ours else n.lemma]        # or this language has no word for it
            return Forms(words, np.ones(1, dtype=np.float32), np.zeros((1, len(SAYS)), dtype=np.float32))
        got = [(v, Forms(f.words, f.count * self.own(tag, l, f.words), f.says)) for (v, f), l in zip(got, [l for l, _v in list(bases.items())[:MOST] if self.p.forms(tag, l) is not None])]
        f = Forms([w for _v, f in got for w in f.words], np.concatenate([v * f.count / f.count.sum() for v, f in got]), np.concatenate([f.says for _v, f in got]))
        if tag == PRONOUN and of == self.lang and n.token in f.words:
            return _pick(f, meant_alike(f.says, f.says[f.words.index(n.token)]))
        return f


def _pick(f: Forms, at) -> Forms:
    return Forms([f.words[i] for i in at], f.count[at], f.says[at])


def _each_use(f: Forms) -> Forms:
    """A form that is now a finite verb, now a participle, now an infinitive ("chased", "come"), as each of the verb forms that it is."""
    kinds = [i for i, (k, _v) in enumerate(SAYS) if k == "VerbForm"]
    time, of_finite = TIME.astype(bool), np.array([k in ("Person", "Number", "Mood") for k, _v in SAYS])
    words, count, says = [], [], []
    for w, n, x in zip(f.words, f.count, f.says):
        used = [k for k in kinds if x[k] > 0]
        timed = max(x[FINITE] + x[PARTICIPLE], 1e-9)
        for k in used if len(used) > 1 else [None]:
            y = x.copy()
            if k is not None:
                y[kinds] = 0.0
                y[k] = 1.0
                y[time] = x[time] / timed if k in (FINITE, PARTICIPLE) else 0.0
                y[of_finite] = x[of_finite] / x[k] if k == FINITE else 0.0
            words.append(w), count.append(n if k is None else n * x[k] / x[used].sum()), says.append(y.clip(max=1.0))
    return Forms(words, np.array(count, dtype=np.float32), np.array(says, dtype=np.float32).reshape(len(words), len(SAYS)))


def meant_alike(says: np.ndarray, one: np.ndarray) -> np.ndarray:
    """The forms of a pronoun that mean the same somebody as this one: "he", "him", but not "she"."""
    return np.flatnonzero(np.abs(says[:, MEANT] - one[MEANT]).max(1) < 0.5)


# --------------------------------------------------------------------------- order: the counts
@lru_cache(maxsize=None)
def counted_orders() -> Dict[str, Tuple[np.ndarray, float]]:
    """language -> ([head, dependent, relation, (how much rather after than before, how near before, how near after)], how much rather a pronoun that is
    subject is said than left to the form of the verb), as log-odds; 0 if unmet."""
    with gzip.open(CT_DIR / "data" / "treebank" / "counted_orders.json.gz", "rt") as f:
        d = json.load(f)
    out = {}
    for name, of in d["languages"].items():
        g = np.zeros((len(TAGS), len(TAGS), len(RELATIONS), 3), dtype=np.float32)
        out[name] = g, math.log(of["named"] / (1 - of["named"]))
        for h, t, r, _n, *p in of["links"]:
            p = np.clip(np.array(p), 0.01, 0.99)
            g[TAG_ID[d["tags"][h]], TAG_ID[d["tags"][t]], RELATIONS.index(d["relations"][r])] = np.log(p / (1 - p))
    return out


@lru_cache(maxsize=None)
def tables_of(lang: str) -> Tuple[np.ndarray, np.ndarray, float]:
    name = counted_name(lang)
    return grammar_table(name), *counted_orders()[name.split("-", 1)[1]]


# --------------------------------------------------------------------------- numbers for the network
@dataclass
class Sentence:
    """A tree as arrays, one row a node; where they stood in the sentence is for training only."""
    tag: np.ndarray
    rel: np.ndarray
    up: np.ndarray                              # row of the head, -1 at the top
    said: np.ndarray                            # [n, SAID] what is to be said beside the meaning
    name: np.ndarray
    forms: List[Optional[Forms]]
    lang: object                                # a name, or its tables (see ``tables_of``)
    unsaid: np.ndarray                          # 1: a somebody that nobody named; it may be said or not
    pos: Optional[np.ndarray] = None            # where it stood; -1 if not said
    gold: Optional[np.ndarray] = None           # which of its forms it had, -1 if there is no choice
    seen: bool = False                          # its words are among those that the forms were counted from


class Batch:
    def __init__(self, sents: Sequence[Sentence]):
        off = np.cumsum([0] + [len(s.tag) for s in sents])
        self.off, self.sents = off, sents
        self.up = np.concatenate([np.where(s.up >= 0, s.up + o, -1) for s, o in zip(sents, off)])
        x, order = [], []
        for s in sents:
            g, o, named = tables_of(s.lang) if isinstance(s.lang, str) else s.lang
            head = s.tag[np.maximum(s.up, 0)]
            top = (s.up < 0)[:, None]
            odds = np.where(top, 0.0, o[head, s.tag, s.rel])
            cells = np.where(top, 0.0, g[head, s.tag, :, s.rel])
            own, vary = np.zeros((2, len(s.tag), len(SAYS)), dtype=np.float32)
            for i, f in enumerate(s.forms):
                if f is not None and len(f.words):
                    p = f.count / f.count.sum()
                    own[i] = p @ f.says
                    vary[i] = f.says.max(0) - f.says.min(0)
            x.append(np.concatenate([np.eye(len(TAGS))[s.tag], np.eye(len(RELATIONS))[s.rel], order_facts(g)[s.tag], cells, odds / 4, s.said, own, vary, s.name[:, None], s.unsaid[:, None], named / 4 * s.unsaid[:, None]], 1))
            order.append(np.concatenate([odds, named * s.unsaid[:, None]], 1))
        self.x, self.odds = (torch.from_numpy(np.concatenate(v).astype(np.float32)) for v in (x, order))
        # the forms of all words, one after another
        self.of, says, prior, off_by = [], [], [], []
        self.start = np.zeros(off[-1], dtype=np.int64)
        for s, o in zip(sents, off):
            for i, f in enumerate(s.forms):
                self.start[o + i] = len(self.of)
                if f is not None and len(f.words) > 1:
                    self.of += [o + i] * len(f.words)
                    says.append(f.says)
                    n = np.maximum(f.count - 1, 0.5) if s.seen else f.count          # each once less, or the one asked for gives itself away
                    prior.append(np.log(n / n.sum() + 1e-4))
                    off_by.append(((said_by(f.says, int(s.tag[i])) - s.said[i, :len(FORM_DIMS)]) ** 2).sum(1) + ((f.says[:, DEGREES] - s.said[i, len(FORM_DIMS):][:len(DEGREES)]) ** 2).sum(1))
        cat = (lambda v, shape: torch.from_numpy(np.concatenate(v).astype(np.float32)) if v else torch.zeros(shape))
        self.of, self.says, self.prior, self.off_by = torch.tensor(self.of, dtype=torch.long), cat(says, (0, len(SAYS))), cat(prior, 0), cat(off_by, 0)
        self.up = torch.from_numpy(self.up)

    def to(self, dev) -> "Batch":
        for k in ("up", "x", "odds", "of", "says", "prior", "off_by"):
            setattr(self, k, getattr(self, k).to(dev, non_blocking=True))
        return self


# --------------------------------------------------------------------------- the network
class SayNet(nn.Module):
    def __init__(self, hidden: int = 192, rounds: int = 3, forms: int = 64, drop: float = 0.1, counts: bool = True):
        """``counts``: it is shown how usual each order is; without, only the grammar table that the encoder has."""
        super().__init__()
        self.counts, self.drop = counts, nn.Dropout(drop)
        self.inp = nn.Linear(WIDTH, hidden)
        self.near = nn.ModuleList(nn.Linear(3 * hidden, hidden) for _ in range(rounds))         # itself, its head, all that hangs on it
        self.norm = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(rounds))
        self.place = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))
        self.ask, self.form = nn.Linear(hidden, forms), nn.Sequential(nn.Linear(len(SAYS), forms), nn.ReLU(), nn.Linear(forms, forms))
        self.spoken = nn.Linear(hidden, 1)
        self.by_count = nn.Parameter(torch.ones(4) * float(counts))             # how much the counts weigh for side, nearness, and being said
        self.by_form = nn.Parameter(torch.tensor([1.0, 8.0]))                   # how much being usual, and saying what is meant
        for m in (self.place[2], self.ask, self.spoken):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, b: Batch):
        """-> [nodes, (log-odds of standing after its head, nearness if before, nearness if after)], [forms] scores, [nodes] log-odds of being said"""
        x, odds = b.x, b.odds
        if not self.counts:
            at = len(TAGS) + len(RELATIONS) + FACTS + 2
            x, odds = torch.cat([x[:, :at], torch.zeros_like(x[:, at:at + 3]), x[:, at + 3:-1], torch.zeros_like(x[:, -1:])], 1), torch.zeros_like(odds)
        h, has = F.relu(self.inp(x)), (b.up >= 0)
        kid, head = torch.nonzero(has)[:, 0], b.up[has]
        for lin, norm in zip(self.near, self.norm):
            under = torch.zeros_like(h).index_add_(0, head, h[kid])
            over = torch.zeros_like(h).index_add_(0, kid, h[head])
            h = norm(h + self.drop(F.relu(lin(torch.cat([h, over, under], 1)))))
        over = torch.zeros_like(h).index_add_(0, kid, h[head])
        odds = self.by_count * odds
        place = self.place(torch.cat([h, over], 1)) + odds[:, :3]
        forms = (self.ask(h)[b.of] * self.form(b.says)).sum(1) / 8 + self.by_form[0] * b.prior - self.by_form[1] * b.off_by
        return place, forms, self.spoken(h)[:, 0] + odds[:, 3]


# --------------------------------------------------------------------------- tree -> sentence
@dataclass
class Said:
    text: str
    weight: float               # share of the ways looked at
    words: List[str] = field(default_factory=list)
    nodes: List[Node] = field(default_factory=list)


def says_only_time(sig: Dict[str, float]) -> bool:
    """Whether a helper says no more than the form of a verb can: "did", "do"."""
    return any(_apart(sig, p) < NEAR_POINT for k, p in _form_points().items() if k in {v for f, v in SAYS if f == "Tense"})


@lru_cache(maxsize=None)
def _helped(lang: str) -> dict:
    """"beside": word, or kind of clause -> how often it was met with a verb whose form could say the time, and the share of those where a helper said it.
    "empty": such helpers. "after": helper -> how often it was met, and what the form of the verb beside it said."""
    f = CT_DIR / "data" / "treebank" / "counted_helpers.json"
    return json.loads(f.read_text(encoding="utf-8")).get(lang, {}) if f.exists() else {}


def beside_helper(lang: str, word: str, says: np.ndarray) -> np.ndarray:
    """How well forms of a verb go with this helper beside them, by what was counted: log-odds against each other."""
    n, met = _helped(lang).get("after", {}).get(word, (0, {}))
    if not n:
        return np.zeros(len(says))
    at = [i for i, (k, _v) in enumerate(SAYS) if k in ("VerbForm", "Tense")]
    p = (np.array([met.get("=".join(SAYS[i]), 0.0) for i in at]) * n + 0.5) / (n + 1)
    return says[:, at] @ np.log(p) + (1 - says[:, at]) @ np.log(1 - p)


def _helper(lang: str, want: Dict[str, float]) -> Optional[Dict[str, float]]:
    """The point of the helper verb of the language that says most of what is wanted, or none if none says any of it."""
    ways = [sig for w, pos, sig in _function_words(lang) if VERBAL[1] in pos] + list(_as_helper(lang).values())
    best = min(ways, key=lambda sig: _apart(want, sig), default=None)
    return best if best is not None and _apart(want, best) < _apart(want, {}) else None


class Decoder:
    def __init__(self, net: Optional[SayNet] = None):
        self.net, self.apart = (SayNet() if net is None else net).eval(), Apart()

    @classmethod
    def load(cls, path) -> "Decoder":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = SayNet(**ck["config"])
        net.load_state_dict(ck["state"])
        return cls(net)

    def spoken(self, tree: Tree, lang: str, of: str) -> Tuple[Sentence, List[Node]]:
        """What of the tree is to be said, and how far its form says it: undoes ``TreeEncoder._finish``, which put into the form of a word what
        helper verbs say, and beside it what no word says."""
        lex, nodes, rows, degrees = Lexicon(lang), [], [], list(language(lang)["degree"].values())
        forces = {meaning_of(f)[1]: k for k, f in enumerate(FORCES) if f}

        def go(n: Node, up: int, rel: str, force: int) -> None:
            silent = [c for c in n.children if c.implied is not None]
            if n.implied is not None and tuple(n.senses) in forces and any(c.implied is None for c in n.children):      # (I want) you open the door
                for c in n.children:
                    if c.implied is None:
                        go(c, up, rel, forces[tuple(n.senses)])
                return
            said = np.zeros(SAID, dtype=np.float32)
            tag, f = TAG_ID.get(n.originally or n.pos, TAG_ID["X"]), lex.forms(n, of)
            f = _each_use(f) if TAGS[tag] in VERBAL else f
            ours = [x for x in n.senses if x.startswith(FN_PREFIX)]
            for d, v in (_sense_space().sense_signature(ours[0]) if ours and TAGS[tag] in VERBAL else n.form).items():     # "was" has its time on its own point
                if d in FORM_DIMS:
                    said[FORM_DIMS.index(d)] = v
            extra = empty = None
            if TAGS[tag] in VERBAL and n.form and (not ours or n.pos == VERBAL[0]):               # "have" is a small word, but where it is what is done it is said like any other: "does not have"
                got = said_by(f.says, tag)
                best = got[int(((got - said[:len(FORM_DIMS)]) ** 2).sum(1).argmin())]
                left = {} if ours else {d: v for d, v in n.form.items() if d not in FORM_DIMS or abs(best[FORM_DIMS.index(d)] - v) > SHORT}
                extra = _helper(lang, n.form) if left else None
                kind = next((forces[tuple(c.senses)] for c in silent if tuple(c.senses) in forces), force)
                beside = [f"({FORCES[kind]})"] + [c.token for c in n.children if c.implied is None and c.kind != KIND_NAME]
                if not extra and any(_helped(lang).get("beside", {}).get(w, (0, 0.0))[1] > HALF for w in beside) and not any(c.pos == VERBAL[1] and c.implied is None for c in n.children):
                    empty = _helped(lang)["empty"]
                    extra = min((sig for _w, pos, sig in _function_words(lang) if VERBAL[1] in pos and says_only_time(sig)), key=lambda sig: _apart(n.form, sig), default=None)
                if extra:                       # the helper says it, not the verb
                    said[:len(FORM_DIMS)] = 0.0
            more = {}
            for c in silent:
                if c.rel == R_SPECIFIES and TAGS[tag] in GRADED:        # "taller" is "tall" and "more"
                    word = min(degrees, key=lambda w: _apart(_sense_space().sense_signature(c.senses[0]), _point(lang, w)))
                    d = degrees.index(word)
                    if f.says[:, DEGREES[d]].max() > SHORT:
                        said[len(FORM_DIMS) + d] = 1.0
                    else:                       # "más alto"
                        more[id(c)] = word
                elif tuple(c.senses) in forces:
                    force = forces[tuple(c.senses)]
            said[len(FORM_DIMS) + len(DEGREES) + force] = 1.0
            me = len(rows)
            nodes.append(n)
            rows.append((tag, RELATIONS.index(rel) if rel in RELATIONS else 0, up, said, n.kind == KIND_NAME, f, n.implied is not None))
            if extra:
                go(Node(R_MODIFIES, "", None, "", VERBAL[1], senses=[]), me, R_MODIFIES, 0)
                f = lex.by_point(extra, VERBAL[1])
                f = _each_use(_pick(f, [i for i, w in enumerate(f.words) if empty is None or w in empty] or np.arange(len(f.words))))
                rows[-1][3][:len(FORM_DIMS)] = said_by(f.says[int(f.count.argmax())], TAG_ID[VERBAL[1]])        # "has" is a form of now
                rows[-1] = (*rows[-1][:5], f, rows[-1][6])
            for c in n.children:
                if tuple(c.senses) in forces and c.implied is not None:
                    continue
                if c.implied is not None and c.rel != R_SUBJECT and id(c) not in more:
                    continue
                if of != lang and any(_within(c, o) for o in n.children):       # "ne ... pas": the one says all that the other does
                    continue
                go(c, me, c.rel, 0)
                if id(c) in more:
                    rows[-1] = (*rows[-1][:5], Forms([more[id(c)]], np.ones(1, dtype=np.float32), np.zeros((1, len(SAYS)), dtype=np.float32)), False)
        go(tree.root, -1, RELATIONS[0], 0)
        tag, rel, up, said, name, forms, unsaid = zip(*rows)
        return Sentence(np.array(tag), np.array(rel), np.array(up), np.stack(said), np.array(name, dtype=np.float32), list(forms), lang, np.array(unsaid, dtype=np.float32)), nodes

    @torch.no_grad()
    def say(self, tree: Tree, lang: str = "en", of: Optional[str] = None, k: int = 1, heard: Optional[dict] = None) -> List[Said]:
        """The likeliest sentences for the tree in ``lang``, best first: the best, and it with one thing said otherwise. ``of``: the language that the
        tree was read in. ``heard``: see ``spelled_out``."""
        s, nodes = self.spoken(spelled_out(tree, lang, self.apart, heard), lang, lang if of is None else of)
        b = Batch([s])
        place, form, spoken = (v.numpy() for v in self.net(b))
        after, near = place[:, 0] > 0, place[:, 1:].copy()
        joined = defaultdict(list)
        for i in np.flatnonzero((s.rel == RELATIONS.index(R_JOINED)) & (s.up >= 0)):
            joined[int(s.up[i])].append(int(i))
        for kids in joined.values():            # what is joined looks the same to the network, which says how many stand after "and": they come as they are told
            if len(kids) > 1:
                late = int(round(float((1 / (1 + np.exp(-place[kids, 0]))).sum())))
                after[kids] = np.arange(len(kids)) >= len(kids) - late
                near[kids] = near[kids].mean(0) + np.arange(len(kids))[:, None] * np.array([1e-3, -1e-3])
        pick, ways = np.zeros(len(nodes), dtype=int), []
        helper = {}
        for i, f in reversed(list(enumerate(s.forms))):         # what hangs on a word comes after it: the helper is chosen first
            if len(f.words) > 1:
                sc = form[b.start[i]:b.start[i] + len(f.words)]
                if i in helper and TAGS[s.tag[i]] == VERBAL[0]:
                    sc = sc + beside_helper(lang, helper[i], f.says)
                top = np.argsort(-sc, kind="stable")
                pick[i] = top[0]
                ways += [(float(sc[top[0]] - sc[j]), "form", i, int(j)) for j in top[1:k]]
            if TAGS[s.tag[i]] == VERBAL[1] and s.up[i] >= 0:
                helper.setdefault(int(s.up[i]), f.words[pick[i]])
        ways += [(abs(float(place[i, 0])), "side", i, not after[i]) for i in range(len(nodes)) if s.up[i] >= 0]
        silent = s.unsaid.astype(bool) & (spoken < 0)
        ways += [(abs(float(spoken[i])), "said", i, not silent[i]) for i in np.flatnonzero(s.unsaid)]
        out: Dict[str, Said] = {}
        for cost, what, i, v in [(0.0, "", 0, 0), *sorted(ways, key=lambda w: w[0])]:
            a, p, q = after.copy(), pick.copy(), silent.copy()
            if what:
                {"form": p, "side": a, "said": q}[what][i] = v
            order = [j for j in put_in_order(s.up, a, near) if not q[j]]
            words = [s.forms[j].words[p[j]] for j in order]
            text = written(words, lang)
            out.setdefault(text, Said(text, math.exp(-cost), words, [nodes[j] for j in order]))
            if len(out) >= k:
                break
        total = sum(x.weight for x in out.values())
        for x in out.values():
            x.weight = round(x.weight / total, 4)
        return list(out.values())


SHORT = 0.3                     # what a form leaves unsaid of what is meant, before a helper says it


def put_in_order(up: np.ndarray, after: np.ndarray, near: np.ndarray) -> List[int]:
    kids = defaultdict(list)
    for i, h in enumerate(up.tolist()):
        kids[h].append(i)
    out: List[int] = []

    def go(i: int) -> None:
        for side in (False, True):
            ks = sorted((c for c in kids[i] if bool(after[c]) == side), key=lambda c: near[c, int(side)], reverse=side)
            if side:
                out.append(i)
            for c in ks:
                go(c)
    go(kids[-1][0])
    return out


@lru_cache(maxsize=None)
def _writing(lang: str) -> dict:
    with open(REPO / "quantum_parser" / "lexicons" / f"{lang}.json", encoding="utf-8") as f:
        w = json.load(f).get("writing", {})
    return {"together": {tuple(v): k for k, v in w.get("written_together", {}).items()}, "endings": set(w.get("endings", ())), "before": w.get("before", {})}


def written(words: Sequence[str], lang: str) -> str:
    """As the language is written: "de el" as "del", "did n't" as "didn't"."""
    w, out = _writing(lang), []
    words = [x for x in words if x]
    words = [w["before"][x][0] if x in w["before"] and y and y[0] in w["before"][x][1] else x for x, y in zip(words, [*words[1:], ""])]       # "an owl"
    for x in words:
        if out and (out[-1], x) in w["together"]:
            out[-1] = w["together"][out[-1], x]
        elif out and x in w["endings"]:
            out[-1] += x
        else:
            out.append(x)
    return " ".join(out)
