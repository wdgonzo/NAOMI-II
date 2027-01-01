"""One encoder for every language: a sentence -> the trees it can have, each with a probability.

The network knows no language. For each word it is given only what the language's own files say: the parts of speech the word
can have (``lexicons/<lang>.json`` and counted forms), its structural subtypes, the USVS points of its possible meanings; and
for each pair of words, which relations the language's grammar (``grammars/<lang>.json``) allows between them in that order.
Spellings never reach it. Another language is another pair of files, with the same weights.

Two steps, both learned: (1) a probability for each part of speech the word can have, seen in context; (2) for a choice of
them, a head and a relation for every word. ``readings`` combines them: the likeliest trees over the likeliest choices, so that
"I saw the man with the telescope" and "they saw her duck" come out as several trees. No word is dropped or invented: every
non-punctuation token is a node of every tree. A word's meaning is never chosen here (see ``naomi.senses``).

What the form of a sentence implies is added, marked as not spoken and tied to the verb that implies it: "he laughed, and said"
has a somebody who said, "quiero" an I. It is the same variable a spoken pronoun is (somebody, already known, male). Who that
is, is not a question of form, so it is not answered here.

The form can also say something about the whole clause, and that is added in the same way, as an unspoken word with a meaning in
USVS: "open the door" is (I want) you open the door, "what a wonderful thing!" is (I feel) a wonderful thing, "did he come?" is
he came, (not known whether). No sentence carries a label for its kind. In a passive the one acted on leaves here as the object:
"the bread was eaten by a dog" has the dog as subject.
"""

from __future__ import annotations

import gzip
import re
from collections import Counter, defaultdict
import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import AFTER, BEFORE, NEG, TokenInfo, build_tree, decode_heads, tree_score
from .grammar import REPO, build_grammar_validator, load_grammar
from .reader import CT_DIR, FN_PREFIX, _PUNCT_POS, _sense_space, form_of, languages, make_node, normalize
from .tree import walk
from .types import KIND_NAME, KIND_WORD, REL_ROOT, REL_UNATTACHED, Node, Tree
from .words import GIVEN, Words

RELATIONS = (REL_ROOT, "APPOSITION", "COMPLEMENT", "COORDINATION", "DESCRIPTION", "INDIRECT_OBJECT", "MODIFICATION", "OBJECT", "PREPOSITION",
             "SPECIFICATION", "SUBJECT", "SUBORDINATION")
TAGS = ("ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X")
TAG_ID = {t: i for i, t in enumerate(TAGS)}
FACTS = 4 * len(RELATIONS)
SENSES = 4                      # the meaning of a word before it is settled: the mean of its commonest few
GAPS = (1, 2, 3, 4, 6, 9, 14, 22)


def _unspoken() -> Tuple[dict, dict, dict]:
    """What a verb and what a clause can imply, as points on the named USVS dimensions: ``data/usvs/unspoken.json``."""
    d = json.loads((CT_DIR / "data" / "usvs" / "unspoken.json").read_text(encoding="utf-8"))
    return (*({k: tuple(set(p) for p in points) for k, points in d[part]} for part in ("subjects", "clauses")), d["words"])


IMPLIED, ADDED, UNSPOKEN_WORD = _unspoken()
IMPLIED_ID = {k: i for i, k in enumerate(IMPLIED)}
R_SUBJECT, PRONOUN, ADPOSITION, VERBAL = "SUBJECT", "PRON", "ADP", ("VERB", "AUX")
SURE_ENOUGH = 0.5
GRADED, R_SPECIFIES = ("ADJ", "ADV"), "SPECIFICATION"
FORCES = tuple(ADDED)
HAS_A_SUBJECT = ("WANT", "FEEL")                # somebody wants or feels it: whoever speaks
R_OBJECT, R_INDIRECT, R_MODIFIES, R_JOINED = "OBJECT", "INDIRECT_OBJECT", "MODIFICATION", "COORDINATION"
HINTS = [("person", k) for k in ("1s", "2s", "3s", "1p", "2p", "3p")] + [("gender", k) for k in ("Masc", "Fem", "Neut")] + [
    ("form", k) for k in ("Fin", "Inf", "Part", "Ger")] + [("mood", "Imp")] + [("tag", t) for t in TAGS] + [("case", k) for k in ("Nom", "Acc", "Dat")]


@dataclass
class Option:
    """One word read as one part of speech."""
    tag: str
    subtypes: List[str]
    lemma: str
    senses: List[str]
    kind: str
    of: int = 0                 # in which of the languages given
    share: float = 1.0          # how likely the word is of that language here


@dataclass
class Word:
    token: str
    options: List[Option]       # the tagger's own choice first
    hints: Optional[np.ndarray] = None      # what its ending makes likely (``HINTS``), as weights
    known: bool = True          # some meaning of it is given, not learned; what may only be a name, a number or a sign has none to be known

    @property
    def is_node(self) -> bool:
        return self.options[0].tag != _PUNCT_POS




@lru_cache(maxsize=None)
def _spellings(lang: str) -> Tuple[Dict[str, int], int, Dict[str, Counter]]:
    """(how often each spelling was counted, all together, after two letters which letter comes how often in them)."""
    seen = GIVEN.of(lang).in_text()
    after: Dict[str, Counter] = defaultdict(Counter)
    for w in seen:
        w = f"  {w} "
        for i in range(2, len(w)):
            for k in range(3):
                after[w[i - k:i]][w[i]] += 1
    return seen, sum(seen.values()), after


@lru_cache(maxsize=100000)
def _how_usual(word: str, lang: str) -> float:
    """Log-probability of a written word in a language: counted, and for the part that was never counted by its letters. What the language
    writes as one word is as likely as its parts together ("del", "mom's")."""
    seen, total, after = _spellings(lang)
    out = 0.0
    for w in normalize(word, lang=lang).split():
        s, p = f"  {w} ", 1.0
        for i in range(2, len(s)):
            q = 1 / 256
            for k in range(3):                  # what a longer beginning has not shown yet is left to the shorter one
                c = after.get(s[i - k:i])
                if c:
                    n = sum(c.values())
                    q = (c[s[i]] + len(c) * q) / (n + len(c))
            p *= q
        out += math.log((seen.get(w, 0) + len(seen) * p) / (total + len(seen)))
    return out


@lru_cache(maxsize=None)
def _stays() -> float:
    return json.loads((CT_DIR / "data" / "treebank" / "switching.json").read_text())["share"]


def whose(words: Sequence[str], lang) -> np.ndarray:
    """[word, language]: how likely each word is of each language given, from how usual it is there and from the words around it
    (forwards and backwards through the sentence). Weights; no language is settled on."""
    names = languages(lang)
    if len(names) == 1:
        return np.ones((len(words), 1))
    before = np.array([lang[n] for n in names] if isinstance(lang, dict) else [1.0] * len(names))
    before = before / before.sum()
    step = _stays() * np.eye(len(names)) + (1 - _stays()) * before[None]
    # a sign or a number is of no language
    p = np.array([[_how_usual(w.lower(), n) if any(c.isalpha() for c in w) else 0.0 for n in names] for w in words]).reshape(len(words), len(names))
    p = np.exp(p - p.max(1, keepdims=True))
    on, back = np.empty_like(p), np.ones_like(p)
    for i in range(len(p)):
        on[i] = (on[i - 1] @ step if i else before) * p[i]
        on[i] /= on[i].sum()
    for i in range(len(p) - 2, -1, -1):
        back[i] = step @ (back[i + 1] * p[i + 1])
        back[i] /= back[i].sum()
    out = on * back
    return out / out.sum(1, keepdims=True)


def _signs(lang: str) -> Dict[str, str]:
    return language(lang)["signs"]


def _all_it_may_be(text: str, tag: str, marks: Sequence[str], maybe: Optional[Sequence[str]], lang: str, book: Words) -> List[Option]:
    """Every part of speech that a word may have, with its meanings: what it is at first sight, what the word lists have it as, all that its
    spelling was ever counted as, all that the wordnet has it as, what its form allows (a participle is an adjective too, "visiting relatives"),
    a name if it has a capital, and for a word that nothing is known of, any part of speech. Nothing is judged here: how likely each is,
    is the encoder's to say."""
    low, opts = text.lower(), []

    def add(t, of=None, marks=()):
        if t in TAG_ID and all(o.tag != t for o in opts):
            if t in (_PUNCT_POS, _NAME):
                opts.append(Option(t, list(marks), text if t == _PUNCT_POS else low, [], KIND_NAME))
                return
            lemma, senses = (low, []) if t == _NUMBER else book.meanings(low, t, lang, marks)
            opts.append(Option(t, list(marks), of.lemma if of and not senses else lemma, senses or list(of.senses if of else ()), KIND_NAME if t == _NUMBER else KIND_WORD))
    add(tag, None, marks)
    if tag != _PUNCT_POS and not (tag == _NAME and text[:1].isupper() and maybe is None):
        for t, m in book.may_be(low, lang):
            add(t, None, m)
        if maybe is not None:
            add(_NAME, None, maybe)
    if not any(c.isalnum() for c in text):
        if opts[0].tag != _PUNCT_POS and text in _DASHES and not opts[0].senses:
            opts.insert(0, Option(_PUNCT_POS, [], text, [], KIND_NAME))
        add("SYM"), add(_PUNCT_POS)
        if text in _SIGNS:                      # a sign that stands for a word is one: "sick & tired", "5 %"
            if opts[0].tag == _PUNCT_POS:
                opts.append(opts.pop(0))
            word = _signs(lang).get(text)
            if word:
                for t in ("CCONJ", "ADP"):
                    lemma, senses = book.meanings(word, t, lang)
                    if senses or t == "CCONJ":
                        add(t, Option(t, [], lemma, senses, KIND_WORD))
            add("NOUN", Option("NOUN", [], *book.meanings(word, "NOUN", lang), KIND_WORD) if word else None)
        return opts
    if any(c.isdigit() for c in text):
        for t in (_NUMBER, "NOUN", "ADJ", "SYM", _NAME, "X"):
            add(t)
        return opts
    seen, count = book.seen(low, lang), book.is_number(low, lang)
    for w in () if seen else book.other_accents(low, lang):             # typed without its accents, or with one too many
        for t in book.seen(w, lang):
            lemma, senses = (w, []) if t in (_NUMBER, _NAME) else book.meanings(w, t, lang)
            o = next((o for o in opts if o.tag == t), None)
            if o is None:
                add(t, Option(t, [], lemma, senses, KIND_WORD))
            elif not o.senses:
                o.lemma, o.senses = lemma, senses
        seen, count = seen + book.seen(w, lang), count or book.is_number(w, lang)
    for t in seen:
        add(t)
    if any(c.isalpha() for c in text):
        for t in _OPEN:
            if book.meanings(low, t, lang)[1]:
                add(t)
        if book.unknown(low, lang) and not seen:
            for t in TAGS:                              # it may be anything but a mark (X: a word of another language)
                if t not in (_PUNCT_POS, "SYM"):
                    add(t)
        verb, said = next((o for o in opts if o.tag == VERBAL[0]), None), book.suggests(low, lang)
        form = said.get("form", {})
        if verb and verb.lemma != low and (form.get("Part", 0) + form.get("Ger", 0) >= 0.05):
            add("ADJ", verb), add("NOUN", verb)
        open_ = any(o.tag in (*_OPEN, _NAME) for o in opts)
        for t, share in said.get("tag", {}).items():         # and what words with its ending are, seldom counts too
            if t in _OPEN and open_ and share >= 0.01:
                add(t, next((o for o in opts if o.tag in _OPEN and o.senses), None))
        if count:
            add(_NUMBER)
        for o in list(opts):
            for t in (*_ALSO.get(o.tag, ()), *language(lang)["also"].get(o.tag, ())) if o is opts[0] else _ALONE.get(o.tag, ()):
                add(t, o)
        if text[:1].isupper() or not seen:
            add(_NAME)
        if _ROMAN.fullmatch(text):
            add(_NUMBER)
    learned = {s for _t, _l, s in book.new(low, lang)}
    for o in opts:                              # "fun" as an adjective: the wordnet has the noun only, and means the same thing
        if o.tag in _OPEN and not o.senses:
            o.senses = list(dict.fromkeys(s for x in opts if x.tag in _OPEN and x is not o for s in x.senses if s not in learned))
    return opts


def _digits(share) -> float:
    """Short, and never nothing: rounding must not take away what is unlikely."""
    return float(f"{float(share):.4g}")


def words_of(sentence: str, lang="en", known_names=(), book: Words = GIVEN) -> List[Word]:
    """The words with all that each may be, in every one of the languages given (``languages``): "come" is to come, and to eat."""
    names = languages(lang)
    if len(names) == 1:
        return _words_of(normalize(sentence, keep_case=True, lang=names[0]), names[0], known_names, book)
    # there is one row of words, so how a word is written apart is asked of its likeliest language; all else is kept from each
    text = normalize(sentence, keep_case=True, lang=lambda ws: [names[k] for k in whose(ws, lang).argmax(1)])
    share = whose(text.split(), lang)
    out = []
    for i, same in enumerate(zip(*(_words_of(text, n, known_names, book) for n in names))):
        for k, w in enumerate(same):
            for o in w.options:
                o.of, o.share = k, float(share[i, k])
        first = sorted(range(len(names)), key=lambda k: -share[i, k])
        out.append(Word(same[0].token, [o for k in first for o in same[k].options], np.sum([s * w.hints for s, w in zip(share[i], same)], axis=0, dtype=np.float32), any(w.known for w in same)))
    return out


def _words_of(text: str, lang: str, known_names, book: Words) -> List[Word]:
    tokens, out = text.split(), []
    for text, (tag, marks, maybe) in zip(tokens, book.in_sentence(tokens, lang, known_names)):
        opts, hints, known = book.once(("o", lang, text, tag, tuple(marks), None if maybe is None else tuple(maybe)), lambda: _read_word(text, tag, marks, maybe, lang, book))
        out.append(Word(text.lower(), [Option(o.tag, list(o.subtypes), o.lemma, list(o.senses), o.kind) for o in opts], hints, known))
    return out


def _read_word(text, tag, marks, maybe, lang, book) -> Tuple[List[Option], np.ndarray, bool]:
    opts = _all_it_may_be(text, tag, marks, maybe, lang, book)
    said = book.suggests(text, lang) if opts[0].kind != KIND_NAME else {}
    return opts, np.array([said.get(k, {}).get(v, 0.0) for k, v in HINTS], dtype=np.float32), (
        all(o.kind == KIND_NAME for o in opts) or not any(c.isalpha() for c in text) or "d" in book.of(lang).entry(text.lower())
        or bool({s for o in opts for s in o.senses} - {s for _t, _l, s in book.new(text.lower(), lang)}))


@lru_cache(maxsize=None)
def grammar_table(lang: str) -> np.ndarray:
    """[head tag, dependent tag, side, relation]: 1 where the grammar file of the language allows it, 0.5 where it does so for
    some subtypes only, 0 where it has no such rule. A language without a grammar file of ours ("x-turkish", or one whose language file
    names such a table) has a table counted from its treebank (scripts/count_grammars.py)."""
    name = lang if lang.startswith(COUNTED) else language(lang)["grammar"]
    if name.startswith(COUNTED):
        return counted_tables()[name[len(COUNTED):]]
    v = build_grammar_validator(load_grammar(REPO / "quantum_parser" / "grammars" / f"{name}.json"))
    g = np.zeros((len(TAGS), len(TAGS), 2, len(RELATIONS)), dtype=np.float32)
    side, rel = {BEFORE: 0, AFTER: 1}, {r: i for i, r in enumerate(RELATIONS)}
    for edges, value in ((v.subtyped_edges, 0.5), (v.allowed_edges, 1.0)):
        for h, d, s, r in edges:
            if h in TAG_ID and d in TAG_ID and r in rel:
                g[TAG_ID[h], TAG_ID[d], side[s], rel[r]] = value
    return g


@lru_cache(maxsize=None)
def counted_tables() -> Dict[str, np.ndarray]:
    out, d = {}, {"languages": {}}
    for path in sorted((CT_DIR / "data" / "treebank").glob("counted_grammars*.json.gz")):
        with gzip.open(path, "rt") as f:
            new = json.load(f)
        d = {**new, "languages": {**d["languages"], **new["languages"]}}
    for name, rows in d["languages"].items():
        g = out[name] = np.zeros((len(TAGS), len(TAGS), 2, len(RELATIONS)), dtype=np.float32)
        for h, t, s, r, v in rows:
            g[TAG_ID[d["tags"][h]], TAG_ID[d["tags"][t]], s, RELATIONS.index(d["relations"][r])] = v
    return out


def counted_name(lang):
    """The name of the language's counted grammar table, for the net that sees the form only: a table counted from use has the links that
    people really make, where the grammar file written by hand lacks some (it has .77 of the Spanish ones)."""
    if not isinstance(lang, str):
        return lang if isinstance(lang, np.ndarray) else tuple(map(counted_name, lang))
    name = lang if lang.startswith(COUNTED) else language(lang)["grammar"]
    return name if name.startswith(COUNTED) else COUNTED + name.split("_")[0]


def order_facts(g: np.ndarray) -> np.ndarray:
    """[tag, facts]: on which side, and as what, the grammar lets a word of this class take others and be taken. This is how a
    word "knows" the word order of its language."""
    return np.concatenate([g.max(1).reshape(len(g), -1), g.max(0).reshape(len(g), -1)], 1)


@lru_cache(maxsize=None)
def _order_facts_of(lang: str) -> np.ndarray:
    return order_facts(grammar_table(lang))


@lru_cache(maxsize=None)
def language(lang: str) -> dict:
    """What the language's lexicon file says about the language itself: ``grammar``, the name of its grammar file."""
    with open(REPO / "quantum_parser" / "lexicons" / f"{lang}.json", encoding="utf-8") as f:
        d = json.load(f)
    return {"grammar": d["grammar"], "degree": {k: v for k, v in d.get("degree", {}).items() if k != "_doc"}, "signs": d.get("writing", {}).get("signs", {}), "also": d.get("also", {})}


@lru_cache(maxsize=None)
def degree_of(lang: str, word: str, lemma: str) -> Tuple[str, float]:
    """(the word whose meaning this form of an adjective or adverb adds, how sure): "taller" is "tall" and "more"."""
    means, likely = language(lang)["degree"], GIVEN.suggests(word, lang).get("degree", {})
    best = max(means, key=lambda k: likely.get(k, 0.0), default="")
    return (means[best], likely[best]) if best and lemma != word and likely.get(best, 0.0) >= SURE_ENOUGH else ("", 0.0)


@lru_cache(maxsize=None)
def unspoken(lang: str, kind: str) -> Tuple[str, Tuple[str, ...]]:
    """(word to show, meaning) of an implied somebody: one point, the language's own. ``unspoken.json`` names the language file's
    entry for it, or else it is the word of the language that lies nearest to the points given there."""
    usvs = _sense_space()
    name = UNSPOKEN_WORD.get(kind)
    if name:
        return name.strip("()"), (f"{FN_PREFIX}{lang}.{name}.1",)
    (dims,) = IMPLIED[kind]

    def near(s: str) -> float:
        sig = usvs.sense_signature(s)
        return sum(sig.get(d, 0.0) for d in dims) / (len(dims) * sum(v * v for v in sig.values())) ** 0.5
    best = max((s for s in usvs.sense_ids if s.startswith(f"{FN_PREFIX}{lang}.") and "(" not in s), key=near)
    return best.split(".")[2], (best,)


SPEAKER = "I"
COUNTED = "x-"
_OPEN = ("NOUN", "VERB", "ADJ", "ADV")
_NAME, _NUMBER = "PROPN", "NUM"
_CLASSES = json.loads((CT_DIR / "data" / "word_classes.json").read_text(encoding="utf-8"))
_SIGNS, _DASHES, _ALSO, _ROMAN = frozenset(_CLASSES["signs"]), frozenset(_CLASSES["dashes"]), _CLASSES["also"], re.compile(_CLASSES["roman"])
LEAST = 1e-9                    # so that a share can be taken the logarithm of
_ALONE = _CLASSES["also_beside"]
POSSIBLE = 0.25                 # how much of a word's shares comes from the net that sees the form only
OFFERED = 0.00003                 # a head with less than this share is not offered to the mind. What a word may BE is never left out: all that the wordnet has


@lru_cache(maxsize=None)
def _as_helper(lang: str) -> dict:
    """What a word says as a helper of another verb where that is not what it says alone: "is singing" is singing, now."""
    return json.loads((REPO / "quantum_parser" / "lexicons" / f"{lang}.json").read_text(encoding="utf-8")).get("as_helper", {})


@lru_cache(maxsize=None)
def meaning_of(kind: str) -> Tuple[str, Tuple[str, ...]]:
    """(word to show, meaning) of what is added: the meaning a named dimension was first anchored at (``ext_axes.json``), or the
    function word that is exactly that point."""
    usvs, (dims,) = _sense_space(), ADDED[kind]
    if len(dims) == 1 and usvs.named.get(next(iter(dims))):
        s = usvs.named[next(iter(dims))][0]
        return s.split(".")[0], (s,)
    s = next(s for s in usvs.sense_ids if s.startswith(FN_PREFIX) and set(usvs.sense_signature(s)) == dims)
    return s.split(".")[2], (s,)


# --------------------------------------------------------------------------- numbers for the network
class Points:
    """USVS points of (meanings, subtypes), kept sparse: row 0 is no meaning."""

    def __init__(self, usvs):
        self.usvs, self.row, self.idx, self.val = usvs, {}, [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.float32)]

    def add(self, o: Option) -> int:
        if not o.senses or o.kind == KIND_NAME:
            return 0
        ours = [s for s in o.senses if s.startswith(FN_PREFIX)]            # for the encoder, what the language file says goes first
        key = (tuple((ours or o.senses)[:SENSES]), tuple(sorted(o.subtypes)))
        if key not in self.row:
            vs = [v for v in (self.usvs.form_dense(s, key[1]) for s in key[0]) if v is not None]
            m = np.mean(vs, axis=0) if vs else np.zeros(1, dtype=np.float32)
            at = np.flatnonzero(m)
            self.row[key] = len(self.idx)
            self.idx.append(at.astype(np.int64))
            self.val.append(m[at].astype(np.float32))
        return self.row[key]


@dataclass
class Numbers:
    """A sentence as arrays; ``o`` runs over (word, option)."""
    n: int
    node: np.ndarray
    word: np.ndarray            # [O] which word
    tag: np.ndarray             # [O]
    first: np.ndarray           # [O] 1 for the tagger's own choice
    point: np.ndarray           # [O]
    name: np.ndarray            # [O]
    subs: List[List[int]]       # per option
    where: Dict[Tuple[int, int], int] = field(default_factory=dict)       # (word, tag) -> option row, of the likeliest language
    hints: Optional[np.ndarray] = None                                    # [word, HINTS]
    of: Optional[np.ndarray] = None                                       # [O] in which of the languages given
    share: Optional[np.ndarray] = None                                    # [O] how likely the word is of that language
    part: Optional[np.ndarray] = None                                     # [O] log-share of the languages in which the word is this part of speech

    def __post_init__(self):
        if self.of is None:
            self.of, self.share = np.zeros(len(self.word), dtype=np.int64), np.ones(len(self.word), dtype=np.float32)
        same = self.word * len(TAGS) + self.tag
        self.part = np.log(self.share / np.bincount(same, self.share, self.n * len(TAGS))[same])


def numbers(words: Sequence[Word], points: Points, sub_id: Dict[str, int]) -> Numbers:
    rows = [(i, k, o) for i, w in enumerate(words) for k, o in enumerate(w.options)]
    return Numbers(len(words), np.array([w.is_node for w in words]), np.array([i for i, _k, _o in rows]),
                   np.array([TAG_ID[o.tag] for _i, _k, o in rows]), np.array([k == 0 for _i, k, _o in rows], dtype=np.float32),
                   np.array([points.add(o) for _i, _k, o in rows]), np.array([o.kind == KIND_NAME for _i, _k, o in rows], dtype=np.float32),
                   [[sub_id[s] for s in o.subtypes if s in sub_id] for _i, _k, o in rows],
                   {(i, TAG_ID[o.tag]): r for r, (i, _k, o) in reversed(list(enumerate(rows)))},
                   np.stack([w.hints if w.hints is not None else np.zeros(len(HINTS), dtype=np.float32) for w in words]),
                   np.array([o.of for _i, _k, o in rows]), np.array([max(o.share, LEAST) for _i, _k, o in rows], dtype=np.float32))


class Batch:
    """``pick``: per sentence the option row chosen for each word, or None for all of them at once. ``langs``: per sentence the
    language whose grammar file counts, or a grammar table (training makes up word orders, see scripts/train_trees.py), or several of
    them: what a word may take is then what the language it is read in lets it take."""

    def __init__(self, items: Sequence[Numbers], points: Points, n_sub: int, langs: Sequence, meanings: bool = True, device="cpu"):
        self.device = device
        self.meanings = meanings                # a net that sees the form only has no use for them
        self.B, self.T = len(items), max(x.n for x in items)
        self.items, self.points, self.n_sub = items, points, n_sub
        self.tables = [[grammar_table(g) if isinstance(g, str) else g for g in languages(gs)] for gs in langs]
        self.facts = [[_order_facts_of(g) if isinstance(g, str) else order_facts(g) for g in languages(gs)] for gs in langs]
        self.lens = torch.tensor([x.n for x in items])
        self.node = torch.zeros(self.B, self.T, dtype=torch.bool)
        for b, x in enumerate(items):
            self.node[b, :x.n] = torch.from_numpy(x.node)
        self.node = self.node.to(device)

    def inputs(self, pick: Optional[Sequence[np.ndarray]] = None):
        """-> tags [B,T,2*tags + order facts], subtypes [B,T,S], name [B,T,1], and the sparse meaning (word slot, axis, value)."""
        tags = np.zeros((self.B, self.T, 2 * len(TAGS) + FACTS + len(HINTS)), dtype=np.float32)
        subs = np.zeros((self.B, self.T, self.n_sub), dtype=np.float32)
        name = np.zeros((self.B, self.T, 1), dtype=np.float32)
        rows = [np.arange(len(x.word)) if pick is None else pick[b] for b, x in enumerate(self.items)]
        for b, x in enumerate(self.items):
            tags[b, :x.n, -len(HINTS):] = x.hints
        cut = (lambda what: np.concatenate([what(x)[r] for x, r in zip(self.items, rows)]))
        b, i, t, point = np.repeat(np.arange(self.B), [len(r) for r in rows]), cut(lambda x: x.word), cut(lambda x: x.tag), cut(lambda x: x.point)
        slot = b * self.T + i
        share = cut(lambda x: x.share) if pick is None else np.ones(len(slot), dtype=np.float32)
        part = (share / np.bincount(slot, share, self.B * self.T)[slot]).astype(np.float32)
        np.add.at(tags, (b, i, t), share)
        if pick is None:
            np.add.at(tags, (b, i, len(TAGS) + t), share * cut(lambda x: x.first))
        facts = np.concatenate([np.stack(f)[x.of[r], x.tag[r]] for f, x, r in zip(self.facts, self.items, rows)])
        np.add.at(tags, (b, i, slice(2 * len(TAGS), 2 * len(TAGS) + FACTS)), facts * part[:, None])
        np.maximum.at(name, (b, i, 0), share * cut(lambda x: x.name))
        if self.n_sub:
            for k, q in enumerate([x.subs[r] for x, rs in zip(self.items, rows) for r in rs]):
                if q:
                    subs[b[k], i[k], q] = 1.0
        off, ax, val = np.zeros(self.B * self.T, dtype=np.int64), [], []
        if self.meanings:
            for k in np.flatnonzero(point):
                p = point[k]
                ax.append(self.points.idx[p])
                val.append(self.points.val[p] * part[k])
                off[slot[k]] += len(self.points.idx[p])
        starts = np.concatenate([[0], np.cumsum(off)[:-1]])
        cat = (lambda xs, t: torch.from_numpy(np.concatenate(xs)) if xs else torch.zeros(0, dtype=t))
        return tuple(x.to(self.device) for x in (torch.from_numpy(tags), torch.from_numpy(subs), torch.from_numpy(name), cat(ax, torch.long),
                                                 torch.from_numpy(starts), cat(val, torch.float32)))

    def kinds(self) -> torch.Tensor:
        """[B, language, T, parts of speech]: how likely the word is of the language, wherever it can be this in it; else 0."""
        out = np.zeros((self.B, max(map(len, self.tables)), self.T, len(TAGS)), dtype=np.float32)
        for b, x in enumerate(self.items):
            out[b, x.of, x.word, x.tag] = x.share
        return torch.from_numpy(out).to(self.device)

    def allowed(self, pick: Sequence[np.ndarray]) -> torch.Tensor:
        """[B, T dependent, T head, relations] as the grammar has it of the language that the head is read in."""
        t, of = np.full((self.B, self.T), TAG_ID[_PUNCT_POS]), np.zeros((self.B, self.T), dtype=np.int64)
        for b, x in enumerate(self.items):
            t[b, :x.n], of[b, :x.n] = x.tag[pick[b]], x.of[pick[b]]
        dep, head = t[:, :, None], t[:, None, :]
        side = (np.arange(self.T)[:, None] > np.arange(self.T)[None, :]).astype(np.int64)[None]
        out = np.empty((self.B, self.T, self.T, len(RELATIONS)), dtype=np.float32)
        for b, gs in enumerate(self.tables):
            for k, g in enumerate(gs):
                np.copyto(out[b], g[head[b], dep[b], side[0]], where=(of[b] == k)[None, :, None])
        return torch.from_numpy(out).to(self.device)


def gap_ids(T: int) -> torch.Tensor:
    d = np.arange(T)[None, :] - np.arange(T)[:, None]
    k = np.searchsorted(GAPS, np.abs(d), side="right")
    return torch.from_numpy(np.where(d < 0, k, k + len(GAPS) + 1))


# --------------------------------------------------------------------------- the network
class TreeNet(nn.Module):
    def __init__(self, n_sub: int, n_axes: int, meaning: int = 96, hidden: int = 160, tag_hidden: int = 96, arc: int = 128, rel: int = 64,
                 drop: float = 0.3, layers: int = 2, plain: bool = False):
        """``plain``: it is shown the form of the sentence only (parts of speech, endings, order, what the grammar allows), not what the
        words mean nor which part of speech is usual. So it tells what the form leaves open, where a net that knows the words is sure."""
        super().__init__()
        self.plain = plain
        R = len(RELATIONS)
        self.meaning = nn.EmbeddingBag(n_axes, meaning, mode="sum", include_last_offset=False)
        nn.init.normal_(self.meaning.weight, std=0.1)
        self.tag_in = nn.Linear(2 * len(TAGS) + FACTS + len(HINTS) + n_sub + 1 + meaning, 128)
        self.tag_lstm = nn.LSTM(128, tag_hidden, 1, batch_first=True, bidirectional=True)
        self.tag_out = nn.Linear(2 * tag_hidden + 128, len(TAGS))
        self.inp = nn.Linear(2 * len(TAGS) + FACTS + len(HINTS) + n_sub + 1 + meaning, 192)
        self.lstm = nn.LSTM(192, hidden, layers, batch_first=True, bidirectional=True, dropout=drop)
        self.drop = nn.Dropout(drop)
        h = 2 * hidden
        self.dep, self.head = nn.Linear(h, arc), nn.Linear(h, arc)
        self.root = nn.Parameter(torch.zeros(arc))
        self.U = nn.Parameter(torch.zeros(arc, arc))
        nn.init.xavier_uniform_(self.U)
        self.head_bias = nn.Linear(arc, 1)
        self.gap = nn.Embedding(2 * (len(GAPS) + 1), 1)
        self.rdep, self.rhead = nn.Linear(h, rel), nn.Linear(h, rel)
        self.rroot = nn.Parameter(torch.zeros(rel))
        self.rout = nn.Sequential(nn.Linear(3 * rel, rel), nn.ReLU(), nn.Linear(rel, R))
        self.imp = nn.Sequential(nn.Linear(h + len(HINTS), rel), nn.ReLU(), nn.Linear(rel, len(IMPLIED)))
        self.how = nn.Sequential(nn.Linear(h + len(HINTS), rel), nn.ReLU(), nn.Linear(rel, len(FORCES) + 2))
        # what the grammar file allows, and how much that counts: learned, the same for every language
        self.g_arc = nn.Linear(R + 1, 1, bias=False)
        self.g_rel = nn.Parameter(torch.ones(R))
        nn.init.zeros_(self.g_arc.weight)

    def _read(self, x, layer, lstm, lens):
        tags, subs, name, ax, off, val = x
        B, T = tags.shape[:2]
        if self.plain:
            m = tags.new_zeros(B, T, self.meaning.weight.shape[1])
            tags = torch.cat([tags[..., :len(TAGS)], torch.zeros_like(tags[..., len(TAGS):2 * len(TAGS)]), tags[..., 2 * len(TAGS):]], -1)
        else:
            m = self.meaning(ax, off, per_sample_weights=val).view(B, T, -1)
        h = self.drop(F.relu(layer(torch.cat([tags, subs, name, m], -1))))
        p = nn.utils.rnn.pack_padded_sequence(h, lens, batch_first=True, enforce_sorted=False)
        return h, nn.utils.rnn.pad_packed_sequence(lstm(p)[0], batch_first=True, total_length=T)[0]

    def tags(self, x, lens, kinds):
        """Log-probability over the parts of speech each word can have, by language: [B, language, T, parts of speech]. Within a language it
        chooses among what the word can be there; the languages have the shares that they came with (``Batch.kinds``)."""
        h, o = self._read(x, self.tag_in, self.tag_lstm, lens)
        s, can, share = self.tag_out(self.drop(torch.cat([h, o], -1)))[:, None], kinds > 0, kinds.amax(-1, keepdim=True)
        s = F.log_softmax(s.masked_fill(~can & can.any(-1, keepdim=True), NEG), -1)
        return s + torch.where(share > 0, share, share.amax(1, keepdim=True) <= 0).clamp(min=LEAST).log()       # an empty place at the end: no matter

    def arcs(self, x, lens, node, allowed):
        """-> states, log-probabilities [B, T dependent, 1+T head]; head 0 is the top of the sentence."""
        H = self.drop(self._read(x, self.inp, self.lstm, lens)[1])
        T = H.shape[1]
        d = self.drop(F.relu(self.dep(H)))
        h = self.drop(F.relu(self.head(H)))
        h = torch.cat([self.root.expand(len(h), 1, -1), h], 1)
        s = torch.einsum("bid,de,bje->bij", d, self.U, h) + self.head_bias(h).transpose(1, 2)
        some = allowed.amax(-1, keepdim=True)
        s = torch.cat([s[:, :, :1], s[:, :, 1:] + self.gap(gap_ids(T).to(s.device))[..., 0] + self.g_arc(torch.cat([allowed, some], -1))[..., 0]], 2)
        ok = torch.cat([torch.ones_like(node[:, :, None]), node[:, None, :] & ~torch.eye(T, dtype=torch.bool, device=node.device)], 2)
        return H, F.log_softmax(s.masked_fill(~ok, NEG), -1)

    def implied(self, H, x, b, at):
        """Log-probability of each kind of unspoken subject (``IMPLIED``), for pairs (sentence, verb)."""
        return F.log_softmax(self.imp(torch.cat([H[b, at], x[0][b, at, -len(HINTS):]], -1)), -1)

    def said(self, H, x, b, at):
        """For words (sentence, position): log-probability of what the form adds to a clause it heads (``FORCES``); score that it is a passive verb;
        score that it is a preposition bringing in who does it."""
        s = self.how(torch.cat([H[b, at], x[0][b, at, -len(HINTS):]], -1))
        return F.log_softmax(s[:, :len(FORCES)], -1), s[:, -2], s[:, -1]

    def rels(self, H, allowed, b, dep, head):
        """Log-probability of each relation, for triples (sentence, dependent, head as in ``arcs``)."""
        d = F.relu(self.rdep(H))[b, dep]
        h = torch.cat([self.rroot.expand(len(H), 1, -1), F.relu(self.rhead(H))], 1)[b, head]
        s = self.rout(torch.cat([d, h, d * h], -1))
        g = allowed[b, dep, (head - 1).clamp(min=0)] * (head > 0)[:, None]
        s = s + self.g_rel * g
        top = torch.zeros_like(s, dtype=torch.bool)
        top[:, 0] = True
        return F.log_softmax(s.masked_fill(top != (head == 0)[:, None], NEG), -1)


@dataclass
class Reading:
    tree: Tree
    prob: float                 # share of the readings looked at


class TreeEncoder:
    def __init__(self, net: TreeNet, sub_id: Dict[str, int], usvs, meta: Optional[dict] = None):
        self.net, self.sub_id, self.points, self.meta = net.eval(), sub_id, Points(usvs), meta or {}
        self.device = "cpu"
        self.form: Optional["TreeEncoder"] = None       # a net that sees the form only: what is possible, beside what is likely

    def to(self, device) -> "TreeEncoder":
        self.device = device
        self.net.to(device)
        if self.form is not None:
            self.form.to(device)
        return self

    # ---- files: axes are saved by name, so a rebuilt USVS keeps what was learned on the axes it still has
    def save(self, path) -> None:
        torch.save(self.kept(), path)

    def kept(self) -> dict:
        used = np.flatnonzero(self.net.meaning.weight.detach().abs().sum(1).numpy() > 0)
        st = {k: v.half() if v.is_floating_point() else v for k, v in self.net.state_dict().items() if k != "meaning.weight"}
        return {"state": st, "hints": len(HINTS), "axes": [self.points.usvs.axes[i] for i in used], "meaning": self.net.meaning.weight.detach()[used].half(),
                    "subtypes": self.sub_id, "config": self.meta.get("config", {}), "meta": self.meta, "form": self.form and self.form.kept()}

    @classmethod
    def load(cls, path, usvs) -> "TreeEncoder":
        return cls.of(torch.load(path, map_location="cpu", weights_only=False), usvs)

    @classmethod
    def of(cls, ck: dict, usvs) -> "TreeEncoder":
        net = TreeNet(len(ck["subtypes"]), len(usvs.axes), **ck["config"])
        at = {a: i for i, a in enumerate(usvs.axes)}
        w = torch.zeros_like(net.meaning.weight)
        for a, row in zip(ck["axes"], ck["meaning"].float()):
            if a in at:
                w[at[a]] = row
        state = {**{k: v.float() if v.is_floating_point() else v for k, v in ck["state"].items()}, "meaning.weight": w}
        more = len(HINTS) - ck.get("hints", len(HINTS) - 3)
        if more:                                        # word forms tell more than when it was trained: nothing learned of that yet
            end = 2 * len(TAGS) + FACTS + len(HINTS) - more
            for k in ("tag_in.weight", "inp.weight"):
                v = state[k]
                state[k] = torch.cat([v[:, :end], v.new_zeros(len(v), more), v[:, end:]], 1)
            for k in ("imp.0.weight", "how.0.weight"):
                state[k] = torch.cat([state[k], state[k].new_zeros(len(state[k]), more)], 1)
        net.load_state_dict(state)
        me = cls(net, ck["subtypes"], usvs, ck["meta"])
        me.form = cls.of(ck["form"], usvs) if ck.get("form") else None
        return me

    def _tags(self, x: Numbers, bt: Batch, other) -> np.ndarray:
        """Log-share of the parts of speech that every word may be."""
        each = self.net.tags(bt.inputs(), bt.lens, bt.kinds())[0]
        if other is not None:
            each = torch.logaddexp(each + math.log(1 - POSSIBLE), self.form.net.tags(other.inputs(), other.lens, other.kinds())[0] + math.log(POSSIBLE))
        lp = each.logsumexp(0).cpu().numpy()
        x.part = each.cpu().numpy()[x.of, x.word, x.tag] - lp[x.word, x.tag]
        return lp

    @torch.no_grad()
    def shares(self, words: List[Word], lang: str = "en"):
        """(shares of the parts of speech [words, tags], shares of the links [words, 1 + words, relations]), as they are offered."""
        x, _bt, other = self._batches(words, lang)
        lp = self._tags(x, _bt, other)
        return np.exp(lp), self._links(words, x, lp, self._choices(x, lp, 1)[0][1], lang)

    def _links(self, words: List[Word], x: Numbers, lp: np.ndarray, pick: np.ndarray, lang) -> np.ndarray:
        """How likely every word hangs on every other, as what: with the likeliest parts of speech, and with each other one that a word may
        be, one word at a time, so that no part of speech is offered without its places."""
        picks, w = [pick], [1.0]
        for r in range(len(x.word)):
            i = x.word[r]
            if r != pick[i] and x.node[i] and x.share[r] >= OFFERED:
                p = pick.copy()
                p[i] = r
                picks.append(p), w.append(float(np.exp(lp[i, x.tag[r]] + x.part[r] - lp[i, x.tag[pick[i]]] - x.part[pick[i]])))
        w = torch.tensor(w, device=self.device) / sum(w)
        out, n = torch.zeros(x.n, 1 + x.n, len(RELATIONS), device=self.device), len(picks)
        for net, f, part, name in [(self.net, self, 1.0 if self.form is None else 1 - POSSIBLE, lang)] + (
                [] if self.form is None else [(self.form.net, self.form, POSSIBLE, counted_name(lang))]):
            y = x if f is self else numbers(words, f.points, f.sub_id)
            bt = Batch([y] * n, f.points, len(f.sub_id), [name] * n, not net.plain, self.device)
            allowed = bt.allowed(picks)
            H, arc = net.arcs(bt.inputs(picks), bt.lens, bt.node, allowed)
            p = arc.exp() * w[:, None, None]
            b, d, h = torch.nonzero((p > OFFERED / 100) & bt.node[:, :, None], as_tuple=True)
            out.index_put_((d, h), part * p[b, d, h][:, None] * net.rels(H, allowed, b, d, h).exp(), accumulate=True)
        return out.cpu().numpy()

    def _batches(self, words, lang):
        x = numbers(words, self.points, self.sub_id)
        bt = Batch([x], self.points, len(self.sub_id), [lang], device=self.device)
        if self.form is None:
            return x, bt, None
        f = self.form
        return x, bt, Batch([numbers(words, f.points, f.sub_id)], f.points, len(f.sub_id), [counted_name(lang)], device=self.device)

    def _heads(self, pick, bt: Batch, other):
        """(states, what the grammar allows, shares of the heads, log-shares by the net that knows the words)"""
        allowed = bt.allowed([pick])
        H, arc = self.net.arcs(bt.inputs([pick]), bt.lens, bt.node, allowed)
        p = arc[0].exp()
        if other is not None:
            p = (1 - POSSIBLE) * p + POSSIBLE * self.form.net.arcs(other.inputs([pick]), other.lens, other.node, other.allowed([pick]))[1][0].exp()
        return H, allowed, p.cpu().numpy(), arc.cpu()

    # ---- sentence -> trees
    @torch.no_grad()
    def readings(self, sentence: str, lang: str = "en", known_names=(), k: int = 6, words: Optional[List[Word]] = None,
                 grammar: Optional[str] = None, surface: bool = False, book: Words = GIVEN) -> List[Reading]:
        """The likeliest trees, best first; their probabilities add up to 1. ``surface``: only what is spoken, as it is spoken (to compare
        with a treebank)."""
        words = words_of(sentence, lang, known_names, book) if words is None else words
        if not any(w.is_node for w in words):
            return []
        x, bt, other = self._batches(words, lang if grammar is None else grammar)
        lps = self._tags(x, bt, other)
        picks = self._choices(x, lps, k)
        found: Dict[tuple, Tuple[float, dict, dict, np.ndarray]] = {}
        many = np.exp([lp for lp, _p in picks])
        many = many / many.sum()
        for share, (lp, pick) in zip(many, picks):
            H, allowed, offered, arc = self._heads(pick, bt, other)
            for heads in self._k_best(arc[0].numpy(), np.flatnonzero(x.node), k):
                dep = sorted(heads)
                r = self.net.rels(H, allowed, *(torch.tensor(q, device=self.device) for q in ([0] * len(dep), dep, [heads[i] for i in dep]))).cpu()
                best, at = r.max(-1)
                rels = {i: RELATIONS[int(a)] for i, a in zip(dep, at)}
                score = lp + sum(float(arc[0, i, heads[i]]) for i in dep) + float(best.sum())
                key = (tuple(pick), tuple(sorted(heads.items())))
                found[key] = (score, heads, rels, pick)
        top = sorted(found.values(), key=lambda f: -f[0])[:k]
        p = np.exp([f[0] - top[0][0] for f in top])
        out = []
        for q, (_s, heads, rels, pick) in zip(p / p.sum(), top):
            infos = []
            for w, o in zip(words, self._read_as(words, pick)):
                infos.append(TokenInfo(w.token, o.tag, list(o.subtypes), o.kind, book.held(o, w, languages(lang)[o.of]), o.lemma))
            tree = build_tree(sentence, infos, heads, rels)
            if not out:
                self._open(tree, words, x, pick, lps, self._links(words, x, lps, pick, lang if grammar is None else grammar), heads, languages(lang), book)
            self._finish(tree, x, pick, bt if other is None else other, languages(lang), surface)
            out.append(Reading(tree, float(q)))
        return out

    @torch.no_grad()
    def otherwise(self, sentence: str, at: int, lang: str = "en", known_names=(), book: Words = GIVEN, but: Optional[Tree] = None) -> List[Tree]:
        """The sentence with its word number ``at`` as each part of speech that it may be and is not in ``but``, the likeliest first: all else hangs as it then hangs best."""
        words = words_of(sentence, lang, known_names, book)
        if not 0 <= at < len(words) or not words[at].is_node:
            return []
        x, bt, other = self._batches(words, lang)
        lp = self._tags(x, bt, other)[at]
        taken = {m.pos for n, _d, _p in (walk(but.root) if but is not None else ()) for m in (n, *n.folded) if m.token_index == at and m.implied is None}
        every, out = words[at].options, []
        for tag in sorted({o.tag for o in every} - taken, key=lambda t: -lp[TAGS.index(t)]):
            words[at].options = [o for o in every if o.tag == tag]
            out += [r.tree for r in self.readings(sentence, lang, known_names, k=1, words=words, book=book)]
        words[at].options = every
        return out

    @staticmethod
    def _read_as(words, pick) -> List[Option]:
        every = [o for w in words for o in w.options]
        return [every[r] for r in pick]

    def _open(self, tree: Tree, words, x: Numbers, pick, kinds, share, heads, langs: Sequence[str], book: Words) -> None:
        """What else every word may hang on, as what, and what else it may be: for a word that nobody knows that is every part of speech, each
        with a meaning that is still open, and a name."""
        own, chosen = {n.token_index: n for n, _d, _p in walk(tree.root) if n.token_index is not None}, self._read_as(words, pick)
        for i in map(int, np.flatnonzero(x.node)):
            first = (heads[i], RELATIONS.index(own[i].rel) if own[i].rel in RELATIONS else 0)
            here = [(int(h), int(r)) for h, r in zip(*np.nonzero(share[i] >= OFFERED)) if (h, r) != first]
            total = float(share[i][first] + sum(share[i][q] for q in here)) + 1e-9
            tree.open.append((i, heads[i] - 1, own[i].rel, _digits(share[i][first] / total)))
            tree.open += [(i, h - 1, RELATIONS[r], _digits(share[i, h, r] / total)) for h, r in sorted(here, key=lambda q: -share[i][q])]
            none = 0.0                                          # how likely it is something that has no meaning of its own: a name, a foreign word
            for o, r in zip(words[i].options, np.flatnonzero(x.word == i)):
                senses = book.held(o, words[i], langs[o.of])
                if o is chosen[i] or senses == list(own[i].senses) and own[i].kind != KIND_NAME:      # (read as a number, "a" says nothing of "the")
                    continue
                p = float(np.exp(kinds[i, x.tag[r]] + x.part[r]))
                if senses:
                    own[i].also.append((_digits(p), o.lemma, senses, form_of(words[i].token, o.tag, senses, langs[o.of])))
                else:
                    none += p
            if none:
                own[i].also.append((_digits(none), words[i].token, [], {}))

    def _finish(self, tree: Tree, x: Numbers, pick, bt: Batch, langs: Sequence[str], surface: bool) -> None:
        """What the form of the sentence says beyond its words: unspoken subjects, what each clause does, who acts in a passive."""
        if surface:
            return
        net = self.net if self.form is None else self.form.net          # what the form adds is asked of the net that sees the form only
        inp = bt.inputs([pick])
        H, _arc = net.arcs(inp, bt.lens, bt.node, bt.allowed([pick]))
        zero, each = torch.zeros(x.n, dtype=torch.long, device=self.device), torch.arange(x.n, device=self.device)
        kinds = net.implied(H, inp, zero, each).exp().cpu().numpy()
        force, passive, agent = (q.cpu() for q in net.said(H, inp, zero, each))
        force, passive, agent = force.exp().numpy(), torch.sigmoid(passive).numpy(), torch.sigmoid(agent).numpy()
        free = [x.n]                                            # the next number for a node that is not a word

        def lang_of(n: Node) -> str:
            """The language that this word is read in."""
            return langs[x.of[pick[n.token_index]] if n.token_index is not None and n.token_index < x.n else 0]

        def verb(n: Node) -> bool:
            return n.token_index is not None and n.token_index < x.n and TAGS[x.tag[pick[n.token_index]]] in VERBAL

        def either(at, other, p: float) -> None:
            """The places that ``at`` tells are ``other`` with the chance p: both are kept, the likelier first."""
            rows = []
            for i, h, r, share in tree.open:
                two = [((h, r), 1 - p), (other(i, h, r), p)] if at(i, h, r) else [((h, r), 1.0)]
                rows += [(i, *to, _digits(share * w)) for to, w in sorted(two, key=lambda q: -q[1]) if w >= OFFERED]
            tree.open = rows

        def is_said_by_form(n: Node, c: Node) -> bool:
            """A helper verb: what it says ("did", "will", "can") is what other languages say in the form of the verb itself."""
            return c.pos == VERBAL[1] and c.rel == R_MODIFIES and not c.children and verb(n) and any(s.startswith(FN_PREFIX) for s in c.senses) and sum(w for w, *_ in c.also) <= 1 - SURE_ENOUGH

        def go(n: Node, shared: bool, each: bool = False) -> None:
            has = any(c.rel == R_SUBJECT for c in n.children)
            joined = has and n.originally is not None           # "and" with a subject of its own: it holds for all it joins
            helped = any(is_said_by_form(n, c) for c in n.children)
            if n.kind != KIND_NAME:
                token, lang = n.token.lower(), lang_of(n)
                alone = form_of(token, n.pos, n.senses, lang)
                if verb(n) and helped:                          # the helper is the finite one and says the time
                    n.form = {}
                elif verb(n) and (has or each):
                    n.form = form_of(token, n.pos, n.senses, lang, finite=True)
                else:
                    n.form = alone
                n.also = [(p, w, ss, dict(n.form) if f and f == alone else f) for p, w, ss, f in n.also]
            finite = joined and not any(c.pos == VERBAL[1] for x in (n, *n.children) for c in x.children)       # "did she come and go": the helper holds for both
            for c in list(n.children):
                go(c, joined, finite)
            for c in [c for c in n.children if is_said_by_form(n, c)]:
                n.children.remove(c)
                n.helpers.append(c.token)
                n.folded.append(c)
                tree.open = [(i, n.token_index if h == c.token_index else h, r, p) for i, h, r, p in tree.open if i != c.token_index]
                for dim, v in (_as_helper(lang_of(c)).get(c.token.lower()) or _sense_space().sense_signature(c.senses[0])).items():
                    for form in (n.form, *(f for _p, _l, senses, f in n.also if senses)):
                        form[dim] = max(form.get(dim, 0.0), v)
            if n.token_index is not None and n.token_index < x.n and TAGS[x.tag[pick[n.token_index]]] in GRADED:
                lang = lang_of(n)
                word, sure = degree_of(lang, n.token.lower(), n.lemma)
                if word:
                    n.children.append(Node(R_SPECIFIES, f"({word})", free[0], word, "ADV", senses=[f"{FN_PREFIX}{lang}.{word}.1"], implied=n.token_index, sure=round(sure, 3)))
                    free[0] += 1
            if not verb(n):
                return
            q = kinds[n.token_index]
            which = int(q.argmax())
            if not has and not shared and which and q[which] >= SURE_ENOUGH:
                word, senses = unspoken(lang_of(n), list(IMPLIED)[which])
                others = [(_digits(q[k] / (1 - q[0])), *unspoken(lang_of(n), kind)) for k, kind in enumerate(IMPLIED) if k and k != which and q[k] >= OFFERED]
                n.children.insert(0, Node(R_SUBJECT, f"({word})", free[0], word, PRONOUN, senses=list(senses), implied=n.token_index,
                                          sure=round(float(q[which]), 3), also=[(p, w, list(s), {}) for p, w, s in others]))
                free[0] += 1
            p, by, taken = float(passive[n.token_index]), n.token_index, any(c.rel == R_OBJECT for c in n.children)
            either(lambda i, h, r: h == by and r == R_SUBJECT, lambda i, h, r: (h, R_INDIRECT if taken else R_OBJECT), p)
            if p >= 0.5:
                for k, c in enumerate(n.children):
                    if c.rel == R_SUBJECT:
                        c.rel = R_INDIRECT if taken else R_OBJECT
                    elif c.token_index < x.n and TAGS[x.tag[pick[c.token_index]]] == ADPOSITION and len(c.children) == 1 and agent[c.token_index] >= 0.5:
                        (who,), c.children = c.children, []
                        for one, now in ((c, (who.token_index, R_MODIFIES)), (who, (by, R_SUBJECT))):
                            was = (one.token_index, by if one is c else c.token_index, one.rel)
                            either(lambda *row: row == was, lambda *row: now, float(agent[c.token_index]))
                        c.rel = R_MODIFIES
                        who.rel = R_SUBJECT
                        who.children.insert(0, c)
                        n.children[k] = who

        def added(n: Node) -> Node:
            """The clause ``n``, within what its form adds to it."""
            n.children = [added(c) for c in n.children]
            if n.token_index is None or n.token_index >= x.n or n.originally is not None:
                return n
            q = force[n.token_index]
            f = FORCES[int(q.argmax())]
            top = n.rel in (REL_ROOT, R_JOINED)
            if not f or q.max() < SURE_ENOUGH or not (top or f == "WANT" and n.rel == R_OBJECT):      # below the top only an order can stand: "open it," he said
                return n

            def node(rel, word, senses, pos):
                free[0] += 1
                return Node(rel, f"({word})", free[0] - 1, word, pos, senses=list(senses), implied=n.token_index, sure=round(float(q.max()), 3))
            word, senses = meaning_of(f)
            if f not in HAS_A_SUBJECT:
                n.children.append(node(R_MODIFIES, word, senses, PRONOUN))
                return n
            over = node(n.rel, word, senses, VERBAL[0])
            n.rel = R_OBJECT
            over.children = [node(R_SUBJECT, *unspoken(lang_of(n), SPEAKER), PRONOUN), n]
            return over
        go(tree.root, False)
        tree.root = added(tree.root)

    @staticmethod
    def _choices(x: Numbers, lp: np.ndarray, k: int) -> List[Tuple[float, np.ndarray]]:
        """The likeliest assignments of parts of speech: the best one, and it with one or two words read differently."""
        opts = [sorted(((float(lp[i, x.tag[r]] + x.part[r]), r) for r in np.flatnonzero(x.word == i)), reverse=True) for i in range(x.n)]
        beam = [(0.0, [])]
        for o in opts:
            beam = sorted(((s + q, rows + [r]) for s, rows in beam for q, r in o), key=lambda b: -b[0])[:k]
        return [(s, np.array(rows)) for s, rows in beam if s > beam[0][0] - 3.0]

    @staticmethod
    def _k_best(arc: np.ndarray, nodes: np.ndarray, k: int) -> List[Dict[int, int]]:
        """The best tree, and the best trees in which one word has another head."""
        slot = np.concatenate([[0], nodes + 1])
        W = np.full((len(slot), len(slot)), NEG)
        W[:, 1:] = arc[np.ix_(nodes, slot)].T

        def solve(M):
            h = decode_heads(M)
            return tree_score(M, h), h
        best = solve(W)
        out, seen = [best], {tuple(best[1])}
        swaps = sorted(((W[h, d] - W[best[1][d], d], d, h) for d in range(1, len(slot)) for h in range(len(slot))
                        if h != best[1][d] and h != d and W[h, d] > W[best[1][d], d] - 4.0), reverse=True)[:2 * k]
        for _g, d, h in swaps:
            M = W.copy()
            M[:, d] = NEG
            M[h, d] = W[h, d]
            s, t = solve(M)
            if s > best[0] - 6.0 and tuple(t) not in seen:
                seen.add(tuple(t))
                out.append((s, t))
        out.sort(key=lambda f: -f[0])
        return [{int(nodes[d - 1]): int(slot[h]) for d, h in enumerate(t) if d} for _s, t in out[:k]]
