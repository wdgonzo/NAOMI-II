"""The words of memory: every spelling a language has, with all it may be and mean. The encoder gets words from here and nowhere else.

Two layers. *Given*: ``data/words/<lang>.txt.gz``, filled once from the language files, the counted lists and the wordnet
(scripts/build_words.py), one line for each spelling, read when it is met. *Learned*: statements of memory (``Memory.learn``), each one what one source
told of one word: its spelling, part of speech, and a point or known meanings, with how sure that is. A learned meaning is the sum of all that was
told, on top of what the class of word is like in general; nothing given is ever changed, and what is forgotten is gone.

An entry: ``u`` usual part of speech; ``k`` known to the word lists; ``g`` what it may be, with its marks; ``n`` how often it was seen as what, ``w`` in all;
``l`` base forms; ``m`` meanings with their counts, for a base form; ``f`` meanings of the language's own file; ``h``, ``y`` what this form says.
How a base form is got from one that is not listed (``about.bases``) and what an ending says are in the same file.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import string
import unicodedata
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .types import KIND_NAME

DIR = Path(__file__).resolve().parents[2] / "data" / "words"
OPEN = ("NOUN", "VERB", "ADJ", "ADV")
NAME, NUMBER, PUNCT, HELPER = "PROPN", "NUM", "PUNCT", "AUX"
THIN = 0.5                                      # what a word is like by its class alone counts as much as half a word that is told of it
OWN, NEW = "fn.", "new."                        # a meaning of the language's own file; a meaning that was learned
_KINDS = ("tag", "person", "gender", "form", "mood", "degree", "case")
_INFLECTED = frozenset({"PAST", "PAST_PARTICIPLE", "PRESENT_PARTICIPLE", "PLURAL"})
_QUOTE, _QUOTE_OPEN, _QUOTE_CLOSE, _TERMINAL = "QUOTE_MARK", "QUOTE_OPEN", "QUOTE_CLOSE", "TERMINAL"
_OPENING = frozenset({_QUOTE, _QUOTE_OPEN, "PAREN_OPEN", _TERMINAL, "COLON", "DASH"})


def bare(word: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))


def _pairs(flat: Sequence) -> List[Tuple[str, int]]:
    """["dog.n.01", 42, "frump.n.01"] -> [(meaning, how often it was counted)]"""
    out: List[Tuple[str, int]] = []
    for x in flat:
        if isinstance(x, str):
            out.append((x, 0))
        else:
            out[-1] = (out[-1][0], x)
    return out


class Given:
    """One language's file."""

    def __init__(self, lang: str, hide: Iterable[str] = ()):
        with gzip.open(DIR / f"{lang}.txt.gz", "rt", encoding="utf-8") as f:
            about, endings, lines = f.read().split("\n\n")
        self.lang, self.about = lang, json.loads(about)
        self.by_ending = any(isinstance(r, dict) for r in self.about["bases"].values())     # base forms are got by counted endings, not by rules
        self._endings = dict(x.split("\t", 1) for x in endings.split("\n") if x)
        self._lines = dict(x.split("\t", 1) for x in lines.rstrip("\n").split("\n"))
        self._read: Dict[str, dict] = {}
        self._told: Dict[str, Optional[dict]] = {}
        for w in hide:                          # to try out learning: as if it had never been known
            self._lines.pop(w, None)

    def __len__(self) -> int:
        return len(self._lines)

    def __contains__(self, word: str) -> bool:
        return word in self._lines

    def spellings(self) -> Iterable[str]:
        return self._lines

    def entry(self, word: str) -> dict:
        e = self._read.get(word)
        if e is None:
            line = self._lines.get(word)
            e = self._read[word] = json.loads(line) if line else {}
        return e

    def in_text(self) -> Dict[str, int]:
        """How often each spelling was met in the counted texts."""
        return {w: int(x[1].split(",", 1)[0].rstrip("}")) for w, line in self._lines.items() for x in [line.split('"w":', 1)] if len(x) == 2}

    def ending(self, key: str) -> Optional[dict]:
        if key not in self._told:
            line = self._endings.get(key)
            self._told[key] = json.loads(line) if line else None
        return self._told[key]


@lru_cache(maxsize=None)
def given(lang: str) -> Given:
    return Given(lang)


def languages() -> List[str]:
    return sorted(p.name.split(".")[0] for p in DIR.glob("*.txt.gz"))


class Words:
    """The one way to look a word up. ``instead``: other files than the usual ones, by language."""

    def __init__(self, instead: Optional[Dict[str, Given]] = None):
        self._instead = instead or {}
        self.learned: Dict[Tuple[str, str], List] = defaultdict(list)       # (language, spelling) -> statements of memory about it
        self._bases_of_new: Dict[str, Dict[str, set]] = defaultdict(lambda: defaultdict(set))     # language -> base form -> parts of speech
        self._cache: Dict[tuple, object] = {}
        self.changed = 0                        # goes up with every word learned or forgotten

    def of(self, lang: str) -> Given:
        return self._instead.get(lang) or given(lang)

    def once(self, key: tuple, make):
        """What was worked out about the words so far; forgotten when something new is learned."""
        if key not in self._cache:
            if len(self._cache) > 200000:
                self._cache.clear()
            self._cache[key] = make()
        return self._cache[key]

    # ---- forms and base forms
    def _taken_apart(self, word: str, tag: str, lang: str, is_base) -> List[str]:
        """Base forms got by taking endings off, again and again until one is known."""
        rules, forms, first = self.of(lang).about["bases"].get(tag, ()), [word], True
        if isinstance(rules, dict):             # counted: those that words with its ending have, the longest that gives a known one
            for i in range(1, len(word) + 1):
                got = sorted(((-n, word[:i] + put) for put, n in rules.get(word[i:], {}).items() if is_base(word[:i] + put)), key=lambda x: x[0])
                if got:
                    return [w for n, w in got if n <= 0.1 * got[0][0]]
            return []
        while forms:
            forms = [w[:len(w) - len(end)] + put for w in forms for end, put in rules if w.endswith(end)]
            found = [w for w in dict.fromkeys(([word] if first else []) + forms) if is_base(w)]
            if found:
                return found
            first = False
        return []

    def lemmas(self, word: str, tag: str, lang: str) -> Tuple[str, ...]:
        """The base forms of a spelling as a part of speech, likeliest first."""
        def make():
            g = self.of(lang)
            e, as_ = g.entry(word), OPEN[1] if tag == HELPER else tag
            if as_ not in OPEN:                 # "seven" and "siete" are 7
                return tuple(e.get("l", {}).get(tag) or (word,))
            if e:
                got = e.get("l", {})
                return tuple(got.get(tag) or got.get(as_) or (word,))
            return tuple(self._taken_apart(word, as_, lang, lambda w: as_ in g.entry(w).get("m", {}))) or (word,)
        return self.once(("l", lang, word, tag), make)

    # ---- meanings
    def counted(self, lemma: str, tag: str, lang: str, strict: bool = True) -> List[Tuple[str, int]]:
        """[(meaning, how often it was counted)] of a base form as a part of speech. A part of speech that no dictionary goes by has those of all."""
        e = self.of(lang).entry(lemma)
        got = _pairs(e.get("m", {}).get(tag, ())) if tag in OPEN else []
        return got or ([] if strict and tag in OPEN else self._any(lemma, lang))

    def _any(self, word: str, lang: str) -> List[Tuple[str, int]]:
        e = self.of(lang).entry(word)
        if "*" in e:
            return _pairs(e["*"])
        out: Dict[str, int] = {}
        for t in OPEN:
            for lem in (word,) if self.of(lang).by_ending else self.lemmas(word, t, lang):
                for s, n in _pairs(self.of(lang).entry(lem).get("m", {}).get(t, ())):
                    out.setdefault(s, n)
        return list(out.items())

    def meanings(self, word: str, tag: str, lang: str, marks: Sequence[str] = (), strict: bool = True) -> Tuple[str, List[str]]:
        """(base form, all meanings) of a spelling as a part of speech, given and learned."""
        lemma, senses = self.once(("m", lang, word, tag, bool(_INFLECTED & set(marks)), strict), lambda: self._meanings(word, tag, lang, marks, strict))
        return lemma, list(senses)

    def _meanings(self, word, tag, lang, marks, strict):
        lemmas = self.lemmas(word, tag, lang)
        if len(lemmas) > 1 and _INFLECTED & set(marks):
            lemmas = tuple([x for x in lemmas if x != word] + [x for x in lemmas if x == word])
        own = list(self.of(lang).entry(word).get("f", {}).get(tag, ()))
        lists = [[s for s, _n in self.counted(x, tag, lang, True if own else strict)] for x in (lemmas[:1] if own else lemmas)] if not own or tag in OPEN else []
        for k in range(max(map(len, lists), default=0)):        # of several base forms in turn
            own += [xs[k] for xs in lists if k < len(xs) and xs[k] not in own]
        for t, lemma, s in self.new(word, lang):
            if t == tag and s not in own:
                lemmas = lemmas if own else (lemma,)
                own.append(s)
        return lemmas[0], tuple(own)

    def count(self, lemma: str, senses: Sequence[str]) -> List[float]:
        """How often a base form was counted with each of these meanings, in whatever language has it so; for a learned one, how much was told of it."""
        def make():
            out: Dict[str, float] = {}
            for lang in languages():
                for flat in self.of(lang).entry(lemma).get("m", {}).values():
                    for s, n in _pairs(flat):
                        out[s] = max(out.get(s, 0), n)
            return out
        known = self.once(("n", lemma), make)
        return [_TOLD.get(s, 0.0) if s.startswith(NEW) else known.get(s, 0) for s in senses]

    # ---- what a form says
    def _says(self, word: str, lang: str, whole: Optional[dict], ending, keys) -> dict:
        out: Dict[str, dict] = {}
        for e, trust in [(ending(word[-m:]), 10.0) for m in range(1, 5) if len(word) > m + 1] + [(whole, 2.0)]:
            if e is not None:
                w = e["n"] / (e["n"] + trust)
                for k in keys(e, e is whole):
                    new, old = e.get(k, {}), out.get(k, {})
                    out[k] = {v: w * new.get(v, 0.0) + (1 - w) * old.get(v, 0.0) for v in {**new, **old}}
        return {k: v for k, v in out.items() if v}

    def suggests(self, word: str, lang: str) -> Dict[str, Dict[str, float]]:
        """What a spelling makes likely, as weights: {"tag": {"VERB": 0.6}, "person": {"1s": 0.7}}. Counted, the longest ending counting most."""
        word, g = word.lower(), self.of(lang)
        return self.once(("h", lang, word), lambda: self._says(word, lang, g.entry(word).get("h"), lambda x: g.ending("*" + x), lambda e, whole: [
            k for k in _KINDS if not (whole and k == _KINDS[0]) and (k in e or k not in _KINDS[5:])]))     # a listed word's classes are counted by themselves

    def _built(self, word: str, tag: str, lang: str) -> bool:
        """Whether the spelling is a base form or one with an ending put on: "walked", not "sang"."""
        base = self.lemmas(word, tag, lang)
        return word in base or bool(set(base) & set(self._taken_apart(word, tag, lang, lambda w: w in base)))

    def _odd(self, tag: str, lang: str) -> Optional[dict]:
        """What the forms say together that are made in no usual way ("sang", "went"), counted from those that were met."""
        def make():
            n, says, g = 0, defaultdict(float), self.of(lang)
            for w in g.spellings():
                y = g.entry(w).get("y", {}).get(tag)
                if y and tag in OPEN and not self._built(w, tag, lang):
                    n += y["n"]
                    for k, v in y.items():
                        if k != "n":
                            says[k] += y["n"] * v
            return {"n": n, tag: {k: v / n for k, v in says.items()}} if n else None
        return self.once(("odd", lang, tag), make)

    def form_says(self, word: str, tag: str, lang: str) -> Dict[str, float]:
        """What the form says beside the meaning: "walked" {"Past": 0.7}, "kings" {"Plur": 1.0}."""
        g = self.of(lang)

        def flat(e):
            return e and {"n": e["n"], tag: {k: v for k, v in e.items() if k != "n"}}

        def make():
            odd = tag in OPEN and word in g and not self._built(word, tag, lang) and self._odd(tag, lang)       # its ending tells nothing
            return self._says(word, lang, flat(g.entry(word).get("y", {}).get(tag)), lambda x: (odd if x == word[-1:] else None) if odd else flat(g.ending(f"{tag}*{x}")), lambda e, _w: [tag]).get(tag, {})
        return self.once(("y", lang, word, tag), make)

    def always_a_name(self, word: str, lang: str) -> bool:
        inside, _start, lower = self.of(lang).entry(word).get("c", (0, 0, 0))
        return inside >= 5 and lower <= 0.02 * inside

    # ---- a word in its sentence: its usual part of speech, or a name
    def _listed(self, word: str, lang: str) -> List[Tuple[str, List[str]]]:
        """What the word lists have a spelling as; for one that they lack, its last part or its base form."""
        def make():
            g = self.of(lang)
            e = g.entry(word)
            if "x" in e:
                return e["x"]
            if e.get("k") and "g" in e:
                return e["g"]
            joint = g.about.get("joint")
            if joint and joint in word:
                head, _j, tail = word.rpartition(joint)
                if head and tail and self._listed(tail, lang):
                    return self._listed(tail, lang)
            if e or g.by_ending or not word.isalpha():
                return []
            many = {t: sum(len(self.counted(x, t, lang)) for x in self.lemmas(word, t, lang)) for t in OPEN}
            return [(t, []) for t in sorted(many, key=lambda t: (-many[t], t)) if many[t]]
        return self.once(("x", lang, word), make)

    def _guessed(self, word: str, lang: str) -> List[str]:
        return [t for t, w in sorted(self.suggests(word, lang).get("tag", {}).items(), key=lambda x: -x[1]) if w >= 0.1]

    def usual(self, word: str, lang: str) -> str:
        """The part of speech a spelling has when nothing else is known."""
        def make():
            g = self.of(lang)
            e = g.entry(word)
            if "u" in e:
                return e["u"]
            if all(c in string.punctuation or c in g.about["marks"] for c in word):
                return PUNCT
            new = self.new(word, lang)
            if new:
                return new[0][0]
            listed = self._listed(word, lang)
            if listed:
                return listed[0][0]
            if g.about["unknown"]:
                return NUMBER if word.translate(str.maketrans("", "", ",.-/")).isdigit() else NAME if word.isalpha() else OPEN[0]
            return next((t for t in self._guessed(word, lang) if t != NAME), OPEN[0])
        return self.once(("u", lang, word), make)

    def may_be(self, word: str, lang: str) -> List[Tuple[str, List[str]]]:
        """[(part of speech, marks)]: what a spelling may be by the lists, or by its ending if they lack it."""
        def make():
            e, u = self.of(lang).entry(word), self.usual(word, lang)
            if "g" in e:
                return e["g"]
            got, about = {u: []}, self.of(lang).about
            listed = self._listed(word, lang)
            for t, marks in listed:
                if len(listed) > 1 or t == u:
                    got[t] = marks
            if u != PUNCT and not listed and not e.get("k") and word.isalpha():
                for t in self._guessed(word, lang):
                    got.setdefault(t, [])
            form = self.suggests(word, lang).get("form", {})
            mark = about["participle"]
            if mark and u == OPEN[1] and form.get("Part", 0.0) + form.get("Ger", 0.0) > max(0.5 * sum(form.values()), 0.2):
                got = {t: [*m, mark] for t, m in got.items()}
            return list(got.items())
        return self.once(("g", lang, word), make)

    def seen(self, word: str, lang: str) -> List[str]:
        """All that a spelling was ever marked as in text."""
        return list(self.of(lang).entry(word).get("n", ()))

    def other_accents(self, word: str, lang: str) -> List[str]:
        """The known spellings that have the same letters, whatever their accents: "tambien" is typed for "también"."""
        return self.of(lang).entry(bare(word)).get("a", [bare(word)])

    def is_number(self, word: str, lang: str) -> bool:
        return "q" in self.of(lang).entry(word)

    def unknown(self, word: str, lang: str) -> bool:
        """No meaning is given of it, as any part of speech. What was learned of it closes nothing: it may still be all the rest."""
        learned = {s for _t, _l, s in self.new(word, lang)}
        return not any(set(self.meanings(word, t, lang)[1]) - learned for t in dict.fromkeys([*OPEN, *(t for t, _m in self.may_be(word, lang))]) if t not in (NAME, NUMBER, PUNCT))

    def in_sentence(self, tokens: Sequence[str], lang: str, known_names=()) -> List[Tuple[str, List[str], Optional[List[str]]]]:
        """For every word of a sentence (its part of speech at first sight, its marks, those that it has as a name if it may be one instead)."""
        g = self.of(lang)
        looks, known, out = g.about["looks_at"], {k.lower() for k in known_names}, []
        caps, alpha = [t for t in tokens if t[:1].isalpha() and t[0].isupper()], [t for t in tokens if t[:1].isalpha()]
        shouted = looks and (not caps or (len(alpha) > 2 and len(caps) == len(alpha)))
        marks = self._quotes([list(g.entry(t.lower()).get("b", ())) for t in tokens], tokens) if looks else [list(g.entry(t.lower()).get("b", ())) for t in tokens]
        start, after_det = True, False
        for t, own in zip(tokens, marks):
            low = t.lower()
            e, u = g.entry(low), self.usual(low, lang)
            det, after_det = after_det, u == "DET" and ("d" in e or not t[:1].isupper())
            if not t[:1].isalpha():
                if looks:
                    start = start or bool(_OPENING & set(own))
                out.append((u, own + [m for m in dict(self.may_be(low, lang)).get(u, ()) if m not in own], None))
                continue
            opens, start, closed, capital = start or g.about.get("every_noun_has_a_capital", False), False, "d" in e, t[0].isupper()
            tag, maybe = u, False
            if low in known and not (looks and closed):
                tag = NAME
            elif capital and not shouted:
                likely = self._name_likely(low, lang)
                covered = bool(e.get("k") or self._listed(low, lang)) or looks and not low.isalpha()
                if closed and e["d"] == 2:
                    tag = NAME
                if closed:
                    maybe = (likely > 0.0 and len(low) > 1) if looks else opens
                elif looks and det and any(x == OPEN[0] for x, _m in self._listed(low, lang)):
                    tag = OPEN[0]
                elif not opens or not covered or looks and (likely >= 0.5 or e.get("o")):
                    tag = NAME
                    maybe = g.about.get("every_noun_has_a_capital", False)      # then a capital does not say that it is one
                else:
                    maybe = tag != NAME
            if looks and closed and capital and low in known:
                maybe = True
            got = [] if tag == NAME else dict(self.may_be(low, lang)).get(tag, [])
            listed = () if looks else dict(self._listed(low, lang)).get(tag, ())
            out.append((tag, list(got), None if not maybe else [] if looks else [m for m in got if m not in listed]))
        return out

    def _name_likely(self, word: str, lang: str) -> float:
        g = self.of(lang)
        inside, _start, lower = g.entry(word).get("c", (0, 0, 0))
        name, other = (r * n for r, n in zip(g.about["capitals"], (inside, lower)))
        return name / (name + other) if name > 0 else 0.0

    @staticmethod
    def _quotes(marks: List[List[str]], tokens: Sequence[str]) -> List[List[str]]:
        """Which way each quotation mark points: they open and close in turn; one alone that is not at the start closes if only the end follows."""
        by: Dict[str, List[int]] = defaultdict(list)
        for i, m in enumerate(marks):
            if _QUOTE in m:
                by[tokens[i]].append(i)
        for at in by.values():
            opens = not (len(at) % 2 and at[0] != 0 and all(_TERMINAL in m for m in marks[at[-1] + 1:]))
            for i in at:
                marks[i] = marks[i] + [_QUOTE_OPEN if opens else _QUOTE_CLOSE]
                opens = not opens
        return marks

    # ---- learned
    def new(self, word: str, lang: str) -> List[Tuple[str, str, str]]:
        """[(part of speech, base form, meaning)] that a spelling was learned to have, itself or as a form of a word that was; most told first."""
        def make():
            out, about = [], self.of(lang).about
            told = [(s.tree.root, s) for s in self.learned.get((lang, word), ())]
            for t in OPEN if word not in self.of(lang) else ():
                for base in self._taken_apart(word, t, lang, lambda w: w != word and t in self._bases_of_new[lang].get(w, ())):
                    told += [(s.tree.root, s) for s in self.learned[lang, base] if s.tree.root.pos == t]
            by = defaultdict(list)
            for n, s in told:
                if n.form:
                    by[n.pos, n.lemma, n.sense or "1"].append((n.form, s.sure))
                else:                           # it means what a known word means, or is a form of one
                    out += [(n.pos, n.lemma, x, s.sure) for x in n.senses or self.meanings(n.lemma, n.pos, lang)[1]]
            for (t, lemma, which), points in by.items():
                like, sure = about["open"].get(t, {}), sum(q for _p, q in points)
                total: Dict[str, float] = defaultdict(float)
                for p, q in [(like, THIN), *points]:
                    for a, v in p.items():
                        total[a] += q * v / (sure + THIN)
                out.append((t, lemma, _placed(f"{NEW}{lang}.{lemma}.{t}.{which}", total, sure), sure))
            return [x[:3] for x in sorted(out, key=lambda x: -x[3])]
        return self.once(("new", lang, word), make) if self.learned else []

    def add(self, statement) -> None:
        n, lang = statement.tree.root, statement.word
        self.learned[lang, n.token].append(statement)
        if n.token == n.lemma:
            self._bases_of_new[lang][n.lemma].add(n.pos)
        self._cache.clear()
        self.changed += 1

    def forget(self) -> None:
        self.learned.clear(), self._bases_of_new.clear(), self._cache.clear()
        self.changed += 1

    def now(self, word: str, lemma: str, senses: Sequence[str]) -> Tuple[str, List[str]]:
        """(base form, meanings) of a word that was read earlier: where one of its meanings was open or learned, those that it has by now."""
        old = next((s for s in senses if s.startswith(NEW)), None)
        if old is None:
            return lemma, list(senses)
        lang, tag = old[len(NEW):].split(".", 1)[0], class_of(old)
        got = [(lem, s) for t, lem, s in self.new(word, lang) if t == tag]
        kept = [s for s in senses if not s.startswith(NEW)]
        if got or kept:
            return got[0][0] if got and not kept else lemma, kept + [s for _l, s in got if s not in kept]
        return word, [_placed(f"{NEW}{lang}.{word}.{tag}", self.of(lang).about["open"].get(tag, {}), 0.0)]

    def held(self, option, word, lang: str) -> List[str]:
        """The meanings that a tree gets for a word read as one part of speech: those it has, or for a word that nobody knows one that is open:
        a point as words of its class have it, to be moved by what is told of it. A number is a name, and has besides what the language file
        says of how many it is."""
        if option.tag == NUMBER and not option.senses:
            return list(self.of(lang).entry(word.token).get("f", {}).get(NUMBER, ()))
        if option.senses or option.kind == KIND_NAME or word.known:
            return list(option.senses)
        return [_placed(f"{NEW}{lang}.{word.token}.{option.tag}", self.of(lang).about["open"].get(option.tag, {}), 0.0)]


def is_open(senses: Sequence[str]) -> bool:
    """Whether nobody has said yet what a word means: it has no meaning, or only one that is open."""
    return all(s.startswith(NEW) and not _TOLD.get(s, 0.0) for s in senses)


def class_of(sense: Optional[str]) -> str:
    """The part of speech that a learned or open meaning belongs to; "" for a given one."""
    return next(x for x in reversed(sense.rpartition(":")[0].split(".")) if not x.isdigit()) if sense and sense.startswith(NEW) else ""


_TOLD: Dict[str, float] = {}                    # learned meaning -> how much was told of it


def _placed(name: str, point: Dict[str, float], told: float) -> str:
    """An id for a learned meaning as it stands now, its point put into the space. The same point has the same id, another one another."""
    kept = {a: round(v, 4) for a, v in point.items() if abs(v) >= 0.0005}
    sid = name + ":" + hashlib.md5(json.dumps([round(told, 4), sorted(kept.items())]).encode()).hexdigest()[:10]
    if sid not in _TOLD:
        from .reader import _sense_space
        _sense_space().place(sid, kept)
        _TOLD[sid] = told
    return sid


GIVEN = Words()
