"""Deterministic prose sentence-splitting and corpus-style tokenization. What depends on the language (endings that are
split off, abbreviations) is read from the ``writing`` part of ``quantum_parser/lexicons/<lang>.json``."""

from __future__ import annotations

import gzip
import json
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import List

CORPUS_MAX_HYPOTHESES = 4000
CORPUS_MAX_PARSE_SECONDS = float(os.environ.get("CORPUS_MAX_PARSE_SECONDS", "10.0"))

_LEXICONS = Path(__file__).resolve().parents[3] / "quantum_parser" / "lexicons"
_SENT_END_CHARS = ".!?"
_CLOSING = "\"'\u00bb"
_QUOTES = str.maketrans("‘’“”", "''\"\"")


@lru_cache(maxsize=None)
def writing(lang: str = "en") -> dict:
    with open(_LEXICONS / f"{lang}.json", encoding="utf-8") as f:
        w = json.load(f).get("writing", {})
    more = _LEXICONS / f"{lang}_together.json"                  # counted (consciousness_transformer/scripts/count_kinds.py)
    counted = json.loads(more.read_text(encoding="utf-8")) if more.exists() else {}
    return {**{k: frozenset(w.get(k, ())) for k in ("endings", "beginnings", "begin_with_apostrophe", "abbreviations")},
            "written_together": {**counted, **w.get("written_together", {})}, "joined": w.get("joined"), "bare_ending": w.get("bare_ending"), "words": w.get("words")}


@lru_cache(maxsize=None)
def _met_as(lang: str, tags: tuple) -> frozenset:
    """Every form that a word of these parts of speech has been met in, and its base form (counted: lexicons/<lang>_forms.json.gz)."""
    path = _LEXICONS / f"{lang}_forms.json.gz"
    if not path.exists():
        return frozenset()
    with gzip.open(path, "rb") as f:
        words = json.load(f)["words"]
    return frozenset(x for w, got in words.items() for tag, base, _n in got if tag in tags for x in (w, base))


@lru_cache(maxsize=100000)
def _apart(word: str, lang: str) -> tuple:
    """The words that are written as this one, as the language file has it: "cannot", "al", or a verb with the pronouns that lean on it
    ("comprándolo" is comprando + lo). Where the file gives a ``mark`` that stands before them ("deu-lhe"), the mark itself says that they are
    pronouns, and the verb need not have been met."""
    how = writing(lang)
    if word in how["written_together"]:
        return tuple(how["written_together"][word])
    j = how["joined"]
    if j and not (j.get("whole") and (_counted(lang).get(word) or _in_wordnet(word, lang))):      # "whole": what is known as one word stays one
        verb, tail, mark = word, [], j.get("mark", "")
        while len(tail) < 2:
            end = next((e for e in j["words"] if verb.endswith(mark + e) and e not in tail and len(verb) > len(mark + e) + (not mark)), None)
            if end is None:
                break
            verb, tail = verb[:-len(mark + end)], [end, *tail]
            if mark:
                continue
            plain = verb.translate(str.maketrans(j["plain"]))
            if plain.endswith(tuple(j["after"])) and plain in _met_as(lang, tuple(j.get("on", ("VERB", "AUX")))):
                return (plain, *tail)
        if mark and tail:
            return (verb, *tail)
    return (word,)


@lru_cache(maxsize=None)
def _counted(lang: str) -> dict:
    """How often a spelling was met as one word that is more than a mark (counted: lexicons/<lang>_kinds.json.gz)."""
    path = _LEXICONS / f"{lang}_kinds.json.gz"
    if not path.exists():
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return {w: sum(c.values()) for w, c in json.load(f).items() if set(c) - {"PUNCT"}}


@lru_cache(maxsize=None)
def _wordnet_name(lang: str) -> str:
    """The wordnet of a language. One that NLTK does not bring stands beside the language file (quantum_parser/scripts/build_wordnet.py)."""
    with open(_LEXICONS / f"{lang}.json", encoding="utf-8") as f:
        name = json.load(f).get("wordnet", "eng")
    beside = _LEXICONS / f"{lang}_wordnet.tab.gz"
    if beside.exists():
        from nltk.corpus import wordnet as wn
        with gzip.open(beside, "rt", encoding="utf-8") as f:
            wn.custom_lemmas(f, name)
    return name


@lru_cache(maxsize=100000)
def _is_one_word(chunk: str, lang: str) -> bool:
    """Whether letters and marks written together are a word of their own: "mr.", "u.s.", ":)", "x-ray". A full stop belongs to the word if
    the spelling was met oftener with it than without ("no." is the end of a sentence, "mr." is not)."""
    n = _counted(lang).get(chunk, 0)
    if n and n > (_counted(lang).get(chunk[:-1], 0) if chunk[-1] == "." else 0):
        return True
    if not chunk[-1].isalnum() or all(x not in _LINKING for x in chunk):
        return False
    return _in_wordnet(chunk, lang)


def _in_wordnet(word: str, lang: str) -> bool:
    from nltk.corpus import wordnet as wn
    return bool(wn.synsets(word, lang=_wordnet_name(lang)))


_LINKING = "-/&"                # marks that may stand inside a word
_ADDRESS = ("@", "://")


def _is_mark(ch: str) -> bool:
    return ch in "<>" or ch not in "'@_" and ch not in _LINKING and unicodedata.category(ch)[0] == "P"


def _marks_apart(chunk: str, lang: str) -> List[str]:
    """What is written without a space, as words and marks: a mark within a number, an address or a counted spelling is part of it."""
    if writing(lang)["words"]:                               # the language file says itself what one word is
        return re.findall(writing(lang)["words"], chunk)
    if len(chunk) < 2 or chunk.isalnum() or _is_one_word(chunk.lower(), lang) or len(_apart(chunk.lower(), lang)) > 1:       # (the last: taken apart later)
        return [chunk]
    start = max((b for b in writing(lang)["beginnings"] if chunk.lower().startswith(b) and len(chunk) > len(b)), key=len, default=None)
    if start and chunk.lower() not in writing(lang)["begin_with_apostrophe"]:      # an elided word written onto the next one: split off later
        got = _marks_apart(chunk[len(start):], lang)
        return [chunk[:len(start)] + got[0], *got[1:]]
    end = max((e for e in writing(lang)["endings"] if chunk.lower().endswith(e) and len(chunk) > len(e)), key=len, default=None)
    if end:                                                 # split off later
        got = _marks_apart(chunk[:-len(end)], lang)
        return [*got[:-1], got[-1] + chunk[-len(end):]]
    if chunk[-1] == "'":                                    # a quotation mark, or part of the word: _tokenize_words tells
        got = _marks_apart(chunk[:-1], lang)
        return [*got[:-1], got[-1] + "'"] if got[-1][-1].isalnum() else [*got, "'"]
    if chunk[0] == "'":
        got = _marks_apart(chunk[1:], lang)
        return ["'" + got[0], *got[1:]] if got[0][0].isalnum() else ["'", *got]
    if chunk[-1] == "." and chunk[-2].isalpha() and chunk[-3:-2] == ".":      # "J.K."
        return [chunk]
    if _is_mark(chunk[0]) or unicodedata.category(chunk[0]) == "Sc":
        return [chunk[0], *_marks_apart(chunk[1:], lang)]
    if _is_mark(chunk[-1]) or unicodedata.category(chunk[-1]) == "Sc":
        return [*_marks_apart(chunk[:-1], lang), chunk[-1]]
    if any(a in chunk[1:] for a in _ADDRESS):
        return [chunk]
    for i in range(1, len(chunk) - 1):
        ch, before, after = chunk[i], chunk[i - 1], chunk[i + 1]
        if not (_is_mark(ch) or ch in _LINKING and any(x.isalpha() for x in chunk)):
            continue
        if ch in ".,:" and before.isdigit() and after.isdigit():
            continue
        if ch == "." and before.isalnum() and after.isalnum() and (after.islower() or i == 1 or not chunk[i - 2].isalnum()):   # "u.s", "a.txt"; not "end.Then"
            continue
        return [*_marks_apart(chunk[:i], lang), ch, *_marks_apart(chunk[i + 1:], lang)]
    return [chunk]


def _plain_quotes(text: str) -> str:
    return text.translate(_QUOTES)


def _split_raw_sentences(text: str, lang="en") -> List[str]:
    """Deterministic sentence splitter over raw (un-tokenized) prose, in one language or several."""
    short = {a for n in ([lang] if isinstance(lang, str) else lang) for a in writing(n)["abbreviations"]}
    normalized = " ".join(_plain_quotes(text).split())
    if not normalized:
        return []
    parts: List[str] = []
    buf = []
    i = 0
    n = len(normalized)
    while i < n:
        ch = normalized[i]
        buf.append(ch)
        if ch in _SENT_END_CHARS:
            j = i + 1
            while j < n and normalized[j] in _SENT_END_CHARS + _CLOSING:
                buf.append(normalized[j])
                j += 1
            i = j
            word = "".join(buf).strip()
            stop = word.rstrip(_CLOSING)[-1:]                          # only a full stop can belong to an abbreviation
            last_word = word.rstrip(_SENT_END_CHARS + _CLOSING).split(" ")[-1].lower()
            at_end = i >= n
            next_is_space = i < n and normalized[i] == " "
            if stop == "." and last_word in short and not at_end:
                continue
            if next_is_space and word[-1] in _CLOSING and normalized[i + 1:i + 2].islower():        # "Who?" he said: what is said belongs to it
                continue
            if at_end or next_is_space:
                parts.append(word)
                buf = []
            continue
        i += 1
    if buf:
        tail = "".join(buf).strip()
        if tail:
            parts.append(tail)
    return [p for p in parts if p]


def _tokenize_words(raw_sentence: str, keep_case: bool = False, lang="en") -> List[str]:
    """Lowercase (unless ``keep_case``) + split off contractions/punctuation/quotation marks as their own tokens. ``lang``: the language, or a
    function that gives each written word its own, for a sentence in several: every word is taken apart as its language writes."""
    text = raw_sentence if keep_case else raw_sentence.lower()
    text = _plain_quotes(text)
    text = text.replace("--", " -- ")
    out, quoted, chunks = [], False, text.split()
    of = [lang] * len(chunks) if isinstance(lang, str) else lang(chunks)
    for word, lang in [(x, n) for chunk, n in zip(chunks, of) for x in _marks_apart(chunk, n)]:
        how, low = writing(lang), word.lower()
        if low in how["endings"] or low in how["begin_with_apostrophe"]:
            out.append(word)
            continue
        if len(word) > 1 and word[0] == "'":                    # an opening quotation mark, not part of the word
            out.append("'")
            word, quoted = word[1:], True
        elif word == "'":
            quoted = not quoted
        closes = quoted and len(word) > 1 and word[-1] == "'"
        if closes:
            word, quoted = word[:-1], False
        tail: List[str] = []
        bare = how["bare_ending"]
        if bare and len(word) > 2 and word.lower().endswith(bare["after"] + "'"):    # "the parents' house"
            word, tail = word[:-1], [bare["is"]]
        while True:                                             # "wouldn't've"
            end = max((e for e in how["endings"] if word.lower().endswith(e) and len(word) > len(e)), key=len, default=None)
            if end is None or word.lower() in how["begin_with_apostrophe"]:
                break
            word, tail = word[:-len(end)], [word[-len(end):]] + tail
        head: List[str] = []
        while word.lower() not in how["begin_with_apostrophe"]:  # elided words written onto the next one
            start = max((b for b in how["beginnings"] if word.lower().startswith(b) and len(word) > len(b)), key=len, default=None)
            if start is None:
                break
            word, head = word[len(start):], head + [word[:len(start)]]
        for x in (*head, word):                                 # "dell'" is itself two words written as one: "di", "l'"
            parts = _apart(x.lower(), lang)
            out += [x] if len(parts) == 1 else [parts[0][:1].upper() + parts[0][1:] if x[:1].isupper() else parts[0], *parts[1:]]
        out += tail + (["'"] if closes else [])
    return out


def iter_sentences(text: str, lang: str = "en") -> List[str]:
    """Raw prose -> normalized space-separated sentence strings."""
    out = []
    for raw in _split_raw_sentences(text, lang):
        toks = _tokenize_words(raw, lang=lang)
        if toks:
            out.append(" ".join(toks))
    return out
