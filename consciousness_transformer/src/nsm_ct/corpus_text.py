"""Deterministic prose sentence-splitting and corpus-style tokenization. What depends on the language (endings that are
split off, abbreviations) is read from the ``writing`` part of ``quantum_parser/lexicons/<lang>.json``."""

from __future__ import annotations

import gzip
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import List

CORPUS_MAX_HYPOTHESES = 4000
CORPUS_MAX_PARSE_SECONDS = float(os.environ.get("CORPUS_MAX_PARSE_SECONDS", "10.0"))

_LEXICONS = Path(__file__).resolve().parents[3] / "quantum_parser" / "lexicons"
_SENT_END_CHARS = ".!?"
_QUOTES = str.maketrans("‘’“”", "''\"\"")


@lru_cache(maxsize=None)
def writing(lang: str = "en") -> dict:
    with open(_LEXICONS / f"{lang}.json", encoding="utf-8") as f:
        w = json.load(f).get("writing", {})
    return {**{k: frozenset(w.get(k, ())) for k in ("endings", "begin_with_apostrophe", "abbreviations")},
            "written_together": w.get("written_together", {}), "joined": w.get("joined")}


@lru_cache(maxsize=None)
def _verbs(lang: str) -> frozenset:
    """Every form a verb has been met in, and its base form (counted: lexicons/<lang>_forms.json.gz)."""
    path = _LEXICONS / f"{lang}_forms.json.gz"
    if not path.exists():
        return frozenset()
    with gzip.open(path, "rb") as f:
        words = json.load(f)["words"]
    return frozenset(x for w, got in words.items() for tag, base, _n in got if tag in ("VERB", "AUX") for x in (w, base))


@lru_cache(maxsize=100000)
def _apart(word: str, lang: str) -> tuple:
    """The words that are written as this one, as the language file has it: "cannot", "al", or a verb with the pronouns that lean on it
    ("comprándolo" is comprando + lo)."""
    how = writing(lang)
    if word in how["written_together"]:
        return tuple(how["written_together"][word])
    j = how["joined"]
    if j:
        verb, tail = word, []
        while len(tail) < 2:
            end = next((e for e in j["words"] if verb.endswith(e) and e not in tail and len(verb) > len(e) + 1), None)
            if end is None:
                break
            verb, tail = verb[:-len(end)], [end, *tail]
            plain = verb.translate(str.maketrans(j["plain"]))
            if plain.endswith(tuple(j["after"])) and plain in _verbs(lang):
                return (plain, *tail)
    return (word,)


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
            while j < n and normalized[j] in _SENT_END_CHARS + '"\'':
                buf.append(normalized[j])
                j += 1
            i = j
            word = "".join(buf).strip()
            stop = word.rstrip('"\'')[-1:]                          # only a full stop can belong to an abbreviation
            last_word = word.rstrip(_SENT_END_CHARS + '"\'').split(" ")[-1].lower()
            at_end = i >= n
            next_is_space = i < n and normalized[i] == " "
            if stop == "." and last_word in short and not at_end:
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
    for ch in ".,!?;:()\"¿¡«»":
        text = text.replace(ch, f" {ch} ")
    out, quoted, written = [], False, text.split()
    for word, lang in zip(written, [lang] * len(written) if isinstance(lang, str) else lang(written)):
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
        while True:                                             # "wouldn't've"
            end = next((e for e in how["endings"] if word.lower().endswith(e) and len(word) > len(e)), None)
            if end is None:
                break
            word, tail = word[:-len(end)], [word[-len(end):]] + tail
        parts = _apart(word.lower(), lang)
        if len(parts) == 1:
            parts = [word]
        elif word[:1].isupper():
            parts = [parts[0][:1].upper() + parts[0][1:], *parts[1:]]
        out += [*parts, *tail] + (["'"] if closes else [])
    return out


def iter_sentences(text: str, lang: str = "en") -> List[str]:
    """Raw prose -> normalized space-separated sentence strings."""
    out = []
    for raw in _split_raw_sentences(text, lang):
        toks = _tokenize_words(raw, lang=lang)
        if toks:
            out.append(" ".join(toks))
    return out
