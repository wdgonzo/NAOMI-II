"""
Simple POS tagger for automatic word tagging.

Two layers:

1. ``WORD_TAG_DICT`` / ``WORD_SUBTYPES`` — CLOSED-CLASS entries (determiners,
   pronouns, auxiliaries, prepositions, conjunctions), loaded from
   ``quantum_parser/lexicons/<lang>.json`` (data, shared with USVS). These are
   finite classes WordNet doesn't cover; they keep top precedence.
2. ``data/en_lexicon.json.gz`` — the generated OPEN-CLASS lexicon (nouns,
   verbs, adjectives, adverbs + inflections with morphological subtypes),
   built from WordNet by ``quantum_parser/scripts/build_en_lexicon.py``.
   Multi-POS words expose every tag to the hypothesis lattice via
   ``get_possible_tags`` (frequency-ordered, entry [0] is the context-free
   default); the scorer picks the reading that completes a tree.

Fallback tiers inside ``lexicon_entry`` when the exact surface is absent from
the closed-class and static open-class lexicons:

  (a) hyphenated compounds -- split on "-", look the tail token up through
      this same chain (one level deep always terminates);
  (b) on-demand WordNet consult (``_wordnet_entry``) -- nltk is optional
      and imported lazily; tries direct WordNet synset lookup first and then
      ``wn.morphy(word, pos)`` across ``('v', 'n', 'a', 'r')``;
  (c) the NAME/NUM fallback (``is_bare_name_token`` / ``looks_like_number``)
      -- an alphabetic token with no coverage anywhere above is treated as
      known/PROPN; a digit sequence is NUM.
"""

import gzip
import json
import os
import string
from typing import Dict, List, Optional, Tuple

from .data_structures import Word
from .enums import Tag, SubType

_LEXICON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "..", "..", "data", "en_lexicon.json.gz")
_lexicon: Optional[Dict[str, List[Tuple[Tag, List[SubType]]]]] = None

# Spanish open-class lexicon (M41 recipe pointed at OMW-es; see
# consciousness_transformer/scripts/build_parser_lexicon.py --lang spa).
# Separate cache/path from the English lexicon above -- loaded lazily and
# independently, so a process that never touches Spanish never pays for it
# and English behavior/timing is untouched.
_ES_LEXICON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "data", "es_lexicon.json.gz")
_es_lexicon: Optional[Dict[str, List[Tuple[Tag, List[SubType]]]]] = None


def _load_lexicon_from(path: str) -> Dict[str, List[Tuple[Tag, List[SubType]]]]:
    """Shared loader body for the English/Spanish open-class lexicons.

    Enum names unknown to this build (schema drift) are skipped per-entry
    rather than failing the load. Missing/corrupt file -> empty table (the
    caller's tagger degrades to its heuristics, never an error)."""
    table: Dict[str, List[Tuple[Tag, List[SubType]]]] = {}
    try:
        with gzip.open(path, "rb") as f:
            raw = json.load(f)
        for word, entries in raw.items():
            parsed = []
            for tag_name, subtype_names in entries:
                try:
                    parsed.append((Tag[tag_name],
                                   [SubType[s] for s in subtype_names]))
                except KeyError:
                    continue
            if parsed:
                table[word] = parsed
    except (OSError, ValueError):
        table = {}
    return table


def _load_lexicon() -> Dict[str, List[Tuple[Tag, List[SubType]]]]:
    """Lazy-load the generated English open-class lexicon (stdlib only, one time)."""
    global _lexicon
    if _lexicon is None:
        _lexicon = _load_lexicon_from(_LEXICON_PATH)
    return _lexicon


def _load_es_lexicon() -> Dict[str, List[Tuple[Tag, List[SubType]]]]:
    """Lazy-load the generated Spanish open-class lexicon (stdlib only, one time)."""
    global _es_lexicon
    if _es_lexicon is None:
        _es_lexicon = _load_lexicon_from(_ES_LEXICON_PATH)
    return _es_lexicon


def lexicon_entry(text_lower: str) -> Optional[List[Tuple[Tag, List[SubType]]]]:
    """The word's open-class lexicon entries (frequency-ordered), or None.

    M58c: three additive fallback tiers run when the exact word is absent
    from the static generated lexicon (see the module docstring's "M58c"
    section for why these live here rather than in the static file) --
    (1) hyphenated-compound tail lookup, (2) on-demand WordNet consult with
    light de-inflection. Each returns the SAME ``[(Tag, [SubType, ...]), ...]``
    shape as a real static-lexicon hit, so every caller (this tagger's
    ``simple_tag``/``get_possible_tags`` and ``nsm_ct.corpus._is_known_word``)
    is none the wiser. Tier (3), the bare NAME/NUM fallback, does NOT fit
    this shape (it isn't a WordNet POS reading) -- see
    :func:`is_bare_name_token`/:func:`looks_like_number`, consulted
    separately by ``simple_tag`` and by callers that want the "is this word
    covered at all" answer without a specific tag.
    """
    entry = _load_lexicon().get(text_lower)
    if entry:
        return entry
    if "-" in text_lower:
        head, _sep, tail = text_lower.rpartition("-")
        if tail and head:
            entry = lexicon_entry(tail)  # tail never contains "-": terminates in one recursion
            if entry:
                return entry
    return _wordnet_entry(text_lower)


# -- M58c tier (b): on-demand WordNet consult (lazy nltk import; see module
#    docstring) ----------------------------------------------------------
_wn_module = None          # lazily bound to nltk.corpus.wordnet, or False if unavailable
_wn_entry_cache: Dict[str, Optional[List[Tuple[Tag, List[SubType]]]]] = {}

_WN_POS_TO_TAG = {"n": Tag.NOUN, "v": Tag.VERB, "a": Tag.ADJ, "s": Tag.ADJ, "r": Tag.ADV}


def _get_wn():
    global _wn_module
    if _wn_module is None:
        try:
            from nltk.corpus import wordnet as wn  # local import: optional dependency
            wn.synsets("test")  # touch the data; raises if the corpus isn't installed
            _wn_module = wn
        except Exception:
            _wn_module = False
    return _wn_module or None


def _wn_direct(word: str) -> Optional[List[Tuple[Tag, List[SubType]]]]:
    """``word`` looked up AS-IS against WordNet (no de-inflection); tags
    ordered by total lemma frequency (SemCor ``lemma.count()``, same
    frequency signal build_parser_lexicon.py's static generation uses),
    highest first -- deterministic given a fixed WordNet install."""
    wn = _get_wn()
    if wn is None:
        return None
    try:
        synsets = wn.synsets(word)
    except Exception:
        return None
    freq: Dict[Tag, int] = {}
    for syn in synsets:
        tag = _WN_POS_TO_TAG.get(syn.pos())
        if tag is None:
            continue
        n = sum(lem.count() for lem in syn.lemmas() if lem.name().lower() == word)
        freq[tag] = freq.get(tag, 0) + n + 1  # +1: a sense with zero SemCor count still counts
    if not freq:
        return None
    ordered = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0].name))
    return [(tag, []) for tag, _n in ordered]


def _wn_morphy(word: str) -> Optional[List[Tuple[Tag, List[SubType]]]]:
    """Recover WordNet POS readings for an inflected surface via ``wn.morphy``."""
    wn = _get_wn()
    if wn is None:
        return None
    freq: Dict[Tag, int] = {}
    for wn_pos in ("v", "n", "a", "r"):
        try:
            stem = wn.morphy(word, wn_pos)
        except Exception:
            continue
        if not stem or stem == word or len(stem) < 2:
            continue
        tag = _WN_POS_TO_TAG[wn_pos]
        for syn in wn.synsets(stem, pos=wn_pos):
            n = sum(lem.count() for lem in syn.lemmas() if lem.name().lower() == stem)
            freq[tag] = freq.get(tag, 0) + n + 1
    if not freq:
        return None
    ordered = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0].name))
    return [(tag, []) for tag, _n in ordered]


def _wordnet_entry(word: str) -> Optional[List[Tuple[Tag, List[SubType]]]]:
    """On-demand WordNet consult: direct lookup first, then ``wn.morphy``."""
    if not word or not word.isalpha():
        return None
    if word in _wn_entry_cache:
        return _wn_entry_cache[word]
    entry = _wn_direct(word)
    if entry is None:
        entry = _wn_morphy(word)
    _wn_entry_cache[word] = entry
    return entry


def looks_like_number(text_lower: str) -> bool:
    """True for a bare digit sequence (optionally with internal ``,``/``.``/
    ``-``/``/`` -- plain numbers, decimals, simple dates) -- M58c's NUM tier."""
    core = text_lower.replace(",", "").replace(".", "").replace("-", "").replace("/", "")
    return core.isdigit() and len(core) > 0


def is_bare_name_token(text_lower: str) -> bool:
    """True for an alphabetic word with no closed-class, static-lexicon,
    hyphen-compound, or WordNet coverage (treated as a proper name / PROPN)."""
    w = text_lower
    if not w or not w.isalpha():
        return False
    if w in WORD_TAG_DICT or w in AMBIGUOUS_WORDS:
        return False
    if lexicon_entry(w) or any(t != Tag.PROPN for t in counted_tags(w)[:1]):
        return False
    return True


def lexicon_subtypes(text_lower: str, tag: Tag) -> List[SubType]:
    """Morphological subtypes the lexicon assigns to ``text_lower`` read as
    ``tag`` (e.g. broken/VERB -> [PAST_PARTICIPLE]); [] if unknown."""
    entry = lexicon_entry(text_lower)
    if entry:
        for etag, subs in entry:
            if etag == tag:
                return list(subs)
    return []


def es_lexicon_entry(text_lower: str) -> Optional[List[Tuple[Tag, List[SubType]]]]:
    """The word's Spanish open-class lexicon entries (sense-count-ordered), or None."""
    return _load_es_lexicon().get(text_lower)


def es_lexicon_subtypes(text_lower: str, tag: Tag) -> List[SubType]:
    """Morphological subtypes the Spanish lexicon assigns to ``text_lower`` read
    as ``tag``; [] if unknown. Mirrors :func:`lexicon_subtypes`."""
    entry = es_lexicon_entry(text_lower)
    if entry:
        for etag, subs in entry:
            if etag == tag:
                return list(subs)
    return []


# Closed-class tables (word -> tag / ambiguous tags / subtypes) are DATA: one lexicon file per
# language at quantum_parser/lexicons/<lang>.json, shared with USVS (its `readings[].dims` give
# each word a point on named USVS axes; the parser reads only tag/ambiguous/subtype). No word
# list lives in this module. A missing/corrupt lexicon is an error, not a silent fallback.
_LEXICONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "..", "..", "lexicons")


def lexicon_path(lang: str) -> str:
    """Path of the closed-class lexicon file for *lang* ("en", "es")."""
    return os.path.join(_LEXICONS_DIR, f"{lang}.json")


def _load_closed_class(lang: str):
    """(tag dict, ambiguous-tags dict, subtype dict) from the language's lexicon file.

    ``tag``: the context-free tag (was WORD_TAG_DICT); ``ambiguous``: ordered tag list exposed to the
    hypothesis lattice (was AMBIGUOUS_WORDS); ``subtype``: closed-class subtypes (was WORD_SUBTYPES).
    Entries may carry only some of the three; ``readings`` (USVS dims) are ignored here."""
    with open(lexicon_path(lang), encoding="utf-8") as f:
        raw = json.load(f)
    tags: Dict[str, Tag] = {}
    amb: Dict[str, List[Tag]] = {}
    subs: Dict[str, List[SubType]] = {}
    for word, e in raw["entries"].items():
        if "tag" in e:
            tags[word] = Tag[e["tag"]]
        if "ambiguous" in e:
            amb[word] = [Tag[t] for t in e["ambiguous"]]
        if "subtype" in e:
            subs[word] = [SubType[s] for s in e["subtype"]]
    return tags, amb, subs


WORD_TAG_DICT, AMBIGUOUS_WORDS, WORD_SUBTYPES = _load_closed_class("en")
SPANISH_WORD_TAG_DICT, _ES_AMBIGUOUS_WORDS, SPANISH_WORD_SUBTYPES = _load_closed_class("es")

# Inverted question/exclamation marks (Spanish-only; not in string.punctuation,
# which is ASCII-only) -- must be recognized as PUNCT, same reason English's
# simple_tag has an all-punctuation guard (see its comment): an unrecognized
# "¿" would default through every heuristic below to NOUN and become a
# phantom NOMINAL that can wrongly satisfy a rule's argument slot.
_ES_PUNCT_EXTRA = "¿¡"


def get_possible_tags(word: Word) -> List[Tag]:
    """
    Get all possible POS tags for a word.

    Args:
        word: Word object to check

    Returns:
        List of possible POS tags (includes current tag if not in ambiguous dict)
    """
    text_lower = word.text.lower()
    if word.pos == Tag.PROPN and word.text[:1].isalpha():       # decided by resolve_names
        return [Tag.PROPN]
    extra = [Tag.PROPN] if word.maybe_name else []

    # Check if word is in ambiguous dictionary
    if text_lower in AMBIGUOUS_WORDS:
        return AMBIGUOUS_WORDS[text_lower] + extra

    # Closed-class hand entries are authoritative: no branching
    if text_lower in WORD_TAG_DICT:
        return [word.pos] + extra

    # Open-class lexicon: expose every WordNet POS to the lattice
    entry = lexicon_entry(text_lower)
    if entry and len(entry) > 1:
        tags = [t for t, _subs in entry]
        if word.pos not in tags:  # e.g. PROPN from capitalization heuristic
            tags.append(word.pos)
        return tags + extra

    # Not ambiguous - return current tag as only option
    return [word.pos] + extra


# ---- capital letters as evidence for names ------------------------------------------------------
# Inside a sentence a capital marks a name. At the start every word has one, so there the choice rests on counts learned
# from text (scripts/build_casing.py -> lexicons/<lang>_casing.json.gz), on the spelling in WordNet, or on the same word
# having been met with a capital elsewhere in the text (``known_names``). No word is listed by hand.
_casing: Dict[str, dict] = {}
OPENING_SUBTYPES = (SubType.QUOTE_MARK, SubType.QUOTE_OPEN, SubType.PAREN_OPEN, SubType.TERMINAL, SubType.COLON, SubType.DASH)


def _load_casing(lang: str) -> dict:
    if lang not in _casing:
        try:
            with gzip.open(os.path.join(_LEXICONS_DIR, f"{lang}_casing.json.gz"), "rb") as f:
                d = json.load(f)
        except (OSError, ValueError):
            d = {"words": {}, "name_start_rate": 0.0, "word_start_rate": 1.0}
        _casing[lang] = d
    return _casing[lang]


def name_probability(text_lower: str, lang: str = "en") -> float:
    """P(this word is a name | it opens a sentence), from counted capitals; 0 if never seen with a capital inside one."""
    d = _load_casing(lang)
    inside, _start, lower = d["words"].get(text_lower, (0, 0, 0))
    name, word = d["name_start_rate"] * inside, d["word_start_rate"] * lower
    return name / (name + word) if name > 0 else 0.0


def always_a_name(text_lower: str, lang: str = "en") -> bool:
    """Counted often enough, and (almost) never without a capital: a name even in text written without capitals."""
    inside, _start, lower = _load_casing(lang)["words"].get(text_lower, (0, 0, 0))
    return inside >= 5 and lower <= 0.02 * inside


def _only_a_name_in_wordnet(text_lower: str) -> bool:
    wn = _get_wn()
    if wn is None:
        return False
    spellings = {lem.name() for syn in wn.synsets(text_lower) for lem in syn.lemmas() if lem.name().lower() == text_lower}
    return bool(spellings) and all(x[0].isupper() for x in spellings)


def resolve_names(words: List[Word], known_names=(), lang: str = "en") -> None:
    """Decide in place which capitalised words are names. Text without capitals, or with nothing else, is left alone."""
    alpha = [w for w in words if w.text[:1].isalpha()]
    caps = [w for w in alpha if w.text[0].isupper()]
    if not caps or (len(alpha) > 2 and len(caps) == len(alpha)):
        known = {k.lower() for k in known_names}
        for w in alpha:
            _set_tag(w, Tag.PROPN if w.text.lower() in known and w.text.lower() not in WORD_TAG_DICT else simple_tag(w.text.lower()))
        return
    known = {k.lower() for k in known_names}
    start, after_det = True, False
    for w in words:
        det, after_det = after_det, w.pos == Tag.DET
        if not w.text[:1].isalpha():
            start = start or any(st in w.subtypes for st in OPENING_SUBTYPES)
            continue
        low = w.text.lower()
        opens, start = start, False
        if not w.text[0].isupper():
            _set_tag(w, simple_tag(low))
        elif low in WORD_TAG_DICT or low in AMBIGUOUS_WORDS:    # a function word may still be somebody's name
            _set_tag(w, WORD_TAG_DICT.get(low, w.pos))
            w.maybe_name = low in known or name_probability(low, lang) > 0.0 and len(low) > 1
        elif det and any(t == Tag.NOUN for t, _s in lexicon_entry(low) or ()):     # a title: "the King" is still a king
            _set_tag(w, Tag.NOUN)
        elif not opens or low in known or is_bare_name_token(low) or name_probability(low, lang) >= 0.5 or _only_a_name_in_wordnet(low):
            _set_tag(w, Tag.PROPN)
        else:
            _set_tag(w, simple_tag(low))
            w.maybe_name = True


def _set_tag(w: Word, tag: Tag) -> None:
    if tag != w.pos:
        w.pos = tag
        w.subtypes = subtypes_for(w.text, tag)


# ---- every reading of a word, for any language ----------------------------------------------------
_forms: Dict[str, dict] = {}


def forms(lang: str) -> Dict[str, list]:
    """word -> [[tag, base form, count], ...], most frequent first, counted from annotated text
    (scripts/build_forms.py -> lexicons/<lang>_forms.json.gz); empty for a language that has no such file."""
    if lang not in _forms:
        try:
            with gzip.open(os.path.join(_LEXICONS_DIR, f"{lang}_forms.json.gz"), "rb") as f:
                _forms[lang] = json.load(f)["words"]
        except (OSError, ValueError):
            _forms[lang] = {}
    return _forms[lang]


_endings: Dict[str, dict] = {}
_says: Dict[str, dict] = {}


def form_says(word: str, tag: str, lang: str = "en") -> Dict[str, float]:
    """What the form of a word says beside its meaning, as weights: "walked" {"Past": 0.7} (else it is a participle), "kings"
    {"Plur": 1.0}. Counted, like ``suggests``, from which it takes the file."""
    if lang not in _says:
        try:
            with gzip.open(os.path.join(_LEXICONS_DIR, f"{lang}_endings.json.gz"), "rb") as f:
                _says[lang] = json.load(f).get("says", {})
        except (OSError, ValueError):
            _says[lang] = {}
    known, out = _says[lang].get(tag, {}), {}
    for key in [word[-m:] for m in range(1, 5) if len(word) > m + 1] + ["^" + word]:
        e = known.get(key)
        if e is not None:
            w = e["n"] / (e["n"] + (2.0 if key[0] == "^" else 10.0))
            out = {v: w * e.get(v, 0.0) + (1 - w) * out.get(v, 0.0) for v in {*out, *e} - {"n"}}
    return out


def suggests(text_lower: str, lang: str = "en") -> Dict[str, Dict[str, float]]:
    """What a spelling makes likely, as weights: {"tag": {"VERB": 0.6, ...}, "person": {"1s": 0.7}, "gender": {"Fem": 0.9}, ...}.
    Counted (scripts/build_endings.py -> lexicons/<lang>_endings.json.gz), the longest ending counting most, a shorter one
    filling in where few words were seen. A tendency, never a rule: context decides."""
    if lang not in _endings:
        try:
            with gzip.open(os.path.join(_LEXICONS_DIR, f"{lang}_endings.json.gz"), "rb") as f:
                _endings[lang] = json.load(f)["endings"]
        except (OSError, ValueError):
            _endings[lang] = {}
    out: Dict[str, Dict[str, float]] = {}
    keys = [text_lower[-m:] for m in range(1, 5) if len(text_lower) > m + 1] + ["^" + text_lower]
    for key in keys:
        e = _endings[lang].get(key)
        if e is None:
            continue
        w = e["n"] / (e["n"] + (2.0 if key[0] == "^" else 10.0))
        kinds = {"tag", "person", "gender", "form", "mood", "degree", "case"} - ({"tag"} if key[0] == "^" else set())     # a known word's classes: see forms()
        for k in kinds - ({"degree", "case"} - set(e)):            # an ending no adjective was seen with says nothing about degree, nor about case
            new, old = e.get(k, {}), out.get(k, {})
            out[k] = {v: w * new.get(v, 0.0) + (1 - w) * old.get(v, 0.0) for v in {*new, *old}}
    return {k: v for k, v in out.items() if v}


def guessed_tags(text_lower: str, lang: str = "en") -> List[Tag]:
    """Classes an unknown word may have by its ending, likeliest first; those with less than a tenth of the weight are left out."""
    return [Tag[t] for t, w in sorted(suggests(text_lower, lang).get("tag", {}).items(), key=lambda x: -x[1]) if w >= 0.1]


def counted_tags(text_lower: str, lang: str = "en") -> List[Tag]:
    """Parts of speech this spelling was seen with at least 3 times and in 3 of 100 cases, most frequent first."""
    seen = forms(lang).get(text_lower, ())
    total, by_tag = sum(n for _t, _lemma, n in seen), {}
    for t, _lemma, n in seen:
        by_tag[t] = by_tag.get(t, 0) + n
    return [Tag[t] for t, n in sorted(by_tag.items(), key=lambda x: -x[1]) if n >= 3 and n >= 0.03 * total]


_closed: Dict[str, tuple] = {}


def closed_class(lang: str):
    """(tags, ambiguous tags, subtypes) of ``lexicons/<lang>.json``."""
    if lang not in _closed:
        _closed[lang] = _load_closed_class(lang)
    return _closed[lang]


_by_meaning: Dict[str, Dict[str, List[Tag]]] = {}


def tags_by_meaning(word: str, lang: str) -> List[Tag]:
    """The parts of speech that the language file has a meaning of the word for: "la" is the article, and also her or it."""
    if lang not in _by_meaning:
        with open(os.path.join(_LEXICONS_DIR, f"{lang}.json"), encoding="utf-8") as f:
            entries = json.load(f)
        _by_meaning[lang] = {}
        stack = [entries]
        while stack:
            for w, e in stack.pop().items():
                if isinstance(e, dict) and isinstance(e.get("readings"), list):
                    _by_meaning[lang][w] = [Tag[p] for r in e["readings"] for p in r.get("pos", ())]
                elif isinstance(e, dict):
                    stack.append(e)
    return _by_meaning[lang].get(word, [])


def tag_by_files(sentence: str, lang: str, known_names=()) -> List[Word]:
    """Tag a sentence of a language that has nothing but its files: the closed-class lexicon, then counted forms; a capital
    inside the sentence is a name, and what is not known at all is a noun."""
    tags, _amb, subs = closed_class(lang)
    words, start = [], True
    for token in sentence.split():
        low = token.lower()
        counted = counted_tags(low, lang)
        letters = any(ch.isalnum() for ch in token)
        capital, opens = token[:1].isupper(), start
        start = start and not letters
        if not letters:
            tag = tags.get(low, Tag.PUNCT)              # "+" is a word where the language file says so
        elif low in known_names or (capital and not opens and low not in tags):
            tag = Tag.PROPN
        else:
            tag = tags.get(low) or (counted[0] if counted else Tag.NUM if looks_like_number(low) else Tag.PROPN if capital else
                                    next((t for t in guessed_tags(low, lang) if t != Tag.PROPN), Tag.NOUN))
        words.append(Word(token, tag, list(subs.get(low, []))))
        words[-1].maybe_name = capital and opens and tag not in (Tag.PROPN, Tag.PUNCT)
    return words


def readings_of(word: Word, lang: str = "en") -> List[Tuple[Tag, List[SubType]]]:
    """Every part of speech this word may have here, each with the subtypes it has in that reading; the tagger's own choice
    comes first. Nothing is decided: that is for the grammar or the encoder."""
    low, tags = word.text.lower(), [word.pos]
    if word.pos != Tag.PUNCT and not (word.pos == Tag.PROPN and word.text[:1].isupper() and not word.maybe_name):
        if lang == "en":
            tags += get_possible_tags(word)
        else:
            tags += closed_class(lang)[1].get(low, []) + [t for t, _s in (es_lexicon_entry(low) if lang == "es" else None) or ()] + [Tag.PROPN] * bool(word.maybe_name)
            tags += tags_by_meaning(low, lang)
        counted = counted_tags(low, lang)
        tags += [t for t in counted if t != Tag.PROPN or word.maybe_name]
        known = counted or (low in WORD_TAG_DICT or lexicon_entry(low) if lang == "en" else
                            low in closed_class(lang)[0] or (lang == "es" and es_lexicon_entry(low)))
        if not known and low.isalpha():         # an unknown word: whatever its ending makes possible
            tags += guessed_tags(low, lang)
    if lang == "en":
        return [(t, list(word.subtypes) if t == word.pos else retagged_subtypes(word, t)) for t in dict.fromkeys(tags)]
    if lang != "es":
        return [(t, list(word.subtypes)) for t in dict.fromkeys(tags)]
    old = es_lexicon_subtypes(low, word.pos)
    kept = [st for st in word.subtypes if st not in old]
    return [(t, list(word.subtypes) if t == word.pos else kept + [st for st in es_lexicon_subtypes(low, t) if st not in kept])
            for t in dict.fromkeys(tags)]


def subtypes_for(token: str, tag: Tag) -> List[SubType]:
    """Closed-class subtypes of the word plus the open-class ones of this part of speech."""
    low = token.lower()
    if tag == Tag.PROPN:
        return []
    subs = list(WORD_SUBTYPES.get(low, []))
    return subs + [st for st in lexicon_subtypes(low, tag) if st not in subs]


def retagged_subtypes(word: Word, tag: Tag) -> List[SubType]:
    """Subtypes of ``word`` read as another part of speech than the tagger's default: what belongs to the default reading
    alone is dropped, what the lexicon gives the new reading is added ("bit" as a verb is a past participle)."""
    old = lexicon_subtypes(word.text.lower(), word.pos)
    kept = [st for st in word.subtypes if st not in old]
    if tag == Tag.PROPN:
        return []
    return kept + [st for st in lexicon_subtypes(word.text.lower(), tag) if st not in kept]


def simple_tag(text: str) -> Tag:
    """
    Tag a single word using simple rules.

    Args:
        text: Word to tag

    Returns:
        POS tag
    """
    text_lower = text.lower()

    # Punctuation (".", "?", "!", ",", etc.) -> PUNCT, never an open-class
    # fallback. Without this a sentence-final "." falls through every
    # heuristic below to the bare "Default: noun" case, becomes a phantom
    # NOMINAL, and can wrongly satisfy a rule's "NOMINAL after" pattern
    # (e.g. "is ... ." reading "." as its direct object) -- a spurious
    # match that collides with an unrelated anchor elsewhere in the
    # sentence and derails quantum branching (see aux1/predicate1 subord
    # interaction, M-round subordinate-clause fix).
    if text and all(ch in string.punctuation for ch in text):
        return Tag.PUNCT

    # Check dictionary
    if text_lower in WORD_TAG_DICT:
        return WORD_TAG_DICT[text_lower]

    # Capitalized words (not at start) → Proper noun. Checked BEFORE the
    # lexicon so names that are also common words ("Mark", "Bill") stay PROPN.
    if text and text[0].isupper() and text not in ["I", "A"]:
        return Tag.PROPN

    # Open-class lexicon (generated from WordNet, plus hyphen-compound and
    # on-demand WordNet/morphy fallback tiers): entry [0] is the frequency-
    # ordered context-free default; the lattice can branch via get_possible_tags.
    entry = lexicon_entry(text_lower)
    if entry:
        return entry[0][0]

    # Bare digit sequence/date -> NUM, never an open-class fallback.
    if looks_like_number(text_lower):
        return Tag.NUM

    # Not in the lexicon, but counted in annotated text ("than", "yeah")
    counted = counted_tags(text_lower)
    if counted:
        return counted[0]

    # Uncovered alphabetic token -> assume proper name (PROPN).
    if text_lower.isalpha():
        return Tag.PROPN

    # Default: noun
    return Tag.NOUN


def _build_word(token: str) -> Word:
    """Tag *token* and attach closed-class and open-class morphological subtypes."""
    tag = simple_tag(token)
    token_lower = token.lower()
    subtypes = WORD_SUBTYPES.get(token_lower, []).copy()
    for st in lexicon_subtypes(token_lower, tag):
        if st not in subtypes:
            subtypes.append(st)
    return Word(token, tag, subtypes)


def resolve_quote_direction(words: List[Word]) -> None:
    """Give each bare quotation mark (lexicon subtype QUOTE_MARK) a direction, in place.

    Language-neutral: no character is named here; a token is a quotation mark because its lexicon
    entry says so. Per mark string, marks alternate open / close in sentence order. With an odd
    count the sentence is a fragment of a longer quotation: if the first mark opens the sentence it
    is an opener, otherwise if the last mark is followed only by sentence-final marks it is a
    closer (so the run starts with a closer); otherwise the run starts with an opener."""
    by_mark: Dict[str, List[int]] = {}
    for i, w in enumerate(words):
        if SubType.QUOTE_MARK in w.subtypes:
            by_mark.setdefault(w.text, []).append(i)
    for idxs in by_mark.values():
        opens = True
        if len(idxs) % 2 == 1 and idxs[0] != 0:
            tail = words[idxs[-1] + 1:]
            if all(SubType.TERMINAL in t.subtypes for t in tail):
                opens = False
        for i in idxs:
            words[i].subtypes.append(SubType.QUOTE_OPEN if opens else SubType.QUOTE_CLOSE)
            opens = not opens


def tag_sentence(sentence: str, known_names=()) -> List[Word]:
    """
    Tag an entire sentence.

    Args:
        sentence: Input sentence as string. Capitals are used if it has any; lower-case text is read as before.
        known_names: words already known to be names

    Returns:
        List of Word objects with POS tags and subtypes
    """
    words = [_build_word(token) for token in sentence.split() if token.strip()]
    resolve_quote_direction(words)
    if known_names or any(w.text[:1].isupper() for w in words):
        resolve_names(words, known_names)
    return words


def tag_words(text_list: List[str]) -> List[Word]:
    """
    Tag a list of word strings.

    Args:
        text_list: List of word strings

    Returns:
        List of Word objects with POS tags and subtypes
    """
    return [_build_word(text) for text in text_list]


# ========== SPANISH TAGGING FUNCTIONS ==========

def simple_tag_spanish(text: str) -> Tag:
    """
    Tag a single Spanish word using simple rules.

    Args:
        text: Spanish word to tag

    Returns:
        POS tag
    """
    text_lower = text.lower()

    # Punctuation (incl. inverted ¿/¡) -> PUNCT, never an open-class fallback.
    # See the module-level guard note by _ES_PUNCT_EXTRA and simple_tag's own
    # comment for why this must run before every other branch.
    if text and all(ch in string.punctuation or ch in _ES_PUNCT_EXTRA for ch in text):
        return Tag.PUNCT

    # Check Spanish dictionary
    if text_lower in SPANISH_WORD_TAG_DICT:
        return SPANISH_WORD_TAG_DICT[text_lower]

    # Capitalized words (not sentence-initial in practice; mirrors English's
    # simple_tag PROPN guard) → Proper noun. Checked BEFORE the lexicon so
    # names that are also common words stay PROPN.
    if text[0].isupper():
        return Tag.PROPN

    # Open-class Spanish lexicon (generated from OMW-es): entry [0] is the
    # sense-count-ordered default (see build_parser_lexicon.py --lang spa's
    # docstring for why this is a weaker MFS proxy than English's frequency
    # order).
    counted = counted_tags(text_lower, "es")
    if counted:
        return counted[0]
    entry = es_lexicon_entry(text_lower)
    if entry:
        return entry[0][0]

    # Unknown: what its ending usually is
    guess = [t for t in guessed_tags(text_lower, "es") if t != Tag.PROPN]
    return guess[0] if guess else Tag.NOUN


def _usually_participle(text_lower: str, lang: str = "es") -> bool:
    said = suggests(text_lower, lang)
    f = said.get("form", {})
    return f.get("Part", 0.0) + f.get("Ger", 0.0) > max(0.5 * sum(f.values()), 0.2)


def tag_spanish_sentence(sentence: str, known_names=()) -> List[Word]:
    """
    Tag a Spanish sentence.

    Args:
        sentence: Input Spanish sentence as string

    Returns:
        List of Word objects with POS tags and subtypes
    """
    # Simple tokenization (split on whitespace)
    tokens = sentence.split()

    words = []
    start = True                # the first word has a capital whatever it is
    for token in tokens:
        if token.strip():  # Skip empty tokens
            low = token.lower()
            opens = start and token[:1].isupper()
            start = start and not token[:1].isalpha()
            covered = low in SPANISH_WORD_TAG_DICT or low in forms("es") or es_lexicon_entry(low)
            tag = Tag.PROPN if low in known_names else simple_tag_spanish(low if opens and covered else token)

            # Look up subtypes from Spanish dictionary
            subtypes = SPANISH_WORD_SUBTYPES.get(token.lower(), []).copy()

            # Add suffix-based subtypes for Spanish
            token_lower = token.lower()

            # Morphological subtypes from the open-class Spanish lexicon
            for st in es_lexicon_subtypes(token_lower, tag):
                if st not in subtypes:
                    subtypes.append(st)

            if tag == Tag.VERB and _usually_participle(token_lower) and SubType.PARTICIPLE not in subtypes:
                subtypes.append(SubType.PARTICIPLE)

            words.append(Word(token, tag, subtypes))
            words[-1].maybe_name = bool(opens and tag != Tag.PROPN)

    return words


def tag_spanish_words(text_list: List[str]) -> List[Word]:
    """
    Tag a list of Spanish word strings.

    Args:
        text_list: List of Spanish word strings

    Returns:
        List of Word objects with POS tags and subtypes
    """
    words = []
    for text in text_list:
        tag = simple_tag_spanish(text)
        subtypes = SPANISH_WORD_SUBTYPES.get(text.lower(), []).copy()

        # Add suffix-based subtypes
        text_lower = text.lower()

        # Morphological subtypes from the open-class Spanish lexicon
        for st in es_lexicon_subtypes(text_lower, tag):
            if st not in subtypes:
                subtypes.append(st)

        if tag == Tag.VERB and _usually_participle(text_lower) and SubType.PARTICIPLE not in subtypes:
            subtypes.append(SubType.PARTICIPLE)

        words.append(Word(text, tag, subtypes))

    return words


# spaCy replaces the tagger above only when QUANTUM_PARSER_USE_SPACY=1. It used to do so whenever it was installed,
# which it is on Colab and is not in CI: the same text then got other tags and no subtypes, and USVS came out with
# other property axes (527 of 17,334), so results differed by machine without any message.
try:
    if os.environ.get("QUANTUM_PARSER_USE_SPACY") != "1":
        raise ImportError("spaCy tagging not requested")
    import spacy
    _nlp = None

    def tag_sentence_spacy(sentence: str) -> List[Word]:
        """
        Tag sentence using spaCy (if available).

        Args:
            sentence: Input sentence

        Returns:
            List of Word objects
        """
        global _nlp
        if _nlp is None:
            _nlp = spacy.load("en_core_web_sm")

        doc = _nlp(sentence)

        # Map spaCy tags to our Tag enum
        SPACY_TAG_MAP = {
            "DET": Tag.DET,
            "NOUN": Tag.NOUN,
            "PROPN": Tag.PROPN,
            "VERB": Tag.VERB,
            "AUX": Tag.AUX,
            "ADJ": Tag.ADJ,
            "ADV": Tag.ADV,
            "ADP": Tag.ADP,
            "CCONJ": Tag.CCONJ,
            "SCONJ": Tag.SCONJ,
            "PRON": Tag.PRON,
            "NUM": Tag.NUM,
            "PART": Tag.PART,
            "INTJ": Tag.INTJ,
            "PUNCT": Tag.PUNCT,
            "SYM": Tag.SYM,
            "X": Tag.X,
        }

        words = []
        for token in doc:
            tag = SPACY_TAG_MAP.get(token.pos_, Tag.NOUN)
            words.append(Word(token.text, tag))

        return words

    tag_sentence = tag_sentence_spacy

except ImportError:
    # not requested or not installed: keep the tagger above
    pass
