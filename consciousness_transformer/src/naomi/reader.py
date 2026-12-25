"""Reader: sentence -> ReadResult (a Tree: every non-punctuation token a node, uncommitted senses).

The learned encoder (``naomi.trees``) reads. ``use_encoder=False`` lets the grammar file read by itself, to teach or to compare.
What depends on a language is in its files (``quantum_parser/lexicons``, ``grammars``), not here: no word of any language stands in
this file. What is still decided here and not learned: which class of word is a name (proper nouns and numbers: no meaning point),
that a word of the language file has only the meanings given there, and which spelling is always a name (counted capitals).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import signal
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .tree import ROOT_TOKEN, attach_graph, reading_confidence, tree_from_dict, tree_to_dict
from .types import (KIND_NAME, KIND_WORD, REL_ROOT, REL_UNATTACHED, SOURCE_NONE,
                    SOURCE_PARSER, Node, ReadResult, Tree)

CT_DIR = Path(__file__).resolve().parents[2]  # .../consciousness_transformer

PARSER_MAX_HYPOTHESES = 4000
DEFAULT_ENCODER_CKPT = "runs/trees_2026-12-24b/best.pt"
SOURCE_ENCODER = "encoder"
# tagger categories (the pipeline's own UPOS names) -> WordNet part-of-speech letters (lexicon access)
_WN_POS = {"NOUN": "n", "VERB": "v", "ADJ": "a", "ADV": "r"}
# tagger categories whose tokens are names: variables with no meaning point (owner: numerals too, for now)
_NAME_POS = ("PROPN", "NUM")
_PUNCT_POS = "PUNCT"
_PARSER_DIR, _LEXICON_DIR = "quantum_parser", "lexicons"
_WORDNET_HAS = ("NOUN", "VERB", "ADJ", "ADV")
FN_PREFIX = "fn."  # id prefix of closed-class lexicon senses (see nsm_ct.ground.usvs)
_INFLECTED_SUBS = frozenset({"PAST", "PAST_PARTICIPLE", "PRESENT_PARTICIPLE", "PLURAL"})


_PARTICLE, _AUX, NOUN_CLITIC, _OWNER = "PART", "AUX", "NOUN_CLITIC_LEFT", "PREPOSITION"
_CLAUSAL = ("VERBAL", "PREDICATE", "CLAUSE")


def _owns(i: int, edges) -> bool:
    return any(t == _OWNER and p == i for t, p, _c in edges)


class _ParserTimeout(Exception):
    pass


def languages(lang) -> tuple:
    """The languages a sentence is read with: one (its code, or a grammar table), several, or several with how likely each is before
    anything is read."""
    return tuple(lang) if isinstance(lang, (tuple, list, dict)) else (lang,)


def normalize(text: str, keep_case: bool = False, lang="en") -> str:
    """Lowercase + whitespace/punctuation tokenisation, exactly the corpus pipeline's. ``keep_case`` keeps capitals,
    which the tagger needs to tell names from words."""
    from nsm_ct.corpus_text import _tokenize_words
    return " ".join(_tokenize_words(text, keep_case, lang))


def suggests(word: str, lang: str = "en"):
    """What the spelling of a word makes likely (``quantum_parser``: counted endings), as weights."""
    tagger(lang)
    from src.parser.pos_tagger import suggests as by_ending
    return by_ending(word.lower(), lang)


def tagger(lang: str = "en"):
    """(tag a sentence, every reading of a tagged word) for the language."""
    if str(CT_DIR.parent / _PARSER_DIR) not in sys.path:
        sys.path.insert(0, str(CT_DIR.parent / _PARSER_DIR))
    from src.parser import pos_tagger as T
    own = {"en": T.tag_sentence, "es": T.tag_spanish_sentence}
    return own.get(lang) or (lambda text, names=(): T.tag_by_files(text, lang, names)), T.readings_of


@lru_cache(maxsize=None)
def _wordnet_of(lang: str) -> str:
    """Which wordnet has this language's words (its meanings are the same points: they are the same synsets)."""
    with open(CT_DIR.parent / _PARSER_DIR / _LEXICON_DIR / f"{lang}.json", encoding="utf-8") as f:
        return json.load(f).get("wordnet", "eng")


# --------------------------------------------------------------------------- wordnet
@lru_cache(maxsize=None)
def _bases(lang: str) -> dict:
    """Base forms that the counted ones lack, by part of speech; all are kept (Spanish "fue" as a verb: of ir, and of ser)."""
    with open(CT_DIR.parent / _PARSER_DIR / _LEXICON_DIR / f"{lang}.json", encoding="utf-8") as f:
        return json.load(f).get("base_forms", {})


@lru_cache(maxsize=None)
def _endings_of_bases(lang: str) -> dict:
    path = CT_DIR.parent / _PARSER_DIR / _LEXICON_DIR / f"{lang}_bases.json.gz"
    if not path.exists():
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return {_WN_POS[t]: d for t, d in json.load(f).items()}


def _bases_by_ending(token: str, pos: str, lang: str) -> List[str]:
    """Base forms of a word that was never counted: those that words with its ending have (the longest that gives one with a meaning), with at
    least a tenth of the weight of the commonest."""
    ends = _endings_of_bases(lang).get(pos, {})
    for i in range(1, len(token) + 1):
        got = [(n, token[:i] + e) for e, n in ends.get(token[i:], {}).items() if _wn_senses(token[:i] + e, pos, True, lang)]
        if got:
            return [w for n, w in sorted(got, key=lambda x: -x[0]) if n >= 0.1 * max(got)[0]]
    return []


@lru_cache(maxsize=50000)
def _wn_lemmas(token: str, pos: Optional[str], lang: str = "en") -> Tuple[str, ...]:
    if _wordnet_of(lang) != "eng":
        tagger(lang)
        from src.parser.pos_tagger import forms
        found = [lem for t, lem, _n in forms(lang).get(token, ()) if pos in (None, _WN_POS.get(t), "v" if t == "AUX" else None)]
        if pos and not any(_wn_senses(lem, pos, True, lang) for lem in found):
            found += _bases_by_ending(token, pos, lang)
        return tuple(dict.fromkeys(found)) or (token,)
    try:
        from nltk.corpus import wordnet as wn
        out: List[str] = []
        for p in ([pos] if pos else ["v", "n", "a", "r"]):
            for m in wn._morphy(token, p):
                if m not in out:
                    out.append(m)
        if out:
            return tuple(out)
    except Exception:
        pass
    return (token,)


@lru_cache(maxsize=50000)
def _wn_lemma(token: str, pos: Optional[str]) -> str:
    return _wn_lemmas(token, pos)[0]


@lru_cache(maxsize=50000)
def _wn_senses(lemma: str, pos: Optional[str], strict_pos: bool = False, lang: str = "en") -> Tuple[str, ...]:
    try:
        from nltk.corpus import wordnet as wn
        ss, w = [], _wordnet_of(lang)
        if pos:
            ss = list(wn.synsets(lemma, pos=pos, lang=w))
            if pos == "a":
                ss += list(wn.synsets(lemma, pos="s", lang=w))
        # Every meaning of this part of speech; those of others only if it has none (and never with ``strict_pos``).
        # Nothing is cut off here: which one it is, is decided where the statement is used (naomi.senses).
        if not ss and not (strict_pos and pos):
            ss = wn.synsets(lemma, lang=w)
        return tuple(s.name() for s in ss)
    except Exception:
        return ()


_SENSE_SPACE = None  # the extended (614-axis) USVS the seam consults, loaded once


def _sense_space():
    global _SENSE_SPACE
    if _SENSE_SPACE is None:
        from nsm_ct.ground.usvs import load_usvs
        _SENSE_SPACE = load_usvs(str(CT_DIR / "data" / "usvs"))
    return _SENSE_SPACE


def sense_candidates(token: str, lemma: str, wn_pos: Optional[str], pos: Optional[str] = None,
                     lang: str = "en", extra_lemmas: Tuple[str, ...] = (), strict_pos: bool = False) -> List[str]:
    """THE single seam for candidate senses (best-first, uncommitted). Called for every non-name
    token, function words included; empty list if the lexicon knows nothing.

    The per-language closed-class lexicon is consulted first through USVS (``senses_of_surface``
    with the node's part of speech as the hint): a word it defines gets its lexicon sense(s)
    (ids carry the lexicon prefix). Every other word keeps its WordNet candidates across all
    morphological lemmas, best-first and interleaved when multiple stems apply."""
    try:
        cands, _ = _sense_space().senses_of_surface(token, pos, lang)
        if cands and all(c.startswith(FN_PREFIX) for c in cands):
            more = _wn_senses(lemma, wn_pos, True, lang) if wn_pos and pos in _WORDNET_HAS else ()     # "have" is ours, and "have lunch" the wordnet's
            return [*cands, *(s for s in more if s not in cands)]
    except Exception:
        pass
    lemmas: List[str] = []
    for lm in (lemma, *extra_lemmas):
        if lm and lm not in lemmas:
            lemmas.append(lm)
    if len(lemmas) <= 1:
        return list(_wn_senses(lemma, wn_pos, strict_pos, lang))
    per_lemma = [list(_wn_senses(lm, wn_pos, strict_pos, lang)) for lm in lemmas]
    merged: List[str] = []
    max_len = max((len(xs) for xs in per_lemma), default=0)
    for idx in range(max_len):
        for xs in per_lemma:
            if idx < len(xs) and xs[idx] not in merged:
                merged.append(xs[idx])
    return merged


def firsts(tree: Tree):
    """The links of the tree itself, out of all that its words may have."""
    seen = set()
    return [x for x in tree.open if not (x[0] in seen or seen.add(x[0]))]


@lru_cache(maxsize=None)
def _form_points() -> dict:
    return json.loads((CT_DIR / "data" / "usvs" / "unspoken.json").read_text(encoding="utf-8"))["forms"]


@lru_cache(maxsize=100000)
def _form_of(token: str, pos: str, lang: str) -> Tuple[Tuple[str, float], ...]:
    tagger(lang)
    from src.parser.pos_tagger import form_says
    out: Dict[str, float] = {}
    for value, share in form_says(token, pos, lang).items():
        for dim, v in _form_points().get(value, {}).items():
            out[dim] = out.get(dim, 0.0) + share * v
    return tuple(sorted((d, round(v, 2)) for d, v in out.items() if v >= 0.05))


def form_of(token: str, pos: str, senses: List[str], lang: str) -> Dict[str, float]:
    """What the form of an open-class word says beside its meaning, as a soft point on USVS dimensions: "walked" lies on BEFORE,
    "kings" on MUCH_MANY. A word of the language file has all of that on its own point already."""
    return {} if any(s.startswith(FN_PREFIX) for s in senses) else dict(_form_of(token, pos, lang))


def make_node(rel: str, token: str, idx: Optional[int], pos: str, label: Optional[str] = None,
              subtypes: Optional[List[str]] = None, lang: str = "en", strict_pos: bool = False) -> Node:
    token = (token or "").lower()
    subs = list(subtypes or [])
    if pos in _NAME_POS:                    # "seven", "siete" and "7" are one name, by the language file
        return Node(rel=rel, token=token, token_index=idx, lemma=_bases(lang).get(token, {}).get(pos, (token,))[0], pos=pos, kind=KIND_NAME,
                    label=label, subtypes=subs)
    lemma_pos = _WN_POS.get(pos) or ("v" if pos == "AUX" else None)
    lemmas = _wn_lemmas(token, lemma_pos, lang) if lemma_pos else (token,)
    if pos in _bases(lang).get(token, {}):
        lemmas = tuple(dict.fromkeys((*_bases(lang)[token][pos], *lemmas)))
    if len(lemmas) > 1 and any(st in _INFLECTED_SUBS for st in subs):
        non_surf = [lm for lm in lemmas if lm != token]
        surf = [lm for lm in lemmas if lm == token]
        lemmas = tuple(non_surf + surf)
    lemma = lemmas[0]
    senses = sense_candidates(token, lemma, _WN_POS.get(pos), pos, lang, lemmas[1:], strict_pos=strict_pos)
    return Node(rel=rel, token=token, token_index=idx, lemma=lemma, pos=pos, kind=KIND_WORD, senses=senses,
                label=label, subtypes=subs, form=form_of(token, pos, senses, lang))


def synthetic_root() -> Node:
    return Node(rel=REL_ROOT, token=ROOT_TOKEN, token_index=None, lemma=ROOT_TOKEN, pos=ROOT_TOKEN)


class Reader:
    def __init__(self, lang="en", encoder_ckpt: str = DEFAULT_ENCODER_CKPT,
                 parser_seconds: Optional[float] = None, cache_path: Optional[str] = None,
                 use_parser: bool = True, use_encoder: bool = True, surface: bool = False):
        self.lang, self.surface = lang, surface          # surface: only the spoken words, as in a treebank
        self.encoder_ckpt = self._resolve(encoder_ckpt)
        self.parser_seconds = float(parser_seconds if parser_seconds is not None else 5.0)
        self.use_parser, self.use_encoder = use_parser, use_encoder
        self.cache_path = self._resolve(cache_path) if cache_path else None
        self._parser = None
        self._names: Tuple[str, ...] = ()       # words of the current sentence known to be names
        self._enc, self._whose = None, None
        self._cache: Dict[str, dict] = {}
        if self.cache_path and self.cache_path.exists():
            self._load_cache()

    # ---- paths / cache -----------------------------------------------------
    @staticmethod
    def _resolve(p) -> Path:
        p = Path(p)
        return p if p.is_absolute() else CT_DIR / p

    def _load_cache(self) -> None:
        with open(self.cache_path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    self._cache[rec["k"]] = rec["v"]
                except Exception:
                    continue

    def _cache_put(self, key: str, val: dict) -> None:
        self._cache[key] = val
        if self.cache_path:  # write-through (append)
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"k": key, "v": val}) + "\n")

    def save_cache(self) -> None:
        """Rewrite the (write-through) cache file compactly."""
        if not self.cache_path:
            return
        tmp = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for k, v in self._cache.items():
                f.write(json.dumps({"k": k, "v": v}) + "\n")
        os.replace(tmp, self.cache_path)

    # ---- lazy resources ----------------------------------------------------
    def _get_parser(self):
        if self._parser is None:
            from nsm_ct.input_encoder import ParserInputEncoder
            from nsm_ct.structure import PARSE_LABELS
            from nsm_ct.tokenizer import SimpleTokenizer
            tok = SimpleTokenizer.build([], extra_tokens=list(PARSE_LABELS))
            self._parser = ParserInputEncoder(tok, lang=self.lang)
        self._parser.known_names = self._names
        return self._parser

    def _get_encoder(self):
        """The learned encoder (naomi.trees): one for all languages."""
        if self._enc is None:
            from .trees import TreeEncoder
            self._enc = TreeEncoder.load(str(self.encoder_ckpt), usvs=_sense_space()).to(os.environ.get("NAOMI_DEVICE", "cpu"))
        return self._enc

    def _which_encoder(self) -> str:
        """What was read by one encoder is not what another would read: a kept reading says whose it is."""
        if self._whose is None:
            if not self.encoder_ckpt.exists():
                raise FileNotFoundError(f"no encoder checkpoint at {self.encoder_ckpt}")
            self._whose = hashlib.sha256(self.encoder_ckpt.read_bytes()).hexdigest()[:12]
        return self._whose

    def tag_full(self, norm: str) -> Tuple[List[str], List[str], List[List[str]]]:
        """(tokens, UPOS tags, tagger subtype names) of a normalised sentence."""
        words = self._get_parser()._tag(norm)
        return ([w.text.lower() for w in words], [w.pos.name for w in words],
                [[getattr(st, "name", str(st)) for st in (w.subtypes or [])] for w in words])

    def tag(self, norm: str) -> Tuple[List[str], List[str]]:
        """(tokens, UPOS tags) of a normalised sentence, from the pipeline's own tagger."""
        t, p, _ = self.tag_full(norm)
        return t, p

    def tokens_of(self, sentence: str) -> Tuple[List[str], List[str]]:
        """(tokens, UPOS tags) of a raw sentence."""
        return self.tag(self._norm(sentence))

    def _norm(self, sentence: str) -> str:
        return normalize(sentence, keep_case=self._uses_case, lang=self.lang)

    @property
    def _uses_case(self) -> bool:
        """Capitals count only where the language has counted them (lexicons/<lang>_casing.json.gz)."""
        return all((CT_DIR.parent / _PARSER_DIR / _LEXICON_DIR / f"{n}_casing.json.gz").exists() for n in languages(self.lang))

    # ---- parser path -------------------------------------------------------
    def _raw_graph(self, norm: str) -> dict:
        """The parser's own hypothesis graph, JSON-able and cached: nodes (index, label, token),
        typed edges (type, parent, child) in the parser's order, and its unconsumed roots.
        ``{"fail": True}`` when the parser raised, hit the cap, or produced no hypothesis."""
        key = "g3|" + norm + self._names_key()
        if key in self._cache:
            return self._cache[key]
        parser = self._get_parser()
        out: dict = {"fail": True}
        use_alarm = threading.current_thread() is threading.main_thread() and hasattr(signal, "setitimer")
        old = None
        if use_alarm:
            def _h(signum, frame):
                raise _ParserTimeout()
            old = signal.signal(signal.SIGALRM, _h)
            signal.setitimer(signal.ITIMER_REAL, self.parser_seconds + 1.0)
        try:
            graph = parser._parse_graph(norm, max_hypotheses=PARSER_MAX_HYPOTHESES,
                                        max_seconds=self.parser_seconds)
            if graph is not None:
                out = {"fail": False, "nodes": [list(n) for n in graph.nodes],
                       "edges": [list(e) for e in graph.edges], "roots": list(graph.roots),
                       "tags": {str(i): t for i, t in graph.pos.items()},
                       "marks": {str(i): list(f) for i, f in graph.word_marks.items()}}
        except BaseException as exc:  # noqa: BLE001 -- cap hit, no hypothesis, anything
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
        finally:
            if use_alarm:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, old)
        self._cache_put(key, out)
        return out

    def _from_parser(self, norm: str, sentence: str) -> Optional[Tree]:
        raw = self._raw_graph(norm)
        if raw.get("fail"):
            return None
        tokens, pos, subs = self.tag_full(norm)
        # The part of speech is the one this reading of the sentence settled on, not the tagger's first guess.
        pos = [raw.get("tags", {}).get(str(i), t) for i, t in enumerate(pos)]
        subs = [raw.get("marks", {}).get(str(i), x) for i, x in enumerate(subs)]
        labels = {n[0]: n[1] for n in raw["nodes"]}
        # A particle this reading uses as a verb ("who 's sad", "what 's he eating") is a helper verb, not a possessive mark.
        verbs = {c for _t, p, c in raw["edges"] if labels.get(p) in _CLAUSAL} | {i for i in labels if labels[i] in _CLAUSAL}
        pos = [_AUX if t == _PARTICLE and i in verbs and NOUN_CLITIC in subs[i] and not _owns(i, raw["edges"]) else t for i, t in enumerate(pos)]
        diags: List[dict] = []
        for idx, _lab, tok in raw["nodes"]:
            if not (0 <= idx < len(tokens)) or (tok or "").lower() != tokens[idx]:
                diags.append({"kind": "graph_token_mismatch", "index": idx, "token": tok})

        def mk(i: int) -> Node:
            return make_node(REL_UNATTACHED, tokens[i], i, pos[i], labels.get(i), subs[i], self.lang)

        root, d = attach_graph(tokens, pos, [tuple(e) for e in raw["edges"]], raw["roots"], mk,
                               lambda i: pos[i] == _PUNCT_POS)
        from .grammar import promote_coordinated_nodes
        promote_coordinated_nodes(root)
        return Tree(sentence=sentence, root=root, source=SOURCE_PARSER, diagnostics=diags + d)

    # ---- encoder path / public ---------------------------------------------
    def _cached_tree(self, kind: str, sentence: str, build) -> Optional[Tree]:
        key = f"{kind}|{sentence}"
        if key not in self._cache:
            t = build()
            self._cache_put(key, {"tree": tree_to_dict(t) if t is not None else None})
        d = self._cache[key]["tree"]
        return tree_from_dict(d) if d is not None else None

    def read_parser(self, sentence: str, sentence_index=None) -> Optional[ReadResult]:
        """Parser-only reading, or None if the parser failed (error, cap, no hypothesis)."""
        t0 = time.perf_counter()
        t = self._cached_tree("tp3" + self._names_key(), sentence, lambda: self._from_parser(self._norm(sentence), sentence))
        if t is None:
            return None
        return ReadResult(sentence=sentence, tree=t, source=SOURCE_PARSER, seconds=time.perf_counter() - t0)

    def read_encoder(self, sentence: str, sentence_index=None) -> ReadResult:
        """The learned encoder's reading, with the other ways it sees to read the sentence."""
        t0 = time.perf_counter()
        key = f"te8{self._which_encoder()}{self.surface}{self.lang}{self._names_key()}|{sentence}"
        if key not in self._cache:
            got = self._get_encoder().readings(sentence, self.lang, self._names, surface=self.surface)
            self._cache_put(key, {"trees": [[tree_to_dict(r.tree), r.prob] for r in got]})
        trees = [(tree_from_dict(t), p) for t, p in self._cache[key]["trees"]]
        spent = time.perf_counter() - t0
        if not trees:
            return ReadResult(sentence=sentence, source=SOURCE_NONE, seconds=spent)
        return ReadResult(sentence=sentence, tree=trees[0][0], source=trees[0][0].source, seconds=spent, sure=round(math.prod([p for i, _h, _r, p in firsts(trees[0][0])]), 4), others=trees[1:])

    def _certain_names(self, words) -> set:
        if not self._uses_case:
            return set()
        if str(CT_DIR.parent / _PARSER_DIR) not in sys.path:
            sys.path.insert(0, str(CT_DIR.parent / _PARSER_DIR))
        from src.parser.pos_tagger import always_a_name
        return {w for w in words if all(always_a_name(w, n) for n in languages(self.lang))}

    def _names_key(self) -> str:
        return "|" + ",".join(self._names) if self._names else ""

    def read(self, sentence: str, sentence_index=None, known_names=()) -> ReadResult:
        """The likeliest tree and the other ways to read the sentence (``others``), from the encoder. What the grammar file
        knows is in the encoder: as what may attach to what, and as a teacher (scripts/train_trees.py). With
        ``use_encoder=False`` the grammar reads by itself, to teach or to compare. ``known_names``: words already met as names
        (``Memory.names()``, or the rest of the text), which settles a capital at the start of the sentence."""
        if self.use_parser:
            here = {w for n in languages(self.lang) for w in normalize(sentence, lang=n).split()}
            self._names = tuple(sorted((here & {n.lower() for n in known_names}) | self._certain_names(here)))
        if self.use_encoder:
            return self.read_encoder(sentence, sentence_index)
        rr = self.read_parser(sentence, sentence_index) if self.use_parser else None
        return rr if rr is not None else ReadResult(sentence=sentence, source=SOURCE_NONE)

    def read_question(self, question: str) -> ReadResult:
        """Alias of :meth:`read`: questions get no special treatment here."""
        return self.read(question)
