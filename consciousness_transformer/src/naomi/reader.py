"""Reader: sentence -> ReadResult (a Tree: every non-punctuation token a node, uncommitted senses).

The learned encoder (``naomi.trees``) reads. ``use_encoder=False`` lets the grammar file read by itself, to teach or to compare.
What depends on a language is in its files (``quantum_parser/lexicons``, ``grammars``), not here: no word of any language stands in
this file. What is still decided here and not learned: which class of word is a name (proper nouns and numbers: no meaning point),
that a word of the language file has only the meanings given there, and which spelling is always a name (counted capitals).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import signal
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .tree import ROOT_TOKEN, attach_graph, reading_confidence, tree_from_dict, tree_to_dict, walk
from .words import GIVEN, Words
from .types import (KIND_NAME, KIND_WORD, REL_ROOT, REL_UNATTACHED, SOURCE_NONE,
                    SOURCE_PARSER, Node, ReadResult, Tree)

CT_DIR = Path(__file__).resolve().parents[2]  # .../consciousness_transformer

PARSER_MAX_HYPOTHESES = 4000
DEFAULT_ENCODER_CKPT = "runs/trees_2027-01-01/best.pt"
SOURCE_ENCODER = "encoder"
_WN_POS = {"NOUN": "n", "VERB": "v", "ADJ": "a", "ADV": "r"}      # for the decoder, which still asks the wordnet itself
# tagger categories whose tokens are names: variables with no meaning point (owner: numerals too, for now)
_NAME_POS = ("PROPN", "NUM")
_PUNCT_POS = "PUNCT"
FN_PREFIX = "fn."  # id prefix of closed-class lexicon senses (see nsm_ct.ground.usvs)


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


# --------------------------------------------------------------------------- words
_SENSE_SPACE = None  # the extended (614-axis) USVS the seam consults, loaded once


def _sense_space():
    global _SENSE_SPACE
    if _SENSE_SPACE is None:
        from nsm_ct.ground.usvs import load_usvs
        _SENSE_SPACE = load_usvs(str(CT_DIR / "data" / "usvs"))
    return _SENSE_SPACE


def firsts(tree: Tree):
    """The links of the tree itself, out of all that its words may have."""
    seen = set()
    return [x for x in tree.open if not (x[0] in seen or seen.add(x[0]))]


@lru_cache(maxsize=None)
def _form_points() -> dict:
    return json.loads((CT_DIR / "data" / "usvs" / "unspoken.json").read_text(encoding="utf-8"))["forms"]


SELDOM = 0.25                   # a share of the uses of a finite form that is not reckoned with: "drew" is past


@lru_cache(maxsize=100000)
def _form_of(token: str, pos: str, lang: str, finite: bool = False) -> Tuple[Tuple[str, float], ...]:
    out: Dict[str, float] = {}
    says = {k: v for k, v in GIVEN.form_says(token, pos, lang).items() if k in _form_points()}
    if finite:                                  # one of its uses is meant, and not one that is hardly ever met
        says = {k: v for k, v in says.items() if v >= SELDOM * sum(says.values())}
    whole = sum(says.values()) if finite else 1.0
    for value, share in says.items():
        share /= whole
        for dim, v in _form_points().get(value, {}).items():
            out[dim] = out.get(dim, 0.0) + share * v
    return tuple(sorted((d, round(v, 2)) for d, v in out.items() if v >= 0.05))


def form_of(token: str, pos: str, senses: List[str], lang: str, finite: bool = False) -> Dict[str, float]:
    """What the form of an open-class word says beside its meaning, as a soft point on USVS dimensions: "walked" lies on BEFORE,
    "kings" on MUCH_MANY. A word of the language file has all of that on its own point already. ``finite``: a verb that is known to be the finite one
    of its clause; "saved" is a participle more often than not, and with a subject and no helper it is past all the same."""
    return {} if any(s.startswith(FN_PREFIX) for s in senses) else dict(_form_of(token, pos, lang, finite))


def make_node(rel: str, token: str, idx: Optional[int], pos: str, label: Optional[str] = None,
              subtypes: Optional[List[str]] = None, lang: str = "en", strict_pos: bool = False,
              book: Optional[Words] = None) -> Node:
    token = (token or "").lower()
    subs = list(subtypes or [])
    if pos in _NAME_POS:                    # "seven", "siete" and "7" are one name, by the language file
        many = list((book or GIVEN).of(lang).entry(token).get("f", {}).get(pos, ()))              # how many it is, if the language file says so: then it is a small word as any other
        return Node(rel=rel, token=token, token_index=idx, lemma=(book or GIVEN).lemmas(token, pos, lang)[0], pos=pos, kind=KIND_WORD if many else KIND_NAME,
                    label=label, subtypes=subs, senses=many)
    lemma, senses = (book or GIVEN).meanings(token, pos, lang, subs, strict=strict_pos)
    return Node(rel=rel, token=token, token_index=idx, lemma=lemma, pos=pos, kind=KIND_WORD, senses=senses,
                label=label, subtypes=subs, form=form_of(token, pos, senses, lang))


def synthetic_root() -> Node:
    return Node(rel=REL_ROOT, token=ROOT_TOKEN, token_index=None, lemma=ROOT_TOKEN, pos=ROOT_TOKEN)


# --------------------------------------------------------------------------- what the language file says of how a small word stands in a tree
@lru_cache(maxsize=None)
def _readings(lang: str) -> Dict[str, list]:
    """word -> the readings that the language file gives of it."""
    from nsm_ct.ground.usvs import load_lexicon
    out, stack = {}, [load_lexicon(lang)]
    while stack:
        for w, e in stack.pop().items():
            if isinstance(e, dict):
                if "readings" in e:
                    out[w] = e["readings"]
                else:
                    stack.append(e)
    return out


def _reading(sense: str) -> dict:
    """The reading of a language file that a meaning of its own stands for; nothing for any other meaning."""
    if not sense.startswith(FN_PREFIX):
        return {}
    lang, rest = sense[len(FN_PREFIX):].split(".", 1)
    word, k = rest.rsplit(".", 1)
    return _readings(lang)[word][int(k) - 1]


def _may_only_be(words, lang) -> list:
    """A word that the language file keeps to its own classes ("fixed") is not offered as any other."""
    names = languages(lang)
    for w in words:
        def fits(o):
            own = _readings(names[o.of]).get(w.token, ())
            return not any(r.get("fixed") for r in own) or any(o.tag in r["pos"] for r in own)
        w.options = [o for o in w.options if fits(o)] or w.options
    return words


def _stand(tree: Tree) -> Tree:
    """What the language file says of single small words, done to a tree that was read:
    a helper that says more than a form of its verb can ("stands") stays a word of its own under the verb, and of two meanings of a word
    that the file tells apart by what the word hangs on ("heads": the classes of that word), the one that fits stays."""
    for n, _d, parent in list(walk(tree.root)):
        if n.kind == KIND_NAME and n.senses:                    # a number: how many it is says the language file
            n.kind = KIND_WORD
        own = [s for s in n.senses if s.startswith(FN_PREFIX)]
        if parent is not None and any("heads" in _reading(s) for s in own):
            fit = [s for s in own if parent.pos in _reading(s).get("heads", ())] or [s for s in own if "heads" not in _reading(s)]
            n.senses = [s for s in n.senses if s in fit or s not in own]
        for c in [c for c in n.folded if any(_reading(s).get("stands") for s in c.senses[:1])]:
            n.folded.remove(c)
            n.helpers.remove(c.token)
            kept = {d for x in n.folded for s in x.senses[:1] for d in _sense_space().sense_signature(s)}
            for d in set(_sense_space().sense_signature(c.senses[0])) - kept:
                for form in (n.form, *(f for _p, _l, _s, f in n.also)):
                    form.pop(d, None)
            at = sum(x.token_index is not None and x.token_index < c.token_index for x in n.children)
            n.children.insert(at, c)
            tree.open.append((c.token_index, n.token_index, c.rel, 1.0))
    return tree


class Reader:
    def __init__(self, lang="en", encoder_ckpt: str = DEFAULT_ENCODER_CKPT,
                 parser_seconds: Optional[float] = None, cache_path: Optional[str] = None,
                 use_parser: bool = True, use_encoder: bool = True, surface: bool = False, words: Words = GIVEN):
        self.lang, self.surface, self.words = lang, surface, words          # surface: only the spoken words, as in a treebank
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
        """Capitals count only where the language has counted them (scripts/build_words.py)."""
        return all(GIVEN.of(n).about["looks_at"] for n in languages(self.lang))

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
        key = f"te10{self.words.changed or str()}{self._which_encoder()}{self.surface}{self.lang}{self._names_key()}|{sentence}"
        if key not in self._cache:
            from .trees import words_of
            enc = self._get_encoder()
            words = _may_only_be(words_of(sentence, self.lang, self._names, self.words), self.lang)
            got = enc.readings(sentence, self.lang, self._names, words=words, surface=self.surface, book=self.words)
            self._cache_put(key, {"trees": [[tree_to_dict(_stand(r.tree)), r.prob] for r in got]})
        trees = [(tree_from_dict(t), p) for t, p in self._cache[key]["trees"]]
        spent = time.perf_counter() - t0
        if not trees:
            return ReadResult(sentence=sentence, source=SOURCE_NONE, seconds=spent)
        return ReadResult(sentence=sentence, tree=trees[0][0], source=trees[0][0].source, seconds=spent, sure=round(math.prod([p for i, _h, _r, p in firsts(trees[0][0])]), 4), others=trees[1:])

    def _certain_names(self, words) -> set:
        if not self._uses_case:
            return set()
        return {w for w in words if all(GIVEN.always_a_name(w, n) for n in languages(self.lang))}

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

    def otherwise(self, sentence: str, at: int) -> List[Tree]:
        """Every other way to take the word number ``at`` of the sentence, the likeliest first, each with the best tree that goes with it."""
        first = self.read(sentence)
        if first.tree is None:
            return []
        out = self._get_encoder().otherwise(sentence, at, self.lang, self._names, book=self.words, but=first.tree)
        for t in out:
            _stand(t).second = True
        return out

    def read_question(self, question: str) -> ReadResult:
        """Alias of :meth:`read`: questions get no special treatment here."""
        return self.read(question)
