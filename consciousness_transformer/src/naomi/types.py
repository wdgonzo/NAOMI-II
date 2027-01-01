"""What encoder, memory and mind hand to each other: a sentence as a tree of words. Keep it small."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Memory layers (working names, not law): one graph, every clause tagged with one.
LAYERS = ("current", "short_term", "long_term", "fact")


# Relation labels are the parser grammar's own structural edge types (SUBJECT, OBJECT, DESCRIPTION,
# SPECIFICATION, MODIFICATION, PREPOSITION, SUBORDINATION, COORDINATION, ...), never semantic roles.
# The only labels this package adds are the structural placeholders below.
REL_ROOT = "ROOT"                   # the tree's top node (the main predicate as the parser identifies it)
REL_UNATTACHED = "UNATTACHED"       # the grammar left this token (or component) unattached
KIND_WORD, KIND_NAME = "word", "name"   # a name (proper noun / numeral) is a variable with no meaning point
SOURCE_PARSER, SOURCE_ENCODER, SOURCE_LEGACY, SOURCE_NONE = "parser", "encoder", "encoder_v6_legacy", "none"


@dataclass
class Node:
    """One token of the sentence. Every non-punctuation token is exactly one Node, attached to
    exactly one head (its parent in the nested ``children`` lists) by the relation ``rel``."""

    rel: str                        # structural relation to the head (grammar edge type), or ROOT/UNATTACHED
    token: str                      # surface token, lowercased
    token_index: Optional[int]      # position in the tagged sentence; None only for the synthetic ROOT
    lemma: str
    pos: str                        # coarse part-of-speech tag as the pipeline's tagger gives it
    kind: str = KIND_WORD           # "word" | "name"
    senses: List[str] = field(default_factory=list)   # candidate senses, best-first, uncommitted
    sense: Optional[str] = None     # memory picks this when the tree is stored
    label: Optional[str] = None     # the parser's own node category (diagnostic only)
    subtypes: List[str] = field(default_factory=list)  # the tagger's own subtype names (diagnostic only)
    children: List["Node"] = field(default_factory=list)
    originally: Optional[str] = None  # original POS before phrase-coordination promotion (e.g. "CCONJ")
    implied: Optional[int] = None     # not spoken: the word whose form implies it ("quiero" -> I); then token_index lies past the sentence
    sure: float = 1.0                 # how likely it is that this is implied
    form: Dict[str, float] = field(default_factory=dict)   # what its form says beside its meaning, on USVS dimensions ("walked": BEFORE), as weights
    also: List[tuple] = field(default_factory=list)        # as another part of speech: [(share, lemma, senses, form)], without senses for a name; what is left of 1 is for the node's own
    helpers: List[str] = field(default_factory=list)      # helper verbs whose meaning went into ``form`` ("did", "can")
    folded: List["Node"] = field(default_factory=list)    # those helpers themselves, with what else each may be ("will", "Will"): nothing is lost by folding
    point: Dict[str, float] = field(default_factory=dict)  # a free point that the mind made, which may be of no word or of several at once; then ``senses`` is empty
    instance: Optional[str] = None    # which particular one (two people's dogs share a concept, not an instance)


@dataclass
class Tree:
    """A sentence as a tree of Nodes plus the adapter's diagnostics."""

    sentence: str
    root: Node
    source: str = SOURCE_PARSER     # "parser" | "encoder_v6_legacy"
    diagnostics: List[dict] = field(default_factory=list)
    # where every word may hang, by its number: [(word, head or -1 for the top, relation, share)], the head it has in ``root`` first. A sentence
    # with five open places has more readings than can be listed; word by word they are all here.
    open: List[tuple] = field(default_factory=list)
    second: bool = False            # the other way to take the sentence, the next likeliest: it stands beside the first, and may turn out to be the right one
    other: Optional["Tree"] = None  # that one, if there is any worth a look


@dataclass
class ReadResult:
    sentence: str
    tree: Optional[Tree] = None
    source: str = SOURCE_NONE       # "parser" | "encoder_v6_legacy" | "none"
    seconds: float = 0.0
    sure: float = 1.0               # how sure the reader is of ``tree`` among the ways it saw to read the sentence
    others: List[tuple] = field(default_factory=list)   # those other ways: (Tree, probability), likeliest first
