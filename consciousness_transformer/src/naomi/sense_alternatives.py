"""Passage-only lexical overlap baseline for ranking a reader node's candidate senses."""
import re
from functools import lru_cache

from nltk.corpus import wordnet as wn
from .tree import walk


@lru_cache(maxsize=8192)
def signature(sense):
    if sense.startswith("fn."):
        return frozenset()
    try:
        syn = wn.synset(sense)
    except (ValueError, KeyError):
        return frozenset()
    text = " ".join([syn.definition(), *syn.examples(), *syn.lemma_names()])
    words = re.findall(r"[a-z]+", text.lower())
    return frozenset(wn.morphy(word) or word for word in words)


def passage_alternatives(tree):
    nodes = [n for n, _, _ in walk(tree.root) if n.token_index is not None]
    result = {}
    for node in nodes:
        senses = list(dict.fromkeys(node.senses))
        if not senses or all(s.startswith("fn.") for s in senses):
            continue
        # The encoder's POS-first shortlist can contain only verbs for a noun.
        # Preserve its ordering as a tie-break and recover omitted lexical senses.
        initial = set(senses)
        for syn in wn.synsets(node.lemma):
            if syn.name() not in initial:
                senses.append(syn.name())
        context = {n.lemma for n in nodes if n.lemma != node.lemma and
                   n.pos in ("NOUN", "VERB", "ADV", "ADJ") and n.lemma}
        ranked = []
        for sense in senses:
            hits = sorted(context.intersection(signature(sense)))
            ranked.append(dict(sense=sense, score=len(hits), matches=hits, encoder_candidate=sense in initial))
        ranked.sort(key=lambda row: -row['score'])
        first = ranked[0]
        decisive = first['score'] > 0 and (len(ranked)==1 or first['score'] > ranked[1]['score'])
        result[node.token_index] = dict(lemma=node.lemma, ranked=ranked,
                                        selected=first['sense'] if decisive else None)
    return result
