"""Unranked USVS trees licensed by the controlled English perception constructions."""
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

from nltk.corpus import wordnet as wn

from .reader import normalize


@dataclass(frozen=True)
class ReadingNode:
    # Sparse coordinates in the active USVS axis order and optional mention position.
    vector: tuple
    referent: int | None = None


@dataclass(frozen=True)
class ReadingTree:
    nodes: tuple
    edges: tuple
    root: int = 1


@lru_cache(maxsize=1)
def grammar():
    path = Path(__file__).resolve().parents[2]/'data/thought_loop/en_perception_readings.json'
    return json.loads(path.read_text())


def perception_readings(sentence, space):
    words = normalize(sentence).split()
    if words and words[-1] in ('.','!','?'):
        words.pop()
    g = grammar()
    if len(words)<4 or words[0] not in g['subjects']:
        return frozenset()
    verbs = dict(g['perception'])
    verbs.update(g['present'])
    if words[1] not in verbs:
        return frozenset()
    if words[1] in g['present']:
        singular = words[0] in g['third_person_singular']
        if singular != (words[1] in g['present_singular']):
            return frozenset()
    axes = space._axis_index

    def node(sense, mention=None):
        signature = space.sense_signature(sense)
        coords = tuple(sorted((axes[a],float(v)) for a,v in signature.items() if v))
        return ReadingNode(coords,mention) if coords else None

    def nouns(i):
        return [node(s.name(),i) for s in wn.synsets(words[i],pos='n')]

    result = set()
    def emit(participant, focus, theme, link):
        for sense in verbs[words[1]]:
            nodes=(ReadingNode((),0),node(sense),participant,focus)
            if all(n is not None for n in nodes):
                result.add(ReadingTree(nodes,((1,'agent',0),(1,'theme',theme),link)))

    if len(words)==7 and words[2] in g['determiners'] and words[4]==g['instrument_marker'] and words[5] in g['determiners']:
        for person in nouns(3):
            for instrument in nouns(6):
                emit(person,instrument,2,(1,'instrument',3))
                emit(person,instrument,2,(2,'possesses',3))
    elif len(words)==4 or (len(words)==5 and words[2] in g['determiners']):
        if len(words)==4 and words[2] in g['possessives']:
            for thing in nouns(3):
                emit(ReadingNode((),2),thing,3,(3,'possessor',2))
        actors = nouns(3) if len(words)==5 else (
            [ReadingNode((),2)] if words[2] in g['object_referents'] else [])
        for syn in wn.synsets(words[-1],pos='v'):
            # Bare infinitive, with a lexical frame licensing an intransitive subject.
            allowed = {2} if len(words)==4 and words[2] in g['personal_object_referents'] else {1,2}
            if not any(l.name()==words[-1] and allowed.intersection(l.frame_ids())
                       for l in syn.lemmas()):
                continue
            for actor in actors:
                emit(actor,node(syn.name()),3,(3,'agent',2))
    return frozenset(result)
