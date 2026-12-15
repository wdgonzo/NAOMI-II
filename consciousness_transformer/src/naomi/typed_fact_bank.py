"""Compile WordNet noun types independently of stories and evaluation vocabulary."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .type_evidence import TypeClaim


class TypedFactBank:
    def __init__(self, data):
        self.data = data

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def sense_claim(self, entity, sense):
        kind = self.data["types"].get(sense)
        if kind:
            record = f"WordNet-{self.data['version']}:{sense}->{self.data['roots'][kind]}"
            return TypeClaim(entity, kind, "bank", record)

    def claims(self, entities):
        for entity in sorted(set(entities)):
            sense = self.data["defaults"].get(entity)
            if sense:
                yield self.sense_claim(entity, sense)


def build_typed_bank(path, roots):
    from nltk.corpus import wordnet as wn

    types = {}
    words = set()
    # Specific classes take precedence over their object ancestor.
    for kind in ("room", "container", "object"):
        root = wn.synset(roots[kind])
        pending = [root]
        seen = set()
        while pending:
            syn = pending.pop()
            if syn in seen:
                continue
            seen.add(syn)
            types.setdefault(syn.name(), kind)
            words.update(syn.lemma_names())
            pending.extend(syn.hyponyms())
            pending.extend(syn.instance_hyponyms())
    defaults = {}
    for word in sorted(words):
        senses = wn.synsets(word, pos="n")
        if senses and senses[0].name() in types:
            defaults[word.replace("_", " ").lower()] = senses[0].name()
    data = dict(version=wn.get_version(), roots=roots, types=types, defaults=defaults)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as tmp:
        json.dump(data, tmp, sort_keys=True)
    Path(tmp.name).replace(path)
    print(f"Stored {len(types)} typed senses and {len(defaults)} lexical defaults in {path}")
