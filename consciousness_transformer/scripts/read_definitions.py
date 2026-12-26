"""Reads the dictionary: what the definition of a meaning says of it, on the named dimensions, goes into USVS.  -> data/usvs/from_definitions.json

  python scripts/read_definitions.py [--helpers 2]

The definition of every kind of person is read by the encoder like any other text. If its main word, or what describes that word, lies on one of the dimensions
asked for ("a FEMALE member of a royal family", "a WOMAN waiter"), so does the meaning defined. One that says both or neither says nothing. Every value
goes back to one definition of the wordnet: the file names the word of it that said so. What was learned counts for the next ("aunt: the SISTER of your father"),
until nothing new follows."""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
OUT = ROOT / "data" / "usvs" / "from_definitions.json"
OF, ASKED = "person.n.01", {"MALE": ("male.a.01", "male.n.01"), "FEMALE": ("female.a.01", "female.n.01")}     # dimension -> what is on it as well, said of any animal
_R = None


def told(sense):
    """The words of the definition that say what it is: [(word, its meaning)]"""
    global _R
    from nltk.corpus import wordnet as wn
    from naomi.reader import Reader
    from naomi.types import KIND_NAME
    if _R is None:
        import torch
        torch.set_num_threads(1)
        _R = Reader()
    text = wn.synset(sense).definition().split(";")[0].split("(")[0].strip()
    tree = _R.read(text).tree if text else None
    _R._cache.clear()
    if tree is None:
        return sense, []
    tops = [tree.root] if tree.root.originally is None else tree.root.children             # "a man or woman who ..."
    return sense, [(n.token, n.senses[0]) for t in tops for n in (t, *(c for c in t.children if c.rel == "DESCRIPTION")) if n.kind != KIND_NAME and n.senses]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--helpers", type=int, default=2)
    a = ap.parse_args()
    from nltk.corpus import wordnet as wn
    from naomi.reader import _sense_space
    from nsm_ct.ground.usvs import load_usvs
    if OUT.exists():
        OUT.unlink()                            # from the wordnet's own tree alone
    u = _sense_space()
    todo = sorted(s.name() for s in set(wn.synset(OF).closure(lambda x: x.hyponyms())) if not set(ASKED) & set(u.sense_signature(s.name()) or {}))
    print(len(todo), "definitions to read", flush=True)
    said = {}
    with Pool(a.helpers) as pool:
        for k, (sense, words) in enumerate(pool.imap(told, todo, chunksize=20), 1):
            said[sense] = words
            if k % 1000 == 0:
                print(k, flush=True)
    got, before = {d: {} for d in ASKED}, -1
    while before != sum(map(len, got.values())):
        before = sum(map(len, got.values()))
        u = load_usvs(OUT.parent)
        for sense, words in said.items():
            on = {d: w for w, m in words for d, also in ASKED.items() if m in also or (u.sense_signature(m) or {}).get(d, 0.0) >= 0.5}
            if len(on) == 1 and not set(ASKED) & set(u.sense_signature(sense) or {}):
                (dim, word), = on.items()
                got[dim][sense] = word
        OUT.write_text(json.dumps(got, indent=0, sort_keys=True))
        print({d: len(v) for d, v in got.items()}, flush=True)


if __name__ == "__main__":
    main()
